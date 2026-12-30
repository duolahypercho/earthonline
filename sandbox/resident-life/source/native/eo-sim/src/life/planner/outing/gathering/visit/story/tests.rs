//! Exercise one directed, occupied-table admission. The earlier meal and
//! returned trip are fixture inputs. No live worker or guessed speech is used.
use super::*;
use eo_data::places::PlaceIndex;

fn town() -> (LifeSim, Network) {
    let (mut life, mut net) = dining::tests::town();
    let mut places = life.places.all().to_vec();
    places[0].kind = PlaceKind::Bar;
    places[43].door.pos = [8., 16.];
    places[43].centroid = places[43].door.pos;
    life.places = Arc::new(PlaceIndex::from_places(places));
    Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(life.places.clone());
    for place in [42, 43] {
        let venue = life.venues.by_building(&life.places.get(place).unwrap().building_id).unwrap();
        let room = life.venues.get_mut(venue).unwrap();
        room.counter = None;
        room.cafe = None;
    }
    let schedule = life.citizens[0].schedule.clone();
    for c in &mut life.citizens[..2] {
        c.work_place = 41;
        c.profile.age_group = AgeGroup::Adult;
        c.schedule = schedule.clone();
        c.schedule[1].place_id = 42;
        c.schedule[1].place_kind = PlaceKind::Restaurant;
        c.active_block = 0;
        c.materialized = false;
        c.pos = [20., 16.];
        c.leg = CitizenLeg::InsidePortal {
            place_id: 41, place_kind: PlaceKind::Workplace, macro_dest: None, macro_progress: 0.,
        };
    }
    let ids = [life.citizens[0].id, life.citizens[1].id];
    life.set_daily_residents(&ids).unwrap();
    assert!(life.set_cafe_balance(ids[1], 900));
    life.set_outing_residents(&ids).unwrap();
    life.set_dining_choices(0).unwrap();
    life.set_grounded_dining_preferences(true).unwrap();
    life.planner.as_mut().unwrap().worker.hold_jobs();
    (life, net)
}

fn seat(life: &mut LifeSim) {
    let place = life.places.get(0).unwrap();
    let venue = life.venues.by_building(&place.building_id).unwrap();
    let room = life.venues.get_mut(venue).unwrap();
    room.counter = None;
    room.cafe = None;
    for (i, mark) in room.slots.iter_mut().filter(|s| s.kind == SmartSlotKind::CafeSeat)
        .take(2).enumerate()
    {
        let c = &mut life.citizens[i];
        mark.pos = [i as f64 * 1.2, 0., -3.];
        mark.occupant = c.id;
        c.materialized = true;
        c.held_prop = HeldPropKind::None;
        c.pos = [mark.pos[0], mark.pos[2]];
        c.y = 0.;
        c.speed = 0.;
        c.leg = CitizenLeg::InVenue {
            venue_id: venue, place_id: 0, stage: VenueStage::CafeSeated,
            slot_id: Some(mark.id), nav_idx: 0, nav_path: Vec::new(), dwell_s: 60.,
            shelves_left: 0, checkout_lane: None,
        };
    }
    life.interactions.sync_venue(room);
}

fn tick(life: &mut LifeSim, time: f64) {
    life.last_time = time;
    let pair = [0, 1].map(|i| life.dialogue_actor_input(&life.citizens[i], time));
    life.dialogue.step_exchange_only(&pair, [0.; 3], time);
}

#[test]
fn lunch_switch_requires_the_speakers_own_finished_fallback_and_live_coworker() {
    let (mut life, _) = town();
    let mut planner = life.planner.take().unwrap();
    let outings = planner.outings.as_mut().unwrap();
    let id = life.citizens[0].id;
    seat(&mut life);
    let note = crowding::Note::observed(&life, &life.citizens[0], 3, 43, 42).unwrap();
    outings.remember_full_lunch(note);
    let account = |life: &LifeSim, o: &Outings, day, side| {
        Account::get(life, o, [&life.citizens[0], &life.citizens[1]], day, side)
    };
    assert!(account(&life, outings, 3, 0).is_none());
    outings.meals.push(dining::MealExperience {
        cid: id, day: 3, place: 42, completed: false,
        building: life.places.get(42).unwrap().building_id.clone(),
    });
    assert!(account(&life, outings, 3, 0).is_none());
    outings.meals[0].completed = true;
    let selected = account(&life, outings, 3, 0).unwrap();
    assert_eq!(selected.news, News::Full { fallback: 42 });
    assert!(selected.words(&life.citizens[0]).contains("finished lunch somewhere else"));
    assert!(account(&life, outings, 3, 1).is_none());
    assert!(account(&life, outings, 4, 0).is_none());
    outings.history = false;
    assert!(account(&life, outings, 3, 0).is_none());
    outings.history = true;
    let start = 3. * 86400. + 21. * 3600.;
    let mut stories = Stories::default();
    stories.ready = Some(selected);
    assert!(talk::chat_with_draft(&mut life, 0, 1, start, None, Some((start, 900.))).0);
    stories.admit(&mut life, outings, &planner.worker, [0, 1], 3, 0, start, start);
    assert!(stories.playing.is_some() && stories.reaction.is_none());
    tick(&mut life, start + 0.5);
    let first = life.dialogue.recent_events().find(|e| !e.lookahead_prebuffer).unwrap().clone();
    assert!(!first.pre_authored_by_llm && first.text.contains("No seats left"));
    stories.listen(&mut life, outings, [0, 1], start, start + 0.5);
    assert!(outings.events.iter().all(|e| e["event"] != "lunch_switch_heard"));
    let end = first.started_at_s + f64::from(first.est_duration_s);
    tick(&mut life, end);
    for _ in 0..2 {
        stories.listen(&mut life, outings, [0, 1], start, end);
    }
    let heard: Vec<_> = outings.events.iter().filter(|e| e["event"] == "lunch_switch_heard").collect();
    assert_eq!(heard.len(), 1);
    assert_eq!(heard[0]["id"], first.utterance_id);
    assert_eq!(heard[0]["fallback"], 42);
    assert!(outings.closed_lunch.records.is_empty());
    life.citizens[1].pos[0] += 0.25;
    assert!(account(&life, outings, 3, 0).is_none());
}

#[test]
fn lunch_followup_requires_the_heard_question_and_uses_only_the_diners_own_meal() {
    const START: f64 = 3. * 86400. + 21. * 3600.;
    for (meal, delay, cut, expected) in [
        (Some(true), 1., false, Some("I had lunch there, then went back to work.")),
        (Some(false), 1., false, Some("I paid for lunch there, then went back to work.")),
        (None, 1., false, Some("I got there, then headed back to work.")),
        (Some(true), 9., false, None),
        (Some(true), 1., true, None),
    ] {
        let (mut life, _) = town();
        let ids = [life.citizens[0].id, life.citizens[1].id];
        life.citizens[0].pos = [44., 14.];
        let mut record = serde_json::to_value(
            closed_lunch::Record::new(&life, &life.citizens[0], 42, 3, 12.1).unwrap()
        ).unwrap();
        let alternate = life.places.get(43).unwrap();
        record["alternative"] = json!({"place":43,"building":alternate.building_id,"door":alternate.door.pos});
        record["visited"] = json!(true);
        record["returned"] = json!(true);
        let mut planner = life.planner.take().unwrap();
        let outings = planner.outings.as_mut().unwrap();
        outings.closed_lunch.records.push(serde_json::from_value(record).unwrap());
        // The coworker's own completed meal cannot supply the diner's answer.
        for (cid, complete) in [(ids[1], Some(true)), (ids[0], meal)] {
            if let Some(completed) = complete {
                outings.meals.push(dining::MealExperience {
                    cid, day: 3, place: 43, completed, building: alternate.building_id.clone(),
                });
            }
        }
        seat(&mut life);
        let mut stories = Stories::default();
        stories.ready = Account::get(&life, outings, [&life.citizens[0], &life.citizens[1]], 3, 0);
        assert!(talk::chat_with_draft(&mut life, 0, 1, START, None, Some((START, 900.))).0);
        stories.admit(&mut life, outings, &planner.worker, [0, 1], 3, 0, START, START);
        stories.reaction = Some(reaction::Ballot::ask_at(START));
        tick(&mut life, START + 0.5);
        let first = life.dialogue.recent_events().find(|e| !e.lookahead_prebuffer).unwrap().clone();
        let end = first.started_at_s + f64::from(first.est_duration_s);
        tick(&mut life, end);
        stories.listen(&mut life, outings, [0, 1], START, end);
        tick(&mut life, end + 0.25);
        let question = life.dialogue.recent_events().find(|e| !e.lookahead_prebuffer
            && e.speaker_id == ids[1]).unwrap().clone();
        assert_eq!(question.text, "How did that go?");
        assert!(!question.pre_authored_by_llm);
        assert_eq!(stories.answering(end + 0.25, 880.), None);
        if cut {
            assert!(life.dialogue.interrupt_exchange(ids[1], end + 0.35));
        }
        let done = question.started_at_s + f64::from(question.est_duration_s);
        tick(&mut life, done);
        stories.finish_exchange(&life, START, done, !cut);
        stories.close();
        assert_eq!(stories.answering(done, 880.), (!cut).then_some(0));
        let now = done + delay;
        assert!(talk::chat_with_draft(&mut life, 0, 1, now, None, Some((START, 880.))).0);
        stories.admit(&mut life, outings, &planner.worker, [0, 1], 3, 0, START, now);
        tick(&mut life, now + 0.5);
        let answer = life.dialogue.recent_events().find(|e| !e.lookahead_prebuffer
            && e.speaker_id == ids[0] && e.started_at_s >= now).unwrap().clone();
        if let Some(text) = expected {
            assert_eq!(answer.text, text);
            assert!(!answer.pre_authored_by_llm);
        } else {
            assert!(stories.answer_playing.is_none());
            assert!(!answer.text.contains("there, then"));
        }
        stories.listen(&mut life, outings, [0, 1], START, now + 0.5);
        assert!(outings.events.iter().all(|e| e["event"] != "lunch_followup_heard"));
        let end = answer.started_at_s + f64::from(answer.est_duration_s);
        tick(&mut life, end);
        for _ in 0..2 {
            stories.listen(&mut life, outings, [0, 1], START, end);
        }
        let heard: Vec<_> = outings.events.iter().filter(|e| e["event"] == "lunch_followup_heard").collect();
        assert_eq!(heard.len(), usize::from(expected.is_some()));
        if let Some(receipt) = heard.first() {
            assert_eq!(receipt["source"], first.utterance_id);
            assert_eq!(receipt["question"], question.utterance_id);
            assert_eq!(receipt["id"], answer.utterance_id);
        }
    }
}

#[test]
fn reciprocal_lunch_share_reaches_the_archive_only_after_the_real_reply() {
    const START: f64 = 3. * 86400. + 21. * 3600.;
    for cut in [true, false] {
        let (mut life, _) = town();
        let ids = [life.citizens[0].id, life.citizens[1].id];
        life.citizens[0].pos = [44., 14.];
        let mut record = serde_json::to_value(
            closed_lunch::Record::new(&life, &life.citizens[0], 42, 3, 12.1).unwrap()
        ).unwrap();
        record["returned"] = json!(true);
        let mut planner = life.planner.take().unwrap();
        let outings = planner.outings.as_mut().unwrap();
        outings.closed_lunch.records.push(serde_json::from_value(record).unwrap());
        outings.residents[1].visits.push_back(Visit { day: 3, place: 43 });
        outings.meals.push(dining::MealExperience {
            cid: ids[1], day: 3, place: 43, completed: true,
            building: life.places.get(43).unwrap().building_id.clone(),
        });
        seat(&mut life);
        let mut stories = Stories::default();
        stories.ready = Account::get(&life, outings, [&life.citizens[0], &life.citizens[1]], 3, 0);
        assert!(stories.ready.is_some());
        assert!(talk::chat_with_draft(&mut life, 0, 1, START, None, Some((START, 900.))).0);
        stories.admit(&mut life, outings, &planner.worker, [0, 1], 3, 0, START, START);
        assert!(stories.playing.is_some());
        assert!(outings.events.iter().any(|e| e["event"] == "lunch_reaction_offer"
            && e["options"].as_array().unwrap().contains(&json!("share"))));
        stories.reaction = Some(reaction::Ballot::share_with(43, START));
        tick(&mut life, START + 0.5);
        let first = life.dialogue.recent_events().find(|e| !e.lookahead_prebuffer).unwrap().clone();
        let ended = first.started_at_s + f64::from(first.est_duration_s);
        stories.listen(&mut life, outings, [0, 1], START, START + 0.5);
        assert!(outings.events.iter().all(|e| e["event"] != "lunch_story_heard"));
        tick(&mut life, ended);
        stories.listen(&mut life, outings, [0, 1], START, ended);
        assert!(outings.events.iter().any(|e| e["event"] == "lunch_reaction_decision"
            && e["source"] == first.utterance_id && e["status"] == "selected"
            && e["choice"] == "share" && e["applied"] == true && e["wording"] == "native"));
        tick(&mut life, ended + 0.25);
        let reply = life.dialogue.recent_events().find(|e| !e.lookahead_prebuffer
            && e.speaker_id == ids[1]).unwrap().clone();
        assert_eq!(reply.listener_id, Some(ids[0]));
        assert!(!reply.pre_authored_by_llm);
        assert_eq!(reply.text, "Oh, I had lunch at the first one on the left.");
        stories.listen(&mut life, outings, [0, 1], START, ended + 0.25);
        assert!(outings.events.iter().all(|e| e["event"] != "lunch_reply_heard"));
        if cut {
            assert!(life.dialogue.interrupt_exchange(ids[1], ended + 0.3));
        }
        let done = reply.started_at_s + f64::from(reply.est_duration_s);
        tick(&mut life, done);
        for _ in 0..2 {
            stories.listen(&mut life, outings, [0, 1], START, done);
        }
        assert_eq!(outings.events.iter().filter(|e| e["event"] == "lunch_reply_heard"
            && e["source"] == first.utterance_id && e["id"] == reply.utterance_id
            && e["citizen"] == ids[1] && e["guest"] == ids[0] && e["place"] == 43).count(), usize::from(!cut));
        stories.close();
        life.planner = Some(planner);
        let path = std::env::temp_dir().join(format!("eo-share-{}-{:?}.json",
            std::process::id(), std::thread::current().id()));
        life.save_outing_memory(&path).unwrap();
        let (mut restored, net) = town();
        restored.load_outing_memory(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let rows = &restored.outing_memory().unwrap().closed_lunch.records;
        let heard = &serde_json::to_value(&rows[0]).unwrap()["heard"];
        assert_eq!(heard["utterance"], first.utterance_id);
        assert_eq!(heard["id"], ids[1]);
        assert_eq!(heard["answer"]["utterance"].as_u64(), (!cut).then_some(reply.utterance_id));
        assert_eq!(heard["answer"]["place"]["place"].as_u64(), (!cut).then_some(43));
        assert_eq!(closed_lunch::recall(rows, ids[0], 4, 43).is_some(), !cut);
        assert!(closed_lunch::recall(rows, ids[1], 4, 42).unwrap().contains("coworker"));
        assert!(closed_lunch::recall(rows, ids[1], 4, 43).is_none());
        assert!(closed_lunch::recall(rows, ids[0], 5, 43).is_none());
        assert!(closed_lunch::recall(rows, ids[1], 5, 42).is_none());
        let mut planner = restored.planner.take().unwrap();
        let outings = planner.outings.as_mut().unwrap();
        outings.day_offset = 4;
        for (index, place, expected) in [(0, 43, "heard_meal"), (1, 42, "heard_closed")] {
            let c = &restored.citizens[index];
            let offer = outings.offer(&restored, &net, c, 11.5, 41400.).unwrap();
            outings.dining.as_mut().unwrap().survey = dining::Survey::new(&restored, &net, index, offer);
            let (_, offer) = (0..64).find_map(|_| outings.survey_next(&restored, &net, 11.5, 41400.)).unwrap();
            for visible in [true, false] {
                outings.history = visible;
                let (_, rows) = outings.prompt(c, &outings.residents[index], &offer);
                let row = rows.as_array().unwrap().iter().find(|item| item["place"] == place).unwrap();
                assert_eq!(row["lunch_event"]["kind"].as_str(),
                    (visible && (index == 1 || !cut)).then_some(expected));
                if !visible {
                    assert!(rows.as_array().unwrap().iter().all(|item| item.get("lunch_facts").is_none()
                        && item.get("past_closure").is_none() && item.get("last_meal").is_none()));
                }
            }
        }
    }
}
