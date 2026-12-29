//! Use the real occupied office, bounded routes, ballot and meeting. The
//! tests supply only individual votes, never a booking or attendance result.
use super::*;
use crate::world_mind::DEFAULT_LLM_ENDPOINT_URL;

fn registered() -> (LifeSim, Network, Vec<CitizenId>) {
    let (mut life, mut net, roster) = discovery::tests::district();
    let mut places = life.places.all().to_vec();
    places[0].kind = PlaceKind::Bar;
    life.places = Arc::new(PlaceIndex::from_places(places));
    Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(life.places.clone());
    let bar = life.venues.by_building("cafe").unwrap();
    let room = life.venues.get_mut(bar).unwrap();
    for slot in room.slots.iter_mut().take(3) {
        slot.kind = SmartSlotKind::CafeSeat;
    }
    life.interactions.sync_venue(room);
    life.enable_cafe_life = true;
    life.enable_planner(WorldMindConfig::with_endpoint(DEFAULT_LLM_ENDPOINT_URL)).unwrap();
    life.planner.as_mut().unwrap().worker.hold_jobs();
    let ids: Vec<_> = roster.iter().map(|r| r.cid).collect();
    life.set_outing_residents(&ids).unwrap();
    life.set_gathering_place(0).unwrap();
    (life, net, ids)
}

fn fixture() -> (LifeSim, Network, Vec<CitizenId>) {
    let (mut life, net, ids) = registered();
    for t in 0..300 {
        life.step_gatherings(&net, 9. + f64::from(t) / 3600., f64::from(t), 1.);
    }
    // Stop at the normal ballot boundary without submitting a model call.
    let mut planner = life.planner.take().unwrap();
    let outings = planner.outings.as_mut().unwrap();
    outings.discover_gathering(&life, &net, 9. + 300. / 3600., 300., 0);
    let opportunity = outings.gathering.queue.pop_front().unwrap();
    outings.gathering.discussing = Conversation::new(opportunity);
    life.planner = Some(planner);
    let discussion = discussion(&mut life);
    let members = discussion.opportunity.members.clone();
    assert_eq!(members, ids.into_iter().rev().collect::<Vec<_>>());
    assert_eq!(discussion.opportunity.departures, [90, 70, 50]);
    assert!(discussion.answer(members[0], "early"));
    (life, net, members)
}

fn discussion(life: &mut LifeSim) -> &mut Conversation {
    life.planner.as_mut().unwrap().outings.as_mut().unwrap()
        .gathering.discussing.as_mut().unwrap()
}

fn vote(life: &mut LifeSim, cid: CitizenId, choice: &'static str) {
    let discussion = discussion(life);
    assert_eq!(discussion.ballot.ask().unwrap().0, cid);
    assert!(discussion.answer(cid, choice));
}

fn commit(life: &mut LifeSim, net: &Network) -> Vec<Value> {
    life.step_gatherings(net, 9. + 301. / 3600., 301., 1.);
    life.take_outing_events()
}

pub(super) fn accepted() -> (LifeSim, Network, Vec<CitizenId>) {
    let (mut life, net, members) = fixture();
    vote(&mut life, members[1], "no");
    vote(&mut life, members[2], "yes");
    assert!(commit(&mut life, &net).iter().any(|e| e["event"] == "social_booked"));
    // The isolated gathering step bypasses the outer planner's clock.
    let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
    o.observe_calendar(9. + 301. / 3600., 301.);
    (life, net, members)
}

fn resident(life: &mut LifeSim, cid: CitizenId) -> &mut Citizen {
    life.citizens.iter_mut().find(|c| c.id == cid).unwrap()
}

pub(super) fn at_home(life: &mut LifeSim, cid: CitizenId) {
    let c = resident(life, cid);
    let home = c.home_place;
    let CitizenLeg::InVenue { venue_id, slot_id: Some(slot), .. } = c.leg else {
        panic!("expected an occupied office");
    };
    let office = life.venues.get_mut(venue_id).unwrap();
    office.release_slot(slot, cid);
    life.interactions.sync_venue(office);
    let building = &life.places.get(home).unwrap().building_id;
    let vid = life.venues.by_building(building).unwrap();
    let room = life.venues.get_mut(vid).unwrap();
    let bed = room.slots.iter_mut().find(|s| s.kind == SmartSlotKind::HomeBed).unwrap();
    bed.occupant = cid;
    let pos = bed.pos;
    let slot = bed.id;
    life.interactions.sync_venue(room);
    let c = resident(life, cid);
    c.active_block = 1;
    c.pos = [pos[0], pos[2]];
    c.y = pos[1];
    c.held_prop = HeldPropKind::None;
    c.leg = CitizenLeg::InVenue {
        venue_id: vid, place_id: home, stage: VenueStage::HomeRest,
        nav_path: vec![pos], nav_idx: 1, slot_id: Some(slot), dwell_s: 0.,
        shelves_left: 0, checkout_lane: None,
    };
    assert!(discovery::settled(life, life.citizens.iter().find(|c| c.id == cid).unwrap()));
}

#[test]
fn declined_middle_guest_cannot_bind_the_pair_or_travel() {
    let (mut life, net, members) = fixture();
    let [host, declined, guest] = [members[0], members[1], members[2]];
    let agreed = discussion(&mut life).opportunity.windows[0];
    vote(&mut life, declined, "no");
    // Losing the declined guest before the next answer must not cancel
    // the still-open invitation. Neither their identity nor their shift
    // is a condition of the remaining pair's agreement.
    resident(&mut life, declined).materialized = false;
    resident(&mut life, declined).schedule[1].start_hour = 21.9;
    vote(&mut life, guest, "yes");
    let events = commit(&mut life, &net);
    let booked = events.iter().find(|e| e["event"] == "social_booked").unwrap();
    assert_eq!(booked["members"], json!([host, guest]));
    assert_eq!(booked["start"], agreed.start);
    assert_eq!(booked["end"], agreed.end);
    let outings = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
    assert_eq!(outings.gathering.calendar.len(), 1);
    assert_eq!(outings.socials.len(), 1);
    assert_eq!(outings.socials[0].guest, declined);
    assert_eq!(outings.socials[0].result, Experience::Declined);

    // Restore all three at real home stations. Only accepted travelers
    // should leave, each with their own original walk allowance.
    let c = resident(&mut life, declined);
    c.materialized = true;
    c.schedule[1].start_hour = 18.;
    for &cid in &members {
        at_home(&mut life, cid);
    }
    for (lead, cid) in [(90, host), (50, guest)] {
        let time = f64::from(agreed.start - lead);
        life.step_gatherings(&net, time / 3600., time, 1.);
        let events = life.take_outing_events();
        let departures: Vec<_> = events.iter().filter(|e| e["event"] == "social_trip")
            .map(|e| e["citizen"].as_u64().unwrap()).collect();
        assert_eq!(departures, [u64::from(cid)]);
        assert!(life.gathering_trip(cid));
        assert!(matches!(resident(&mut life, cid).leg,
            CitizenLeg::InVenue { stage: VenueStage::ExitVenue, .. }));
        assert!(!life.gathering_trip(declined));
        let guest = life.citizens.iter().find(|c| c.id == declined).unwrap();
        assert!(discovery::settled(&life, guest));
    }
}

#[test]
fn a_counter_reconfirms_only_the_remaining_party_at_the_new_time() {
    let (mut life, net, members) = fixture();
    let windows = &discussion(&mut life).opportunity.windows;
    let late = windows.iter().find(|w| w.start >= windows[0].start + 1800).copied().unwrap();
    vote(&mut life, members[1], "no");
    vote(&mut life, members[2], "change");
    vote(&mut life, members[0], "yes");
    vote(&mut life, members[2], "yes");
    let events = commit(&mut life, &net);
    let booked = events.iter().find(|e| e["event"] == "social_booked").unwrap();
    assert_eq!(booked["members"], json!([members[0], members[2]]));
    assert_eq!(booked["start"], late.start);
}

#[test]
fn changed_accepted_identity_calendar_or_route_cancels_without_rebooking() {
    for reason in ["identity", "calendar", "route"] {
        let (mut life, mut net, members) = fixture();
        vote(&mut life, members[1], "yes");
        vote(&mut life, members[2], "no");
        match reason {
            "identity" => resident(&mut life, members[1]).profile.household_id += 1,
            "calendar" => resident(&mut life, members[1]).schedule[1].start_hour = 21.9,
            "route" => Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap()
                .add_barrier(&[[39., 0.5], [41., 0.5], [41., 1.5], [39., 1.5]], 0.1),
            _ => unreachable!(),
        }
        let events = commit(&mut life, &net);
        assert!(events.iter().any(|e| e["event"] == "social_cancel"
            && e["reason"] == "calendar_or_route_changed"), "{reason}");
        assert!(!events.iter().any(|e| e["event"] == "social_booked"));
        let outings = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert!(outings.gathering.calendar.is_empty());
        assert_eq!(outings.socials[0].guest, members[2]);
    }
}

#[test]
fn no_guest_or_lost_accepted_guest_never_creates_a_trip() {
    for lost in [false, true] {
        let (mut life, net, members) = fixture();
        vote(&mut life, members[1], "no");
        vote(&mut life, members[2], if lost { "yes" } else { "no" });
        if lost {
            resident(&mut life, members[2]).materialized = false;
        }
        let events = commit(&mut life, &net);
        assert!(!events.iter().any(|e| e["event"] == "social_booked"));
        assert!(life.planner.as_ref().unwrap().lounge().unwrap().calendar.is_empty());
    }
}

#[test]
fn muted_worker_drops_pending_discussions_but_keeps_an_agreed_meeting() {
    let (mut life, net, members) = fixture();
    life.planner_limits(0, 10.);
    assert!(life.outing_memory().unwrap().gathering.discussing.is_none());
    assert!(!commit(&mut life,&net).iter().any(|e|e["event"]=="social_booked"));
    assert!(!life.invitation_pending());
    drop(members);
    let (mut life, net, members) = fixture();
    vote(&mut life,members[1],"yes");
    vote(&mut life,members[2],"yes");
    assert!(commit(&mut life,&net).iter().any(|e|e["event"]=="social_booked"));
    life.planner_limits(0,10.);
    assert_eq!(life.outing_memory().unwrap().gathering.calendar.len(),1);
    life.step_gatherings(&net, 9. + 302. / 3600., 302., 1.);
    assert_eq!(life.outing_memory().unwrap().gathering.calendar.len(),1);
    life.planner_limits(1,10.);
    assert!(!life.invitation_pending());
}

fn checkpoint_path() -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "eo-booking-{}-{:?}.json", std::process::id(), std::thread::current().id()
    ))
}

#[test]
fn accepted_booking_resumes_once_and_retains_individual_departures() {
    let (life, _, members) = accepted();
    let path = checkpoint_path();
    assert!(life.save_outing_memory(&path).is_err());
    assert_eq!(life.save_resident_memory(&path).unwrap(), 0);
    let bytes = std::fs::read(&path).unwrap();
    let saved: Value = serde_json::from_slice(&bytes).unwrap();
    let agreed = &saved["social_plans"]["agreed"][0];
    assert_eq!(agreed["members"], json!([members[0], members[2]]));
    let start = agreed["start"].as_u64().unwrap() as u32;

    let (mut fresh, net, _) = registered();
    assert_eq!(fresh.load_resident_memory_at(&path, 0.).unwrap(), 0);
    assert!(fresh.outing_memory().unwrap().gathering.calendar.is_empty());
    assert!(!fresh.invitation_pending() && !fresh.gathering_draft_pending());
    fresh.save_resident_memory(&path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    let hour = 9. + 301. / 3600.;
    for tick in 0..2 {
        fresh.step_gatherings(&net, hour + f64::from(tick) / 3600., f64::from(tick), 1.);
    }
    let log = fresh.take_outing_events();
    assert_eq!(log.iter().filter(|e| e["event"] == "social_booking_resumed").count(), 1);
    assert!(log.iter().all(|e| e["event"] != "social_booked" && e["event"] != "social_trip"));
    assert_eq!(fresh.outing_memory().unwrap().gathering.contact, members);
    assert_eq!(fresh.outing_memory().unwrap().gathering.calendar.len(), 1);
    for &id in &members {
        at_home(&mut fresh, id);
    }
    for (lead, id) in [(90, members[0]), (50, members[2])] {
        let time = f64::from(start - lead);
        fresh.step_gatherings(&net, time / 3600., time, 1.);
        assert!(fresh.gathering_trip(id));
        assert!(!fresh.gathering_trip(members[1]));
        assert!(fresh.save_resident_memory(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn accepted_booking_expires_without_reinviting_or_moving_anyone() {
    let (life, _, members) = accepted();
    let path = checkpoint_path();
    life.save_resident_memory(&path).unwrap();
    for reason in ["schedule", "route", "later", "next_day"] {
        let (mut fresh, mut net, _) = registered();
        fresh.load_resident_memory_at(&path, 0.).unwrap();
        let hour = match reason {
            "schedule" => {
                resident(&mut fresh, members[2]).schedule[1].start_hour = 21.9;
                10.
            }
            "route" => {
                Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap()
                    .add_barrier(&[[59., 0.5], [61., 0.5], [61., 1.5], [59., 1.5]], 0.1);
                10.
            }
            "later" => 21.9,
            "next_day" => 8.,
            _ => unreachable!(),
        };
        fresh.planner.as_mut().unwrap().outings.as_mut().unwrap().observe_calendar(hour, 0.);
        fresh.step_gatherings(&net, hour, 0., 1.);
        let events = fresh.take_outing_events();
        assert!(events.iter().any(|e| e["event"] == "social_booking_expired"), "{reason}");
        assert!(events.iter().all(|e| e["event"] != "social_trip"), "{reason}");
        assert!(fresh.outing_memory().unwrap().gathering.calendar.is_empty());
        assert!(!fresh.invitation_pending());
        assert!(!fresh.gathering_trip(members[0]));
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn accepted_booking_waits_for_materialization_and_the_home_approach() {
    let (life, _, members) = accepted();
    let path = checkpoint_path();
    life.save_resident_memory(&path).unwrap();
    let (mut fresh, net, _) = registered();
    fresh.load_resident_memory_at(&path, 0.).unwrap();
    for &id in &members {
        at_home(&mut fresh, id);
    }
    let host = members[0];
    let index = fresh.citizens.iter().position(|c| c.id == host).unwrap();
    let c = &fresh.citizens[index];
    let (home, bed, y) = (c.home_place, c.leg.clone(), c.y);
    let goal = fresh.places.get(home).unwrap().door.pos;
    fresh.install_walk_leg(index, goal, WalkPurpose::ToPlace(home), None);
    resident(&mut fresh, members[2]).materialized = false;
    let hour = 18.1;
    fresh.planner.as_mut().unwrap().outings.as_mut().unwrap().observe_calendar(hour, 0.);
    fresh.step_gatherings(&net, hour, 0., 1.);
    assert!(fresh.outing_memory().unwrap().gathering.calendar.is_empty());
    assert!(fresh.outing_memory().unwrap().gathering.to_recheck.is_some());
    fresh.save_resident_memory(&path).unwrap();
    let saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(saved["social_plans"]["agreed"][0]["members"], json!([host, members[2]]));
    assert!(saved["social_plans"].get("retry").is_none());
    let start = saved["social_plans"]["agreed"][0]["start"].as_u64().unwrap() as u32;

    resident(&mut fresh, members[2]).materialized = true;
    fresh.step_gatherings(&net, hour + 1. / 3600., 1., 1.);
    assert!(fresh.outing_memory().unwrap().gathering.calendar.is_empty());
    let c = &mut fresh.citizens[index];
    c.leg = bed;
    c.y = y;
    assert!(discovery::settled(&fresh, &fresh.citizens[index]));
    for t in [2., 3.] {
        fresh.step_gatherings(&net, hour + t / 3600., t, 1.);
    }
    let o = fresh.outing_memory().unwrap();
    assert!(o.gathering.to_recheck.is_none());
    assert_eq!(o.gathering.calendar.len(), 1);
    assert_eq!(o.gathering.calendar[0].ready_departure(host), Some(start - 90));
    assert_eq!(o.gathering.calendar[0].ready_departure(members[1]), None);
    let log = fresh.take_outing_events();
    for event in ["social_booking_pending", "social_booking_resumed"] {
        assert_eq!(log.iter().filter(|e| e["event"] == event).count(), 1);
    }
    assert!(log.iter().all(|e| e["event"] != "social_trip" && e["event"] != "social_booked"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn accepted_booking_never_waits_through_an_obstruction_or_past_departure() {
    let (life, _, members) = accepted();
    let path = checkpoint_path();
    life.save_resident_memory(&path).unwrap();
    let saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let leave = saved["social_plans"]["agreed"][0]["travel"][0]["leave"].as_u64().unwrap() as u32;
    for cause in ["blocked", "timeout", "departure"] {
        let (mut fresh, mut net, _) = registered();
        fresh.load_resident_memory_at(&path, 0.).unwrap();
        resident(&mut fresh, members[0]).materialized = false;
        let hour = if cause == "departure" { f64::from(leave - 5) / 3600. } else { 10. };
        if cause == "departure" {
            at_home(&mut fresh, members[2]);
            resident(&mut fresh, members[0]).active_block = 1;
        }
        fresh.planner.as_mut().unwrap().outings.as_mut().unwrap().observe_calendar(hour, 0.);
        fresh.step_gatherings(&net, hour, 0., 1.);
        assert!(fresh.outing_memory().unwrap().gathering.to_recheck.is_some(), "{cause}");
        let t = match cause {
            "blocked" => {
                Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap()
                    .add_barrier(&[[19., 0.5], [21., 0.5], [21., 1.5], [19., 1.5]], 0.1);
                1.
            }
            "timeout" => 121.,
            _ => 5.1,
        };
        fresh.step_gatherings(&net, hour + t / 3600., t, 1.);
        assert!(fresh.outing_memory().unwrap().gathering.to_recheck.is_none(), "{cause}");
        assert!(fresh.outing_memory().unwrap().gathering.calendar.is_empty());
        resident(&mut fresh, members[0]).materialized = true;
        fresh.step_gatherings(&net, hour + (t + 1.) / 3600., t + 1., 1.);
        let events = fresh.take_outing_events();
        assert_eq!(events.iter().filter(|e| e["event"] == "social_booking_expired").count(), 1);
        assert!(events.iter().all(|e| e["event"] != "social_booking_resumed" && e["event"] != "social_trip"));
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn accepted_booking_cannot_leave_after_its_restored_departure_second() {
    let (life, _, members) = accepted();
    let path = checkpoint_path();
    life.save_resident_memory(&path).unwrap();
    let (mut fresh, net, _) = registered();
    fresh.load_resident_memory_at(&path, 0.).unwrap();
    fresh.step_gatherings(&net, 10., 0., 1.);
    let host = members[0];
    let leave = fresh.outing_memory().unwrap().gathering.calendar[0].ready_departure(host).unwrap();
    at_home(&mut fresh, host);
    let late = f64::from(leave + 2);
    fresh.step_gatherings(&net, late / 3600., late, 1.);
    let events = fresh.take_outing_events();
    assert!(events.iter().any(|e| e["event"] == "social_trip" && e["citizen"] == host
        && e["reason"] == "restored_departure_missed"));
    assert_eq!(fresh.outing_memory().unwrap().gathering.calendar[0].ready_departure(host), None);
    assert!(!fresh.gathering_trip(host));
    assert!(discovery::settled(&fresh, fresh.citizens.iter().find(|c| c.id == host).unwrap()));
    std::fs::remove_file(path).unwrap();
}
