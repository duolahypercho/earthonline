//! An opt-in invitation opportunity from two completed, linked neighbor
//! turns. A past reminder alone cannot reopen a discussion or create consent.
use super::encounter_memory::{Person, Turn};
use super::*;
use crate::social::RelationKind;

#[derive(Clone, Copy, Debug)]
pub(super) struct Receipt {
    pub people: [Person; 2],
    pub lines: [u64; 2],
    pub place: Option<PlaceId>,
    venue: Option<VenueId>,
    pub started: f64,
}

#[derive(Default)]
pub(super) struct Invitations {
    enabled: bool,
    previous: Option<f64>,
    // Only real speech starts can be observed here. Completion and the
    // relationship between the two lines are owned by passing.rs.
    observed: Vec<Receipt>,
    ready: Vec<Receipt>,
}

impl LifeSim {
    /// Startup opt-in for an enrolled cohort, even before its lounge loads.
    /// The ordinary five-minute station observation remains available.
    pub fn enable_public_exchange_invitations(&mut self, enabled: bool) -> anyhow::Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .ok_or_else(|| anyhow::anyhow!("missing outing roster"))?;
        anyhow::ensure!(
            !o.started && o.residents.len() >= 2,
            "enable before stepping residents"
        );
        o.gathering.public = Invitations {
            enabled,
            ..Default::default()
        };
        Ok(())
    }
}

impl Invitations {
    pub(super) fn clear(&mut self) {
        self.previous = None;
        self.observed.clear();
        self.ready.clear();
    }

    pub(super) fn completed(&mut self, first: Turn, opening: u64, reply: u64) {
        let Some(i) = self.observed.iter().position(|r| {
            r.people == [first.speaker, first.listener] && r.lines == [opening, reply]
        }) else {
            return;
        };
        self.ready.push(self.observed.remove(i));
    }
}

fn site(
    life: &LifeSim,
    net: &Network,
    o: &Outings,
    hour: f64,
    time: f64,
    pair: [Person; 2],
) -> Option<(Option<PlaceId>, Option<VenueId>)> {
    let [a, b] = pair;
    let (actual, venue) = passing::public_pair(life, &o.residents, a.id, b.id)?;
    if actual != pair
        || a.id == b.id
        || a.home == b.home
        || a.walker == b.walker
        || a.household == b.household
        || !o.history
        || !o.accepting
        || !life.enable_cafe_life
        || !Arc::ptr_eq(&o.catalog, &life.places)
    {
        return None;
    }
    let mut place = None;
    let mut positions = [[0.; 2]; 2];
    for (i, person) in pair.iter().enumerate() {
        let r = o.residents.iter().find(|r| r.cid == person.id)?;
        let c = life.citizens.get(r.index)?;
        if !c.personality.sociability.is_finite()
            || !c.pos.into_iter().all(f64::is_finite)
            || o.on_social_trip(c.id)
            || o.leisure_departure(c.id).is_some()
            || life.is_boarding(c.id)
            || life.active_story_directive(c.id).is_some()
            || life.active_crime_directive(c.id).is_some()
            || life
                .social
                .graph
                .get(c.id, pair[1 - i].id)
                .is_some_and(|edge| {
                    matches!(edge.kind, RelationKind::Enemy | RelationKind::Rival)
                        || edge.last_interaction_s.is_nan()
                        || edge.last_interaction_s > time
                        || !edge.effective_affinity().is_finite()
                        || edge.effective_affinity() < crate::social::HOSTILE_AFFINITY_THRESHOLD
                })
        {
            return None;
        }
        positions[i] = c.pos;
        match c.leg {
            CitizenLeg::Walking {
                footway,
                crossing_leg: None,
                ..
            } => {
                if !net
                    .footways
                    .get(footway as usize)
                    .is_some_and(|way| way.alive)
                {
                    return None;
                }
            }
            CitizenLeg::InVenue { place_id, .. } => {
                if place.is_some_and(|old| old != place_id)
                    || !life.places.get(place_id)?.is_open(hour)
                {
                    return None;
                }
                place = Some(place_id);
            }
            _ => return None,
        }
    }
    let [a, b] = positions;
    let map = net.walk_map.as_ref()?;
    if net.occluded_2d(a, b)
        || !map
            .places
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, &life.places))
        || !map.clear(a, b)
        || venue.is_none()
            && !map
                .sidewalk
                .as_ref()
                .is_some_and(|walkable| walkable(a) && walkable(b))
    {
        return None;
    }
    if let Some(id) = venue
        && !life.venues.get(id)?.route_clear(a, b)
    {
        return None;
    }
    Some((place, venue))
}

impl Receipt {
    pub(super) fn current(
        &self,
        life: &LifeSim,
        net: &Network,
        o: &Outings,
        hour: f64,
        time: f64,
    ) -> bool {
        site(life, net, o, hour, time, self.people) == Some((self.place, self.venue))
    }

    // The normal station prompt assumes five minutes at a named place.
    // Use the same ballot labels and exact windows with the actual contact.
    pub(super) fn prompt(
        self,
        life: &LifeSim,
        dest: PlaceId,
        discussion: &Conversation,
        cid: CitizenId,
        labels: &[&str],
        history: &str,
    ) -> String {
        let op = &discussion.opportunity;
        let index = usize::from(op.host != cid);
        let peer = op.members[1 - index];
        let c = life.citizens.iter().find(|c| c.id == cid).unwrap();
        let source = self.place.and_then(|id| life.places.get(id)).map_or_else(
            || "on the street".to_owned(),
            |p| format!("at the {:?}", p.kind),
        );
        let mut text = format!(
            "You are resident {cid}. You spoke briefly with resident {peer} {source}. You could meet at the neighborhood Bar (place {dest}) after going home. Your sociability is {:.0}%.",
            c.personality.sociability * 100.
        );
        if let Some(d) = life.daily_drives(cid).or_else(|| life.citizen_drives(cid)) {
            text.push_str(&format!(
                " Right now your energy is {:.0}%, hunger {:.0}% and stress {:.0}%.",
                d.energy * 100.,
                d.hunger * 100.,
                d.stress * 100.
            ));
        }
        if !history.trim().is_empty() {
            text.push_str(" Your past experience: ");
            text.extend(history.trim().chars().take(320));
        }
        let clock = |s: u32| format!("{:02}:{:02}", s / 3600, s / 60 % 60);
        let interval = |w: discovery::Window| {
            format!(
                "{}–{} (leave home at {})",
                clock(w.start),
                clock(w.end),
                clock(w.start - op.departures[index])
            )
        };
        let early = op.windows[0];
        let late = op
            .windows
            .iter()
            .copied()
            .find(|w| w.start >= early.start + 1800)
            .unwrap_or(*op.windows.last().unwrap());
        if let Some(w) = discussion.ballot.when() {
            if labels.contains(&"change") {
                text.push_str(&format!(" Resident {peer} invites you for {}. Choose yes to join, no to decline, or change to request {} instead.",
                    interval(w), interval(if w == early { late } else { early })));
            } else if discussion.decisions.len() == 1 {
                text.push_str(&format!(
                    " Resident {peer} invites you for {}. Choose yes to join or no to decline.",
                    interval(w)
                ));
            } else {
                text.push_str(&format!(
                    " The proposed time changed to {}. Choose yes to agree or no to decline.",
                    interval(w)
                ));
            }
        } else {
            text.push_str(&format!(
                " Choose early to invite them for {}",
                interval(early)
            ));
            if labels.contains(&"late") {
                text.push_str(&format!(" or late at {}", interval(late)));
            }
            text.push_str(", or choose pass to keep your evening free.");
        }
        text.push_str(" Choose according to your own preferences, or abstain.");
        text
    }
}

impl Outings {
    pub(super) fn track_public_exchange(
        &mut self,
        life: &LifeSim,
        net: &Network,
        hour: f64,
        time: f64,
        dt: f64,
    ) {
        if !self.gathering.public.enabled {
            return;
        }
        let mut state = std::mem::take(&mut self.gathering.public);
        let mut prior = state.previous.replace(time);
        if !self.history
            || !self.accepting
            || self.gathering.destination.is_none()
            || !(6. ..20.5).contains(&hour)
            || prior.is_some_and(|before| {
                time < before || time - before > (dt * 1.5 + 0.001).min(0.500001)
            })
        {
            state.clear();
            state.previous = Some(time);
            prior = None;
            if let Some(d) = &self.gathering.discussing
                && d.opportunity.exchange.is_some()
            {
                let host = d.opportunity.host;
                self.gathering.discussing = None;
                self.log(json!({"event":"social_cancel","time":time,
                    "day":day(hour,time).saturating_add(self.day_offset),
                    "citizen":host,"reason":"public_contact_lost"}));
            }
        }
        state.ready.clear();
        state
            .observed
            .retain(|r| time - r.started <= 60. && r.current(life, net, self, hour, time));
        if self.history
            && self.accepting
            && self.gathering.destination.is_some()
            && (6. ..20.5).contains(&hour)
        {
            for e in life.dialogue.audible_events().filter(|e| {
                !e.lookahead_prebuffer
                    && !e.interrupt_speaker
                    && e.turn_index <= 1
                    && e.started_at_s >= prior.unwrap_or(time)
                    && e.started_at_s <= time
                    && life.dialogue.active_utterance_id(e.speaker_id, time) == Some(e.utterance_id)
            }) {
                let Some(other) = e.listener_id else { continue };
                let Some((people, _)) =
                    passing::public_pair(life, &self.residents, e.speaker_id, other)
                else {
                    continue;
                };
                if e.turn_index == 0 {
                    let Some((place, venue)) = site(life, net, self, hour, time, people) else {
                        continue;
                    };
                    state
                        .observed
                        .retain(|r| !r.people.iter().any(|x| people.contains(x)));
                    state.observed.push(Receipt {
                        people,
                        lines: [e.utterance_id, 0],
                        place,
                        venue,
                        started: e.started_at_s,
                    });
                } else if let Some(r) = state
                    .observed
                    .iter_mut()
                    .find(|r| r.people == [people[1], people[0]])
                {
                    r.lines[1] = e.utterance_id;
                }
            }
        }
        self.gathering.public = state;
    }

    pub(super) fn invite_from_exchange(
        &mut self,
        life: &LifeSim,
        net: &Network,
        hour: f64,
        time: f64,
        dest: PlaceId,
    ) {
        let ready = std::mem::take(&mut self.gathering.public.ready);
        // A passing exchange must still be present when the ballot opens.
        // Never put it behind a station invitation or a worker in flight.
        if self.gathering.discussing.is_some()
            || !self.gathering.queue.is_empty()
            || self.gathering.to_recheck.is_some()
        {
            return;
        }
        for receipt in ready {
            if !receipt.current(life, net, self, hour, time)
                || receipt
                    .people
                    .iter()
                    .any(|p| self.gathering.contact.contains(&p.id))
            {
                continue;
            }
            let Some(mut op) =
                Opportunity::from_exchange(life, &self.residents, receipt, day(hour, time), time)
            else {
                continue;
            };
            if op.refresh(life, net, hour, time, dest) {
                self.enqueue_gathering(life, dest, op);
                if !self.gathering.queue.is_empty() {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_mind::DEFAULT_LLM_ENDPOINT_URL;

    fn world(enabled: bool, street: bool) -> (LifeSim, Network, [u32; 2]) {
        let (mut life, mut net, roster) = discovery::tests::district();
        let mut places = life.places.all().to_vec();
        places[0].kind = PlaceKind::Bar;
        life.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(life.places.clone());
        let bar = life.venues.by_building("cafe").unwrap();
        let room = life.venues.get_mut(bar).unwrap();
        room.slots[2].kind = SmartSlotKind::CafeSeat;
        life.social.graph = Default::default();
        life.enable_behavior = true;
        life.enable_cafe_life = true;
        life.enable_planner(WorldMindConfig::with_endpoint(DEFAULT_LLM_ENDPOINT_URL))
            .unwrap();
        life.planner.as_mut().unwrap().worker.hold_jobs();
        let ids = [roster[0].cid, roster[1].cid];
        for (i, c) in life.citizens.iter_mut().take(2).enumerate() {
            c.profile.is_unhoused = false;
            if street {
                c.pos = [20. + i as f64, 1.2];
                c.leg = CitizenLeg::Walking {
                    goal: [40., 1.2],
                    purpose: WalkPurpose::Stroll,
                    route: None,
                    step_idx: 0,
                    footway: 0,
                    arc: 25. + i as f64,
                    dir: 1,
                    kerb_wait: None,
                    crossing_leg: None,
                };
            }
        }
        life.set_outing_residents(&ids).unwrap();
        life.set_gathering_place(0).unwrap();
        life.enable_public_exchange_invitations(enabled).unwrap();
        (life, net, ids)
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Fault {
        None,
        Missing,
        Preview,
        Cut,
        Gap,
        Away,
        WrongPair,
        Rival,
        NoRoute,
    }

    fn play(life: &mut LifeSim, net: &Network, [a, b]: [u32; 2], fault: Fault) -> [u64; 2] {
        let mut lines = [0; 2];
        for tick in 0..=11 {
            let t = tick as f64 * 0.5;
            life.dialogue.prune_expired(t);
            if tick == 0 {
                lines[0] = life.dialogue.neighbor_fixture_line(a, b, t, 0, false, None);
            }
            if tick == 6 && fault != Fault::Missing {
                let listener = if fault == Fault::WrongPair {
                    life.citizens[2].id
                } else {
                    a
                };
                lines[1] = life.dialogue.neighbor_fixture_line(
                    b,
                    listener,
                    t,
                    1,
                    fault == Fault::Preview,
                    Some(lines[0]),
                );
            }
            if tick == 8 && fault == Fault::Cut {
                life.dialogue.neighbor_fixture_line(b, a, t, 0, false, None);
            }
            if fault == Fault::Gap && tick == 3 {
                continue;
            }
            if fault == Fault::Away && tick == 8 {
                life.citizens[1].pos[0] += 10.;
            }
            if fault == Fault::Away && tick == 9 {
                life.citizens[1].pos[0] -= 10.;
            }
            if fault == Fault::NoRoute && tick == 11 {
                life.citizens[1].cruise_speed = 0.;
            }
            if fault == Fault::Rival && tick == 11 {
                life.social
                    .graph
                    .record_grievance(a, b, crate::social::GrievanceKind::QueueCut);
            }
            life.step_gatherings(net, 9. + t / 3600., t, 0.5);
            life.last_time = t;
        }
        lines
    }

    #[test]
    fn public_exchange_admits_one_real_ballot_from_street_or_room() {
        for street in [true, false] {
            let (mut life, net, ids) = world(true, street);
            let lines = play(&mut life, &net, ids, Fault::None);
            let events = life.take_outing_events();
            let op = events
                .iter()
                .find(|e| e["event"] == "social_opportunity")
                .unwrap();
            assert_eq!(op["public_exchange"], json!(lines));
            assert_eq!(op["met_at"], if street { Value::Null } else { json!(41) });
            assert_eq!(op["members"], json!([ids[1], ids[0]]));
            assert_eq!(op["walk_allowance_s"], json!([70, 50]));
            let prompt = events
                .iter()
                .find(|e| e["event"] == "social_prompt")
                .unwrap();
            let text = prompt["prompt"].as_str().unwrap();
            assert!(text.contains(if street {
                "on the street"
            } else {
                "at the Workplace"
            }));
            assert!(!text.contains("five minutes") && text.contains("pass"));
            assert!(life.invitation_pending());
            let g = life.planner.as_ref().unwrap().lounge().unwrap();
            assert!(g.calendar.is_empty());
            assert_eq!(g.contact.len(), 2);
            life.citizens[1].pos[0] += 10.;
            life.step_gatherings(&net, 9. + 6. / 3600., 6., 0.5);
            assert!(!life.invitation_pending());
            assert!(
                life.take_outing_events()
                    .iter()
                    .any(|e| e["event"] == "social_cancel")
            );
        }
    }

    #[test]
    fn public_exchange_cannot_complete_a_ballot_after_an_observation_gap() {
        let (mut life, net, ids) = world(true, true);
        play(&mut life, &net, ids, Fault::None);
        assert!(life.invitation_pending());
        life.step_gatherings(&net, 9. + 7. / 3600., 7., 0.5);
        assert!(!life.invitation_pending());
        assert!(
            life.take_outing_events()
                .iter()
                .any(|e| e["reason"] == "public_contact_lost")
        );
    }

    #[test]
    fn public_exchange_still_requires_two_votes_and_one_booking_per_pair() {
        for answer in ["yes", "no"] {
            let (mut life, net, ids) = world(true, true);
            play(&mut life, &net, ids, Fault::None);
            let g = &mut life
                .planner
                .as_mut()
                .unwrap()
                .outings
                .as_mut()
                .unwrap()
                .gathering;
            let ballot = g.discussing.as_mut().unwrap();
            // Deliver only the two votes at the real worker boundary.
            // Neither the booking nor the visit is supplied by the fixture.
            ballot.request = None;
            assert!(ballot.answer(ids[1], "early"));
            assert!(ballot.answer(ids[0], answer));
            life.step_gatherings(&net, 9. + 6. / 3600., 6., 0.5);
            let g = life.planner.as_ref().unwrap().lounge().unwrap();
            assert_eq!(g.calendar.len(), usize::from(answer == "yes"));
            assert!(!life.invitation_pending());
            let events = life.take_outing_events();
            assert_eq!(
                events
                    .iter()
                    .filter(|e| e["event"] == "social_booked")
                    .count(),
                usize::from(answer == "yes")
            );
            let mut opening = None;
            for tick in 0..=11 {
                let t = 8. + tick as f64 * 0.5;
                life.dialogue.prune_expired(t);
                if tick == 0 {
                    opening = Some(
                        life.dialogue
                            .neighbor_fixture_line(ids[1], ids[0], t, 0, false, None),
                    );
                }
                if tick == 6 {
                    life.dialogue
                        .neighbor_fixture_line(ids[0], ids[1], t, 1, false, opening);
                }
                life.step_gatherings(&net, 9. + t / 3600., t, 0.5);
                life.last_time = t;
            }
            assert!(!life.invitation_pending());
            assert!(
                life.take_outing_events()
                    .iter()
                    .all(|e| e["event"] != "social_opportunity")
            );
        }
    }

    #[test]
    fn public_exchange_ignores_unheard_discontinuous_and_unavailable_pairs() {
        for fault in [
            Fault::Missing,
            Fault::Preview,
            Fault::Cut,
            Fault::Gap,
            Fault::Away,
            Fault::WrongPair,
            Fault::Rival,
            Fault::NoRoute,
        ] {
            let (mut life, net, ids) = world(true, true);
            play(&mut life, &net, ids, fault);
            assert!(!life.invitation_pending(), "{fault:?}");
            assert!(
                life.planner
                    .as_ref()
                    .unwrap()
                    .lounge()
                    .unwrap()
                    .contact
                    .is_empty(),
                "{fault:?}"
            );
        }
        let (mut life, net, ids) = world(false, true);
        play(&mut life, &net, ids, Fault::None);
        assert!(!life.invitation_pending());
        assert!(
            life.take_outing_events()
                .iter()
                .any(|e| e["event"] == "passing_conversation")
        );
    }
}
