//! A conversation on a walk can inform a later private invitation.
//! Only the two participants can remember it. Their words stay out of the save.
use super::encounter_memory::{Person, Turn, stamp};
use super::*;
use crate::dialogue::DialogueTopic;

// Bound missing observations independently of the duration reported by a tick.
const MAX_OBSERVATION_GAP_S: f64 = 0.500001;

#[derive(Clone, Copy)]
struct Opening {
    first: Turn,
    topic: DialogueTopic,
    room: Option<u32>,
    ordinal: u64,
}

#[derive(Default)]
pub(super) struct PublicTurns {
    prior: Option<(u32, f64)>,
    /// A line begun before the most recent continuity break cannot qualify.
    observed_since: f64,
    pending: VecDeque<Opening>,
}

fn find<'a>(life: &'a LifeSim, residents: &[Resident], id: u32) -> Option<&'a Citizen> {
    let r = residents.iter().find(|r| r.cid == id)?;
    let c = life.citizens.get(r.index)?;
    (r.matches(c) && c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused).then_some(c)
}

pub(super) fn members(life: &LifeSim, residents: &[Resident], ids: &[u32]) -> Option<[Person; 2]> {
    let [a, b] = ids else { return None };
    Some([
        Person::from(find(life, residents, *a)?),
        Person::from(find(life, residents, *b)?),
    ])
}

fn public_room(life: &LifeSim, citizen: &Citizen) -> Option<Option<VenueId>> {
    if !citizen.materialized
        || life.resident_interrupted(citizen.id)
        || life.cafe_active(citizen.id)
        || life.meal_in_progress(citizen.id)
    {
        return None;
    }
    match citizen.leg {
        CitizenLeg::Walking {
            crossing_leg: None, ..
        } => Some(None),
        CitizenLeg::InVenue {
            venue_id, place_id, ..
        } => {
            let p = life.places.get(place_id)?;
            let room = life.venues.get(venue_id)?;
            (room.building_id == p.building_id
                && matches!(
                    p.kind,
                    PlaceKind::Cafe
                        | PlaceKind::ParkPlaza
                        | PlaceKind::Restaurant
                        | PlaceKind::Workplace
                        | PlaceKind::Supermarket
                ))
            .then_some(Some(venue_id))
        }
        _ => None,
    }
}

pub(super) fn public_pair(
    life: &LifeSim,
    residents: &[Resident],
    speaker: u32,
    listener: u32,
) -> Option<([Person; 2], Option<VenueId>)> {
    let a = find(life, residents, speaker)?;
    let b = find(life, residents, listener)?;
    let room = public_room(life, a)?;
    (public_room(life, b) == Some(room)
        && (b.pos[0] - a.pos[0]).hypot(b.pos[1] - a.pos[1]) <= crate::dialogue::NEIGHBOR_DISTANCE_M
        && (a.y - b.y).abs() <= 1.4)
        .then(|| ([a.into(), b.into()], room))
}

impl PublicTurns {
    fn reply(&mut self, turn: Opening, index: u8, opening_id: u64) -> Option<Turn> {
        let pair = |o: &Opening| {
            o.first.speaker == turn.first.listener && o.first.listener == turn.first.speaker
        };
        let x = self.pending.iter().position(pair);
        let previous = x.and_then(|i| self.pending.remove(i));
        if index == 0 {
            self.pending.retain(|p| {
                p.first.speaker != turn.first.speaker
                    && p.first.listener != turn.first.speaker
                    && p.first.speaker != turn.first.listener
                    && p.first.listener != turn.first.listener
            });
            self.pending.push_back(turn);
            return None;
        }
        previous
            .filter(|o| {
                index == 1
                    && o.ordinal == opening_id
                    && o.ordinal < turn.ordinal
                    && o.topic == turn.topic
                    && o.room == turn.room
            })
            .map(|o| o.first)
    }
}

impl Outings {
    pub(super) fn observe_passing(
        &mut self,
        life: &LifeSim,
        hour: f64,
        time: f64,
        dt: f64,
        day: Day,
    ) {
        let now = stamp(day, hour);
        if !self.history || !now.is_finite() || !time.is_finite() || !dt.is_finite() || dt <= 0. {
            self.gathering.public_turns = PublicTurns::default();
            self.gathering.encounters = Default::default();
            return;
        }
        let seed = life.seed;
        let turns = &mut self.gathering.public_turns;
        let previous = turns.prior.replace((seed, time));
        let since = match previous {
            Some((s, before))
                if s == seed && before <= time
                    && time - before <= (dt * 1.5 + 0.001).min(MAX_OBSERVATION_GAP_S) =>
            {
                before
            }
            _ => {
                turns.pending.clear();
                turns.observed_since = time;
                self.gathering.encounters.advance(seed, now, self.history);
                return;
            }
        };
        // The pause between spoken turns also requires continuous presence.
        let residents = &self.residents;
        let calendar = &self.gathering.calendar;
        turns.pending.retain(|o| {
            let [a, b] = [o.first.speaker, o.first.listener];
            (0. ..=30.).contains(&(now - o.first.finished))
                && !calendar.iter().any(|m| m.traveling(a.id) || m.traveling(b.id))
                && public_pair(life, residents, a.id, b.id) == Some(([a, b], o.room))
        });
        let observed_since = turns.observed_since;
        for e in life.dialogue.completed_neighbor_lines(since, time) {
            let other = e.listener_id;
            if e.started_at_s < observed_since
                || self.on_social_trip(e.speaker_id) || self.on_social_trip(other)
            {
                continue;
            }
            let Some(([a, b], room)) = public_pair(life, &self.residents, e.speaker_id, other) else {
                continue;
            };
            let start = now - (time - e.started_at_s);
            let turn = Turn {
                speaker: a,
                listener: b,
                started: start,
                finished: (now - (time - e.ends_at_s)).min(now),
            };
            let current = Opening {
                first: turn,
                room,
                topic: e.topic,
                ordinal: e.utterance_id,
            };
            if let Some(first) = self.gathering.public_turns.reply(current, e.turn_index, e.opening_id)
                && self
                    .gathering
                    .encounters
                    .remember(seed, now, true, first, turn)
            {
                self.log(json!({"event":"passing_conversation","time":time,"day":day,
                    "citizen":first.speaker.id,"reply":turn.speaker.id,"completion":e.utterance_id}));
                self.gathering.public.completed(first, e.opening_id, e.utterance_id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cafe::tests::town_seed;
    use crate::world_mind::WorldMindConfig;
    use std::fs;

    fn neighbors() -> (LifeSim, [u32; 2]) {
        let (_, mut life, _, _) = town_seed(9., 5);
        let first = &life.citizens[0];
        let second = life
            .citizens
            .iter()
            .find(|c| {
                c.home_place != first.home_place
                    && c.profile.household_id != first.profile.household_id
            })
            .expect("two households");
        let ids = [first.id, second.id];
        for c in life.citizens.iter_mut().filter(|c| ids.contains(&c.id)) {
            c.profile.age_group = AgeGroup::Adult;
            c.profile.is_unhoused = false;
        }
        life.enable_behavior = true;
        life.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        life.set_outing_residents(&ids).unwrap();
        (life, ids)
    }

    fn street(life: &mut LifeSim, ids: [u32; 2], reply: bool, cut: bool) {
        street_with_break(life, ids, reply, cut, None);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Break {
        Gap,
        HistoryOff,
        WalkAway,
    }

    fn street_with_break(life: &mut LifeSim, ids: [u32; 2], reply: bool, cut: bool, fault: Option<Break>) {
        let mut planner = life.planner.take().unwrap();
        let o = planner.outings.as_mut().unwrap();
        o.history = true;
        let [a, b] = ids;
        let before = life.citizens.clone();
        for (j, c) in life
            .citizens
            .iter_mut()
            .filter(|c| ids.contains(&c.id))
            .enumerate()
        {
            c.materialized = true;
            c.pos = [0., j as f64];
            c.y = 0.;
            c.leg = CitizenLeg::Walking {
                goal: [0., 3.],
                purpose: WalkPurpose::Stroll,
                route: None,
                step_idx: 0,
                footway: 0,
                arc: 0.,
                dir: 1,
                kerb_wait: None,
                crossing_leg: None,
            };
        }
        let mut opening = None;
        for second in 0..=14 {
            let t = 36000. + second as f64 * 0.5;
            life.dialogue.prune_expired(t);
            if second == 0 {
                opening = Some(life.dialogue.neighbor_fixture_line(a, b, t, 0, false, None));
            }
            if fault == Some(Break::Gap) && second == 1 {
                continue;
            }
            if fault == Some(Break::HistoryOff) {
                o.history = second != 1;
            }
            if fault == Some(Break::WalkAway) && (second == 6 || second == 7) {
                let listener = life.citizens.iter_mut().find(|c| c.id == b).unwrap();
                listener.pos[1] = if second == 6 { 4. } else { 1. };
            }
            if second == 6 {
                life.dialogue.neighbor_fixture_line(b, a, t, 1, !reply, opening);
            }
            if second == 8 && cut {
                life.dialogue.neighbor_fixture_line(b, a, t, 0, false, None);
            }
            o.observe_calendar(t / 3600., t);
            let dt = if fault == Some(Break::Gap) && second == 2 { 1. } else { 0.5 };
            o.observe_passing(life, t / 3600., t, dt, 0);
            if second < 11 {
                assert!(
                    o.gathering
                        .encounters
                        .snapshot(Some((0, t / 3600.)))
                        .unwrap()
                        .is_empty()
                );
            }
            life.last_time = t;
        }
        life.citizens = before;
        life.planner = Some(planner);
    }

    #[test]
    fn discontinuities_cannot_bridge_an_exchange() {
        for fault in [Break::Gap, Break::HistoryOff, Break::WalkAway] {
            let (mut life, ids) = neighbors();
            street_with_break(&mut life, ids, true, false, Some(fault));
            let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
            assert!(o.gathering.encounters.snapshot(Some((0, 12.))).unwrap().is_empty(), "{fault:?}");
        }
    }

    #[test]
    fn replacement_thread_does_not_borrow_an_old_opening() {
        let (life, ids) = neighbors();
        let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
        let [a, b] = members(&life, &o.residents, &ids).unwrap();
        let first = Opening {
            first: Turn { speaker: a, listener: b, started: 1., finished: 2. },
            topic: DialogueTopic::SmallTalk,
            room: None,
            ordinal: 12,
        };
        let reply = Opening {
            first: Turn { speaker: b, listener: a, started: 8., finished: 9. },
            ordinal: 18,
            ..first
        };
        // The replacement opening (ID 16) was never observed. Its reply
        // cannot use ID 12 despite matching actor IDs, room and topic.
        let mut turns = PublicTurns::default();
        assert!(turns.reply(first, 0, 12).is_none());
        assert!(turns.reply(reply, 1, 16).is_none());
        assert!(turns.pending.is_empty());
        assert!(turns.reply(first, 0, 12).is_none());
        assert!(turns.reply(reply, 1, 12).is_some());
    }

    #[test]
    fn passing_preview_and_a_replaced_reply_leave_no_reminder() {
        for (reply, cut) in [(false, false), (true, true)] {
            let (mut life, ids) = neighbors();
            street(&mut life, ids, reply, cut);
            let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
            assert!(
                o.gathering
                    .encounters
                    .snapshot(Some((0, 12.)))
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn passing_two_public_turns_restore_to_the_pair_without_a_booking() {
        let (mut life, ids) = neighbors();
        street(&mut life, ids, true, false);
        let path = std::env::temp_dir().join(format!(
            "eo-passing-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        life.save_resident_memory(&path).unwrap();
        let bytes = fs::read(&path).unwrap();
        let data: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(data["passing"].as_array().unwrap().len(), 1);
        assert!(!data.to_string().contains("Good morning"));
        assert!(data.get("socials").is_none());
        let (mut hidden, _) = neighbors();
        hidden.set_outing_history(false);
        hidden.load_resident_memory_at(&path, 0.).unwrap();
        let hidden = hidden.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert!(hidden.gathering.encounters.snapshot(None).unwrap().is_empty());
        let (mut fresh, _) = neighbors();
        fresh.load_resident_memory_at(&path, 0.).unwrap();
        fresh.save_resident_memory(&path).unwrap();
        assert_eq!(bytes, fs::read(&path).unwrap());
        let mut planner = fresh.planner.take().unwrap();
        let o = planner.outings.as_mut().unwrap();
        let pair = members(&fresh, &o.residents, &ids).unwrap();
        let m = &mut o.gathering.encounters;
        let now = stamp(1, 8.);
        assert!(m.hint(fresh.seed, now, true, &pair).is_some());
        assert!(m.hint(fresh.seed, now, true, &pair).is_some());
        m.admitted(fresh.seed, now, true, &pair);
        assert!(m.hint(fresh.seed, now, true, &pair).is_none());
        assert!(m.snapshot(Some((1, 11.))).unwrap().is_empty());
        for (field, wrong) in [
            ("/passing/0/pair/0/walker", json!(777)),
            ("/passing/0/pair/1/home", json!(999)),
            ("/passing/0/heard", json!(86400. * 3.)),
            ("/passing/0/heard", json!(0.)),
            ("/passing", json!([data["passing"][0], data["passing"][0]])),
        ] {
            let mut broken = data.clone();
            *broken.pointer_mut(field).unwrap() = wrong;
            fs::write(&path, serde_json::to_vec(&broken).unwrap()).unwrap();
            let (mut fresh, _) = neighbors();
            assert!(fresh.load_resident_memory_at(&path, 0.).is_err(), "{field}");
            let o = fresh.planner.as_ref().unwrap().outings.as_ref().unwrap();
            assert!(o.gathering.encounters.snapshot(None).unwrap().is_empty());
        }
        fs::remove_file(path).unwrap();
    }
}
