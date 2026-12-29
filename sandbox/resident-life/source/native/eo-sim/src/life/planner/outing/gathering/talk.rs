//! Brief, directed exchanges during a shared visit. The gathering owns
//! attendance and decides when to offer a conversation. The dialogue
//! director owns speaking, listening, phrasing, interruption and delivery.
use super::super::*;
use crate::dialogue::{ExchangeTopic, ExchangeTurn};
use crate::interaction::{Use, fixture};

pub(super) fn seat(life: &LifeSim, c: &Citizen) -> Option<(VenueId, PlaceId, SlotId)> {
    let CitizenLeg::InVenue {
        venue_id,
        place_id,
        stage: VenueStage::CafeSeated,
        slot_id: Some(slot),
        nav_idx,
        ref nav_path,
        ..
    } = c.leg
    else {
        return None;
    };
    let room = life.venues.get(venue_id)?;
    let place = life.places.get(place_id)?;
    let mark = room.slots.get(slot as usize)?;
    let claim = life.interactions.get(fixture(venue_id, slot))?;
    (c.materialized
        && c.profile.age_group == AgeGroup::Adult
        && c.speed.abs() <= 0.08
        && c.y.is_finite()
        && c.held_prop == HeldPropKind::None
        && nav_idx >= nav_path.len()
        && room.kind == VenueKind::Cafe
        && room.counter.is_none()
        && place.kind == PlaceKind::Bar
        && room.building_id == place.building_id
        && mark.kind == SmartSlotKind::CafeSeat
        && mark.occupant == c.id
        && distance(c.pos, [mark.pos[0], mark.pos[2]]) <= 0.08
        && claim.action == Use::Sit
        && claim.occupant == Some(c.id)
        && claim.reserved == Some(c.id)
        && !claim.suspended
        && !life.is_boarding(c.id)
        && !life.resident_interrupted(c.id)
        && !life.cafe_active(c.id)
        && !life.meal_in_progress(c.id))
    .then_some((venue_id, place_id, slot))
}

/// Propose one exchange. Success means both turns were
/// admitted. Only a committed, nonempty dialogue event counts as speech.
#[cfg(test)]
pub(super) fn chat(life: &mut LifeSim, a: usize, b: usize, time: f64) -> bool {
    chat_with_draft(life, a, b, time, None, None).0
}

pub(super) fn chat_with_draft(
    life: &mut LifeSim,
    a: usize,
    b: usize,
    time: f64,
    draft: Option<crate::dialogue::MeetingDraft>,
    window: Option<(f64, f64)>,
) -> (bool, bool) {
    if !life.enable_cafe_life || !time.is_finite() || time < life.last_time {
        return (false, false);
    }
    let Some((first, second)) = life.citizens.get(a).zip(life.citizens.get(b)) else {
        return (false, false);
    };
    let Some(((room, place, left), (other, destination, right))) =
        seat(life, first).zip(seat(life, second))
    else {
        return (false, false);
    };
    if room != other
        || place != destination
        || left == right
        || !life
            .dialogue
            .reserved_pair_available(first.id, second.id, time)
    {
        return (false, false);
    }
    if let Some((start, remaining)) = window
        && !life.dialogue.meeting_topics_available(first.id, second.id, start, remaining)
    {
        return (false, false);
    }
    let a = life.dialogue_actor_input(first, time);
    let b = life.dialogue_actor_input(second, time);
    // No drink or transaction is implied by a seat. The second turn is
    // prepared against the actual first line, including any accepted model
    // phrasing. Both sides use the same visit revision for deduplication.
    let revision = time.to_bits();
    let mut offer = |speaker, listener| {
        life.dialogue.offer_exchange(
            ExchangeTurn {
                speaker,
                listener,
                topic: ExchangeTopic::Conversation,
                item: "",
                revision,
            },
            time,
        )
    };
    if !offer(&a, &b) {
        return (false, false);
    }
    if !offer(&b, &a) {
        life.dialogue.interrupt_exchange(a.citizen_id, time);
        return (false, false);
    }
    life.dialogue.meeting_audience(a.citizen_id, b.citizen_id);
    if let Some((start, remaining)) = window {
        life.dialogue
            .meeting_context(a.citizen_id, b.citizen_id, start, remaining);
    }
    let used = draft.is_some_and(|line| life.dialogue.accept_meeting_pair(&a, &b, line));
    (true, used)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialogue::DialogueTopic;
    use crate::venues::house_layout;

    fn lounge() -> LifeSim {
        let (_, mut life, _, _) = crate::cafe::tests::town(0.);
        life.enable_cafe_life = true;
        life.citizens.truncate(2);
        let mut places = life.places.all().to_vec();
        let place = &mut places[0];
        place.kind = PlaceKind::Bar;
        let mut layout = house_layout(&place.building_id, &place.name, [0., 0.], [0., 1.], 0.);
        layout.kind = VenueKind::Cafe;
        layout.slots.truncate(2);
        for (i, mark) in layout.slots.iter_mut().enumerate() {
            mark.kind = SmartSlotKind::CafeSeat;
            mark.pos = [i as f64 * 1.2, 0., -3.];
        }
        life.places = Arc::new(PlaceIndex::from_places(places));
        life.venues = VenueRegistry::new();
        let venue = life.venues.register(layout);
        let room = life.venues.get_mut(venue).unwrap();
        for (c, mark) in life.citizens.iter_mut().zip(&mut room.slots) {
            mark.occupant = c.id;
            c.materialized = true;
            c.profile.age_group = AgeGroup::Adult;
            c.held_prop = HeldPropKind::None;
            c.pos = [mark.pos[0], mark.pos[2]];
            c.y = 0.;
            c.speed = 0.;
            c.leg = CitizenLeg::InVenue {
                venue_id: venue,
                place_id: 0,
                stage: VenueStage::CafeSeated,
                slot_id: Some(mark.id),
                nav_idx: 0,
                nav_path: Vec::new(),
                dwell_s: 60.,
                shelves_left: 0,
                checkout_lane: None,
            };
        }
        life.interactions.sync_venue(room);
        life
    }

    fn step(life: &mut LifeSim, time: f64) {
        life.last_time = time;
        let actors = life
            .citizens
            .iter()
            .map(|c| life.dialogue_actor_input(c, time))
            .collect::<Vec<_>>();
        life.dialogue.step_exchange_only(&actors, [0.; 3], time);
    }

    #[test]
    fn one_seated_offer_delivers_two_grounded_turns_with_their_own_voices() {
        let mut life = lounge();
        let [a, b] = [life.citizens[0].id, life.citizens[1].id];
        assert!(chat(&mut life, 0, 1, 1.));
        assert!(!chat(&mut life, 1, 0, 1.1));
        step(&mut life, 1.);
        assert_eq!(life.dialogue_stats().exchange_turns, 0);
        step(&mut life, 1.5);
        let first = life
            .recent_dialogue_events()
            .into_iter()
            .find(|e| !e.lookahead_prebuffer)
            .unwrap();
        assert_eq!((first.speaker_id, first.listener_id), (a, Some(b)));
        let gaze = life.dialogue.cue_overlay_for(b, 1.5);
        assert_eq!(gaze.conversation_partner_pos[0], life.citizens[0].pos[0]);
        assert!(!gaze.is_speaking);
        let end = first.started_at_s + f64::from(first.est_duration_s);
        step(&mut life, end);
        assert_eq!(life.dialogue_stats().exchange_turns, 1);
        step(&mut life, end + 0.25);
        let lines = life
            .recent_dialogue_events()
            .into_iter()
            .filter(|e| !e.lookahead_prebuffer)
            .collect::<Vec<_>>();
        assert_eq!(lines.len(), 2);
        assert_eq!((lines[1].speaker_id, lines[1].listener_id), (b, Some(a)));
        for line in lines {
            assert!(line.exchange && !line.pre_authored_by_llm && !line.text.is_empty());
            assert_eq!(line.topic, DialogueTopic::SmallTalk);
            assert_eq!(
                line.voice_profile.voice_seed,
                life.citizen_voice_profile(line.speaker_id).voice_seed
            );
            assert!(!line.text.to_ascii_lowercase().contains("coffee"));
        }
        assert_eq!(life.dialogue_stats().exchange_model_turns, 0);
        assert_eq!(life.cafe_diagnostics().active, 0);
    }

    #[test]
    fn lounge_attention_follows_both_directions_and_preserves_explicit_alerts() {
        let mut life = lounge();
        assert!(chat(&mut life, 0, 1, 1.));
        step(&mut life, 1.5);
        for i in 0..2 {
            let other = 1 - i;
            let peer = &life.citizens[other];
            let other_id = peer.id;
            let at = crate::cafe_life::partner_eye(peer, peer.y);
            // Outside the idle glance window, the speaker and the
            // listener should still attend to each other.
            super::super::visit::gaze(&mut life, i, other, 5.);
            let social = &mut life.citizens[i].last_social;
            assert_eq!(social.partner_id, other_id);
            assert_eq!(social.look_at_world, at);
            social.partner_id = ID_NONE;
            social.look_at_world = [0.6, 1.55, -1.5];
            social.look_at_weight = 1.;
            social.state = SocialState::Greeting;
            super::super::visit::gaze(&mut life, i, other, 5.);
            assert_eq!(life.citizens[i].last_social.look_at_world, [0.6, 1.55, -1.5]);
        }
    }

    #[test]
    fn distant_observer_does_not_stop_a_meeting_or_hear_a_private_word() {
        let mut life = lounge();
        let speaker = life.citizens[0].id;
        assert!(chat(&mut life, 0, 1, 1.));
        let far = [310., 1.5, -77.];
        let advance = |life: &mut LifeSim, time: f64| {
            life.last_time = time;
            let actors = life
                .citizens
                .iter()
                .map(|c| life.dialogue_actor_input(c, time))
                .collect::<Vec<_>>();
            life.dialogue.step_exchange_only(&actors, far, time);
        };
        advance(&mut life, 1.);
        advance(&mut life, 1.5);
        let (_, pos, yaw) = life.speaking_position(speaker).unwrap();
        assert!(pos.into_iter().all(f64::is_finite) && yaw.is_finite());
        assert!(life.recent_dialogue_events().is_empty());
        let first = life
            .dialogue
            .recent_events()
            .find(|e| !e.lookahead_prebuffer)
            .unwrap();
        let second = 1.5 + f64::from(first.est_duration_s) + 0.3;
        advance(&mut life, second);
        assert_eq!(life.dialogue_stats().exchange_turns, 2);
        assert_eq!(
            life.dialogue
                .recent_events()
                .filter(|e| !e.lookahead_prebuffer)
                .count(),
            2
        );
        assert!(life.recent_dialogue_events().is_empty());
        assert!(life.dialogue.interrupt_exchange(speaker, second));
        assert!(life.recent_dialogue_events().is_empty());
    }

    #[test]
    fn seated_recovery_points_to_the_played_line_not_the_cut_marker() {
        let mut life = lounge();
        let [a, b] = [life.citizens[0].id, life.citizens[1].id];
        assert!(chat_with_draft(&mut life, 0, 1, 1., None, Some((0., 900.))).0);
        step(&mut life, 1.5);
        let source = life.dialogue.recent_events()
            .find(|event| !event.lookahead_prebuffer).unwrap().utterance_id;
        assert!(life.dialogue.interrupt_exchange(b, 1.6));
        let marker = life.dialogue.recent_events()
            .find(|event| event.interrupt_speaker).unwrap();
        assert_ne!(marker.utterance_id, source);
        assert!(life.dialogue.recovery_source(marker).is_none());

        step(&mut life, 4.);
        assert!(chat_with_draft(&mut life, 1, 0, 5., None, Some((0., 896.))).0);
        step(&mut life, 5.5);
        let first = life.dialogue.recent_events()
            .find(|event| life.dialogue.recovery_source(event) == Some(source)).unwrap();
        assert_eq!((first.speaker_id, first.listener_id), (b, Some(a)));
        assert!(!first.pre_authored_by_llm);
        let end = first.started_at_s + f64::from(first.est_duration_s);
        step(&mut life, end + 0.25);
        assert_eq!(life.dialogue_stats().exchange_turns, 3);
        assert!(life.dialogue.recent_events().all(|event| life.dialogue.recovery_source(event).is_none()));
    }

    #[test]
    fn absent_occupants_and_interrupted_listeners_cannot_keep_a_reply() {
        let mut life = lounge();
        life.citizens[0].pos[0] += 0.2;
        assert!(!chat(&mut life, 0, 1, 1.));
        life.citizens[0].pos[0] -= 0.2;
        assert!(!chat(&mut life, 0, 0, 1.));
        assert!(chat(&mut life, 0, 1, 1.));
        step(&mut life, 1.5);
        let listener = life.citizens[1].id;
        assert!(life.interrupt_resident(listener));
        assert!(!chat(&mut life, 0, 1, 1.6));
        assert!(life.recent_dialogue_events().iter().any(|e| {
            e.speaker_id == life.citizens[0].id
                && e.interrupt_speaker
                && e.text.is_empty()
                && e.started_at_s == 1.5
        }));
        step(&mut life, 5.);
        assert_eq!(life.dialogue_stats().exchange_turns, 1);
        assert_eq!(life.dialogue_stats().exchange_interruptions, 1);
    }
}
