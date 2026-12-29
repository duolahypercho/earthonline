//! A completed question and its answer can inform a future invitation.
//! The signal describes openness only. It has no date, venue or consent.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Intent {
    Ask,
    Answer(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dialogue::exchange) enum Prior {
    Asked,
    Answered,
    AcceptedQuiet,
}

pub(super) fn wording(turn: &Pending, actor: &DialogueActorInput, reply: bool) -> (Intent, String) {
    let words = turn.wording();
    let prior = turn.lounge.and_then(|line| match line.topic {
        Topic::Returning(previous) => Some(previous),
        _ => None,
    });
    if !reply {
        if let Some(previous) = prior {
            let question = match previous {
                Prior::Asked => "I'm glad we met again. Want to do this another time?",
                Prior::Answered => "I'm glad you asked last time. Want to meet again?",
                Prior::AcceptedQuiet => "I like that we can sit quietly. Want to meet again?",
            };
            return (Intent::Ask, question.into());
        }
        return (Intent::Ask, words.choose(&[
            "Want to meet again?", "Could we get together again?", "Want to meet up sometime?",
        ]));
    }
    let open = actor.personality.sociability > 0.5
        && !DialogueDirector::lounge_tired(actor)
        && !matches!(turn.subject(actor), Subject::Stress | Subject::Hurry);
    let text = if open && prior.is_some() {
        words.choose(&["Yes, I'd like to.", "I'd be happy to.", "Yeah, that'd be nice."])
    } else if open {
        words.choose(&["I'd like that.", "Yeah, I'd love to.", "I'd be up for it."])
    } else {
        "Maybe. Let's see.".into()
    };
    (Intent::Answer(open), text)
}

#[derive(Clone, Debug)]
pub(super) struct Expected {
    speaker: u32,
    listener: u32,
    text: String,
    duration: f32,
    intent: Intent,
    seats: [[f64; 2]; 2],
    offered_at: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Receipt {
    intent: Intent,
    seats: [[f64; 2]; 2],
    offered_at: f64,
    started_at: f64,
}

impl Expected {
    /// Bind the same native wording decision that prepared the actual turn.
    /// A draft, recovery or unoccupied chair has no authority here.
    pub(super) fn new(turn: &Pending, venue: VenueId, reply: bool) -> Option<Self> {
        let (speaker, listener) = &turn.actors;
        if turn.topic != ExchangeTopic::Conversation || turn.answer.is_some()
            || turn.meeting_question.is_some() || turn.continuation.is_some()
            || turn.speaker != speaker.citizen_id || speaker.citizen_id == listener.citizen_id
            || !turn.offered_at.is_finite() || speaker.pos == listener.pos
            || !in_reach(speaker, listener)
            || ![speaker, listener].iter().all(|actor| {
                actor.occupied && actor.in_venue && actor.venue_id == Some(venue)
                    && actor.current_place_kind == PlaceKind::Bar
                    && actor.pos.iter().all(|x| x.is_finite()) && actor.y.is_finite()
                    && actor.speed.abs() <= 0.08 && actor.held_prop == HeldPropKind::None
            })
        {
            return None;
        }
        let (intent, text) = wording(turn, speaker, reply);
        Some(Self {
            speaker: speaker.citizen_id, listener: listener.citizen_id,
            duration: estimate_speech_duration_s(&text, turn.voice.speaking_rate, speaker.emotion.arousal),
            text, intent, seats: [speaker.pos, listener.pos], offered_at: turn.offered_at,
        })
    }

    pub(super) fn completed(self, event: &DialogueEvent, now: f64) -> Option<Receipt> {
        let end = event.started_at_s + f64::from(event.est_duration_s);
        if !event.exchange || event.topic != DialogueTopic::SmallTalk
            || event.lookahead_prebuffer || event.interrupt_speaker || event.pre_authored_by_llm
            || event.utterance_id == 0 || event.speaker_id != self.speaker
            || event.listener_id != Some(self.listener)
            || event.turn_index != u8::from(self.intent != Intent::Ask)
            || event.text != self.text || !event.started_at_s.is_finite()
            || event.started_at_s < self.offered_at || !end.is_finite()
            || event.est_duration_s != self.duration
            || event.est_duration_s <= 0. || !now.is_finite() || now < end
        {
            return None;
        }
        Some(Receipt {
            intent: self.intent, seats: self.seats, offered_at: self.offered_at,
            started_at: event.started_at_s,
        })
    }
}

impl DialogueDirector {
    /// A prior answer can color a greeting or an invitation. It never
    /// supplies today's reply, advances cadence or reserves a visit.
    pub(crate) fn recognize_earlier_interest(
        &mut self, a: u32, b: u32, start: f64, asked: u32, replied: u32, open: bool,
    ) -> bool {
        if !open || a == b || !start.is_finite()
            || ((asked, replied) != (a, b) && (asked, replied) != (b, a))
        {
            return false;
        }
        let Some(exchange) = self.exchanges.get_mut(&canonical_pair(a, b)) else { return false };
        if let Some(line) = exchange.fresh_room_turn(a, b, start, self.last_time, Topic::Arrival) {
            exchange.pending[0].lounge = Some(Turn {
                topic: Topic::ReturningArrival { asked: a == asked }, ..line
            });
            return true;
        }
        let Some(line) = exchange.fresh_room_turn(a, b, start, self.last_time, Topic::Again)
            else { return false };
        let Some(visit) = &exchange.lounge else { return false };
        // Once the earlier invitation has been acknowledged aloud, a
        // later question should stand on its own merits.
        if visit.heard.iter().any(|h| matches!(h.topic, Topic::ReturningArrival { .. })) {
            return false;
        }
        let first = &exchange.pending[0];
        let Some((question, answer)) = visit.completed_pair() else { return false };
        if canonical_pair(question.speaker, answer.speaker) != canonical_pair(a, b)
            || question.utterance_id >= answer.utterance_id || answer.ended > first.offered_at
        {
            return false;
        }
        // Only the person who just accepted a quiet pause can refer to
        // that answer. A rushed response or a different topic cannot.
        let prior = if question.topic == Topic::Quiet && answer.speaker == a
            && matches!(answer.text.as_str(), "That sounds nice." | "Sure, let's do that." | "I'm fine with that.")
        {
            Prior::AcceptedQuiet
        } else if asked == a {
            Prior::Asked
        } else {
            Prior::Answered
        };
        exchange.pending[0].lounge = Some(Turn { topic: Topic::Returning(prior), ..line });
        true
    }

    /// Read only the most recently completed reciprocal exchange. Member
    /// order in the gathering may differ from the actual speaking order.
    pub(crate) fn completed_return_interest(
        &self, ids: [u32; 2], start: f64,
    ) -> Option<(u32, u32, bool)> {
        let pair = canonical_pair(ids[0], ids[1]);
        let chat = self.exchanges.get(&pair)?;
        let visit = chat.lounge.as_ref()?;
        if ids[0] == ids[1] || !start.is_finite() || visit.start != start
            || !chat.resident_audience || chat.active() || chat.index != 2
            || visit.playing.is_some() || visit.cut.is_some()
        {
            return None;
        }
        let (first, second) = visit.completed_pair()?;
        let question = first.interest?;
        let answer = second.interest?;
        let Intent::Answer(open) = answer.intent else { return None };
        let prior = chat.prior.as_ref()?;
        if first.topic != Topic::Again || question.intent != Intent::Ask
            || canonical_pair(first.speaker, second.speaker) != pair
            || first.utterance_id >= second.utterance_id || first.ended > answer.started_at
            || question.offered_at != answer.offered_at
            || question.seats != [answer.seats[1], answer.seats[0]]
            || prior.utterance_id != second.utterance_id || prior.speaker != second.speaker
            || prior.topic != ExchangeTopic::Conversation || prior.text != second.text
        {
            return None;
        }
        Some((first.speaker, second.speaker, open))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{admit, seated, speak};

    const IDS: [u32; 2] = [17, 32];
    const ASK: f64 = 584. + RESPONSE_S;

    // Let the native topic selector reach Again in a single uninterrupted visit.
    fn at_return(reverse: bool) -> (DialogueDirector, [DialogueActorInput; 2]) {
        at_return_after(reverse, false)
    }

    fn at_return_after(reverse: bool, reverse_quiet: bool) -> (DialogueDirector, [DialogueActorInput; 2]) {
        let mut pair = seated();
        if reverse {
            pair.swap(0, 1);
        }
        for actor in &mut pair {
            actor.personality.sociability = 0.8;
            actor.daily_energy = Some(0.75);
        }
        let mut d = DialogueDirector::new(42);
        for now in [0., 132., 285., 442.] {
            let order = if reverse_quiet && now == 442. { [pair[1], pair[0]] } else { pair };
            admit(&mut d, &order, now, 900. - now);
            let due = speak(&mut d, &order, now + RESPONSE_S);
            let end = speak(&mut d, &order, due);
            d.step_exchange_only(&order, [0.; 3], end);
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
        }
        admit(&mut d, &pair, 584., 316.);
        assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, Topic::Again);
        (d, pair)
    }

    #[test]
    fn returning_arrival_acknowledges_the_real_roles_without_promising_another_visit() {
        for reverse in [false, true] {
            let mut pair = seated();
            if reverse {
                pair.swap(0, 1);
            }
            let [a, b] = pair.map(|actor| actor.citizen_id);
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., 900.);
            let due = speak(&mut d, &pair, RESPONSE_S);
            let end = speak(&mut d, &pair, due);
            d.step_exchange_only(&pair, [0.; 3], end);
            admit(&mut d, &pair, 132., 768.);
            assert!(!d.recognize_earlier_interest(a, b, 0., 17, 32, false));
            assert!(!d.recognize_earlier_interest(a, b, 1., 17, 32, true));
            assert!(!d.recognize_earlier_interest(b, a, 0., 17, 32, true));
            assert!(d.recognize_earlier_interest(a, b, 0., 17, 32, true));
            let due = speak(&mut d, &pair, 132. + RESPONSE_S);
            let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(first.text.contains("you asked"), reverse);
            let opening = first.utterance_id;
            let end = speak(&mut d, &pair, due);
            let second = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(second.text.contains("you asked"), !reverse);
            let spoken = [opening, second.utterance_id];
            d.step_exchange_only(&pair, [0.; 3], end);
            assert_eq!(d.completed_lounge_topic([a, b], 0., spoken), Some("arrival"));
            assert_eq!(d.completed_return_interest([a, b], 0.), None);
            assert_eq!(d.stats.exchange_model_turns, 0);
            for now in [285., 442.] {
                admit(&mut d, &pair, now, 900. - now);
                let due = speak(&mut d, &pair, now + RESPONSE_S);
                let end = speak(&mut d, &pair, due);
                d.step_exchange_only(&pair, [0.; 3], end);
            }
            admit(&mut d, &pair, 584., 316.);
            assert!(!d.recognize_earlier_interest(a, b, 0., 17, 32, true));
            assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, Topic::Again);
        }
    }

    #[test]
    fn returning_chat_recognizes_an_accepted_pause_or_the_previous_speakers_role() {
        for (reverse_quiet, asked, expected) in [
            (true, 17, "I like that we can sit quietly. Want to meet again?"),
            (false, 17, "I'm glad we met again. Want to do this another time?"),
            (false, 32, "I'm glad you asked last time. Want to meet again?"),
        ] {
            let (mut d, pair) = at_return_after(false, reverse_quiet);
            let replied = if asked == 17 { 32 } else { 17 };
            assert!(!d.recognize_earlier_interest(17, 32, 0., asked, replied, false));
            assert!(!d.recognize_earlier_interest(17, 32, 1., asked, replied, true));
            assert!(!d.recognize_earlier_interest(17, 32, 0., asked, 49, true));
            assert!(d.recognize_earlier_interest(17, 32, 0., asked, replied, true));
            assert!(!d.recognize_earlier_interest(17, 32, 0., asked, replied, true));
            let due = speak(&mut d, &pair, ASK);
            let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(first.text, expected);
            let question = first.utterance_id;
            let end = speak(&mut d, &pair, due);
            let answer = d.exchanges[&(17, 32)].playing.as_ref().unwrap().utterance_id;
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
            d.step_exchange_only(&pair, [0.; 3], end);
            assert_eq!(d.completed_lounge_topic(IDS, 0., [question, answer]), Some("again"));
            assert_eq!(d.completed_return_interest(IDS, 0.), Some((17, 32, true)));
            assert_eq!(d.stats.exchange_model_turns, 0);
        }
    }

    #[test]
    fn returning_chat_never_inherits_a_yes_or_reopens_a_cut() {
        for interrupted in [false, true] {
            let (mut d, mut pair) = at_return_after(true, true);
            assert!(d.recognize_earlier_interest(32, 17, 0., 17, 32, true));
            let due = speak(&mut d, &pair, ASK);
            pair[1].schedule_pressure = 0.9;
            let end = speak(&mut d, &pair, due);
            assert_eq!(d.exchanges[&(17, 32)].playing.as_ref().unwrap().text, "Maybe. Let's see.");
            if interrupted {
                assert!(d.interrupt_exchange(17, due + 0.1));
                assert_eq!(d.completed_return_interest(IDS, 0.), None);
            } else {
                d.step_exchange_only(&pair, [0.; 3], end);
                assert_eq!(d.completed_return_interest(IDS, 0.), Some((32, 17, false)));
            }
        }
    }

    #[test]
    fn return_interest_requires_both_finished_turns_in_the_actual_speaking_order() {
        for reverse in [false, true] {
            let (mut d, pair) = at_return(reverse);
            d.step_exchange_only(&pair, [0.; 3], 584.1);
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
            let due = speak(&mut d, &pair, ASK);
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
            let end = speak(&mut d, &pair, due);
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
            d.step_exchange_only(&pair, [0.; 3], end);
            let result = Some((pair[0].citizen_id, pair[1].citizen_id, true));
            assert_eq!(d.completed_return_interest(IDS, 0.), result);
            assert_eq!(d.completed_return_interest([32, 17], 0.), result);
            assert_eq!(d.completed_return_interest(IDS, 1.), None);
            assert_eq!(d.completed_return_interest([17, 17], 0.), None);
            assert_eq!(d.completed_return_interest([17, 49], 0.), None);
            admit(&mut d, &pair, 730., 170.);
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
            let due = speak(&mut d, &pair, 730. + RESPONSE_S);
            let end = speak(&mut d, &pair, due);
            d.step_exchange_only(&pair, [0.; 3], end);
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
        }
    }

    #[test]
    fn return_interest_keeps_maybe_distinct_from_a_missing_reply() {
        for condition in 0..4 {
            let (mut d, mut pair) = at_return(false);
            let due = speak(&mut d, &pair, ASK);
            match condition {
                0 => pair[1].daily_energy = Some(0.2),
                1 => pair[1].emotion.stress = 0.8,
                2 => pair[1].schedule_pressure = 0.9,
                _ => pair[1].personality.sociability = 0.35,
            }
            let end = speak(&mut d, &pair, due);
            assert_eq!(d.exchanges[&(17, 32)].playing.as_ref().unwrap().text, "Maybe. Let's see.");
            d.step_exchange_only(&pair, [0.; 3], end);
            assert_eq!(d.completed_return_interest(IDS, 0.), Some((17, 32, false)));
        }
    }

    #[test]
    fn return_interest_excludes_a_cut_question_gap_or_answer() {
        for stage in 0..3 {
            let (mut d, pair) = at_return(false);
            let due = speak(&mut d, &pair, ASK);
            let interrupted = match stage {
                0 => ASK + 0.1,
                1 => due - 0.05,
                _ => {
                    speak(&mut d, &pair, due);
                    due + 0.1
                }
            };
            assert!(d.interrupt_exchange(17, interrupted));
            d.step_exchange_only(&pair, [0.; 3], due + 10.);
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
        }
    }

    #[test]
    fn return_interest_rejects_unverified_playback_on_either_side() {
        let changes: [fn(&mut DialogueEvent); 7] = [
            |e| { e.text.pop(); },
            |e| e.est_duration_s *= 0.5,
            |e| e.pre_authored_by_llm = true,
            |e| e.lookahead_prebuffer = true,
            |e| e.interrupt_speaker = true,
            |e| e.turn_index = 1 - e.turn_index,
            |e| e.listener_id = Some(e.speaker_id),
        ];
        for change in changes {
            for first in [false, true] {
                let (mut d, pair) = at_return(false);
                let due = speak(&mut d, &pair, ASK);
                if first {
                    change(d.exchanges.get_mut(&(17, 32)).unwrap().playing.as_mut().unwrap());
                }
                let end = speak(&mut d, &pair, due);
                if !first {
                    change(d.exchanges.get_mut(&(17, 32)).unwrap().playing.as_mut().unwrap());
                }
                d.step_exchange_only(&pair, [0.; 3], end);
                assert_eq!(d.completed_return_interest(IDS, 0.), None);
            }
        }
    }

    #[test]
    fn return_interest_does_not_cross_seats_or_venues() {
        for moved in [true, false] {
            let (mut d, mut pair) = at_return(false);
            let due = speak(&mut d, &pair, ASK);
            if moved {
                pair[1].pos[0] += 0.1;
            } else {
                for actor in &mut pair {
                    actor.venue_id = Some(5);
                }
            }
            let end = speak(&mut d, &pair, due);
            d.step_exchange_only(&pair, [0.; 3], end);
            assert_eq!(d.completed_return_interest(IDS, 0.), None);
        }
    }
}
