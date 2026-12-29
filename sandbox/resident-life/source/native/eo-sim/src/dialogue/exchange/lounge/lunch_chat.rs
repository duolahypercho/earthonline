//! A model can select a question and a disclosure policy. Only the
//! gathering supplies the diner's verified meal. Wording is entirely local.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Question {
    Where,
    Different,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
    Tell { left: bool, repeat: bool },
    Private,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dialogue::exchange) struct Chat {
    asker: u32,
    respondent: u32,
    restaurant: u32,
    question: Question,
    answer: Answer,
    venue: VenueId,
    // Bind these words to this admission, including both physical seats.
    offered_at: u64,
    seats: [[u64; 2]; 2],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Expected {
    reply: bool,
    duration: f32,
}

impl Chat {
    pub(super) fn withhold(self) -> Self {
        Self { answer: Answer::Private, ..self }
    }

    fn words(self, reply: bool) -> &'static str {
        if !reply {
            return match self.question {
                Question::Where => "Where did you end up for lunch?",
                Question::Different => "Did you try somewhere different today?",
            };
        }
        let Answer::Tell { left, repeat } = self.answer else {
            return "I'd rather not get into it.";
        };
        match (self.question, repeat, left) {
            (Question::Different, true, true) => "No, I went back to the first place on the left as you leave work.",
            (Question::Different, true, false) => "No, I went back to the first place on the right as you leave work.",
            (Question::Where, true, true) => "I went back to the first place on the left as you leave work.",
            (Question::Where, true, false) => "I went back to the first place on the right as you leave work.",
            (_, false, true) => "I ate at the first place on the left as you leave work.",
            (_, false, false) => "I ate at the first place on the right as you leave work.",
        }
    }

    fn participants(self, reply: bool) -> [u32; 2] {
        if reply { [self.respondent, self.asker] } else { [self.asker, self.respondent] }
    }

    fn seated(self, turn: &Pending, speaker: &DialogueActorInput, reply: bool) -> bool {
        let listener = &turn.actors.1;
        let [a, b] = self.participants(reply);
        turn.speaker == a && speaker.citizen_id == a && listener.citizen_id == b
            && turn.offered_at.to_bits() == self.offered_at && in_reach(speaker, listener)
            && [speaker, listener].iter().enumerate().all(|(i, actor)| {
                actor.occupied && actor.in_venue && actor.venue_id == Some(self.venue)
                    && actor.current_place_kind == PlaceKind::Bar
                    && actor.pos.map(f64::to_bits) == self.seats[if reply { 1 - i } else { i }]
                    && actor.y.is_finite() && actor.speed.abs() <= 0.08
                    && actor.held_prop == HeldPropKind::None
                    && can_linger(turn, actor) && !DialogueDirector::lounge_tired(actor)
            })
    }

    pub(super) fn line(self, turn: &Pending, speaker: &DialogueActorInput, reply: bool) -> &'static str {
        if self.seated(turn, speaker, reply) {
            self.words(reply)
        } else {
            // A changed seat or urgent need invalidates a prepared subject.
            "Maybe later."
        }
    }

    pub(super) fn expected(self, turn: &Pending, reply: bool, venue: VenueId) -> Option<Expected> {
        let speaker = &turn.actors.0;
        if venue != self.venue || !self.seated(turn, speaker, reply)
            || turn.topic != ExchangeTopic::Conversation || turn.answer.is_some()
            || turn.meeting_question.is_some() || turn.continuation.is_some()
        {
            return None;
        }
        Some(Expected {
            reply,
            duration: estimate_speech_duration_s(self.words(reply), turn.voice.speaking_rate, speaker.emotion.arousal),
        })
    }

    pub(super) fn matches_playback(self, expected: Expected, event: &DialogueEvent) -> bool {
        let [speaker, listener] = self.participants(expected.reply);
        let end = event.started_at_s + f64::from(event.est_duration_s);
        event.exchange && event.topic == DialogueTopic::SmallTalk
            && !event.lookahead_prebuffer && !event.interrupt_speaker && !event.pre_authored_by_llm
            && event.utterance_id > 0 && event.turn_index == u8::from(expected.reply)
            && event.speaker_id == speaker && event.listener_id == Some(listener)
            && event.text == self.words(expected.reply) && event.est_duration_s == expected.duration
            && event.est_duration_s > 0. && event.started_at_s >= f64::from_bits(self.offered_at)
            && end.is_finite()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{admit, seated, speak};

    const IDS: [u32; 2] = [17, 32];

    fn offered() -> (DialogueDirector, [DialogueActorInput; 2]) {
        let pair = seated();
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        (d, pair)
    }

    fn current(d: &DialogueDirector) -> &DialogueEvent {
        d.exchanges[&(17, 32)].playing.as_ref().unwrap()
    }

    #[test]
    fn lunch_chat_receipt_requires_a_completed_reciprocal_pair_in_member_order() {
        for (reverse, topic, answer, side, repeat, expected) in [
            (false, "where", "tell", "left", false, "I ate at the first place on the left as you leave work."),
            (true, "different", "tell", "right", true, "No, I went back to the first place on the right as you leave work."),
            (false, "different", "tell", "right", false, "I ate at the first place on the right as you leave work."),
            (true, "where", "private", "left", true, "I'd rather not get into it."),
        ] {
            let mut pair = seated();
            if reverse { pair.swap(0, 1); }
            let [a, b] = pair.map(|actor| actor.citizen_id);
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., 900.);
            assert!(d.allow_lunch_chat(a, b, 0., topic, answer, 89, side, repeat));
            assert!(!d.allow_lunch_chat(a, b, 0., topic, answer, 90, side, repeat));
            d.prefer_fresh_lounge_topic(a, b, 0., "check_in");
            let due = speak(&mut d, &pair, RESPONSE_S);
            let first = current(&d);
            assert_eq!(first.text, if topic == "where" {
                "Where did you end up for lunch?"
            } else {
                "Did you try somewhere different today?"
            });
            let question = first.utterance_id;
            assert!(d.completed_lunch_chat([a, b], 0., [question, 0]).is_none());
            let end = speak(&mut d, &pair, due);
            let second = current(&d);
            assert_eq!(second.text, expected);
            let response = second.utterance_id;
            let spoken = [question, response];
            assert!(d.completed_lunch_chat([a, b], 0., spoken).is_none());
            d.step_exchange_only(&pair, [0.; 3], end);
            assert_eq!(d.completed_lounge_topic([a, b], 0., spoken), Some("lunch_chat"));
            let receipt = Some((a, b, 89, answer == "tell"));
            assert_eq!(d.completed_lunch_chat([a, b], 0., spoken), receipt);
            assert_eq!(d.completed_lunch_chat([b, a], 0., [response, question]), receipt);
            assert_eq!(d.completed_lunch_chat([b, a], 0., spoken), None);
            assert_eq!(d.completed_lunch_chat([a, b], 1., spoken), None);
            assert_eq!(d.completed_lunch_chat([a, b], 0., [question, 0]), None);
            assert_eq!(d.completed_lunch_chat([a, 49], 0., spoken), None);
            assert_eq!(d.stats.exchange_model_turns, 0);
            admit(&mut d, &pair, 120., 780.);
            assert!(!d.allow_lunch_chat(a, b, 0., "where", "tell", 90, "left", false));
            assert_eq!(d.completed_lunch_chat([a, b], 0., spoken), None);
        }
    }

    #[test]
    fn lunch_chat_invalid_ballots_leave_the_ordinary_turn_available() {
        let (mut d, pair) = offered();
        let first = d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic;
        for (topic, answer, place, side) in [
            ("pass", "tell", 89, "left"), ("where", "pass", 89, "left"),
            ("different", "private", 89, "unknown"), ("where", "tell", crate::output::ID_NONE, "left"),
        ] {
            assert!(!d.allow_lunch_chat(17, 32, 0., topic, answer, place, side, false));
        }
        assert!(!d.allow_lunch_chat(32, 17, 0., "where", "tell", 89, "left", false));
        assert!(!d.allow_lunch_chat(17, 32, 1., "where", "tell", 89, "left", false));
        assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, first);
        assert!(d.accept_meeting_draft(&pair[0], &pair[1], ExchangeLine {
            speaker: 17, listener: 32, line: "How are you feeling?".into(), source_utterance: None,
        }));
        assert!(!d.allow_lunch_chat(17, 32, 0., "where", "tell", 89, "left", false));
        d.step_exchange_only(&pair, [0.; 3], RESPONSE_S);
        assert_eq!(current(&d).text, "How are you feeling?");
        assert!(current(&d).pre_authored_by_llm);
    }

    #[test]
    fn lunch_chat_cannot_replace_urgent_recovery_or_closing_speech() {
        for case in 0..5 {
            let mut pair = seated();
            let mut d = DialogueDirector::new(42);
            match case {
                0 => pair[1].daily_energy = Some(0.2),
                1 => pair[0].emotion.stress = 0.9,
                2 => pair[1].schedule_pressure = 0.9,
                3 => pair[0].occupied = false,
                _ => {}
            }
            admit(&mut d, &pair, 0., if case == 4 { 45. } else { 900. });
            assert!(!d.allow_lunch_chat(17, 32, 0., "where", "tell", 89, "left", false));
        }
        let (mut d, pair) = offered();
        speak(&mut d, &pair, RESPONSE_S);
        assert!(d.interrupt_exchange(17, RESPONSE_S + 0.1));
        admit(&mut d, &pair, 15., 885.);
        assert!(!d.allow_lunch_chat(17, 32, 0., "where", "tell", 89, "left", false));
    }

    #[test]
    fn lunch_chat_never_promotes_a_cut_or_truncated_turn() {
        for stage in 0..3 {
            let (mut d, pair) = offered();
            assert!(d.allow_lunch_chat(17, 32, 0., "where", "tell", 89, "left", false));
            let due = speak(&mut d, &pair, RESPONSE_S);
            let first = current(&d).utterance_id;
            let mut second = 0;
            let at = match stage {
                0 => RESPONSE_S + 0.1,
                1 => due - 0.01,
                _ => {
                    speak(&mut d, &pair, due);
                    second = current(&d).utterance_id;
                    due + 0.1
                }
            };
            assert!(d.interrupt_exchange(32, at));
            assert_eq!(d.completed_lunch_chat(IDS, 0., [first, second]), None);
            admit(&mut d, &pair, 120., 780.);
            assert!(!d.allow_lunch_chat(17, 32, 0., "where", "tell", 89, "left", false));
        }
        let (mut d, pair) = offered();
        assert!(d.allow_lunch_chat(17, 32, 0., "where", "tell", 89, "left", false));
        let due = speak(&mut d, &pair, RESPONSE_S);
        let first = current(&d).utterance_id;
        let end = speak(&mut d, &pair, due);
        let second = current(&d).utterance_id;
        d.exchanges.get_mut(&(17, 32)).unwrap().playing.as_mut().unwrap().est_duration_s *= 0.5;
        d.step_exchange_only(&pair, [0.; 3], end);
        assert_eq!(d.completed_lounge_topic(IDS, 0., [first, second]), None);
        assert_eq!(d.completed_lunch_chat(IDS, 0., [first, second]), None);
    }

    #[test]
    fn lunch_chat_withholds_details_if_a_seat_or_eligibility_changes() {
        for changed in 0..3 {
            let (mut d, mut pair) = offered();
            assert!(d.allow_lunch_chat(17, 32, 0., "where", "tell", 89, "left", false));
            let due = speak(&mut d, &pair, RESPONSE_S);
            let first = current(&d).utterance_id;
            match changed {
                0 => pair[1].pos[0] += 0.1,
                1 => pair[0].occupied = false,
                _ => pair[1].schedule_pressure = 0.9,
            }
            let end = speak(&mut d, &pair, due);
            let second = current(&d).utterance_id;
            assert_eq!(current(&d).text, "Maybe later.");
            d.step_exchange_only(&pair, [0.; 3], end);
            assert_eq!(d.completed_lunch_chat(IDS, 0., [first, second]), None);
        }
    }
}

impl DialogueDirector {
    /// Replace only a fresh, casual admission. Silence or a failed ballot
    /// leaves the original turn intact, including any already bound words.
    pub(crate) fn allow_lunch_chat(
        &mut self, a: u32, b: u32, start: f64, topic: &str, reply: &str,
        place: u32, side: &str, repeat: bool,
    ) -> bool {
        let question = match topic {
            "where" => Question::Where,
            "different" => Question::Different,
            _ => return false,
        };
        let left = match side {
            "left" => true,
            "right" => false,
            _ => return false,
        };
        let answer = match reply {
            "tell" => Answer::Tell { left, repeat },
            "private" => Answer::Private,
            _ => return false,
        };
        if a == b || !start.is_finite() || place == crate::output::ID_NONE {
            return false;
        }
        let Some(exchange) = self.exchanges.get_mut(&canonical_pair(a, b)) else { return false };
        let Some(visit) = &exchange.lounge else { return false };
        if !exchange.resident_audience || exchange.index != 0 || exchange.playing.is_some()
            || exchange.prior.is_some() || exchange.unanswered.is_some() || exchange.pending.len() != 2
            || visit.start != start || visit.playing.is_some() || visit.cut.is_some()
            || visit.lunch_chat_started
        {
            return false;
        }
        let first = &exchange.pending[0];
        let second = &exchange.pending[1];
        let Some(opening) = first.lounge else { return false };
        let revision = Some((first.offered_at.to_bits(), ExchangeTopic::Conversation));
        if !matches!(opening.topic, Topic::CheckIn | Topic::Arrival | Topic::ReturningArrival { .. }
            | Topic::Comfort | Topic::Quiet)
            || opening.remaining <= 60. || self.last_time > first.offered_at
            || exchange.seen != [revision; 2] || first.speaker != a || second.speaker != b
            || second.lounge.is_some() || first.actors.0.pos == second.actors.0.pos
            || !exchange.pending.iter().all(|turn| {
                let actor = &turn.actors.0;
                turn.topic == ExchangeTopic::Conversation && turn.item.is_empty()
                    && turn.offered_at == first.offered_at && turn.seated_at_offer(actor)
                    && turn.answer.is_none() && turn.meeting_question.is_none()
                    && turn.continuation.is_none() && turn.staged_reply.is_none()
                    && turn.draft_source.is_none() && turn.ticket.is_none()
                    && turn.reply_owner.is_none() && turn.respond_by.is_none()
                    && turn.retry_until.is_none() && turn.prepared.is_none()
            })
        {
            return false;
        }
        let chat = Chat {
            asker: a, respondent: b, restaurant: place, question, answer, venue: visit.venue,
            offered_at: first.offered_at.to_bits(),
            seats: [first.actors.0.pos.map(f64::to_bits), second.actors.0.pos.map(f64::to_bits)],
        };
        if !chat.seated(first, &first.actors.0, false) || !chat.seated(second, &second.actors.0, true)
            || !visit.fresh_reply(chat.words(false)) || !visit.fresh_reply(chat.words(true))
        {
            return false;
        }
        exchange.pending[0].lounge = Some(Turn { topic: Topic::LunchChat(chat), ..opening });
        true
    }

    /// This is a private planner receipt. A soft refusal never gives the
    /// asker the respondent's restaurant, even though we can verify its ID.
    pub(crate) fn completed_lunch_chat(
        &self, ids: [u32; 2], start: f64, spoken: [u64; 2],
    ) -> Option<(u32, u32, u32, bool)> {
        if self.completed_lounge_topic(ids, start, spoken) != Some("lunch_chat") {
            return None;
        }
        let exchange = self.exchanges.get(&canonical_pair(ids[0], ids[1]))?;
        let visit = exchange.lounge.as_ref()?;
        let (first, second) = visit.completed_pair()?;
        let Topic::LunchChat(chat) = first.topic else { return None };
        let prior = exchange.prior.as_ref()?;
        if !visit.matches(chat.venue, start) || visit.cut.is_some() || visit.playing.is_some()
            || first.speaker != chat.asker || second.speaker != chat.respondent
            || first.text != chat.words(false) || second.text != chat.words(true)
            || first.ended >= second.ended || prior.utterance_id != second.utterance_id
            || prior.speaker != second.speaker || prior.topic != ExchangeTopic::Conversation
            || prior.text != second.text
        {
            return None;
        }
        Some((chat.asker, chat.respondent, chat.restaurant, matches!(chat.answer, Answer::Tell { .. })))
    }
}
