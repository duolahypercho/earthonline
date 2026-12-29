//! A private lunch observation, shared only by the diner who made it.
//! The restaurant ID identifies the source, not the room where they speak.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dialogue::exchange) struct Account {
    pub(super) speaker: u32,
    listener: u32,
    restaurant: u32,
    venue: VenueId,
    left: bool,
    alternative: bool,
    reaction: Reaction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reaction {
    Default,
    Sympathy,
    Thanks,
    Ask(u64),
    AteAcross(u64, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dialogue::exchange) struct Followup {
    account: Account,
    question: u64,
    outcome: Outcome,
    diner_first: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Returned,
    Arrived,
    Paid,
    Finished,
}

impl Followup {
    pub(super) fn line(self, reply: bool) -> &'static str {
        if reply == self.diner_first {
            if reply { "Thanks for the heads-up." } else { "So, about lunch..." }
        } else {
            match self.outcome {
                Outcome::Returned => "I ended up back at work.",
                Outcome::Arrived => "I got there, then headed back to work.",
                Outcome::Paid => "I paid for lunch there, then went back to work.",
                Outcome::Finished => "I had lunch there, then went back to work.",
            }
        }
    }

    pub(super) fn matches_playback(self, event: &DialogueEvent) -> bool {
        let (speaker, listener) = if (event.turn_index == 0) == self.diner_first {
            (self.account.speaker, self.account.listener)
        } else {
            (self.account.listener, self.account.speaker)
        };
        event.exchange && !event.pre_authored_by_llm && event.topic == DialogueTopic::SmallTalk
            && !event.lookahead_prebuffer && !event.interrupt_speaker
            && event.utterance_id > self.question && event.turn_index <= 1
            && event.speaker_id == speaker && event.listener_id == Some(listener)
            && event.text == self.line(event.turn_index == 1)
    }
}

impl Account {
    pub(super) fn opener(self) -> &'static str {
        match (self.left, self.alternative) {
            (true, false) => "The first restaurant on the left as you leave work was closed at lunch.",
            (false, false) => "The first restaurant on the right as you leave work was closed at lunch.",
            (true, true) => "The first restaurant on the left as you leave work was closed at lunch. I went somewhere else.",
            (false, true) => "The first restaurant on the right as you leave work was closed at lunch. I went somewhere else.",
        }
    }

    pub(super) fn reply(self) -> &'static str {
        match self.reaction {
            Reaction::AteAcross(..) if self.left => return "Oh, I had lunch at the first one on the right.",
            Reaction::AteAcross(..) => return "Oh, I had lunch at the first one on the left.",
            Reaction::Thanks => return "Thanks for the heads-up.",
            Reaction::Ask(_) if self.alternative => return "How did that go?",
            Reaction::Ask(_) => return "Did you find somewhere else?",
            Reaction::Default | Reaction::Sympathy => {}
        }
        if self.alternative {
            "Oh, that's frustrating. I'm glad you had another option."
        } else {
            "Oh, that's frustrating. Sorry you had to deal with that."
        }
    }

    pub(super) fn matches_playback(self, event: &DialogueEvent) -> bool {
        if !event.exchange || event.pre_authored_by_llm || event.topic != DialogueTopic::SmallTalk {
            return false;
        }
        match event.turn_index {
            0 => event.speaker_id == self.speaker && event.listener_id == Some(self.listener)
                && event.text == self.opener(),
            1 => event.speaker_id == self.listener && event.listener_id == Some(self.speaker)
                && event.text == self.reply(),
            _ => false,
        }
    }
}

impl DialogueDirector {
    /// Replace an ordinary opening in the current two-turn admission. The
    /// gathering supplies the verified restaurant and order of speakers.
    pub(crate) fn allow_lunch_account(
        &mut self, a: u32, b: u32, start: f64, place: u32, side: &str, alternative: bool,
    ) -> bool {
        let left = match side {
            "left" => true,
            "right" => false,
            _ => return false,
        };
        if place == crate::output::ID_NONE {
            return false;
        }
        let Some((first, opening, venue)) = self.lunch_turn(a, b, start) else { return false };
        let account = Account {
            speaker: a, listener: b, restaurant: place, venue, left, alternative,
            reaction: Reaction::Default,
        };
        first.lounge = Some(Turn { topic: Topic::Lunch(account), ..opening });
        true
    }

    /// A seat shortage and a closure share the same physical and timing
    /// checks. Neither may replace a prepared or urgent exchange.
    pub(super) fn lunch_turn(
        &mut self, a: u32, b: u32, start: f64,
    ) -> Option<(&mut Pending, Turn, VenueId)> {
        if a == b || !start.is_finite() {
            return None;
        }
        let chat = self.exchanges.get_mut(&canonical_pair(a, b))?;
        let visit = chat.lounge.as_ref()?;
        if !chat.resident_audience || chat.index != 0 || chat.playing.is_some()
            || chat.prior.is_some() || chat.unanswered.is_some() || chat.pending.len() != 2
            || visit.start != start || visit.playing.is_some() || visit.cut.is_some()
            || visit.lunch_speakers.contains(&a)
        {
            return None;
        }
        let first = &chat.pending[0];
        let second = &chat.pending[1];
        let revision = Some((first.offered_at.to_bits(), ExchangeTopic::Conversation));
        let opening = first.lounge?;
        if !matches!(opening.topic, Topic::CheckIn | Topic::Arrival | Topic::ReturningArrival { .. }
            | Topic::Comfort | Topic::Quiet)
            || opening.remaining <= 60. || self.last_time > first.offered_at
            || chat.seen != [revision; 2] || first.speaker != a || second.speaker != b
            || first.actors.1.citizen_id != b || second.actors.1.citizen_id != a
            || second.lounge.is_some() || !in_reach(&first.actors.0, &second.actors.0)
            || !chat.pending.iter().all(|turn| {
                let actor = &turn.actors.0;
                turn.topic == ExchangeTopic::Conversation && turn.item.is_empty()
                    && turn.offered_at == first.offered_at && actor.occupied
                    && actor.venue_id == Some(visit.venue) && turn.seated_at_offer(actor)
                    && can_linger(turn, actor)
                    && turn.answer.is_none() && turn.meeting_question.is_none()
                    && turn.continuation.is_none() && turn.staged_reply.is_none()
                    && turn.draft_source.is_none() && turn.ticket.is_none()
                    && turn.reply_owner.is_none() && turn.respond_by.is_none()
                    && turn.retry_until.is_none() && turn.prepared.is_none()
            })
        {
            return None;
        }
        Some((&mut chat.pending[0], opening, visit.venue))
    }

    /// Query only completed speech. The listener's response is optional:
    /// an interruption during their turn cannot undo an already heard fact.
    pub(crate) fn heard_lunch_account(
        &self, a: u32, b: u32, start: f64, place: u32,
    ) -> Option<u64> {
        let chat = self.exchanges.get(&canonical_pair(a, b))?;
        let visit = chat.lounge.as_ref()?;
        visit.heard.iter().find_map(|line| {
            let Topic::Lunch(account) = line.topic else { return None };
            (!line.reply && line.speaker == a && line.listener == Some(b)
                && account.speaker == a && account.listener == b && account.restaurant == place
                && visit.matches(account.venue, start) && line.text == account.opener())
                .then_some(line.utterance_id)
        })
    }

    /// The listener's ballot can alter only the next unprepared turn
    /// after the exact disclosure has finished. No speculative reply
    /// can become a receipt, and an expired answer cannot replace speech.
    pub(crate) fn allow_lunch_reaction(
        &mut self, a: u32, b: u32, start: f64, place: u32, source: u64, choice: &str,
    ) -> bool {
        let reaction = match choice {
            "ask" => Reaction::Ask(source),
            "thanks" => Reaction::Thanks,
            "sympathy" => Reaction::Sympathy,
            _ => return false,
        };
        self.apply_lunch_reply(a, b, start, place, source, reaction)
    }

    /// The caller has checked the listener's own completed lunch and the
    /// unambiguous opposite frontage. Free text cannot introduce this claim.
    pub(crate) fn allow_lunch_across(
        &mut self, a: u32, b: u32, start: f64, place: u32, source: u64, other: u32,
    ) -> bool {
        if other == place || other == crate::output::ID_NONE {
            return false;
        }
        self.apply_lunch_reply(a, b, start, place, source, Reaction::AteAcross(source, other))
    }

    fn apply_lunch_reply(
        &mut self, a: u32, b: u32, start: f64, place: u32, source: u64, reaction: Reaction,
    ) -> bool {
        if self.heard_lunch_account(a, b, start, place) != Some(source) {
            return false;
        }
        let Some(chat) = self.exchanges.get_mut(&canonical_pair(a, b)) else { return false };
        if !chat.resident_audience || chat.index != 1 || chat.playing.is_some()
            || chat.pending.len() != 1 || self.last_time >= chat.next_at
        {
            return false;
        }
        let turn = &mut chat.pending[0];
        let Some(line) = &mut turn.lounge else { return false };
        let Topic::Lunch(account) = &mut line.topic else { return false };
        if account.speaker != a || account.listener != b || account.restaurant != place
            || account.reaction != Reaction::Default || turn.speaker != b
            || turn.actors.1.citizen_id != a || turn.prepared.is_some() || turn.answer.is_some()
            || turn.ticket.is_some() || turn.continuation.is_some()
            || !chat.prior.as_ref().is_some_and(|prior| prior.utterance_id == source
                && prior.speaker == a && prior.text == account.opener())
        {
            return false;
        }
        account.reaction = reaction;
        true
    }

    pub(crate) fn heard_lunch_question(
        &self, a: u32, b: u32, start: f64, place: u32, source: u64,
    ) -> Option<u64> {
        self.heard_lunch_response(a, b, start, place, source, Reaction::Ask(source))
    }

    pub(crate) fn heard_lunch_across(
        &self, a: u32, b: u32, start: f64, place: u32, source: u64, other: u32,
    ) -> Option<u64> {
        self.heard_lunch_response(a, b, start, place, source, Reaction::AteAcross(source, other))
    }

    fn heard_lunch_response(
        &self, a: u32, b: u32, start: f64, place: u32, source: u64, reaction: Reaction,
    ) -> Option<u64> {
        let chat = self.exchanges.get(&canonical_pair(a, b))?;
        let visit = chat.lounge.as_ref()?;
        let question = visit.heard.last()?;
        let Topic::Lunch(account) = question.topic else { return None };
        (question.reply && question.speaker == b && question.listener == Some(a)
            && account.speaker == a && account.listener == b && account.restaurant == place
            && account.reaction == reaction && question.text == account.reply()
            && question.utterance_id > source && visit.matches(account.venue, start)
            && self.heard_lunch_account(a, b, start, place) == Some(source))
            .then_some(question.utterance_id)
    }

    /// A follow-up uses the ordinary admission and its chosen speaker.
    /// Only the original diner can give the answer, on either turn.
    pub(crate) fn allow_lunch_followup(
        &mut self, a: u32, b: u32, start: f64, place: u32, source: u64, paid: bool,
    ) -> bool {
        self.lunch_answer(a, b, start, place, source, paid.then_some(Outcome::Paid))
    }

    pub(crate) fn allow_finished_lunch_followup(
        &mut self, a: u32, b: u32, start: f64, place: u32, source: u64,
    ) -> bool {
        self.lunch_answer(a, b, start, place, source, Some(Outcome::Finished))
    }

    fn lunch_answer(
        &mut self, a: u32, b: u32, start: f64, place: u32, source: u64, meal: Option<Outcome>,
    ) -> bool {
        let Some(question) = self.heard_lunch_question(a, b, start, place, source) else { return false };
        let Some(chat) = self.exchanges.get_mut(&canonical_pair(a, b)) else { return false };
        let Some(visit) = chat.lounge.as_ref() else { return false };
        let Some(heard) = visit.heard.last() else { return false };
        let Topic::Lunch(account) = heard.topic else { return false };
        // A prompt answer normally arrives inside the director's ordinary
        // reply context. Start a new two-turn admission only if that context
        // is precisely the finished question, never an unrelated remark.
        let fresh = chat.index == 0 && chat.prior.is_none();
        let continuing = chat.index == 2 && chat.prior.as_ref().is_some_and(|prior| {
            prior.speaker == b && prior.topic == ExchangeTopic::Conversation
                && prior.utterance_id == question && prior.text == heard.text
        });
        if !chat.resident_audience || !(fresh || continuing) || chat.pending.len() != 2
            || chat.playing.is_some() || chat.unanswered.is_some()
            || visit.cut.is_some() || (meal.is_some() && !account.alternative)
            || chat.pending[0].offered_at < heard.ended
            || chat.seen != [Some((chat.pending[0].offered_at.to_bits(), ExchangeTopic::Conversation)); 2]
            || !matches!((chat.pending[0].speaker, chat.pending[1].speaker),
                (x, y) if (x, y) == (a, b) || (x, y) == (b, a))
            || chat.pending[0].actors.0.pos == chat.pending[1].actors.0.pos
            || !in_reach(&chat.pending[0].actors.0, &chat.pending[1].actors.0)
            || chat.pending.iter().any(|turn| {
                !turn.seated_at_offer(&turn.actors.0) || !can_linger(turn, &turn.actors.0)
                    || !turn.actors.0.occupied || turn.actors.0.venue_id != Some(visit.venue)
                    || turn.actors.1.citizen_id != (if turn.speaker == a { b } else { a })
                    || turn.offered_at != chat.pending[0].offered_at || self.last_time > turn.offered_at
                    || turn.continuation.is_some() || turn.prepared.is_some()
                    || turn.answer.is_some() || turn.ticket.is_some() || turn.meeting_question.is_some()
                    || turn.draft_source.is_some() || turn.staged_reply.is_some()
                    || turn.reply_owner.is_some() || turn.respond_by.is_some() || turn.retry_until.is_some()
            })
        {
            return false;
        }
        let diner_first = chat.pending[0].speaker == a;
        let Some(line) = &mut chat.pending[0].lounge else { return false };
        if line.remaining <= 60. || matches!(line.topic, Topic::Recovery(_) | Topic::Lunch(_)
            | Topic::LunchSwitch(_) | Topic::LunchFollowup(_) | Topic::LunchChat(_)
            | Topic::Extension(_) | Topic::Leaving | Topic::Thanks)
        {
            return false;
        }
        let outcome = meal.unwrap_or(if account.alternative { Outcome::Arrived } else { Outcome::Returned });
        line.topic = Topic::LunchFollowup(Followup { account, question, outcome, diner_first });
        chat.index = 0;
        chat.prior = None;
        true
    }

    /// Only the diner's delivered answer counts. The other speaker's
    /// acknowledgment can be cut without erasing a completed answer.
    pub(crate) fn heard_lunch_followup(
        &self, a: u32, b: u32, start: f64, place: u32, source: u64, question: u64,
    ) -> Option<u64> {
        let visit = self.exchanges.get(&canonical_pair(a, b))?.lounge.as_ref()?;
        visit.heard.iter().find_map(|line| {
            let Topic::LunchFollowup(f) = line.topic else { return None };
            let account = f.account;
            (visit.matches(account.venue, start) && account.restaurant == place
                && account.speaker == a && account.listener == b
                && account.reaction == Reaction::Ask(source) && f.question == question
                && line.utterance_id > question && line.speaker == a && line.listener == Some(b)
                && line.reply != f.diner_first && line.text == f.line(line.reply))
                .then_some(line.utterance_id)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{admit, seated, speak};

    fn disclosure(alternative: bool) -> (DialogueDirector, [DialogueActorInput; 2], u64, f64) {
        let pair = seated();
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        assert!(d.allow_lunch_account(17, 32, 0., 89, "left", alternative));
        let due = speak(&mut d, &pair, RESPONSE_S);
        let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
        let source = first.utterance_id;
        let end = first.started_at_s + f64::from(first.est_duration_s);
        assert!(!d.allow_lunch_reaction(17, 32, 0., 89, source, "ask"));
        d.step_exchange_only(&pair, [0.; 3], end);
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), Some(source));
        (d, pair, source, due)
    }

    #[test]
    fn lunch_reaction_requires_a_completed_report_and_an_unprepared_reply() {
        for (choice, wording) in [
            ("thanks", "Thanks for the heads-up."),
            ("sympathy", "Oh, that's frustrating. Sorry you had to deal with that."),
            ("ask", "Did you find somewhere else?"),
        ] {
            let (mut d, pair, id, due) = disclosure(false);
            assert!(!d.allow_lunch_reaction(32, 17, 0., 89, id, choice));
            assert!(!d.allow_lunch_reaction(17, 32, 0., 89, id + 1, choice));
            assert!(!d.allow_lunch_reaction(17, 32, 0., 90, id, choice));
            assert!(!d.allow_lunch_reaction(17, 32, 0., 89, id, "invent"));
            assert!(d.allow_lunch_reaction(17, 32, 0., 89, id, choice));
            assert!(!d.allow_lunch_reaction(17, 32, 0., 89, id, "thanks"));
            let done = speak(&mut d, &pair, due);
            let response = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!((response.speaker_id, response.listener_id), (32, Some(17)));
            assert_eq!(response.text, wording);
            let question = response.utterance_id;
            assert!(d.heard_lunch_question(17, 32, 0., 89, id).is_none());
            assert!(!d.allow_lunch_reaction(17, 32, 0., 89, id, "ask"));
            d.step_exchange_only(&pair, [0.; 3], done);
            assert_eq!(d.heard_lunch_question(17, 32, 0., 89, id), (choice == "ask").then_some(question));
            assert_eq!(d.stats.exchange_model_turns, 0);
        }
    }

    #[test]
    fn a_lunch_across_the_street_is_heard_only_after_a_complete_answer() {
        for cut in [false, true] {
            let (mut d, pair, id, due) = disclosure(false);
            assert!(!d.allow_lunch_reaction(17, 32, 0., 89, id, "share"));
            assert!(!d.allow_lunch_across(17, 32, 0., 89, id, 89));
            assert!(!d.allow_lunch_across(17, 32, 0., 89, id + 1, 98));
            assert!(d.allow_lunch_across(17, 32, 0., 89, id, 98));
            let done = speak(&mut d, &pair, due);
            let response = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(response.text, "Oh, I had lunch at the first one on the right.");
            let answer = response.utterance_id;
            assert!(d.heard_lunch_across(17, 32, 0., 89, id, 98).is_none());
            if cut {
                assert!(d.interrupt_exchange(32, due + 0.1));
            }
            d.step_exchange_only(&pair, [0.; 3], done);
            assert_eq!(d.heard_lunch_across(17, 32, 0., 89, id, 98), (!cut).then_some(answer));
            assert!(d.heard_lunch_across(17, 32, 0., 89, id, 99).is_none());
            assert!(d.heard_lunch_across(32, 17, 0., 89, id, 98).is_none());
            assert!(d.heard_lunch_question(17, 32, 0., 89, id).is_none());
            assert_eq!(d.heard_lunch_account(17, 32, 0., 89), Some(id));
        }
    }

    #[test]
    fn lunch_reaction_never_answers_an_interrupted_question() {
        let (mut d, pair, id, due) = disclosure(false);
        assert!(d.allow_lunch_reaction(17, 32, 0., 89, id, "ask"));
        speak(&mut d, &pair, due);
        assert!(d.interrupt_exchange(32, due + 0.1));
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), Some(id));
        assert!(d.heard_lunch_question(17, 32, 0., 89, id).is_none());
        admit(&mut d, &pair, 25., 875.);
        assert!(!d.allow_lunch_followup(17, 32, 0., 89, id, false));
    }

    #[test]
    fn lunch_followup_uses_the_live_question_context_once_and_never_certifies_a_cut_answer() {
        for cut in [false, true] {
            let (mut d, pair, source, due) = disclosure(true);
            assert!(d.allow_lunch_reaction(17, 32, 0., 89, source, "ask"));
            let done = speak(&mut d, &pair, due);
            let question = d.exchanges[&(17, 32)].playing.as_ref().unwrap().utterance_id;
            d.step_exchange_only(&pair, [0.; 3], done);
            let now = done + 1.;
            admit(&mut d, &pair, now, 900. - now);
            assert_eq!(d.exchanges[&(17, 32)].index, 2);
            assert!(!d.allow_finished_lunch_followup(17, 32, 0., 89, source + 1));
            assert!(d.allow_finished_lunch_followup(17, 32, 0., 89, source));
            assert!(!d.allow_finished_lunch_followup(17, 32, 0., 89, source));
            let next = speak(&mut d, &pair, now + RESPONSE_S);
            let event = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(event.turn_index, 0);
            assert_eq!(event.text, "I had lunch there, then went back to work.");
            let id = event.utterance_id;
            assert_eq!(d.heard_lunch_followup(17, 32, 0., 89, source, question), None);
            if cut {
                assert!(d.interrupt_exchange(17, now + RESPONSE_S + 0.1));
            }
            d.step_exchange_only(&pair, [0.; 3], next);
            assert_eq!(d.heard_lunch_followup(17, 32, 0., 89, source, question), (!cut).then_some(id));
            assert_eq!(d.heard_lunch_followup(17, 32, 0., 89, source, question + 1), None);
            assert_eq!(d.heard_lunch_followup(32, 17, 0., 89, source, question), None);
            assert_eq!(d.stats.exchange_model_turns, 0);
        }
    }

    #[test]
    fn lunch_reaction_answers_once_from_verified_arrival_and_payment() {
        for (visited, paid, wording) in [
            (false, false, "I ended up back at work."),
            (true, false, "I got there, then headed back to work."),
            (true, true, "I paid for lunch there, then went back to work."),
        ] {
            for reversed in [false, true] {
                let (mut d, mut pair, id, due) = disclosure(visited);
                assert!(d.allow_lunch_reaction(17, 32, 0., 89, id, "ask"));
                let done = speak(&mut d, &pair, due);
                d.step_exchange_only(&pair, [0.; 3], done);
                if reversed { pair.swap(0, 1); }
                admit(&mut d, &pair, 90., 810.);
                assert!(!d.allow_lunch_followup(17, 32, 0., 89, id + 1, paid));
                assert!(!d.allow_lunch_followup(17, 32, 1., 89, id, paid));
                if !visited {
                    assert!(!d.allow_lunch_followup(17, 32, 0., 89, id, true));
                }
                assert!(d.allow_lunch_followup(17, 32, 0., 89, id, paid));
                assert!(!d.allow_lunch_followup(17, 32, 0., 89, id, paid));
                let due = speak(&mut d, &pair, 90. + RESPONSE_S);
                let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap().clone();
                let end = speak(&mut d, &pair, due);
                let second = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
                let answer = if reversed { second } else { &first };
                assert_eq!(answer.speaker_id, 17);
                assert_eq!(answer.text, wording);
                assert!(!answer.text.contains("ate"));
                d.step_exchange_only(&pair, [0.; 3], end);
                assert_eq!(d.stats.exchange_turns, 4);
                assert_eq!(d.stats.exchange_model_turns, 0);
                assert_eq!(d.heard_lunch_account(17, 32, 0., 89), Some(id));
                admit(&mut d, &pair, 180., 720.);
                assert!(!d.allow_lunch_followup(17, 32, 0., 89, id, paid));
            }
        }
    }

    #[test]
    fn lunch_account_receipt_belongs_to_the_completed_diner_only() {
        let pair = seated();
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        assert!(!d.allow_lunch_account(32, 17, 0., 89, "left", true));
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "forward", true));
        assert!(d.allow_lunch_account(17, 32, 0., 89, "left", true));
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "right", false));
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), None);
        let reply = speak(&mut d, &pair, RESPONSE_S);
        let event = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
        let id = event.utterance_id;
        assert!(event.text.contains("left") && event.text.contains("somewhere else"));
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), None);
        let done = speak(&mut d, &pair, reply);
        let response = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
        assert_eq!(response.speaker_id, 32);
        assert!(response.text.contains("another option"));
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), Some(id));
        assert_eq!(d.heard_lunch_account(32, 17, 0., 89), None);
        assert_eq!(d.heard_lunch_account(17, 32, 0., 90), None);
        assert_eq!(d.heard_lunch_account(17, 32, 1., 89), None);
        d.step_exchange_only(&pair, [0.; 3], done);
        admit(&mut d, &pair, 90., 810.);
        assert!(!d.allow_lunch_account(17, 32, 0., 90, "right", false));
        assert!(d.interrupt_exchange(17, 90.1));
        let reversed = [pair[1], pair[0]];
        admit(&mut d, &reversed, 120., 780.);
        assert!(d.allow_lunch_account(32, 17, 0., 90, "right", false));
        let reply = speak(&mut d, &reversed, 120. + RESPONSE_S);
        let event = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
        assert!(event.text.contains("right") && !event.text.contains("somewhere else"));
        let done = speak(&mut d, &reversed, reply);
        d.step_exchange_only(&reversed, [0.; 3], done);
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), Some(id));
        assert!(d.heard_lunch_account(32, 17, 0., 90).is_some());
        admit(&mut d, &pair, 910., 900.);
        d.meeting_context(17, 32, 910., 900.);
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), None);
        assert!(d.allow_lunch_account(17, 32, 910., 89, "left", true));
    }

    #[test]
    fn lunch_account_previews_and_cuts_never_certify_playback() {
        let pair = seated();
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        assert!(d.allow_lunch_account(17, 32, 0., 89, "left", true));
        assert!(d.interrupt_exchange(17, 0.2));
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), None);
        admit(&mut d, &pair, 20., 880.);
        assert!(d.allow_lunch_account(17, 32, 0., 89, "left", true));
        let at = 20. + RESPONSE_S;
        let reply = speak(&mut d, &pair, at);
        let chat = d.exchanges.get_mut(&(17, 32)).unwrap();
        let mut preview = chat.playing.clone().unwrap();
        preview.lookahead_prebuffer = true;
        chat.lounge.as_mut().unwrap().finish(&preview, reply);
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), None);
        assert!(d.interrupt_exchange(17, at + 0.1));
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), None);
        admit(&mut d, &pair, 30., 870.);
        assert!(matches!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, Topic::Recovery(_)));
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "left", true));
    }

    #[test]
    fn lunch_account_respects_urgency_admitted_words_and_meeting_close() {
        let mut pair = seated();
        let mut d = DialogueDirector::new(42);
        pair[1].schedule_pressure = 0.9;
        admit(&mut d, &pair, 0., 900.);
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "left", false));
        pair[1].schedule_pressure = 0.3;
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        assert!(d.accept_meeting_draft(&pair[0], &pair[1], ExchangeLine {
            speaker: 17, listener: 32, line: "How's it going?".into(), source_utterance: None,
        }));
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "left", false));
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 870., 30.);
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "left", false));
        assert!(d.allow_meeting_extension(17, 32, 0., 120.));
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "left", false));
    }

    #[test]
    fn lunch_account_cannot_take_an_unanswered_question_or_a_ticket() {
        let pair = seated();
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        let reply = speak(&mut d, &pair, RESPONSE_S);
        assert!(d.interrupt_exchange(17, reply - 0.1));
        admit(&mut d, &pair, 15., 885.);
        assert!(d.exchanges[&(17, 32)].pending[0].continuation.is_some());
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "left", false));

        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        d.exchanges.get_mut(&(17, 32)).unwrap().pending[1].ticket = Some(7);
        assert!(!d.allow_lunch_account(17, 32, 0., 89, "left", false));
        assert_eq!(d.heard_lunch_account(17, 32, 0., 89), None);
    }
}
