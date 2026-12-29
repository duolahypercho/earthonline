//! Only a reciprocal exchange that finished in the same appointment
//! may influence a later conversation. Preserve no words or previews.
use super::*;

impl Topic {
    pub(super) fn subject(self) -> Option<&'static str> {
        Some(match self {
            Self::CheckIn => "check_in",
            Self::Energy | Self::OwnEnergy => "energy",
            Self::Time => "time",
            Self::Arrival | Self::ReturningArrival { .. } => "arrival",
            Self::Comfort | Self::ReturningComfort { .. } => "comfort",
            Self::Quiet => "quiet",
            Self::Again => "again",
            Self::Thanks => "thanks",
            Self::LunchChat(_) => "lunch_chat",
            // A listener's invitation to resume followed by a question
            // has no answer yet. Only a resumed question and its answer fit.
            Self::Recovery(lines) => return lines.heard_question(false)?.subject(),
            _ => return None,
        })
    }
}

impl Exchange {
    /// A memory may rephrase an ordinary, freshly admitted turn. Never
    /// replace a drafted, prepared, interrupted or already spoken exchange.
    pub(super) fn fresh_room_turn(
        &self, a: u32, b: u32, start: f64, now: f64, topic: Topic,
    ) -> Option<Turn> {
        let chat = self;
        let Some(visit) = &chat.lounge else { return None };
        if a == b || !start.is_finite() || chat.index != 0 || !chat.resident_audience
            || chat.pending.len() != 2 || chat.playing.is_some() || chat.prior.is_some()
            || chat.unanswered.is_some() || visit.start != start || visit.cut.is_some()
            || visit.playing.is_some() || visit.used(topic)
        {
            return None;
        }
        let first = &chat.pending[0];
        let second = &chat.pending[1];
        let Some(turn) = first.lounge else { return None };
        if turn.topic != topic || turn.remaining <= 60. || second.lounge.is_some()
            || first.speaker != a || second.speaker != b || now > first.offered_at
            || first.actors.1.citizen_id != b || second.actors.1.citizen_id != a
            || first.actors.0.pos == second.actors.0.pos
            || !chat.pending.iter().all(|pending| {
                let actor = &pending.actors.0;
                pending.topic == ExchangeTopic::Conversation && pending.item.is_empty()
                    && pending.offered_at == first.offered_at && actor.occupied
                    && actor.venue_id == Some(visit.venue) && pending.seated_at_offer(actor)
                    && pending.answer.is_none() && pending.meeting_question.is_none()
                    && pending.continuation.is_none() && pending.staged_reply.is_none()
                    && pending.draft_source.is_none() && pending.ticket.is_none()
                    && pending.reply_owner.is_none() && pending.respond_by.is_none()
                    && pending.retry_until.is_none() && pending.prepared.is_none()
            })
        {
            return None;
        }
        Some(turn)
    }
}

impl DialogueDirector {
    /// A remembered room may change the words of an ordinary comfort turn.
    /// Both the earlier visit and today's occupied chairs are verified by
    /// the gathering. Keep the real speaker, timing and topic receipt.
    pub(crate) fn recognize_returning_comfort(
        &mut self, a: u32, b: u32, start: f64, yesterday: bool,
    ) -> bool {
        let Some(chat) = self.exchanges.get_mut(&canonical_pair(a, b)) else { return false };
        let Some(turn) = chat.fresh_room_turn(a, b, start, self.last_time, Topic::Comfort)
            else { return false };
        chat.pending[0].lounge = Some(Turn { topic: Topic::ReturningComfort { yesterday }, ..turn });
        true
    }

    /// The gathering supplies its own delivered IDs, in member order.
    /// Check both against actual completed playback before retaining a topic.
    pub(crate) fn completed_lounge_topic(
        &self, ids: [u32; 2], start: f64, spoken: [u64; 2],
    ) -> Option<&'static str> {
        let chat = self.exchanges.get(&canonical_pair(ids[0], ids[1]))?;
        let visit = chat.lounge.as_ref()?;
        if chat.active() || !chat.resident_audience || chat.index != 2 || visit.start != start {
            return None;
        }
        let (first, second) = visit.completed_pair()?;
        let actual = [(first.speaker, first.utterance_id), (second.speaker, second.utterance_id)];
        if !ids.into_iter().zip(spoken).all(|receipt| actual.contains(&receipt))
            || ids[0] == ids[1] || first.utterance_id >= second.utterance_id
            || second.text.ends_with('?')
            || matches!(first.topic, Topic::CheckIn | Topic::Time | Topic::Energy)
                && !first.text.ends_with('?')
        {
            return None;
        }
        first.topic.subject()
    }

    /// The scheduler has already selected both speakers. Re-score only
    /// an ordinary, unspoken first turn. Recovery, agreed words and
    /// personal stories keep their existing authority.
    pub(crate) fn prefer_fresh_lounge_topic(&mut self, a: u32, b: u32, start: f64, previous: &str) {
        let Some(chat) = self.exchanges.get_mut(&canonical_pair(a, b)) else { return };
        let Some(visit) = &chat.lounge else { return };
        if chat.index != 0 || !chat.resident_audience || chat.pending.len() != 2
            || chat.playing.is_some() || chat.prior.is_some() || chat.unanswered.is_some()
            || visit.start != start || !visit.heard.is_empty() || visit.cut.is_some()
        {
            return;
        }
        let first = &chat.pending[0];
        let Some(turn) = first.lounge else { return };
        if turn.remaining <= 60. || first.continuation.is_some() || first.answer.is_some()
            || first.prepared.is_some() || first.ticket.is_some()
            || matches!(turn.topic, Topic::Recovery(_) | Topic::Lunch(_) | Topic::LunchSwitch(_) | Topic::LunchFollowup(_) | Topic::LunchChat(_))
        {
            return;
        }
        if let Some(topic) = visit.choose(first, &chat.pending[1], turn.remaining, Some(previous)) {
            chat.pending[0].lounge = Some(Turn { topic, ..turn });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{admit, seated, speak};

    #[test]
    fn lounge_history_requires_the_actual_completed_pair() {
        let pair = seated();
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        let due = speak(&mut d, &pair, RESPONSE_S);
        let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap().utterance_id;
        assert!(d.completed_lounge_topic([17, 32], 0., [first, 0]).is_none());
        let end = speak(&mut d, &pair, due);
        let second = d.exchanges[&(17, 32)].playing.as_ref().unwrap().utterance_id;
        assert!(d.completed_lounge_topic([17, 32], 0., [first, second]).is_none());
        d.step_exchange_only(&pair, [0.; 3], end);
        assert_eq!(d.completed_lounge_topic([17, 32], 0., [first, second]), Some("check_in"));
        assert_eq!(d.completed_lounge_topic([32, 17], 0., [second, first]), Some("check_in"));
        for (ids, start, spoken) in [
            ([17, 32], 1., [first, second]),
            ([17, 49], 0., [first, second]),
            ([17, 32], 0., [second, first]),
            ([17, 32], 0., [first, 0]),
        ] {
            assert!(d.completed_lounge_topic(ids, start, spoken).is_none());
        }
    }

    #[test]
    fn lounge_history_excludes_interrupted_and_unanswered_turns() {
        let pair = seated();
        for cut_reply in [false, true] {
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., 900.);
            let due = speak(&mut d, &pair, RESPONSE_S);
            let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap().utterance_id;
            let (second, now) = if cut_reply {
                speak(&mut d, &pair, due);
                (d.exchanges[&(17, 32)].playing.as_ref().unwrap().utterance_id, due + 0.1)
            } else {
                (0, RESPONSE_S + 0.1)
            };
            assert!(d.interrupt_exchange(17, now));
            assert!(d.completed_lounge_topic([17, 32], 0., [first, second]).is_none());
        }
    }

    #[test]
    fn returning_comfort_preserves_the_turn_and_records_only_completed_speech() {
        for reverse in [false, true] {
            for yesterday in [false, true] {
                let mut pair = seated();
                if reverse {
                    pair.swap(0, 1);
                }
                let [a, b] = pair.map(|actor| actor.citizen_id);
                let mut d = DialogueDirector::new(42);
                for now in [0., 132.] {
                    admit(&mut d, &pair, now, 900. - now);
                    assert!(!d.recognize_returning_comfort(a, b, 0., yesterday));
                    let due = speak(&mut d, &pair, now + RESPONSE_S);
                    let end = speak(&mut d, &pair, due);
                    d.step_exchange_only(&pair, [0.; 3], end);
                }
                admit(&mut d, &pair, 285., 615.);
                let next = d.exchanges[&(17, 32)].next_at;
                assert!(!d.recognize_returning_comfort(b, a, 0., yesterday));
                assert!(!d.recognize_returning_comfort(a, b, 1., yesterday));
                assert!(d.recognize_returning_comfort(a, b, 0., yesterday));
                assert!(!d.recognize_returning_comfort(a, b, 0., yesterday));
                assert_eq!(d.exchanges[&(17, 32)].next_at, next);
                let due = speak(&mut d, &pair, next);
                let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
                assert_eq!(first.speaker_id, a);
                assert_eq!(first.text.contains("yesterday"), yesterday);
                let opening = first.utterance_id;
                let end = speak(&mut d, &pair, due);
                let reply = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
                assert_eq!(reply.speaker_id, b);
                let spoken = [opening, reply.utterance_id];
                assert_eq!(d.completed_lounge_topic([a, b], 0., spoken), None);
                d.step_exchange_only(&pair, [0.; 3], end);
                assert_eq!(d.completed_lounge_topic([a, b], 0., spoken), Some("comfort"));
                assert!(d.exchanges[&(17, 32)].lounge.as_ref().unwrap().used(Topic::Comfort));
            }
        }
    }

    #[test]
    fn returning_comfort_cannot_replace_a_model_draft_or_claim_a_cut() {
        for drafted in [false, true] {
            let pair = seated();
            let mut d = DialogueDirector::new(42);
            for now in [0., 132.] {
                admit(&mut d, &pair, now, 900. - now);
                let due = speak(&mut d, &pair, now + RESPONSE_S);
                let end = speak(&mut d, &pair, due);
                d.step_exchange_only(&pair, [0.; 3], end);
            }
            admit(&mut d, &pair, 285., 615.);
            if drafted {
                assert!(d.accept_meeting_draft(&pair[0], &pair[1], ExchangeLine {
                    speaker: 17, listener: 32, line: "Are you tired?".into(), source_utterance: None,
                }));
            }
            assert_eq!(d.recognize_returning_comfort(17, 32, 0., true), !drafted);
            let now = 285. + RESPONSE_S;
            d.step_exchange_only(&pair, [0.; 3], now);
            let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(first.pre_authored_by_llm, drafted);
            let opening = first.utterance_id;
            assert!(d.interrupt_exchange(17, now + 0.1));
            assert_eq!(d.completed_lounge_topic([17, 32], 0., [opening, 0]), None);
        }
    }

    #[test]
    fn lounge_history_changes_only_a_fresh_ordinary_opening() {
        for (prior, stress, expected) in [
            ("check_in", 0., Topic::Arrival),
            ("check_in", 0.8, Topic::CheckIn),
            ("energy", 0., Topic::CheckIn),
        ] {
            let mut d = DialogueDirector::new(42);
            let mut pair = seated();
            pair[1].emotion.stress = stress;
            admit(&mut d, &pair, 0., 900.);
            d.prefer_fresh_lounge_topic(17, 32, 0., prior);
            let chat = &d.exchanges[&(17, 32)];
            assert_eq!(chat.pending[0].lounge.unwrap().topic, expected);
            assert_eq!(chat.next_at, RESPONSE_S);
            assert_eq!(d.stats.exchange_turns, 0);
            assert_eq!(d.meeting_draft_topics(17, 32, 4, 900.), [true; 3]);
        }
    }
}
