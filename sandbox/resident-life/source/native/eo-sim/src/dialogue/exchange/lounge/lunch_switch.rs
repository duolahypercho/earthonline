//! A change of plans at departure. The diner knows no seat was available
//! then and where they ate instead. They needn't have visited the first room.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dialogue::exchange) struct Report {
    pub(super) speaker: u32,
    listener: u32,
    venue: VenueId,
    full: u32,
    fallback: u32,
}

impl Report {
    pub(super) fn line(self, reply: bool) -> &'static str {
        if reply {
            "Glad you found a spot."
        } else {
            "No seats left where I'd planned to eat, so I had lunch somewhere else."
        }
    }

    pub(super) fn matches_playback(self, event: &DialogueEvent) -> bool {
        let reply = event.turn_index == 1;
        let (speaker, listener) = if reply {
            (self.listener, self.speaker)
        } else {
            (self.speaker, self.listener)
        };
        event.exchange && event.topic == DialogueTopic::SmallTalk
            && !event.lookahead_prebuffer && !event.interrupt_speaker && !event.pre_authored_by_llm
            && event.turn_index <= 1 && event.speaker_id == speaker && event.listener_id == Some(listener)
            && event.text == self.line(reply)
    }
}

impl DialogueDirector {
    pub(crate) fn allow_lunch_switch(
        &mut self, a: u32, b: u32, start: f64, full: u32, fallback: u32,
    ) -> bool {
        if full == fallback || [full, fallback].contains(&crate::output::ID_NONE) {
            return false;
        }
        let Some((first, opening, venue)) = self.lunch_turn(a, b, start) else { return false };
        let report = Report { speaker: a, listener: b, venue, full, fallback };
        first.lounge = Some(Turn { topic: Topic::LunchSwitch(report), ..opening });
        true
    }

    pub(crate) fn heard_lunch_switch(
        &self, a: u32, b: u32, start: f64, full: u32, fallback: u32,
    ) -> Option<u64> {
        let visit = self.exchanges.get(&canonical_pair(a, b))?.lounge.as_ref()?;
        let expected = Report { speaker: a, listener: b, venue: visit.venue, full, fallback };
        if visit.start != start {
            return None;
        }
        visit.heard.iter().find_map(|line| {
            (!line.reply && line.speaker == a && line.listener == Some(b)
                && line.topic == Topic::LunchSwitch(expected) && line.text == expected.line(false))
                .then_some(line.utterance_id)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{admit, seated, speak};

    #[test]
    fn lunch_switch_needs_completed_native_playback_and_the_exact_pair() {
        for cut in [true, false] {
            let pair = seated();
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., 900.);
            assert!(!d.allow_lunch_switch(17, 32, 0., 89, 89));
            assert!(!d.allow_lunch_switch(32, 17, 0., 89, 90));
            assert!(d.allow_lunch_switch(17, 32, 0., 89, 90));
            assert!(!d.allow_lunch_switch(17, 32, 0., 89, 90));
            let due = speak(&mut d, &pair, RESPONSE_S);
            let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert!(first.text.contains("No seats left") && first.text.contains("somewhere else"));
            let id = first.utterance_id;
            let end = first.started_at_s + f64::from(first.est_duration_s);
            assert_eq!(d.heard_lunch_switch(17, 32, 0., 89, 90), None);
            if cut {
                assert!(d.interrupt_exchange(32, RESPONSE_S + 0.1));
                assert_eq!(d.heard_lunch_switch(17, 32, 0., 89, 90), None);
                continue;
            }
            d.step_exchange_only(&pair, [0.; 3], end);
            assert_eq!(d.heard_lunch_switch(17, 32, 0., 89, 90), Some(id));
            assert_eq!(d.heard_lunch_switch(17, 32, 0., 89, 91), None);
            assert_eq!(d.heard_lunch_switch(17, 32, 1., 89, 90), None);
            assert_eq!(d.heard_lunch_switch(32, 17, 0., 89, 90), None);
            assert_eq!(d.heard_lunch_account(17, 32, 0., 89), None);
            let end = speak(&mut d, &pair, due);
            let reply = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(reply.text, "Glad you found a spot.");
            d.step_exchange_only(&pair, [0.; 3], end);
            admit(&mut d, &pair, 135., 765.);
            assert!(!d.allow_lunch_switch(17, 32, 0., 89, 90));
        }
    }

    #[test]
    fn lunch_switch_preserves_a_draft_or_a_departure() {
        for remaining in [900., 40.] {
            let pair = seated();
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., remaining);
            if remaining > 60. {
                assert!(d.accept_meeting_draft(&pair[0], &pair[1], ExchangeLine {
                    speaker: 17, listener: 32, line: "How are you feeling?".into(), source_utterance: None,
                }));
            }
            assert!(!d.allow_lunch_switch(17, 32, 0., 89, 90));
        }
    }
}
