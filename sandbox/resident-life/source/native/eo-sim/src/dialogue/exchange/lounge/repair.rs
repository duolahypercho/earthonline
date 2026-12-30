//! A pair can acknowledge a cut without pretending the listener heard the
//! missing words. The visit owns this private receipt. Its next ordinary
//! admission may use it for wording, never for timing or speaker selection.
use crate::dialogue::{DialogueEvent, DialogueTopic};
use super::{Continuation, Exchange, Question, Topic, Turn, Unanswered, meeting_question};

const MAX_PAUSE_S: f64 = 60.;

impl Unanswered {
    pub(in crate::dialogue::exchange) fn fresh(self, now: f64, remaining: f64) -> bool {
        remaining > 60. && (0. ..=MAX_PAUSE_S).contains(&(now - self.interrupted_at))
    }
}

impl Exchange {
    /// A completed question in the reply gap has an actual source but no
    /// clipped recording. Keep only its meaning and directed identity.
    pub(in crate::dialogue::exchange) fn remember_unanswered(&mut self, now: f64) {
        if !self.resident_audience || self.index != 1 || self.pending.len() != 1
            || self.playing.is_some() || now >= self.next_at
        {
            return;
        }
        let Some(visit) = &self.lounge else { return };
        let Some(prior) = &self.prior else { return };
        let reply = &self.pending[0];
        if reply.continuation.is_some() || !prior.for_reply(reply) {
            return;
        }
        let Some(heard) = visit.heard.last() else { return };
        let Some(question) = meeting_question(&prior.text) else { return };
        if heard.reply || heard.ended > now || heard.speaker != prior.speaker
            || heard.listener != Some(reply.speaker) || heard.text != prior.text
            || Topic::question(question) != Some(heard.topic)
        {
            return;
        }
        self.unanswered = Some(Unanswered {
            source: prior.utterance_id, asker: prior.speaker, listener: reply.speaker,
            question, start: visit.start, venue: visit.venue, interrupted_at: now,
        });
    }

    /// The next ordinary admission keeps its chosen first speaker. Answer
    /// now if the listener starts, or briefly yield the floor if the asker
    /// starts. Neither line spends another subject or revives a draft.
    pub(in crate::dialogue::exchange) fn continue_unanswered(&mut self, remaining: f64) {
        let Some(gap) = self.unanswered else { return };
        let Some(visit) = &self.lounge else { return };
        let first = &self.pending[0];
        let second = &self.pending[1];
        if !gap.fresh(first.offered_at, remaining) || !visit.matches(gap.venue, gap.start)
            || !matches!((first.speaker, second.speaker), (a, b)
                if (a, b) == (gap.asker, gap.listener) || (a, b) == (gap.listener, gap.asker))
        {
            self.unanswered = None;
            return;
        }
        let Some(topic) = Topic::question(gap.question) else { return };
        let answer = Continuation::Answer(gap.question);
        let (opening, reply) = if first.speaker == gap.listener {
            (answer, Continuation::Acknowledge)
        } else {
            (Continuation::Invite, answer)
        };
        self.pending[0].lounge = Some(Turn { topic, remaining });
        self.pending[0].continuation = Some(opening);
        self.pending[1].continuation = Some(reply);
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cut {
    source: u64,
    speaker: u32,
    listener: u32,
    interrupted_at: f64,
    question: Option<Question>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reply {
    Answer(Question),
    Ask(Question, &'static str),
    Say(&'static str),
}

impl Reply {
    pub(super) fn fixed(self) -> Option<&'static str> {
        match self {
            Self::Answer(_) => None,
            Self::Ask(_, text) | Self::Say(text) => Some(text),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lines {
    pub(crate) source: u64,
    speaker: u32,
    listener: u32,
    pub(crate) opener: &'static str,
    pub(super) reply: Reply,
}

impl Lines {
    /// Only the finished question spends the subject. With the listener
    /// opening, the original speaker asks it on the second turn instead.
    pub(super) fn heard_question(self, reply: bool) -> Option<Topic> {
        match (self.reply, reply) {
            (Reply::Answer(q), false) | (Reply::Ask(q, _), true) => Topic::question(q),
            _ => None,
        }
    }

    /// The first live turn is the single recovery receipt. Its partner's
    /// reply belongs to that same admission, without another source claim.
    pub(super) fn source_for(self, event: &DialogueEvent) -> Option<u64> {
        (event.turn_index == 0 && event.speaker_id == self.speaker
            && event.listener_id == Some(self.listener) && event.utterance_id > self.source)
            .then_some(self.source)
    }
}

impl Cut {
    /// Called on the resident pair's playing event at cancellation, before
    /// the director replaces it with the empty interruption marker. Never
    /// retain the original text or infer words from a clipped recording.
    pub(super) fn from_playback(
        event: &DialogueEvent,
        now: f64,
        topic: Topic,
    ) -> Option<Self> {
        let listener = event.listener_id?;
        let end = event.started_at_s + f64::from(event.est_duration_s);
        if !event.exchange || event.topic != DialogueTopic::SmallTalk
            || event.lookahead_prebuffer || event.interrupt_speaker
            || event.text.trim().is_empty() || event.speaker_id == listener
            || !end.is_finite() || !(event.started_at_s < now && now < end)
        {
            return None;
        }
        Some(Self {
            source: event.utterance_id,
            speaker: event.speaker_id,
            listener,
            interrupted_at: now,
            // Keep the original speaker's intent only when the actual
            // opener is a recognized question on this same subject.
            question: meeting_question(&event.text)
                .filter(|&q| event.turn_index == 0 && Topic::question(q) == Some(topic)),
        })
    }

    pub(crate) fn fresh(self, now: f64) -> bool {
        (0. ..=MAX_PAUSE_S).contains(&(now - self.interrupted_at))
    }

    /// Resolve the exchange in the order the cadence actually selected.
    /// The original speaker can describe their own intention. A listener
    /// can invite them to continue without answering an unheard question.
    pub(crate) fn lines(
        self,
        opener: u32,
        reply: u32,
        now: f64,
        remaining: f64,
    ) -> Option<Lines> {
        if !self.fresh(now) || !remaining.is_finite() || remaining <= 60. {
            return None;
        }
        let resumes = (opener, reply) == (self.speaker, self.listener);
        if !resumes && (opener, reply) != (self.listener, self.speaker) {
            return None;
        }
        let (first, second) = match (resumes, self.question) {
            (_, Some(q)) => {
                let (opening, resumed) = match q {
                    Question::Feeling => ("Anyway, how are you?", "Just checking in. How are you?"),
                    Question::Day => ("So, how was your day?", "I was asking about your day. How was it?"),
                    Question::BusyDay => ("So, was it a busy day?", "Your day. Was it busy?"),
                    Question::Energy => ("Anyway, feeling tired?", "I was wondering. Are you tired?"),
                    Question::Time => ("So, can you stay a bit?", "I was asking. Can you stay a bit?"),
                    Question::Hurry => ("So, are you in a hurry?", "I was asking. Are you in a hurry?"),
                    Question::Drink | Question::Taste => return None,
                };
                if resumes {
                    (opening, Reply::Answer(q))
                } else {
                    ("You were saying?", Reply::Ask(q, resumed))
                }
            }
            (false, None) => ("Want to pick up?", Reply::Say("Sure, let's.")),
            (true, None) => ("We got interrupted.", Reply::Say("Go ahead.")),
        };
        Some(Lines {
            source: self.source, speaker: opener, listener: reply, opener: first, reply: second,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{admit, seated, speak};
    use super::super::{DialogueDirector, ExchangeLine, MeetingDraft, RESPONSE_S};
    use crate::dialogue::NpcVoiceProfile;

    fn opening() -> DialogueEvent {
        DialogueEvent {
            utterance_id: 2,
            speaker_id: 547,
            listener_id: Some(8),
            world_pos: [0., 1.155, 0.],
            speaker_yaw: 0.,
            voice_profile: NpcVoiceProfile::default(),
            text: "How are you feeling today?".into(),
            emotion_tag: "warm",
            arousal: 0.,
            anger: 0.,
            valence: 0.,
            exertion: 0.,
            priority: 65,
            lookahead_prebuffer: false,
            interrupt_speaker: false,
            started_at_s: 10.,
            est_duration_s: 1.96,
            turn_index: 0,
            topic: DialogueTopic::SmallTalk,
            slm_context_json: String::new(),
            pre_authored_by_llm: true,
            exchange: true,
        }
    }

    #[test]
    fn lounge_repair_resumes_the_askers_intent_once_in_either_order() {
        for reversed in [false, true] {
            let mut pair = seated();
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., 900.);
            assert!(d.accept_meeting_pair(&pair[0], &pair[1], MeetingDraft {
                opener: ExchangeLine {
                    speaker: 17, listener: 32, source_utterance: None,
                    line: "How are you feeling today?".into(),
                },
                reply: Some(ExchangeLine {
                    speaker: 32, listener: 17, source_utterance: None,
                    line: "Pretty good, thanks.".into(),
                }),
            }));
            d.step_exchange_only(&pair, [0.; 3], RESPONSE_S);
            let original = d.exchanges[&(17, 32)].playing.as_ref().unwrap().utterance_id;
            assert!(d.interrupt_exchange(17, RESPONSE_S + 0.45));
            let visit = d.exchanges[&(17, 32)].lounge.as_ref().unwrap();
            assert!(visit.heard.is_empty() && !visit.used(Topic::CheckIn));
            pair[1].schedule_pressure = 0.9;
            if reversed { pair.swap(0, 1); }
            admit(&mut d, &pair, 23., 877.);
            let due = speak(&mut d, &pair, 23. + RESPONSE_S);
            let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap().clone();
            assert_eq!(d.recovery_source(&first), Some(original));
            assert_eq!(first.text, if reversed { "You were saying?" } else { "Anyway, how are you?" });
            assert!(d.exchanges[&(17, 32)].lounge.as_ref().unwrap().heard.is_empty());
            let done = speak(&mut d, &pair, due);
            let chat = &d.exchanges[&(17, 32)];
            let second = chat.playing.as_ref().unwrap();
            assert_eq!(d.recovery_source(second), None);
            assert_eq!(chat.lounge.as_ref().unwrap().used(Topic::CheckIn), !reversed);
            if reversed {
                assert_eq!(second.text, "Just checking in. How are you?");
            } else {
                assert!(matches!(second.text.as_str(), "A little rushed." | "I'm in a hurry." | "I'm short on time."));
            }
            d.step_exchange_only(&pair, [0.; 3], done);
            let visit = d.exchanges[&(17, 32)].lounge.as_ref().unwrap();
            assert_eq!(visit.heard.len(), 2);
            assert!(visit.heard.iter().all(|line| line.utterance_id != original));
            assert!(visit.used(Topic::CheckIn));
            assert_eq!(d.stats.exchange_turns, 3);
            assert_eq!(d.stats.exchange_model_turns, 1);
        }
    }

    #[test]
    fn lounge_repair_never_chains_a_second_interruption_or_counts_a_clipped_question() {
        for reversed in [false, true] {
            for second_turn in [false, true] {
                let mut d = DialogueDirector::new(42);
                let mut pair = seated();
                admit(&mut d, &pair, 0., 900.);
                assert!(d.accept_meeting_draft(&pair[0], &pair[1], ExchangeLine {
                    speaker: 17, listener: 32, source_utterance: None,
                    line: "How are you feeling today?".into(),
                }));
                d.step_exchange_only(&pair, [0.; 3], RESPONSE_S);
                assert!(d.interrupt_exchange(17, RESPONSE_S + 0.45));
                if reversed { pair.swap(0, 1); }
                admit(&mut d, &pair, 23., 877.);
                let due = speak(&mut d, &pair, 23. + RESPONSE_S);
                let cut_at = if second_turn {
                    speak(&mut d, &pair, due);
                    due + 0.1
                } else {
                    23. + RESPONSE_S + 0.1
                };
                assert!(d.interrupt_exchange(17, cut_at));
                let visit = d.exchanges[&(17, 32)].lounge.as_ref().unwrap();
                assert!(visit.cut.is_none());
                assert_eq!(visit.heard.len(), usize::from(second_turn));
                assert_eq!(visit.used(Topic::CheckIn), second_turn && !reversed);
                admit(&mut d, &pair, 38., 862.);
                speak(&mut d, &pair, 38. + RESPONSE_S);
                let fresh = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
                assert!(d.recovery_source(fresh).is_none());
                assert_eq!(d.stats.exchange_model_turns, 1);
            }
        }
    }

    #[test]
    fn repair_follows_the_actual_order_without_repeating_the_clipped_question() {
        let event = opening();
        let cut = Cut::from_playback(&event, 10.45, Topic::CheckIn).unwrap();
        let reversed = cut.lines(8, 547, 33., 800.).unwrap();
        assert_eq!(reversed.source, event.utterance_id);
        assert_eq!(reversed.opener, "You were saying?");
        assert_eq!(reversed.reply, Reply::Ask(Question::Feeling, "Just checking in. How are you?"));
        let same = cut.lines(547, 8, 33., 800.).unwrap();
        assert_eq!(same.opener, "Anyway, how are you?");
        assert_eq!(same.reply, Reply::Answer(Question::Feeling));
        for line in [reversed.opener, reversed.reply.fixed().unwrap(), same.opener] {
            assert!(!line.contains("feeling") && !line.contains("today"));
        }
    }

    #[test]
    fn repair_needs_a_real_cut_and_never_uses_a_preview_or_wave_alone() {
        let event = opening();
        for now in [9., 10., 12., f64::NAN] {
            assert!(Cut::from_playback(&event, now, Topic::CheckIn).is_none());
        }
        for source in [
            DialogueEvent { lookahead_prebuffer: true, ..opening() },
            DialogueEvent { interrupt_speaker: true, text: String::new(), ..opening() },
            DialogueEvent { exchange: false, listener_id: None, topic: DialogueTopic::FriendlyGreeting, ..opening() },
            DialogueEvent { listener_id: None, ..opening() },
            DialogueEvent { topic: DialogueTopic::CafeBanter, ..opening() },
            DialogueEvent { est_duration_s: 0., ..opening() },
        ] {
            assert!(Cut::from_playback(&source, 10.45, Topic::CheckIn).is_none());
        }
    }

    #[test]
    fn repair_does_not_transfer_across_partners_or_outlive_the_pause() {
        let cut = Cut::from_playback(&opening(), 10.45, Topic::CheckIn).unwrap();
        for (a, b, now, remaining) in [
            (8, 9, 33., 800.),
            (547, 547, 33., 800.),
            (8, 547, 9., 800.),
            (8, 547, 71., 800.),
            (8, 547, 33., 60.),
            (8, 547, 33., f64::NAN),
        ] {
            assert!(cut.lines(a, b, now, remaining).is_none());
        }
    }

    #[test]
    fn repair_of_a_reply_does_not_adopt_the_first_speakers_intent() {
        let current = DialogueEvent {
            speaker_id: 8, listener_id: Some(547), turn_index: 1,
            text: "I'm doing well.".into(), ..opening()
        };
        let cut = Cut::from_playback(&current, 10.45, Topic::CheckIn).unwrap();
        for pair in [(547, 8), (8, 547)] {
            let lines = cut.lines(pair.0, pair.1, 33., 800.).unwrap();
            assert!(!lines.opener.contains("checking in"));
            assert!(!lines.reply.fixed().unwrap().contains("checking in"));
        }
    }
}
