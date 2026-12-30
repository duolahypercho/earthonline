//! Optional wording, never a reservation. All eligibility, start times and
//! floor ownership remain with the physical visit, cadence and director.
use super::*;
use crate::dialogue::{DialogueDirector, MeetingDraft};
use crate::world_mind::ExchangeLine;
use cadence::Cadence;

const LIMIT: u8 = 3;
const MAX_AGE: f64 = 45.;
const WALL_BUDGET: Duration = Duration::from_secs(8);
type Chair = (VenueId, PlaceId, SlotId);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Key {
    ids: [CitizenId; 2],
    seats: [Chair; 2],
}

impl Key {
    fn current(life: &LifeSim, members: [&Citizen; 2], side: usize) -> Option<Self> {
        let [a, b] = [members[side], members[1 - side]];
        Some(Self {
            ids: [a.id, b.id],
            seats: [talk::seat(life, a)?, talk::seat(life, b)?],
        })
    }
}

struct Pending {
    _owner: Arc<()>,
    reply: Mutex<Receiver<ExchangeLine>>,
    started: Instant,
}
struct Candidate {
    key: Key,
    topic: Topic,
    time: f64,
    wall_started: Instant,
    job: Option<Pending>,
    line: Option<ExchangeLine>,
    reply: Option<ExchangeLine>,
    reply_attempted: bool,
}

impl Candidate {
    fn valid(&self, key: Option<Key>, time: f64) -> bool {
        key == Some(self.key) && (0. ..=MAX_AGE).contains(&(time - self.time))
    }
    fn poll(&mut self) -> Option<(&'static str, f64)> {
        let job = self.job.as_mut()?;
        let answering = self.line.is_some();
        let [speaker, listener] = self.key.ids;
        let expected = if answering { [listener, speaker] } else { [speaker, listener] };
        let status = match job.reply.get_mut().ok()?.try_recv() {
            Ok(v) if expected != [v.speaker, v.listener] || v.source_utterance.is_some() => "wrong_recipient",
            Ok(v) if answering => {
                if !v.line.ends_with('.') || v.line.len() > 26 {
                    "invalid_answer"
                } else {
                    // Still private. Only the director knows which question
                    // will actually play and whether the answer fits.
                    self.reply = Some(v);
                    "ready"
                }
            }
            Ok(v) if DialogueDirector::meeting_draft_topic(&v.line) != Some(self.topic as usize) => "off_topic",
            Ok(v) => {
                self.line = Some(v);
                "ready"
            }
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => "unavailable",
        };
        let elapsed = job.started.elapsed().as_secs_f64();
        self.job = None;
        Some((status, elapsed))
    }
}

#[derive(Default)]
pub(super) struct Draft {
    candidate: Option<Candidate>,
    attempted: bool,
    attempts: u8,
    requested: [bool; 3],
    next_check: f64,
}

pub(super) struct Opportunity<'a> {
    pub life: &'a LifeSim,
    pub worker: &'a WorldMindWorker,
    pub members: [&'a Citizen; 2],
    pub cadence: &'a Cadence,
    pub today: Day,
    pub remaining: f64,
    pub time: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Topic {
    CheckIn,
    Energy,
    Time,
}

impl Topic {
    fn label(self) -> &'static str {
        match self {
            Self::CheckIn => "check_in",
            Self::Energy => "energy",
            Self::Time => "time",
        }
    }

    fn pick(
        available: [bool; 3], requested: [bool; 3], tired: bool, remaining: f64,
        previous: Option<&str>,
    ) -> Option<Self> {
        use Topic::*;
        let candidates = if remaining < 180. {
            [Time, Energy, CheckIn]
        } else if tired {
            [Energy, CheckIn, Time]
        } else {
            [CheckIn, Energy, Time]
        };
        // A recent opener is a preference, never a veto. A real need
        // or the only available subject can still justify asking again.
        candidates.into_iter()
            .filter(|&topic| available[topic as usize] && !requested[topic as usize])
            .min_by_key(|&topic| !tired && remaining >= 180. && requested == [false; 3]
                && previous == Some(topic.label()))
    }

    fn for_listener(
        mut available: [bool; 3], requested: [bool; 3],
        listener: &crate::dialogue::DialogueActorInput, remaining: f64, previous: Option<&str>,
    ) -> Option<Self> {
        available[Self::Time as usize] &=
            DialogueDirector::lounge_time_warranted(remaining, listener.schedule_pressure);
        Self::pick(available, requested, DialogueDirector::lounge_tired(listener), remaining, previous)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SharedVisit {
    fact: &'static str,
    interrupted: bool,
}

/// The only durable context for an opening is an actual visit shared by
/// these two people. An invitation alone establishes no conversation.
fn shared_visit(history: &[Record], today: Day, key: Key) -> Option<SharedVisit> {
    history.iter().rev().find_map(|record| {
        if record.day >= today
            || !matches!(record.result, Experience::Talked | Experience::Together)
            || !key.ids.contains(&record.host) || !key.ids.contains(&record.guest)
            || record.host == record.guest || record.together_s == 0
        {
            return None;
        }
        let same_room = record.destination == key.seats[0].1;
        let yesterday = today.checked_sub(record.day) == Some(1);
        let talked = record.result == Experience::Talked && record.lines.iter().all(|&n| n > 0);
        let fact = match (talked, same_room, yesterday) {
            (true, true, true) => "You talked here yesterday. ",
            (true, false, true) => "You talked yesterday. ",
            (true, true, false) => "You've talked here before. ",
            (true, false, false) => "You've talked before. ",
            (false, true, true) => "You met here yesterday. ",
            (false, false, true) => "You met yesterday. ",
            (false, true, false) => "You've met here before. ",
            (false, false, false) => "You've met before. ",
        };
        let interrupted = record.interrupted && record.lines.iter().any(|&n| n > 0);
        Some(SharedVisit { fact, interrupted })
    })
}

fn prompt(topic: Topic, coworkers: bool, past: Option<SharedVisit>, sociability: f32) -> String {
    let setting = if coworkers { "You're sitting with a coworker. " } else { "You're sitting together. " };
    let tone = if sociability >= 0.65 { "warm" } else { "low-key" };
    let ask = match topic {
        Topic::CheckIn => "how they feel right now",
        Topic::Energy => "whether they're tired",
        Topic::Time => "whether they can stay a bit",
    };
    let memory = past.map_or("", |visit| visit.fact);
    let cut = if past.is_some_and(|visit| visit.interrupted) {
        "One exchange was interrupted. "
    } else {
        ""
    };
    format!(
        "{setting}{memory}{cut}Ask them only about {ask}. One {tone}, casual English question, at most 26 characters. No greeting, names, weather or guesses. End with ?"
    )
}

impl Draft {
    pub(super) fn pending(&self) -> bool {
        self.candidate.as_ref().is_some_and(|q| q.job.is_some())
    }
    pub(super) fn cancel(&mut self, o: &mut Outings, time: f64, why: &'static str) {
        if why == "left_or_interrupted" {
            self.rearm();
        }
        if let Some(q) = self.candidate.take() {
            o.log(
                json!({"event":"social_draft_discard","time":time,"citizen":q.key.ids[0],
                "guest":q.key.ids[1],"reason":why,"age_s":time-q.time}),
            );
        }
    }
    pub(super) fn rearm(&mut self) {
        self.attempted = false;
    }

    pub(super) fn prepare(&mut self, o: &mut Outings, opportunity: Opportunity<'_>) {
        let Opportunity {
            life,
            worker,
            members,
            cadence,
            today,
            remaining,
            time,
        } = opportunity;
        if !o.gathering.drafts {
            return;
        }
        if self.candidate.is_none() {
            if self.attempted || self.attempts >= LIMIT || time < self.next_check {
                return;
            }
            self.next_check = time + 0.25;
        }
        let key = if remaining > 60. && cadence.writing_window(remaining) {
            cadence
                .possible_opener(life, members, time)
                .and_then(|i| Key::current(life, members, i))
        } else {
            None
        };
        if let Some(q) = &self.candidate {
            if !q.valid(key, time) {
                self.cancel(o, time, "changed_or_stale");
            } else if o.gathering.reply_drafts && q.line.is_some() && !q.reply_attempted {
                self.request_reply(o, life, worker, members, time);
            } else {
                self.collect(o, time);
            }
            return;
        }
        let Some(key) = key else { return };
        let [speaker, listener] = key.ids;
        let [a, b] = if members[0].id == speaker { members } else { [members[1], members[0]] };
        let coworkers = a.work_place == b.work_place && life.places.get(a.work_place)
            .is_some_and(|place| place.kind == PlaceKind::Workplace);
        let past = o.history.then(|| shared_visit(&o.socials, today, key)).flatten();
        let respondent = life.dialogue_actor_input(b, time);
        let mut available = life.dialogue.meeting_draft_topics(speaker, listener, key.seats[0].0, remaining);
        available[Topic::Energy as usize] &= life.dialogue.energy_prompt_warranted(speaker, &respondent);
        let previous = o.history.then(|| memory::topics::previous(&o.socials, today, speaker, listener)).flatten();
        let Some(topic) = Topic::for_listener(available, self.requested, &respondent, remaining, previous)
            else { return };
        let text = prompt(topic, coworkers, past, a.personality.sociability);
        let payload = MindPromptPayload {
            citizen_id: speaker,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: if o.gathering.reply_drafts {
                format!("lounge_ask_{}", topic.label())
            } else {
                "lounge_opening".into()
            },
            user_prompt: text.clone(),
            system_prompt: String::new(),
            choices: Some(ResidentChoices {
                listeners: vec![listener],
                allow_approach: false,
                destinations: vec![],
            }),
        };
        let owner = Arc::new(());
        self.attempted = true;
        self.attempts += 1;
        let wall_started = Instant::now();
        if let Some(reply) =
            worker.submit_draft(payload, WALL_BUDGET, Arc::downgrade(&owner))
        {
            // A speculative request can steer the next prompt away from
            // repetition. Only the director records actually heard topics.
            self.requested[topic as usize] = true;
            self.candidate = Some(Candidate {
                key,
                topic,
                time,
                wall_started,
                job: Some(Pending {
                    _owner: owner,
                    reply: Mutex::new(reply),
                    started: wall_started,
                }),
                line: None,
                reply: None,
                reply_attempted: false,
            });
            o.log(
                json!({"event":"social_draft_requested","citizen":speaker,"guest":listener,
                "time":time,"prompt":text,"attempt":self.attempts,
                "topic":topic.label(),"coworkers":coworkers,"remembered_visit":past.is_some(),
                "remembered_interruption":past.is_some_and(|visit| visit.interrupted)}),
            );
        } else {
            o.log(
                json!({"event":"social_draft_skip","citizen":speaker,"guest":listener,
                "time":time,"reason":"worker_unavailable"}),
            );
        }
    }

    fn request_reply(
        &mut self,
        o: &mut Outings,
        life: &LifeSim,
        worker: &WorldMindWorker,
        members: [&Citizen; 2],
        time: f64,
    ) {
        let Some(q) = self.candidate.as_mut() else { return };
        q.reply_attempted = true;
        let Some(first) = &q.line else { return };
        let Some(listener) = members.into_iter().find(|c| c.id == first.listener) else { return };
        let actor = life.dialogue_actor_input(listener, time);
        let Some((trigger, cue)) = DialogueDirector::meeting_reply_context(&first.line, &actor, time)
            else { return };
        let tone = if actor.personality.sociability >= 0.65 { "warm" } else { "low-key" };
        let text = format!(
            "You're sitting together. They might ask: \"{}\" {cue} Give a {tone}, direct English answer. One sentence, at most 26 characters. No other facts.",
            first.line
        );
        let payload = MindPromptPayload {
            citizen_id: first.listener,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: trigger.into(),
            user_prompt: text.clone(),
            system_prompt: String::new(),
            choices: Some(ResidentChoices {
                listeners: vec![first.speaker],
                allow_approach: false,
                destinations: vec![],
            }),
        };
        let owner = Arc::new(());
        // Wait one simulation tick after receiving the opener so the
        // first job can release its permit. Both calls share one budget.
        let started = Instant::now();
        let available = WALL_BUDGET.saturating_sub(q.wall_started.elapsed());
        let Some(reply) = worker.submit_draft(payload, available, Arc::downgrade(&owner)) else {
            o.log(json!({"event":"social_reply_draft_skip","time":time,
                "citizen":first.listener,"guest":first.speaker,"reason":"worker_unavailable"}));
            return;
        };
        q.job = Some(Pending { _owner: owner, reply: Mutex::new(reply), started });
        o.log(json!({"event":"social_reply_draft_requested","time":time,
            "citizen":first.listener,"guest":first.speaker,"topic":q.topic.label(),
            "question":first.line,"prompt":text,"family":trigger}));
    }

    fn collect(&mut self, o: &mut Outings, time: f64) {
        let Some(q) = self.candidate.as_mut() else {
            return;
        };
        let answering = q.line.is_some();
        if let Some((status, elapsed)) = q.poll() {
            if answering {
                o.log(json!({"event":"social_reply_draft_result","time":time,
                    "citizen":q.key.ids[1],"guest":q.key.ids[0],"status":status,
                    "elapsed_s":elapsed,"topic":q.topic.label(),
                    "suggestion":q.reply.as_ref().map(|l|l.line.as_str())}));
                return;
            }
            o.log(
                json!({"event":"social_draft_result","time":time,"citizen":q.key.ids[0],
                "guest":q.key.ids[1],"status":status,"elapsed_s":elapsed,"topic":q.topic.label(),
                "suggestion":q.line.as_ref().map(|l|l.line.as_str())}),
            );
            if q.line.is_none() {
                self.candidate = None;
            }
        }
    }

    pub(super) fn take(
        &mut self,
        o: &mut Outings,
        life: &LifeSim,
        members: [&Citizen; 2],
        side: usize,
        time: f64,
    ) -> Option<MeetingDraft> {
        if !self
            .candidate
            .as_ref()?
            .valid(Key::current(life, members, side), time)
        {
            self.cancel(o, time, "fresh_offer_changed");
            return None;
        }
        if self.candidate.as_ref()?.topic == Topic::Energy {
            let listener = life.dialogue_actor_input(members[1 - side], time);
            if !life.dialogue.energy_prompt_warranted(members[side].id, &listener) {
                self.cancel(o, time, "check_in_already_answered");
                return None;
            }
        }
        self.collect(o, time);
        let mut q = self.candidate.take()?;
        if q.job.take().is_some() {
            let event = if q.line.is_some() { "social_reply_draft_discard" } else { "social_draft_discard" };
            let side = usize::from(q.line.is_some());
            o.log(json!({"event":event,"time":time,"citizen":q.key.ids[side],
                "guest":q.key.ids[1-side],"reason":"not_ready_at_offer","age_s":time-q.time}));
        }
        Some(MeetingDraft { opener: q.line?, reply: q.reply })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn candidate() -> (
        Candidate,
        mpsc::SyncSender<ExchangeLine>,
        std::sync::Weak<()>,
    ) {
        let (tx, rx) = mpsc::sync_channel(1);
        let owner = Arc::new(());
        let weak = Arc::downgrade(&owner);
        (
            Candidate {
                topic: Topic::CheckIn,
                key: Key {
                    ids: [9, 4],
                    seats: [(3, 5, 2), (3, 5, 6)],
                },
                time: 200.,
                wall_started: Instant::now(),
                job: Some(Pending {
                    _owner: owner,
                    reply: Mutex::new(rx),
                    started: Instant::now(),
                }),
                line: None,
                reply: None,
                reply_attempted: false,
            },
            tx,
            weak,
        )
    }

    #[test]
    fn answer_channel_is_reversed_private_and_revocable() {
        for (speaker, listener, source, expected) in [
            (4, 9, None, "ready"),
            (9, 4, None, "wrong_recipient"),
            (4, 9, Some(3), "wrong_recipient"),
        ] {
            let (mut q, tx, weak) = candidate();
            q.line = Some(ExchangeLine {
                speaker: 9, listener: 4, source_utterance: None, line: "How are you?".into(),
            });
            q.reply_attempted = true;
            assert!(q.poll().is_none());
            tx.try_send(ExchangeLine {
                speaker, listener, source_utterance: source, line: "I'm okay.".into(),
            }).unwrap();
            assert_eq!(q.poll().unwrap().0, expected);
            assert_eq!(q.reply.is_some(), expected == "ready");
            assert_eq!(q.line.as_ref().unwrap().line, "How are you?");
            assert!(weak.upgrade().is_none());
        }
    }

    #[test]
    fn lounge_draft_recall_only_uses_a_prior_visit_shared_by_both_people() {
        let key = candidate().0.key;
        let mut visit = Record {
            day: 1, host: 4, guest: 9, destination: 5, building: "private address".into(),
            starts: 77400, result: Experience::Talked, together_s: 900,
            lines: [7, 7], interrupted: true,
            topics: Default::default(), follow_up: None, lunch_chat: None,
        };
        let remembered = shared_visit(std::slice::from_ref(&visit), 2, key).unwrap();
        assert_eq!(remembered.fact, "You talked here yesterday. ");
        assert!(remembered.interrupted);
        let text = prompt(Topic::CheckIn, true, Some(remembered), 0.55);
        assert!(text.contains("coworker") && text.contains("One exchange was interrupted."));
        for private in ["private address", "77400", "resident", "friend", "after work", "900", "7", "9", "4"] {
            assert!(!text.contains(private), "{text}");
        }
        assert!(shared_visit(std::slice::from_ref(&visit), 1, key).is_none());
        visit.destination = 21;
        assert_eq!(shared_visit(std::slice::from_ref(&visit), 3, key).unwrap().fact, "You've talked before. ");
        visit.result = Experience::Together;
        visit.lines = [0, 0];
        let quiet = shared_visit(std::slice::from_ref(&visit), 2, key).unwrap();
        assert_eq!(quiet.fact, "You met yesterday. ");
        assert!(!quiet.interrupted);
        visit.guest = 10;
        assert!(shared_visit(std::slice::from_ref(&visit), 2, key).is_none());
        visit.guest = 9;
        for result in [Experience::Declined, Experience::Missed, Experience::Cancelled] {
            visit.result = result;
            assert!(shared_visit(std::slice::from_ref(&visit), 2, key).is_none());
        }
    }

    #[test]
    fn lounge_draft_uses_listener_energy_and_leaves_room_for_silence() {
        let (_, life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut listener = life.dialogue_actor_input(&life.citizens[0], 0.);
        listener.exertion = 0.;
        listener.schedule_pressure = 0.3;
        listener.daily_energy = Some(0.2);
        let ask = |actor: &crate::dialogue::DialogueActorInput, remaining, requested| {
            Topic::for_listener([true; 3], requested, actor, remaining, None)
        };
        assert_eq!(ask(&listener, 900., [false; 3]), Some(Topic::Energy));
        listener.daily_energy = Some(0.8);
        assert_eq!(ask(&listener, 900., [false; 3]), Some(Topic::CheckIn));
        assert_eq!(ask(&listener, 900., [true, true, false]), None);
        assert_eq!(ask(&listener, 300., [true, true, false]), Some(Topic::Time));
        listener.schedule_pressure = 0.8;
        assert_eq!(ask(&listener, 900., [true, true, false]), Some(Topic::Time));
        assert_eq!(ask(&listener, 30., [true, true, false]), None);
    }

    #[test]
    fn lounge_history_preference_never_blocks_the_only_available_question() {
        let all = [true; 3];
        let none = [false; 3];
        assert_eq!(Topic::pick(all, none, false, 900., None), Some(Topic::CheckIn));
        assert_eq!(Topic::pick(all, none, false, 900., Some("check_in")), Some(Topic::Energy));
        assert_eq!(Topic::pick([true, false, false], none, false, 900., Some("check_in")), Some(Topic::CheckIn));
        assert_eq!(Topic::pick(all, none, true, 900., Some("energy")), Some(Topic::Energy));
        assert_eq!(Topic::pick(all, none, false, 100., Some("time")), Some(Topic::Time));
    }

    #[test]
    fn lounge_draft_prompts_are_individual_bounded_and_do_not_repeat_subjects() {
        let mut requested = [false; 3];
        let available = [true; 3];
        assert_eq!(Topic::pick(available, requested, true, 900., None), Some(Topic::Energy));
        assert_eq!(Topic::pick(available, requested, false, 100., None), Some(Topic::Time));
        for expected in [Topic::CheckIn, Topic::Energy, Topic::Time] {
            let topic = Topic::pick(available, requested, false, 900., None).unwrap();
            assert_eq!(topic, expected);
            requested[topic as usize] = true;
            let warm = prompt(topic, false, None, 0.7);
            let quiet = prompt(topic, false, None, 0.5);
            assert_ne!(warm, quiet);
            assert!(warm.contains("warm") && quiet.contains("low-key"));
            assert!(!warm.contains("coworker") && !warm.contains("yesterday"));
            assert!(warm.len() < 256 && quiet.len() < 256);
        }
        assert!(Topic::pick(available, requested, false, 900., None).is_none());
        assert_eq!(Topic::pick([false, true, true], [false; 3], false, 900., None), Some(Topic::Energy));
    }

    #[test]
    fn lounge_draft_drops_weather_and_off_topic_questions_before_admission() {
        for (topic, text, expected) in [
            (Topic::CheckIn, "How's the weather today?", "off_topic"),
            (Topic::CheckIn, "How are you feeling today?", "ready"),
            (Topic::Energy, "How are you feeling today?", "off_topic"),
            (Topic::Energy, "Feeling tired?", "ready"),
            (Topic::Time, "Got time to stay?", "ready"),
            (Topic::Time, "Did you have a long day?", "off_topic"),
        ] {
            let (mut q, tx, weak) = candidate();
            q.topic = topic;
            tx.try_send(ExchangeLine {
                speaker: 9, listener: 4, source_utterance: None, line: text.into(),
            }).unwrap();
            assert_eq!(q.poll().unwrap().0, expected);
            assert_eq!(q.line.is_some(), expected == "ready");
            assert!(weak.upgrade().is_none());
        }
    }

    #[test]
    fn lounge_draft_requires_same_live_occupants_in_same_chairs() {
        let (q, _, _) = candidate();
        let mut other = q.key;
        assert!(q.valid(Some(q.key), 201.));
        for time in [199., 245.01, f64::NAN] {
            assert!(!q.valid(Some(q.key), time));
        }
        assert!(!q.valid(None, 200.));
        other.seats.swap(0, 1);
        assert!(!q.valid(Some(other), 200.));
        other = q.key;
        other.ids.swap(0, 1);
        assert!(!q.valid(Some(other), 200.));
    }
    #[test]
    fn lounge_draft_is_revocable_and_never_waits_for_words() {
        let (mut q, tx, weak) = candidate();
        assert!(q.poll().is_none() && q.line.is_none());
        drop(q);
        assert!(weak.upgrade().is_none());
        assert!(
            tx.try_send(ExchangeLine {
                speaker: 9,
                listener: 4,
                source_utterance: None,
                line: "Are you okay?".into()
            })
            .is_err()
        );
        for (listener, source, status) in [
            (4, None, "ready"),
            (5, None, "wrong_recipient"),
            (4, Some(77), "wrong_recipient"),
        ] {
            let (mut q, tx, weak) = candidate();
            assert!(
                tx.try_send(ExchangeLine {
                    speaker: 9,
                    listener,
                    source_utterance: source,
                    line: "Are you okay?".into()
                })
                .is_ok()
            );
            assert_eq!(q.poll().unwrap().0, status);
            assert!(weak.upgrade().is_none());
            assert_eq!(q.line.is_some(), status == "ready");
            assert!(q.poll().is_none());
        }
    }
}
