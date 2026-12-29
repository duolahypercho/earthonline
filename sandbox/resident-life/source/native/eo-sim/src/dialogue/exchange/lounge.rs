//! Shared conversation history for one physically attended lounge visit.
use super::*;
use crate::venues::VenueId;

mod repair;
mod lunch;
mod lunch_switch;
mod lunch_chat;
mod history;
mod follow_up;

const DRAFT_TOPICS: [Topic; 3] = [Topic::CheckIn, Topic::Energy, Topic::Time];
const ACCEPT_EXTENSION: &str = "Yeah, I'd like that.";
const DECLINE_EXTENSION: &str = "I should get going. Take care.";

fn extension_question(seconds: u16) -> &'static str {
    match seconds {
        120 => "Could we stay another two minutes?",
        180 => "Could we stay another three minutes?",
        _ => unreachable!("only whole two- or three-minute offers are admitted"),
    }
}

fn can_linger(turn: &Pending, actor: &DialogueActorInput) -> bool {
    !matches!(turn.subject(actor), Subject::Hurry | Subject::Stress | Subject::Tired)
}

fn low_energy(actor: &DialogueActorInput) -> bool {
    actor.daily_energy.is_some_and(|energy| (0. ..0.35).contains(&energy))
}

fn reply_subject(actor: &DialogueActorInput, subject: Subject) -> Subject {
    if low_energy(actor) && !matches!(subject, Subject::Hurry | Subject::Stress) {
        Subject::Tired
    } else {
        subject
    }
}

#[derive(Clone, Debug)]
pub(super) struct Visit {
    venue: VenueId,
    start: f64,
    // Only lines that finished playback belong here. A preview or an
    // interrupted sentence cannot establish a shared subject.
    heard: Vec<Heard>,
    playing: Option<Topic>,
    returning: Option<follow_up::Expected>,
    cut: Option<repair::Cut>,
    extension_asked: bool,
    extension_ready: Option<u16>,
    lunch_speakers: Vec<u32>,
    lunch_chat_started: bool,
    lunch_chat_expected: Option<lunch_chat::Expected>,
}

#[derive(Clone, Debug)]
struct Heard {
    topic: Topic,
    utterance_id: u64,
    speaker: u32,
    listener: Option<u32>,
    text: String,
    reply: bool,
    ended: f64,
    interest: Option<follow_up::Receipt>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Topic {
    CheckIn,
    Arrival,
    ReturningArrival { asked: bool },
    Comfort,
    ReturningComfort { yesterday: bool },
    Energy,
    OwnEnergy,
    Time,
    Quiet,
    Again,
    // Wording for the same Again subject when the pair shared an earlier answer.
    Returning(follow_up::Prior),
    Thanks,
    Leaving,
    Extension(u16),
    Lunch(lunch::Account),
    LunchSwitch(lunch_switch::Report),
    LunchFollowup(lunch::Followup),
    LunchChat(lunch_chat::Chat),
    Recovery(repair::Lines),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Turn {
    topic: Topic,
    remaining: f64,
}

/// A live model reply is optional. Its words can vary, but its meaning
/// needs to agree with the listener's own state and the question asked.
pub(super) fn grounded_reply(q: Question, turn: &Pending, text: &str) -> bool {
    let actor = &turn.actors.0;
    let subject = reply_subject(actor, turn.subject(actor));
    let lower = text.trim_end_matches(['!', '.']).to_ascii_lowercase();
    let answer = lower.as_str();
    match q {
        Question::Time | Question::Hurry if subject == Subject::Hurry => {
            matches!(answer, "i'm in a hurry" | "i'm in a rush" | "not much time" | "just a minute")
        }
        Question::Time | Question::Hurry => {
            matches!(answer, "i have time" | "i've got time" | "i have some time" | "no rush for me")
        }
        Question::Energy if actor.exertion > 0.55 => {
            matches!(answer, "i'm a bit winded" | "i'm winded" | "a little tired" | "i'm tired")
        }
        Question::Energy if low_energy(actor) => {
            matches!(answer, "i'm tired" | "i'm a bit tired" | "a little tired")
        }
        Question::Energy => matches!(answer, "not too tired" | "i'm doing okay" | "i feel fine"),
        Question::Day | Question::Feeling | Question::BusyDay => match subject {
            Subject::Hurry => matches!(answer, "i'm a bit busy" | "i've been busy" | "i'm busy"),
            Subject::Stress => matches!(answer, "i'm stressed" | "a bit stressed" | "i'm a little stressed"),
            Subject::Tired => matches!(answer, "i'm tired" | "i'm a bit tired" | "a little tired"),
            _ => matches!(answer, "i'm okay" | "i'm doing okay" | "i'm doing well" | "pretty good" | "i'm fine"),
        },
        Question::Taste | Question::Drink => false,
    }
}

/// The optional quiet-time requests use word-level constraints, not
/// labels expanded into dialogue. The returned sentence still has to
/// pass the ordinary question, answer and live actor checks.
pub(super) fn wording_pattern(trigger: &str) -> Option<&'static str> {
    Some(match trigger {
        "lounge_ask_check_in" => "^(How (are you (feeling|doing)|do you feel)( today| now)?|How are you|How's it going|You (okay|alright))[?]$",
        "lounge_ask_energy" => "^((Are you|Feeling|You) tired( now)?|Do you feel tired)[?]$",
        "lounge_ask_time" => "^((Can|Could) you stay( a bit| a while)?|Got time to stay|Do you have time|Got a minute)[?]$",
        "lounge_reply_busy" => "^I'm (a bit )?busy(, thanks)?[.]$",
        "lounge_reply_stressed" => "^(I'm stressed|A bit stressed)(, thanks)?[.]$",
        "lounge_reply_tired" => "^(I'm (a bit )?tired|A little tired)(, thanks)?[.]$",
        "lounge_reply_fine" => "^(I'm (okay|fine|doing okay|doing well)|Pretty good)(, thanks)?[.]$",
        "lounge_reply_winded" => "^(I'm (a bit )?winded|I'm tired|A little tired)(, thanks)?[.]$",
        "lounge_reply_resting" => "^(Not too tired|I'm doing okay|I feel fine)(, thanks)?[.]$",
        "lounge_reply_rushed" => "^(I'm in a (hurry|rush)|Not much time|Just a minute)[.]$",
        "lounge_reply_time" => "^(I have (some )?time|I've got time)[.]$",
        _ => return None,
    })
}

/// No knowledge of the other person's private state is needed. Use
/// exactly the observation that will be checked again at playback.
pub(super) fn reply_context(
    question: &str,
    actor: &DialogueActorInput,
    time: f64,
) -> Option<(&'static str, &'static str)> {
    let subject = reply_subject(actor, Wording { item: "", variation: 0, recent: None, now: time }.subject(actor));
    Some(match meeting_question(question)? {
        Question::Feeling => match subject {
            Subject::Hurry => ("lounge_reply_busy", "You feel busy."),
            Subject::Stress => ("lounge_reply_stressed", "You feel stressed."),
            Subject::Tired => ("lounge_reply_tired", "You feel tired."),
            _ => ("lounge_reply_fine", "You feel okay."),
        },
        Question::Energy if actor.exertion > 0.55 => ("lounge_reply_winded", "You're winded."),
        Question::Energy if low_energy(actor) => ("lounge_reply_tired", "You feel tired."),
        Question::Energy => ("lounge_reply_resting", "You're not tired."),
        Question::Time if subject == Subject::Hurry => ("lounge_reply_rushed", "You're in a hurry."),
        Question::Time => ("lounge_reply_time", "You have time to stay a bit."),
        _ => return None,
    })
}

impl DialogueDirector {
    pub(crate) fn lounge_tired(listener: &DialogueActorInput) -> bool {
        listener.exertion > 0.55 || low_energy(listener)
    }

    /// The draft planner knows which resident is being asked and can
    /// distinguish a new sign of fatigue from a routine repeat.
    pub(crate) fn energy_prompt_warranted(&self, speaker: u32, listener: &DialogueActorInput) -> bool {
        Self::lounge_tired(listener)
            || self.exchanges.get(&canonical_pair(speaker, listener.citizen_id))
                .filter(|chat| self.last_time < chat.remembered_until)
                .and_then(|chat| chat.lounge.as_ref())
                .is_none_or(|visit| listener.venue_id != Some(visit.venue)
                    || !visit.checked_in(listener.citizen_id))
    }

    /// A routine availability check needs an approaching departure or
    /// actual pressure. A negotiated extension has its own admission.
    pub(crate) fn lounge_time_warranted(remaining: f64, pressure: f32) -> bool {
        remaining > 60. && (remaining <= 360. || pressure > 0.65)
    }

    /// The gathering has checked both residents' schedules. A grant can
    /// change only the wording of its current, unspoken closing admission.
    /// All times are simulation seconds. The original appointment stays fixed.
    pub(crate) fn allow_meeting_extension(
        &mut self, a: u32, b: u32, start: f64, extra_s: f64,
    ) -> bool {
        if !matches!(extra_s, 120. | 180.) {
            return false;
        }
        let Some(chat) = self.exchanges.get_mut(&canonical_pair(a, b)) else { return false };
        let Some(visit) = &chat.lounge else { return false };
        if !chat.resident_audience || chat.index != 0 || chat.playing.is_some()
            || chat.pending.len() != 2 || visit.start != start || visit.extension_asked
            || chat.pending[0].speaker != a || chat.pending[1].speaker != b
            || !chat.pending.iter().all(|turn| turn.seated_at_offer(&turn.actors.0)
                && turn.answer.is_none() && turn.prepared.is_none() && turn.ticket.is_none())
        {
            return false;
        }
        let first = &mut chat.pending[0];
        if !can_linger(first, &first.actors.0) {
            return false;
        }
        let Some(turn) = &mut first.lounge else { return false };
        if !turn.topic.closing() || !(12. ..=60.).contains(&turn.remaining) {
            return false;
        }
        turn.topic = Topic::Extension(extra_s as u16);
        true
    }

    /// Consume only on completed cadence, after rechecking both occupants,
    /// opening hours, and each resident's next commitment.
    pub(crate) fn take_meeting_extension(&mut self, a: u32, b: u32, start: f64) -> Option<f64> {
        let chat = self.exchanges.get_mut(&canonical_pair(a, b))?;
        if !chat.resident_audience || chat.active() || chat.index != 2 {
            return None;
        }
        let visit = chat.lounge.as_mut()?;
        if visit.start != start
        {
            return None;
        }
        let seconds = f64::from(visit.extension_ready.take()?);
        // Extending the meeting must also retain the pair's completed
        // invitation until the new close, even across a long silent stretch.
        chat.remembered_until += seconds;
        Some(seconds)
    }

    /// Name the actual speakers, in playback order, only after a reciprocal
    /// farewell or a declined invitation that ended with a goodbye.
    pub(crate) fn meeting_farewell(&self, a: u32, b: u32, start: f64) -> Option<(u32, u32)> {
        let chat = self.exchanges.get(&canonical_pair(a, b))?;
        let visit = chat.lounge.as_ref()?;
        if !chat.resident_audience || chat.active() || chat.index != 2 || visit.start != start {
            return None;
        }
        visit.farewell()
    }
}

impl Visit {
    pub(super) fn new(venue: VenueId, start: f64) -> Self {
        Self {
            venue, start, heard: Vec::new(), playing: None, returning: None, cut: None,
            extension_asked: false, extension_ready: None,
            lunch_speakers: Vec::new(),
            lunch_chat_started: false, lunch_chat_expected: None,
        }
    }

    pub(super) fn matches(&self, venue: VenueId, start: f64) -> bool {
        self.venue == venue && self.start == start
    }

    fn used(&self, topic: Topic) -> bool {
        let used = self.heard.iter().any(|line| {
            line.topic == topic
                || matches!((topic, line.topic),
                    (Topic::Arrival, Topic::ReturningArrival { .. }) | (Topic::Energy, Topic::OwnEnergy))
                || matches!(line.topic, Topic::Recovery(lines) if lines.heard_question(line.reply) == Some(topic))
        });
        if used || !matches!(topic, Topic::Time | Topic::Quiet) {
            return used;
        }
        // Both ask whether to linger. A cut or an unanswered question
        // cannot spend the other subject. Match the actual pair in order.
        self.heard.windows(2).any(|pair| {
            let [first, second] = pair else { return false };
            !first.reply && second.reply && first.topic == second.topic
                && first.listener == Some(second.speaker) && second.listener == Some(first.speaker)
                && (matches!(first.topic, Topic::Quiet | Topic::Time)
                    || matches!(first.topic, Topic::Recovery(lines)
                        if lines.heard_question(false) == Some(Topic::Time)))
        })
    }

    fn checked_in(&self, listener: u32) -> bool {
        self.heard.windows(2).any(|pair| {
            let [question, answer] = pair else { return false };
            !question.reply && answer.reply && question.topic == answer.topic
                && question.topic.subject() == Some("check_in")
                && question.speaker != listener && question.listener == Some(listener)
                && answer.speaker == listener && answer.listener == Some(question.speaker)
                && question.utterance_id < answer.utterance_id
                && question.ended <= answer.ended && question.text.ends_with('?')
                && !answer.text.ends_with('?')
        })
    }

    fn completed_pair(&self) -> Option<(&Heard, &Heard)> {
        let [.., first, second] = self.heard.as_slice() else { return None };
        (!first.reply && second.reply && first.topic == second.topic
            && first.listener == Some(second.speaker) && second.listener == Some(first.speaker))
            .then_some((first, second))
    }

    fn farewell(&self) -> Option<(u32, u32)> {
        let (first, second) = self.completed_pair()?;
        (first.topic.closing()
            || matches!(first.topic, Topic::Extension(_)) && second.text == DECLINE_EXTENSION)
            .then_some((first.speaker, second.speaker))
    }

    pub(super) fn available(&self, start: f64, remaining: f64) -> bool {
        if self.start != start {
            return true;
        }
        if self.used(Topic::Leaving) || self.used(Topic::Thanks) || self.farewell().is_some() {
            return false;
        }
        if remaining <= 60. {
            return true;
        }
        // An unused arrival line cannot restart a conversation on its own.
        // It can only replace an ordinary topic during the opening minutes.
        let exchanged = self.heard.iter().any(|line| line.reply);
        [Topic::CheckIn, Topic::Comfort, Topic::Energy, Topic::Quiet]
            .into_iter().any(|topic| !self.used(topic))
            || exchanged && !self.used(Topic::Again)
            || remaining <= 360. && !self.used(Topic::Time)
    }

    pub(super) fn allows_draft(&self, question: Question, text: &str, remaining: f64) -> bool {
        let Some(topic) = Topic::question(question) else { return false };
        remaining > 60. && self.cut.is_none() && !self.used(topic)
            && !self.heard.iter().any(|line| same_line(&line.text, text))
    }

    pub(super) fn fresh_reply(&self, text: &str) -> bool {
        !self.heard.iter().any(|line| same_line(&line.text, text))
    }

    pub(super) fn recovery_source(&self, event: &DialogueEvent) -> Option<u64> {
        let Topic::Recovery(lines) = self.playing? else { return None };
        lines.source_for(event)
    }

    /// Only completed speech consumes a subject. The three flags represent
    /// check-in, energy and time, in the same order as the draft planner.
    pub(super) fn draft_topics(&self, venue: VenueId, now: f64) -> [bool; 3] {
        if self.venue != venue {
            return [true; 3];
        }
        if self.cut.is_some_and(|cut| cut.fresh(now)) {
            return [false; 3];
        }
        DRAFT_TOPICS.map(|topic| !self.used(topic))
    }

    /// The pair can have a long pause. The passage of time changes what
    /// matters, but never grants extra turns or picks a different speaker.
    fn choose(
        &self, first: &Pending, second: &Pending, remaining: f64, previous: Option<&str>,
    ) -> Option<Topic> {
        if !self.available(self.start, remaining) {
            return None;
        }
        let exchanged = self.heard.iter().any(|line| line.reply);
        if remaining <= 60. {
            // The closing offer may still become an extension. Save the
            // thanks for the actual goodbye if they agree to stay.
            return Some(if exchanged { Topic::Thanks } else { Topic::Leaving });
        }
        let a = &first.actors.0;
        let b = &second.actors.0;
        if let Some(lines) = self.cut.and_then(|cut| {
            cut.lines(a.citizen_id, b.citizen_id, first.offered_at, remaining)
        }) && self.fresh_reply(lines.opener) && lines.reply.fixed().is_none_or(|text| self.fresh_reply(text))
        {
            return Some(Topic::Recovery(lines));
        }
        let tired = DialogueDirector::lounge_tired(b);
        let tense = [a, b].iter().any(|actor| actor.emotion.stress > 0.5);
        let rushed = b.schedule_pressure > 0.65;
        let warm = (a.personality.sociability + b.personality.sociability) * 0.5;
        let pause = self.heard.last().map_or(0., |last| first.offered_at - last.ended);
        let earlier = first.offered_at - self.start;
        let score = |topic: Topic| {
            let priority = match topic {
                Topic::Energy if tired => 14.,
                Topic::CheckIn if tense => 13.,
                Topic::Time if rushed => 12.,
                Topic::CheckIn if self.heard.is_empty() => 11.,
                Topic::Arrival if earlier < 180. => 9. + f64::from(warm),
                Topic::Comfort if earlier < 300. => 8.,
                Topic::Time if DialogueDirector::lounge_time_warranted(remaining, b.schedule_pressure) => 9.,
                Topic::Quiet if pause >= 60. => 7.,
                Topic::Again if exchanged && earlier > 300. => 6. + f64::from(warm),
                Topic::Comfort => 5.,
                Topic::CheckIn => 5.,
                Topic::Energy if !self.checked_in(b.citizen_id) => 3.,
                Topic::Quiet => 1.,
                Topic::Again if exchanged => 2.,
                _ => 0.,
            };
            if priority < 12. && previous.is_some() && topic.subject() == previous {
                priority - 4.
            } else {
                priority
            }
        };
        [
            Topic::CheckIn, Topic::Comfort, Topic::Arrival, Topic::Energy, Topic::Time,
            Topic::Quiet, Topic::Again,
        ].into_iter().filter(|&topic| !self.used(topic) && score(topic) > 0.)
            .max_by(|&a, &b| score(a).total_cmp(&score(b)))
            // If this was the only subject left, the opener can share
            // their own state rather than asking the listener twice.
            .or_else(|| (!self.used(Topic::Energy) && self.checked_in(b.citizen_id))
                .then_some(Topic::OwnEnergy))
    }

    pub(super) fn prepare(&mut self, turns: &mut VecDeque<Pending>, remaining: f64) {
        if let Some(topic) = self.choose(&turns[0], &turns[1], remaining, None) {
            if !matches!(topic, Topic::Recovery(_)) {
                self.cut = None;
            }
            turns[0].lounge = Some(Turn { topic, remaining });
        }
    }

    pub(super) fn started(&mut self, turn: &Pending, reply: Option<&mut Pending>) {
        let Some(mut line) = turn.lounge else { return };
        self.extension_ready = None;
        if let Some(topic) = turn.meeting_question.and_then(Topic::question) {
            line.topic = topic;
        }
        // Preserve one semantic topic and one receipt, independent of phrasing.
        self.playing = Some(match line.topic {
            Topic::Returning(_) => Topic::Again,
            Topic::ReturningComfort { .. } => Topic::Comfort,
            topic => topic,
        });
        self.returning = if self.playing == Some(Topic::Again) {
            follow_up::Expected::new(turn, self.venue, reply.is_none())
        } else {
            None
        };
        if matches!(line.topic, Topic::Extension(_)) {
            self.extension_asked = true;
        }
        if matches!(line.topic, Topic::Lunch(account) if account.speaker == turn.speaker)
            || matches!(line.topic, Topic::LunchSwitch(report) if report.speaker == turn.speaker)
        {
            self.lunch_speakers.push(turn.speaker);
        }
        if let Topic::LunchChat(chat) = line.topic {
            self.lunch_chat_started = true;
            self.lunch_chat_expected = chat.expected(turn, reply.is_none(), self.venue);
            if self.lunch_chat_expected.is_none() {
                line.topic = Topic::LunchChat(chat.withhold());
            }
        }
        if matches!(line.topic, Topic::Recovery(_)) {
            self.cut = None;
        }
        if let Some(reply) = reply {
            reply.lounge = Some(line);
        }
    }

    pub(super) fn finish(&mut self, event: &DialogueEvent, now: f64) {
        if matches!(self.playing, Some(Topic::Lunch(_) | Topic::LunchSwitch(_) | Topic::LunchFollowup(_) | Topic::LunchChat(_) | Topic::Recovery(_)))
            && (event.lookahead_prebuffer || event.interrupt_speaker)
        {
            return;
        }
        let Some(topic) = self.playing.take() else { return };
        let interest = self.returning.take().and_then(|line| line.completed(event, now));
        if let Topic::Lunch(account) = topic && !account.matches_playback(event) {
            return;
        }
        if let Topic::LunchSwitch(report) = topic && !report.matches_playback(event) {
            return;
        }
        if let Topic::LunchFollowup(followup) = topic && !followup.matches_playback(event) {
            return;
        }
        if let Topic::LunchChat(chat) = topic {
            if !self.lunch_chat_expected.take().is_some_and(|expected| chat.matches_playback(expected, event))
                || event.turn_index == 1 && self.heard.last().is_none_or(|first| {
                    first.topic != topic || first.reply || first.ended > event.started_at_s
                        || first.utterance_id >= event.utterance_id
                })
            {
                return;
            }
        }
        let ended = event.started_at_s + f64::from(event.est_duration_s);
        if now >= ended && !event.text.is_empty() {
            self.heard.push(Heard {
                topic, utterance_id: event.utterance_id, speaker: event.speaker_id, listener: event.listener_id,
                text: event.text.clone(), reply: event.turn_index > 0, ended, interest,
            });
            if let Topic::Extension(seconds) = topic
                && !event.pre_authored_by_llm && event.turn_index == 1
                && let Some((question, answer)) = self.completed_pair()
                && question.text == extension_question(seconds)
                && answer.text == ACCEPT_EXTENSION
            {
                self.extension_ready = Some(seconds);
            }
        } else if !matches!(topic, Topic::Recovery(_)) {
            self.cut = repair::Cut::from_playback(event, now, topic);
        }
    }
}

impl Topic {
    fn closing(self) -> bool {
        matches!(self, Self::Thanks | Self::Leaving)
    }

    fn question(question: Question) -> Option<Self> {
        match question {
            Question::Day | Question::Feeling | Question::BusyDay => Some(Self::CheckIn),
            Question::Time | Question::Hurry => Some(Self::Time),
            Question::Energy => Some(Self::Energy),
            Question::Drink | Question::Taste => None,
        }
    }
}

pub(super) fn draft_topic(text: &str) -> Option<usize> {
    let topic = Topic::question(meeting_question(text)?)?;
    DRAFT_TOPICS.iter().position(|&candidate| candidate == topic)
}

impl Turn {
    pub(super) fn remaining(self) -> f64 {
        self.remaining
    }

    /// A considered answer takes a little longer than a quick acknowledgment.
    /// Leave the full closing allowance intact if the opener started late.
    pub(super) fn reply_pause(self, listener: &DialogueActorInput, elapsed: f64) -> f64 {
        let social = f64::from(listener.personality.sociability);
        if self.remaining - elapsed < 12. || !social.is_finite() || listener.schedule_pressure > 0.65 {
            return REPLY_PAUSE_S;
        }
        let reflection = match self.topic {
            Topic::Again | Topic::Returning(_) => 0.11,
            Topic::CheckIn | Topic::Energy | Topic::OwnEnergy => 0.06,
            Topic::Time | Topic::Quiet => 0.035,
            Topic::Arrival | Topic::ReturningArrival { .. } | Topic::Comfort | Topic::ReturningComfort { .. } => 0.,
            _ => return REPLY_PAUSE_S,
        };
        (REPLY_PAUSE_S + reflection + 0.10 * (1. - social.clamp(0., 1.))).min(RESPONSE_S)
    }

    pub(super) fn line(self, turn: &Pending, actor: &DialogueActorInput, reply: bool) -> String {
        let words = turn.wording();
        let subject = reply_subject(actor, turn.subject(actor));
        let rushed = subject == Subject::Hurry;
        let tense = subject == Subject::Stress;
        // Running low on energy at rest is fatigue, not breathlessness.
        let answer = |question| {
            if low_energy(actor) && actor.exertion <= 0.55
                && (question == Question::Energy
                    || (subject == Subject::Tired && matches!(question, Question::Feeling | Question::Day)))
            {
                return words.choose(&["I'm a bit tired.", "A little tired, honestly."]);
            }
            words.answer_question(question, actor, subject)
        };
        if reply && let Some(question) = turn.meeting_question {
            return answer(question);
        }
        match (self.topic, reply) {
            (Topic::Recovery(lines), false) => lines.opener.into(),
            (Topic::Recovery(lines), true) => match lines.reply {
                repair::Reply::Answer(q) => answer(q),
                repair::Reply::Ask(_, text) | repair::Reply::Say(text) => text.into(),
            },
            (Topic::Lunch(account), false) => account.opener().into(),
            (Topic::Lunch(account), true) => account.reply().into(),
            (Topic::LunchSwitch(report), _) => report.line(reply).into(),
            (Topic::LunchFollowup(followup), _) => followup.line(reply).into(),
            (Topic::LunchChat(chat), _) => chat.line(turn, actor, reply).into(),
            (Topic::CheckIn, false) => words.choose(&[
                "How's your day been?", "How are you feeling?", "How's it going?",
            ]),
            (Topic::CheckIn, true) => answer(Question::Feeling),
            (Topic::Arrival, false) => words.choose(&[
                "Glad we both made it.", "I'm glad we're here.", "Glad we got together.",
            ]),
            (Topic::Arrival, true) => words.choose(&[
                "Me too.", "So am I.", "It's good to see you.",
            ]),
            (Topic::ReturningArrival { asked: false }, false) => "I'm glad you asked about meeting again.".into(),
            (Topic::ReturningArrival { asked: true }, false) => "I'm glad we got to meet again.".into(),
            (Topic::ReturningArrival { asked: false }, true) => "Me too.".into(),
            (Topic::ReturningArrival { asked: true }, true) => "I'm glad you asked.".into(),
            (Topic::OwnEnergy, false) if actor.exertion > 0.55 => "I'm a little winded.".into(),
            (Topic::OwnEnergy, false) if low_energy(actor) => "I'm a little tired.".into(),
            (Topic::OwnEnergy, false) if tense => "I'm still a bit tense.".into(),
            (Topic::OwnEnergy, false) => "I'm holding up all right.".into(),
            (Topic::OwnEnergy, true) => words.choose(&["Thanks for telling me.", "I hear you."]),
            (Topic::Comfort, false) => words.choose(&[
                "Comfortable there?", "Settled in?", "How's that seat?",
            ]),
            (Topic::Comfort, true) if tense => "I'm getting there.".into(),
            (Topic::Comfort, true) => words.choose(&[
                "Yeah, I'm settled.", "I'm fine here.", "This works for me.",
            ]),
            (Topic::ReturningComfort { yesterday: true }, false) => words.choose(&[
                "We were just here yesterday.", "Weren't we here yesterday?",
            ]),
            (Topic::ReturningComfort { yesterday: true }, true) => words.choose(&[
                "Yeah, two nights in a row.", "We were. Here we are again.",
            ]),
            (Topic::ReturningComfort { yesterday: false }, false) => words.choose(&[
                "Back here again, huh?", "We've been here before, haven't we?",
            ]),
            (Topic::ReturningComfort { yesterday: false }, true) => words.choose(&[
                "Yeah, we have.", "That's right.",
            ]),
            (Topic::Energy, false) => words.choose(&[
                "Feeling tired?", "Still got some energy?", "How's your energy?",
            ]),
            (Topic::Energy, true) if actor.exertion > 0.55 => "A little winded.".into(),
            (Topic::Energy, true) if low_energy(actor) => answer(Question::Energy),
            (Topic::Energy, true) => words.choose(&[
                "I'm holding up.", "Not too tired.", "I've got some energy.",
            ]),
            (Topic::Time, false) => words.choose(&[
                "Can you stay a bit?", "Got time to stay?", "Can you stay a while?",
            ]),
            (Topic::Time, true) if rushed => "I can't stay long.".into(),
            (Topic::Time, true) if self.remaining >= 300. => "I've got a few minutes.".into(),
            (Topic::Time, true) => "A bit longer, yeah.".into(),
            (Topic::Quiet, false) => words.choose(&[
                "Mind if we sit quietly?", "Want a little quiet?", "How about a little quiet?",
            ]),
            (Topic::Quiet, true) if rushed => "I can't stay much longer.".into(),
            (Topic::Quiet, true) => words.choose(&[
                "That sounds nice.", "Sure, let's do that.", "I'm fine with that.",
            ]),
            (Topic::Again | Topic::Returning(_), _) => follow_up::wording(turn, actor, reply).1,
            (Topic::Thanks, false) => words.choose(&[
                "Thanks for the company. I should go.", "It was good to talk. See you.",
                "Thanks for making time. I'd better head out.",
            ]),
            (Topic::Thanks, true) => words.choose(&[
                "Take care.", "See you around.", "Good seeing you.",
            ]),
            (Topic::Extension(seconds), false) => extension_question(seconds).into(),
            (Topic::Extension(_), true) if can_linger(turn, actor) => ACCEPT_EXTENSION.into(),
            (Topic::Extension(_), true) => DECLINE_EXTENSION.into(),
            (Topic::Leaving, false) => words.choose(&[
                "I should get going.", "I'd better head out.", "Time for me to go.",
            ]),
            (Topic::Leaving, true) => words.choose(&[
                "Take care.", "See you around.", "Good seeing you.",
            ]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialogue::tests::sample_actor;

    pub(super) fn seated() -> [DialogueActorInput; 2] {
        let mut pair = [sample_actor(17, [0., 0.]), sample_actor(32, [1., 0.])];
        for actor in &mut pair {
            actor.in_venue = true;
            actor.venue_id = Some(4);
            actor.current_place_kind = PlaceKind::Bar;
            actor.outdoors = false;
            actor.occupied = true;
            actor.speed = 0.;
        }
        pair
    }

    pub(super) fn admit(d: &mut DialogueDirector, pair: &[DialogueActorInput; 2], now: f64, remaining: f64) {
        for i in 0..2 {
            assert!(d.offer_exchange(ExchangeTurn {
                speaker: &pair[i], listener: &pair[1 - i], topic: ExchangeTopic::Conversation,
                item: "", revision: now.to_bits(),
            }, now));
        }
        let [a, b] = pair.map(|actor| actor.citizen_id);
        d.meeting_audience(a, b);
        d.meeting_context(a, b, 0., remaining);
    }

    pub(super) fn speak(d: &mut DialogueDirector, pair: &[DialogueActorInput; 2], at: f64) -> f64 {
        d.step_exchange_only(pair, [0.; 3], at);
        let chat = &d.exchanges[&(17, 32)];
        let event = chat.playing.as_ref().unwrap();
        assert!(!event.lookahead_prebuffer && !event.pre_authored_by_llm);
        chat.next_at
    }

    #[test]
    fn lounge_health_check_requires_a_new_reason_for_the_same_listener() {
        let mut pair = seated();
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        let due = speak(&mut d, &pair, RESPONSE_S);
        assert!(d.energy_prompt_warranted(17, &pair[1]));
        let end = speak(&mut d, &pair, due);
        assert!(d.energy_prompt_warranted(17, &pair[1]));
        d.step_exchange_only(&pair, [0.; 3], end);
        assert!(!d.energy_prompt_warranted(17, &pair[1]));
        assert!(d.energy_prompt_warranted(32, &pair[0]));
        pair[1].daily_energy = Some(0.2);
        assert!(d.energy_prompt_warranted(17, &pair[1]));
        pair[1].daily_energy = Some(0.8);
        pair[1].exertion = 0.8;
        assert!(d.energy_prompt_warranted(17, &pair[1]));
        pair[1].exertion = 0.;
        assert!(!d.energy_prompt_warranted(17, &pair[1]));
        pair[1].venue_id = Some(5);
        assert!(d.energy_prompt_warranted(17, &pair[1]));
    }

    #[test]
    fn lounge_health_check_does_not_fall_back_to_another_question_after_a_long_pause() {
        let pair = seated();
        let mut d = DialogueDirector::new(42);
        for (now, expected) in [
            (0., Topic::CheckIn), (132., Topic::Arrival), (285., Topic::Comfort),
            (442., Topic::Quiet), (584., Topic::Again), (708., Topic::OwnEnergy),
        ] {
            admit(&mut d, &pair, now, 900. - now);
            assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, expected);
            let due = speak(&mut d, &pair, now + RESPONSE_S);
            if expected == Topic::OwnEnergy {
                let line = &d.exchanges[&(17, 32)].playing.as_ref().unwrap().text;
                assert!(!line.ends_with('?'));
            }
            let end = speak(&mut d, &pair, due);
            d.step_exchange_only(&pair, [0.; 3], end);
        }
        assert!(!d.meeting_topics_available(17, 32, 0., 170.));
    }

    #[test]
    fn lounge_fatigue_belongs_to_the_respondent_and_is_not_breathlessness() {
        for (opener, listener, topic, family) in [
            (0.20, 0.80, Topic::CheckIn, "lounge_reply_resting"),
            (0.80, 0.20, Topic::Energy, "lounge_reply_tired"),
        ] {
            let mut pair = seated();
            pair[0].daily_energy = Some(opener);
            pair[1].daily_energy = Some(listener);
            pair[1].exertion = 0.;
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., 900.);
            let turn = &d.exchanges[&(17, 32)].pending[0];
            assert_eq!(turn.lounge.unwrap().topic, topic);
            assert_eq!(reply_context("Are you tired?", &pair[1], 0.).unwrap().0, family);
            if topic == Topic::Energy {
                let due = speak(&mut d, &pair, RESPONSE_S);
                speak(&mut d, &pair, due);
                let event = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
                assert!(event.text.contains("tired") && !event.text.contains("winded"));
            }
        }
    }

    #[test]
    fn lounge_fatigue_checks_model_words_again_at_playback() {
        for (initial, actual, answer, model) in [
            (0.20, 0.20, "I'm a bit tired.", true),
            (0.20, 0.20, "Not too tired.", false),
            (0.20, 0.20, "I'm winded.", false),
            (0.80, 0.20, "Not too tired.", false),
        ] {
            let mut pair = seated();
            pair[1].daily_energy = Some(initial);
            pair[1].exertion = 0.;
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., 900.);
            assert!(d.accept_meeting_pair(&pair[0], &pair[1], MeetingDraft {
                opener: ExchangeLine {
                    speaker: 17, listener: 32, line: "Are you tired?".into(), source_utterance: None,
                },
                reply: Some(ExchangeLine {
                    speaker: 32, listener: 17, line: answer.into(), source_utterance: None,
                }),
            }));
            d.step_exchange_only(&pair, [0.; 3], RESPONSE_S);
            let due = d.exchanges[&(17, 32)].next_at;
            pair[1].daily_energy = Some(actual);
            d.step_exchange_only(&pair, [0.; 3], due);
            let reply = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(reply.pre_authored_by_llm, model, "{answer}");
            assert!(reply.text.contains("tired") && !reply.text.contains("Not too tired"));
        }
    }

    #[test]
    fn lounge_time_and_quiet_do_not_repeat_an_answered_request_to_linger() {
        for (first, other, question, response) in [
            (Topic::Time, Topic::Quiet, "Can you stay a bit?", "I can't stay long."),
            (Topic::Quiet, Topic::Time, "Want a little quiet?", "That sounds nice."),
        ] {
            let mut visit = Visit::new(4, 0.);
            let opener = Heard {
                topic: first, utterance_id: 1, speaker: 17, listener: Some(32),
                text: question.into(), reply: false, ended: 601., interest: None,
            };
            visit.heard.push(opener.clone());
            assert!(visit.used(first));
            assert!(!visit.used(other));
            visit.heard.push(Heard {
                speaker: 32, listener: Some(17), reply: true, utterance_id: 2, ended: 603.,
                text: response.into(), ..opener
            });
            assert!(visit.used(other));
            assert!(!visit.draft_topics(4, 605.)[2]);
            assert!(!visit.allows_draft(Question::Time, "Can you stay a while?", 290.));
            assert!(!visit.used(Topic::Leaving));
            assert!(visit.available(0., 30.));
            assert!(visit.available(900., 900.));
        }
    }

    #[test]
    fn lounge_time_checks_need_pressure_or_a_near_departure() {
        assert!(!DialogueDirector::lounge_time_warranted(480., 0.3));
        assert!(DialogueDirector::lounge_time_warranted(480., 0.8));
        assert!(DialogueDirector::lounge_time_warranted(300., 0.3));
        assert!(!DialogueDirector::lounge_time_warranted(45., 0.8));
        let mut pair = seated();
        pair[0].schedule_pressure = 0.8;
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, Topic::CheckIn);
        pair[1].schedule_pressure = 0.8;
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, Topic::Time);
    }

    #[test]
    fn lounge_reply_pause_tracks_the_listener_without_moving_a_prepared_line() {
        let mut gaps = Vec::new();
        for reverse in [false, true] {
            let mut pair = seated();
            pair[0].personality.sociability = 0.2;
            pair[1].personality.sociability = 0.8;
            if reverse {
                pair.swap(0, 1);
            }
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 0., 900.);
            let due = speak(&mut d, &pair, RESPONSE_S);
            let first = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            let end = first.started_at_s + f64::from(first.est_duration_s);
            let gap = due - end;
            assert!((REPLY_PAUSE_S..=RESPONSE_S).contains(&gap));
            gaps.push(gap);

            // An ordinary native line stays live until its turn. Exercise
            // the prepared fallback path with an expired response window.
            let prepare_at = RESPONSE_S + 0.1;
            let pending = &mut d.exchanges.get_mut(&(17, 32)).unwrap().pending[0];
            assert_eq!(pending.speaker, pair[1].citizen_id);
            pending.respond_by = Some(prepare_at);
            d.step_exchange_only(&pair, [0.; 3], prepare_at);
            let preview = d.recent_events().find(|event| {
                event.lookahead_prebuffer && event.speaker_id == pair[1].citizen_id
            }).unwrap();
            assert_eq!(preview.started_at_s, due);
            let words = preview.text.clone();
            pair[1].personality.sociability = 0.5;
            d.step_exchange_only(&pair, [0.; 3], due - 0.01);
            assert!(d.exchanges[&(17, 32)].playing.is_none());
            let done = speak(&mut d, &pair, due);
            let reply = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
            assert_eq!(reply.started_at_s, due);
            assert_eq!(reply.text, words);
            assert_eq!(done, due + f64::from(reply.est_duration_s) + REPLY_PAUSE_S);
            d.step_exchange_only(&pair, [0.; 3], done);
            assert_eq!(d.stats.exchange_turns, 2);
        }
        assert!(gaps[0] < gaps[1]);
    }

    #[test]
    fn lounge_reply_pause_preserves_closing_time_and_distinguishes_a_decision() {
        let listener = seated()[1];
        let pause = |topic| Turn { topic, remaining: 90. }.reply_pause(&listener, RESPONSE_S);
        assert!(pause(Topic::Again) > pause(Topic::Comfort));
        for topic in [Topic::Leaving, Topic::Thanks, Topic::Extension(120)] {
            assert_eq!(pause(topic), REPLY_PAUSE_S);
        }
        let late = Turn { topic: Topic::Again, remaining: 90. };
        assert_eq!(late.reply_pause(&listener, 79.), REPLY_PAUSE_S);
    }

    #[test]
    fn lounge_late_pause_does_not_reopen_with_arrival_or_premature_thanks() {
        let mut pair = seated();
        let mut d = DialogueDirector::new(42);
        // The listener's fatigue takes priority during the arrival window.
        // Once that window has passed, the missed greeting stays missed.
        for (now, topic) in [
            (0., Topic::CheckIn), (105., Topic::Energy), (193., Topic::Comfort),
            (360., Topic::Quiet), (506., Topic::Again),
        ] {
            pair[1].daily_energy = Some(if topic == Topic::Energy { 0.2 } else { 0.8 });
            admit(&mut d, &pair, now, 900. - now);
            assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, topic);
            let due = speak(&mut d, &pair, now + RESPONSE_S);
            let end = speak(&mut d, &pair, due);
            d.step_exchange_only(&pair, [0.; 3], end);
        }
        for remaining in [394., 229., 70., 61.] {
            assert!(!d.meeting_topics_available(17, 32, 0., remaining));
        }
        assert!(d.meeting_topics_available(17, 32, 0., 60.));
        assert!(d.meeting_topics_available(17, 32, 1200., 900.));
    }

    #[test]
    fn lounge_thanks_waits_for_the_actual_goodbye_even_after_an_extension() {
        let pair = seated();
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 0., 900.);
        let due = speak(&mut d, &pair, RESPONSE_S);
        let end = speak(&mut d, &pair, due);
        d.step_exchange_only(&pair, [0.; 3], end);

        admit(&mut d, &pair, 848., 52.);
        assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, Topic::Thanks);
        assert!(d.allow_meeting_extension(17, 32, 0., 180.));
        let due = speak(&mut d, &pair, 848. + RESPONSE_S);
        let end = speak(&mut d, &pair, due);
        d.step_exchange_only(&pair, [0.; 3], end);
        assert_eq!(d.take_meeting_extension(17, 32, 0.), Some(180.));
        assert_eq!(d.meeting_farewell(17, 32, 0.), None);
        assert!(!d.exchanges[&(17, 32)].lounge.as_ref().unwrap().used(Topic::Thanks));

        let reversed = [pair[1], pair[0]];
        admit(&mut d, &reversed, 1028., 52.);
        assert_eq!(d.exchanges[&(17, 32)].pending[0].lounge.unwrap().topic, Topic::Thanks);
        assert!(!d.allow_meeting_extension(32, 17, 0., 180.));
        let due = speak(&mut d, &reversed, 1028. + RESPONSE_S);
        let end = speak(&mut d, &reversed, due);
        assert_eq!(d.meeting_farewell(17, 32, 0.), None);
        d.step_exchange_only(&reversed, [0.; 3], end);
        assert_eq!(d.meeting_farewell(17, 32, 0.), Some((32, 17)));
        assert!(!d.meeting_topics_available(17, 32, 0., 30.));
        assert!(!d.meeting_topics_available(17, 32, 0., 90.));
    }

    #[test]
    fn lounge_extension_requires_two_completed_turns_and_can_only_be_taken_once() {
        let pair = seated();
        for (seconds, remaining) in [(120., 12.), (180., 60.)] {
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 900. - remaining, remaining);
            assert!(d.allow_meeting_extension(17, 32, 0., seconds));
            assert!(!d.allow_meeting_extension(17, 32, 0., seconds));
            d.step_exchange_only(&pair, [0.; 3], 900. - remaining + 0.1);
            assert!(d.take_meeting_extension(17, 32, 0.).is_none());
            let reply = speak(&mut d, &pair, 900. - remaining + RESPONSE_S);
            assert_eq!(d.exchanges[&(17, 32)].playing.as_ref().unwrap().text,
                extension_question(seconds as u16));
            assert!(d.take_meeting_extension(17, 32, 0.).is_none());
            let finished = speak(&mut d, &pair, reply);
            assert!(d.take_meeting_extension(17, 32, 0.).is_none());
            d.step_exchange_only(&pair, [0.; 3], finished);
            assert!(d.take_meeting_extension(17, 49, 0.).is_none());
            assert!(d.take_meeting_extension(17, 32, 1.).is_none());
            assert!(d.meeting_farewell(17, 32, 0.).is_none());
            assert_eq!(d.take_meeting_extension(32, 17, 0.), Some(seconds));
            assert!(d.take_meeting_extension(17, 32, 0.).is_none());

            let reversed = [pair[1], pair[0]];
            admit(&mut d, &reversed, 870. + seconds, 30.);
            assert!(!d.allow_meeting_extension(32, 17, 0., 120.));
            let reply = speak(&mut d, &reversed, 870. + seconds + RESPONSE_S);
            let finished = speak(&mut d, &reversed, reply);
            assert!(d.meeting_farewell(17, 32, 0.).is_none());
            d.step_exchange_only(&reversed, [0.; 3], finished);
            assert_eq!(d.meeting_farewell(17, 32, 0.), Some((32, 17)));
            assert_eq!(d.stats.exchange_turns, 4);
        }
    }

    #[test]
    fn lounge_extension_never_follows_a_cut_or_an_ordinary_time_check() {
        let pair = seated();
        for stage in 0..3 {
            let mut d = DialogueDirector::new(42);
            admit(&mut d, &pair, 870., 30.);
            assert!(d.allow_meeting_extension(17, 32, 0., 120.));
            let mut now = 870.1;
            d.step_exchange_only(&pair, [0.; 3], now);
            if stage > 0 {
                now = 870. + RESPONSE_S;
                let reply = speak(&mut d, &pair, now);
                if stage == 2 {
                    now = reply;
                    speak(&mut d, &pair, now);
                }
            }
            assert!(d.interrupt_exchange(32, now + 0.1));
            assert!(d.take_meeting_extension(17, 32, 0.).is_none());
            assert!(d.meeting_farewell(17, 32, 0.).is_none());
        }
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 600., 300.);
        assert!(!d.allow_meeting_extension(17, 32, 0., 120.));
        assert!(d.accept_meeting_draft(&pair[0], &pair[1], ExchangeLine {
            speaker: 17, listener: 32, line: "Got time to stay?".into(), source_utterance: None,
        }));
        d.step_exchange_only(&pair, [0.; 3], 600. + RESPONSE_S);
        let reply = d.exchanges[&(17, 32)].next_at;
        let finished = speak(&mut d, &pair, reply);
        d.step_exchange_only(&pair, [0.; 3], finished);
        assert!(d.take_meeting_extension(17, 32, 0.).is_none());
    }

    #[test]
    fn lounge_extension_respects_pressure_and_a_real_decline() {
        let mut pair = seated();
        pair[0].schedule_pressure = 0.9;
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 870., 30.);
        assert!(!d.allow_meeting_extension(17, 32, 0., 120.));
        pair[0].schedule_pressure = 0.3;
        pair[1].schedule_pressure = 0.9;
        let mut d = DialogueDirector::new(42);
        admit(&mut d, &pair, 870., 30.);
        assert!(!d.allow_meeting_extension(32, 17, 0., 120.));
        assert!(!d.allow_meeting_extension(17, 32, 0., 181.));
        assert!(d.allow_meeting_extension(17, 32, 0., 120.));
        let reply = speak(&mut d, &pair, 870. + RESPONSE_S);
        let finished = speak(&mut d, &pair, reply);
        assert_eq!(d.exchanges[&(17, 32)].playing.as_ref().unwrap().text, DECLINE_EXTENSION);
        d.step_exchange_only(&pair, [0.; 3], finished);
        assert!(d.take_meeting_extension(17, 32, 0.).is_none());
        assert_eq!(d.meeting_farewell(32, 17, 0.), Some((17, 32)));
        assert!(!d.meeting_topics_available(17, 32, 0., 20.));
    }
}
