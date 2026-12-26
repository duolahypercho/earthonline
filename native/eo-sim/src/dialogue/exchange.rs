//! Short exchanges between two residents. The simulation supplies the facts
//! and owns the clock. A model may phrase a social turn before its deadline.
use super::*;
use crate::world_mind::{
    ExchangeLine, MindPromptPayload, ResidentChoices, ShortSubmitError, Urgency, WorldMindWorker,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A fact already established by the simulation, or a social intention.
/// Text cannot reserve an object, charge a customer or confirm a sale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeTopic {
    Order,
    Confirm,
    Unavailable,
    InsufficientFunds,
    Ready,
    Greeting,
    Conversation,
    Farewell,
}

pub struct ExchangeTurn<'a> {
    pub speaker: &'a DialogueActorInput,
    pub listener: &'a DialogueActorInput,
    pub topic: ExchangeTopic,
    pub item: &'a str,
    pub revision: u64,
}

const MAX_PAIRS: usize = 12;
const MAX_DISTANCE_M: f64 = 3.0;
const MEMORY_S: f64 = 60.0;
const REPLY_CONTEXT_S: f64 = 8.0;
const RESPONSE_S: f64 = 0.45;
const REPLY_PAUSE_S: f64 = 0.24;

#[derive(Clone, Debug)]
struct Pending {
    speaker: u32,
    topic: ExchangeTopic,
    item: String,
    variation: usize,
    recent: VecDeque<String>,
    offered_at: f64,
    ticket: Option<u64>,
    reply_owner: Option<Arc<()>>,
    answer: Option<(String, &'static str)>,
    prepared: Option<DialogueUtterance>,
    actors: (DialogueActorInput, DialogueActorInput),
    respond_by: Option<f64>,
    retry_until: Option<Instant>,
    voice: NpcVoiceProfile,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Exchange {
    seen: [Option<(u64, ExchangeTopic)>; 2],
    pending: VecDeque<Pending>,
    playing: Option<DialogueEvent>,
    prior: Option<SpokenLine>,
    recent: [VecDeque<String>; 2],
    next_at: f64,
    remembered_until: f64,
    index: u8,
}

#[derive(Clone, Debug)]
struct SpokenLine {
    speaker: u32,
    topic: ExchangeTopic,
    utterance_id: u64,
    text: String,
}

impl SpokenLine {
    fn for_reply(&self, turn: &Pending) -> bool {
        self.speaker == turn.actors.1.citizen_id
            && turn.topic == ExchangeTopic::Conversation
            && matches!(
                self.topic,
                ExchangeTopic::Greeting | ExchangeTopic::Conversation
            )
    }
}

impl Exchange {
    fn active(&self) -> bool {
        self.playing.is_some() || !self.pending.is_empty()
    }

    fn request_reply(&mut self, worker: &WorldMindWorker, now: f64) -> bool {
        let has_reply = self.pending.len() > 1;
        let Some(turn) = self.pending.front_mut() else {
            return false;
        };
        if !turn.social()
            || turn.prepared.is_some()
            || (turn.respond_by.is_some() && turn.retry_until.is_none())
            || now >= self.next_at
            || (has_reply && turn.topic == ExchangeTopic::Greeting)
        {
            return false;
        }
        // A paired greeting already has a grounded opener. Save the
        // worker slot for its reply while the first speaker has the floor.
        let listening = self.playing.as_ref().is_some_and(|event| {
            event.listener_id == Some(turn.speaker) && event.speaker_id == turn.actors.1.citizen_id
        });
        let deadline = *turn.respond_by.get_or_insert(if listening {
            self.next_at
        } else {
            self.next_at.min(now + RESPONSE_S)
        });
        let retry = turn.retry_until.take();
        if now >= deadline {
            return false;
        }
        let wall_deadline =
            retry.unwrap_or_else(|| Instant::now() + Duration::from_secs_f64(deadline - now));
        let prior = self.prior.as_ref().filter(|line| line.for_reply(turn));
        let owner = Arc::new(());
        match worker.submit_exchange(
            turn.request(prior.map(|line| line.text.as_str())),
            prior.map(|line| line.utterance_id),
            wall_deadline,
            Arc::downgrade(&owner),
        ) {
            Ok(ticket) => {
                turn.ticket = Some(ticket);
                turn.reply_owner = Some(owner);
                true
            }
            // One more attempt on the next simulation tick, within both
            // original deadlines. A full budget must never displace a job.
            Err(ShortSubmitError::Contended(until)) if retry.is_none() => {
                turn.retry_until = Some(until);
                false
            }
            Err(_) => false,
        }
    }
}

fn in_reach(a: &DialogueActorInput, b: &DialogueActorInput) -> bool {
    geom::hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]) <= MAX_DISTANCE_M
        && (!a.y.is_finite() || !b.y.is_finite() || (a.y - b.y).abs() < 1.5)
}

/// The model and the offline speaker use the same limited observations.
/// Exertion is a visible signal. The café's private fatigue score is not
/// part of DialogueActorInput, so it cannot be inferred from a drink.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Subject {
    Hurry,
    Stress,
    Tired,
    Drink(&'static str),
    Phone,
    Umbrella,
    Wave,
    Bump,
    Warm,
    Quiet,
}

impl Subject {
    fn prompt(self) -> &'static str {
        match self {
            Self::Hurry => "in a hurry",
            Self::Stress => "stressed",
            Self::Tired => "out of breath",
            Self::Drink("espresso") => "drinking espresso",
            Self::Drink("cappuccino") => "drinking cappuccino",
            Self::Drink(_) => "holding coffee",
            Self::Phone => "holding a phone",
            Self::Umbrella => "carrying an umbrella",
            Self::Wave => "a passerby waved at you",
            Self::Bump => "someone bumped into you",
            Self::Warm => "cheerful",
            Self::Quiet => "quiet today",
        }
    }
}

fn same_line(a: &str, b: &str) -> bool {
    let normalize = |c: char| !c.is_ascii_alphanumeric();
    a.trim_matches(normalize)
        .eq_ignore_ascii_case(b.trim_matches(normalize))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Question {
    Taste,
    Drink,
    Hurry,
    Time,
    Energy,
    Day,
}

fn question(text: &str) -> Option<Question> {
    if !text.trim_end().ends_with('?') {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    let contains = |terms: &[&str]| terms.iter().any(|word| lower.contains(word));
    let drink = contains(&["coffee", "drink", "espresso", "cappuccino", "cup"]);
    Some(if drink && contains(&["how", "good", "like"]) {
        Question::Taste
    } else if drink
        || contains(&[
            "what did you get",
            "what did you order",
            "what are you having",
        ])
    {
        Question::Drink
    } else if contains(&["hurry", "rush", "late"]) {
        Question::Hurry
    } else if contains(&["minute", "time to", "time for", "can you stay"]) {
        Question::Time
    } else if contains(&["tired", "winded", "breather", "worn out", "exhausted"]) {
        Question::Energy
    } else {
        Question::Day
    })
}

impl Pending {
    fn social(&self) -> bool {
        matches!(
            self.topic,
            ExchangeTopic::Greeting | ExchangeTopic::Conversation | ExchangeTopic::Farewell
        )
    }

    fn drink(&self, actor: &DialogueActorInput) -> Option<&'static str> {
        match (actor.in_venue, self.item.as_str()) {
            (true, "espresso") => Some("espresso"),
            (true, "cappuccino") => Some("cappuccino"),
            _ if actor.held_prop == HeldPropKind::CoffeeCup => Some("coffee"),
            _ => None,
        }
    }

    fn subject(&self, actor: &DialogueActorInput) -> Subject {
        if actor.schedule_pressure > 0.65 {
            return Subject::Hurry;
        }
        if actor.emotion.stress > 0.5 || actor.emotion.valence < -0.35 {
            return Subject::Stress;
        }
        if actor.exertion > 0.55 {
            return Subject::Tired;
        }
        if let Some(memory) = actor.strongest_player_memory
            && memory.actor_id == PLAYER_ACTOR_ID
            && memory.confidence >= 0.8
            && (0.0..=MEMORY_S).contains(&(self.offered_at - memory.time))
        {
            match memory.kind {
                MemoryKind::WaveFromPlayer => return Subject::Wave,
                MemoryKind::BumpedByPlayer => return Subject::Bump,
                _ => {}
            }
        }
        if let Some(item) = self.drink(actor) {
            return Subject::Drink(item);
        }
        match actor.held_prop {
            HeldPropKind::Phone => Subject::Phone,
            HeldPropKind::Umbrella => Subject::Umbrella,
            _ if actor.personality.sociability > 0.5 || actor.emotion.valence > 0.3 => {
                Subject::Warm
            }
            _ => Subject::Quiet,
        }
    }

    fn context_matches(&self, actor: &DialogueActorInput) -> bool {
        let original = &self.actors.0;
        self.subject(actor) == self.subject(original)
            && self.drink(actor) == self.drink(original)
            && actor.held_prop == original.held_prop
            && actor.has_umbrella == original.has_umbrella
    }

    fn request(&self, previous: Option<&str>) -> MindPromptPayload {
        let (actor, partner) = &self.actors;
        let subject = self.subject(actor);
        let task = match self.topic {
            ExchangeTopic::Greeting => "Greet your friend in 3-5 English words",
            ExchangeTopic::Farewell => "Say goodbye in 3-5 English words",
            _ if previous.and_then(question).is_some() => "Answer directly in 3-5 English words",
            _ if previous.is_some() && subject == Subject::Warm => "Say something nice in 3 words",
            _ if previous.is_some() => "Reply directly in 3-5 English words",
            _ => "Start a chat in 3-5 English words",
        };
        let context = previous
            .map(|line| format!("Friend: {line} "))
            .unwrap_or_default();
        let cue = subject.prompt();
        let mut prompt = match (previous, previous.and_then(question), self.drink(actor)) {
            (Some(line), Some(q @ (Question::Taste | Question::Drink)), Some(item))
                if self.topic == ExchangeTopic::Conversation =>
            {
                let drink = match item {
                    "espresso" => "an espresso",
                    "cappuccino" => "a cappuccino",
                    _ => "coffee",
                };
                let start = if q == Question::Taste { "It" } else { "I" };
                format!("You have {drink}. Start with '{start}'. Answer in 3 words: \"{line}\"")
            }
            _ => format!("{context}You: {cue}. {task}."),
        };
        if let Some(last) = self.recent.back() {
            let hint = format!(" Avoid: {last}");
            if prompt.len() + hint.len() < 128 {
                prompt.push_str(&hint);
            }
        }
        MindPromptPayload {
            citizen_id: self.speaker,
            citizen_name: String::new(),
            submitted_at_sim_s: self.offered_at,
            urgency: Urgency::Reactive,
            trigger: "resident_exchange".into(),
            system_prompt: String::new(),
            user_prompt: prompt,
            choices: Some(ResidentChoices {
                listeners: vec![partner.citizen_id],
                allow_approach: false,
                destinations: Vec::new(),
            }),
        }
    }

    fn receive(&mut self, line: String, previous: Option<&str>) {
        if self.recent.iter().any(|old| same_line(old, &line))
            || previous.is_some_and(|old| same_line(old, &line))
        {
            return;
        }
        let lower = line.to_ascii_lowercase();
        let words: Vec<_> = lower
            .split(|c: char| !c.is_ascii_alphabetic())
            .filter(|w| !w.is_empty())
            .collect();
        let has = |terms: &[&str]| words.iter().any(|word| terms.contains(word));
        if !has(&[
            "hi",
            "hey",
            "hello",
            "good",
            "nice",
            "happy",
            "morning",
            "today",
            "day",
            "you",
            "your",
            "i",
            "me",
            "my",
            "we",
            "us",
            "it",
            "how",
            "what",
            "thanks",
            "thank",
            "yeah",
            "yes",
            "no",
            "fine",
            "well",
            "great",
            "sure",
            "too",
            "same",
            "okay",
            "ok",
            "later",
            "bye",
            "goodbye",
            "care",
            "see",
            "been",
            "long",
            "time",
            "much",
            "pretty",
            "busy",
            "all",
            "right",
            "really",
            "glad",
            "likewise",
            "wonderful",
        ]) || DialogueDirector::mentions_transaction(&lower)
            || previous.is_some_and(|p| p.eq_ignore_ascii_case(&line))
        {
            return;
        }
        // Do not mistake a greeting for an expression of gratitude.
        // A third person needs an antecedent, and a half-finished echo
        // of the prompt is never a spoken response to the listener.
        let third_party = previous.is_some_and(|p| {
            p.split(|c: char| !c.is_ascii_alphabetic()).any(|word| {
                ["someone", "somebody", "passerby", "they", "them"]
                    .iter()
                    .any(|term| word.eq_ignore_ascii_case(term))
            })
        });
        if line.trim_end().ends_with([',', '-', '\''])
            || !third_party && has(&["them", "their", "they", "theirs", "themselves"])
            || previous.is_some_and(|p| {
                p.ends_with(['.', '!', '?']) && lower.starts_with(&p.to_ascii_lowercase())
            })
        {
            return;
        }
        let gratitude = previous.is_some_and(|p| {
            p.split(|c: char| !c.is_ascii_alphabetic())
                .any(|w| w.eq_ignore_ascii_case("thanks") || w.eq_ignore_ascii_case("thank"))
        });
        if !gratitude
            && (lower.contains("you're welcome")
                || lower.contains("you are welcome")
                || lower.starts_with("no problem")
                || lower.starts_with("my pleasure"))
        {
            return;
        }
        let greeting = has(&[
            "hi",
            "hey",
            "hello",
            "morning",
            "afternoon",
            "evening",
            "welcome",
            "see",
            "glad",
        ]);
        let relevant = match self.topic {
            ExchangeTopic::Greeting => greeting,
            ExchangeTopic::Farewell => has(&[
                "goodbye", "bye", "later", "care", "see", "catch", "leaving", "run", "go",
            ]),
            ExchangeTopic::Conversation => {
                // A reply to a greeting should acknowledge the other person
                // or ask after them. A transaction is never a social reply.
                greeting
                    || has(&[
                        "you", "your", "too", "likewise", "same", "thanks", "thank", "how", "what",
                    ])
                    || previous.is_some_and(|p| p.ends_with('?'))
            }
            _ => false,
        };
        if relevant {
            let actor = &self.actors.0;
            let subject = self.subject(actor);
            let drink = self.drink(actor);
            // The model may phrase a turn but cannot introduce an unobserved
            // purchase, another person's memories or the wrong drink.
            if (has(&["espresso"]) && drink != Some("espresso"))
                || (has(&["cappuccino"]) && drink != Some("cappuccino"))
                || (has(&["coffee", "cup", "drink"]) && drink.is_none())
                || (has(&["phone", "texting"])
                    && (actor.held_prop != HeldPropKind::Phone || has(&["you", "your"])))
                || (has(&["umbrella"])
                    && !actor.has_umbrella
                    && actor.held_prop != HeldPropKind::Umbrella)
                || (has(&["wave", "waved"]) && (subject != Subject::Wave || has(&["you", "your"])))
                || (has(&["bump", "bumped"]) && (subject != Subject::Bump || has(&["you", "your"])))
            {
                return;
            }
            if let Some(q) = previous.and_then(question) {
                // A question needs an answer, not another opening. A short
                // answer may still end with a reciprocal question.
                let answered = match q {
                    Question::Taste => {
                        drink.is_some()
                            && has(&[
                                "good",
                                "great",
                                "fine",
                                "nice",
                                "strong",
                                "hot",
                                "okay",
                                "delicious",
                                "sweet",
                                "bitter",
                                "smooth",
                            ])
                    }
                    Question::Drink if drink.is_some() => {
                        has(&["espresso", "cappuccino", "coffee", "cup"])
                            && !has(&["nothing", "none", "without"])
                    }
                    Question::Drink => has(&["nothing", "none"]),
                    Question::Time | Question::Hurry => has(&[
                        "yes", "yeah", "no", "minute", "time", "hurry", "rush", "sure",
                    ]),
                    Question::Energy => has(&[
                        "tired",
                        "winded",
                        "exhausted",
                        "yes",
                        "yeah",
                        "no",
                        "fine",
                        "okay",
                        "good",
                        "well",
                    ]),
                    Question::Day => has(&[
                        "good",
                        "great",
                        "fine",
                        "well",
                        "busy",
                        "long",
                        "rough",
                        "okay",
                        "ok",
                        "tired",
                        "stressed",
                        "wonderful",
                        "happy",
                        "alright",
                    ]),
                };
                if !answered
                    || lower.starts_with("how are you")
                    || lower.starts_with("hello")
                    || matches!(q, Question::Taste | Question::Drink) && lower.ends_with('?')
                {
                    return;
                }
            } else if previous.is_some()
                && has(&["hi", "hey", "hello"])
                && (lower.ends_with('?') || has(&["how"]))
            {
                return;
            }
            let emotion = if actor.schedule_pressure > 0.65 {
                "rushed"
            } else if actor.personality.sociability > 0.5 {
                "warm"
            } else {
                "calm"
            };
            self.answer = Some((line, emotion));
        }
    }

    fn choose(&self, lines: &[&'static str]) -> String {
        let start = self.variation % lines.len();
        (0..lines.len())
            .map(|i| lines[(start + i) % lines.len()])
            .find(|line| !self.recent.iter().any(|old| same_line(old, line)))
            .unwrap_or(lines[start])
            .to_owned()
    }

    fn answer_question(&self, q: Question, actor: &DialogueActorInput, subject: Subject) -> String {
        match q {
            Question::Taste if self.drink(actor).is_some() => self.choose(&[
                "Pretty good, actually.",
                "It's nice and smooth.",
                "I'm enjoying it.",
            ]),
            Question::Taste => "I'd love some coffee.".into(),
            Question::Drink => match self.drink(actor) {
                Some("espresso") => self.choose(&[
                    "Mine's an espresso.",
                    "I got an espresso.",
                    "An espresso for me.",
                ]),
                Some("cappuccino") => self.choose(&[
                    "I got a cappuccino.",
                    "Mine's a cappuccino.",
                    "A cappuccino for me.",
                ]),
                Some(_) => self.choose(&[
                    "Just coffee for me.",
                    "I'm having coffee.",
                    "I've got my coffee.",
                ]),
                None => "I could use one.".into(),
            },
            Question::Time if subject == Subject::Hurry => {
                self.choose(&["Just a minute.", "Only a moment.", "Not much time."])
            }
            Question::Time => self.choose(&[
                "Yeah, I've got time.",
                "I'm here for now.",
                "I can stay a bit.",
            ]),
            Question::Hurry if subject == Subject::Hurry => self.choose(&[
                "Yeah, a little.",
                "I'm cutting it close.",
                "I can't stay long.",
            ]),
            Question::Hurry => self.choose(&["No, I'm okay.", "No rush for me.", "I've got time."]),
            Question::Energy if subject == Subject::Tired => self.choose(&[
                "Yeah, I'm winded.",
                "I need a breather.",
                "A little worn out.",
            ]),
            Question::Energy => {
                self.choose(&["I'm doing okay.", "Not too tired.", "I'm all right."])
            }
            Question::Day if subject == Subject::Hurry => self.choose(&[
                "Busy. I'm in a hurry.",
                "A little rushed.",
                "I've got to hurry.",
            ]),
            Question::Day if subject == Subject::Stress => self.choose(&[
                "It's been a long day.",
                "Pretty stressful.",
                "I've had a rough day.",
            ]),
            Question::Day if subject == Subject::Tired => self.choose(&[
                "I'm a bit winded.",
                "I needed a breather.",
                "I'm catching my breath.",
            ]),
            Question::Day if subject == Subject::Warm => self.choose(&[
                "Pretty good, thanks.",
                "I'm doing well.",
                "My day's going well.",
            ]),
            Question::Day => self.choose(&["I'm doing okay.", "Not too bad.", "I'm all right."]),
        }
    }

    fn conversation(&self, actor: &DialogueActorInput, previous: Option<&str>) -> String {
        let subject = self.subject(actor);
        if let Some(q) = previous.and_then(question) {
            return self.answer_question(q, actor, subject);
        }
        if let Some(text) = previous {
            let prior = text.to_ascii_lowercase();
            if prior.contains("wave") {
                return self.choose(&["That's nice of them.", "A friendly face!", "That's sweet."]);
            }
            if prior.contains("bump")
                || prior.contains("rough")
                || prior.contains("stress")
                || prior.contains("long day")
            {
                return self.choose(&["That sounds rough.", "Are you okay?", "That's a lot."]);
            }
            if prior.contains("hurry")
                || prior.contains("rush")
                || prior.contains("minute")
                || prior.contains("can't stay")
            {
                return self.choose(&[
                    "I'll keep it short.",
                    "Just a quick chat.",
                    "I'll be brief.",
                ]);
            }
            if prior.contains("coffee")
                || prior.contains("espresso")
                || prior.contains("cappuccino")
            {
                return self.choose(&[
                    "How's your coffee?",
                    "Do you like the coffee?",
                    "How's that drink?",
                ]);
            }
            if prior.contains("breath") || prior.contains("winded") || prior.contains("tired") {
                return self.choose(&["Take a second.", "You doing okay?", "Want a breather?"]);
            }
            if prior.contains("hi ")
                || prior.contains("hello")
                || prior.contains("hey")
                || prior.contains("see you")
                || prior.contains("catch up")
            {
                return match subject {
                    Subject::Hurry => "Hi! Just a minute.".into(),
                    Subject::Stress | Subject::Tired => "Hi. I needed this.".into(),
                    Subject::Drink(_) => self.choose(&[
                        "Hey, this coffee helps.",
                        "Hi! I needed this coffee.",
                        "Hey, how's your day?",
                    ]),
                    Subject::Warm => self.choose(&[
                        "Good to see you too.",
                        "Hey, you too!",
                        "Glad we're chatting.",
                    ]),
                    _ => self.choose(&[
                        "Hi, good to see you.",
                        "Nice to see you.",
                        "I'm glad we met.",
                    ]),
                };
            }
        }
        match subject {
            Subject::Hurry => self.choose(&[
                "I've only got a minute.",
                "I'm in a hurry.",
                "I can't stay long.",
            ]),
            Subject::Stress => self.choose(&[
                "It's been a long day.",
                "I'm a little stressed.",
                "I needed this break.",
            ]),
            Subject::Tired => self.choose(&[
                "I'm a bit winded.",
                "I need a breather.",
                "I'm catching my breath.",
            ]),
            Subject::Wave => self.choose(&[
                "Someone waved at me.",
                "I got a friendly wave.",
                "A wave made me smile.",
            ]),
            Subject::Bump => self.choose(&[
                "Someone bumped into me.",
                "I got bumped earlier.",
                "I had a little bump.",
            ]),
            Subject::Drink("espresso") => self.choose(&[
                "This espresso helps.",
                "I needed that espresso.",
                "I got an espresso.",
            ]),
            Subject::Drink("cappuccino") => self.choose(&[
                "This cappuccino helps.",
                "I got a cappuccino.",
                "I needed a cappuccino.",
            ]),
            Subject::Drink(_) => self.choose(&[
                "I needed this coffee.",
                "This coffee helps.",
                "I got my coffee.",
            ]),
            Subject::Phone => self.choose(&[
                "I've got my phone.",
                "Here, I've got my phone.",
                "I'm holding my phone.",
            ]),
            Subject::Umbrella => self.choose(&[
                "I brought my umbrella.",
                "I've got my umbrella.",
                "I came prepared.",
            ]),
            Subject::Warm => self.choose(&[
                "How's your day going?",
                "How are things?",
                "How have you been?",
            ]),
            Subject::Quiet => {
                self.choose(&["You doing okay?", "How's your day?", "Feeling all right?"])
            }
        }
    }

    fn service_line(
        topic: ExchangeTopic,
        actor: &DialogueActorInput,
        item: &str,
    ) -> Option<(String, &'static str)> {
        let warm = actor.personality.sociability > 0.5;
        let rushed = actor.schedule_pressure > 0.65;
        let mood = if rushed {
            "rushed"
        } else if warm {
            "warm"
        } else {
            "calm"
        };
        let vowel = item.starts_with(['a', 'e', 'i', 'o', 'u']);
        let text = match topic {
            ExchangeTopic::Order if rushed => format!("Just the {item}, please."),
            ExchangeTopic::Order if warm => {
                let article = if vowel { "an" } else { "a" };
                format!("Could I get {article} {item}, please?")
            }
            ExchangeTopic::Order if vowel => format!("An {item}, please."),
            ExchangeTopic::Order => format!("A {item}, please."),
            ExchangeTopic::Confirm => format!("One {item}. Got it."),
            ExchangeTopic::Unavailable => format!("Sorry, we're out of {item}."),
            ExchangeTopic::InsufficientFunds => "I'm a little short. Sorry.".into(),
            ExchangeTopic::Ready => format!("Your {item} is ready."),
            ExchangeTopic::Conversation | ExchangeTopic::Greeting | ExchangeTopic::Farewell => {
                return None;
            }
        };
        Some((text, mood))
    }

    fn line(&self, actor: &DialogueActorInput, previous: Option<&str>) -> (String, &'static str) {
        if let Some(answer) = &self.answer {
            return answer.clone();
        }
        let warm = actor.personality.sociability > 0.5;
        let rushed = actor.schedule_pressure > 0.65;
        let mood = if rushed {
            "rushed"
        } else if warm {
            "warm"
        } else {
            "calm"
        };
        let text = match self.topic {
            ExchangeTopic::Greeting if rushed => "Hey, just a minute.".into(),
            ExchangeTopic::Greeting if warm => self.choose(&[
                "Hey, good to see you!",
                "Hi, good to catch up!",
                "Hey, nice to see you!",
            ]),
            ExchangeTopic::Greeting => self.choose(&[
                "Oh, hi there.",
                "Hello, good to see you.",
                "Hi. Nice to see you.",
            ]),
            ExchangeTopic::Conversation => self.conversation(actor, previous),
            ExchangeTopic::Farewell if rushed => "I've got to run. See you!".into(),
            ExchangeTopic::Farewell => {
                self.choose(&["See you later.", "Take care, okay?", "See you around."])
            }
            topic => return Self::service_line(topic, actor, &self.item).expect("service topic"),
        };
        (text, mood)
    }
}

impl DialogueDirector {
    /// Only service turns have corresponding transaction facts. Apply the
    /// same word boundaries to unsolicited walking speech and social replies.
    pub(crate) fn mentions_transaction(line: &str) -> bool {
        const TERMS: &[&str] = &[
            "pay", "paid", "order", "ordered", "charge", "charged", "money", "cash",
            "dollars", "buy", "bought", "price", "bill", "owe", "promise", "reserved",
            "reservation",
        ];
        line.split(|c: char| !c.is_ascii_alphabetic())
            .any(|word| TERMS.iter().any(|term| word.eq_ignore_ascii_case(term)))
    }

    /// Give a nearby neural voice time to synthesize a likely line. This only
    /// warms the voice cache. The eventual turn is independently validated.
    pub(crate) fn prepare_exchange(
        &mut self,
        speaker: &DialogueActorInput,
        listener: &DialogueActorInput,
        topic: ExchangeTopic,
        item: &str,
        ear: [f64; 3],
        now: f64,
    ) {
        if !now.is_finite()
            || speaker.citizen_id == listener.citizen_id
            || ![speaker, listener].iter().all(|a| {
                geom::hypot(a.pos[0] - ear[0], a.pos[1] - ear[2]) <= DIALOGUE_PREBUFFER_RADIUS_M
            })
        {
            return;
        }
        let Some((text, emotion_tag)) = Pending::service_line(topic, speaker, item) else {
            return;
        };
        let voice = NpcVoiceProfile::for_citizen(
            speaker.citizen_id,
            self.seed,
            speaker.age_group,
            speaker.occupation,
            speaker.personality,
        );
        let utt = DialogueUtterance {
            est_duration_s: estimate_speech_duration_s(
                &text,
                voice.speaking_rate,
                speaker.emotion.arousal,
            ),
            text,
            topic: DialogueTopic::CafeBanter,
            turn_index: 0,
            emotion_tag,
            slm_context_json: String::new(),
            pre_authored_by_llm: false,
        };
        self.emit_event(
            speaker,
            Some(listener.citizen_id),
            listener.eye_pos(),
            voice,
            utt,
            PRIORITY_EXCHANGE,
            true,
            false,
            now + DIALOGUE_LOOKAHEAD_MAX_S,
            now,
        );
    }

    pub(crate) fn exchange_partner(&self, id: u32) -> Option<u32> {
        self.exchanges.iter().find_map(|(&(a, b), exchange)| {
            if !exchange.active() {
                return None;
            }
            if a == id {
                Some(b)
            } else if b == id {
                Some(a)
            } else {
                None
            }
        })
    }

    /// Admit one turn per revision. Repeated snapshots do not retrigger it.
    /// Only the latest pending intention from a given speaker survives.
    pub fn offer_exchange(&mut self, turn: ExchangeTurn<'_>, now: f64) -> bool {
        let a = turn.speaker.citizen_id;
        let b = turn.listener.citizen_id;
        if a == b
            || a == crate::output::ID_NONE
            || b == crate::output::ID_NONE
            || !now.is_finite()
            || !in_reach(turn.speaker, turn.listener)
            || [a, b].iter().any(|&id| {
                self.exchange_partner(id)
                    .is_some_and(|other| other != a && other != b)
            })
        {
            return false;
        }
        let pair = canonical_pair(a, b);
        if self
            .conversations
            .keys()
            .any(|&(x, y)| [a, b].contains(&x) || [a, b].contains(&y))
            || self.active_speech.iter().any(|(&id, speech)| {
                now < speech.ends_at_s
                    && [a, b].contains(&id)
                    && !self.exchanges.get(&pair).is_some_and(|e| {
                        e.playing
                            .as_ref()
                            .is_some_and(|ev| ev.utterance_id == speech.utterance_id)
                    })
            })
        {
            return false;
        }
        if !self.exchanges.contains_key(&pair) && self.exchanges.len() >= MAX_PAIRS {
            let Some(oldest) = self
                .exchanges
                .iter()
                .filter(|(_, e)| !e.active())
                .min_by(|a, b| a.1.remembered_until.total_cmp(&b.1.remembered_until))
                .map(|(&key, _)| key)
            else {
                return false;
            };
            self.exchanges.remove(&oldest);
        }
        let exchange = self.exchanges.entry(pair).or_default();
        if !exchange.active() && now >= exchange.remembered_until {
            *exchange = Exchange::default();
        }
        // A separate chat later in the visit may vary its wording using
        // recent history, but it is no longer a reply to the last question.
        if !exchange.active() && now - exchange.next_at > REPLY_CONTEXT_S {
            exchange.prior = None;
        }
        let side = usize::from(a == pair.1);
        if exchange.seen[side] == Some((turn.revision, turn.topic)) {
            return false;
        }
        exchange.seen[side] = Some((turn.revision, turn.topic));
        exchange.remembered_until = now + MEMORY_S;
        exchange.pending.retain(|p| p.speaker != a);
        let pending = Pending {
            speaker: a,
            topic: turn.topic,
            item: turn.item.chars().take(32).collect(),
            variation: (Key::new()
                .int(self.seed as u64)
                .str("-social-")
                .int(a as u64)
                .sep()
                .int(b as u64)
                .draw()
                * 65536.0) as usize
                + (turn.revision % 64) as usize,
            recent: exchange.recent[side].clone(),
            offered_at: now,
            ticket: None,
            reply_owner: None,
            answer: None,
            prepared: None,
            actors: (*turn.speaker, *turn.listener),
            respond_by: None,
            retry_until: None,
            voice: NpcVoiceProfile::for_citizen(
                a,
                self.seed,
                turn.speaker.age_group,
                turn.speaker.occupation,
                turn.speaker.personality,
            ),
        };
        if exchange.pending.is_empty() {
            let delay = if pending.social() { RESPONSE_S } else { 0.14 };
            exchange.next_at = exchange.next_at.max(now + delay);
        }
        exchange.pending.push_back(pending);
        self.last_eye_pos.insert(a, turn.speaker.eye_pos());
        self.last_eye_pos.insert(b, turn.listener.eye_pos());
        true
    }

    /// Disable model input without discarding the conversation. Prepared
    /// lines have already been sent to local speech and must remain stable.
    pub(crate) fn cancel_planner_exchanges(&mut self) {
        for exchange in self.exchanges.values_mut() {
            for turn in &mut exchange.pending {
                turn.ticket = None;
                turn.reply_owner = None;
                turn.retry_until = None;
                if turn.prepared.is_none() {
                    turn.answer = None;
                    turn.respond_by = None;
                }
            }
        }
    }

    pub(crate) fn active_listener(&self, cid: u32, now: f64) -> Option<u32> {
        self.active_speech
            .get(&cid)
            .filter(|s| now >= s.started_at_s && now < s.ends_at_s)
            .and_then(|s| s.listener_id)
    }

    /// The interaction layer may run without the ambient behavior switch.
    /// Update only the pair exchange and gaze, never street chatter.
    pub(crate) fn step_exchange_only(
        &mut self,
        actors: &[DialogueActorInput],
        listener: [f64; 3],
        now: f64,
    ) {
        self.last_time = now;
        self.prune_expired(now);
        self.last_eye_pos.clear();
        self.last_listener_traits.clear();
        if self.exchanges.is_empty() {
            return;
        }
        let map = actors
            .iter()
            .map(|actor| {
                self.last_eye_pos.insert(actor.citizen_id, actor.eye_pos());
                self.last_listener_traits.insert(
                    actor.citizen_id,
                    (actor.personality.sociability, actor.emotion.valence),
                );
                (actor.citizen_id, actor)
            })
            .collect();
        self.step_exchanges(&map, listener, now);
    }

    /// The planner supplies its existing worker. Without it, the very same
    /// turn deadlines and actor checks apply to the offline path.
    pub fn poll_exchanges(&mut self, worker: &WorldMindWorker, now: f64) {
        self.poll_exchanges_following(worker, now, None);
    }

    pub(crate) fn poll_exchanges_following(
        &mut self,
        worker: &WorldMindWorker,
        now: f64,
        followed: Option<u32>,
    ) {
        for _ in 0..16 {
            let Some((ticket, reply)) = worker.try_exchange() else {
                break;
            };
            if self.accept_exchange(ticket, reply, now) {
                worker.rejected_exchange();
            }
        }
        // Only prefer the observed pair for optional model phrasing. The
        // simulation still chooses partners, actions, timing and service.
        let preferred = followed.and_then(|id| {
            self.exchange_partner(id)
                .map(|other| canonical_pair(id, other))
        });
        if let Some(pair) = preferred
            && let Some(exchange) = self.exchanges.get_mut(&pair)
        {
            self.stats.exchange_requests += u64::from(exchange.request_reply(worker, now));
        }
        for (&pair, exchange) in &mut self.exchanges {
            if preferred != Some(pair) {
                self.stats.exchange_requests += u64::from(exchange.request_reply(worker, now));
            }
        }
    }

    /// Returns true only for a timely, correctly addressed but ungrounded line.
    fn accept_exchange(&mut self, ticket: u64, reply: ExchangeLine, now: f64) -> bool {
        let pair = canonical_pair(reply.speaker, reply.listener);
        if let Some(exchange) = self.exchanges.get_mut(&pair)
            && let Some(turn) = exchange.pending.front_mut()
            && turn.ticket == Some(ticket)
            && turn.speaker == reply.speaker
            && turn.actors.1.citizen_id == reply.listener
            && now < exchange.next_at
            && turn.respond_by.is_none_or(|t| now < t)
            && turn.prepared.is_none()
        {
            let prior = exchange.prior.as_ref().filter(|line| line.for_reply(turn));
            if prior.map(|line| line.utterance_id) != reply.source_utterance {
                self.stats.exchange_late_results += 1;
                return false;
            }
            turn.receive(reply.line, prior.map(|line| line.text.as_str()));
            return turn.answer.is_none();
        }
        self.stats.exchange_late_results += 1;
        false
    }

    /// Revalidate social context after the simulation has advanced both
    /// participants. People can remain in earshot after leaving an activity.
    pub(crate) fn retain_social_pairs(&mut self, now: f64, valid: impl Fn(u32, u32) -> bool) {
        let mut invalid = Vec::new();
        for (&(a, b), exchange) in &self.exchanges {
            let social = exchange.pending.front().is_some_and(Pending::social)
                || exchange
                    .playing
                    .as_ref()
                    .is_some_and(|e| e.topic == DialogueTopic::SmallTalk);
            if social && !valid(a, b) {
                invalid.push(a);
            }
        }
        for id in invalid {
            self.interrupt_exchange(id, now);
        }
    }

    /// A cut is its own event, so consumers that missed the opening frame
    /// can still invalidate pending speech and reset the mouth immediately.
    pub fn interrupt_exchange(&mut self, citizen: u32, now: f64) -> bool {
        let Some(other) = self.exchange_partner(citizen) else {
            return false;
        };
        let pair = canonical_pair(citizen, other);
        let exchange = self.exchanges.get_mut(&pair).unwrap();
        exchange.pending.clear();
        exchange.prior = None;
        exchange.recent = Default::default();
        exchange.next_at = now;
        self.recent_events.retain(|e| {
            !(e.exchange
                && e.lookahead_prebuffer
                && e.listener_id
                    .is_some_and(|listener| canonical_pair(e.speaker_id, listener) == pair))
        });
        if let Some(mut event) = exchange.playing.take() {
            if self
                .active_speech
                .get(&event.speaker_id)
                .is_some_and(|s| s.utterance_id == event.utterance_id)
            {
                self.active_speech.remove(&event.speaker_id);
            }
            self.recent_events
                .retain(|e| e.utterance_id != event.utterance_id);
            event.utterance_id = self.next_utterance_id;
            self.next_utterance_id = self.next_utterance_id.saturating_add(1);
            event.started_at_s = now;
            event.est_duration_s = 0.0;
            event.text.clear();
            event.interrupt_speaker = true;
            self.recent_events.push_back(event);
            if self.recent_events.len() > MAX_RECENT_DIALOGUE_EVENTS {
                self.recent_events.pop_front();
            }
        }
        self.stats.exchange_interruptions += 1;
        true
    }

    pub(super) fn step_exchanges(
        &mut self,
        actors: &HashMap<u32, &DialogueActorInput>,
        listener: [f64; 3],
        now: f64,
    ) {
        if self.exchanges.is_empty() {
            return;
        }
        self.exchanges
            .retain(|_, e| e.active() || e.remembered_until > now);
        // Copy only the bounded set of participants. Removing an exchange
        // while emitting a line avoids holding a map borrow across emit_event.
        let pairs: Vec<_> = self.exchanges.keys().copied().collect();
        for pair in pairs {
            if !self.exchanges[&pair].active() {
                continue;
            }
            let participants = actors.get(&pair.0).zip(actors.get(&pair.1));
            let Some((&a, &b)) = participants.filter(|&(a, b)| {
                in_reach(a, b)
                    && [a, b].iter().any(|p| {
                        geom::hypot(p.pos[0] - listener[0], p.pos[1] - listener[2])
                            <= DIALOGUE_HEAR_RADIUS_M
                    })
            }) else {
                self.interrupt_exchange(pair.0, now);
                continue;
            };
            let mut exchange = self.exchanges.remove(&pair).unwrap();
            if exchange
                .playing
                .as_ref()
                .is_some_and(|e| now >= e.started_at_s + f64::from(e.est_duration_s))
            {
                exchange.playing = None;
            }
            if let Some(turn) = exchange.pending.front_mut() {
                let (speaker, partner) = if turn.speaker == pair.0 {
                    (a, b)
                } else {
                    (b, a)
                };
                // A prepared line can become stale while the partner is still
                // speaking. Withdraw the preview and choose the grounded reply
                // at the original turn time, without another model request.
                if turn.answer.is_some() && !turn.context_matches(speaker) {
                    turn.answer = None;
                    turn.prepared = None;
                    turn.ticket = None;
                    turn.reply_owner = None;
                    turn.respond_by = Some(now);
                    self.recent_events.retain(|event| {
                        !(event.lookahead_prebuffer && event.exchange && event.pre_authored_by_llm
                            && event.speaker_id == speaker.citizen_id
                            && event.listener_id == Some(partner.citizen_id))
                    });
                }
                // Capture the live participants until a model request or a
                // preview binds the wording to this particular observation.
                if turn.ticket.is_none() && turn.prepared.is_none() {
                    turn.actors = (*speaker, *partner);
                }
                // No late answer may change a line already sent to synthesis.
                let response_due = turn.respond_by.is_some_and(|t| {
                    now >= t || (turn.ticket.is_none() && turn.retry_until.is_none())
                });
                if turn.prepared.is_none()
                    && (!turn.social()
                        || turn.answer.is_some()
                        || response_due
                        || now >= exchange.next_at)
                {
                    // The chosen line is final. A worker still running after
                    // local fallback has no reason to occupy the next turn's slot.
                    turn.reply_owner = None;
                    let prior = exchange.prior.as_ref().filter(|line| line.for_reply(turn));
                    let (text, emotion_tag) =
                        turn.line(speaker, prior.map(|line| line.text.as_str()));
                    let utt = DialogueUtterance {
                        est_duration_s: estimate_speech_duration_s(
                            &text,
                            turn.voice.speaking_rate,
                            speaker.emotion.arousal,
                        ),
                        text,
                        topic: if turn.social() {
                            DialogueTopic::SmallTalk
                        } else {
                            DialogueTopic::CafeBanter
                        },
                        turn_index: exchange.index,
                        emotion_tag,
                        // An already grounded turn must not be rewritten by the speech sidecar.
                        slm_context_json: String::new(),
                        pre_authored_by_llm: turn.answer.is_some(),
                    };
                    if now < exchange.next_at {
                        self.emit_event(
                            speaker,
                            Some(partner.citizen_id),
                            partner.eye_pos(),
                            turn.voice.clone(),
                            utt.clone(),
                            PRIORITY_EXCHANGE,
                            true,
                            false,
                            exchange.next_at,
                            now,
                        );
                    }
                    turn.prepared = Some(utt);
                }
                if now >= exchange.next_at && exchange.playing.is_none() {
                    let mut turn = exchange.pending.pop_front().unwrap();
                    let utt = turn.prepared.take().unwrap();
                    let event = self.emit_event(
                        speaker,
                        Some(partner.citizen_id),
                        partner.eye_pos(),
                        turn.voice,
                        utt,
                        PRIORITY_EXCHANGE,
                        false,
                        false,
                        now,
                        now,
                    );
                    self.stats.exchange_turns += 1;
                    if event.pre_authored_by_llm {
                        self.stats.exchange_model_turns += 1;
                    }
                    self.stats.exchange_max_wait_ms = self
                        .stats
                        .exchange_max_wait_ms
                        .max(((now - turn.offered_at) * 1000.0).round() as u64);
                    exchange.next_at = now + f64::from(event.est_duration_s) + REPLY_PAUSE_S;
                    exchange.index = (exchange.index + 1) % (MAX_CONVERSATION_TURNS + 1);
                    if event.topic == DialogueTopic::SmallTalk {
                        let recent = &mut exchange.recent[usize::from(event.speaker_id == pair.1)];
                        if recent.len() == 2 {
                            recent.pop_front();
                        }
                        recent.push_back(event.text.clone());
                    }
                    exchange.prior = Some(SpokenLine {
                        speaker: event.speaker_id,
                        topic: turn.topic,
                        utterance_id: event.utterance_id,
                        text: event.text.clone(),
                    });
                    exchange.playing = Some(event);
                }
            }
            self.exchanges.insert(pair, exchange);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::sample_actor;
    use super::*;

    fn actors() -> [DialogueActorInput; 2] {
        [sample_actor(17, [0., 0.]), sample_actor(32, [1., 0.])]
    }

    fn offer(
        d: &mut DialogueDirector,
        actors: &[DialogueActorInput; 2],
        side: usize,
        topic: ExchangeTopic,
        revision: u64,
        now: f64,
    ) -> bool {
        d.offer_exchange(
            ExchangeTurn {
                speaker: &actors[side],
                listener: &actors[1 - side],
                topic,
                item: "espresso",
                revision,
            },
            now,
        )
    }

    fn step(d: &mut DialogueDirector, actors: &[DialogueActorInput], now: f64) {
        d.step(
            actors,
            &[],
            &[],
            &RelationshipGraph::default(),
            [0.; 3],
            None,
            0.,
            10.,
            now,
            1. / 60.,
        );
    }

    #[test]
    fn speculative_speech_is_inaudible_and_has_no_turn_or_transcript() {
        let mut d = DialogueDirector::new(42);
        let a = actors();
        d.prepare_exchange(&a[0], &a[1], ExchangeTopic::Order, "espresso", [55.; 3], 0.);
        d.prepare_exchange(&a[0], &a[1], ExchangeTopic::Conversation, "", [0.; 3], 0.);
        assert_eq!(d.recent_events().count(), 0);
        d.prepare_exchange(
            &a[0],
            &a[1],
            ExchangeTopic::Order,
            "cappuccino",
            [0.; 3],
            0.,
        );
        let prepared = d.recent_events().next().unwrap();
        assert!(prepared.lookahead_prebuffer && prepared.text.contains("cappuccino"));
        assert!(d.exchanges.is_empty());
        assert!(d.active_speech.is_empty());
        assert!(d.social_lines_since(0).is_empty());
        d.interrupt_exchange(17, 1.);
        d.step_exchange_only(&a, [0.; 3], 6.);
        assert_eq!(d.stats.exchange_turns, 0);
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Order, 1, 7.));
        d.step_exchange_only(&a, [0.; 3], 7.2);
        let played: Vec<_> = d
            .recent_events()
            .filter(|e| !e.lookahead_prebuffer)
            .collect();
        assert_eq!(played.len(), 1);
        assert!(played[0].text.contains("espresso"));
        assert!(!played[0].text.contains(" a espresso"));
    }

    #[test]
    fn repeated_table_conversations_use_the_live_drink_and_vary_by_turn() {
        let run = || {
            let mut d = DialogueDirector::new(42);
            let mut a = actors();
            for actor in &mut a {
                actor.in_venue = true;
                actor.outdoors = false;
                actor.held_prop = HeldPropKind::CoffeeCup;
            }
            let mut lines = Vec::new();
            for revision in 1..=3 {
                let start = (revision - 1) as f64 * 20.0;
                assert!(offer(
                    &mut d,
                    &a,
                    0,
                    ExchangeTopic::Conversation,
                    revision,
                    start
                ));
                assert!(offer(
                    &mut d,
                    &a,
                    1,
                    ExchangeTopic::Conversation,
                    revision,
                    start
                ));
                d.step_exchange_only(&a, [0.; 3], start + RESPONSE_S);
                let exchange = &d.exchanges[&(17, 32)];
                let opening = exchange.playing.as_ref().unwrap();
                assert!(opening.text.contains("espresso"));
                let due = exchange.next_at;
                d.step_exchange_only(&a, [0.; 3], due);
                let reply = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
                assert!(
                    reply.text.ends_with('?')
                        && (reply.text.contains("coffee") || reply.text.contains("drink"))
                );
                lines.push(reply.text.clone());
                d.step_exchange_only(&a, [0.; 3], due + 5.);
            }
            lines
        };
        let lines = run();
        assert_eq!(lines, run());
        assert_ne!(lines[0], lines[1]);
        assert_ne!(lines[1], lines[2]);
        assert_ne!(lines[0], lines[2]);
    }

    #[test]
    fn social_questions_get_an_answer_grounded_in_the_speakers_current_state() {
        let mut d = DialogueDirector::new(7);
        let mut a = actors();
        a[0].in_venue = true;
        a[0].held_prop = HeldPropKind::CoffeeCup;
        a[0].schedule_pressure = 0.9;
        offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.);
        let turn = &mut d.exchanges.get_mut(&(17, 32)).unwrap().pending[0];
        let answer = turn.line(&a[0], Some("What did you get?")).0;
        assert!(answer.contains("espresso") && !answer.ends_with('?'));
        let taste = turn.line(&a[0], Some("How's your coffee?")).0;
        assert!(!taste.contains("espresso") && !taste.ends_with('?'));
        assert_ne!(
            turn.line(&a[0], Some("Got a minute?")).0,
            turn.line(&a[0], Some("Are you in a hurry?")).0
        );
        turn.receive("Hello! How are you?".into(), Some("How are you?"));
        assert!(turn.answer.is_none());
        turn.receive("I got a cappuccino.".into(), Some("What did you get?"));
        assert!(turn.answer.is_none());
        turn.receive("I've got an espresso.".into(), Some("What did you get?"));
        assert!(turn.answer.is_some());
    }

    #[test]
    fn drink_replies_answer_the_actual_question_and_preserve_ownership() {
        let mut d = DialogueDirector::new(7);
        let mut a = actors();
        a[0].in_venue = true;
        a[0].held_prop = HeldPropKind::CoffeeCup;
        offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.);
        let turn = &mut d.exchanges.get_mut(&(17, 32)).unwrap().pending[0];
        for (question, valid, invalid) in [
            ("How's your coffee?", "It's good.", "I'm drinking espresso."),
            (
                "What did you order?",
                "I'm drinking espresso.",
                "I got nothing.",
            ),
            ("What are you drinking?", "I got espresso.", "Your coffee?"),
        ] {
            let query = turn.request(Some(question));
            assert!(query.user_prompt.contains(question) && query.user_prompt.contains("espresso"));
            assert!(query.user_prompt.len() < 128);
            turn.receive(invalid.into(), Some(question));
            assert!(turn.answer.is_none(), "{invalid}");
            turn.receive(valid.into(), Some(question));
            assert_eq!(turn.answer.take().unwrap().0, valid);
        }
    }

    #[test]
    fn a_recent_player_memory_is_never_attributed_to_the_friend() {
        let mut d = DialogueDirector::new(42);
        let mut a = actors();
        a[0].strongest_player_memory = Some(MemoryEntry {
            time: 1.,
            actor_id: PLAYER_ACTOR_ID,
            kind: MemoryKind::WaveFromPlayer,
            place_id: 0,
            salience: 0.8,
            valence: 0.4,
            confidence: 1.,
        });
        offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 2.);
        let turn = &mut d.exchanges.get_mut(&(17, 32)).unwrap().pending[0];
        let text = turn.line(&a[0], None).0;
        assert!(text.contains("wave") && !text.contains("you"));
        assert!(turn.request(None).user_prompt.contains("passerby"));
        turn.receive("You waved at me!".into(), None);
        assert!(turn.answer.is_none());
        turn.offered_at = 100.;
        assert_ne!(turn.subject(&a[0]), Subject::Wave);
        assert!(!turn.request(None).user_prompt.contains("waved"));
    }

    #[test]
    fn replies_address_the_listener_and_do_not_echo_truncated_openers() {
        let mut d = DialogueDirector::new(42);
        let mut a = actors();
        a[0].personality.sociability = 0.9;
        offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.);
        let turn = &mut d.exchanges.get_mut(&(17, 32)).unwrap().pending[0];
        let prior = Some("Hi, good to catch up!");
        for line in [
            "Glad to see them.",
            "Hi, good to catch up! You,",
            "Nice seeing you,",
        ] {
            turn.receive(line.into(), prior);
            assert!(turn.answer.is_none(), "{line}");
        }
        turn.receive("Great to see you too!".into(), prior);
        assert!(turn.answer.is_some());
    }

    #[test]
    fn the_prompt_is_short_and_repeated_or_stale_model_lines_fall_back() {
        let mut d = DialogueDirector::new(42);
        let mut a = actors();
        a[0].held_prop = HeldPropKind::Phone;
        offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.);
        let turn = &mut d.exchanges.get_mut(&(17, 32)).unwrap().pending[0];
        turn.recent.push_back("How have you been?".into());
        let prompt = turn.request(Some("Hey, good to see you!")).user_prompt;
        assert!(prompt.contains("phone") && prompt.contains("Avoid:") && prompt.len() < 128);
        turn.receive("How have you been!".into(), None);
        assert!(turn.answer.is_none());
        turn.ticket = Some(8);
        turn.receive("My phone is with me.".into(), Some("How are you?"));
        assert!(turn.answer.is_none());
        turn.receive("You have my phone.".into(), None);
        assert!(turn.answer.is_none());
        turn.receive("How's your day?".into(), None);
        assert!(turn.answer.is_some());
        a[0].held_prop = HeldPropKind::None;
        d.step_exchange_only(&a, [0.; 3], RESPONSE_S);
        let live = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
        assert!(!live.pre_authored_by_llm && !live.text.contains("phone"));
    }

    #[test]
    fn social_memory_records_delivered_turns_once_and_ignores_previews_and_cuts() {
        let mut d = DialogueDirector::new(42);
        let a = actors();
        offer(&mut d, &a, 0, ExchangeTopic::Greeting, 1, 0.);
        let turn = &mut d.exchanges.get_mut(&(17, 32)).unwrap().pending[0];
        turn.respond_by = Some(0.1);
        let start = d.transcript_cursor();
        d.step_exchange_only(&a, [0.; 3], 0.1);
        assert!(d.recent_events().any(|e| e.lookahead_prebuffer));
        assert!(d.social_lines_since(start).is_empty());
        d.step_exchange_only(&a, [0.; 3], RESPONSE_S);
        assert_eq!(d.social_lines_since(start), vec![(17, 32, RESPONSE_S)]);
        let next = d.transcript_cursor();
        assert!(d.interrupt_exchange(32, RESPONSE_S + 0.1));
        assert!(d.social_lines_since(next).is_empty());
        assert!(d.recent_events().all(|e| !e.lookahead_prebuffer));
        assert!(d.exchanges[&(17, 32)].prior.is_none());
    }

    #[test]
    fn a_reply_cannot_attribute_an_order_or_the_speakers_own_line_to_a_friend() {
        for (topic, side) in [(ExchangeTopic::Order, 0), (ExchangeTopic::Greeting, 1)] {
            let mut d = DialogueDirector::new(42);
            let a = actors();
            offer(&mut d, &a, side, topic, 1, 0.);
            d.step_exchange_only(&a, [0.; 3], RESPONSE_S);
            assert!(offer(
                &mut d,
                &a,
                1,
                ExchangeTopic::Conversation,
                2,
                RESPONSE_S + 0.01
            ));
            let exchange = &d.exchanges[&(17, 32)];
            let prior = exchange.prior.as_ref().unwrap();
            assert!(!prior.for_reply(&exchange.pending[0]));
        }
    }

    #[test]
    fn active_line_survives_retention_window_then_departure_clears_gaze_and_cuts() {
        let mut d = DialogueDirector::new(42);
        let mut a = actors();
        a[0].personality.sociability = 1.;
        a[0].schedule_pressure = 0.;
        a[0].emotion.arousal = 0.;
        offer(&mut d, &a, 0, ExchangeTopic::Order, 1, 0.);
        let turn = &mut d.exchanges.get_mut(&(17, 32)).unwrap().pending[0];
        turn.item = "cappuccino".to_owned();
        turn.voice.speaking_rate = 0.8;
        d.step_exchange_only(&a, [0.; 3], 0.15);
        let now = 0.15 + DIALOGUE_EVENT_KEEP_S + 0.01;
        d.step_exchange_only(&a, [0.; 3], now);
        assert!(d.is_citizen_speaking(17, now));
        assert!(
            d.recent_events()
                .any(|e| !e.lookahead_prebuffer && !e.text.is_empty())
        );
        d.step_exchange_only(&a[..1], [0.; 3], now + 0.01);
        assert!(!d.last_eye_pos.contains_key(&32));
        assert!(!d.last_listener_traits.contains_key(&32));
        assert!(
            d.recent_events()
                .any(|e| e.interrupt_speaker && e.text.is_empty())
        );
    }

    #[test]
    fn ending_a_shared_activity_cancels_the_reply_while_both_remain_in_reach() {
        let a = actors();
        let mut d = DialogueDirector::new(42);
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Greeting, 1, 0.));
        assert!(offer(&mut d, &a, 1, ExchangeTopic::Conversation, 1, 0.));
        d.step_exchange_only(&a, [0.; 3], 0.5);
        assert!(d.is_citizen_speaking(17, 0.5));
        d.retain_social_pairs(0.6, |_, _| false);
        assert!(d.exchange_partner(17).is_none());
        d.step_exchange_only(&a, [0.; 3], 5.);
        assert_eq!(d.stats.exchange_turns, 1);
        assert!(d.recent_events().all(|line| line.speaker_id != 32));
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Order, 2, 6.));
        d.retain_social_pairs(6.1, |_, _| false);
        d.step_exchange_only(&a, [0.; 3], 6.5);
        assert!(d.is_citizen_speaking(17, 6.5));
    }

    #[test]
    fn listener_tracks_the_observer_instead_of_the_distant_player() {
        let a = actors();
        let mut d = DialogueDirector::new(42);
        offer(&mut d, &a, 0, ExchangeTopic::Order, 1, 0.);
        d.step_exchange_only(&a, [0.; 3], 0.15);
        assert!(d.is_citizen_speaking(17, 0.15));
        d.step_exchange_only(&a, [1000., 0., 1000.], 0.2);
        assert!(!d.is_citizen_speaking(17, 0.2));
    }

    #[test]
    fn listener_keeps_eye_contact_without_nodding_before_speech_or_after_a_cut() {
        let mut d = DialogueDirector::new(42);
        let a = actors();
        assert!(offer(&mut d, &a, 1, ExchangeTopic::Order, 1, 0.0));
        // Resident 17 would otherwise be in an affirmative nod at this instant.
        let waiting = d.cue_overlay_for(17, 0.10);
        assert_eq!(waiting.conversation_partner_pos, a[1].eye_pos());
        assert_eq!(waiting.listening_nod, 0.0);
        step(&mut d, &a, 0.15);
        let listening = d.cue_overlay_for(17, 0.32);
        assert_eq!(listening.conversation_partner_pos, a[1].eye_pos());
        assert!(listening.listening_nod > 0.2);
        assert!(d.interrupt_exchange(17, 0.33));
        let cut = d.cue_overlay_for(17, 0.34);
        assert_eq!(cut.listening_nod, 0.0);
        assert!(!cut.conversation_partner_pos.iter().any(|v| v.is_finite()));
    }

    #[test]
    fn offline_turns_alternate_with_a_pause_and_persistent_voice_identity() {
        let mut d = DialogueDirector::new(42);
        let a = actors();
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Order, 1, 0.));
        assert!(!offer(&mut d, &a, 0, ExchangeTopic::Order, 1, 0.01));
        assert!(offer(&mut d, &a, 1, ExchangeTopic::Confirm, 1, 0.));
        step(&mut d, &a, 0.);
        assert!(
            d.recent_events()
                .any(|e| e.exchange && e.lookahead_prebuffer)
        );
        step(&mut d, &a, 0.15);
        let first = d
            .recent_events()
            .find(|e| e.exchange && !e.lookahead_prebuffer)
            .unwrap()
            .clone();
        assert_eq!((first.speaker_id, first.listener_id), (17, Some(32)));
        assert!(first.text.contains("espresso") && !first.pre_authored_by_llm);
        assert_eq!(
            first.voice_profile,
            NpcVoiceProfile::for_citizen(17, 42, a[0].age_group, a[0].occupation, a[0].personality)
        );
        assert!(d.cue_overlay_for(17, 0.2).is_speaking);
        assert_eq!(
            d.cue_overlay_for(32, 0.2).conversation_partner_pos,
            a[0].eye_pos()
        );
        let end = first.started_at_s + f64::from(first.est_duration_s);
        step(&mut d, &a, end + 0.1);
        assert!(!d.is_citizen_speaking(17, end + 0.1) && !d.is_citizen_speaking(32, end + 0.1));
        step(&mut d, &a, end + 0.25);
        assert!(d.is_citizen_speaking(32, end + 0.25));
        assert_eq!(d.stats.exchange_turns, 2);
        assert!(!d.pair_available(17, 32, end + 0.25));
    }

    #[test]
    fn an_interrupt_cancels_the_partner_and_all_queued_replies() {
        let mut d = DialogueDirector::new(12);
        let a = actors();
        offer(&mut d, &a, 0, ExchangeTopic::Order, 1, 0.);
        offer(&mut d, &a, 1, ExchangeTopic::Confirm, 1, 0.);
        step(&mut d, &a, 0.15);
        assert!(d.interrupt_exchange(32, 0.3));
        assert!(!d.interrupt_exchange(32, 0.31));
        assert!(!d.is_citizen_speaking(17, 0.31));
        assert!(
            d.recent_events().any(|e| e.exchange
                && e.speaker_id == 17
                && e.interrupt_speaker
                && e.text.is_empty())
        );
        step(&mut d, &a, 5.);
        assert_eq!(d.stats.exchange_turns, 1);
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Order, 2, 5.));
        step(&mut d, &a, 5.2);
        assert_eq!(d.stats.exchange_turns, 2);
        step(&mut d, &a[..1], 5.3);
        assert!(!d.is_citizen_speaking(17, 5.3));
        assert_eq!(d.stats.exchange_interruptions, 2);
    }

    fn answer(target: u32) -> ExchangeLine {
        ExchangeLine {
            speaker: 17,
            listener: target,
            source_utterance: None,
            line: "How have you been?".into(),
        }
    }

    fn held_worker() -> WorldMindWorker {
        let mut cfg = crate::world_mind::WorldMindConfig::with_endpoint(
            crate::world_mind::DEFAULT_LLM_ENDPOINT_URL,
        );
        cfg.worker_threads = 1;
        let mut worker = WorldMindWorker::residents(&cfg).unwrap();
        worker.hold_jobs();
        worker
    }

    #[test]
    fn cancelled_turn_releases_the_only_queue_slot_for_the_next_pair() {
        for reason in 0..3 {
            let worker = held_worker();
            let a = actors();
            let b = [sample_actor(80, [0., 1.]), sample_actor(90, [1., 1.])];
            let mut d = DialogueDirector::new(7);
            assert!(offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.));
            d.poll_exchanges(&worker, 0.);
            let first = d.exchanges[&(17, 32)].pending[0].ticket.unwrap();
            match reason {
                0 => assert!(d.interrupt_exchange(17, 0.1)),
                1 => d.cancel_planner_exchanges(),
                _ => d.step_exchange_only(&a, [0.; 3], RESPONSE_S),
            }
            // In the disabled case remove the grounded turn before enabling a new pair.
            if reason == 1 {
                d.step_exchange_only(&a, [0.; 3], RESPONSE_S);
            }
            assert!(offer(&mut d, &b, 0, ExchangeTopic::Conversation, 2, 0.5));
            d.poll_exchanges(&worker, 0.5);
            assert_eq!(d.stats.exchange_requests, 2);
            assert_eq!(worker.short_stats().cancelled, 1);
            assert!(d.exchanges[&(80, 90)].pending[0].ticket.is_some());
            d.accept_exchange(first, answer(32), 0.51);
            assert_eq!(d.stats.exchange_model_turns, 0);
            assert_eq!(d.stats.exchange_late_results, 1);
        }
    }

    #[test]
    fn changed_context_withdraws_a_model_preview_before_delivery() {
        let mut d = DialogueDirector::new(7);
        let mut a = actors();
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.));
        d.exchanges.get_mut(&(17, 32)).unwrap().pending[0].ticket = Some(9);
        assert!(!d.accept_exchange(9, answer(32), 0.1));
        d.step_exchange_only(&a, [0.; 3], 0.1);
        assert!(d.recent_events().any(|e| e.lookahead_prebuffer && e.pre_authored_by_llm));
        a[0].held_prop = HeldPropKind::Phone;
        d.step_exchange_only(&a, [0.; 3], RESPONSE_S);
        let spoken = d.exchanges[&(17, 32)].playing.as_ref().unwrap();
        assert_eq!(spoken.started_at_s, RESPONSE_S);
        assert!(!spoken.pre_authored_by_llm);
        assert_eq!(d.stats.exchange_model_turns, 0);
        assert!(d.recent_events().all(|e| !e.pre_authored_by_llm));
    }

    #[test]
    fn contention_retries_once_inside_the_original_reply_window() {
        let worker = held_worker();
        let a = actors();
        let mut d = DialogueDirector::new(7);
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.));
        worker.with_contended_queue(|| d.poll_exchanges(&worker, 0.));
        d.step_exchange_only(&a, [0.; 3], 0.01);
        let turn = &d.exchanges[&(17, 32)].pending[0];
        assert!(turn.prepared.is_none() && turn.retry_until.is_some());
        assert_eq!(turn.respond_by, Some(RESPONSE_S));
        d.poll_exchanges(&worker, 0.1);
        let turn = &d.exchanges[&(17, 32)].pending[0];
        assert_eq!(turn.respond_by, Some(RESPONSE_S));
        assert!(turn.retry_until.is_none());
        let ticket = turn.ticket.unwrap();
        d.accept_exchange(ticket, answer(32), 0.2);
        d.step_exchange_only(&a, [0.; 3], RESPONSE_S);
        assert_eq!(d.stats.exchange_requests, 1);
        assert_eq!(d.stats.exchange_model_turns, 1);
        assert_eq!(d.stats.exchange_max_wait_ms, 450);
    }

    #[test]
    fn repeated_contention_or_expiry_keeps_the_offline_turn_on_time() {
        let worker = held_worker();
        let a = actors();
        for retry_at in [0.1, RESPONSE_S] {
            let mut d = DialogueDirector::new(7);
            assert!(offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.));
            worker.with_contended_queue(|| d.poll_exchanges(&worker, 0.));
            worker.with_contended_queue(|| d.poll_exchanges(&worker, retry_at));
            d.poll_exchanges(&worker, retry_at);
            d.step_exchange_only(&a, [0.; 3], RESPONSE_S);
            assert_eq!(d.stats.exchange_requests, 0);
            assert_eq!(d.stats.exchange_turns, 1);
            assert_eq!(d.stats.exchange_model_turns, 0);
            assert_eq!(d.stats.exchange_max_wait_ms, 450);
        }
    }

    #[test]
    fn saturation_prefers_only_the_followed_pairs_optional_phrasing() {
        for (followed, selected) in [(None, (17, 32)), (Some(90), (80, 90))] {
            let worker = held_worker();
            let a = actors();
            let b = [sample_actor(80, [0., 1.]), sample_actor(90, [1., 1.])];
            let mut d = DialogueDirector::new(7);
            assert!(offer(&mut d, &b, 0, ExchangeTopic::Conversation, 1, 0.));
            assert!(offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.));
            d.poll_exchanges_following(&worker, 0., followed);
            assert_eq!(d.stats.exchange_requests, 1);
            for (pair, exchange) in &d.exchanges {
                let turn = &exchange.pending[0];
                assert_eq!(turn.ticket.is_some(), *pair == selected);
                assert!(turn.retry_until.is_none());
            }
            let actors = [a[0], a[1], b[0], b[1]];
            d.step_exchange_only(&actors, [0.; 3], RESPONSE_S);
            assert_eq!(d.stats.exchange_turns, 2);
            assert_eq!(d.stats.exchange_max_wait_ms, 450);
        }
    }

    #[test]
    fn only_the_current_speaker_and_listener_can_accept_a_timely_model_line() {
        let mut d = DialogueDirector::new(7);
        let a = actors();
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.));
        d.exchanges.get_mut(&(17, 32)).unwrap().pending[0].ticket = Some(11);
        d.accept_exchange(10, answer(32), 0.1);
        d.accept_exchange(11, answer(90), 0.2);
        assert!(d.exchanges[&(17, 32)].pending[0].answer.is_none());
        d.accept_exchange(11, answer(32), 0.3);
        step(&mut d, &a, 0.45);
        assert_eq!(d.stats.exchange_model_turns, 1);
        assert_eq!(d.stats.exchange_max_wait_ms, 450);
        assert!(
            d.recent_events()
                .any(|e| e.pre_authored_by_llm && e.text == "How have you been?")
        );
        d.accept_exchange(11, answer(32), 0.46);
        assert_eq!(d.stats.exchange_late_results, 3);
    }

    #[test]
    fn partner_reply_can_prepare_while_the_opener_is_speaking_but_cannot_extend_the_pause() {
        let mut d = DialogueDirector::new(42);
        let a = actors();
        offer(&mut d, &a, 0, ExchangeTopic::Greeting, 1, 0.);
        offer(&mut d, &a, 1, ExchangeTopic::Conversation, 1, 0.);
        d.step_exchange_only(&a, [0.; 3], RESPONSE_S);
        let exchange = d.exchanges.get_mut(&(17, 32)).unwrap();
        let opening = exchange.playing.as_ref().unwrap();
        let started = opening.started_at_s;
        let due = started + f64::from(opening.est_duration_s) + REPLY_PAUSE_S;
        assert_eq!(exchange.next_at, due);
        let source_utterance = Some(opening.utterance_id);
        let reply = &mut exchange.pending[0];
        reply.ticket = Some(44);
        reply.respond_by = Some(due);
        let prior = exchange.prior.as_ref().filter(|line| line.for_reply(reply));
        let prompt = reply.request(prior.map(|line| line.text.as_str()));
        assert!(prompt.user_prompt.contains(&opening.text));
        assert!(prompt.user_prompt.len() < 128);
        let result = |line: &str, source| ExchangeLine {
            speaker: 32,
            listener: 17,
            source_utterance: source,
            line: line.into(),
        };
        let now = started + 0.6;
        d.accept_exchange(44, result("Great to see you too!", None), now);
        d.accept_exchange(44, result("I paid the bill.", source_utterance), now);
        d.accept_exchange(44, result("You're welcome!", source_utterance), now);
        assert!(d.exchanges[&(17, 32)].pending[0].answer.is_none());
        d.accept_exchange(44, result("Great to see you too!", source_utterance), now);
        d.step_exchange_only(&a, [0.; 3], now);
        assert!(d.is_citizen_speaking(17, now));
        assert!(!d.is_citizen_speaking(32, now));
        assert!(
            d.recent_events()
                .any(|e| e.speaker_id == 32 && e.lookahead_prebuffer && e.pre_authored_by_llm)
        );
        d.step_exchange_only(&a, [0.; 3], due);
        assert!(d.is_citizen_speaking(32, due));
        assert_eq!(d.stats.exchange_model_turns, 1);
    }

    #[test]
    #[ignore = "requires the local Qwen3 server on 127.0.0.1:8088"]
    fn live_qwen3_short_social_reply() {
        use crate::world_mind::WorldMindConfig;
        use std::time::{Duration, Instant};

        let mut cfg = WorldMindConfig::default();
        cfg.worker_threads = 1;
        let worker = WorldMindWorker::residents(&cfg).unwrap();
        let mut d = DialogueDirector::new(42);
        let mut a = actors();
        a[0].personality.sociability = 0.9;
        a[1].personality.sociability = 0.8;
        assert!(offer(&mut d, &a, 0, ExchangeTopic::Greeting, 1, 0.0));
        assert!(offer(&mut d, &a, 1, ExchangeTopic::Conversation, 1, 0.0));
        let start = Instant::now();
        let mut ready_at = None;
        let mut opening_end = None;
        // Advance the existing exchange clock at wall speed so that the
        // worker has only the real duration of the spoken opening.
        while start.elapsed() < Duration::from_secs(5) {
            let now = start.elapsed().as_secs_f64();
            d.poll_exchanges(&worker, now);
            d.step_exchange_only(&a, [0.; 3], now);
            if opening_end.is_none() {
                opening_end = d.exchanges[&(17, 32)]
                    .playing
                    .as_ref()
                    .filter(|event| event.speaker_id == 17)
                    .map(|event| event.started_at_s + f64::from(event.est_duration_s));
            }
            if ready_at.is_none()
                && d.recent_events()
                    .any(|e| e.speaker_id == 32 && e.lookahead_prebuffer && e.pre_authored_by_llm)
            {
                ready_at = Some(now);
            }
            if d.stats.exchange_turns == 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let reply = d
            .recent_events()
            .find(|e| e.speaker_id == 32 && !e.lookahead_prebuffer)
            .expect("the simulation must deliver the partner's turn");
        let opener_end = opening_end.expect("the opening turn must play");
        eprintln!(
            "Qwen social reply: requests={} model_turns={} ready_s={ready_at:?} start_s={:.3} text={:?}",
            d.stats.exchange_requests, d.stats.exchange_model_turns, reply.started_at_s, reply.text
        );
        assert_eq!(d.stats.exchange_requests, 1);
        assert_eq!(
            d.stats.exchange_model_turns, 1,
            "Qwen did not return a usable reply before the turn opened"
        );
        assert_eq!(reply.listener_id, Some(17));
        assert!(reply.pre_authored_by_llm && ready_at.is_some_and(|t| t < reply.started_at_s));
        let pause_s = reply.started_at_s - opener_end;
        assert!((REPLY_PAUSE_S..=RESPONSE_S).contains(&pause_s));
        assert!(worker.try_exchange().is_none());
    }

    #[test]
    fn disabling_the_planner_retains_a_single_grounded_turn_without_ambient_speech() {
        let mut d = DialogueDirector::new(12);
        let a = actors();
        offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.);
        d.exchanges.get_mut(&(17, 32)).unwrap().pending[0].ticket = Some(19);
        d.accept_exchange(19, answer(32), 0.1);
        d.cancel_planner_exchanges();
        d.accept_exchange(19, answer(32), 0.15);
        d.step_exchange_only(&a, [0.; 3], 0.45);
        assert_eq!(d.active_listener(17, 0.46), Some(32));
        assert_eq!(d.stats.exchange_model_turns, 0);
        assert_eq!(d.stats.exchange_late_results, 1);
        assert!(d.recent_events().all(|ev| ev.exchange));
        d.step_exchange_only(&a, [0.; 3], 8.);
        assert_eq!(d.active_listener(17, 8.), None);
        assert_eq!(d.stats.utterances_emitted, 1);
    }

    #[test]
    fn model_timeout_never_blocks_the_offline_turn_or_changes_its_text() {
        let mut d = DialogueDirector::new(7);
        let a = actors();
        offer(&mut d, &a, 0, ExchangeTopic::Conversation, 1, 0.);
        d.exchanges.get_mut(&(17, 32)).unwrap().pending[0].ticket = Some(1);
        d.accept_exchange(1, answer(32), 0.46);
        step(&mut d, &a, 0.46);
        assert_eq!(d.stats.exchange_turns, 1);
        assert_eq!(d.stats.exchange_model_turns, 0);
        assert_eq!(d.stats.exchange_late_results, 1);
        assert!(
            d.recent_events()
                .any(|e| e.exchange && !e.text.is_empty() && !e.pre_authored_by_llm)
        );
    }
}
