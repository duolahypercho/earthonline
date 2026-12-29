//! Ask another resident about their day. Nothing in the question gives
//! away the respondent's lunch. The second worker call is a separate
//! decision to disclose it, answer privately, or leave the subject alone.
use super::*;
use std::sync::mpsc::TryRecvError;

const WALL: Duration = Duration::from_secs(6);
type Seat = (VenueId, PlaceId, SlotId);

/// Only the latest actual conversation can supply context for this pair.
/// A more recent visit without a completed answer supersedes older interest.
fn earlier_interest(
    history: &[Record], day: Day, ids: [CitizenId; 2], place: PlaceId, building: &str,
) -> Option<memory::Interest> {
    let same_pair = |a, b| [a, b] == ids || [b, a] == ids;
    let row = history.iter().rev().find(|r| {
        r.day < day && matches!(r.result, Experience::Talked | Experience::Together)
            && same_pair(r.host, r.guest)
    })?;
    let interest = row.follow_up?;
    (ids[0] != ids[1] && row.result == Experience::Talked && interest.open
        && same_pair(interest.asked, interest.replied)
        && row.lines.iter().all(|&n| n > 0) && row.together_s > 0
        && row.destination == place && !building.is_empty() && row.building == building)
        .then_some(interest)
}

fn recognize_return(
    life: &mut LifeSim, o: &Outings, indices: [usize; 2], day: Day, side: usize, start: f64,
) {
    if !o.history || !o.accepting || side >= 2 {
        return;
    }
    let [Some(a), Some(b)] = indices.map(|index| life.citizens.get(index)) else { return };
    if a.walker_id == b.walker_id || !indices.into_iter().zip([a, b]).all(|(index, c)| {
        o.residents.iter().any(|r| r.index == index && r.matches(c))
    }) {
        return;
    }
    let Some((room, place, seat)) = talk::seat(life, a) else { return };
    let Some((other, destination, second)) = talk::seat(life, b) else { return };
    if room != other || place != destination || seat == second {
        return;
    }
    let Some(p) = life.places.get(place) else { return };
    let ids = [a.id, b.id];
    let Some(interest) = earlier_interest(&o.socials, day, ids, place, &p.building_id)
        else { return };
    life.dialogue.recognize_earlier_interest(
        ids[side], ids[1 - side], start, interest.asked, interest.replied, interest.open,
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lunch {
    place: PlaceId,
    direction: &'static str,
    repeat: bool,
}

impl Lunch {
    fn observed(life: &LifeSim, o: &Outings, day: Day, work: PlaceId, cid: CitizenId) -> Option<Self> {
        let meal = o.meals.iter().rev().find(|m| m.cid == cid && m.day == day && m.completed)?;
        let place = life.places.get(meal.place)?;
        if place.building_id.is_empty() || place.building_id != meal.building {
            return None;
        }
        let direction = closed_lunch::first(life, work, meal.place)?;
        let repeat = o.meals.iter().any(|m| {
            day.checked_sub(1) == Some(m.day) && m.cid == cid && m.completed
                && m.place == meal.place && m.building == meal.building
        });
        Some(Self { place: meal.place, direction, repeat })
    }

    fn fact(self) -> String {
        let previous = if self.repeat { " You ate there yesterday too." } else { "" };
        format!("You finished lunch at the first restaurant on the {} outside work.{previous}", self.direction)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Setting {
    side: usize,
    ids: [CitizenId; 2],
    seats: [Seat; 2],
    day: Day,
    work: PlaceId,
    own: Option<Lunch>,
    respondent: Lunch,
}

impl Setting {
    fn current(
        life: &LifeSim,
        o: &Outings,
        members: [&Citizen; 2],
        day: Day,
        side: usize,
    ) -> Option<Self> {
        let [a, b] = [members[side], members[1 - side]];
        let work = a.work_place;
        if a.id == b.id
            || a.walker_id == b.walker_id
            || a.work_place != b.work_place
            || !closed_lunch::employee(life, a, work)
            || !closed_lunch::employee(life, b, work)
            || !members
                .iter()
                .all(|c| o.residents.iter().any(|r| r.matches(c)))
        {
            return None;
        }
        // Only start this kind of conversation after a real previous meeting.
        let previous = o.socials.iter().rev().find(|r| {
            r.day < day
                && r.result == Experience::Talked
                && ((r.host == a.id && r.guest == b.id) || (r.host == b.id && r.guest == a.id))
        })?;
        // Don't ask the same coworker the same question on successive visits.
        if previous.lunch_chat.is_some() {
            return None;
        }
        let seats = [talk::seat(life, a)?, talk::seat(life, b)?];
        if seats[0].0 != seats[1].0 || seats[0].1 != seats[1].1 || seats[0].2 == seats[1].2 {
            return None;
        }
        Some(Self {
            side,
            ids: [a.id, b.id],
            seats,
            day,
            work,
            own: Lunch::observed(life, o, day, work, a.id),
            respondent: Lunch::observed(life, o, day, work, b.id)?,
        })
    }

    fn still_present(self, life: &LifeSim, people: [&Citizen; 2], today: Day) -> bool {
        let seated = [people[self.side], people[1 - self.side]];
        self.day == today
            && seated.map(|p| p.id) == self.ids
            && seated.iter().all(|p| p.work_place == self.work)
            && seated.map(|p| talk::seat(life, p)) == self.seats.map(Some)
    }

    fn prompt(self, question: Option<&str>, sociability: f32) -> String {
        let pct = (sociability * 100.).round().clamp(0., 100.) as u32;
        if let Some(topic) = question {
            let question = if topic == "different" {
                "Did you try somewhere different for lunch?"
            } else {
                "Where did you end up for lunch?"
            };
            format!(
                "A coworker might ask: {question} {} You're {pct}% sociable. Mention where you ate (tell), politely keep it to yourself (private), or talk about something else (skip)? Decide for yourself.",
                self.respondent.fact()
            )
        } else {
            let own = self.own.map_or_else(String::new, |meal| format!("{} ", meal.fact()));
            format!(
                "After work you're catching up with a coworker you've met before. You're {pct}% sociable. {own}You don't know where they ate today. Ask where they had lunch (where), ask if they tried somewhere different for lunch (different), or leave lunch out of it (skip)? Choose for yourself."
            )
        }
    }
}

#[derive(Clone, Copy)]
struct Decision {
    setting: Setting,
    topic: &'static str,
    reply: &'static str,
}

struct Request {
    _owner: Arc<()>,
    result: Mutex<Receiver<ChoiceResult>>,
    started: Instant,
    at: f64,
    options: [&'static str; 3],
    setting: Setting,
    topic: Option<&'static str>,
}

fn choices(question: Option<&str>, day: Day, ids: [CitizenId; 2]) -> [&'static str; 3] {
    let mut labels = if question.is_some() {
        ["tell", "private", "skip"]
    } else {
        ["where", "different", "skip"]
    };
    labels.rotate_left(
        ((day as u64).wrapping_add(u64::from(ids[usize::from(question.is_some())])) % 3) as usize,
    );
    labels
}

impl Request {
    fn new(
        o: &mut Outings,
        x: &draft::Opportunity<'_>,
        setting: Setting,
        topic: Option<&'static str>,
    ) -> Option<Self> {
        let index = usize::from(topic.is_some());
        let participant = x.members[setting.side ^ index];
        let peer = setting.ids[1 - index];
        let options = choices(topic, x.today, setting.ids);
        let words = setting.prompt(topic, participant.personality.sociability);
        let payload = MindPromptPayload {
            citizen_id: participant.id,
            citizen_name: String::new(),
            submitted_at_sim_s: x.time,
            urgency: Urgency::Routine,
            trigger: if topic.is_some() {
                "coworker_lunch_answer".into()
            } else {
                "coworker_lunch_question".into()
            },
            system_prompt: String::new(),
            user_prompt: words.clone(),
            choices: None,
        };
        let owner = Arc::new(());
        let started = Instant::now();
        let r = x
            .worker
            .submit_choice(payload, &options, WALL, Arc::downgrade(&owner));
        o.log(
            json!({"event":"lunch_chat_offer","time":x.time,"day":x.today,
            "citizen":participant.id,"guest":peer,"answering":topic,
            "options":options,"prompt":words,"queued":r.is_some()}),
        );
        Some(Self {
            _owner: owner,
            result: Mutex::new(r?),
            started,
            at: x.time,
            setting,
            topic,
            options,
        })
    }

    fn poll(&mut self, time: f64) -> Option<(&'static str, Option<&'static str>)> {
        if self.started.elapsed() >= WALL || !(0. ..=8.).contains(&(time - self.at)) {
            return Some(("expired", None));
        }
        Some(
            match self
                .result
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .try_recv()
            {
                Ok(ChoiceResult::Selected(i)) if i < self.options.len() => {
                    ("selected", Some(self.options[i]))
                }
                Err(TryRecvError::Empty) => return None,
                Ok(ChoiceResult::Abstained) => ("abstained", None),
                Ok(ChoiceResult::Late) => ("late", None),
                _ => ("unavailable", None),
            },
        )
    }
}

#[derive(Default)]
pub(super) struct Conversation {
    attempted: [bool; 2],
    deferred: [bool; 2],
    next: f64,
    asking: Option<Request>,
    ready: Option<Decision>,
}
impl Conversation {
    fn may_open(&self, side: usize) -> bool {
        !self.attempted[side] && self.asking.is_none() && self.ready.is_none()
    }

    fn submitted(&mut self, side: usize, time: f64, admitted: bool) {
        // A queue refusal isn't a vote. Allow one bounded retry in
        // this same writing window without extending any deadline.
        if !admitted && !self.deferred[side] {
            self.deferred[side] = true;
            self.next = time + 1.;
        } else {
            self.attempted[side] = true;
        }
    }

    /// A refusal to initiate applies only to that speaker. A respondent's
    /// decision covers this subject for both people, even if playback is cut.
    fn record(
        &mut self, setting: Setting, topic: Option<&'static str>, selected: Option<&'static str>,
    ) -> Option<&'static str> {
        if let Some(topic) = topic {
            self.attempted = [true; 2];
            if let Some(reply @ ("tell" | "private")) = selected {
                self.ready = Some(Decision { setting, topic, reply });
            }
            return None;
        }
        selected.filter(|&choice| matches!(choice, "where" | "different"))
    }

    pub(super) fn pending(&self) -> bool {
        self.asking.is_some()
    }
    pub(super) fn cancel(&mut self, o: &mut Outings, time: f64, reason: &'static str) {
        if let Some(s) = self
            .asking
            .take()
            .map(|q| q.setting)
            .or(self.ready.take().map(|v| v.setting))
        {
            o.log(json!({"event":"lunch_chat_cancel","time":time,"day":s.day,"citizen":s.ids[0],"guest":s.ids[1],"reason":reason}));
        }
    }
    pub(super) fn prepare(&mut self, o: &mut Outings, x: draft::Opportunity<'_>) -> bool {
        if !o.accepting
            || !o.history
            || !o.gathering.drafts
            || !x.cadence.question_window(x.remaining)
        {
            self.cancel(o, x.time, "window_closed");
            return false;
        }
        if self.ready.is_none() && self.asking.is_none() {
            if self.attempted == [true; 2] || x.time < self.next {
                return false;
            }
            self.next = x.time + 0.25;
            let Some(side) = x.cadence.possible_opener(x.life, x.members, x.time) else {
                return false;
            };
            if !self.may_open(side) {
                return false;
            }
            let Some(setting) = Setting::current(x.life, o, x.members, x.today, side) else {
                return false;
            };
            self.asking = Request::new(o, &x, setting, None);
            self.submitted(side, x.time, self.asking.is_some());
            return self.asking.is_some();
        }
        let side = x.cadence.possible_opener(x.life, x.members, x.time);
        let still = self
            .ready
            .map(|v| v.setting)
            .or_else(|| self.asking.as_ref().map(|r| r.setting))
            .is_some_and(|s| side == Some(s.side) && s.still_present(x.life, x.members, x.today));
        if !still {
            self.cancel(o, x.time, "opportunity_changed");
            return false;
        }
        let Some(q) = self.asking.as_mut() else {
            return true;
        };
        let Some((status, selected)) = q.poll(x.time) else {
            return true;
        };
        let topic = q.topic;
        let setting = q.setting;
        let idx = usize::from(topic.is_some());
        o.log(json!({"event":"lunch_chat_answer","time":x.time,"day":x.today,"citizen":setting.ids[idx],
            "guest":setting.ids[1-idx],"answering":topic,"status":status,"choice":selected,
            "elapsed_ms":q.started.elapsed().as_millis() as u64}));
        self.asking = None;
        if let Some(choice) = self.record(setting, topic, selected) {
            self.asking = Request::new(o, &x, setting, Some(choice));
        }
        self.ready.is_some() || self.asking.is_some()
    }

    pub(super) fn admit(
        &mut self,
        life: &mut LifeSim,
        o: &mut Outings,
        indices: [usize; 2],
        day: Day,
        side: usize,
        start: f64,
        time: f64,
    ) -> bool {
        let Some(d) = self.ready.take() else {
            self.cancel(o, time, "admission_due");
            recognize_return(life, o, indices, day, side, start);
            return false;
        };
        let s = d.setting;
        let ok = s.side == side
            && Setting::current(life, o, indices.map(|i| &life.citizens[i]), day, side) == Some(s)
            && life.dialogue.allow_lunch_chat(
                s.ids[0],
                s.ids[1],
                start,
                d.topic,
                d.reply,
                s.respondent.place,
                s.respondent.direction,
                s.respondent.repeat,
            );
        o.log(
            json!({"event":"lunch_chat_admission","time":time,"day":day,"citizen":s.ids[0],
            "guest":s.ids[1],"topic":d.topic,"reply":d.reply,"accepted":ok,"wording":"native"}),
        );
        if !ok {
            recognize_return(life, o, indices, day, side, start);
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returning_chat_uses_only_a_completed_answer_for_the_same_people_and_room() {
        let mut row = Record {
            day: 3, host: 250, guest: 321, destination: 2, building: "bar".into(),
            starts: 77400, result: Experience::Talked, together_s: 840, lines: [4, 4],
            interrupted: true, topics: Default::default(), lunch_chat: None,
            follow_up: Some(memory::Interest { asked: 321, replied: 250, open: true }),
        };
        row.topics.add("again");
        let ids = [250, 321];
        let read = |rows: &[Record]| earlier_interest(rows, 4, ids, 2, "bar");
        assert_eq!(read(&[row.clone()]), row.follow_up);
        assert_eq!(earlier_interest(&[row.clone()], 4, [321, 250], 2, "bar"), row.follow_up);
        assert_eq!(earlier_interest(&[row.clone()], 3, ids, 2, "bar"), None);
        assert_eq!(earlier_interest(&[row.clone()], 4, [250, 444], 2, "bar"), None);
        assert_eq!(earlier_interest(&[row.clone()], 4, ids, 2, "other"), None);
        let old = row.clone();
        row.day = 4;
        row.follow_up = None;
        assert_eq!(earlier_interest(&[old.clone(), row.clone()], 5, ids, 2, "bar"), None);
        let mut silent = row.clone();
        silent.result = Experience::Together;
        silent.lines = [0, 0];
        silent.topics = Default::default();
        silent.interrupted = false;
        assert_eq!(earlier_interest(&[old.clone(), silent], 5, ids, 2, "bar"), None);
        row.follow_up = Some(memory::Interest { asked: 321, replied: 250, open: false });
        assert_eq!(earlier_interest(&[old.clone(), row.clone()], 5, ids, 2, "bar"), None);
        row.follow_up = Some(memory::Interest { asked: 321, replied: 444, open: true });
        assert_eq!(earlier_interest(&[old, row], 5, ids, 2, "bar"), None);
    }

    fn setting() -> Setting {
        Setting {
            side: 0,
            ids: [250, 321],
            seats: [(1, 2, 1), (1, 2, 3)],
            day: 4,
            work: 2,
            own: None,
            respondent: Lunch { place: 3, direction: "left", repeat: true },
        }
    }
    #[test]
    fn lunch_chat_each_natural_opener_can_skip_without_speaking_for_the_other() {
        for side in [0, 1] {
            let mut first = setting();
            first.side = side;
            let mut second = first;
            second.side = 1 - side;
            second.ids.reverse();
            second.seats.reverse();
            let mut chat = Conversation::default();
            assert!(chat.may_open(side));
            chat.submitted(side, 10., true);
            assert_eq!(chat.record(first, None, Some("skip")), None);
            assert!(!chat.may_open(side));
            assert!(chat.may_open(1 - side));
            assert!(chat.ready.is_none());
            chat.submitted(1 - side, 110., true);
            assert_eq!(chat.record(second, None, Some("where")), Some("where"));
            assert!(chat.ready.is_none());
            assert_eq!(chat.record(second, Some("where"), Some("tell")), None);
            let decision = chat.ready.unwrap();
            assert_eq!(decision.setting, second);
            assert_eq!((decision.topic, decision.reply), ("where", "tell"));
            assert!(!chat.may_open(0) && !chat.may_open(1));
        }
    }

    #[test]
    fn lunch_chat_respondent_can_close_the_subject_without_disclosure() {
        for side in [0, 1] {
            for answer in [Some("private"), Some("skip"), None] {
                let mut first = setting();
                first.side = side;
                let mut chat = Conversation::default();
                chat.submitted(side, 1., true);
                let topic = chat.record(first, None, Some("different"));
                assert_eq!(topic, Some("different"));
                assert_eq!(chat.record(first, topic, answer), None);
                let reply = chat.ready.take().map(|d| d.reply);
                assert_eq!(reply, answer.filter(|&choice| choice == "private"));
                assert!(!chat.may_open(side) && !chat.may_open(1 - side));
            }
        }
    }

    #[test]
    fn lunch_chat_busy_worker_gets_one_retry_without_consuming_the_other_turn() {
        let mut chat = Conversation::default();
        chat.submitted(0, 3., false);
        assert_eq!(chat.next, 4.);
        assert!(chat.may_open(0));
        chat.submitted(0, 4., false);
        assert!(!chat.may_open(0) && chat.may_open(1));
        assert!(!chat.pending() && chat.ready.is_none());
    }

    #[test]
    fn lunch_chat_only_includes_the_speaking_residents_own_lunch() {
        let mut s = setting();
        s.own = Some(Lunch { place: 7, direction: "right", repeat: false });
        let ask = s.prompt(None, 0.60);
        assert!(ask.contains("on the right"));
        assert!(!ask.contains("left") && !ask.contains("yesterday"));
        assert_eq!(s.prompt(Some("where"), 0.60), setting().prompt(Some("where"), 0.60));
        let reply = s.prompt(Some("different"), 0.60);
        assert!(reply.contains("on the left") && reply.contains("yesterday"));
        assert!(!reply.contains("right"));
    }

    #[test]
    fn lunch_chat_question_has_no_access_to_a_colleagues_address_or_history() {
        let a = setting();
        let mut b = a;
        b.respondent = Lunch { place: 71, direction: "right", repeat: false };
        assert_eq!(a.prompt(None, 0.60), b.prompt(None, 0.60));
        assert!(!a.prompt(None, 0.60).contains("left"));
        assert!(a.prompt(Some("where"), 0.7).contains("yesterday"));
        assert!(!b.prompt(Some("different"), 0.7).contains("yesterday"));
        assert!(b.prompt(Some("different"), 0.7).contains("right"));
    }
    #[test]
    fn lunch_chat_all_answer_positions_can_decline_or_remain_silent() {
        for question in [None, Some("where"), Some("different")] {
            for pos in 0..3 {
                let rows = [1, 2, 3].map(|day| choices(question, day, setting().ids)[pos]);
                assert!(rows.contains(&"skip"));
                if question.is_some() {
                    assert!(rows.contains(&"private") && rows.contains(&"tell"));
                } else {
                    assert!(rows.contains(&"where") && rows.contains(&"different"));
                }
            }
        }
    }
}
