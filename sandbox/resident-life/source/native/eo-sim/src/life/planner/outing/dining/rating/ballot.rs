//! Optional second judgment when two or three grounded lunches share the
//! highest non-poor grade. Each place occupies each position once. A choice
//! is personal only if every presentation picks the same physical venue.
//! The existing rating fallback handles neutral or inconclusive ballots.
use super::*;
use std::fmt::Write;

// A single wall-clock budget, including retries and all presentations.
const WALL: Duration = Duration::from_secs(14);
const TWO: &[&str] = &["A", "B", "indifferent", "skip"];
const THREE: &[&str] = &["A", "B", "C", "indifferent", "skip"];

struct Entry {
    index: usize,
    place: PlaceId,
    description: String,
}

pub(super) struct Ballot {
    entries: Vec<Entry>,
    introduction: String,
    turn: usize,
    first: Option<usize>,
    start: Instant,
}

#[derive(Debug, PartialEq, Eq)]
enum Answer {
    Again,
    Chosen(usize),
    Indifferent,
    Skip,
    Sensitive,
    Abstained,
    Late,
    Invalid,
}

fn describe(row: &Value, school: bool) -> Option<String> {
    let price = row["price_cents"].as_u64()?;
    let service = if row["pickup"].as_bool()? { "self pickup" } else { "table service" };
    let mut text = format!(
        "{} {}, ${}.{:02}, {}s walking round trip, {service}",
        row["direction"].as_str()?, row["kind"].as_str()?,
        price / 100, price % 100, row["round_trip_s"].as_u64()?
    );
    if row["scheduled"] == true {
        text.push_str(", on your calendar");
    }
    if let Some(n) = row["prior"].as_u64() {
        if n == 0 {
            text.push_str(", no recent visits");
        } else {
            write!(text, ", {n} recent visits, last {} days ago", row["days_ago"].as_u64()?).ok()?;
        }
    }
    if let Some(meal) = row.get("last_meal") {
        let days = meal["days_ago"].as_u64()?;
        write!(text, ". You paid for lunch here {days} days ago").ok()?;
        if meal["completed"].as_bool()? {
            text.push_str(" and finished it");
        } else if let Some(earlier) = row["prior_finished_days_ago"].as_u64() {
            write!(text, ". You finished a lunch here {earlier} days ago").ok()?;
        }
    }
    if !school && let Some(note) = row["heard_lunch"].as_str() {
        write!(text, ". {}", note.trim_end_matches('.')).ok()?;
    }
    if let Some(days) = row["full_days_ago"].as_u64() {
        write!(text, ". There was no room when you checked {days} day(s) ago").ok()?;
    }
    if let Some(note) = row["past_closure"].as_str() {
        write!(text, ". {}", note.trim_end_matches('.')).ok()?;
    }
    Some(text)
}

impl Ballot {
    pub(super) fn tied(c: &Citizen, trial: &Trial, rows: &Value) -> Option<Self> {
        Self::from_survey(c, &trial.offer, &trial.ratings, rows)
    }

    fn from_survey(c: &Citizen, offer: &Offer, ratings: &[usize], rows: &Value) -> Option<Self> {
        let menu = offer.menu.as_ref()?;
        menu.context.as_ref()?;
        let rows = rows.as_array()?;
        if rows.len() != offer.options.len() || rows.len() != ratings.len()
            || rows.len() != menu.details.len() || !(2..=3).contains(&rows.len())
            || ratings.iter().any(|&grade| grade >= LEVELS.len())
        {
            return None;
        }
        let best = *ratings.iter().min()?;
        if best == LEVELS.len() - 1 {
            return None;
        }
        let school = from_school(offer);
        let mut entries = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let option = &offer.options[i];
            let (price, _, seconds) = menu.details[i];
            if row["place"] != option.place
                || row["price_cents"].as_u64() != Some(u64::from(price))
                || row["round_trip_s"].as_u64() != Some(u64::from(seconds))
                || row["balance_cents"].as_u64() != Some(u64::from(menu.balance))
                || row["kind"] != format!("{:?}", option.kind)
            {
                return None;
            }
            if ratings[i] == best {
                entries.push(Entry { index: i, place: option.place, description: describe(row, school)? });
            }
        }
        entries.sort_unstable_by_key(|e| e.place);
        if entries.len() < 2 || entries.windows(2).any(|p| p[0].place == p[1].place) {
            return None;
        }
        let origin = if school { "school" } else { "office" };
        let minutes = (offer.back.start_hour - offer.lunch.start_hour) * 60.;
        let introduction = format!(
            "Choose a sandwich lunch on your {minutes:.0}-minute break from {origin}. You have ${:.2}, hunger {:.0}%, energy {:.0}%, patience {:.0}% and punctuality {:.0}%. Directions are as you face out of the {origin} exit.",
            f64::from(menu.balance) / 100., menu.hunger * 100., menu.energy * 100.,
            c.personality.patience * 100., c.personality.punctuality * 100.
        );
        Some(Self { entries, introduction, turn: 0, first: None, start: Instant::now() })
    }

    fn labels(&self) -> &'static [&'static str] {
        if self.entries.len() == 2 { TWO } else { THREE }
    }

    fn order(&self) -> impl Iterator<Item = &Entry> {
        self.entries.iter().cycle().skip(self.turn).take(self.entries.len())
    }

    fn prompt(&self) -> String {
        let mut words = self.introduction.clone();
        for (label, choice) in LETTERS.iter().zip(self.order()) {
            let _ = write!(words, "\n{label}. {}.", choice.description);
        }
        words.push_str("\nWhich would you choose today? Pick a letter, indifferent if you have no preference, skip to keep your ordinary plan, or abstain if unsure.");
        words
    }

    fn record(&mut self, reply: ChoiceResult) -> Answer {
        let i = match reply {
            ChoiceResult::Selected(i) => i,
            ChoiceResult::Abstained => return Answer::Abstained,
            ChoiceResult::Late => return Answer::Late,
            ChoiceResult::Failed => return Answer::Invalid,
        };
        let n = self.entries.len();
        if self.turn >= n {
            return Answer::Invalid;
        }
        if i == n { return Answer::Indifferent; }
        if i == n + 1 { return Answer::Skip; }
        if i >= n { return Answer::Invalid; }
        let index = self.entries[(self.turn + i) % n].index;
        if self.first.is_some_and(|first| first != index) {
            return Answer::Sensitive;
        }
        self.first = Some(index);
        self.turn += 1;
        if self.turn == n { Answer::Chosen(index) } else { Answer::Again }
    }
}

impl Outings {
    /// Call only after the normal survey, citizen and timetable checks.
    /// Expiry or a failed permit never earns a personal preference.
    pub(super) fn poll_ballot(
        &mut self, mut trial: Trial, c: &Citizen, worker: &WorldMindWorker, time: f64, seed: u32,
    ) {
        let cid = c.id;
        let day = trial.offer.day.saturating_add(self.day_offset);
        let ballot = trial.ballot.as_mut().unwrap();
        let Some(remaining) = WALL.checked_sub(ballot.start.elapsed()).filter(|d| !d.is_zero()) else {
            self.finish_ballot(trial, cid, time, seed, "expired");
            return;
        };
        if let Some(mut job) = trial.job.take() {
            let reply = job.reply.get_mut().unwrap_or_else(|e| e.into_inner()).try_recv();
            let reply = match reply {
                Err(TryRecvError::Empty) => {
                    trial.job = Some(job);
                    self.dining.as_mut().unwrap().trial = Some(trial);
                    return;
                }
                Err(TryRecvError::Disconnected) => ChoiceResult::Failed,
                Ok(reply) => reply,
            };
            let (label, place) = match &reply {
                ChoiceResult::Selected(i) => (ballot.labels().get(*i).copied(), ballot.order().nth(*i).map(|e| e.place)),
                ChoiceResult::Abstained => (Some("abstain"), None),
                _ => (None, None),
            };
            let turn = ballot.turn;
            let answer = ballot.record(reply);
            self.log(json!({"event":"lunch_ballot_reply","citizen":cid,"day":day,"time":time,
                "turn":turn,"label":label,"place":place,"status":format!("{answer:?}"),
                "elapsed_ms":job.sent.elapsed().as_secs_f64()*1000.}));
            match answer {
                Answer::Again => {}
                Answer::Chosen(i) => {
                    self.finish_ratings(trial, cid, time, "selected", Some((i, "model_cyclic_ballot")));
                    return;
                }
                Answer::Skip | Answer::Abstained => {
                    let status = if answer == Answer::Skip { "skipped" } else { "abstained" };
                    self.finish_ratings(trial, cid, time, status, None);
                    return;
                }
                Answer::Indifferent | Answer::Sensitive | Answer::Late | Answer::Invalid => {
                    let reason = match answer {
                        Answer::Indifferent => "indifferent",
                        Answer::Sensitive => "order_sensitive",
                        Answer::Late => "late",
                        _ => "invalid",
                    };
                    self.finish_ballot(trial, cid, time, seed, reason);
                    return;
                }
            }
        }
        let now = Instant::now();
        match trial.admission.slot(now, WALL) {
            admission::Slot::Wait => {
                self.dining.as_mut().unwrap().trial = Some(trial);
                return;
            }
            admission::Slot::Expired => {
                self.finish_ballot(trial, cid, time, seed, "worker_busy");
                return;
            }
            admission::Slot::Try(_) => {}
        }
        let prompt = ballot.prompt();
        let labels = ballot.labels();
        let owner = Arc::new(());
        let payload = MindPromptPayload {
            citizen_id: cid, citizen_name: String::new(), submitted_at_sim_s: time,
            urgency: Urgency::Routine, trigger: "lunch_ballot".into(),
            system_prompt: String::new(), user_prompt: prompt.clone(), choices: None,
        };
        let Some(reply) = worker.submit_choice(payload, labels, remaining, Arc::downgrade(&owner)) else {
            trial.admission.blocked(now);
            self.dining.as_mut().unwrap().trial = Some(trial);
            return;
        };
        trial.admission.submitted();
        self.log(json!({"event":"lunch_ballot_offer","citizen":cid,"day":day,"time":time,
            "turn":ballot.turn,"prompt":prompt,"labels":labels,
            "places":ballot.order().map(|e|e.place).collect::<Vec<_>>()}));
        trial.job = Some(Request { _owner: owner, reply: Mutex::new(reply), sent: now });
        self.dining.as_mut().unwrap().trial = Some(trial);
    }

    fn finish_ballot(&mut self, trial: Trial, cid: CitizenId, time: f64, seed: u32, reason: &'static str) {
        let day = trial.offer.day.saturating_add(self.day_offset);
        // The survey was already rated in full. Price and walking time
        // remain the original tie rules, separately identified in the log.
        let winner = select(&trial, seed, cid, day);
        self.log(json!({"event":"lunch_ballot_fallback","citizen":cid,"day":day,"time":time,
            "reason":reason,"selection":winner.map(|(_,s)|s)}));
        let status = if winner.is_some() { "selected" } else { "no_preference" };
        self.finish_ratings(trial, cid, time, status, winner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::tests::{finish, survey, town};

    fn menu(rotation: usize, history: bool) -> (Citizen, Offer, Value) {
        let (mut life, net) = town();
        life.set_dining_choices(0).unwrap();
        life.set_grounded_dining_preferences(true).unwrap();
        let c = &life.citizens[0];
        let outings = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
        let mut offer = finish(survey(&life, &net), &life, &net, rotation).unwrap();
        let facts = preferences::capture(&life, c, &offer, &outings.meals, 1).unwrap();
        offer.menu.as_mut().unwrap().context = Some(facts);
        let (_, rows) = offer.menu.as_ref().unwrap().prompt(
            c, &outings.residents[0], &offer, 1, history.then_some(&[]),
        );
        (c.clone(), offer, rows)
    }

    #[test]
    fn lunch_ballot_rotates_three_different_prices_and_preserves_the_physical_choice() {
        let mut first = None;
        for rotation in 0..3 {
            let (c, offer, rows) = menu(rotation, true);
            let mut ballot = Ballot::from_survey(&c, &offer, &[2, 2, 2], &rows).unwrap();
            let prompt = ballot.prompt();
            assert!(prompt.contains("$3.00") && prompt.contains("$6.00"));
            assert!(prompt.contains("indifferent") && prompt.contains("skip"));
            assert!(!prompt.contains("free seats"));
            if let Some(expected) = &first {
                assert_eq!(&prompt, expected);
            }
            first = Some(prompt);
            let i = offer.options.iter().position(|p| p.place == 42).unwrap();
            for (turn, letter) in [1, 0, 2].into_iter().enumerate() {
                assert_eq!(ballot.order().nth(letter).unwrap().place, 42);
                let answer = ballot.record(ChoiceResult::Selected(letter));
                assert_eq!(answer, if turn == 2 { Answer::Chosen(i) } else { Answer::Again });
            }
        }
    }

    #[test]
    fn lunch_ballot_requires_a_complete_nonpoor_tie_and_checks_identity() {
        let (c, offer, mut rows) = menu(0, false);
        let tied = |scores: &[usize]| Ballot::from_survey(&c, &offer, scores, &rows);
        for grades in [&[3, 3, 3][..], &[0, 1, 2], &[0, 0], &[1, 1, 4]] {
            assert!(tied(grades).is_none());
        }
        let mut pair = tied(&[1, 1, 2]).unwrap();
        assert_eq!(pair.labels(), TWO);
        assert!(!pair.prompt().contains("recent visits"));
        assert_eq!(pair.record(ChoiceResult::Selected(0)), Answer::Again);
        assert_eq!(pair.record(ChoiceResult::Selected(0)), Answer::Sensitive);
        rows[0]["place"] = json!(999);
        assert!(Ballot::from_survey(&c, &offer, &[1, 1, 2], &rows).is_none());
    }

    #[test]
    fn lunch_ballot_never_promotes_indifference_skip_or_partial_replies() {
        let (c, offer, rows) = menu(0, true);
        for (reply, expected) in [
            (ChoiceResult::Selected(3), Answer::Indifferent),
            (ChoiceResult::Selected(4), Answer::Skip),
            (ChoiceResult::Abstained, Answer::Abstained),
            (ChoiceResult::Late, Answer::Late),
            (ChoiceResult::Failed, Answer::Invalid),
        ] {
            let mut ballot = Ballot::from_survey(&c, &offer, &[0, 0, 0], &rows).unwrap();
            assert_eq!(ballot.record(ChoiceResult::Selected(1)), Answer::Again);
            assert_eq!(ballot.record(reply), expected);
        }
    }

    #[test]
    fn lunch_ballot_keeps_school_reports_private() {
        let (c, mut offer, mut rows) = menu(0, true);
        offer.work.place_kind = PlaceKind::School;
        rows[0]["heard_lunch"] = json!("A coworker described the office door.");
        let ballot = Ballot::from_survey(&c, &offer, &[1, 1, 1], &rows).unwrap();
        assert!(ballot.prompt().contains("school exit"));
        assert!(!ballot.prompt().contains("office"));
    }
}
