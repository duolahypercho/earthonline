//! Opt-in evening decisions for a small registered group. Only the worker
//! sees free text. Replies map to a closed set of actions. Arrival and
//! companionship are reported separately by the route controller.
use super::*;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::sync::mpsc::Receiver;

const OUTINGS: [&str; 4] = ["club", "cafe", "park", "home"];
const RESPONSE: [&str; 3] = ["yes", "no", "alternative"];
const KEEP_DAYS: u32 = 7;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Meeting {
    pub day: u32,
    pub a: CitizenId,
    pub b: CitizenId,
    pub place: String,
    #[serde(deserialize_with = "crate::life::saved_number::scalar")]
    pub seconds: f64,
}
impl Meeting {
    fn involves(&self, c: CitizenId) -> bool {
        self.a == c || self.b == c
    }
}
/// Simulation-owned values at the next evening's boundary. These are not
/// model output, and are accepted only for the complete registered cohort.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Needs {
    pub citizen: CitizenId,
    #[serde(deserialize_with = "crate::life::saved_number::scalar")]
    pub energy: f64,
    #[serde(deserialize_with = "crate::life::saved_number::scalar")]
    pub hunger: f64,
    #[serde(deserialize_with = "crate::life::saved_number::scalar")]
    pub social_need: f64,
}
impl Needs {
    fn valid(&self) -> bool {
        [self.energy, self.hunger, self.social_need]
            .iter()
            .all(|n| (0. ..=1.).contains(n))
    }
}
#[derive(Default, Debug, Serialize, Deserialize, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Calendar {
    last: u32,
    meetings: Vec<Meeting>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    needs: Vec<Needs>,
}
impl Calendar {
    pub(super) fn empty(&self) -> bool {
        self.last == 0
    }
    pub(super) fn validate(&self, ids: &[u32]) -> Result<()> {
        if !self.needs.is_empty() {
            ensure!(
                self.last > 0
                    && self.needs.len() == ids.len()
                    && ids
                        .iter()
                        .all(|id| self.needs.iter().any(|v| v.citizen == *id && v.valid())),
                "missing, invalid or duplicated needs"
            );
        }
        let mut keys = std::collections::HashSet::new();
        let mut venue = std::collections::HashMap::new();
        for m in &self.meetings {
            ensure!(
                m.day > 0
                    && m.day <= self.last
                    && self.last - m.day < KEEP_DAYS
                    && m.a < m.b
                    && ids.contains(&m.a)
                    && ids.contains(&m.b)
                    && OUTINGS[..3].contains(&m.place.as_str())
                    && (60. ..=14400.).contains(&m.seconds)
                    && keys.insert((m.day, m.a, m.b)),
                "invalid or repeated meeting"
            );
            for id in [m.a, m.b] {
                ensure!(
                    venue
                        .insert((m.day, id), &m.place)
                        .is_none_or(|p| p == &m.place),
                    "conflicting evening destinations"
                );
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Availability {
    pub citizen: CitizenId,
    pub energy: f64,
    pub social_need: f64,
}
#[derive(Clone, Debug, PartialEq)]
struct Identity(u32, u32, u32, u32, u32);
impl Identity {
    fn of(c: &Citizen) -> Self {
        Self(
            c.id,
            c.walker_id,
            c.profile.household_id,
            c.home_place,
            c.work_place,
        )
    }
}

struct Question {
    owner: Arc<()>,
    receiver: Receiver<ChoiceResult>,
    labels: &'static [&'static str],
    sent: Instant,
    prompt: String,
    prior: Vec<Meeting>,
    speaker: usize,
    time: f64,
}
/// Scoped to one scheduled evening. Hold the decision outside the simulation
/// while its caller polls. Dropping it revokes any outstanding request.
pub struct Evening {
    day: u32,
    seed: u32,
    people: [Availability; 3],
    identities: Vec<Identity>,
    host: usize,
    history: bool,
    order: [usize; 3],
    next: usize,
    venue: Option<&'static str>,
    attending: [bool; 3],
    counter: [bool; 3],
    pending: Option<Question>,
    receipts: Vec<Value>,
    generation: std::sync::Weak<()>,
}
impl LifeSim {
    /// Read a complete matching checkpoint, restoring it in caller order.
    /// Older outing snapshots have no needs. Do not silently substitute a
    /// different day's needs for a missing or skipped day.
    pub fn next_evening_needs(&self, day: u32, ids: [u32; 3]) -> Result<Option<[Needs; 3]>> {
        let o = self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("no roster")?;
        let c = &o.calendar;
        if c.needs.is_empty() {
            return Ok(None);
        }
        ensure!(
            day > 0 && day - 1 == c.last && Arc::ptr_eq(&self.places, &o.catalog),
            "wrong day or addresses"
        );
        let mut result = [c.needs[0]; 3];
        for (i, id) in ids.into_iter().enumerate() {
            ensure!(!ids[..i].contains(&id), "duplicate identity");
            let r = o
                .residents
                .iter()
                .find(|r| r.cid == id)
                .context("not registered")?;
            ensure!(
                self.citizens.get(r.index).is_some_and(|v| r.matches(v)),
                "resident changed"
            );
            result[i] = *c
                .needs
                .iter()
                .find(|n| n.citizen == id)
                .context("missing restored resident")?;
        }
        Ok(Some(result))
    }

    /// An evening without a model decision has no social observations.
    pub fn finish_quiet_evening(&mut self, day: u32, needs: [Needs; 3]) -> Result<()> {
        let mut cal = self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("no roster")?
            .calendar
            .clone();
        ensure!(day > cal.last, "stale schedule");
        cal.last = day;
        cal.meetings.retain(|m| day - m.day < KEEP_DAYS);
        cal.needs = needs.into();
        self.commit_calendar(cal)
    }

    fn commit_calendar(&mut self, cal: Calendar) -> Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .context("no roster")?;
        ensure!(
            Arc::ptr_eq(&self.places, &o.catalog)
                && o.residents
                    .iter()
                    .all(|r| self.citizens.get(r.index).is_some_and(|v| r.matches(v))),
            "outdated roster"
        );
        cal.validate(&o.residents.iter().map(|r| r.cid).collect::<Vec<_>>())?;
        o.calendar = cal;
        o.session = Arc::new(());
        Ok(())
    }
    pub fn evening_history(&self) -> &[Meeting] {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .map_or(&[], |o| o.calendar.meetings.as_slice())
    }
    pub fn start_evening(&self, day: u32, host: u32, people: [Availability; 3]) -> Result<Evening> {
        let o = self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("register a group first")?;
        ensure!(
            day > o.calendar.last && Arc::ptr_eq(&o.catalog, &self.places),
            "stale evening or addresses"
        );
        let mut identities = Vec::new();
        for (i, a) in people.iter().enumerate() {
            ensure!(
                !people[..i].iter().any(|p| p.citizen == a.citizen)
                    && (0. ..=1.).contains(&a.energy)
                    && (0. ..=1.).contains(&a.social_need),
                "invalid group"
            );
            let r = o
                .residents
                .iter()
                .find(|r| r.cid == a.citizen)
                .context("outside roster")?;
            let c = self
                .citizens
                .get(r.index)
                .filter(|c| r.matches(c))
                .context("resident changed")?;
            identities.push(Identity::of(c));
        }
        let h = people
            .iter()
            .position(|a| a.citizen == host)
            .context("unknown host")?;
        Ok(Evening {
            day,
            host: h,
            people,
            identities,
            seed: self.seed,
            history: o.history,
            order: [h, (h + 1) % 3, (h + 2) % 3],
            next: 0,
            venue: None,
            attending: [false; 3],
            counter: [false; 3],
            pending: None,
            receipts: vec![],
            generation: Arc::downgrade(&o.session),
        })
    }
}
fn destination(venue: Option<&'static str>, attending: [bool; 3]) -> [&'static str; 3] {
    if attending.iter().filter(|&&a| a).count() < 2 {
        return ["home"; 3];
    }
    attending.map(|yes| if yes { venue.unwrap_or("home") } else { "home" })
}
fn alternative(first: &str) -> &'static str {
    if first == "cafe" { "park" } else { "cafe" }
}
fn action(venue: &str) -> &'static str {
    match venue {
        "club" => "late night dancing",
        "park" => "quiet evening together at the park",
        "cafe" => "chat at a quiet cafe",
        _ => "night at home",
    }
}
fn reply_prompt(a: Availability, place: &str) -> String {
    // Describe needs, not the answer. Every mood sees every response.
    let energy = if a.energy < 0.20 {
        "exhausted"
    } else if a.energy < 0.60 {
        "a bit tired"
    } else {
        "alert"
    };
    let state = if a.social_need < 0.34 {
        format!("You feel {energy} and have had lots of company recently.")
    } else if a.social_need < 0.52 {
        format!("You feel {energy} and have seen your friends recently.")
    } else if a.energy < 0.20 {
        "You are exhausted but miss your friends.".into()
    } else if a.energy >= 0.60 {
        "You are alert and miss your friends.".into()
    } else {
        "You feel a bit tired and miss your friends.".into()
    };
    let invitation = action(place);
    let alt = if alternative(place) == "park" {
        "sitting outside at the park"
    } else {
        "spending time at a quiet cafe"
    };
    format!(
        "Classify the response this resident is likely to make to a {invitation} invitation. Yes means accept. No means stay home. Alternative means suggest {alt}. Resident says: {state} Current energy is {:.0}%. Need for company {:.0}%. What is most likely?",
        a.energy * 100.,
        a.social_need * 100.
    )
}

fn resolve_menu(first: &str) -> &'static [&'static str] {
    match first {
        "club" => &["club", "cafe", "home"],
        "park" => &["park", "cafe", "home"],
        "cafe" => &["cafe", "park", "home"],
        _ => unreachable!("only public venues have replies"),
    }
}

impl Evening {
    fn valid<'a>(&self, life: &'a LifeSim) -> Result<&'a Outings> {
        let o = life
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("planner disabled")?;
        ensure!(
            self.generation.ptr_eq(&Arc::downgrade(&o.session))
                && life.seed == self.seed
                && self.day > o.calendar.last
                && self.history == o.history
                && Arc::ptr_eq(&life.places, &o.catalog),
            "stale plan"
        );
        for identity in &self.identities {
            let r = o
                .residents
                .iter()
                .find(|r| r.cid == identity.0)
                .context("participant unavailable")?;
            ensure!(
                life.citizens
                    .get(r.index)
                    .is_some_and(|p| Identity::of(p) == *identity),
                "participant changed"
            );
        }
        Ok(o)
    }
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }
    pub fn complete(&self) -> bool {
        self.next >= 4 || self.next == 3 && !self.counter.contains(&true)
    }
    pub fn decisions(&self) -> &[Value] {
        &self.receipts
    }
    pub fn goals(&self) -> [&'static str; 3] {
        if !self.complete() {
            return ["home"; 3];
        }
        destination(self.venue, self.attending)
    }
    /// Submit one turn. Refusal, a missing reply and an invitation never
    /// imply that another resident has agreed to leave home.
    pub fn submit(&mut self, life: &LifeSim, seconds: f64) -> Result<()> {
        let o = self.valid(life)?;
        ensure!(
            self.pending.is_none()
                && !self.complete()
                && seconds.is_finite()
                && seconds >= 0.
                && seconds < 5400.
                && self
                    .receipts
                    .last()
                    .is_none_or(|v| v["s"].as_f64().unwrap() < seconds),
            "bad turn or clock"
        );
        let speaker = if self.next == 3 {
            self.host
        } else {
            self.order[self.next]
        };
        let agent = self.people[speaker];
        let id = agent.citizen;
        let p = life
            .citizens
            .iter()
            .find(|c| c.id == id)
            .unwrap()
            .personality;
        let prior: Vec<_> = o
            .calendar
            .meetings
            .iter()
            .filter(|m| {
                self.history
                    && speaker == self.host
                    && m.involves(id)
                    && self.people.iter().any(|a| a.citizen == m.a)
                    && self.people.iter().any(|a| a.citizen == m.b)
                    && self.day - m.day <= KEEP_DAYS
            })
            .cloned()
            .collect();
        let notes: Vec<_> = prior
            .iter()
            .map(|m| {
                format!(
                    "Day {}: {} min at the {} with resident {}.",
                    m.day,
                    (m.seconds / 60.).round() as i32,
                    m.place,
                    if id == m.a { m.b } else { m.a }
                )
            })
            .collect();
        let recall = if notes.is_empty() {
            "No shared evening recalled.".to_string()
        } else {
            notes.join(" ")
        };
        let mut recent = std::collections::BTreeSet::new();
        let mut seen = std::collections::BTreeSet::new();
        for m in &prior {
            recent.insert(m.day);
            seen.insert(m.place.as_str());
        }
        let fresh = OUTINGS[..3]
            .iter()
            .copied()
            .filter(|p| !seen.contains(p))
            .collect::<Vec<_>>();
        // Count an outing with two neighbors as one late evening. This is
        // evidence for the model, never a veto or priority among responses.
        let mut streak = 0;
        while self.day > streak + 1 && recent.contains(&(self.day - streak - 1)) {
            streak += 1;
        }
        let new_places = if fresh.is_empty() {
            "none".to_owned()
        } else {
            fresh.join(", ")
        };
        let context = format!(
            "You are resident {id} after dinner on day {}. Energy {:.2}, need for company {:.2}, sociability {:.2} (0 to 1). Work tomorrow. Memory: {recall} Consecutive evenings out before today: {streak}. Places you have not explored with these friends this week: {new_places}.",
            self.day, agent.energy, agent.social_need, p.sociability
        );
        let (prompt, labels): (_, &'static [&'static str]) = if self.next == 0 {
            let one = self.people[self.order[1]].citizen;
            let two = self.people[self.order[2]].citizen;
            (
                format!(
                    "{context} You can invite neighbors {one} and {two} for 18:30. You enjoy exploring new places and sharing a change of scene. Choose club for music, cafe for conversation, park to sit outside or home to rest. Which place would feel fresh tonight? Return one JSON choice."
                ),
                &OUTINGS,
            )
        } else if self.next == 3 {
            let first = self.venue.context("no invitation")?;
            let other = alternative(first);
            let votes = self
                .receipts
                .iter()
                .skip(1)
                .map(|r| r["text"].as_str().unwrap())
                .collect::<Vec<_>>()
                .join(" ");
            (
                format!(
                    "{context} You invited two friends to the {first}. {votes} Choose an evening with a willing friend. Who would you like to meet? Pick {first} for the original outing, {other} for the counteroffer or home to cancel. Nobody switches destinations without agreeing. Return one JSON choice."
                ),
                resolve_menu(first),
            )
        } else {
            let first = self.venue.context("no invitation")?;
            (reply_prompt(agent, first), &RESPONSE)
        };
        let payload = MindPromptPayload {
            citizen_id: id,
            citizen_name: String::new(),
            submitted_at_sim_s: seconds,
            urgency: Urgency::Routine,
            trigger: "evening_invitation".into(),
            system_prompt: String::new(),
            user_prompt: prompt.clone(),
            choices: None,
        };
        let owner = Arc::new(());
        let receiver = life
            .planner
            .as_ref()
            .unwrap()
            .worker
            .submit_choice(
                payload,
                labels,
                Duration::from_secs(18),
                Arc::downgrade(&owner),
            )
            .context("worker unavailable")?;
        self.pending = Some(Question {
            owner,
            receiver,
            labels,
            sent: Instant::now(),
            prompt,
            prior,
            speaker,
            time: seconds,
        });
        Ok(())
    }
    pub fn poll(&mut self, life: &LifeSim) -> Result<bool> {
        self.valid(life)?;
        let q = self.pending.as_ref().context("nothing submitted")?;
        let choice = match q.receiver.try_recv() {
            Err(TryRecvError::Empty) => return Ok(false),
            Ok(ChoiceResult::Selected(i)) if i < q.labels.len() => q.labels[i],
            Ok(ChoiceResult::Abstained) => "abstain",
            _ => {
                self.pending = None;
                anyhow::bail!("no valid model response")
            }
        };
        let q = self.pending.take().unwrap();
        self.record(
            q.speaker,
            choice,
            q.time,
            q.prior,
            q.prompt,
            q.labels,
            q.sent.elapsed().as_secs_f64() * 1000.,
        );
        drop(q.owner);
        Ok(true)
    }

    fn record(
        &mut self,
        speaker: usize,
        raw: &str,
        time: f64,
        prior: Vec<Meeting>,
        prompt: String,
        labels: &[&str],
        ms: f64,
    ) {
        let id = self.people[speaker].citizen;
        let host = self.people[self.host].citizen;
        let role = match self.next {
            0 => "invite",
            3 => "resolve",
            _ => "reply",
        };
        let choice = match raw {
            "yes" => "join",
            "no" => "decline",
            "alternative" => "counter",
            value => value,
        };
        let selected = OUTINGS[..3].iter().copied().find(|s| *s == choice);
        let original = if self.next == 0 { selected } else { self.venue };
        let alt = original.map(alternative);
        let text = match role {
            "invite" => {
                self.venue = selected;
                self.attending[self.host] = selected.is_some();
                if let Some(place) = selected {
                    format!(
                        "{id} invites {} and {} to the {place} at 18:30.",
                        self.people[self.order[1]].citizen, self.people[self.order[2]].citizen
                    )
                } else {
                    format!("{id} stays home. No invitation sent.")
                }
            }
            "reply" => {
                self.attending[speaker] = choice == "join";
                self.counter[speaker] = choice == "counter";
                match choice {
                    "join" => format!(
                        "{id} accepts the {} invitation from {host}.",
                        original.unwrap()
                    ),
                    "decline" => format!("{id} declines and stays home."),
                    "counter" => format!("{id} suggests the {} instead.", alt.unwrap()),
                    _ => format!("{id} leaves the invitation unanswered."),
                }
            }
            _ => {
                if selected == alt {
                    self.attending = self.counter;
                }
                self.attending[self.host] = selected.is_some();
                self.venue = selected;
                if let Some(place) = selected {
                    if self.attending.iter().filter(|&&v| v).count() >= 2 {
                        format!("{id} chooses the {place} with those who agreed.")
                    } else {
                        format!(
                            "{id} chooses the {place}, but nobody else agreed. The outing is off."
                        )
                    }
                } else {
                    format!("{id} cancels the outing.")
                }
            }
        };
        self.receipts.push(json!({"s":time,"id":id,"role":role,"raw_choice":raw,"choice":choice,"original":original,"alternative":alt,
            "text":text,"prompt":prompt,"prior":prior,"ms":ms,"source":"world_mind","offered":labels}));
        self.next = if self.venue.is_none() {
            4
        } else {
            self.next + 1
        };
    }
    /// Settle only measured, completed visits supplied by the controller.
    /// A no-show or an interrupted approach contributes no meeting.
    pub fn finish(self, life: &mut LifeSim, observations: Vec<Meeting>) -> Result<()> {
        self.settle(life, observations, vec![])
    }
    pub fn finish_with_needs(
        self,
        life: &mut LifeSim,
        observations: Vec<Meeting>,
        needs: [Needs; 3],
    ) -> Result<()> {
        self.settle(life, observations, needs.into())
    }
    fn settle(
        self,
        life: &mut LifeSim,
        observations: Vec<Meeting>,
        needs: Vec<Needs>,
    ) -> Result<()> {
        let o = self.valid(life)?;
        ensure!(self.complete(), "unfinished decisions");
        let goals = self.goals();
        let mut calendar = o.calendar.clone();
        calendar.last = self.day;
        calendar.meetings.retain(|m| self.day - m.day < KEEP_DAYS);
        for mut m in observations {
            ensure!(
                m.day == self.day
                    && self.venue == Some(&m.place)
                    && [m.a, m.b].iter().all(|id| self
                        .people
                        .iter()
                        .position(|a| a.citizen == *id)
                        .is_some_and(|i| goals[i] == m.place)),
                "meeting without a matching accepted plan"
            );
            if m.a > m.b {
                std::mem::swap(&mut m.a, &mut m.b);
            }
            calendar.meetings.push(m);
        }
        calendar.needs = needs;
        life.commit_calendar(calendar)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nobody_leaves_until_two_people_agree() {
        assert_eq!(destination(Some("cafe"), [true, false, false]), ["home"; 3]);
        assert_eq!(
            destination(Some("club"), [true, false, true]),
            ["club", "home", "club"]
        );
        assert_eq!(destination(None, [false; 3]), ["home"; 3]);
    }
    #[test]
    fn meeting_history_rejects_wrong_pairs_future_locations_and_expired_records() {
        let good = Meeting {
            day: 3,
            a: 12,
            b: 13,
            place: "cafe".into(),
            seconds: 90.,
        };
        let ok = |meetings| {
            Calendar {
                last: 9,
                meetings,
                needs: vec![],
            }
            .validate(&[12, 13, 14])
            .is_ok()
        };
        assert!(ok(vec![good.clone()]));
        for invalid in [
            Meeting {
                a: 13,
                ..good.clone()
            },
            Meeting {
                day: 2,
                ..good.clone()
            },
            Meeting {
                day: 10,
                ..good.clone()
            },
            Meeting {
                b: 99,
                ..good.clone()
            },
            Meeting {
                seconds: f64::NAN,
                ..good.clone()
            },
            Meeting {
                place: "nowhere".into(),
                ..good.clone()
            },
        ] {
            assert!(!ok(vec![invalid]));
        }
        assert!(!ok(vec![good.clone(), good.clone()]));
        assert!(!ok(vec![
            good.clone(),
            Meeting {
                b: 14,
                place: "park".into(),
                ..good
            }
        ]));
    }
    fn group() -> (LifeSim, [Availability; 3]) {
        let (_, mut sim, _, _) = crate::cafe::tests::town_seed(9., 5);
        sim.enable_behavior = true;
        let ids = [0, 1, 2].map(|i| sim.citizens[i].id);
        sim.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        sim.set_outing_residents(&ids).unwrap();
        (
            sim,
            ids.map(|citizen| Availability {
                citizen,
                energy: 0.7,
                social_need: 0.6,
            }),
        )
    }
    #[test]
    fn save_restore_preserves_only_observed_meetings_and_revokes_pending_plans() {
        let (mut sim, people) = group();
        let [a, b, c] = people.map(|p| p.citizen);
        let path = std::env::temp_dir().join(format!(
            "eo-evenings-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        let make_plan = |sim: &LifeSim| {
            let mut p = sim.start_evening(4, a, people).unwrap();
            p.next = 3;
            p.venue = Some("club");
            p.attending = [true, true, false];
            p
        };
        let observed = Meeting {
            day: 4,
            a: a.min(b),
            b: a.max(b),
            place: "club".into(),
            seconds: 173.3,
        };
        let invalid = Meeting {
            a,
            b: c,
            ..observed.clone()
        };
        assert!(
            make_plan(&sim)
                .finish(&mut sim, vec![observed.clone(), invalid])
                .is_err()
        );
        assert!(sim.evening_history().is_empty());
        make_plan(&sim)
            .finish(&mut sim, vec![observed.clone()])
            .unwrap();
        sim.save_outing_memory(&path).unwrap();
        let (mut restored, _) = group();
        let old = restored.start_evening(5, b, people).unwrap();
        restored.load_outing_memory(&path).unwrap();
        assert!(old.valid(&restored).is_err());
        assert!(restored.start_evening(4, b, people).is_err());
        assert!(restored.start_evening(5, b, people).is_ok());
        assert_eq!(restored.evening_history(), &[observed]);
        let mut bad: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        bad["evenings"]["meetings"][0]["place"] = json!("private");
        std::fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
        let (mut clean, _) = group();
        let current = clean.start_evening(5, b, people).unwrap();
        assert!(clean.load_outing_memory(&path).is_err());
        assert!(clean.evening_history().is_empty());
        assert!(current.valid(&clean).is_ok());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn counteroffers_are_not_consent_to_the_original_and_vice_versa() {
        let (life, people) = group();
        let begin = |a: &str, b: &str| {
            let mut p = life.start_evening(1, people[0].citizen, people).unwrap();
            p.record(0, "club", 1800., vec![], String::new(), &OUTINGS, 1.);
            p.record(1, a, 1860., vec![], String::new(), &RESPONSE, 1.);
            p.record(2, b, 1920., vec![], String::new(), &RESPONSE, 1.);
            p
        };
        let settle = |mut p: Evening, choice: &str| {
            assert!(!p.complete());
            assert_eq!(p.goals(), ["home"; 3]);
            p.record(
                0,
                choice,
                1980.,
                vec![],
                String::new(),
                resolve_menu("club"),
                1.,
            );
            assert!(p.complete());
            p.goals()
        };
        assert_eq!(
            settle(begin("yes", "alternative"), "club"),
            ["club", "club", "home"]
        );
        assert_eq!(
            settle(begin("yes", "alternative"), "cafe"),
            ["cafe", "home", "cafe"]
        );
        assert_eq!(settle(begin("alternative", "no"), "club"), ["home"; 3]);
        assert_eq!(
            settle(begin("alternative", "alternative"), "cafe"),
            ["cafe"; 3]
        );
        assert_eq!(settle(begin("alternative", "yes"), "abstain"), ["home"; 3]);
        let p = begin("no", "yes");
        assert!(p.complete());
        assert_eq!(p.goals(), ["club", "home", "club"]);
        assert_eq!(p.decisions()[1]["choice"], "decline");
        assert_eq!(begin("no", "abstain").goals(), ["home"; 3]);
    }

    #[test]
    fn needs_resume_by_identity_and_reject_gaps_duplicates_and_invalid_values_atomically() {
        let (mut life, people) = group();
        let ids = people.map(|v| v.citizen);
        let values = [0, 1, 2].map(|i| Needs {
            citizen: ids[i],
            energy: 0.25 * (1 + i) as f64,
            hunger: 0.125,
            social_need: 0.5,
        });
        assert_eq!(life.next_evening_needs(1, ids).unwrap(), None);
        life.finish_quiet_evening(1, values).unwrap();
        assert!(life.finish_quiet_evening(1, values).is_err());
        let path = std::env::temp_dir().join(format!(
            "eo-need-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        life.save_outing_memory(&path).unwrap();
        let (mut fresh, _) = group();
        fresh.load_outing_memory(&path).unwrap();
        let [a, b, c] = ids;
        assert_eq!(
            fresh.next_evening_needs(2, [b, a, c]).unwrap(),
            Some([values[1], values[0], values[2]])
        );
        assert!(fresh.next_evening_needs(2, [a, a, c]).is_err());
        assert!(fresh.next_evening_needs(3, ids).is_err());
        for first in [
            values[2],
            Needs {
                energy: f64::NAN,
                ..values[0]
            },
            Needs {
                social_need: 1.01,
                ..values[0]
            },
            Needs {
                hunger: -0.1,
                ..values[0]
            },
        ] {
            assert!(
                fresh
                    .finish_quiet_evening(2, [first, values[1], values[2]])
                    .is_err()
            );
            assert_eq!(fresh.next_evening_needs(2, ids).unwrap(), Some(values));
        }
        let mut bad: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        bad["evenings"]["needs"][1]["energy"] = json!(2);
        std::fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
        let (mut empty, _) = group();
        assert!(empty.load_outing_memory(&path).is_err());
        assert_eq!(empty.next_evening_needs(1, ids).unwrap(), None);
        std::fs::remove_file(path).unwrap();
    }
}
