//! Optional offscreen invitations between two registered residents.
//! Consent, a free timetable slot and measured attendance are distinct.
use super::*;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::sync::mpsc::Receiver;

const INVITE: &[&str] = &["early", "late", "pass"];
const REPLY: &[&str] = &["yes", "no", "other"];
const CONFIRM: &[&str] = &["yes", "no"];
pub mod availability;
pub mod competing;
pub mod discovery;
pub mod reunions;
pub mod venues;

const DEFAULT_TIMES: [u32; 2] = [58500, 73800];
fn default_times() -> [u32; 2] {
    DEFAULT_TIMES
}
fn original_times(v: &[u32; 2]) -> bool {
    *v == DEFAULT_TIMES
}
fn valid_times(v: [u32; 2]) -> bool {
    v[0] > 0
        && v[1] < 86400 - 2700
        && v[0] <= v[1].saturating_sub(2700)
        && v.iter().all(|t| t % 60 == 0)
}
fn interval(times: [u32; 2], slot: &str) -> Option<(u32, u32)> {
    let t = match slot {
        "early" => times[0],
        "late" => times[1],
        _ => return None,
    };
    Some((t, t + 2700))
}
fn clock(times: [u32; 2], slot: &str) -> String {
    let (s, _) = interval(times, slot).expect("a valid invitation time");
    format!("{:02}:{:02}", s / 3600, s % 3600 / 60)
}
const KEEP: u32 = 7;
const EMPTY: &str = "-";

pub fn window(slot: &str) -> Option<(u32, u32)> {
    interval(DEFAULT_TIMES, slot)
}
fn swap(slot: &str) -> &'static str {
    if slot == "early" { "late" } else { "early" }
}
fn accepted<'a>(offer: &'a str, reply: &str, answer: &str) -> Option<&'a str> {
    if window(offer).is_none() {
        return None;
    }
    match (reply, answer) {
        ("yes", EMPTY) => Some(offer),
        ("other", "yes") => Some(swap(offer)),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    #[serde(default = "default_times", skip_serializing_if = "original_times")]
    starts: [u32; 2],
    day: u32,
    host: CitizenId,
    guest: CitizenId,
    venue: PlaceId,
    #[serde(deserialize_with = "crate::life::saved_number::point")]
    door: [f64; 2],
    offer: String,
    reply: String,
    answer: String,
    slot: String,
    seconds: u32,
}
impl Entry {
    pub(super) fn protects_errand(&self, id: CitizenId, day: u32, start: f64, end: f64) -> bool {
        self.day == day && self.involves(id)
            && interval(self.starts, &self.slot)
                .is_some_and(|(a, b)| start < f64::from(b) && end > f64::from(a))
    }

    fn involves(&self, id: CitizenId) -> bool {
        self.host == id || self.guest == id
    }
    fn valid(&self) -> bool {
        let ok = |label: &str, choices: &[&str]| choices.contains(&label) || label == "abstain";
        valid_times(self.starts)
            && ok(&self.offer, INVITE)
            && if window(&self.offer).is_some() {
                ok(&self.reply, REPLY)
            } else {
                self.reply == EMPTY
            }
            && if self.reply == "other" {
                ok(&self.answer, CONFIRM)
            } else {
                self.answer == EMPTY
            }
            && match interval(self.starts, &self.slot) {
                Some((first, last)) => {
                    accepted(&self.offer, &self.reply, &self.answer) == Some(self.slot.as_str())
                        && self.seconds <= last - first
                }
                None => self.slot == "none" && self.seconds == 0,
            }
    }
    fn recall(&self, me: u32) -> String {
        let initiator = if me == self.host { "You" } else { "They" };
        let outcome = if self.seconds > 0 {
            format!(
                "met at {} for {} minutes",
                clock(self.starts, &self.slot),
                self.seconds / 60
            )
        } else if self.reply == "no" {
            "invitation declined".into()
        } else if self.answer == "no" {
            "the proposed change did not work".into()
        } else if self.slot != "none" {
            "a visit was planned but no shared time was observed".into()
        } else {
            "no meeting".into()
        };
        let offer = if window(&self.offer).is_none() {
            "did not send an invitation".to_owned()
        } else {
            format!("suggested {}", clock(self.starts, &self.offer))
        };
        format!(
            "Day {}. {initiator} {offer}. Outcome was {outcome}.",
            self.day
        )
    }
}

pub(super) fn validate_combined(entries: &[Entry], meetings: &[reunions::Meeting]) -> Result<()> {
    for m in meetings {
        ensure!(
            !entries.iter().any(|e| e.day == m.day
                && [m.hosts[0], m.hosts[1], m.guest]
                    .iter()
                    .any(|&id| e.involves(id))),
            "overlapping resident reservations"
        );
    }
    Ok(())
}
pub(super) fn validate(
    entries: &[Entry],
    ids: &[u32],
    places: &eo_data::places::PlaceIndex,
) -> Result<()> {
    let last = entries.last().map_or(0, |e| e.day);
    let mut previous = 0;
    let mut seen = std::collections::HashSet::new();
    for e in entries {
        ensure!(
            e.day > 0 && e.day >= previous && e.day <= last && last - e.day < KEEP && e.valid(),
            "invalid appointment history"
        );
        ensure!(
            [e.host, e.guest]
                .into_iter()
                .all(|id| ids.contains(&id) && seen.insert((e.day, id))),
            "unknown or double-booked resident"
        );
        let p = places.get(e.venue).context("missing venue")?;
        ensure!(
            p.kind == PlaceKind::ParkPlaza
                && p.door
                    .pos
                    .iter()
                    .zip(e.door)
                    .all(|(x, y)| (x - y).abs() < 1e-6),
            "changed public space"
        );
        previous = e.day;
    }
    Ok(())
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Policy {
    Model,
    Rules,
}
#[derive(Clone, Debug, PartialEq)]
struct Agenda {
    citizen: CitizenId,
    job: Occupation,
    child: Option<CitizenId>,
    blocks: Vec<ScheduleBlock>,
    sociability: f32,
    speed: f64,
    household: u32,
    early: Option<String>,
    late: Option<String>,
}
/// First simulation second at which a timetable change takes effect.
pub fn transition(b: ScheduleBlock) -> u32 {
    ((b.start_hour - 1e-6) * 3600.).ceil().max(0.) as u32
}
#[cfg(test)]
fn conflict(c: &Citizen, slot: &str) -> Option<String> {
    let (a, b) = window(slot)?;
    conflict_at(c, a, b)
}
fn conflict_at(c: &Citizen, a: u32, b: u32) -> Option<String> {
    let mut free = false;
    for (i, v) in c.schedule.iter().enumerate() {
        let start = transition(*v);
        let end = c.schedule.get(i + 1).map_or(86400, |x| transition(*x));
        if start >= b || end <= a {
            continue;
        }
        let what = if v.is_dog_walk {
            "dog walk"
        } else if v.is_cashier_shift {
            "cashier shift"
        } else {
            match v.place_kind {
                PlaceKind::Home | PlaceKind::ParkPlaza => "free",
                PlaceKind::Cafe if c.profile.occupation != Occupation::BaristaChef => "free",
                PlaceKind::School if c.profile.child_id.is_some() => "school pickup",
                PlaceKind::School => "class",
                PlaceKind::Workplace if c.profile.occupation == Occupation::NightShiftWorker => {
                    "night shift"
                }
                PlaceKind::Workplace | PlaceKind::Cafe => "work shift",
                PlaceKind::Supermarket => "grocery trip",
                _ => "reserved time",
            }
        };
        if what != "free" {
            return Some(format!(
                "{what} from {:02}:{:02} to {:02}:{:02}",
                start / 3600,
                start % 3600 / 60,
                end / 3600,
                end % 3600 / 60
            ));
        }
        free = start < a && end > b;
    }
    (!free).then(|| "another scheduled departure".into())
}
impl Agenda {
    fn of(c: &Citizen, starts: [u32; 2]) -> Self {
        Self {
            citizen: c.id,
            job: c.profile.occupation,
            child: c.profile.child_id,
            blocks: c.schedule.clone(),
            sociability: c.personality.sociability,
            speed: c.cruise_speed,
            household: c.profile.household_id,
            early: conflict_at(c, starts[0], starts[0] + 2700),
            late: conflict_at(c, starts[1], starts[1] + 2700),
        }
    }
    fn busy(&self, slot: &str) -> Option<&str> {
        if slot == "early" {
            self.early.as_deref()
        } else {
            self.late.as_deref()
        }
    }
    fn describe(&self, starts: [u32; 2]) -> String {
        format!(
            "{} is {}. {} is {}.",
            clock(starts, "early"),
            self.busy("early").unwrap_or("free"),
            clock(starts, "late"),
            self.busy("late").unwrap_or("free")
        )
    }
}
struct Question {
    _owner: Arc<()>,
    rx: Receiver<ChoiceResult>,
    sent: Instant,
    prompt: String,
}
pub struct Appointment {
    cancelled: bool,
    advanced: Option<u32>,
    starts: [u32; 2],
    at: Option<u32>,
    encounter: Option<String>,
    day: u32,
    venue: PlaceId,
    policy: Policy,
    people: [Agenda; 2],
    prior: Vec<Entry>,
    session: std::sync::Weak<()>,
    pending: Option<Question>,
    offer: String,
    reply: String,
    answer: String,
    decisions: Vec<Value>,
}

fn checked<'a>(life: &'a LifeSim, o: &Outings, id: u32) -> Result<&'a Citizen> {
    let r = o
        .residents
        .iter()
        .find(|r| r.cid == id)
        .context("unregistered resident")?;
    life.citizens
        .get(r.index)
        .filter(|c| r.matches(c) && c.profile.age_group == AgeGroup::Adult)
        .context("unavailable resident")
}
impl LifeSim {
    pub fn appointment_history(&self) -> &[Entry] {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .map_or(&[], |o| &o.appointments)
    }
    pub fn plan_appointment(
        &self,
        day: u32,
        host: u32,
        guest: u32,
        venue: PlaceId,
        policy: Policy,
    ) -> Result<Appointment> {
        self.plan_at(day, host, guest, venue, policy, DEFAULT_TIMES)
    }
    fn plan_at(
        &self,
        day: u32,
        host: u32,
        guest: u32,
        venue: u32,
        policy: Policy,
        starts: [u32; 2],
    ) -> Result<Appointment> {
        ensure!(valid_times(starts), "malformed appointment times");
        let o = self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("no roster")?;
        ensure!(
            day > 0 && host != guest && Arc::ptr_eq(&self.places, &o.catalog),
            "invalid invitation"
        );
        let people = [
            Agenda::of(checked(self, o, host)?, starts),
            Agenda::of(checked(self, o, guest)?, starts),
        ];
        let p = self.places.get(venue).context("unknown venue")?;
        ensure!(p.kind == PlaceKind::ParkPlaza, "not a public park");
        let prior = o
            .appointments
            .iter()
            .filter(|m| m.day < day && day - m.day <= KEEP && m.involves(host) && m.involves(guest))
            .cloned()
            .collect();
        let plan = Appointment {
            cancelled: false,
            advanced: None,
            starts,
            at: None,
            encounter: None,
            day,
            venue,
            policy,
            people,
            prior,
            session: Arc::downgrade(&o.session),
            pending: None,
            offer: EMPTY.into(),
            reply: EMPTY.into(),
            answer: EMPTY.into(),
            decisions: vec![],
        };
        plan.check(self)?;
        Ok(plan)
    }
}

impl Appointment {
    fn check(&self, life: &LifeSim) -> Result<()> {
        ensure!(!self.cancelled, "invitation cancelled");
        let o = life
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("no roster")?;
        ensure!(
            self.session.ptr_eq(&Arc::downgrade(&o.session))
                && Arc::ptr_eq(&life.places, &o.catalog),
            "stale session"
        );
        for a in &self.people {
            ensure!(
                !o.reunions.iter().any(|m| m.day > self.day
                    || m.day == self.day && (m.guest == a.citizen || m.hosts.contains(&a.citizen))),
                "another outing is already recorded"
            );
            let c = checked(life, o, a.citizen)?;
            ensure!(
                a.job == c.profile.occupation
                    && a.child == c.profile.child_id
                    && c.personality.sociability == a.sociability
                    && c.cruise_speed == a.speed
                    && c.profile.household_id == a.household
                    && a.blocks == c.schedule,
                "changed commitments"
            );
            ensure!(
                !o.appointments
                    .iter()
                    .any(|m| m.day > self.day || (m.day == self.day && m.involves(a.citizen))),
                "stale or conflicting appointment"
            );
        }
        Ok(())
    }
    fn turn(&self) -> Option<(&'static str, usize, &'static [&'static str])> {
        if self.offer == EMPTY {
            Some(("invite", 0, INVITE))
        } else if window(&self.offer).is_none() {
            None
        } else if self.reply == EMPTY {
            Some(("reply", 1, REPLY))
        } else if self.reply == "other" && self.answer == EMPTY {
            Some(("resolve", 0, CONFIRM))
        } else {
            None
        }
    }
    pub fn complete(&self) -> bool {
        self.turn().is_none()
    }
    pub fn decisions(&self) -> &[Value] {
        &self.decisions
    }
    pub fn prior(&self) -> &[Entry] {
        &self.prior
    }
    fn question(&self, role: &str, i: usize) -> String {
        let c = &self.people[i];
        // Private passes are not messages sent to the other resident.
        let visible: Vec<_> = self
            .prior
            .iter()
            .filter(|m| window(&m.offer).is_some())
            .collect();
        let history = if visible.is_empty() {
            "No previous invitations.".to_owned()
        } else {
            visible
                .iter()
                .map(|m| m.recall(c.citizen))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let agenda = c.describe(self.starts);
        let work = match c.job {
            Occupation::OfficeWorker => "office worker",
            Occupation::NightShiftWorker => "night shift worker",
            Occupation::DeliveryDriver => "delivery driver",
            Occupation::Retiree => "retiree",
            Occupation::Student => "student",
            Occupation::Homemaker => "homemaker",
            Occupation::Unemployed => "resident between jobs",
            _ => "resident",
        };
        let context = format!(
            "Your role is {work}. Your own calendar today: {agenda} Shared history: {history}"
        );
        // Describe personal appetite for company. Neither availability nor
        // temperament removes choices or sets a minimum acceptance rate.
        let mood = if c.sociability >= 0.65 {
            "You enjoy getting people together."
        } else if c.sociability < 0.25 {
            "You enjoy time to yourself."
        } else {
            "You like a mix of company and quiet time."
        };
        let option = |slot: &str| {
            let time = clock(self.starts, slot);
            if c.busy(slot).is_some() {
                format!("{time} (unavailable)")
            } else {
                format!("{time} (available)")
            }
        };
        let choice = match role {
            "invite" => format!(
                "Do you want a 45-minute park visit with a neighbor? Choose early for {}, late for {}, or pass to keep your own plans.",
                option("early"),
                option("late")
            ),
            "reply" => format!(
                "A neighbor invites you to the park. Choose yes for the proposed time {}, other to suggest {} instead, or no to decline the visit.",
                option(&self.offer),
                option(swap(&self.offer))
            ),
            _ => format!(
                "Your neighbor suggests {} instead. Choose yes to reschedule or no to decline the change.",
                option(swap(&self.offer))
            ),
        };
        let origin = self.encounter.as_deref().unwrap_or("");
        format!("{origin}{context} {mood} Keep your commitments. {choice}")
    }
    fn rule(&self, role: &str, i: usize) -> &'static str {
        let free = |s| self.people[i].busy(s).is_none();
        match role {
            "invite" => {
                if free("early") {
                    "early"
                } else if free("late") {
                    "late"
                } else {
                    "pass"
                }
            }
            "reply" => {
                if free(&self.offer) {
                    "yes"
                } else if free(swap(&self.offer)) {
                    "other"
                } else {
                    "no"
                }
            }
            _ => {
                if free(swap(&self.offer)) {
                    "yes"
                } else {
                    "no"
                }
            }
        }
    }
    pub fn submit(&mut self, life: &LifeSim) -> Result<()> {
        self.check(life)?;
        ensure!(self.pending.is_none(), "already awaiting an answer");
        let (role, i, labels) = self.turn().context("already complete")?;
        if self.policy == Policy::Rules {
            let raw = self.rule(role, i);
            self.record(raw, String::new(), 0.);
            return Ok(());
        }
        let prompt = self.question(role, i);
        let owner = Arc::new(());
        let payload = MindPromptPayload {
            citizen_id: self.people[i].citizen,
            citizen_name: String::new(),
            submitted_at_sim_s: f64::from(self.time()),
            urgency: Urgency::Routine,
            trigger: "appointment".into(),
            system_prompt: String::new(),
            user_prompt: prompt.clone(),
            choices: None,
        };
        let sent = Instant::now();
        let rx = life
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
            .context("busy worker")?;
        self.pending = Some(Question {
            _owner: owner,
            rx,
            sent,
            prompt,
        });
        Ok(())
    }
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }
    pub fn poll(&mut self, life: &LifeSim) -> Result<bool> {
        self.check(life)?;
        let (_, _, labels) = self.turn().context("already complete")?;
        let q = self.pending.as_ref().context("not submitted")?;
        let selected = match q.rx.try_recv() {
            Err(TryRecvError::Empty) => return Ok(false),
            Ok(ChoiceResult::Selected(i)) if i < labels.len() => labels[i],
            Ok(ChoiceResult::Abstained) => "abstain",
            _ => {
                self.pending = None;
                anyhow::bail!("no valid model answer")
            }
        };
        let q = self.pending.take().unwrap();
        self.record(selected, q.prompt, q.sent.elapsed().as_secs_f64() * 1000.);
        Ok(true)
    }
    fn time(&self) -> u32 {
        self.at
            .unwrap_or_else(|| 50400 + 60 * self.decisions.len() as u32)
    }
    fn record(&mut self, choice: &str, prompt: String, ms: f64) {
        let (role, i, labels) = self.turn().unwrap();
        let speaker = self.people[i].citizen;
        let peer = self.people[1 - i].citizen;
        let text = match role {
            "invite" => {
                self.offer = choice.into();
                match choice {
                    "early" | "late" => {
                        format!(
                            "{speaker} invites {peer} to the park for {}.",
                            clock(self.starts, choice)
                        )
                    }
                    "pass" => format!("{speaker} decides against inviting {peer} today."),
                    _ => format!("{speaker} sends no invitation."),
                }
            }
            "reply" => {
                self.reply = choice.into();
                match choice {
                    "yes" => format!(
                        "{speaker} accepts the {} invitation.",
                        clock(self.starts, &self.offer)
                    ),
                    "no" => format!("{speaker} declines the invitation."),
                    "other" => format!(
                        "{speaker} suggests {} instead.",
                        clock(self.starts, swap(&self.offer))
                    ),
                    _ => format!("{speaker} leaves the invitation unanswered."),
                }
            }
            _ => {
                self.answer = choice.into();
                match choice {
                    "yes" => format!(
                        "{speaker} agrees to move the visit to {}.",
                        clock(self.starts, swap(&self.offer))
                    ),
                    "no" => format!("{speaker} declines the proposed change."),
                    _ => format!("{speaker} leaves the change unanswered."),
                }
            }
        };
        self.decisions.push(json!({"s":self.time(),"id":speaker,"role":role,"choice":choice,"offered":labels,"text":text,"prompt":prompt,"ms":ms,"source":if self.policy==Policy::Model{"model"}else{"rules"}}));
    }
    /// Return the confirmed slot or the independent reason a proposal
    /// cannot become a trip. A guard never creates an invitation or consent.
    pub fn selection(&self, life: &LifeSim) -> Result<(&str, Option<String>)> {
        self.check(life)?;
        ensure!(self.complete(), "unfinished decisions");
        let Some(slot) = accepted(&self.offer, &self.reply, &self.answer) else {
            return Ok(("none", None));
        };
        for a in &self.people {
            if let Some(reason) = a.busy(slot) {
                return Ok(("none", Some(format!("{} has a {reason}.", a.citizen))));
            }
        }
        let p = life.places.get(self.venue).context("unknown venue")?;
        let (s, e) = interval(self.starts, slot).unwrap();
        if !(s..e).step_by(60).all(|t| p.is_open(f64::from(t) / 3600.)) {
            return Ok(("none", Some("Park closed during the visit.".into())));
        }
        Ok((slot, None))
    }
    pub fn finish(self, life: &mut LifeSim, seconds: u32) -> Result<()> {
        let (slot, _) = self.selection(life)?;
        let e = Entry {
            starts: self.starts,
            day: self.day,
            host: self.people[0].citizen,
            guest: self.people[1].citizen,
            venue: self.venue,
            door: life.places.get(self.venue).unwrap().door.pos,
            offer: self.offer.clone(),
            reply: self.reply.clone(),
            answer: self.answer.clone(),
            slot: slot.to_owned(),
            seconds,
        };
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        let mut history = o.appointments.clone();
        history.retain(|e| self.day - e.day < KEEP);
        history.push(e);
        validate(
            &history,
            &o.residents.iter().map(|r| r.cid).collect::<Vec<_>>(),
            &life.places,
        )?;
        o.appointments = history;
        Ok(())
    }
}

/// An optional conversation at an observed public place. The owner ticks
/// it once per simulation update. No waiting, retries or implied consent.
pub struct Invitation {
    pub contact: discovery::Encounter,
    pub starts: [u32; 2],
    pub venue: u32,
    pub reciprocating: bool,
    pub appointment: Appointment,
}

impl LifeSim {
    /// Register the same bounded roster as outing studies, leaving workday
    /// lunch decisions on their ordinary schedules.
    pub fn set_invitation_residents(&mut self, ids: &[u32]) -> Result<()> {
        self.set_outing_residents(ids)?;
        if let Some(o) = self.planner.as_mut().and_then(|p| p.outings.as_mut()) {
            o.lunch_enabled = false;
        }
        Ok(())
    }

    /// Select a speaker and two times using only an observed contact, recent
    /// invitations and today's commitments. A turn to speak can be declined.
    pub fn invite_neighbor(
        &self,
        day: u32,
        mut contact: discovery::Encounter,
        policy: Policy,
        recall: bool,
    ) -> Result<Option<Invitation>> {
        ensure!(
            contact.at < 86400
                && contact
                    .since
                    .checked_add(300)
                    .is_some_and(|t| t <= contact.at),
            "unobserved contact"
        );
        let o = self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("no roster")?;
        let a = checked(self, o, contact.host)?;
        let b = checked(self, o, contact.guest)?;
        ensure!(
            a.profile.household_id != b.profile.household_id
                && [a, b].into_iter().all(|c| {
                    discovery::public_portal(self, c).is_some_and(|(id, k)| {
                        id == contact.place && format!("{k:?}") == contact.kind
                    })
                }),
            "encounter ended or no longer public"
        );
        let last = o.appointments.iter().rev().find(|e| {
            e.day < day
                && day - e.day <= KEEP
                && e.involves(a.id)
                && e.involves(b.id)
                && window(&e.offer).is_some()
        });
        let reciprocating = last.is_some_and(|e| e.host == a.id);
        if reciprocating {
            std::mem::swap(&mut contact.host, &mut contact.guest);
        }
        let Some((venue, starts)) =
            availability::options(self, contact.host, contact.guest, contact.at)
        else {
            return Ok(None);
        };
        let mut appointment =
            self.plan_at(day, contact.host, contact.guest, venue, policy, starts)?;
        let setting = match contact.kind.as_str() {
            "ParkPlaza" => "a park",
            "Cafe" => "a cafe",
            "Supermarket" => "a supermarket",
            "Restaurant" => "a restaurant",
            _ => "a neighborhood venue",
        };
        appointment.encounter = Some(format!(
            "You crossed paths with this neighbor at {setting} today. "
        ));
        if !recall {
            appointment.prior.clear();
        }
        Ok(Some(Invitation {
            contact,
            starts,
            venue,
            reciprocating,
            appointment,
        }))
    }
}
impl Invitation {
    pub fn slot(&self, label: &str) -> Option<(u32, u32)> {
        interval(self.starts, label)
    }
    /// At most one worker operation per tick. A late response cannot book
    /// in the past or silently cause a different time to be selected.
    pub fn advance(&mut self, life: &LifeSim, now: u32) -> Result<bool> {
        let result = self.try_advance(life, now);
        if result.is_err() {
            // Drop the worker token immediately. An old reply must not survive
            // a deadline, a changed resident or a simulation rewind.
            self.appointment.pending = None;
            self.appointment.cancelled = true;
        }
        result
    }
    fn try_advance(&mut self, life: &LifeSim, now: u32) -> Result<bool> {
        self.appointment.check(life)?;
        ensure!(
            self.appointment.advanced.is_none_or(|t| t <= now),
            "clock moved backwards"
        );
        self.appointment.advanced = Some(now);
        ensure!(
            self.venue == self.appointment.venue
                && self.starts == self.appointment.starts
                && self.contact.host == self.appointment.people[0].citizen
                && self.contact.guest == self.appointment.people[1].citizen,
            "changed invitation"
        );
        ensure!(
            now >= self.contact.at && now < self.starts[0],
            "expired invitation"
        );
        let p = &mut self.appointment;
        if p.complete() {
            return Ok(true);
        }
        if p.pending() {
            p.poll(life)?;
        } else {
            p.at = Some(now);
            p.submit(life)?;
        }
        Ok(p.complete())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan() -> (LifeSim, u32, u32, u32) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_behavior = true;
        let (a, b) = (life.citizens[0].id, life.citizens[1].id);
        for c in &mut life.citizens[..2] {
            c.profile.age_group = AgeGroup::Adult;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: c.home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            }];
        }
        let park = life.places.len() as u32;
        let mut places = (0..park)
            .map(|id| life.places.get(id).unwrap().clone())
            .collect::<Vec<_>>();
        let mut plaza = places[0].clone();
        plaza.id = park;
        plaza.building_id = "public_park".into();
        plaza.kind = PlaceKind::ParkPlaza;
        plaza.door.pos = [30., 40.];
        places.push(plaza);
        life.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        life.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        life.set_outing_residents(&[a, b]).unwrap();
        (life, a, b, park)
    }
    #[test]
    fn an_expired_poll_cannot_revive_or_book_after_rewind() {
        let (life, a, b, park) = plan();
        let mut appointment = life.plan_appointment(1, a, b, park, Policy::Model).unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let owner = Arc::new(());
        let weak = Arc::downgrade(&owner);
        appointment.at = Some(1200);
        appointment.pending = Some(Question {
            _owner: owner,
            rx,
            sent: Instant::now(),
            prompt: String::new(),
        });
        let mut invite = Invitation {
            contact: discovery::Encounter {
                host: a,
                guest: b,
                place: park,
                kind: "ParkPlaza".into(),
                since: 900,
                at: 1200,
            },
            venue: park,
            starts: DEFAULT_TIMES,
            appointment,
            reciprocating: false,
        };
        for at in 1201..1500 {
            assert!(!invite.advance(&life, at).unwrap());
        }
        assert!(invite.advance(&life, DEFAULT_TIMES[0]).is_err());
        assert!(weak.upgrade().is_none());
        assert!(tx.try_send(ChoiceResult::Selected(0)).is_err());
        assert!(invite.advance(&life, 1501).is_err());
        assert!(invite.appointment.submit(&life).is_err());
        assert!(invite.appointment.selection(&life).is_err());
        assert!(invite.appointment.decisions().is_empty());
    }
    #[test]
    fn changed_walking_speed_invalidates_a_confirmed_trip() {
        let (mut life, a, b, park) = plan();
        let mut p = life
            .plan_at(1, a, b, park, Policy::Rules, [48000, 54600])
            .unwrap();
        p.record("late", String::new(), 0.);
        p.record("yes", String::new(), 0.);
        assert_eq!(p.selection(&life).unwrap().0, "late");
        life.citizens
            .iter_mut()
            .find(|c| c.id == a)
            .unwrap()
            .cruise_speed *= 0.1;
        assert!(p.selection(&life).is_err());
        assert!(p.finish(&mut life, 5).is_err());
        assert!(life.appointment_history().is_empty());
    }
    #[test]
    fn a_private_pass_is_never_a_decline_in_either_persons_prompt() {
        let (mut life, a, b, park) = plan();
        let mut p = life.plan_appointment(1, a, b, park, Policy::Model).unwrap();
        assert!(p.question("invite", 0).contains("16:15 (available)"));
        p.record("pass", String::new(), 0.);
        assert!(p.complete());
        p.finish(&mut life, 0).unwrap();
        let mut q = life.plan_appointment(2, b, a, park, Policy::Model).unwrap();
        assert_eq!(q.prior().len(), 1);
        assert!(q.question("invite", 0).contains("No previous invitations."));
        q.record("late", String::new(), 0.);
        assert!(q.question("reply", 1).contains("No previous invitations."));
        q.record("no", String::new(), 0.);
        q.finish(&mut life, 0).unwrap();
        let r = life.plan_appointment(3, a, b, park, Policy::Model).unwrap();
        let prompt = r.question("invite", 0);
        assert!(!prompt.contains("Day 1."));
        assert!(prompt.contains("Day 2. They suggested 20:30. Outcome was invitation declined."));
    }
    #[test]
    fn a_duty_at_the_exact_end_of_a_visit_does_not_leave_a_return_block() {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let c = &mut life.citizens[0];
        let block = ScheduleBlock {
            start_hour: 0.,
            place_id: c.home_place,
            place_kind: PlaceKind::Home,
            is_cashier_shift: false,
            is_dog_walk: false,
        };
        c.schedule = vec![
            block,
            ScheduleBlock {
                start_hour: 17.,
                place_kind: PlaceKind::Workplace,
                ..block
            },
        ];
        assert!(conflict(c, "early").is_some());
        c.schedule[1].start_hour += 0.1 / 3600.;
        assert_eq!(transition(c.schedule[1]), 61201);
        assert!(conflict(c, "early").is_none());
        c.schedule[0].is_dog_walk = true;
        assert!(conflict(c, "early").is_some());
    }
    #[test]
    fn no_reply_or_unconfirmed_time_change_never_books_a_visit() {
        assert_eq!(accepted("early", "other", "yes"), Some("late"));
        assert_eq!(accepted("late", "other", "yes"), Some("early"));
        for (offer, reply, answer) in [
            ("early", "no", "-"),
            ("late", "other", "no"),
            ("late", "other", "abstain"),
            ("pass", "yes", "-"),
            ("late", "abstain", "-"),
        ] {
            assert_eq!(accepted(offer, reply, answer), None);
        }
    }
    #[test]
    fn older_private_passes_do_not_reach_the_other_resident() {
        let (mut life, a, b, park) = plan();
        let mut p = life.plan_appointment(1, a, b, park, Policy::Rules).unwrap();
        p.record("pass", String::new(), 0.);
        assert!(p.finish(&mut life, 1).is_err());
        assert!(life.appointment_history().is_empty());
        let mut p = life.plan_appointment(1, a, b, park, Policy::Rules).unwrap();
        p.record("pass", String::new(), 0.);
        p.finish(&mut life, 0).unwrap();
        let q = life.plan_appointment(2, b, a, park, Policy::Model).unwrap();
        assert_eq!(q.prior().len(), 1);
        assert!(!q.question("invite", 0).contains("did not send"));
        assert!(q.question("invite", 0).contains("No previous invitations"));
    }
    #[test]
    fn appointments_use_measured_time_and_restore_only_matching_contacts() {
        let (mut life, a, b, park) = plan();
        let mut p = life.plan_appointment(1, a, b, park, Policy::Rules).unwrap();
        p.record("early", String::new(), 0.);
        p.record("other", String::new(), 0.);
        assert!(p.selection(&life).is_err());
        p.record("yes", String::new(), 0.);
        assert_eq!(p.selection(&life).unwrap().0, "late");
        p.finish(&mut life, 903).unwrap();
        assert!(life.plan_appointment(1, b, a, park, Policy::Rules).is_err());
        let path = std::env::temp_dir().join(format!(
            "eo-appointments-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        life.save_outing_memory(&path).unwrap();
        let (mut fresh, _, _, _) = plan();
        let stale = fresh
            .plan_appointment(2, b, a, park, Policy::Rules)
            .unwrap();
        fresh.load_outing_memory(&path).unwrap();
        assert!(stale.check(&fresh).is_err());
        let q = fresh
            .plan_appointment(2, b, a, park, Policy::Rules)
            .unwrap();
        assert!(
            q.question("invite", 0)
                .contains("met at 20:30 for 15 minutes")
        );
        let mut bad: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        bad["appointments"][0]["seconds"] = json!(2800);
        std::fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
        let (mut clean, _, _, _) = plan();
        assert!(clean.load_outing_memory(&path).is_err());
        assert!(clean.appointment_history().is_empty());
        std::fs::remove_file(path).unwrap();
        fresh.citizens[0].schedule[0].is_cashier_shift = true;
        assert!(q.check(&fresh).is_err());
    }
}
