//! Two independent hosts can reach the same neighbor. Only a single
//! accepted, still feasible invitation can acquire the guest's time.
use super::{discovery::Encounter, reunions::Meeting, *};
use std::sync::Weak;

mod rating;
mod repair;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GuestView {
    Full,
    Hidden,
    Neutral,
    Reverse,
    WithoutChange,
}

const ACTIVITY: [&str; 2] = [
    "a quiet walk in the park",
    "a sociable early dinner at a restaurant",
];
const LABELS: [&str; 2] = ["walk", "dinner"];

#[cfg(test)]
fn history(prior: &[Meeting], me: u32) -> String {
    describe(prior, me, None, true)
}
fn describe(prior: &[Meeting], me: u32, only: Option<u32>, detail: bool) -> String {
    let mut visible = vec![];
    for m in prior {
        for i in 0..2 {
            if !m.sent[i] || !(me == m.hosts[i] || me == m.guest) {
                continue;
            }
            let peer = if me == m.guest { m.hosts[i] } else { m.guest };
            if only.is_some_and(|id| id != peer) {
                continue;
            }
            let mut outcome = if m.selected == Some(i) && m.seconds > 0 {
                format!("you spent {} minutes together", m.seconds / 60)
            } else if m.selected == Some(i) {
                "you planned to meet but did not spend time together".into()
            } else {
                "you did not meet".into()
            };
            if detail
                && m.selected == Some(i)
                && let Some(change) = &m.change
            {
                let worker = if me == m.guest {
                    "Your shift".to_owned()
                } else {
                    format!("Neighbor {}'s shift", m.guest)
                };
                let response = match (change.host.as_str(), change.guest.as_deref()) {
                    ("later", Some("yes")) => "You both agreed to a later departure.",
                    ("later", Some("no")) if me == m.guest => {
                        "You declined the later time your neighbor suggested."
                    }
                    ("later", Some("no")) => "Your neighbor declined your proposed later time.",
                    ("cancel", _) if me == m.guest => "Your neighbor called off the outing.",
                    ("cancel", _) => "You called off the outing.",
                    ("abstain", _) | ("later", Some("abstain")) => "The change received no reply.",
                    _ => "There was no later time available.",
                };
                outcome.push_str(
                    &format!(
                        ". {worker} ran until {} after you had agreed to leave at {}. {response}",
                        time(change.until),
                        time(m.starts[i])
                    )
                    .trim_end_matches('.'),
                );
            }
            visible.push(format!(
                "On day {} with neighbor {}, {} came up and {}.",
                m.day, peer, ACTIVITY[i], outcome
            ));
        }
    }
    if visible.is_empty() {
        "No prior shared invitations.".into()
    } else {
        visible.join(" ")
    }
}
fn preference(social: f32) -> &'static str {
    if social < 0.40 {
        "You usually prefer quiet outdoor time and low-key company."
    } else if social >= 0.60 {
        "You usually enjoy lively conversation around a meal."
    } else {
        "You enjoy both quiet outings and lively meals."
    }
}
fn time(s: u32) -> String {
    format!("{:02}:{:02}", s / 3600, s % 3600 / 60)
}
fn members(m: &Meeting) -> [u32; 3] {
    [m.hosts[0], m.hosts[1], m.guest]
}
fn includes(m: &Meeting, id: u32) -> bool {
    members(m).contains(&id)
}

struct Turn {
    reply: Question,
    who: u32,
    labels: Vec<&'static str>,
    at: u32,
}
pub struct Competition {
    session: Weak<()>,
    start: u32,
    last: u32,
    policy: Policy,
    view: GuestView,
    social: [f32; 3],
    prior: Vec<Meeting>,
    next: usize,
    result: Meeting,
    decisions: Vec<Value>,
    pending: Option<Turn>,
    closed: bool,
    repairing: bool,
    ratings: [Option<u8>; 2],
    blocked: bool,
}
impl LifeSim {
    pub fn plan_competing(
        &self,
        day: u32,
        guest: u32,
        contacts: [&Encounter; 2],
        starts: [u32; 2],
        policy: Policy,
        view: GuestView,
    ) -> Result<Competition> {
        let o = self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("no roster")?;
        let mut hosts = [0; 2];
        let mut start = 0;
        let g = checked(self, o, guest)?;
        for (i, e) in contacts.iter().enumerate() {
            ensure!(
                e.at.checked_sub(e.since).is_some_and(|t| t >= 300)
                    && [e.host, e.guest].contains(&guest),
                "missing shared encounter"
            );
            start = start.max(e.at);
            let h = if e.host == guest { e.guest } else { e.host };
            let c = checked(self, o, h)?;
            ensure!(
                c.profile.household_id != g.profile.household_id
                    && [g, c]
                        .iter()
                        .all(|v| discovery::public_portal(self, v)
                            .is_some_and(|(id, _)| id == e.place)),
                "encounter no longer public"
            );
            hosts[i] = h;
        }
        ensure!(
            checked(self, o, hosts[0])?.profile.household_id
                != checked(self, o, hosts[1])?.profile.household_id,
            "same household"
        );
        ensure!(
            starts
                .iter()
                .all(|&s| s > start && s < 86400 - 2700 && s % 60 == 0)
                && starts[0].abs_diff(starts[1]) < 2700,
            "offers must overlap"
        );
        let venues = venues::venues(self, guest, hosts, starts)
            .context("no mutually reachable pair of venues")?;
        let result = Meeting {
            day,
            hosts,
            guest,
            venues,
            starts,
            doors: venues.map(|id| self.places.get(id).unwrap().door.pos),
            sent: [false; 2],
            selected: None,
            seconds: 0,
            change: None,
        };
        let prior = o
            .reunions
            .iter()
            .filter(|m| {
                m.day < day
                    && day - m.day <= KEEP
                    && members(&result).into_iter().any(|id| includes(m, id))
            })
            .cloned()
            .collect();
        let social =
            members(&result).map(|id| checked(self, o, id).unwrap().personality.sociability);
        let job = Competition {
            session: Arc::downgrade(&o.session),
            start,
            last: start,
            policy,
            view,
            social,
            prior,
            next: 0,
            result,
            decisions: vec![],
            pending: None,
            closed: false,
            repairing: false,
            ratings: [None; 2],
            blocked: false,
        };
        job.check(self)?;
        Ok(job)
    }
}
impl Competition {
    fn check(&self, life: &LifeSim) -> Result<()> {
        ensure!(!self.closed, "competition cancelled");
        let o = life
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .context("missing roster")?;
        ensure!(
            self.session.ptr_eq(&Arc::downgrade(&o.session))
                && Arc::ptr_eq(&life.places, &o.catalog),
            "stale competition"
        );
        let day = self.result.day;
        for (i, id) in members(&self.result).into_iter().enumerate() {
            let c = checked(life, o, id)?;
            ensure!(
                day > 0
                    && c.personality.sociability == self.social[i]
                    && !o
                        .reunions
                        .iter()
                        .any(|m| m.day > day || m.day == day && includes(m, id))
                    && !o
                        .appointments
                        .iter()
                        .any(|m| m.day > day || m.day == day && m.involves(id)),
                "resident or time conflict"
            );
        }
        Ok(())
    }
    fn guard_turn(&self, life: &LifeSim, now: u32, waiting: bool) -> Result<()> {
        self.check(life)?;
        ensure!(
            now >= self.start && now >= self.last && self.result.starts.iter().all(|s| now < *s),
            "stale decision"
        );
        let i = self.next;
        if i < 2 && !waiting {
            // The host's prompt promises free time. Check only that speaker's
            // trip, leaving the guest's calendar private until the reply.
            ensure!(
                venues::host_feasible(
                    life,
                    self.result.hosts[i],
                    self.result.venues[i],
                    self.result.starts[i],
                ),
                "host no longer available"
            );
        }
        Ok(())
    }
    pub fn feasible(&self, life: &LifeSim) -> [bool; 2] {
        [0, 1].map(|i| {
            venues::feasible(
                life,
                self.result.hosts[i],
                self.result.guest,
                self.result.venues[i],
                self.result.starts[i],
            )
        })
    }
    pub fn decisions(&self) -> &[Value] {
        &self.decisions
    }
    pub fn prior(&self) -> &[Meeting] {
        &self.prior
    }
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }
    pub fn offers_done(&self) -> bool {
        self.next >= 2
    }
    pub fn complete(&self) -> bool {
        self.next == 3 && !self.repairing
    }
    pub fn blocked(&self) -> bool {
        self.blocked
    }
    pub fn meeting(&self) -> &Meeting {
        &self.result
    }
    fn recall(&self, who: u32, peer: Option<u32>) -> String {
        let prior = if self.view == GuestView::Hidden && who == self.result.guest {
            &[][..]
        } else {
            self.prior.as_slice()
        };
        describe(prior, who, peer, self.view != GuestView::WithoutChange)
    }
    fn question(&self, life: &LifeSim) -> (String, Vec<&'static str>) {
        let m = &self.result;
        let n = self.next;
        if n < 2 {
            let recall = self.recall(m.hosts[n], Some(m.guest));
            return (
                format!(
                    "You are free after your delivery shift. You crossed paths with neighbor {} at the market. {} You have time for {} at {}. Would you invite this neighbor to join you or keep your plans private? Choose invite to ask, or pass to skip asking.",
                    m.guest,
                    recall,
                    ACTIVITY[n],
                    time(m.starts[n])
                ),
                vec!["invite", "pass"],
            );
        }
        let mut options = Vec::new();
        let mut labels = Vec::new();
        let feasible = self.feasible(life);
        for i in if self.view == GuestView::Reverse {
            [1, 0]
        } else {
            [0, 1]
        } {
            if !m.sent[i] {
                continue;
            }
            let available = if feasible[i] {
                "available"
            } else {
                "unavailable due to work or travel"
            };
            options.push(format!(
                "{} means {} at {} with neighbor {} ({}).",
                LABELS[i],
                ACTIVITY[i],
                time(m.starts[i]),
                m.hosts[i],
                available
            ));
            if feasible[i] {
                labels.push(LABELS[i]);
            }
        }
        let recall = self.recall(m.guest, None);
        let preference = if self.view == GuestView::Neutral {
            ""
        } else {
            preference(self.social[2])
        };
        let mut work = String::new();
        if let Some(c) = life.citizens.iter().find(|c| c.id == m.guest) {
            for b in c.schedule.windows(2) {
                if b[0].place_kind == PlaceKind::Workplace && transition(b[0]) >= 57600 {
                    work = format!(
                        "Your workplace needs you from {} to {} today. ",
                        time(transition(b[0])),
                        time(transition(b[1]))
                    );
                }
            }
        }
        labels.push("solo");
        (
            format!(
                "You are planning your free time after delivering orders. {work}{preference} {recall} {} These are 45-minute outings. Choose at most one available invitation, or choose solo to keep your own plans. Which would you personally prefer today?",
                options.join(" ")
            ),
            labels,
        )
    }

    // Replay the original messages only when sender, context, prompts and times
    // still match. Replayed host turns never count as calls to the local model.
    pub fn replay_host(&mut self, life: &LifeSim, record: &Value, now: u32) -> Result<()> {
        let result = self.replay_host_inner(life, record, now);
        self.cancel_on_error(result)
    }
    fn replay_host_inner(&mut self, life: &LifeSim, record: &Value, now: u32) -> Result<()> {
        self.guard_turn(life, now, false)?;
        let i = self.next;
        ensure!(
            i < 2 && !self.pending() && self.policy == Policy::Model,
            "invalid host replay"
        );
        let (prompt, labels) = self.question(life);
        let choice = record["choice"].as_str().context("missing choice")?;
        ensure!(
            record["source"] == "model"
                && record["id"] == self.result.hosts[i]
                && record["role"] == "invite"
                && record["prompt"] == prompt
                && record["done"] == now
                && record["s"]
                    .as_u64()
                    .is_some_and(|s| s >= self.last as u64 && s <= now as u64)
                && (labels.contains(&choice) || choice == "abstain"),
            "unmatched recorded offer"
        );
        self.last = now;
        self.record(
            life,
            choice,
            prompt,
            labels,
            "recorded",
            record["s"].as_u64().unwrap() as u32,
            now,
            0.,
        );
        Ok(())
    }
    fn record(
        &mut self,
        life: &LifeSim,
        choice: &str,
        prompt: String,
        labels: Vec<&'static str>,
        source: &str,
        at: u32,
        done: u32,
        ms: f64,
    ) {
        let n = self.next;
        let id = members(&self.result)[n];
        if n < 2 {
            self.result.sent[n] = choice == "invite";
        } else if let Some(i) = LABELS.iter().position(|&s| s == choice) {
            if self.result.sent[i] && self.feasible(life)[i] {
                self.result.selected = Some(i)
            } else {
                self.blocked = true;
            }
        }
        self.next += 1;
        if self.next == 2 && !self.result.sent.contains(&true) {
            self.next = 3;
        }
        self.decisions.push(json!({"id":id,"choice":choice,"role":if n<2{"invite"}else{"reply"},
            "source":source,"prompt":prompt,"offered":labels,"s":at,"done":done,"ms":ms,"steps":done-at}));
    }
    pub fn advance(&mut self, life: &LifeSim, now: u32) -> Result<()> {
        let result = self.advance_inner(life, now);
        self.cancel_on_error(result)
    }
    fn cancel_on_error(&mut self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            self.pending = None;
            self.closed = true;
        }
        result
    }
    fn advance_inner(&mut self, life: &LifeSim, now: u32) -> Result<()> {
        if let Some(turn) = &self.pending {
            ensure!(
                turn.reply.sent.elapsed() < Duration::from_secs(22),
                "late model delivery"
            );
        }
        if self.repairing {
            return self.repair_turn(life, now);
        }
        if self.next == 2
            && self.policy == Policy::Model
            && (self.ratings.iter().any(Option::is_some)
                || self.pending.as_ref().map_or_else(
                    || self.result.sent == [true, true] && self.feasible(life) == [true, true],
                    |t| t.labels == rating::SCALE,
                ))
        {
            return self.advance_rating(life, now);
        }
        let response = self.pending.as_ref().map(|turn| turn.reply.rx.try_recv());
        let waiting = matches!(response, Some(Err(TryRecvError::Empty)));
        self.guard_turn(life, now, waiting)?;
        self.last = now;
        if self.complete() || waiting {
            return Ok(());
        }
        if let Some(response) = response {
            let turn = self.pending.take().unwrap();
            let choice = match response {
                Ok(ChoiceResult::Selected(i)) if i < turn.labels.len() => turn.labels[i],
                Ok(ChoiceResult::Abstained) => "abstain",
                _ => anyhow::bail!("expired or invalid decision"),
            };
            let (prompt, labels) = self.question(life);
            ensure!(
                turn.who == members(&self.result)[self.next]
                    && prompt == turn.reply.prompt
                    && labels == turn.labels,
                "stale reply"
            );
            self.record(
                life,
                choice,
                prompt,
                labels,
                "model",
                turn.at,
                now,
                turn.reply.sent.elapsed().as_secs_f64() * 1000.,
            );
            return Ok(());
        }
        let (prompt, labels) = self.question(life);
        if self.policy == Policy::Rules {
            let choice = if self.next < 2 {
                "invite"
            } else {
                let active = (0..2)
                    .filter(|&i| self.result.sent[i] && self.feasible(life)[i])
                    .min_by_key(|&i| self.result.starts[i]);
                active.map_or("solo", |i| LABELS[i])
            };
            self.record(life, choice, String::new(), labels, "rules", now, now, 0.);
            return Ok(());
        }
        if labels.len() == 1 {
            self.record(
                life,
                "solo",
                String::new(),
                labels,
                "calendar",
                now,
                now,
                0.,
            );
            return Ok(());
        }
        let who = members(&self.result)[self.next];
        self.ask(life, who, now, prompt, labels)
    }
    fn ask(
        &mut self,
        life: &LifeSim,
        who: u32,
        now: u32,
        prompt: String,
        labels: Vec<&'static str>,
    ) -> Result<()> {
        let owner = Arc::new(());
        let payload = MindPromptPayload {
            citizen_id: who,
            citizen_name: String::new(),
            submitted_at_sim_s: f64::from(now),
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
                &labels,
                Duration::from_secs(22),
                Arc::downgrade(&owner),
            )
            .context("busy worker")?;
        self.pending = Some(Turn {
            reply: Question {
                _owner: owner,
                rx,
                sent,
                prompt,
            },
            who,
            labels,
            at: now,
        });
        Ok(())
    }
    pub fn booking(&self, life: &LifeSim) -> Result<Option<(u32, u32, u32, u32)>> {
        self.check(life)?;
        ensure!(self.complete(), "no final decision");
        if let Some(c) = &self.result.change {
            self.verify_shift(life, c.announced, c.until)?;
        }
        if let (Some(i), Some(start)) = (self.result.selected, self.result.active_start()) {
            ensure!(
                venues::feasible(
                    life,
                    self.result.hosts[i],
                    self.result.guest,
                    self.result.venues[i],
                    start
                ) && self.result.sent[i],
                "invalidated invitation"
            );
            Ok(Some((
                self.result.hosts[i],
                self.result.guest,
                self.result.venues[i],
                start,
            )))
        } else {
            Ok(None)
        }
    }
    pub fn finish(mut self, life: &mut LifeSim, seconds: u32) -> Result<()> {
        self.booking(life)?;
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        let mut history = o.reunions.clone();
        history.retain(|m| self.result.day - m.day < KEEP);
        self.result.seconds = seconds;
        history.push(self.result);
        reunions::validate(
            &history,
            &o.residents.iter().map(|r| r.cid).collect::<Vec<_>>(),
            &life.places,
        )?;
        o.reunions = history;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_mind::WorldMindConfig;
    use eo_data::places::PlaceIndex;
    use std::sync::mpsc;

    pub(super) fn competition() -> (LifeSim, Competition) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = life.places.all().to_vec();
        for kind in [PlaceKind::ParkPlaza, PlaceKind::Restaurant] {
            let mut venue = places[0].clone();
            venue.kind = kind;
            venue.building_id = format!("test_{kind:?}");
            venue.open_hours = kind.default_open_hours();
            places.push(venue);
        }
        life.places = Arc::new(PlaceIndex::from_places(places));
        let mut ids = [0; 3];
        for (i, c) in life.citizens[..3].iter_mut().enumerate() {
            ids[i] = c.id;
            c.profile.age_group = AgeGroup::Adult;
            c.profile.household_id = i as u32;
            c.profile.occupation = Occupation::DeliveryDriver;
            c.cruise_speed = 1.;
            c.materialized = false;
            c.active_block = 0;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: c.home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            }];
            c.leg = CitizenLeg::InsidePortal {
                place_id: 0,
                place_kind: PlaceKind::Cafe,
                macro_dest: None,
                macro_progress: 0.,
            };
        }
        life.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        life.set_invitation_residents(&ids).unwrap();
        let contacts = [ids[0], ids[1]].map(|host| Encounter {
            host,
            guest: ids[2],
            place: 0,
            kind: "Cafe".into(),
            since: 32000,
            at: 32300,
        });
        let q = life
            .plan_competing(
                1,
                ids[2],
                [&contacts[0], &contacts[1]],
                [59400, 61200],
                Policy::Model,
                GuestView::Full,
            )
            .unwrap();
        (life, q)
    }

    fn offer(q: &Competition, life: &LifeSim, now: u32, choice: &str) -> Value {
        json!({
            "source":"model", "id":q.result.hosts[q.next], "role":"invite",
            "prompt":q.question(life).0, "s":now, "done":now, "choice":choice
        })
    }

    #[test]
    fn replay_cannot_finish_two_passes_at_or_after_departure() {
        let (mut life, mut q) = competition();
        let deadline = q.result.starts[0];
        let first = offer(&q, &life, deadline - 2, "pass");
        q.replay_host(&life, &first, deadline - 2).unwrap();
        let late = offer(&q, &life, deadline, "pass");
        assert!(q.replay_host(&life, &late, deadline).is_err());
        let retry = offer(&q, &life, deadline - 1, "pass");
        assert!(q.replay_host(&life, &retry, deadline - 1).is_err());
        assert!(q.advance(&life, deadline - 1).is_err());
        assert_eq!(q.decisions().len(), 1);
        assert!(q.finish(&mut life, 0).is_err());
    }

    #[test]
    fn only_the_speakers_calendar_can_invalidate_a_host_turn() {
        let (mut life, mut q) = competition();
        let now = q.start;
        let first = offer(&q, &life, now, "invite");
        life.citizens[2].schedule[0].is_cashier_shift = true;
        q.replay_host(&life, &first, now).unwrap();
        assert_eq!(q.result.sent, [true, false]);
        let second = offer(&q, &life, now + 1, "invite");
        life.citizens[1].schedule[0].is_cashier_shift = true;
        assert!(q.replay_host(&life, &second, now + 1).is_err());
        assert_eq!(q.result.sent, [true, false]);
        assert!(q.closed);
    }

    #[test]
    fn pending_host_is_rechecked_when_a_reply_is_ready() {
        let (mut life, mut q) = competition();
        let now = q.start;
        let (prompt, labels) = q.question(&life);
        let (tx, rx) = mpsc::channel();
        q.pending = Some(Turn {
            reply: Question {
                _owner: Arc::new(()),
                rx,
                sent: Instant::now(),
                prompt,
            },
            who: q.result.hosts[0],
            labels,
            at: now,
        });
        life.citizens[0].schedule[0].is_cashier_shift = true;
        q.advance(&life, now + 1).unwrap();
        assert!(q.pending());
        tx.send(ChoiceResult::Selected(0)).unwrap();
        assert!(q.advance(&life, now + 2).is_err());
        assert!(!q.pending() && q.closed);
        assert!(q.decisions().is_empty());
        life.citizens[0].schedule[0].is_cashier_shift = false;
        assert!(q.advance(&life, now + 3).is_err());
    }

    #[test]
    fn live_rule_offers_also_require_an_available_sender() {
        let (mut life, mut q) = competition();
        q.policy = Policy::Rules;
        q.advance(&life, q.start).unwrap();
        life.citizens[1].schedule[0].is_cashier_shift = true;
        assert!(q.advance(&life, q.start + 1).is_err());
        assert_eq!(q.result.sent, [true, false]);
    }

    fn day() -> Meeting {
        Meeting {
            day: 1,
            guest: 17,
            hosts: [11, 13],
            venues: [1, 2],
            starts: [59400, 61200],
            doors: [[0.; 2]; 2],
            sent: [true, false],
            selected: Some(0),
            seconds: 1812,
            change: None,
        }
    }
    #[test]
    fn only_sent_offers_are_shared_with_their_own_participants() {
        let a = day();
        let g = history(&[a.clone()], 17);
        assert!(g.contains("neighbor 11") && g.contains("30 minutes") && !g.contains("13"));
        assert!(!history(&[a.clone()], 13).contains("17"));
        let mut b = a;
        b.sent[1] = true;
        let h = history(&[b], 13);
        assert!(h.contains("did not meet") && !h.contains("walk") && !h.contains("11"));
    }
    #[test]
    fn preferences_do_not_relabel_either_offer() {
        assert!(preference(0.02).contains("quiet"));
        assert!(preference(0.8).contains("meal"));
        assert_eq!(LABELS, ["walk", "dinner"]);
    }
}
