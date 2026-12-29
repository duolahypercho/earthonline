//! Optional, local social appointments for a materialized cohort.
//! The calendar can contain accepted invitations. It cannot create attendance,
//! shift workers home or assign a seat to somebody who is still in the street.
use super::*;
use ballot::Ballot;
use discovery::{Discovery, Opportunity};
use memory::{Experience, Record};
use visit::Meeting;
#[cfg(test)]
mod attendance_tests;
mod ballot;
pub(super) mod bookings;
mod capacity;
mod cadence;
mod discovery;
pub(super) mod encounter_memory;
mod passing;
mod public_exchange;
mod streamed;
mod draft;
pub(super) mod memory;
mod talk;
mod visit;

struct Request {
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
    speaker: u32,
    labels: Vec<&'static str>,
    sent: Instant,
}

struct Conversation {
    opportunity: Opportunity,
    ballot: Ballot,
    request: Option<Request>,
    decisions: Vec<(u32, &'static str)>,
}

impl Conversation {
    fn new(opportunity: Opportunity) -> Option<Self> {
        let ballot = Ballot::new(&opportunity)?;
        Some(Self { opportunity, ballot, request: None, decisions: Vec::new() })
    }

    fn answer(&mut self, speaker: CitizenId, label: &'static str) -> bool {
        if !self.ballot.answer(speaker, label) {
            return false;
        }
        self.decisions.push((speaker, label));
        true
    }

    fn available(&self, life: &LifeSim, residents: &[Resident]) -> bool {
        self.opportunity.members.iter().all(|id| {
            // A guest who already passed cannot veto a later reply by
            // leaving the room, and a counter cannot reopen that refusal.
            self.decisions.iter().any(|&(cid, answer)| {
                cid == *id && matches!(answer, "no" | "abstain")
            }) || residents.iter().any(|r| {
                r.cid == *id
                    && life.citizens.get(r.index).is_some_and(|c| {
                        r.matches(c) && c.materialized && !life.resident_interrupted(*id)
                    })
            })
        })
    }
}

#[derive(Default)]
pub(in crate::life) struct Gathering {
    destination: Option<PlaceId>,
    streamed: Vec<streamed::Candidate>,
    seen: Discovery,
    pub(super) encounters: encounter_memory::EncounterMemory,
    public_turns: passing::PublicTurns,
    public: public_exchange::Invitations,
    date: Option<Day>,
    contact: Vec<u32>,
    queue: VecDeque<Opportunity>,
    discussing: Option<Conversation>,
    calendar: Vec<Meeting>,
    to_recheck:Option<bookings::Plans>,
    drafts: bool,
    reply_drafts: bool,
    // Kept separate from decisions so a recorded intention cannot count
    // as an exchange while the speaker is en route.
    audience: Vec<(CitizenId, CitizenId)>,
    next_sample: f64,
}
impl Gathering {
    pub(super) fn clear_encounters(&mut self) {
        self.public_turns = Default::default();
        self.public.clear();
        self.encounters = Default::default();
    }

    pub(super) fn unfinished(&self) -> bool {
        self.discussing.is_some() || self.to_recheck.is_some() || !self.calendar.is_empty() || !self.queue.is_empty()
    }
    pub(in crate::life) fn together(&self, a: CitizenId, b: CitizenId) -> bool {
        self.audience
            .iter()
            .any(|&(i, j)| (a, b) == (i, j) || (a, b) == (j, i))
    }
}

impl ResidentPlanner {
    pub(in crate::life) fn lounge(&self) -> Option<&Gathering> {
        self.outings.as_ref().map(|o| &o.gathering)
    }
}

impl Outings {
    pub(super) fn leisure_departure(&self,cid:u32)->Option<u32> {
        self.gathering.calendar.iter().filter_map(|m|m.ready_departure(cid)).min()
    }
    pub(super) fn suspend_invitations(&mut self, time:f64) {
        self.gathering.public.clear();
        self.gathering.discussing=None;
        self.gathering.queue.clear();
        let mut calendar=std::mem::take(&mut self.gathering.calendar);
        for m in &mut calendar { m.suspend_drafts(self,time); }
        self.gathering.calendar=calendar;
    }
    pub(in crate::life::planner) fn on_social_trip(&self, id: u32) -> bool {
        self.gathering.calendar.iter().any(|m| m.traveling(id))
    }

    fn discover_gathering(
        &mut self,
        life: &LifeSim,
        net: &Network,
        hour: f64,
        time: f64,
        dest: PlaceId,
    ) {
        // Sampling twice each second keeps the discovery set small while
        // rejecting gaps. The commitment checks run again at the actual trip.
        if time < self.gathering.next_sample {
            return;
        }
        self.gathering.next_sample = time + 0.5;
        let found = self
            .gathering
            .seen
            .observe(life, net, &self.residents, hour, time, dest);
        for opportunity in found {
            self.enqueue_gathering(life, dest, opportunity);
        }
    }

    fn enqueue_gathering(&mut self, life: &LifeSim, dest: PlaceId, mut opportunity: Opportunity) {
        if opportunity.members.len() > 3
            || opportunity.members.iter().any(|id| self.gathering.contact.contains(id))
        {
            return;
        }
        self.gathering.filter_windows(life, dest, &mut opportunity);
        if opportunity.windows.is_empty() {
            return;
        }
        self.gathering.contact.extend(&opportunity.members);
        self.gathering.queue.push_back(opportunity);
    }

    fn social_turn(
        &mut self,
        life: &LifeSim,
        net: &Network,
        worker: &WorldMindWorker,
        scene: (f64, f64, Day, PlaceId),
    ) {
        let (hour, time, day, dest) = scene;
        if self.gathering.discussing.is_none()
            && let Some(mut opportunity) = self.gathering.queue.pop_front()
        {
            // Earlier queued parties may have booked since this observation.
            self.gathering.filter_windows(life, dest, &mut opportunity);
            if opportunity.windows.is_empty() {
                self.log(json!({"event":"social_cancel","citizen":opportunity.host,
                    "time":time,"day":day,"reason":"lounge_capacity"}));
                return;
            }
            // Record the actual choice set, after any earlier party booked.
            let mut event = json!({"event":"social_opportunity","citizen":opportunity.host,
                "members":opportunity.members,"met_at":opportunity.source_place(),"time":time,
                "observed_s":opportunity.at-opportunity.since,"destination":dest,
                "windows":opportunity.windows.iter().map(|w|[w.start,w.end]).collect::<Vec<_>>(),
                "walk_allowance_s":opportunity.departures});
            if let Some(receipt) = opportunity.exchange {
                event["public_exchange"] = json!(receipt.lines);
            }
            self.log(event);
            self.gathering.discussing = Conversation::new(opportunity);
        }
        let Some(mut discussion) = self.gathering.discussing.take() else {
            return;
        };
        let host = discussion.opportunity.host;
        if time < discussion.opportunity.at
            || time - discussion.opportunity.at > 15. * 60.
            || !discussion.available(life, &self.residents)
            || !discussion.opportunity.still_present(life, net, self, hour, time)
        {
            self.log(json!({"event":"social_cancel","time":time,"day":day,"citizen":host,"reason":"availability"}));
            return;
        }
        if let Some(mut request) = discussion.request.take() {
            let (choice, reason) = match request
                .reply
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .try_recv()
            {
                Err(TryRecvError::Empty) => {
                    discussion.request = Some(request);
                    self.gathering.discussing = Some(discussion);
                    return;
                }
                Ok(ChoiceResult::Selected(n)) if n < request.labels.len() => {
                    (Some(request.labels[n]), "model")
                }
                Ok(ChoiceResult::Abstained) => (Some("abstain"), "model"),
                Ok(ChoiceResult::Late) => (None, "late"),
                _ => (None, "failed"),
            };
            self.log(json!({"event":"social_answer","time":time,"day":day,"citizen":request.speaker,
                "choice":choice,"host":host,"source":reason,"elapsed_ms":request.sent.elapsed().as_secs_f64()*1000.}));
            let Some(label) = choice else { return };
            if !discussion.answer(request.speaker, label) {
                return;
            }
        }
        if let Some((cid, labels)) = discussion.ballot.ask() {
            let mut history = if self.history {
                memory::recall(&self.socials, day, cid, &discussion.opportunity.members)
            } else {
                String::new()
            };
            let clock = encounter_memory::stamp(day, hour);
            let neighbors = (self.history && cid == host && discussion.decisions.is_empty())
                .then(|| passing::members(life, &self.residents, &discussion.opportunity.members))
                .flatten();
            let reminder = neighbors.and_then(|pair| self.gathering.encounters
                .hint(life.seed, clock, self.history, &pair));
            if let Some(note) = reminder && discussion.opportunity.exchange.is_none() {
                history.insert_str(0, note);
            }
            let text = if let Some(exchange) = discussion.opportunity.exchange {
                exchange.prompt(life, dest, &discussion, cid, &labels, &history)
            } else {
                discussion.ballot.prompt(life, dest, &history)
            };
            let payload = MindPromptPayload {
                citizen_id: cid,
                citizen_name: String::new(),
                submitted_at_sim_s: time,
                urgency: Urgency::Routine,
                trigger: "evening_invitation".into(),
                user_prompt: text.clone(),
                system_prompt: String::new(),
                choices: None,
            };
            let owner = Arc::new(());
            if let Some(rx) = worker.submit_choice(
                payload,
                &labels,
                Duration::from_secs(18),
                Arc::downgrade(&owner),
            ) {
                if let (Some(_), Some(pair)) = (reminder, neighbors) {
                    self.gathering.encounters.admitted(life.seed, clock, self.history, &pair);
                }
                self.log(
                    json!({"event":"social_prompt","passing_reminder":reminder.is_some(),"citizen":cid,"time":time,"day":day,"host":host,
                    "options":labels,"history":self.history,"remembered":history,"prompt":text}),
                );
                discussion.request = Some(Request {
                    _owner: owner,
                    reply: Mutex::new(rx),
                    speaker: cid,
                    labels,
                    sent: Instant::now(),
                });
                self.gathering.discussing = Some(discussion);
            } else {
                self.log(json!({"event":"social_cancel","citizen":cid,"time":time,"day":day,"host":host,"reason":"worker_busy"}));
            }
            return;
        }
        let accepted = discussion.ballot.resolve();
        let interval = discussion.ballot.when();
        self.log(json!({"event":"social_decision","day":day,"citizen":host,"time":time,"destination":dest,
            "reason":discussion.ballot.outcome(),"decisions":discussion.decisions,
            "participants":accepted.as_ref().map(|(_,ids)|ids),
            "start":interval.map(|w|w.start),"end":interval.map(|w|w.end)}));
        if let (Some(window), Some(p)) = (interval, life.places.get(dest)) {
            for &guest in &discussion.opportunity.members {
                if guest != host
                    && discussion
                        .decisions
                        .iter()
                        .any(|&(id, v)| id == guest && v == "no")
                {
                    memory::add(
                        &mut self.socials,
                        Record {
                            day,
                            host,
                            guest,
                            destination: dest,
                            building: p.building_id.clone(),
                            starts: window.start,
                            result: Experience::Declined,
                            together_s: 0,
                            lines: [0, 0],
                            interrupted: false,
                            topics: Default::default(), follow_up: None, lunch_chat: None,
                        },
                    );
                }
            }
        }
        let Some((window, people)) = accepted else {
            return;
        };
        let op = &mut discussion.opportunity;
        // The full invitation is needed for decline memory above, but
        // only the confirmed party can bind the agreed window and trip.
        op.retain_members(&people);
        if !op.refresh(life, net, hour, time, dest) || !op.windows.contains(&window) {
            self.log(json!({"event":"social_cancel","time":time,"day":day,"citizen":host,"reason":"calendar_or_route_changed"}));
            return;
        }
        let seats = capacity::Demand { destination: dest, window, seats: people.len() };
        if !capacity::fits(life, seats, self.gathering.reserved()) {
            self.log(json!({"event":"social_cancel","time":time,"day":day,"citizen":host,
                "reason":"lounge_capacity"}));
            return;
        }
        if let Some(visit) = Meeting::new(life, &self.residents, op, dest, day, window, &people) {
            self.log(json!({"event":"social_booked","time":time,"day":day,"citizen":host,"members":people,
                "place":dest,"start":window.start,"end":window.end}));
            self.gathering.calendar.push(visit)
        }
    }
}

impl LifeSim {
    /// Enable model-led invitations at a registered social room with a
    /// real table, no implicit purchase and a path back to each home.
    pub fn set_gathering_place(&mut self, dest: PlaceId) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        let p = self
            .places
            .get(dest)
            .context("unknown social destination")?;
        let v = self
            .venues
            .get(
                self.venues
                    .by_building(&p.building_id)
                    .context("missing social room")?,
            )
            .context("unknown room")?;
        ensure!(
            p.kind == PlaceKind::Bar
                && v.kind == VenueKind::Cafe
                && v.counter.is_none()
                && v.slots
                    .iter()
                    .filter(|s| s.kind == SmartSlotKind::CafeSeat)
                    .count()
                    >= 2,
            "expected an unstaffed social lounge with at least two chairs"
        );
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .context("missing outing roster")?;
        ensure!(
            !o.started && o.residents.len() >= 2 && o.gathering.destination.is_none(),
            "register one lounge before stepping residents"
        );
        o.gathering.destination = Some(dest);
        Ok(())
    }
    /// Permit the local worker to suggest a short question during quiet
    /// time. This option does not schedule a visit or add any speech delay.
    pub fn enable_gathering_drafts(&mut self) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .context("missing outing roster")?;
        ensure!(
            !o.started && o.gathering.destination.is_some(),
            "register a lounge before enabling drafts"
        );
        o.gathering.drafts = true;
        Ok(())
    }
    /// Also let the listener prepare a private answer during quiet time.
    /// Neither draft reserves a turn or changes the speaking deadline.
    pub fn enable_gathering_reply_drafts(&mut self) -> anyhow::Result<()> {
        self.enable_gathering_drafts()?;
        let o = self.planner.as_mut().and_then(|p| p.outings.as_mut())
            .ok_or_else(|| anyhow::anyhow!("missing outing roster"))?;
        o.gathering.reply_drafts = true;
        Ok(())
    }

    pub fn gathering_draft_pending(&self) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.lounge())
            .is_some_and(|g| g.drafts && g.calendar.iter().any(Meeting::draft_pending))
    }
    pub fn invitation_pending(&self) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.lounge())
            .is_some_and(|g| g.discussing.is_some())
    }
    pub fn gathering_trip(&self, cid: CitizenId) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .is_some_and(|o| o.on_social_trip(cid))
    }

    pub(in crate::life) fn step_gatherings(
        &mut self,
        net: &Network,
        hour: f64,
        time: f64,
        dt: f64,
    ) {
        let Some(lounge) = self.planner.as_ref().and_then(|p|p.lounge()) else{return};
        if lounge.destination.is_none() && lounge.to_recheck.is_none() && lounge.streamed.is_empty(){return;}
        if !(hour.is_finite() && time.is_finite() && dt > 0. && dt.is_finite()) {
            return;
        }
        let mut planner = self.planner.take().unwrap();
        let o = planner.outings.as_mut().unwrap();
        streamed::admit(self, net, o);
        let dest = o.gathering.destination;
        if dest.is_none() && o.gathering.to_recheck.is_none() {
            self.planner = Some(planner);
            return;
        }
        let today = day(hour, time).saturating_add(o.day_offset);
        let g = &mut o.gathering;
        if g.date != Some(today) || !Arc::ptr_eq(&o.catalog, &self.places) {
            g.date = Some(today);
            g.contact.clear();
            g.queue.clear();
            g.discussing = None;
            g.next_sample = 0.;
            g.calendar.clear();
            g.audience.clear();
            g.seen = Default::default();
            g.public.clear();
        }
        if !Arc::ptr_eq(&o.catalog, &self.places) {
            g.clear_encounters();
        } else {
            o.track_public_exchange(self, net, hour, time, dt);
            o.observe_passing(self, hour, time, dt, today);
            o.resume_plans(self,net,hour,time,today,dest);
            let Some(dest)=dest else {self.planner=Some(planner);return;};
            if o.accepting && o.gathering.contact.len() < o.residents.len() && (6. ..20.5).contains(&hour) {
                o.discover_gathering(self, net, hour, time, dest);
                o.invite_from_exchange(self, net, hour, time, dest);
            }
            if o.accepting { o.social_turn(self, net, &planner.worker, (hour, time, today, dest)); }
            let state = &mut o.gathering;
            state.audience.clear();
            let mut calendar = std::mem::take(&mut state.calendar);
            let mut i = 0;
            while i < calendar.len() {
                let (before, remaining) = calendar.split_at_mut(i);
                let (meeting, after) = remaining.split_first_mut().unwrap();
                let others = before.iter().chain(after.iter()).filter_map(Meeting::demand);
                if meeting.step(self, net, o, &planner.worker, hour, time, dt, others) {
                    calendar.remove(i);
                } else {
                    i += 1;
                }
            }
            o.gathering.calendar = calendar;
        }
        self.planner = Some(planner);
    }
}
