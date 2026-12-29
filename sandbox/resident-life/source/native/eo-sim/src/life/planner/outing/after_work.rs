//! Optional decisions when a household already knows the cost of an errand.
//! A model chooses between real actions. An answer neither spends money nor
//! awards a meal. Only a valid future schedule transition may consume it.
use super::*;
use crate::life::household;
use std::task::Poll;
mod ballot;
mod shift;
pub(super) mod supper;
mod survey;
use survey::{Plan, Purpose, Survey};
#[cfg(test)]
pub(super) mod tests;

struct Request {
    plan: Plan,
    _owner: Arc<()>,
    channel: Mutex<Receiver<ChoiceResult>>,
    submitted: Instant,
}
struct Decision {
    plan: Plan,
    label: usize,
}
struct Applied {
    citizen: CitizenId,
    day: Day,
    receipt_day: Day,
    block: usize,
    target: PlaceId,
    purpose: Purpose,
    schedule: [ScheduleBlock; 3],
    arrived: bool,
    settled: bool,
    old_purchases: u32,
    old_consumed: u32,
}
impl Applied {
    fn current(&self, c: &Citizen, hour: f64, time: f64) -> bool {
        c.id == self.citizen
            && c.active_block == self.block
            && day(hour, time) == self.day
            && (self.schedule[1].start_hour..self.schedule[2].start_hour).contains(&hour)
            && survey::window(c, self.block) == Some((self.purpose, self.schedule))
    }
    fn milestone(&mut self, life: &LifeSim, c: &Citizen, time: f64) -> Option<Value> {
        let h = life.household(c.id)?;
        let home = self.target == c.home_place;
        if !self.arrived {
            let event = match (home, self.purpose) {
                (true, _) if household::at_home(life, c) => "home_station",
                (false, Purpose::Dinner) if dining_place(life, c) == Some(self.target) => {
                    "restaurant_seat"
                }
                (false, Purpose::Groceries)
                    if matches!(&c.leg,
                    CitizenLeg::InVenue{place_id,stage:VenueStage::FetchCart | VenueStage::BrowseShelf
                    | VenueStage::CheckoutQueue | VenueStage::CheckoutRegister,..} if *place_id==self.target) =>
                {
                    "inside_market"
                }
                _ => return None,
            };
            self.arrived = true;
            if home && self.purpose == Purpose::Groceries {
                self.settled = true
            }
            return Some(
                json!({"event":"after_work_arrival","citizen":c.id,"day":self.receipt_day,"time":time,
               "purpose":self.purpose.name(),"place":self.target,"evidence":event,"pantry":h.pantry}),
            );
        }
        if self.settled {
            return None;
        }
        let action = match (home, self.purpose) {
            (false, Purpose::Groceries) if h.purchases > self.old_purchases => "basket_paid",
            (true, Purpose::Dinner) if h.consumed > self.old_consumed => "pantry_serving_used",
            (false, Purpose::Dinner)
                if dining_place(life, c) == Some(self.target)
                    && life
                        .table_meal(c.id)
                        .is_some_and(|cue| cue.paid && cue.done && cue.eaten == 3) =>
            {
                "table_meal_finished"
            }
            _ => return None,
        };
        self.settled = true;
        Some(
            json!({"event":"after_work_result","citizen":c.id,"day":self.receipt_day,"time":time,
          "purpose":self.purpose.name(),"place":self.target,"evidence":action,"pantry":h.pantry,
          "balance":life.resident_balance_cents(c.id)}),
        )
    }
}
#[derive(Default)]
struct State {
    surveyed: Option<(Day, usize)>,
    retry: Option<((Day, usize), f64)>,
    picked: Option<Decision>,
    active: Option<Applied>,
}
impl State {
    fn may_scan(&self, key: (Day, usize), now: f64) -> bool {
        self.surveyed.is_none_or(|last| last < key)
            && self
                .retry
                .is_none_or(|(for_key, after)| for_key < key || (for_key == key && now >= after))
    }
    fn defer_busy(&mut self, key: (Day, usize), now: f64, seconds_to_shift: f64) -> bool {
        // Only a worker refusal made before submission qualifies. Once
        // admitted, even an abstention is a real answer and must stand.
        if self.retry.is_some_and(|(for_key, _)| for_key == key)
            || self.surveyed != Some(key)
            || seconds_to_shift < 150.
        {
            return false;
        }
        self.retry = Some((key, now + 20.));
        self.surveyed = None;
        true
    }
}

pub(super) struct AfterWork {
    reverse: bool,
    independent: bool,
    ballot: Option<ballot::Ballot>,
    next_scan: f64,
    cursor: usize,
    slots: Vec<State>,
    survey: Option<Survey>,
    pending: Option<Request>,
}
impl AfterWork {
    fn new(count: usize, reverse: bool) -> Self {
        Self {
            reverse,
            independent: false,
            ballot: None,
            next_scan: 0.,
            cursor: 0,
            slots: (0..count).map(|_| State::default()).collect(),
            survey: None,
            pending: None,
        }
    }
    pub(super) fn suspend(&mut self) {
        self.ballot=None;
        self.pending=None;
        self.survey=None;
        for slot in &mut self.slots {
            slot.picked=None;
            slot.retry=None;
        }
    }
    fn process(
        &mut self,
        o: &mut Outings,
        life: &LifeSim,
        net: &Network,
        worker: &WorldMindWorker,
        hour: f64,
        time: f64,
    ) {
        if !Arc::ptr_eq(&o.catalog, &life.places) || !time.is_finite() || !hour.is_finite() {
            self.pending = None;
            self.ballot = None;
            self.survey = None;
            for s in &mut self.slots {
                s.active = None;
                s.picked = None
            }
            return;
        }
        o.observe_supper(life, hour, time);
        self.observe(o, life, net, hour, time);
        if !o.accepting {return;}
        if self.pending.is_some() {
            self.poll(o, life, net, hour, time);
            return;
        }
        if let Some(mut vote) = self.ballot.take() {
            let k = vote.plan.resident;
            let r = &o.residents[k];
            let id = r.cid;
            let result = match life
                .citizens
                .get(r.index)
                .filter(|c| r.matches(c) && !o.on_social_trip(c.id))
            {
                Some(c) => vote.poll(worker, life, net, c, hour, time),
                None => Poll::Ready(Err("stale")),
            };
            let Poll::Ready(outcome) = result else {
                self.ballot = Some(vote);
                return;
            };
            let mut ev = vote.receipt();
            let plan = vote.plan;
            let answer = outcome.ok();
            let status = outcome.err().unwrap_or("selected");
            ev.as_object_mut().unwrap().extend(json!({"event":"after_work_reply","time":time,
                "day":plan.day.saturating_add(o.day_offset),"citizen":id,"purpose":plan.purpose.name(),"status":status,
                "choice":answer.map(|i|plan.labels[i]),"place":answer.and_then(|i|plan.selected(i))
            }).as_object().unwrap().clone());
            o.log(ev);
            if let Some(label) = answer {
                self.slots[k].picked = Some(Decision { plan, label });
            }
            return;
        }
        if let Some(mut survey) = self.survey.take() {
            let k = survey.plan.resident;
            let r = &o.residents[k];
            let receipt_day = survey.plan.day.saturating_add(o.day_offset);
            let Some(c) = life.citizens.get(r.index).filter(|c| r.matches(c)) else {
                return;
            };
            if !survey.plan.valid(life, net, c, hour, time, false) || o.on_social_trip(c.id) {
                o.log(json!({"event":"after_work_unavailable","reason":"changed_during_survey",
                    "day":receipt_day,"time":time,"citizen":c.id}));
                return;
            }
            match survey.advance(net) {
                Poll::Pending => {
                    self.survey = Some(survey);
                    return;
                }
                Poll::Ready(false) => {
                    o.log(json!({"event":"after_work_unavailable","reason":"unsupported_route","time":time,"day":receipt_day,
                      "citizen":c.id,"purpose":survey.plan.purpose.name()}));
                    return;
                }
                Poll::Ready(true) => {}
            }
            let plan = survey.plan;
            if !plan.available(life, net, c, hour) {
                o.log(json!({"event":"after_work_unavailable","reason":"capacity_time_or_price","time":time,"day":receipt_day,
                   "citizen":c.id,"purpose":plan.purpose.name()}));
                return;
            }
            if self.independent {
                let Some((prompts, facts)) = plan.rating_prompts(life, c, o.history, r, hour)
                else {
                    return;
                };
                let mut vote = ballot::Ballot::new(plan, prompts, facts, receipt_day);
                match vote.poll(worker, life, net, c, hour, time) {
                    Poll::Pending => {
                        let v = vote.receipt();
                        o.log(json!({"event":"after_work_offer","time":time,"day":receipt_day,
                            "citizen":c.id,"purpose":vote.plan.purpose.name(),"block":vote.plan.block,
                            "method":"individual_ratings","prompts":v["prompts"],"facts":v["facts"]}));
                        self.ballot = Some(vote);
                    }
                    Poll::Ready(rc) => {
                        let reason = rc.err().unwrap_or("invalid_initial_state");
                        let retry = reason == "worker_busy"
                            && self.slots[k].defer_busy(
                                (vote.plan.day, vote.plan.block),
                                time,
                                (vote.plan.when[1].start_hour - hour) * 3600.,
                            );
                        o.log(
                            json!({"event":"after_work_unavailable","reason":reason,"time":time,"day":receipt_day,
                            "citizen":c.id,"purpose":vote.plan.purpose.name(),"retry":retry}),
                        );
                    }
                }
                return;
            }
            let Some((prompt, facts)) = plan.question(life, c, o.history, r, hour) else {
                return;
            };
            let payload = MindPromptPayload {
                citizen_id: c.id,
                citizen_name: String::new(),
                submitted_at_sim_s: time,
                urgency: Urgency::Routine,
                trigger: "after_work".into(),
                system_prompt: String::new(),
                user_prompt: prompt.clone(),
                choices: None,
            };
            let owner = Arc::new(());
            let Some(channel) = worker.submit_choice(
                payload,
                &plan.labels,
                Duration::from_secs(8),
                Arc::downgrade(&owner),
            ) else {
                let retry = self.slots[k].defer_busy(
                    (plan.day, plan.block),
                    time,
                    (plan.when[1].start_hour - hour) * 3600.,
                );
                o.log(
                    json!({"event":"after_work_unavailable","reason":"worker_busy","time":time,"day":receipt_day,
                  "citizen":c.id,"purpose":plan.purpose.name(),"retry":retry}),
                );
                return;
            };
            o.log(
                json!({"event":"after_work_offer","time":time,"day":receipt_day,"citizen":c.id,
                 "purpose":plan.purpose.name(),"prompt":prompt,"facts":facts,"block":plan.block}),
            );
            self.pending = Some(Request {
                plan,
                _owner: owner,
                channel: Mutex::new(channel),
                submitted: Instant::now(),
            });
            return;
        }
        if time < self.next_scan || o.has_lunch_request() || o.residents.is_empty() {
            return;
        }
        self.next_scan = time + 2.;
        // Round robin so a busy worker or a slow survey cannot favor roster order.
        let n = o.residents.len();
        let k = self.cursor % n;
        self.cursor = (k + 1) % n;
        let r = &o.residents[k];
        let Some(c) = life.citizens.get(r.index).filter(|c| r.matches(c)) else {
            return;
        };
        let key = (day(hour, time), c.active_block.saturating_add(1));
        if !self.slots[k].may_scan(key, time) || o.on_social_trip(c.id) {
            return;
        }
        if let Some(survey) = Survey::new(life, net, k, c, hour, time, self.reverse) {
            self.slots[k].surveyed = Some(key);
            self.survey = Some(survey);
        }
    }
    fn poll(&mut self, o: &mut Outings, life: &LifeSim, net: &Network, hour: f64, time: f64) {
        let Some(mut request) = self.pending.take() else {
            return;
        };
        let plan = &request.plan;
        let k = plan.resident;
        let r = &o.residents[k];
        let id = r.cid;
        let accepted = life.citizens.get(r.index).is_some_and(|c| {
            r.matches(c) && !o.on_social_trip(c.id) && plan.valid(life, net, c, hour, time, false)
        });
        let (status, answer) = if !accepted {
            ("stale", None)
        } else if request.submitted.elapsed() >= Duration::from_secs(8) {
            ("expired", None)
        } else {
            match request
                .channel
                .get_mut()
                .unwrap_or_else(|p| p.into_inner())
                .try_recv()
            {
                Err(TryRecvError::Empty) => {
                    self.pending = Some(request);
                    return;
                }
                Ok(ChoiceResult::Selected(i)) if i < plan.labels.len() => {
                    if plan.available(life, net, &life.citizens[r.index], hour) {
                        ("selected", Some(i))
                    } else {
                        ("changed", None)
                    }
                }
                Ok(ChoiceResult::Abstained) => ("abstained", None),
                Ok(ChoiceResult::Late) => ("late", None),
                _ => ("failed", None),
            }
        };
        o.log(json!({"event":"after_work_reply","time":time,"day":plan.day.saturating_add(o.day_offset),"citizen":id,
            "purpose":plan.purpose.name(),"status":status,"place":answer.and_then(|i|plan.selected(i)),
            "choice":answer.map(|i|plan.labels[i]),"elapsed_ms":request.submitted.elapsed().as_secs_f64()*1000.}));
        if let Some(label) = answer {
            self.slots[k].picked = Some(Decision {
                plan: request.plan,
                label,
            });
        }
    }
    fn observe(&mut self, o: &mut Outings, life: &LifeSim, net: &Network, hour: f64, time: f64) {
        for (k, s) in self.slots.iter_mut().enumerate() {
            if s.active.is_none() && s.picked.is_none() {
                continue;
            }
            let r = &o.residents[k];
            let Some(c) = life.citizens.get(r.index).filter(|c| r.matches(c)) else {
                s.active = None;
                s.picked = None;
                continue;
            };
            if let Some(d) = &s.picked
                && (!d.plan.waiting(life, net, c, hour, time,
                    life.getting_ready(c,c.active_block+1,time)) || o.on_social_trip(c.id))
            {
                let receipt_day = d.plan.day.saturating_add(o.day_offset);
                s.picked = None;
                o.log(json!({"event":"after_work_cancelled","time":time,"day":receipt_day,
                    "citizen":c.id,"reason":"left_or_changed"}));
            }
            if let Some(a) = &mut s.active {
                if !a.current(c, hour, time) {
                    if !a.settled {
                        o.log(
                            json!({"event":"after_work_unfinished","time":time,"day":a.receipt_day,"citizen":c.id,
                            "purpose":a.purpose.name(),"arrived":a.arrived,"target":a.target}),
                        );
                    }
                    s.active = None;
                } else if let Some(v) = a.milestone(life, c, time) {
                    o.log(v)
                }
            }
        }
    }
}
impl Outings {
    pub(super) fn after_shift(
        &mut self,
        life: &LifeSim,
        net: &Network,
        worker: &WorldMindWorker,
        hour: f64,
        time: f64,
    ) {
        if let Some(mut a) = self.after_work.take() {
            a.process(self, life, net, worker, hour, time);
            self.after_work = Some(a);
        }
    }
    pub(super) fn planned_home(
        &self,
        life: &LifeSim,
        index: usize,
        c: &Citizen,
        hour: f64,
        time: f64,
    ) -> Option<PlaceId> {
        let a = self.after_work.as_ref()?;
        let k = self
            .residents
            .iter()
            .position(|r| r.index == index && r.matches(c))?;
        let chosen = a.slots[k].active.as_ref()?;
        (Arc::ptr_eq(&self.catalog, &life.places)
            && chosen.target == c.home_place
            && chosen.current(c, hour, time))
        .then_some(chosen.target)
    }
}

impl LifeSim {
    /// Optional personal plans ahead of grocery and evening meal blocks.
    /// Reversing the displayed order is a study control with identical places.
    pub fn set_after_work_choices(&mut self, enabled: bool, reverse: bool) -> anyhow::Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .ok_or_else(|| anyhow::anyhow!("missing outing cohort"))?;
        anyhow::ensure!(
            !o.started,
            "configure after-work choices before the first step"
        );
        o.after_work = enabled.then(|| AfterWork::new(o.residents.len(), reverse));
        Ok(())
    }
    /// Compare the two actions independently in a common situation. A tie
    /// leaves the schedule in charge and cannot become a model decision.
    pub fn set_independent_after_work(&mut self, enabled: bool) -> anyhow::Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .ok_or_else(|| anyhow::anyhow!("missing outing cohort"))?;
        anyhow::ensure!(
            !o.started,
            "configure evening rating method before the first step"
        );
        let a = o
            .after_work
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("enable after-work choices first"))?;
        a.independent = enabled;
        Ok(())
    }
    pub fn after_work_pending(&self) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .and_then(|o| o.after_work.as_ref())
            .is_some_and(|a| a.pending.is_some() || a.ballot.is_some())
    }
    pub(super) fn after_work_target(
        &mut self,
        net: &Network,
        index: usize,
        block: usize,
        usual: PlaceId,
        hour: f64,
        time: f64,
    ) -> Option<PlaceId> {
        self.take_after_work(net, index, block, usual, hour, time, None)
    }

    /// Called only by the scheduled café handoff, after its service checks
    /// and before releasing the actual worker's lane and counter mark.
    pub(crate) fn after_cafe_shift_target(
        &mut self, net: &Network, index: usize, venue: VenueId, hour: f64, time: f64,
    ) -> Option<PlaceId> {
        let c = self.citizens.get(index)?;
        let block = c.active_block.checked_add(1)?;
        let next = c.schedule.get(block)?;
        if hour < next.start_hour {
            return None;
        }
        self.take_after_work(net, index, block, next.place_id, hour, time, Some(venue))
    }

    fn take_after_work(
        &mut self, net: &Network, index: usize, block: usize, usual: PlaceId,
        hour: f64, time: f64, venue: Option<VenueId>,
    ) -> Option<PlaceId> {
        let o = self.planner.as_mut()?.outings.as_mut()?;
        let a = o.after_work.as_mut()?;
        let k = o.residents.iter().position(|r| r.index == index)?;
        if a.slots[k].picked.as_ref()?.plan.cafe() != venue {
            return None;
        }
        let decision = a.slots[k].picked.take()?;
        let c = self.citizens.get(index)?;
        let plan = decision.plan;
        let o = self.planner.as_ref()?.outings.as_ref()?;
        let receipt_day = plan.day.saturating_add(o.day_offset);
        let target = plan.selected(decision.label)?;
        if plan.block != block
            || plan.away != usual
            || !o.residents[k].matches(c)
            || !Arc::ptr_eq(&o.catalog, &self.places)
            || o.on_social_trip(c.id)
            || !plan.release(self, net, c, hour, time, venue)
            || !plan.available(self, net, c, hour)
        {
            self.planner
                .as_mut()?
                .outings
                .as_mut()?
                .log(json!({"event":"after_work_cancelled","time":time,"day":receipt_day,
                "citizen":c.id,"reason":"changed_at_departure","purpose":plan.purpose.name()}));
            return None;
        }
        let citizen = c.id;
        let h = self.household(citizen)?;
        let (old_purchases, old_consumed) = (h.purchases, h.consumed);
        if let Some(price) = plan.dinner_quote(target)
            && !self.order_selected_meal(index, target, plan.day, block, Some(price))
        {
            self.planner.as_mut()?.outings.as_mut()?.log(json!({
                "event":"after_work_cancelled","time":time,"day":receipt_day,
                "citizen":citizen,"reason":"order_unavailable","purpose":plan.purpose.name()
            }));
            return None;
        }
        let o = self.planner.as_mut()?.outings.as_mut()?;
        let a = o.after_work.as_mut()?;
        a.slots[k].active = Some(Applied {
            citizen,
            day: plan.day,
            receipt_day,
            block,
            target,
            purpose: plan.purpose,
            schedule: plan.when,
            arrived: false,
            settled: false,
            old_purchases,
            old_consumed,
        });
        o.log(json!({"event":"after_work_applied","citizen":citizen,"day":receipt_day,"time":time,"block":block,
            "purpose":plan.purpose.name(),"source":"model",
            "choice":plan.labels[decision.label],
            "place":target,"ordinary":usual,"changed":target!=usual}));
        Some(target)
    }
}
