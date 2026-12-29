//! A short home break is a revocable intention. The worker cannot acquire a
//! phone, change a held prop, start a call, spend money or alter a timetable.
use super::*;
use crate::interaction::{Use, fixture};
use crate::life::household;

const MIN_FREE_S: f64 = 300.;
const CLEARANCE_S: f64 = 60.;
const PHONE_S: f64 = 45.;
const REST_S: f64 = 90.;
const WALL: Duration = Duration::from_secs(8);
const WAIT_S: f64 = 90.;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LeisureAction {
    Phone,
    Rest,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct LeisureIntent {
    pub citizen: u32,
    pub start_s: f64,
    pub until_s: f64,
    pub action: LeisureAction,
    pub phone_object: Option<u64>,
}

#[derive(Clone, Copy, PartialEq)]
struct Window {
    day: Day,
    index: usize,
    id: u32,
    walker: u32,
    household: u32,
    home: PlaceId,
    slot: (VenueId, SlotId),
    block: usize,
    current: ScheduleBlock,
    next: Option<ScheduleBlock>,
    departure: Option<u32>,
    end_s: f64,
    phone: Option<u64>,
}

impl Window {
    fn observe(
        o: &Outings,
        life: &LifeSim,
        index: usize,
        hour: f64,
        time: f64,
        holding: bool,
    ) -> Option<Self> {
        let r = o.residents.get(index)?;
        let c = life.citizens.get(r.index)?;
        let id = c.id;
        let local = hour.rem_euclid(24.);
        let rest = c.rest_hours();
        if !o.accepting
            || !life.enable_cafe_life
            || !Arc::ptr_eq(&o.catalog, &life.places)
            || !time.is_finite()
            || !local.is_finite()
            || local < 16.
            || rest.includes(local)
            || !r.matches(c)
            || c.profile.age_group != AgeGroup::Adult
            || !household::at_home(life, c)
            || life.household(id)?.carrying
            || life.kitchen_action(id).is_some()
            || life.meal_in_progress(id)
            || life.cafe_active(id)
            || life.after_exit.contains_key(&id)
            || life.pending_exit(id).is_some()
            || o.on_social_trip(id)
            || c.last_social.state != SocialState::None
            || c.last_social.partner_id != ID_NONE
            || life.dialogue.is_citizen_speaking(id, time)
            || life.dialogue.exchange_partner(id).is_some()
            || life.behavior.cue_for(id, [0., 0.]).reaction != NpcReactionKind::None
        {
            return None;
        }
        let phone = life.personal_phone(id);
        if c.held_prop != HeldPropKind::None
            && !(holding && c.held_prop == HeldPropKind::Phone && phone.is_some())
        {
            return None;
        }
        let slot = household::station(
            life,
            c,
            c.home_place,
            VenueKind::House,
            SmartSlotKind::HomeBed,
        )?;
        let claim = life.interactions.get(fixture(slot.0, slot.1))?;
        if claim.action != Use::Rest
            || claim.suspended
            || claim.reserved != Some(id)
            || claim.occupant != Some(id)
            || claim.venue != slot.0
        {
            return None;
        }
        let block = c.active_block;
        let current = *c.schedule.get(block)?;
        if current.is_dog_walk
            || current.is_cashier_shift
            || crate::life::active_schedule_block(&c.schedule, local) != block
        {
            return None;
        }
        let next = c.schedule.get(block + 1).copied();
        let departure = o.leisure_departure(id);
        let bedtime = if rest.bedtime < local {
            24.
        } else {
            rest.bedtime
        };
        let end_s = (bedtime * 3600.)
            .min(next.map_or(86400., |b| b.start_hour * 3600.))
            .min(departure.map_or(86400., f64::from));
        if !end_s.is_finite() || end_s <= local * 3600. {
            return None;
        }
        Some(Self {
            day: day(hour, time),
            index,
            id,
            walker: c.walker_id,
            household: c.profile.household_id,
            home: c.home_place,
            slot,
            block,
            current,
            next,
            departure,
            end_s,
            phone,
        })
    }

    fn free(self, hour: f64) -> f64 {
        self.end_s - hour.rem_euclid(24.) * 3600.
    }

    fn valid(self, o: &Outings, life: &LifeSim, hour: f64, time: f64, holding: bool) -> bool {
        Self::observe(o, life, self.index, hour, time, holding) == Some(self)
    }

    fn labels(self) -> &'static [&'static str] {
        if self.phone.is_some() {
            &["phone", "rest", "pass"]
        } else {
            &["rest", "pass"]
        }
    }

    fn intent(self, label: &str, now: f64) -> Option<LeisureIntent> {
        let (action, seconds, phone_object) = match label {
            "phone" => (LeisureAction::Phone, PHONE_S, Some(self.phone?)),
            "rest" => (LeisureAction::Rest, REST_S, None),
            _ => return None,
        };
        Some(LeisureIntent {
            citizen: self.id,
            start_s: now,
            until_s: now + seconds,
            action,
            phone_object,
        })
    }
}

struct Request {
    window: Window,
    start: f64,
    sent: Instant,
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
}

struct Active {
    window: Window,
    intent: LeisureIntent,
    taken: bool,
}

#[derive(Default)]
pub(super) struct Leisure {
    enabled: bool,
    seen: Vec<Option<(Day, usize)>>,
    cursor: usize,
    next_scan: f64,
    clock: (f64, f64),
    pending: Option<Request>,
    active: Vec<Active>,
}

impl Leisure {
    fn cancel(&mut self, o: &mut Outings, id: u32, time: f64, reason: &'static str) -> bool {
        if self.pending.as_ref().is_some_and(|r| r.window.id == id) {
            self.pending = None;
            o.log(json!({"event":"leisure_cancelled","time":time,"citizen":id,"stage":"pending","reason":reason}));
            return true;
        }
        let Some(i) = self.active.iter().position(|a| a.intent.citizen == id) else {
            return false;
        };
        let a = self.active.swap_remove(i);
        o.log(
            json!({"event":"leisure_cancelled","time":time,"citizen":id,"stage":"intent",
                     "reason":reason,"taken":a.taken,"intent":a.intent}),
        );
        true
    }

    fn observe(&mut self, o: &mut Outings, life: &LifeSim, hour: f64, time: f64) {
        let mut i = 0;
        while i < self.active.len() {
            let a = &self.active[i];
            let id = a.intent.citizen;
            let holding = a.taken && a.intent.action == LeisureAction::Phone;
            if time < a.intent.start_s
                || !a.window.valid(o, life, hour, time, holding)
                || a.window.free(hour) < CLEARANCE_S
            {
                self.cancel(o, id, time, "interrupted_or_changed");
            } else if time >= a.intent.until_s {
                let a = self.active.swap_remove(i);
                o.log(json!({"event":"leisure_expired","time":time,"citizen":id,
                             "intent":a.intent,"taken":a.taken}));
            } else {
                i += 1;
            }
        }
    }

    fn poll(&mut self, o: &mut Outings, life: &LifeSim, hour: f64, time: f64) {
        let Some(mut request) = self.pending.take() else {
            return;
        };
        let w = request.window;
        if !w.valid(o, life, hour, time, false)
            || time < request.start
            || w.free(hour) < REST_S + CLEARANCE_S
        {
            o.log(json!({"event":"leisure_cancelled","time":time,"citizen":w.id,"stage":"pending","reason":"interrupted_or_changed"}));
            return;
        }
        let (status, choice) = if time - request.start >= WAIT_S || request.sent.elapsed() >= WALL {
            ("expired", None)
        } else {
            match request
                .reply
                .get_mut()
                .unwrap_or_else(|p| p.into_inner())
                .try_recv()
            {
                Err(TryRecvError::Empty) => {
                    self.pending = Some(request);
                    return;
                }
                Ok(ChoiceResult::Selected(i)) if i < w.labels().len() => {
                    ("selected", Some(w.labels()[i]))
                }
                Ok(ChoiceResult::Abstained) => ("abstained", None),
                Ok(ChoiceResult::Late) => ("late", None),
                _ => ("failed", None),
            }
        };
        let intent = choice.and_then(|label| w.intent(label, time));
        o.log(json!({"event":"leisure_reply","time":time,"citizen":w.id,"status":status,
                     "choice":choice,"intent":intent,"elapsed_ms":request.sent.elapsed().as_secs_f64()*1000.}));
        if let Some(intent) = intent {
            self.active.push(Active {
                window: w,
                intent,
                taken: false,
            });
        }
    }

    fn step(
        &mut self,
        o: &mut Outings,
        life: &LifeSim,
        worker: &WorldMindWorker,
        hour: f64,
        time: f64,
    ) {
        self.clock = (hour, time);
        self.observe(o, life, hour, time);
        if self.pending.is_some() {
            self.poll(o, life, hour, time);
            return;
        }
        if !o.accepting
            || !time.is_finite()
            || time < self.next_scan
            || self.seen.is_empty()
            || o.has_lunch_request()
        {
            return;
        }
        self.next_scan = time + 2.;
        let index = self.cursor % self.seen.len();
        self.cursor = (index + 1) % self.seen.len();
        let Some(w) = Window::observe(o, life, index, hour, time, false) else {
            return;
        };
        let key = (w.day, w.block);
        if self.seen[index] == Some(key)
            || w.free(hour) < MIN_FREE_S
            || self.active.iter().any(|a| a.intent.citizen == w.id)
        {
            return;
        }
        let Some(drives) = life.daily_drives(w.id) else {
            return;
        };
        if ![drives.energy, drives.hunger, drives.stress]
            .iter()
            .all(|v| (0. ..=1.).contains(v))
        {
            return;
        }
        let phone = if w.phone.is_some() {
            " You can choose phone to check your own phone for 45 seconds."
        } else {
            ""
        };
        let prompt = format!(
            "You are awake at home. You have about {:.0} free minutes. Energy {:.0}%, hunger {:.0}%, stress {:.0}%.{phone} Choose rest for 90 seconds of quiet rest, or pass to keep your time free. You can abstain.",
            w.free(hour) / 60.,
            drives.energy * 100.,
            drives.hunger * 100.,
            drives.stress * 100.
        );
        let payload = MindPromptPayload {
            citizen_id: w.id,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "home_leisure".into(),
            system_prompt: String::new(),
            user_prompt: prompt.clone(),
            choices: None,
        };
        self.seen[index] = Some(key);
        let owner = Arc::new(());
        let Some(reply) = worker.submit_choice(payload, w.labels(), WALL, Arc::downgrade(&owner))
        else {
            o.log(json!({"event":"leisure_unavailable","citizen":w.id,"time":time,"reason":"worker_busy"}));
            return;
        };
        self.pending = Some(Request {
            window: w,
            start: time,
            sent: Instant::now(),
            _owner: owner,
            reply: Mutex::new(reply),
        });
        o.log(
            json!({"event":"leisure_offer","time":time,"citizen":w.id,"day":w.day.saturating_add(o.day_offset),"block":w.block,
                     "home":w.home,"slot":w.slot,"free_s":w.free(hour),"departure":w.departure,
                     "phone_object":w.phone,"energy":drives.energy,"hunger":drives.hunger,
                     "stress":drives.stress,"offered":w.labels(),"prompt":prompt}),
        );
    }
}

impl Outings {
    /// Keep this after primary decisions and before any early return from
    /// the lunch planner. Neither pending nor applied activities are saved.
    pub(super) fn step_leisure(
        &mut self,
        life: &LifeSim,
        worker: &WorldMindWorker,
        hour: f64,
        time: f64,
    ) {
        if !self.leisure.enabled {
            return;
        }
        self.started = true;
        let mut leisure = std::mem::take(&mut self.leisure);
        leisure.step(self, life, worker, hour, time);
        self.leisure = leisure;
    }

    pub(super) fn suspend_leisure(&mut self, time: f64) {
        let mut leisure = std::mem::take(&mut self.leisure);
        if let Some(id) = leisure.pending.as_ref().map(|r| r.window.id) {
            leisure.cancel(self, id, time, "paused");
        }
        while let Some(id) = leisure.active.last().map(|a| a.intent.citizen) {
            leisure.cancel(self, id, time, "paused");
        }
        self.leisure = leisure;
    }
}

impl LifeSim {
    pub fn enable_home_leisure(&mut self) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .context("missing outing roster")?;
        ensure!(
            !o.started && !o.residents.is_empty(),
            "enable leisure before stepping residents"
        );
        o.leisure.enabled = true;
        o.leisure.seen.resize(o.residents.len(), None);
        Ok(())
    }

    pub fn home_leisure_pending(&self) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .is_some_and(|o| o.leisure.pending.is_some())
    }

    /// Inspect the current revocable intent. A reply alone is never a
    /// receipt for retrieving, reading or returning an object.
    pub fn home_leisure(&self, id: u32) -> Option<LeisureIntent> {
        let o = self.planner.as_ref()?.outings.as_ref()?;
        let active = o.leisure.active.iter().find(|a| a.intent.citizen == id)?;
        let (hour, tick) = o.leisure.clock;
        let now = self.last_time.max(tick);
        let intent = active.intent;
        if !(intent.start_s..intent.until_s).contains(&now) {
            return None;
        }
        let local = self.resident_hour(hour + (now - tick) / 3600., now);
        let holding = active.taken && intent.action == LeisureAction::Phone;
        active
            .window
            .valid(o, self, local, now, holding)
            .then_some(intent)
    }

    /// One handoff per action. The caller must still satisfy all interaction
    /// checks, and end the action if the intent goes away.
    pub fn take_home_leisure(&mut self, id: u32) -> Option<LeisureIntent> {
        let intent = self.home_leisure(id)?;
        let o = self.planner.as_mut()?.outings.as_mut()?;
        let active = o
            .leisure
            .active
            .iter_mut()
            .find(|a| a.intent.citizen == id && !a.taken)?;
        active.taken = true;
        o.log(json!({"event":"leisure_taken","time":self.last_time.max(o.leisure.clock.1),"citizen":id,"intent":intent}));
        Some(intent)
    }

    pub fn abort_home_leisure(&mut self, id: u32) -> bool {
        let Some(o) = self.planner.as_mut().and_then(|p| p.outings.as_mut()) else {
            return false;
        };
        let mut leisure = std::mem::take(&mut o.leisure);
        let now = self.last_time.max(leisure.clock.1);
        let cancelled = leisure.cancel(o, id, now, "action_unavailable");
        o.leisure = leisure;
        cancelled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::planner::outing::after_work::tests::fixture;
    use std::sync::mpsc;

    const START: f64 = 18. * 3600.;

    fn study(phone: bool) -> LifeSim {
        let (mut life, _) = fixture(true);
        let c = &life.citizens[0];
        let id = c.id;
        let CitizenLeg::InVenue { venue_id, .. } = c.leg else {
            unreachable!()
        };
        life.interactions
            .sync_venue(life.venues.get(venue_id).unwrap());
        if phone {
            let object = life.register_personal_phone(id).unwrap();
            assert_eq!(life.personal_phone(id), Some(object));
        }
        life.enable_home_leisure().unwrap();
        life.planner.as_mut().unwrap().worker.hold_jobs();
        life
    }

    fn tick(life: &mut LifeSim, time: f64) {
        let mut planner = life.planner.take().unwrap();
        planner
            .outings
            .as_mut()
            .unwrap()
            .step_leisure(life, &planner.worker, time / 3600., time);
        life.planner = Some(planner);
    }

    fn answer(life: &mut LifeSim, reply: ChoiceResult) -> std::sync::Weak<()> {
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        let request = o.leisure.pending.as_mut().unwrap();
        let (tx, rx) = mpsc::sync_channel(1);
        tx.send(reply).unwrap();
        request.reply = Mutex::new(rx);
        Arc::downgrade(&request._owner)
    }

    #[test]
    fn home_leisure_intents_are_private_bounded_and_consumed_once() {
        for phone in [false, true] {
            let mut life = study(phone);
            let id = life.citizens[0].id;
            tick(&mut life, START);
            assert!(life.home_leisure_pending());
            assert!(life.home_leisure(id).is_none());
            let offer = life.take_outing_events().pop().unwrap();
            assert_eq!(offer["event"], "leisure_offer");
            assert_eq!(offer["prompt"].as_str().unwrap().contains("phone"), phone);
            let owner = answer(&mut life, ChoiceResult::Selected(0));
            tick(&mut life, START + 1.);
            assert!(!life.home_leisure_pending() && owner.upgrade().is_none());
            let intent = life.take_home_leisure(id).unwrap();
            assert_eq!(life.home_leisure(id), Some(intent));
            assert!(life.take_home_leisure(id).is_none());
            assert_eq!(intent.citizen, id);
            assert_eq!(
                intent.action,
                if phone {
                    LeisureAction::Phone
                } else {
                    LeisureAction::Rest
                }
            );
            assert_eq!(intent.phone_object, life.personal_phone(id));
            assert_eq!(
                intent.until_s - intent.start_s,
                if phone { PHONE_S } else { REST_S }
            );
            assert_eq!(life.citizens[0].held_prop, HeldPropKind::None);
            tick(&mut life, intent.until_s);
            tick(&mut life, intent.until_s + 10.);
            assert!(life.home_leisure(id).is_none() && !life.home_leisure_pending());
        }
    }

    #[test]
    fn home_leisure_rejects_pass_invalid_choice_and_late_reply() {
        for reply in [
            ChoiceResult::Abstained,
            ChoiceResult::Selected(1),
            ChoiceResult::Selected(2),
            ChoiceResult::Late,
        ] {
            let mut life = study(false);
            let id = life.citizens[0].id;
            tick(&mut life, START);
            answer(&mut life, reply);
            tick(&mut life, START + 1.);
            assert!(life.take_home_leisure(id).is_none());
            assert!(!life.home_leisure_pending());
        }
        let mut life = study(true);
        tick(&mut life, START);
        answer(&mut life, ChoiceResult::Selected(0));
        tick(&mut life, START + WAIT_S);
        assert!(life.home_leisure(life.citizens[0].id).is_none());
    }

    #[test]
    fn home_leisure_requires_awake_station_and_a_real_gap() {
        for time in [7. * 3600., 19. * 3600. - MIN_FREE_S + 1.] {
            let mut life = study(false);
            tick(&mut life, time);
            assert!(!life.home_leisure_pending());
        }
        let mut life = study(false);
        life.citizens[0].active_block = 3;
        life.citizens[0].schedule[0].start_hour = 7.;
        let bedtime = life.citizens[0].rest_hours().bedtime;
        assert!(bedtime > 21.);
        tick(&mut life, (bedtime + 0.1) * 3600.);
        assert!(!life.home_leisure_pending());
        let mut life = study(false);
        life.citizens[0].materialized = false;
        tick(&mut life, START);
        assert!(!life.home_leisure_pending());
    }

    #[test]
    fn home_leisure_revokes_stale_or_interrupted_requests_and_handoffs() {
        for change in ["lost_slot", "task", "occupied_hand", "pause", "abort"] {
            for active in [false, true] {
                let mut life = study(true);
                let id = life.citizens[0].id;
                tick(&mut life, START);
                let owner = answer(&mut life, ChoiceResult::Selected(0));
                if active {
                    tick(&mut life, START + 1.);
                    assert!(life.take_home_leisure(id).is_some());
                }
                match change {
                    "lost_slot" => life.interactions.interrupt(id),
                    "task" => life.citizens[0].schedule[2].start_hour = 18.5,
                    "occupied_hand" => life.citizens[0].held_prop = HeldPropKind::GroceryBag,
                    "pause" => life
                        .planner
                        .as_mut()
                        .unwrap()
                        .outings
                        .as_mut()
                        .unwrap()
                        .suspend_leisure(START + 2.),
                    _ => assert!(life.abort_home_leisure(id)),
                }
                assert!(life.home_leisure(id).is_none(), "{change}");
                tick(&mut life, START + 2.);
                assert!(
                    owner.upgrade().is_none() && !life.home_leisure_pending(),
                    "{change}"
                );
                assert!(!life.abort_home_leisure(id));
            }
        }
    }

    #[test]
    fn home_leisure_does_not_offer_a_foreign_or_already_held_object() {
        let mut life = study(true);
        let id = life.citizens[0].id;
        life.citizens[0].held_prop = HeldPropKind::Phone;
        tick(&mut life, START);
        assert!(!life.home_leisure_pending());
        life.citizens[0].held_prop = HeldPropKind::None;
        tick(&mut life, START + 2.);
        answer(&mut life, ChoiceResult::Selected(0));
        tick(&mut life, START + 3.);
        life.citizens[0].held_prop = HeldPropKind::Phone;
        assert!(life.take_home_leisure(id).is_none());
        tick(&mut life, START + 4.);
        assert!(life.home_leisure(id).is_none());
    }
}
