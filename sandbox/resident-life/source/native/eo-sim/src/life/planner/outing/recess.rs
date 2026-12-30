//! A completed table meal can open one short decision per resident per day.
//! The worker chooses an intention. Seat ownership and the original work
//! timetable remain authoritative throughout the wait and the departure.
use super::*;
mod recognition;
use anyhow::{Context, Result};
use std::collections::BTreeMap;

const REST_S: f64 = 90.;
const ENGAGE_S: f64 = 6.;
const WAIT_S: f64 = 180.;
const WALL: Duration = Duration::from_secs(12);
const GAZE_WEIGHT: f32 = 0.68;

#[derive(Default)]
pub(super) struct Recess {
    enabled: bool,
    tick: u64,
    receipt_offset: Day,
    last: Option<f64>,
    jobs: BTreeMap<u32, Job>,
    notices: recognition::Notices,
    events: VecDeque<Value>,
}

#[derive(Clone, Copy, PartialEq)]
struct Visit {
    day: Day,
    block: usize,
    schedule: [ScheduleBlock; 3],
    place: u32,
    venue: u32,
    slot: u32,
    object: u64,
}

struct Question {
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
    sent: Instant,
    labels: &'static [&'static str],
}

enum Phase {
    Asking(Question),
    Staying { until: f64, peer: Option<u32> },
    Returning,
    Finished,
}

struct Job {
    visit: Visit,
    session: std::sync::Weak<()>,
    started: f64,
    deadline: f64,
    companion: Option<u32>,
    source: &'static str,
    choice: Option<&'static str>,
    gazed: bool,
    phase: Phase,
}

fn visit(life: &LifeSim, r: &Resident, hour: f64, time: f64) -> Option<Visit> {
    let meal = life.table_meal(r.cid)?;
    if !meal.done || meal.eaten != 3 || meal.hand.is_some() {
        return None;
    }
    seated_visit(life, r, hour, time)
}

fn seated_visit(life: &LifeSim, r: &Resident, hour: f64, time: f64) -> Option<Visit> {
    let c = life.citizens.get(r.index).filter(|c| r.matches(c))?;
    let block = c.active_block;
    let schedule = lunch(c, block)?;
    let day = day(hour, time);
    let place = dining_place(life, c)?;
    let cue = life.table_meal(c.id)?;
    if !(schedule[1].start_hour..schedule[2].start_hour).contains(&hour)
        || !cue.paid
        || !cue.served
        || life.resident_interrupted(c.id)
        || life.cafe_active(c.id)
        || life.is_boarding(c.id)
        || life.dialogue.is_citizen_speaking(c.id, time)
        || c.held_prop != HeldPropKind::None
        || c.last_social.state != SocialState::None
        || life.active_story_directive(c.id).is_some()
        || life.active_crime_directive(c.id).is_some()
        || r.active.map_or(place != schedule[1].place_id, |target| {
            target != (day, block, place)
        })
    {
        return None;
    }
    let CitizenLeg::InVenue {
        venue_id,
        slot_id: Some(slot),
        ..
    } = c.leg
    else {
        return None;
    };
    let claim = life
        .interactions
        .get(crate::interaction::fixture(venue_id, slot))?;
    if claim.action != crate::interaction::Use::Sit
        || claim.occupant != Some(c.id)
        || claim.reserved != Some(c.id)
        || claim.suspended
    {
        return None;
    }
    Some(Visit {
        day,
        block,
        schedule,
        place,
        venue: venue_id,
        slot,
        object: cue.object,
    })
}

fn companion(life: &LifeSim, c: &Citizen, visit: Visit) -> Option<u32> {
    let venue = life.venues.get(visit.venue)?;
    let group = venue.slots.get(visit.slot as usize)?.group;
    // Same table, live seat, clear of hand work. A nearby passerby or a
    // sleeping portal occupant is not a lunch companion.
    venue
        .slots
        .iter()
        .filter(|s| {
            s.kind == SmartSlotKind::CafeSeat
                && s.group == group
                && s.occupant != c.id
                && s.occupant != ID_NONE
        })
        .filter_map(|s| {
            let other = life.citizens.iter().find(|p| p.id == s.occupant)?;
            let claim = life
                .interactions
                .get(crate::interaction::fixture(visit.venue, s.id))?;
            let meters = distance(c.pos, other.pos);
            let seated = matches!(other.leg, CitizenLeg::InVenue {
            venue_id, stage: VenueStage::CafeSeated, slot_id: Some(slot), ..
        } if venue_id == visit.venue && slot == s.id);
            (seated
                && other.materialized
                && other.profile.age_group == AgeGroup::Adult
                && claim.action == crate::interaction::Use::Sit
                && claim.occupant == Some(other.id)
                && !claim.suspended
                && (0.5..=2.5).contains(&meters)
                && other.held_prop == HeldPropKind::None
                && other.last_social.state == SocialState::None
                && !life.meal_in_progress(other.id)
                && !life.resident_interrupted(other.id)
                && !life.cafe_active(other.id)
                && dining_place(life, other) == Some(visit.place))
            .then_some((meters, other.id))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, id)| id)
}

fn clear_gaze(c: &mut Citizen, peer: Option<u32>) {
    if peer == Some(c.last_social.partner_id) && c.last_social.look_at_weight == GAZE_WEIGHT {
        c.last_social.partner_id = ID_NONE;
        c.last_social.look_at_weight = 0.;
        c.last_social.look_at_world = [f64::NAN; 3];
    }
}

impl Recess {
    // The answer lane stops immediately. A decision already in motion may
    // finish its natural return, still subject to all ordinary seat checks.
    pub(super) fn suspend(&mut self, session:&Arc<()>) {
        self.notices.cancel();
        for job in self.jobs.values_mut() {
            if matches!(job.phase,Phase::Asking(_)) { job.phase=Phase::Finished; }
            job.session=Arc::downgrade(session);
        }
    }
    fn log(&mut self, job: &Job, id: u32, time: f64, event: &str, reason: &str, details: Value) {
        if self.events.len() == 128 {
            self.events.pop_front();
        }
        let mut row = json!({
            "event":event, "citizen":id, "day":job.visit.day.saturating_add(self.receipt_offset), "time":time, "tick":self.tick,
            "source":job.source, "choice":job.choice, "reason":reason, "object":job.visit.object,
            "place":job.visit.place, "work":job.visit.schedule[2].place_id,
            "companion":job.companion, "elapsed_s":time - job.started,
        });
        if let Value::Object(extra) = details {
            row.as_object_mut().unwrap().extend(extra);
        }
        self.events.push_back(row);
    }

    fn start(
        &mut self,
        life: &LifeSim,
        net: &Network,
        worker: &WorldMindWorker,
        session: &Arc<()>,
        r: &Resident,
        hour: f64,
        time: f64,
    ) -> Option<Job> {
        let v = visit(life, r, hour, time)?;
        let c = &life.citizens[r.index];
        let drives = life
            .daily_drives(c.id)
            .or_else(|| life.citizen_drives(c.id))?;
        let work = life.places.get(c.work_place)?;
        let room = life.venues.get(v.venue)?;
        if !usable(life, net, c.work_place)
            || work.kind != PlaceKind::Workplace
            || !c.cruise_speed.is_finite()
            || c.cruise_speed <= 0.
        {
            return None;
        }
        let meters = distance(
            [room.entrance_outside[0], room.entrance_outside[2]],
            work.door.pos,
        );
        let left = (v.schedule[2].start_hour - hour) * 3600.;
        // Leave time for standing, clearing the door and a conservative
        // walking estimate. The native router still owns the actual trip.
        let budget = 45. + 1.5 * meters / c.cruise_speed.min(1.4);
        let available = left - budget;
        if !available.is_finite() || available <= 0. {
            return None;
        }
        let peer = companion(life, c, v);
        let labels: &'static [&'static str] = match (available >= REST_S, peer.is_some()) {
            (true, true) => &["work", "rest", "engage"],
            (true, false) => &["work", "rest"],
            (false, true) => &["work", "engage"],
            (false, false) => &["work"],
        };
        let mut job = Job {
            visit: v,
            session: Arc::downgrade(session),
            started: time,
            deadline: time + available,
            companion: peer,
            source: "model",
            choice: None,
            gazed: false,
            phase: Phase::Finished,
        };
        let mut prompt = format!(
            "You have finished lunch. Your energy is {:.0}% and hunger {:.0}%. Work resumes in {:.0} minutes. The office is about {:.0} metres away. Choose work to leave now",
            drives.energy * 100.,
            drives.hunger * 100.,
            left / 60.,
            meters
        );
        if labels.contains(&"rest") {
            prompt.push_str(", rest to sit quietly for 90 seconds before leaving");
        }
        if let Some(peer) = peer {
            prompt.push_str(&format!(", engage to look toward neighbor {peer} seated at your table for a few seconds before leaving"));
        }
        prompt.push_str(". Which would you prefer?");
        let mut details = json!({"offered":labels,"hunger":drives.hunger,"energy":drives.energy,
            "minutes_left":left / 60.,"meters":meters,"latest_departure":job.deadline});
        if labels.len() == 1 {
            job.source = "schedule";
            self.log(&job, c.id, time, "recess_offer", "only_work_fits", details);
            self.choose(&mut job, c.id, time, "work", "only_work_fits", 0.);
            return Some(job);
        }
        let owner = Arc::new(());
        let payload = MindPromptPayload {
            citizen_id: c.id,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "post_lunch".into(),
            system_prompt: String::new(),
            user_prompt: prompt.clone(),
            choices: None,
        };
        let sent = Instant::now();
        let reply = worker.submit_choice(payload, labels, WALL, Arc::downgrade(&owner));
        if let Some(reply) = reply {
            job.phase = Phase::Asking(Question {
                _owner: owner,
                reply: Mutex::new(reply),
                sent,
                labels,
            });
            details["prompt"] = json!(prompt);
            self.log(&job, c.id, time, "recess_offer", "meal_complete", details);
        } else {
            job.source = "fallback";
            self.log(&job, c.id, time, "recess_offer", "worker_busy", details);
            self.choose(&mut job, c.id, time, "work", "worker_busy", 0.);
        }
        Some(job)
    }

    fn choose(
        &mut self,
        job: &mut Job,
        id: u32,
        time: f64,
        choice: &'static str,
        reason: &str,
        ms: f64,
    ) {
        job.choice = Some(choice);
        let (seconds, peer) = match choice {
            "rest" => (REST_S, None),
            "engage" => (ENGAGE_S, job.companion),
            _ => (0., None),
        };
        let until = (time + seconds).min(job.deadline);
        job.phase = if choice == "abstain" {
            Phase::Finished
        } else {
            Phase::Staying { until, peer }
        };
        self.log(
            job,
            id,
            time,
            "recess_reply",
            reason,
            json!({"ms":ms,"until":until}),
        );
    }

    fn poll(&mut self, job: &mut Job, id: u32, time: f64) {
        let Phase::Asking(q) = &mut job.phase else {
            return;
        };
        let elapsed = q.sent.elapsed();
        let answer = if time - job.started >= WAIT_S || time >= job.deadline || elapsed >= WALL {
            ("work", "timeout")
        } else {
            match q
                .reply
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .try_recv()
            {
                Err(TryRecvError::Empty) => return,
                Ok(ChoiceResult::Selected(i)) if i < q.labels.len() => (q.labels[i], "selected"),
                Ok(ChoiceResult::Abstained) => ("abstain", "abstained"),
                _ => ("work", "unavailable"),
            }
        };
        if !matches!(answer.1, "selected" | "abstained") {
            job.source = "fallback";
        }
        self.choose(
            job,
            id,
            time,
            answer.0,
            answer.1,
            elapsed.as_secs_f64() * 1000.,
        );
    }

    fn step_job(
        &mut self,
        life: &mut LifeSim,
        net: &Network,
        r: &mut Resident,
        job: &mut Job,
        hour: f64,
        time: f64,
        session: &Arc<()>,
    ) {
        let id = r.cid;
        if matches!(job.phase, Phase::Finished) {
            return;
        }
        let Some(c) = life.citizens.get(r.index).filter(|c| r.matches(c)) else {
            job.phase = Phase::Finished;
            self.log(
                job,
                id,
                time,
                "recess_cancel",
                "resident_changed",
                Value::Null,
            );
            return;
        };
        let current = job.session.ptr_eq(&Arc::downgrade(session))
            && time >= job.started
            && day(hour, time) == job.visit.day
            && lunch(c, job.visit.block) == Some(job.visit.schedule);
        if matches!(job.phase, Phase::Returning) {
            let at_door = indoor(c) == Some(c.work_place)
                && life
                    .places
                    .get(c.work_place)
                    .is_some_and(|p| distance(c.pos, p.door.pos) <= 0.12);
            let arrived = current && (at_work(life, c) || at_door);
            if arrived || !current || hour >= job.visit.schedule[2].start_hour {
                job.phase = Phase::Finished;
                let (event, reason) = if arrived {
                    ("recess_arrival", "workplace")
                } else {
                    ("recess_cancel", "schedule_resumed")
                };
                self.log(job, id, time, event, reason, Value::Null);
            }
            return;
        }
        if !current
            || visit(life, r, hour, time) != Some(job.visit)
            || !usable(life, net, c.work_place)
        {
            clear_gaze(&mut life.citizens[r.index], job.companion);
            job.phase = Phase::Finished;
            self.log(
                job,
                id,
                time,
                "recess_cancel",
                "seat_or_commitment_changed",
                Value::Null,
            );
            return;
        }
        self.poll(job, id, time);
        let Phase::Staying { until, peer } = job.phase else {
            return;
        };
        if time < until {
            let Some(peer) = peer else { return };
            if companion(life, c, job.visit) == Some(peer) {
                let other = life.citizens.iter().find(|other| other.id == peer).unwrap();
                let eye = crate::cafe_life::partner_eye(
                    other,
                    life.venues.get(job.visit.venue).unwrap().floor_y,
                );
                let social = &mut life.citizens[r.index].last_social;
                if (social.partner_id == ID_NONE && social.look_at_weight <= 0.)
                    || (social.partner_id == peer && social.look_at_weight == GAZE_WEIGHT)
                {
                    social.partner_id = peer;
                    social.look_at_world = eye;
                    social.look_at_weight = GAZE_WEIGHT;
                    if !job.gazed {
                        self.log(
                            job,
                            id,
                            time,
                            "recess_engage",
                            "gaze",
                            json!({"target":eye}),
                        );
                        job.gazed = true;
                    }
                    return;
                }
            }
        }
        clear_gaze(&mut life.citizens[r.index], job.companion);
        let work = job.visit.schedule[2].place_id;
        let target = life.places.get(work).unwrap().door.pos;
        r.active = None;
        life.begin_trip_to(net, r.index, work, PlaceKind::Workplace, target);
        job.phase = Phase::Returning;
        self.log(job, id, time, "recess_depart", "rise", Value::Null);
    }
}

impl LifeSim {
    pub fn set_recess(&mut self, enabled: bool) -> Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .context("no outing roster")?;
        if !enabled {
            for r in &o.residents {
                if let Some(job) = o.recess.jobs.get(&r.cid)
                    && let Some(c) = self.citizens.get_mut(r.index).filter(|c| r.matches(c))
                {
                    clear_gaze(c, job.companion);
                }
            }
            for job in o.recess.jobs.values_mut() {
                job.phase = Phase::Finished;
            }
            o.recess.notices.clear(&mut self.citizens);
        }
        o.recess.enabled = enabled;
        Ok(())
    }

    pub fn take_recess_events(&mut self) -> Vec<Value> {
        self.planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .map(|o| o.recess.events.drain(..).collect())
            .unwrap_or_default()
    }

    pub fn recess_pending(&self) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .is_some_and(|o| {
                o.recess.notices.pending() || o.recess
                    .jobs
                    .values()
                    .any(|job| matches!(job.phase, Phase::Asking(_)))
            })
    }

    pub fn recess_returning(&self, id: u32) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .and_then(|o| o.recess.jobs.get(&id))
            .is_some_and(|job| matches!(job.phase, Phase::Returning))
    }

    pub(crate) fn step_recess(&mut self, net: &Network, hour: f64, time: f64, dt: f64) {
        if !time.is_finite()
            || !hour.is_finite()
            || !dt.is_finite()
            || dt <= 0.
            || !self
                .planner
                .as_ref()
                .and_then(|p| p.outings.as_ref())
                .is_some_and(|o| o.recess.enabled)
        {
            return;
        }
        let mut planner = self.planner.take().unwrap();
        let o = planner.outings.as_mut().unwrap();
        let recess = &mut o.recess;
        recess.receipt_offset = o.day_offset;
        let today = day(hour, time);
        let stale = recess.last.is_some_and(|t| time < t) || !Arc::ptr_eq(&o.catalog, &self.places);
        recess.last = Some(time);
        recess.tick = recess.tick.saturating_add(1);
        let mut notices = std::mem::take(&mut recess.notices);
        if !o.accepting || !o.history || stale {
            notices.clear(&mut self.citizens);
        } else {
            notices.step(self, o, &planner.worker, hour, time);
        }
        let recess = &mut o.recess;
        recess.notices = notices;
        for r in &mut o.residents {
            let mut job = recess.jobs.remove(&r.cid);
            if stale && let Some(job) = &mut job {
                if let Some(c) = self.citizens.get_mut(r.index).filter(|c| r.matches(c)) {
                    clear_gaze(c, job.companion);
                }
                job.phase = Phase::Finished;
            }
            if o.accepting && !stale && job.as_ref().is_none_or(|j| j.visit.day < today) {
                job = recess.start(self, net, &planner.worker, &o.session, r, hour, time);
            }
            if let Some(mut job) = job {
                recess.step_job(self, net, r, &mut job, hour, time, &o.session);
                recess.jobs.insert(r.cid, job);
            }
        }
        self.planner = Some(planner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    const TIME: f64 = 45000.;

    pub(super) fn seated(balance: u32) -> (LifeSim, Network, u32) {
        let (mut net, mut life, venue, _) = crate::cafe::tests::town_seed(9., 5);
        net.walk_map = None;
        life.enable_cafe_life = true;
        let id = life.citizens[0].id;
        let room = life.venues.get_mut(venue).unwrap();
        room.counter = None;
        let seat = room
            .slots
            .iter_mut()
            .find(|s| s.kind == SmartSlotKind::CafeSeat)
            .unwrap();
        seat.occupant = id;
        seat.heading = std::f64::consts::FRAC_PI_2;
        let slot = seat.id;
        let pos = seat.pos;
        let floor = room.floor_y;
        let c = &mut life.citizens[0];
        c.profile.age_group = AgeGroup::Adult;
        c.materialized = true;
        c.speed = 0.;
        c.pos = [pos[0], pos[2]];
        c.y = floor;
        c.yaw = seat.heading;
        c.held_prop = HeldPropKind::None;
        c.work_place = 41;
        c.active_block = 1;
        let block = |start_hour, place_id, place_kind| ScheduleBlock {
            start_hour,
            place_id,
            place_kind,
            is_cashier_shift: false,
            is_dog_walk: false,
        };
        c.schedule = vec![
            block(8., 41, PlaceKind::Workplace),
            block(12., 0, PlaceKind::Cafe),
            block(13., 41, PlaceKind::Workplace),
        ];
        c.leg = CitizenLeg::InVenue {
            venue_id: venue,
            place_id: 0,
            stage: VenueStage::CafeSeated,
            slot_id: Some(slot),
            nav_idx: 1,
            nav_path: vec![pos],
            dwell_s: 900.,
            shelves_left: 0,
            checkout_lane: None,
        };
        life.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        life.set_invitation_residents(&[id]).unwrap();
        life.set_daily_residents(&[id]).unwrap();
        life.set_cafe_balance(id, balance);
        life.register_table_meal(
            venue,
            slot,
            [pos[0] + 0.57, floor + 0.788, pos[2] + 0.12],
            400,
        )
        .unwrap();
        life.interactions
            .sync_venue(life.venues.get(venue).unwrap());
        // A daily meal includes real chew and rest intervals. Wait for
        // completion or a failed sale, bounded by seven minutes.
        for i in 0..4200 {
            life.update_table_meals(f64::from(i) / 10., 0.1);
            if life.table_meal(id).is_some_and(|meal| meal.done || meal.unavailable) {
                break;
            }
        }
        (life, net, id)
    }

    fn pending(life: &mut LifeSim, id: u32) -> mpsc::Sender<ChoiceResult> {
        life.set_recess(true).unwrap();
        let o = life.outing_memory().unwrap();
        let visit = visit(life, &o.residents[0], 12.5, TIME).unwrap();
        let (tx, rx) = mpsc::channel();
        let job = Job {
            visit,
            session: Arc::downgrade(&o.session),
            started: TIME,
            deadline: TIME + 900.,
            companion: None,
            source: "model",
            choice: None,
            gazed: false,
            phase: Phase::Asking(Question {
                _owner: Arc::new(()),
                reply: Mutex::new(rx),
                sent: Instant::now(),
                labels: &["work", "rest"],
            }),
        };
        life.planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .recess
            .jobs
            .insert(id, job);
        tx
    }

    #[test]
    fn planner_pause_revokes_unanswered_break_before_reactivation() {
        let (mut life, net, id) = seated(500);
        let tx=pending(&mut life,id);
        assert!(life.recess_pending());
        life.planner_limits(0,10.);
        assert!(!life.recess_pending());
        assert!(tx.send(ChoiceResult::Selected(0)).is_err());
        life.planner_limits(1,10.);
        life.step_recess(&net,12.5,TIME+1.,0.1);
        assert!(!life.recess_pending() && !life.recess_returning(id));
        assert!(life.table_meal(id).unwrap().done);
    }

    #[test]
    fn disabled_and_unpaid_seats_do_not_trigger_a_request() {
        let (mut life, net, id) = seated(500);
        assert!(life.table_meal(id).unwrap().done);
        life.step_recess(&net, 12.5, TIME, 0.1);
        assert!(!life.recess_pending() && life.take_recess_events().is_empty());
        let (mut life, net, id) = seated(399);
        assert!(life.table_meal(id).unwrap().unavailable);
        life.set_recess(true).unwrap();
        life.step_recess(&net, 12.5, TIME, 0.1);
        assert!(!life.recess_pending() && life.take_recess_events().is_empty());
        assert_eq!(life.resident_balance_cents(id), Some(399));
    }

    #[test]
    fn rest_keeps_the_claim_then_starts_exactly_one_native_rise() {
        let (mut life, net, id) = seated(800);
        let tx = pending(&mut life, id);
        tx.send(ChoiceResult::Selected(1)).unwrap();
        life.step_recess(&net, 12.5, TIME, 0.1);
        assert!(life.table_meal(id).unwrap().done);
        assert!(!life.recess_pending() && !life.recess_returning(id));
        life.step_recess(&net, 12.51, TIME + 36., 0.1);
        assert!(life.table_meal(id).unwrap().done);
        life.step_recess(&net, 12.525, TIME + REST_S, 0.1);
        assert!(life.recess_returning(id));
        assert!(matches!(
            life.citizens[0].leg,
            CitizenLeg::InVenue {
                stage: VenueStage::CafeStandUp,
                slot_id: Some(_),
                ..
            }
        ));
        assert_eq!(life.after_exit[&id].0, 41);
        life.step_recess(&net, 12.526, TIME + 94., 0.1);
        let events = life.take_recess_events();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["choice"], "rest");
        assert_eq!(events[1]["event"], "recess_depart");
        assert_eq!(life.resident_balance_cents(id), Some(400));
    }

    #[test]
    fn gaze_requires_a_live_companion_and_does_not_make_the_other_person_reply() {
        let (mut life, net, id) = seated(800);
        let mut other = life.citizens[0].clone();
        other.id = life.citizens[1].id;
        other.walker_id = life.citizens[1].walker_id;
        let CitizenLeg::InVenue {
            venue_id,
            slot_id: Some(slot),
            ..
        } = other.leg
        else {
            unreachable!()
        };
        let room = life.venues.get_mut(venue_id).unwrap();
        let group = room.slots[slot as usize].group;
        let seat = room
            .slots
            .iter_mut()
            .find(|s| s.id != slot && s.kind == SmartSlotKind::CafeSeat)
            .unwrap();
        seat.occupant = other.id;
        seat.group = group;
        other.pos[0] += 1.;
        seat.pos = [other.pos[0], other.y, other.pos[1]];
        let CitizenLeg::InVenue {
            slot_id, nav_path, ..
        } = &mut other.leg
        else {
            unreachable!()
        };
        *slot_id = Some(seat.id);
        *nav_path = vec![seat.pos];
        let peer = other.id;
        life.citizens[1] = other;
        life.interactions
            .sync_venue(life.venues.get(venue_id).unwrap());
        let tx = pending(&mut life, id);
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        let job = o.recess.jobs.get_mut(&id).unwrap();
        job.companion = Some(peer);
        let Phase::Asking(q) = &mut job.phase else {
            unreachable!()
        };
        q.labels = &["work", "rest", "engage"];
        tx.send(ChoiceResult::Selected(2)).unwrap();
        life.step_recess(&net, 12.5, TIME, 0.1);
        assert_eq!(life.citizens[0].last_social.partner_id, peer);
        assert_eq!(life.citizens[1].last_social.partner_id, ID_NONE);
        assert!(life.recent_dialogue_events().is_empty());
        life.step_recess(&net, 12.5, TIME + 1., 0.1);
        assert_eq!(life.take_recess_events().len(), 2);
        life.citizens[1].materialized = false;
        life.step_recess(&net, 12.5, TIME + 2., 0.1);
        assert_eq!(life.citizens[0].last_social.partner_id, ID_NONE);
        assert!(life.recess_returning(id));
    }

    #[test]
    fn losing_a_seat_and_exceeding_a_deadline_invalidate_buffered_choices() {
        let (mut life, net, id) = seated(800);
        let tx = pending(&mut life, id);
        tx.send(ChoiceResult::Selected(0)).unwrap();
        let CitizenLeg::InVenue {
            venue_id,
            slot_id: Some(slot),
            ..
        } = life.citizens[0].leg
        else {
            unreachable!()
        };
        life.venues.get_mut(venue_id).unwrap().slots[slot as usize].occupant = ID_NONE;
        life.step_recess(&net, 12.5, TIME, 0.1);
        assert!(!life.recess_pending() && !life.after_exit.contains_key(&id));
        assert_eq!(life.take_recess_events()[0]["event"], "recess_cancel");

        let (mut life, net, id) = seated(800);
        let tx = pending(&mut life, id);
        tx.send(ChoiceResult::Selected(1)).unwrap();
        life.step_recess(&net, 12.55, TIME + WAIT_S, 0.1);
        let events = life.take_recess_events();
        assert_eq!(events[0]["source"], "fallback");
        assert_eq!(events[0]["reason"], "timeout");
        assert!(life.recess_returning(id));
    }
}
