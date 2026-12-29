//! A closed restaurant can interrupt a real lunch walk. The normal
//! pedestrian controller owns the feet, entry, service and return leg.
use super::*;
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

mod attention;
mod memory;
mod survey;
pub(super) use memory::{Record, employee, first, recall, recollect, validate};
#[cfg(test)]
pub(super) use memory::observation;
use survey::{Decision, Survey};

const SIGN_M: f64 = 3.;
const STOP_SPEED: f64 = 0.05;
const HOLD_S: f64 = 90.;

#[derive(Default)]
pub(super) struct Closures {
    enabled: bool,
    trips: BTreeMap<usize, Trip>,
    pub(super) records: Vec<Record>,
}

enum Phase {
    Approach,
    Brake,
    Survey(Survey),
    Decision(Decision),
    Confirm(Survey, survey::OptionRow),
    Interrupted,
    Alternate(PlaceId),
    Return,
}

enum Replan {
    Return(&'static str),
    Alternate(survey::OptionRow),
}

struct Trip {
    id: CitizenId,
    walker: u32,
    household: u32,
    day: Day,
    block: usize,
    schedule: [ScheduleBlock; 3],
    target: PlaceId,
    phase: Phase,
    notice: Option<f64>,
    observed_at: f64,
    turn_from: Option<P2>,
}

/// Returning to the scheduled activity requires a real address of the
/// appropriate kind. A student's generated work ID is unrelated to class.
fn return_block(life: &LifeSim, c: &Citizen, block: usize) -> Option<ScheduleBlock> {
    let [_, _, back] = lunch(c, block)?;
    let place = life.places.get(back.place_id)?;
    (place.id == back.place_id && place.kind == back.place_kind
        && place.door.pos.iter().all(|v| v.is_finite())).then_some(back)
}

impl Closures {
    /// Observe the scheduled lunch or its validated replacement. The
    /// walker must still physically approach the exact same doorway.
    pub(super) fn book(
        &mut self,
        index: usize,
        c: &Citizen,
        day: Day,
        block: usize,
        target: PlaceId,
    ) {
        if !self.enabled {
            return;
        }
        let Some(schedule) = lunch(c, block) else {
            return;
        };
        self.trips.insert(
            index,
            Trip {
                id: c.id,
                walker: c.walker_id,
                household: c.profile.household_id,
                day,
                block,
                schedule,
                target,
                phase: Phase::Approach,
                notice: None,
                observed_at: 0.,
                turn_from: None,
            },
        );
    }
}

/// The world service switch is independent of the model and of a resident's
/// knowledge. It only applies to actual public dining rooms.
fn restaurant(life: &LifeSim, place: PlaceId) -> bool {
    let Some(p) = life.places.get(place) else {
        return false;
    };
    matches!(p.kind, PlaceKind::Restaurant | PlaceKind::Cafe)
        && life
            .venues
            .by_building(&p.building_id)
            .and_then(|id| life.venues.get(id))
            .is_some_and(|v| {
                v.building_id == p.building_id
                    && v.kind == VenueKind::Cafe
                    && (v.counter.is_none() || life.has_table_service(v.id))
                    && v.slots.iter().any(|s| s.kind == SmartSlotKind::CafeSeat)
            })
}

fn closed(life: &LifeSim, place: PlaceId, hour: f64) -> bool {
    restaurant(life, place)
        && (life.lunch_closed(place) || life.places.get(place).is_some_and(|p| !p.is_open(hour))
            || life.fitted_cafe(place).is_some_and(|v| {
                life.has_table_service(v.id) && !life.table_service_staffed(v.id, hour)
            }))
}

fn free(life: &LifeSim, c: &Citizen) -> bool {
    c.materialized
        && c.profile.age_group == AgeGroup::Adult
        && c.held_prop == HeldPropKind::None
        && !life.is_boarding(c.id)
        && !life.resident_interrupted(c.id)
        && !life.after_exit.contains_key(&c.id)
        && life.kitchen_action(c.id).is_none()
        && !life.lunch_pickup_active(c.id)
        && life.lunch_food(c.id).is_none()
        && !life.carrying_groceries(c)
        && !life.cafe_active(c.id)
}

fn walking(c: &Citizen, place: PlaceId) -> bool {
    matches!(c.leg, CitizenLeg::Walking { purpose:WalkPurpose::ToPlace(id),
        crossing_leg:None,kerb_wait:None,.. } if id==place)
}

impl LifeSim {
    pub fn set_lunch_disruptions(&mut self, enabled: bool) -> Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .context("missing lunch roster")?;
        ensure!(
            !o.started && o.lunch_enabled,
            "configure recovery before the first step"
        );
        o.closed_lunch.enabled = enabled;
        Ok(())
    }

    pub fn set_lunch_closed(&mut self, place: PlaceId, closed: bool) -> Result<()> {
        ensure!(restaurant(self, place), "not a public table-service venue");
        if closed {
            self.lunch_service.insert(place);
        } else {
            self.lunch_service.remove(&place);
        }
        Ok(())
    }

    pub(crate) fn lunch_closed(&self, place: PlaceId) -> bool {
        self.lunch_service.contains(&place)
    }

    pub fn lunch_recovery_pending(&self) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .is_some_and(|o| {
                o.closed_lunch.trips.values().any(|trip| {
                    matches!(
                        trip.phase,
                        Phase::Brake | Phase::Survey(_) | Phase::Decision(_) | Phase::Confirm(..)
                    )
                })
            })
    }

    pub(in crate::life) fn hold_closed_lunch(&self, index: usize) -> bool {
        let Some(c) = self.citizens.get(index) else {
            return false;
        };
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .and_then(|o| o.closed_lunch.trips.get(&index))
            .is_some_and(|trip| {
                trip.matches(c)
                    && free(self, c)
                    && matches!(
                        trip.phase,
                        Phase::Brake
                            | Phase::Survey(_)
                            | Phase::Decision(_)
                            | Phase::Confirm(..)
                            | Phase::Interrupted
                    )
            })
    }

    /// Last gate for every approach, including ordinary scheduled visitors.
    /// An already paid meal or a carried object is never cancelled here.
    pub(in crate::life) fn closed_lunch_entry(
        &mut self,
        net: &Network,
        index: usize,
        place: PlaceId,
        hour: f64,
        time: f64,
    ) -> bool {
        if !closed(self, place, hour) || self.cafe_employee_entry(index, place, hour) {
            return false;
        }
        let Some(c) = self.citizens.get(index) else {
            return true;
        };
        if !free(self, c) || self.hold_closed_lunch(index) {
            return true;
        }
        let dest = if lunch(c, c.active_block).is_some() {
            let Some(back) = return_block(self, c, c.active_block) else { return true };
            back.place_id
        } else {
            c.home_place
        };
        let Some(p) = self.places.get(dest) else {
            return true;
        };
        let (kind, pos) = (p.kind, p.door.pos);
        if let Some(o) = self.planner.as_mut().and_then(|p| p.outings.as_mut()) {
            if let Some(r) = o
                .residents
                .iter_mut()
                .find(|r| r.index == index && r.matches(c))
            {
                r.active = None;
            }
            if let Some(t) = o.closed_lunch.trips.get_mut(&index) {
                t.phase = Phase::Return;
            }
            o.log(
                json!({"event":"lunch_entry_closed","citizen":c.id,"place":place,
                "day":day(hour,time).saturating_add(o.day_offset),"time":time,"return_to":dest}),
            );
        }
        self.abandon_table_order(index);
        self.begin_trip_to(net, index, dest, kind, pos);
        true
    }
}

impl Trip {
    fn matches(&self, c: &Citizen) -> bool {
        self.id == c.id
            && self.walker == c.walker_id
            && self.household == c.profile.household_id
            && lunch(c, self.block) == Some(self.schedule)
    }

    fn record<'a>(&self, rows: &'a mut [Record], date: Day) -> Option<&'a mut Record> {
        rows.iter_mut()
            .rev()
            .find(|r| r.day == date && r.id == self.id)
    }

    fn advance(
        &mut self,
        life: &LifeSim,
        net: &Network,
        worker: &WorldMindWorker,
        c: &Citizen,
        o: &mut Outings,
        records: &mut Vec<Record>,
        hour: f64,
        time: f64,
    ) -> Option<Replan> {
        let date = self.day.saturating_add(o.day_offset);
        let [_, meal, back] = self.schedule;
        let destination = back.place_id;
        if self.notice.is_none() {
            if !(meal.start_hour..back.start_hour).contains(&hour) {
                return None;
            }
            if !walking(c, self.target) || !free(life, c) {
                return None;
            }
            let p = life.places.get(self.target)?;
            let map = net.walk_map.as_ref()?;
            if distance(c.pos, p.door.pos) > SIGN_M
                || !map.clear(c.pos, p.door.pos)
                || !map.street_support(c.pos)
                || !map.sidewalk.as_ref()?.as_ref()(c.pos)
                || !closed(life, self.target, hour)
            {
                return None;
            }
            if records.iter().any(|r| r.id == self.id && r.day >= date) {
                self.phase = Phase::Return;
                return Some(Replan::Return("repeat_notice"));
            }
            let entry = Record::new(life, c, self.target, date, hour)?;
            records.retain(|r| r.id != self.id || date.saturating_sub(r.day) < VISIT_LIMIT as Day);
            records.push(entry);
            self.notice = Some(time);
            self.phase = Phase::Brake;
            o.log(
                json!({"event":"lunch_closed","citizen":self.id,"walker":self.walker,
                "day":date,"time":time,"place":self.target,"at":c.pos,"door":p.door.pos}),
            );
            return None;
        }
        if let Phase::Alternate(place) = self.phase {
            if dining_place(life, c) == Some(place)
                && let Some(row) = self.record(records, date)
                && row.arrive(place)
            {
                o.log(json!({"event":"lunch_recovery_arrived","citizen":self.id,
                    "day":date,"time":time,"place":place,"closed":self.target}));
            }
            return None;
        }
        if matches!(self.phase, Phase::Return) || !walking(c, self.target) {
            return None;
        }
        if !free(life, c) {
            // Interruption cancels the request immediately. Wait until the
            // resident is free before issuing the ordinary return trip.
            self.phase = Phase::Interrupted;
            return None;
        }
        if matches!(self.phase, Phase::Interrupted)
            || !o.accepting
            || time - self.notice.unwrap() >= HOLD_S
            || !(meal.start_hour..back.start_hour).contains(&hour)
        {
            return Some(Replan::Return("interrupted_or_expired"));
        }
        match &mut self.phase {
            Phase::Brake => {
                if c.speed.abs() > STOP_SPEED {
                    return None;
                }
                o.log(json!({"event":"lunch_recovery_braked","citizen":self.id,
                    "day":date,"time":time,"place":self.target,"speed":c.speed,"at":c.pos}));
                let Some(survey) = Survey::new(life, net, c, self.target, None) else {
                    return Some(Replan::Return("survey_unavailable"));
                };
                self.phase = Phase::Survey(survey);
            }
            Phase::Survey(survey) => {
                let std::task::Poll::Ready(rows) =
                    survey.advance(life, net, c, hour, back.start_hour)
                else {
                    return None;
                };
                let Phase::Survey(survey) = std::mem::replace(&mut self.phase, Phase::Return)
                else {
                    unreachable!()
                };
                let history = if o.history { records.as_slice() } else { &[] };
                let Some((decision, event)) = Decision::ask(
                    survey,
                    rows,
                    worker,
                    life,
                    c,
                    self.target,
                    date,
                    back.start_hour,
                    hour,
                    time,
                    history,
                ) else {
                    return Some(Replan::Return("no_offer"));
                };
                o.log(event);
                self.phase = Phase::Decision(decision);
            }
            Phase::Decision(decision) => {
                let std::task::Poll::Ready(reply) =
                    decision.poll(life, net, c, hour, back.start_hour)
                else {
                    return None;
                };
                let model = reply.choice.is_some() || reply.status=="abstain";
                let returning = matches!(reply.choice, Some("work" | "class"));
                let place = reply.row.map(|r|r.id).or_else(|| returning.then_some(destination));
                o.log(json!({"event":"lunch_recovery_reply","citizen":self.id,
                    "day":date,"time":time,"closed":self.target,"choice":reply.choice,
                    "status":reply.status,"elapsed_ms":reply.elapsed_ms,"place":place,
                    "source":if model {"model"} else {"policy"}}));
                let Some(row) = reply.row else {
                    let reason = match reply.choice {
                        Some("work") => "chose_work",
                        Some("class") => "chose_class",
                        _ => reply.status,
                    };
                    return Some(Replan::Return(reason));
                };
                let Some(check) = Survey::new(life, net, c, self.target, Some(row.id)) else {
                    return Some(Replan::Return("route_missing"));
                };
                self.phase = Phase::Confirm(check, row);
            }
            Phase::Confirm(survey, choice) => {
                let std::task::Poll::Ready(rows) =
                    survey.advance(life, net, c, hour, back.start_hour)
                else {
                    return None;
                };
                let choice = *choice;
                if rows.as_slice() != [choice] {
                    return Some(Replan::Return("no_longer_available"));
                }
                return Some(Replan::Alternate(choice));
            }
            _ => {}
        }
        None
    }
}

impl LifeSim {
    pub(in crate::life) fn step_closed_lunch(&mut self, net: &Network, hour: f64, time: f64) {
        if !self
            .planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .is_some_and(|o| !o.closed_lunch.trips.is_empty())
        {
            return;
        }
        let mut planner = self.planner.take().unwrap();
        let o = planner.outings.as_mut().unwrap();
        let mut state = std::mem::take(&mut o.closed_lunch);
        state.trips.retain(|&index,trip| {
            let Some(c)=self.citizens.get(index) else {return false};
            if !trip.matches(c) || !Arc::ptr_eq(&o.catalog,&self.places)
                || !hour.is_finite() || !time.is_finite() || day(hour,time)!=trip.day {
                return false;
            }
            trip.observed_at = time;
            let dated=trip.day.saturating_add(o.day_offset);
            let Some(back) = return_block(self, c, trip.block) else { return false };
            if c.active_block != trip.block && c.active_block != trip.block + 1 {
                return false;
            }
            let returned = match back.place_kind {
                PlaceKind::School => at_class(self, c),
                PlaceKind::Workplace => at_work(self, c),
                _ => false,
            };
            if trip.notice.is_some() && c.materialized && returned {
                if let Some(row)=trip.record(&mut state.records,dated) && row.return_to_work() {
                    o.log(json!({"event":"lunch_recovery_returned","citizen":trip.id,"day":dated,
                        "time":time,"place":back.place_id,"closed":trip.target}));
                }
                return false;
            }
            if c.active_block!=trip.block {
                return trip.notice.is_some() && c.active_block==trip.block+1;
            }
            let prior_notice = trip.notice;
            let replan = trip.advance(self,net,&planner.worker,c,o,&mut state.records,hour,time);
            if (prior_notice.is_none() && trip.notice.is_some()) || replan.is_some() {
                self.abandon_table_order(index);
            }
            if let Some(replan) = replan {
                let (dest, reason) = match replan {
                    Replan::Return(reason) => (back.place_id, reason),
                    Replan::Alternate(choice) => {
                        // The renewed survey must agree with the original price.
                        // Do not publish a redirect until the staffed order exists.
                        if !self.order_selected_meal(index, choice.id, trip.day, trip.block, Some(choice.price)) {
                            (back.place_id, "order_unavailable")
                        } else if trip.record(&mut state.records, dated)
                            .is_some_and(|r| r.redirect(self, choice.id))
                        {
                            (choice.id, "chose_meal")
                        } else {
                            self.abandon_table_order(index);
                            (back.place_id, "no_longer_available")
                        }
                    }
                };
                let c = &self.citizens[index];
                let Some(p)=self.places.get(dest) else {return false};
                let (kind,pos)=(p.kind,p.door.pos);
                let returning=dest==back.place_id;
                trip.turn_from = (trip.notice.is_some() && c.speed.abs() <= STOP_SPEED)
                    .then_some(c.pos);
                trip.phase=if returning {Phase::Return} else {Phase::Alternate(dest)};
                if let Some(r)=o.residents.iter_mut().find(|r|r.index==index && r.matches(c)) {
                    r.active=(!returning).then_some((trip.day,trip.block,dest));
                }
                o.log(json!({"event":"lunch_recovery_depart","citizen":trip.id,"day":dated,
                    "time":time,"closed":trip.target,"place":dest,"returning":returning,"at":c.pos,
                    "reason":reason,"source":if matches!(reason,"chose_meal"|"chose_work"|"chose_class") {"model"} else {"policy"}}));
                self.begin_trip_to(net,index,dest,kind,pos);
            }
            true
        });
        o.closed_lunch = state;
        self.planner = Some(planner);
    }
}

#[cfg(test)]
mod tests;
