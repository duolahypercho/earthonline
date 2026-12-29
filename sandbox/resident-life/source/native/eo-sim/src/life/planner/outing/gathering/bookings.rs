//! A future arrangement is durable before either resident starts travelling.
//! Restore attendance only by an ordinary native trip in the current world.
//! Offers, drafts, pending voices, seat claims and walks never cross a load.
use super::*;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use visit::reservation::Recheck;

const SETTLE_FOR_S: u32 = 120;

#[derive(Clone, Copy)]
struct Retry {
    first: u32,
    checked: u32,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct Plans {
    day: Day,
    contacted: Vec<CitizenId>,
    agreed: Vec<visit::Reservation>,
    // Waiting is local to this restart, not a future appointment or a
    // timer to replay. Each booking still has its original hard deadline.
    #[serde(skip)]
    retry: Option<Retry>,
}

impl Plans {
    pub(super) fn demands(&self) -> impl Iterator<Item = capacity::Demand> + Clone + '_ {
        self.agreed.iter().map(visit::Reservation::demand)
    }

    pub(in crate::life::planner::outing) fn validate(
        &self,
        life: &LifeSim,
        ids: &[u32],
        day: Day,
        hour: f64,
    ) -> Result<()> {
        ensure!(
            self.day == day
                && !self.contacted.is_empty()
                && self.contacted.len() <= ids.len()
                && self.agreed.len() <= ids.len() / 2,
            "invalid contact calendar"
        );
        for (i, &cid) in self.contacted.iter().enumerate() {
            ensure!(
                ids.contains(&cid) && !self.contacted[..i].contains(&cid),
                "unknown or duplicate social contact"
            );
        }
        let mut assigned = Vec::new();
        for (index, p) in self.agreed.iter().enumerate() {
            p.validate(life, ids, day, hour)?;
            ensure!(capacity::fits(life, p.demand(), self.demands().take(index)),
                "overlapping social bookings exceed lounge capacity");
            ensure!(
                self.agreed[0].destination() == p.destination(),
                "different venues in the same lounge calendar"
            );
            for &cid in p.members() {
                ensure!(
                    self.contacted.contains(&cid) && !assigned.contains(&cid),
                    "two plans for one participant"
                );
                assigned.push(cid);
            }
        }
        Ok(())
    }
}
impl Gathering {
    pub(in crate::life::planner::outing) fn save_plans(
        &self,
        durable: bool,
    ) -> Result<Option<Plans>> {
        ensure!(
            self.queue.is_empty() && self.discussing.is_none(),
            "finish open discussions before saving"
        );
        if !durable {
            ensure!(
                !self.unfinished(),
                "finish active social visits before saving"
            );
            return Ok(None);
        }
        if let Some(p) = &self.to_recheck && p.retry.is_none() {
            ensure!(
                self.calendar.is_empty() && self.contact.is_empty(),
                "overlapping social calendars"
            );
            return Ok(Some(p.clone()));
        }
        if self.contact.is_empty() && self.calendar.is_empty() {
            return Ok(None);
        }
        let day = self
            .date
            .ok_or_else(|| anyhow::anyhow!("missing social day"))?;
        let mut agreed = self
            .calendar
            .iter()
            .map(|m| visit::Reservation::capture(m, day))
            .collect::<Result<Vec<_>>>()?;
        // A different party may already have cleared the checks. Save
        // both once, retaining contacts discovered since the first tick.
        if let Some(p) = &self.to_recheck {
            ensure!(p.day == day, "overlapping social days");
            agreed.extend_from_slice(&p.agreed);
        }
        Ok(Some(Plans {
            day,
            contacted: self.contact.clone(),
            agreed,
            retry: None,
        }))
    }

    pub(in crate::life::planner::outing) fn stage_plans(&mut self, p: Option<Plans>) {
        self.to_recheck = p;
    }
}

impl Outings {
    pub(super) fn resume_plans(
        &mut self,
        life: &LifeSim,
        net: &Network,
        hour: f64,
        time: f64,
        today: Day,
        destination: Option<PlaceId>,
    ) {
        let Some(mut p) = self.gathering.to_recheck.take() else {
            return;
        };
        if p.day == today && p.retry.is_none() {
            self.gathering.date = Some(today);
            self.gathering.contact = p.contacted.clone();
        }
        let now = (hour.rem_euclid(24.) * 3600.).floor() as u32;
        if p.day == today && p.retry.is_some_and(|r| r.checked == now)
            && p.agreed.first().is_some_and(|b| destination == Some(b.destination()))
        {
            self.gathering.to_recheck = Some(p);
            return;
        }
        let first = p.retry.map_or(now, |r| r.first);
        for booking in std::mem::take(&mut p.agreed) {
            let ids = booking.members();
            let (start, end) = booking.window();
            let (resumed, reason) = if booking.day() != today {
                (false, "different_day")
            } else if Some(booking.destination()) != destination {
                (false, "lounge_unavailable")
            } else if now < first || now > first + SETTLE_FOR_S {
                (false, "settling_timeout")
            } else if !capacity::fits(life, booking.demand(), self.gathering.reserved().chain(p.demands())) {
                (false, "lounge_capacity")
            } else {
                match booking.rebuild(life, net, &self.residents, booking.destination(), today, now) {
                    Recheck::Ready(m) => {
                        self.gathering.calendar.push(m);
                        (true, "confirmed_against_current_world")
                    }
                    Recheck::Pending if now < first + SETTLE_FOR_S => {
                        if p.retry.is_none() {
                            self.log(json!({"event":"social_booking_pending","time":time,"day":today,
                                "citizen":ids[0],"members":ids,
                                "recheck_by":(first + SETTLE_FOR_S).min(booking.first_departure())}));
                        }
                        p.agreed.push(booking);
                        continue;
                    }
                    Recheck::Pending => (false, "settling_timeout"),
                    Recheck::Expired => (false, "timing_or_route_changed"),
                }
            };
            self.log(json!({"event":if resumed{"social_booking_resumed"}else{"social_booking_expired"},
               "time":time,"day":today,"original_day":booking.day(),"citizen":ids[0],
               "members":ids,"place":booking.destination(),"start":start,"end":end,"reason":reason}));
        }
        if !p.agreed.is_empty() {
            p.retry = Some(Retry { first, checked: now });
            self.gathering.to_recheck = Some(p);
        }
    }
}
