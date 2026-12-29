//! The clock observed by the planner, independent of whether anyone ate,
//! spoke or left home. A checkpoint taken before the first restored step
//! preserves the source clock exactly. Reading a file never advances it.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct Anchor {
    pub(super) day: Day,
    #[serde(deserialize_with = "crate::life::saved_number::scalar")]
    pub(super) hour: f64,
}

impl Anchor {
    fn valid(self) -> bool {
        (-1..=i64::from(u32::MAX)).contains(&self.day) && (0. ..24.).contains(&self.hour)
    }

    /// A local clock can start at any hour. Keep the same date on an exact
    /// or later same-day restart, cross midnight once when the hour wraps,
    /// and preserve a later absolute simulation day when one was supplied.
    fn rebase(self, live: Day, hour: f64) -> Day {
        let wrapped = hour + 1e-9 < self.hour;
        self.day
            .saturating_add(Day::from(wrapped))
            .saturating_sub(live)
            .max(0)
    }
}

impl Outings {
    pub(in crate::life::planner::outing) fn observe_calendar(&mut self, hour: f64, time: f64) {
        if !hour.is_finite() || !time.is_finite() {
            return;
        }
        let local = hour.rem_euclid(24.);
        let live = day(hour, time);
        if !self.started {
            if let Some(saved) = self.resident_calendar {
                self.day_offset = saved.rebase(live, local);
            } else if let Some(last) = self.resume_after.take() {
                // Older snapshots only contain dated experiences. Their
                // original next-day policy is the only available evidence.
                self.day_offset = last.saturating_add(1).saturating_sub(live).max(0);
            }
        }
        self.resident_calendar = Some(Anchor {
            day: live.saturating_add(self.day_offset),
            hour: local,
        });
    }
}

impl LifeSim {
    /// Schedule dispatch precedes planner.step. Resolve the same first-step
    /// date without consuming a staged anchor or any pending booking.
    pub(in crate::life) fn resident_date(&self, hour: f64, time: f64) -> Day {
        let live = day(hour, time);
        let Some(o) = self.planner.as_ref().and_then(|p| p.outings.as_ref()) else {
            return live;
        };
        if !o.started {
            if let Some(a) = o.resident_calendar {
                return live.saturating_add(a.rebase(live, hour.rem_euclid(24.)));
            }
            if let Some(last) = o.resume_after {
                return live.max(last.saturating_add(1));
            }
        }
        live.saturating_add(o.day_offset)
    }
}

impl Snapshot {
    pub(super) fn check_calendar(&self) -> Result<()> {
        if let Some(state) = &self.continuity {
            state.check_settled_date(self.resident_calendar)?;
        }
        let Some(anchor) = self.resident_calendar else {
            return Ok(());
        };
        ensure!(
            self.continuity.is_some() && anchor.valid(),
            "invalid resident calendar"
        );
        ensure!(
            self.residents.iter().all(|r| {
                r.visits.iter().all(|v| v.day <= anchor.day)
                    && r.suppers.iter().all(|d| d.day <= anchor.day)
            }) && self.socials.iter().all(|s| s.day <= anchor.day)
                && self.closures.iter().all(|s| s.day <= anchor.day)
                && self.meals.iter().all(|m| m.day <= anchor.day),
            "resident calendar precedes recorded activity"
        );
        Ok(())
    }
}
