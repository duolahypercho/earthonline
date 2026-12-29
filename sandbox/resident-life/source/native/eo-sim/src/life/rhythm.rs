//! Flexible time in a discretionary evening. The authored shifts remain
//! intact. This module can hold a departure at home for a few minutes or
//! request a trip home after a served dinner, never place the resident.
use super::*;
use serde_json::{Value, json};

#[derive(Default)]
pub(super) struct Evenings {
    people: Vec<Guest>,
    notes: std::collections::VecDeque<Value>,
}

struct Guest {
    id: CitizenId,
    walker: u32,
    home: PlaceId,
    getting_ready: Option<(usize, f64)>,
    resting: Option<(usize, PlaceId, f64)>,
}
impl Guest {
    fn matches(&self, c: &Citizen) -> bool {
        self.id == c.id && self.walker == c.walker_id && self.home == c.home_place
    }
}

impl Evenings {
    fn record(&mut self, v: Value) {
        if self.notes.len() >= 128 {
            self.notes.pop_front();
        }
        self.notes.push_back(v);
    }
    pub(super) fn active(&self) -> bool {
        !self.people.is_empty()
    }
}

// A punctual or hungry resident is ready sooner. More demanding walks use
// the same preparation window, and leave less of it to spend at home.
fn ready_s(punctuality: f32, hunger: f32, energy: f32, walk: f64) -> f64 {
    let spare = 35.
        + 155. * (1. - f64::from(punctuality))
        + 110. * (1. - f64::from(hunger))
        + 40. * (1. - f64::from(energy));
    (spare - walk.min(180.) * 0.65).clamp(0., 330.)
}

fn linger_s(leisure: f32, energy: f32, pressure: f32) -> f64 {
    (45. + 195. * f64::from(leisure) + 110. * f64::from(energy) - 100. * f64::from(pressure))
        .clamp(30., 360.)
}

fn dinner(c: &Citizen, at: usize) -> Option<(ScheduleBlock, ScheduleBlock)> {
    let b = *c.schedule.get(at)?;
    let n = *c.schedule.get(at + 1)?;
    (matches!(b.place_kind, PlaceKind::Restaurant | PlaceKind::Cafe)
        && (16. ..22.).contains(&b.start_hour)
        && b.start_hour < n.start_hour
        && !b.is_cashier_shift
        && !b.is_dog_walk
        && !n.is_cashier_shift
        && !n.is_dog_walk
        && n.place_kind == PlaceKind::Home
        && n.place_id == c.home_place)
        .then_some((b, n))
}

impl LifeSim {
    pub fn set_flexible_evenings(&mut self, roster: &[CitizenId]) -> anyhow::Result<()> {
        anyhow::ensure!(
            roster.len() <= 16,
            "evening cohort exceeds observation capacity"
        );
        let mut next = Evenings::default();
        for &id in roster {
            let Some(c) = self.citizens.iter().find(|c| c.id == id) else {
                anyhow::bail!("unknown supper guest")
            };
            anyhow::ensure!(
                !next.people.iter().any(|p| p.id == id),
                "duplicate supper guest"
            );
            next.people.push(Guest {
                id,
                walker: c.walker_id,
                home: c.home_place,
                getting_ready: None,
                resting: None,
            });
        }
        self.evenings = next;
        Ok(())
    }
    pub fn take_evening_events(&mut self) -> impl Iterator<Item = Value> + '_ {
        self.evenings.notes.drain(..)
    }
    pub(in crate::life) fn flexible_evening(&self, c: &Citizen) -> bool {
        self.evenings.people.iter().any(|g| g.matches(c))
    }
    pub(in crate::life) fn getting_ready(&self, c: &Citizen, block: usize, time: f64) -> bool {
        self.evenings
            .people
            .iter()
            .any(|g| g.matches(c) && g.getting_ready.is_some_and(|(b, t)| b == block && time < t))
    }
    pub(super) fn prepare_evening(
        &mut self,
        index: usize,
        block: usize,
        hour: f64,
        time: f64,
    ) -> bool {
        let c = &self.citizens[index];
        let Some((b, n)) = dinner(c, block) else {
            return false;
        };
        if !c.materialized
            || block != c.active_block + 1
            || !(b.start_hour..n.start_hour).contains(&hour)
            || !matches!(c.leg,CitizenLeg::InVenue{place_id,stage:VenueStage::HomeRest,..}
                if place_id==c.home_place)
            || self.resident_interrupted(c.id)
            || self.household(c.id).is_some_and(|h| h.carrying)
            || self.gathering_trip(c.id)
        {
            return false;
        }
        let Some(k) = self.evenings.people.iter().position(|p| p.matches(c)) else {
            return false;
        };
        if let Some((at, until)) = self.evenings.people[k].getting_ready
            && at == block
            && (until - time).abs() <= 360.
        {
            if time < until {
                return true;
            }
            self.evenings.people[k].getting_ready = None;
            return false;
        }
        let (Some(from), Some(to)) = (self.places.get(c.home_place), self.places.get(b.place_id))
        else {
            return false;
        };
        let walk = (from.door.pos[0] - to.door.pos[0]).hypot(from.door.pos[1] - to.door.pos[1])
            / c.cruise_speed.max(0.5);
        let Some(d) = self
            .daily_drives(c.id)
            .or_else(|| self.citizen_drives(c.id))
        else {
            return false;
        };
        let delay = ready_s(c.personality.punctuality, d.hunger, d.energy, walk);
        let left = delay - (hour - b.start_hour) * 3600.;
        if !left.is_finite()
            || left <= 0.
            || left + walk * 2. + 600. >= (n.start_hour - hour) * 3600.
            || !walk.is_finite()
            || !to.is_open(hour + (left + walk) / 3600.)
        {
            return false;
        }
        self.evenings.people[k].getting_ready = Some((block, time + left));
        self.evenings.record(json!({"event":"supper_ready_at","time":time,"citizen":c.id,
            "planned_hour":b.start_hour,"seconds":left,"ready_at":time+left,
            "hunger":d.hunger,"energy":d.energy,"punctuality":c.personality.punctuality,"walk_floor_s":walk}));
        true
    }
    pub(super) fn rest_after_supper(&mut self, net: &Network, hour: f64, time: f64) {
        if !self.evenings.active() || !(16. ..24.).contains(&hour) {
            return;
        }
        // Continue to use the authored day for all work, school and care trips.
        for k in 0..self.evenings.people.len() {
            let g = &self.evenings.people[k];
            let Some(i) = self.citizens.iter().position(|c| g.matches(c)) else {
                continue;
            };
            let c = &self.citizens[i];
            let Some((b, n)) = dinner(c, c.active_block) else {
                continue;
            };
            let CitizenLeg::InVenue {
                place_id,
                stage: VenueStage::CafeSeated,
                ..
            } = c.leg
            else {
                self.evenings.people[k].resting = None;
                continue;
            };
            if place_id == c.home_place
                || !c.materialized
                || !(b.start_hour..n.start_hour).contains(&hour)
                || self.resident_interrupted(c.id)
                || self.gathering_trip(c.id)
                || self.dialogue.exchange_partner(c.id).is_some()
                || self.after_exit.contains_key(&c.id)
                || self.household(c.id).is_some_and(|h| h.carrying)
            {
                continue;
            }
            let Some(cue) = self.table_meal(c.id) else {
                continue;
            };
            if !cue.served
                || !cue.paid
                || cue.home
                || !cue.done
                || cue.held
                || cue.unavailable
                || cue.mouthfuls == 0
                || cue.mouthfuls != cue.total_mouthfuls
                || cue.eaten != 3
            {
                continue;
            }
            let Some((_, _, until)) = g
                .resting
                .filter(|(at, p, _)| *at == c.active_block && *p == place_id)
            else {
                let Some(d) = self
                    .daily_drives(c.id)
                    .or_else(|| self.citizen_drives(c.id))
                else {
                    continue;
                };
                let rest = linger_s(c.personality.patience, d.energy, d.schedule_pressure);
                self.evenings.people[k].resting = Some((c.active_block, place_id, time + rest));
                self.evenings
                    .record(json!({"event":"supper_rest","time":time,"citizen":c.id,
                    "place":place_id,"seconds":rest,"mouthfuls":cue.mouthfuls,"energy":d.energy,
                    "pressure":d.schedule_pressure,"patience":c.personality.patience}));
                continue;
            };
            if time < until {
                continue;
            }
            let Some(home) = self.places.get(c.home_place) else {
                continue;
            };
            let (id, target, pos) = (c.id, c.home_place, home.door.pos);
            self.evenings.people[k].resting = None;
            self.evenings
                .record(json!({"event":"supper_return_request","time":time,
                "citizen":id,"from":place_id,"destination":target,"scheduled_hour":n.start_hour}));
            self.begin_trip_to(net, i, target, PlaceKind::Home, pos);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hunger_and_the_long_walk_shorten_preparation() {
        let ordinary = ready_s(0.55, 0.2, 0.7, 40.);
        assert!(ready_s(0.55, 0.8, 0.7, 40.) < ordinary);
        assert!(ready_s(0.55, 0.2, 0.7, 145.) < ordinary);
        assert!(ready_s(0.9, 0.2, 0.7, 40.) < ordinary);
        assert!(ready_s(0., 0., 0., 0.) <= 330.);
        assert!(ready_s(1., 1., 1., 3600.) >= 0.);
    }
    #[test]
    fn impatience_and_a_tight_schedule_shorten_the_dinner_break() {
        assert!(linger_s(0.1, 0.8, 0.) < linger_s(0.9, 0.8, 0.));
        assert!(linger_s(0.4, 0.4, 0.9) < linger_s(0.4, 0.4, 0.));
        assert!(linger_s(0., 0., 1.) >= 30.);
    }
}
