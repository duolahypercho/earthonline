//! Daily energy and hunger for a bounded, explicitly enrolled cohort.
//! This path owns those two drives only. A seat, a shop or a scheduled
//! meal does not supply calories. Only actual portions reduce hunger.
use super::{CitizenDrives, ID_NONE, PLAYER_ACTOR_ID, PlaceKind};
use crate::life::{Citizen, CitizenLeg, LifeSim, VenueStage};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, HashSet};

const LIMIT: usize = 16;

#[derive(Clone, Copy, Debug)]
pub(super) struct Resident {
    index: usize,
    walker: u32,
    household: u32,
    home: u32,
    work: u32,
    last: Option<f64>,
    energy_remainder: f64,
    hunger_remainder: f64,
}

impl Resident {
    fn new(index: usize, c: &Citizen) -> Self {
        Self {
            index,
            walker: c.walker_id,
            household: c.profile.household_id,
            home: c.home_place,
            work: c.work_place,
            last: None,
            energy_remainder: 0.,
            hunger_remainder: 0.,
        }
    }

    fn matches(self, c: &Citizen) -> bool {
        self.walker == c.walker_id
            && self.household == c.profile.household_id
            && self.home == c.home_place
            && self.work == c.work_place
    }

    fn lookup(self, life: &LifeSim, id: u32) -> Option<usize> {
        let matches = |c: &Citizen| c.id == id && self.matches(c);
        if life.citizens.get(self.index).is_some_and(matches) {
            Some(self.index)
        } else {
            life.citizens.iter().position(matches)
        }
    }

    fn advance(&mut self, drives: &mut CitizenDrives, rates: (f64, f64), time: f64, dt: f64) {
        // A skipped interval is not evidence of any activity. A new clock
        // starts with the supplied step, without charging the elapsed gap.
        let elapsed = match self.last.replace(time) {
            Some(last) if time >= last => dt.min(time - last),
            _ => dt,
        };
        let hours = elapsed / 3600.;
        integrate(
            &mut drives.energy,
            &mut self.energy_remainder,
            rates.0 * hours,
        );
        integrate(
            &mut drives.hunger,
            &mut self.hunger_remainder,
            rates.1 * hours,
        );
    }

    pub(super) fn consume(&mut self, drives: &mut CitizenDrives, amount: f32) {
        integrate(
            &mut drives.hunger,
            &mut self.hunger_remainder,
            -f64::from(amount),
        );
    }
}

fn integrate(value: &mut f32, remainder: &mut f64, change: f64) {
    // Carry only the rounding error of the bounded value. At saturation
    // there is no debt to pay before a subsequent bite or rest can count.
    let next = (f64::from(*value) + *remainder + change).clamp(0., 1.);
    *value = next as f32;
    *remainder = next - f64::from(*value);
}

/// Normalized units per simulation hour. Use the current leg and actual
/// destination, even when a macro arrival retains an older cached kind.
fn rates(life: &LifeSim, c: &Citizen, hour: f64) -> (f64, f64) {
    let h = hour.rem_euclid(24.);
    let hunger = if (11.5..13.5).contains(&h) || (18.0..20.5).contains(&h) {
        0.125
    } else {
        0.085
    };
    let place = match c.leg {
        CitizenLeg::InsidePortal {
            place_id,
            macro_dest: None,
            ..
        }
        | CitizenLeg::InVenue { place_id, .. } => Some(place_id),
        _ => None,
    };
    let kind = place.and_then(|id| life.places.get(id)).map(|p| p.kind);
    let shift = c
        .schedule
        .get(c.active_block)
        .is_some_and(|block| block.is_cashier_shift && place == Some(block.place_id));
    if life.is_boarding(c.id) {
        return (-0.025, hunger);
    }
    if place == Some(c.home_place) && kind == Some(PlaceKind::Home) {
        let asleep = if life.household(c.id).is_some() {
            life.household_asleep(c, h)
        } else {
            !(6. ..22.).contains(&h)
        };
        if asleep {
            return (0.10, 0.035);
        }
        let resting = matches!(
            c.leg,
            CitizenLeg::InVenue {
                stage: VenueStage::HomeRest,
                ..
            }
        );
        return (if resting { 0.055 } else { 0.01 }, hunger);
    }
    let energy = match c.leg {
        CitizenLeg::Walking { .. } | CitizenLeg::ReactingToCrime { .. } => {
            let pace = if c.speed.is_finite() && c.cruise_speed.is_finite() {
                (c.speed.abs() / c.cruise_speed.max(0.6)).min(2.)
            } else {
                0.
            };
            -0.035 - 0.085 * pace
        }
        CitizenLeg::InsidePortal {
            macro_dest: Some(_),
            ..
        } if c.owned_car.is_none() => -0.12,
        CitizenLeg::InsidePortal {
            macro_dest: Some(_),
            ..
        }
        | CitizenLeg::Driving { .. }
        | CitizenLeg::PullOutCar { .. }
        | CitizenLeg::ParkingCar { .. }
        | CitizenLeg::EnterCar { .. }
        | CitizenLeg::ExitCar { .. } => -0.025,
        CitizenLeg::InVenue {
            stage: VenueStage::CafeWork | VenueStage::CashierDuty,
            ..
        } => -0.055,
        _ if shift || matches!(kind, Some(PlaceKind::Workplace | PlaceKind::School)) => -0.05,
        CitizenLeg::InVenue {
            stage: VenueStage::CafeSeated,
            ..
        } => 0.015,
        _ => -0.02,
    };
    (energy, hunger)
}

impl super::BehaviorEngine {
    pub(crate) fn follows_daily_needs(&self, c: &Citizen) -> bool {
        self.daily.get(&c.id).is_some_and(|r| r.matches(c))
    }

    pub(crate) fn drank_coffee(&mut self, id: u32) {
        if let Some(resident) = self.daily.get_mut(&id)
            && let Some(mind) = self.minds.get_mut(&id)
        {
            resident.consume(&mut mind.drives, 0.055);
            integrate(&mut mind.drives.energy, &mut resident.energy_remainder, 0.085);
        }
    }
}

impl LifeSim {
    /// Register up to sixteen stable residents. An empty slice disables the
    /// feature. Configure after loading durable memory so restored drives are
    /// the starting values. No model worker or wallet creation is required.
    pub fn set_daily_residents(&mut self, ids: &[u32]) -> Result<()> {
        let roster = self.daily_roster(ids)?;
        for &id in roster.keys() {
            self.behavior.mind_mut(id);
        }
        self.behavior.daily = roster;
        Ok(())
    }

    /// Validate membership without opening a file or changing a resident.
    pub fn check_daily_roster(&self, ids: &[u32]) -> Result<()> {
        self.daily_roster(ids).map(|_| ())
    }

    fn daily_roster(&self, ids: &[u32]) -> Result<BTreeMap<u32, Resident>> {
        ensure!(ids.len() <= LIMIT, "too many daily residents");
        let mut roster = BTreeMap::new();
        let mut walkers = HashSet::new();
        for &id in ids {
            let mut matches = self.citizens.iter().enumerate().filter(|(_, c)| c.id == id);
            let (index, c) = matches.next().context("missing daily resident")?;
            ensure!(
                id < PLAYER_ACTOR_ID
                    && c.walker_id != ID_NONE
                    && matches.next().is_none()
                    && walkers.insert(c.walker_id)
                    && self.places.get(c.home_place).is_some()
                    && self.places.get(c.work_place).is_some(),
                "invalid daily resident identity"
            );
            let mut resident = self
                .behavior
                .daily
                .get(&id)
                .copied()
                .unwrap_or_else(|| Resident::new(index, c));
            ensure!(resident.matches(c), "replaced daily resident");
            resident.index = index;
            ensure!(
                roster.insert(id, resident).is_none(),
                "duplicate daily resident"
            );
        }
        Ok(roster)
    }

    pub fn daily_resident(&self, id: u32) -> bool {
        self.behavior
            .daily
            .get(&id)
            .is_some_and(|r| r.lookup(self, id).is_some())
    }

    pub fn daily_drives(&self, id: u32) -> Option<CitizenDrives> {
        self.daily_resident(id)
            .then(|| self.behavior.drives_of(id))
            .flatten()
    }

    /// Called once at the fixed-step boundary, before reactions and bites.
    pub(crate) fn update_daily_needs(&mut self, hour: f64, time: f64, dt: f64) {
        if self.behavior.daily.is_empty()
            || !hour.is_finite()
            || !time.is_finite()
            || !dt.is_finite()
            || dt <= 0.
        {
            return;
        }
        let mut roster = std::mem::take(&mut self.behavior.daily);
        for (&id, resident) in &mut roster {
            let Some(index) = resident.lookup(self, id) else {
                continue;
            };
            resident.index = index;
            let activity = rates(self, &self.citizens[index], hour);
            let drives = &mut self.behavior.mind_mut(id).drives;
            resident.advance(drives, activity, time, dt);
        }
        self.behavior.daily = roster;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::ScheduleBlock;

    fn resident() -> (LifeSim, u32) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let c = &mut life.citizens[0];
        c.work_place = 41;
        c.schedule = vec![ScheduleBlock {
            start_hour: 0.,
            place_id: c.home_place,
            place_kind: PlaceKind::Home,
            is_cashier_shift: false,
            is_dog_walk: false,
        }];
        c.active_block = 0;
        let id = c.id;
        life.set_daily_residents(&[id]).unwrap();
        (life, id)
    }

    fn arrive(life: &mut LifeSim, place: u32) {
        life.citizens[0].leg = CitizenLeg::InsidePortal {
            place_id: place,
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.,
        };
    }

    #[test]
    fn a_full_day_consumes_real_portions_and_recovers_only_at_home() {
        let (mut life, id) = resident();
        let home = life.citizens[0].home_place;
        life.behavior.restore_drives(
            id,
            CitizenDrives {
                energy: 0.3,
                hunger: 0.,
                ..Default::default()
            },
        );
        arrive(&mut life, home);
        let mut time = 0.;
        for hour in 0..24 {
            if hour == 8 {
                arrive(&mut life, 41);
            } else if hour == 12 {
                arrive(&mut life, 0);
            } else if hour == 13 {
                arrive(&mut life, 41);
            } else if hour == 18 {
                arrive(&mut life, home);
            }
            for tick in 0..60 {
                let h = f64::from(hour) + f64::from(tick) / 60.;
                life.update_daily_needs(h, time, 60.);
                time += 60.;
            }
            if hour == 7 {
                let d = life.daily_drives(id).unwrap();
                assert!((d.energy - 0.92).abs() < 1e-6);
                assert!((d.hunger - 0.38).abs() < 1e-6);
            }
            if hour == 12 {
                let before = life.daily_drives(id).unwrap();
                assert!(before.hunger > 0.8 && before.energy < 0.85);
                for _ in 0..3 {
                    life.behavior.ate_portion(id, 0.22);
                }
                let after = life.daily_drives(id).unwrap();
                assert!((after.hunger - (before.hunger - 0.66)).abs() < 1e-6);
            }
            if hour == 17 {
                let d = life.daily_drives(id).unwrap();
                assert!(d.energy < 0.6 && d.hunger > 0.6);
            }
        }
        let end = life.daily_drives(id).unwrap();
        assert!((end.energy - 0.69).abs() < 1e-6 && end.hunger > 0.9);
        assert!(life.cafe_decision(id).is_none());
    }

    #[test]
    fn native_behavior_keeps_other_drives_without_counting_daily_needs_twice() {
        let (net, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        life.citizens.truncate(1);
        life.enable_behavior = true;
        life.enable_routines = false;
        let id = life.citizens[0].id;
        life.citizens[0].materialized = true;
        life.citizens[0]
            .schedule
            .iter_mut()
            .for_each(|b| b.is_cashier_shift = false);
        arrive(&mut life, 0);
        life.set_daily_residents(&[id]).unwrap();
        let before = life.daily_drives(id).unwrap();
        life.step(
            &net,
            &crate::vehicles::Fleet::default(),
            [0., 0.],
            9.,
            0.,
            0.1,
            &[],
        );
        let after = life.daily_drives(id).unwrap();
        assert!((after.energy - (before.energy - 0.02 / 36000.)).abs() < 1e-6);
        assert!((after.hunger - (before.hunger + 0.085 / 36000.)).abs() < 1e-6);
        assert_ne!(after.stress, before.stress);
        life.set_daily_residents(&[]).unwrap();
        life.step(
            &net,
            &crate::vehicles::Fleet::default(),
            [0., 0.],
            9.,
            0.1,
            0.1,
            &[],
        );
        assert!(life.citizen_drives(id).unwrap().hunger < after.hunger);
    }

    #[test]
    fn fractional_steps_match_coarse_steps_and_saturation_has_no_debt() {
        let (mut life, id) = resident();
        arrive(&mut life, 41);
        let initial = life.daily_drives(id).unwrap();
        for i in 0..216000 {
            life.update_daily_needs(9., f64::from(i) / 60., 1. / 60.);
        }
        let fine = life.daily_drives(id).unwrap();
        assert!((fine.energy - (initial.energy - 0.05)).abs() < 1e-6);
        assert!((fine.hunger - (initial.hunger + 0.085)).abs() < 1e-6);
        life.update_daily_needs(9., 3600., 1. / 60.);
        let previous = life.daily_drives(id).unwrap();
        life.update_daily_needs(9., 3600., 1. / 60.);
        assert_eq!(life.daily_drives(id), Some(previous));
        life.update_daily_needs(9., 0., 60.);
        assert!(
            (life.daily_drives(id).unwrap().hunger - previous.hunger - 0.085 / 60.).abs() < 1e-6
        );
        life.update_daily_needs(9., 86400., 86400.);
        let saturated = life.daily_drives(id).unwrap();
        assert_eq!((saturated.energy, saturated.hunger), (0., 1.));
        assert!((life.behavior.ate_portion(id, 0.22) - 0.78).abs() < 1e-6);
        let home = life.citizens[0].home_place;
        arrive(&mut life, home);
        life.update_daily_needs(0., 86460., 60.);
        let recovered = life.daily_drives(id).unwrap();
        assert!(recovered.energy > 0. && recovered.hunger < 0.79);
    }

    #[test]
    fn roster_is_atomic_and_tracks_identity_across_slot_reordering() {
        let (mut life, id) = resident();
        let before = life.daily_drives(id);
        assert!(life.set_daily_residents(&[id, id]).is_err());
        assert!(life.set_daily_residents(&[id, ID_NONE]).is_err());
        assert!(life.set_daily_residents(&[id; 17]).is_err());
        assert_eq!(life.daily_drives(id), before);
        life.citizens.swap(0, 1);
        assert!(life.daily_resident(id));
        life.update_daily_needs(9., 60., 60.);
        assert!(life.daily_drives(id).unwrap().hunger > before.unwrap().hunger);
        let walker = life.citizens[1].walker_id;
        life.citizens[1].walker_id += 1;
        assert!(!life.daily_resident(id));
        assert!(life.set_daily_residents(&[id]).is_err());
        life.citizens[1].walker_id = walker;
        assert!(life.daily_resident(id));
        life.set_daily_residents(&[]).unwrap();
        assert!(life.daily_drives(id).is_none());
    }

    #[test]
    fn macro_departure_stops_home_recovery_and_switches_to_travel() {
        let (mut life, id) = resident();
        let home = life.citizens[0].home_place;
        arrive(&mut life, home);
        let before = life.daily_drives(id).unwrap();
        life.update_daily_needs(5., 0., 60.);
        let resting = life.daily_drives(id).unwrap();
        assert!(resting.energy > before.energy);
        let c = &mut life.citizens[0];
        c.owned_car = None;
        let CitizenLeg::InsidePortal { macro_dest, .. } = &mut c.leg else {
            unreachable!()
        };
        *macro_dest = Some(41);
        life.update_daily_needs(5., 60., 60.);
        let traveling = life.daily_drives(id).unwrap();
        assert!(traveling.energy < resting.energy && traveling.hunger > resting.hunger);
        assert!((traveling.energy - resting.energy + 0.12 / 60.).abs() < 1e-6);
    }
}
