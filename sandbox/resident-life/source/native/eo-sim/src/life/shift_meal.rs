//! A cashier shift is a destination for work, not a promise of a meal.
//! Allow a previously purchased breakfast before a morning café shift.
//! Never release a worker, reserve a counter or modify food or money here.
use super::*;

#[derive(Default)]
pub(super) struct ShiftMeals {
    pub(super) enabled: bool,
    started: HashMap<CitizenId, i64>,
}

#[derive(Clone, Copy)]
pub(super) struct Breakfast {
    id: CitizenId,
    day: i64,
}

impl LifeSim {
    /// Permit a bought breakfast before a morning shift at a fitted café.
    pub fn set_shift_breakfast(&mut self, enabled: bool) {
        self.shift_meals.enabled = enabled;
    }
}

impl ShiftMeals {
    /// Synchronous exception to the kitchen's upcoming-dining exclusion.
    /// The usual kitchen admission and physical serving checks still apply.
    pub(super) fn breakfast(
        &self,
        life: &LifeSim,
        index: usize,
        hour: f64,
        time: f64,
    ) -> Option<Breakfast> {
        if !self.enabled || !hour.is_finite() || !time.is_finite() || time < 0. {
            return None;
        }
        let c = life.citizens.get(index)?;
        let h = hour.rem_euclid(24.);
        let home = c.schedule.get(c.active_block)?;
        let shift = c.schedule.get(c.active_block.checked_add(1)?)?;
        let until = (shift.start_hour - h) * 3600.;
        if active_schedule_block(&c.schedule, h) != c.active_block
            || home.place_id != c.home_place
            || home.place_kind != PlaceKind::Home
            || home.is_cashier_shift || home.is_dog_walk
            || shift.place_kind != PlaceKind::Cafe
            || !shift.is_cashier_shift || shift.is_dog_walk
            || !(4. ..12.).contains(&shift.start_hour)
            || !(1200. ..9000.).contains(&until)
            || !(c.rest_hours().breakfast..9.5).contains(&h)
        {
            return None;
        }
        let id = c.id;
        let day = life.resident_date(hour, time);
        if self.started.get(&id).is_some_and(|last| *last >= day) {
            return None;
        }
        let stock = life.household(id)?;
        if stock.carrying || stock.pantry == 0 || stock.deliveries == 0
            || stock.purchases != stock.deliveries || stock.basket_cents == 0
            || stock.satiety_s != 0.
            || !(life.daily_drives(id)?.hunger >= 0.55)
            || c.profile.age_group != AgeGroup::Adult || c.profile.is_unhoused
            || c.held_prop != HeldPropKind::None || c.last_social.state != SocialState::None
            || life.cafe_active(id) || life.lunch_pickup_active(id)
            || life.meal_in_progress(id) || life.kitchen_action(id).is_some()
            || life.pending_exit(id).is_some() || life.after_exit.contains_key(&id)
            || !household::at_home(life, c)
        {
            return None;
        }
        let room = life.fitted_cafe(shift.place_id)?;
        if room.counter.as_ref()?.barista == id || life.table_customer(id, room.id)
            || !life.places.get(shift.place_id)?.is_open(shift.start_hour)
        {
            return None;
        }
        Some(Breakfast { id, day })
    }

    /// Record only a successful kitchen approach, never a speculative probe.
    pub(super) fn started(&mut self, meal: Breakfast) {
        let last = self.started.entry(meal.id).or_insert(meal.day);
        *last = (*last).max(meal.day);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::kitchen::tests::kitchen_with_delivery;

    fn morning(stocked: bool, hunger: f32) -> (LifeSim, f64) {
        let (mut life, _, _, _) = kitchen_with_delivery(stocked, hunger, true);
        let c = &mut life.citizens[0];
        c.schedule.push(ScheduleBlock {
            start_hour: 6.8,
            place_id: 0,
            place_kind: PlaceKind::Cafe,
            is_cashier_shift: true,
            is_dog_walk: false,
        });
        let hour = c.rest_hours().breakfast;
        (life, hour)
    }

    #[test]
    fn paid_pantry_only_once_per_day_without_issuing_a_serving_or_debit() {
        let (life, hour) = morning(true, 0.65);
        let id = life.citizens[0].id;
        let stock = life.household(id).unwrap();
        let balance = life.resident_balance_cents(id);
        let mut policy = ShiftMeals::default();
        let time = hour * 3600.;
        assert!(policy.breakfast(&life, 0, hour, time).is_none());
        policy.enabled = true;
        let meal = policy.breakfast(&life, 0, hour, time).unwrap();
        assert!(policy.breakfast(&life, 0, hour, time).is_some());
        policy.started(meal);
        assert!(policy.breakfast(&life, 0, hour, time).is_none());
        assert!(policy.breakfast(&life, 0, hour + 0.01, time + 36.).is_none());
        assert!(policy.breakfast(&life, 0, hour, time + 86400.).is_some());
        assert_eq!(life.household(id), Some(stock));
        assert_eq!(life.resident_balance_cents(id), balance);
    }

    #[test]
    fn no_stock_no_appetite_no_time_or_guest_visit_all_fail_closed() {
        let policy = ShiftMeals { enabled: true, ..Default::default() };
        for (stocked, hunger) in [(false, 1.), (true, 0.54)] {
            let (life, hour) = morning(stocked, hunger);
            assert!(policy.breakfast(&life, 0, hour, hour * 3600.).is_none());
        }
        let (mut life, hour) = morning(true, 0.9);
        for h in [hour - 0.01, 6.6, 6.8, 11., f64::NAN] {
            assert!(policy.breakfast(&life, 0, h, h * 3600.).is_none());
        }
        life.citizens[0].schedule[1].is_cashier_shift = false;
        assert!(policy.breakfast(&life, 0, hour, hour * 3600.).is_none());
        life.citizens[0].schedule[1].is_cashier_shift = true;
        life.citizens[0].materialized = false;
        assert!(policy.breakfast(&life, 0, hour, hour * 3600.).is_none());
    }
}
