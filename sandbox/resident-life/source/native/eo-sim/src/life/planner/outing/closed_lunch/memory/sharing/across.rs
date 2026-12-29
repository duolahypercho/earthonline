//! A coworker may answer a closed-door story with their own lunch.
//! Only the completed speaker's public direction survives the exchange.
use super::*;
use dining::MealExperience;

fn completed(meals: &[MealExperience], cid: CitizenId, day: Day) -> Option<&MealExperience> {
    let mut events = meals.iter().filter(|m| m.cid == cid && m.day == day);
    let meal = events.next()?;
    (meal.completed && events.next().is_none()).then_some(meal)
}

impl Receipt {
    pub(in crate::life::planner::outing::closed_lunch::memory) fn answer_id(&self) -> Option<u64> {
        Some(self.answer.as_ref()?.utterance)
    }

    pub(in crate::life::planner::outing::closed_lunch::memory) fn answer_place(&self) -> Option<PlaceId> {
        Some(self.answer.as_ref()?.place.place)
    }
}

impl Record {
    pub(in crate::life::planner::outing) fn opposite_meal(
        &self, life: &LifeSim, meals: &[MealExperience], speaker: &Citizen, coworker: &Citizen,
        day: Day, place: PlaceId,
    ) -> Option<(PlaceId, &'static str)> {
        let (closed, side, _) = self.account(life, speaker, coworker, day)?;
        if place != closed { return None; }
        let meal = completed(meals, coworker.id, day)?;
        let p = life.places.get(meal.place)?;
        let other_side = first(life, self.work.place, meal.place)?;
        (other_side != side && meal.place != closed && p.building_id == meal.building
            && !meal.building.is_empty()).then_some((meal.place, other_side))
    }

    /// The dialogue director certifies the actual completed second utterance.
    /// Verify the pair, original news, personal meal and position all over again.
    pub(in crate::life::planner::outing) fn record_answer(
        &mut self, life: &LifeSim, meals: &[MealExperience], speaker: &Citizen, coworker: &Citizen,
        day: Day, place: PlaceId, source: u64, other: PlaceId, utterance: u64,
    ) -> bool {
        if utterance <= source
            || self.heard_destination(life, speaker, coworker, day, place, source).is_none()
            || self.opposite_meal(life, meals, speaker, coworker, day, place).map(|m| m.0) != Some(other)
        {
            return false;
        }
        let Some(receipt) = self.heard.as_mut().filter(|h| h.answer.is_none()) else { return false };
        let Some(place) = Address::get(life, other) else { return false };
        receipt.answer = Some(Answer { utterance, place });
        true
    }

    pub(in crate::life::planner::outing) fn answer_supported(&self, meals: &[MealExperience]) -> bool {
        let Some(heard) = self.heard.as_ref() else { return true };
        let Some(answer) = &heard.answer else { return true };
        completed(meals, heard.id, heard.day).is_some_and(|m| {
            m.place == answer.place.place && m.building == answer.place.building
        })
    }

    pub(in crate::life::planner::outing) fn forget_answer(&mut self, id: CitizenId, day: Day) {
        if let Some(r) = &mut self.heard && r.id == id && r.day == day {
            r.answer = None;
        }
    }
}
