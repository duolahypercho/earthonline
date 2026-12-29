//! A departure check establishes availability at that moment only.
//! The alternate meal must be independently verified before disclosure.
use super::*;

pub(super) fn observed(
    life: &LifeSim,
    o: &Outings,
    pair: [&Citizen; 2],
    day: Day,
) -> Option<(PlaceId, News)> {
    let [speaker, listener] = pair;
    if !o.history || !o.accepting || speaker.id == listener.id
        || speaker.walker_id == listener.walker_id
        || !pair.iter().all(|person| {
            closed_lunch::employee(life, person, speaker.work_place)
                && o.residents.iter().any(|r| r.matches(person))
        })
    {
        return None;
    }
    let (full, fallback) = o.full_lunch(life, speaker, day)?;
    let destination = life.places.get(fallback)?;
    if full == fallback || !o.meals.iter().any(|meal| {
        meal.cid == speaker.id && meal.day == day && meal.completed
            && meal.place == fallback && meal.building == destination.building_id
    }) {
        return None;
    }
    Some((full, News::Full { fallback }))
}
