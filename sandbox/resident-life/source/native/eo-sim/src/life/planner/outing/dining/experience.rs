//! One confirmed paid meal per actual lunch visit. A paid serving is not
//! evidence of completion, a review or a preference. Objects are local to
//! the current process, so the durable identity is resident, day and venue.
use super::*;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct MealExperience {
    pub cid: CitizenId,
    pub day: Day,
    pub place: PlaceId,
    pub building: String,
    pub completed: bool,
}

pub(in crate::life::planner::outing) fn validate_meals(
    life: &LifeSim,
    cohort: &[CitizenId],
    entries: &[MealExperience],
) -> Result<()> {
    ensure!(
        entries.len() <= cohort.len() * VISIT_LIMIT,
        "too many meal records"
    );
    for (i, row) in entries.iter().enumerate() {
        let place = life
            .places
            .get(row.place)
            .context("unknown dining address")?;
        ensure!(
            cohort.contains(&row.cid)
                && (-1..=i64::from(u32::MAX)).contains(&row.day)
                && matches!(place.kind, PlaceKind::Cafe | PlaceKind::Restaurant)
                && !row.building.is_empty()
                && row.building == place.building_id,
            "meal identity or venue changed"
        );
        let before = entries[..i].iter().filter(|prior| prior.cid == row.cid);
        ensure!(
            before.clone().count() < VISIT_LIMIT && before.last().is_none_or(|v| v.day < row.day),
            "duplicate, reordered or excessive meal history"
        );
    }
    Ok(())
}

impl Outings {
    /// Called after the ordinary arrival check. Only the physical diner can
    /// earn a record. A failed pickup and a remote visit cannot create one.
    pub(in crate::life::planner::outing) fn observe_dining(
        &mut self,
        life: &LifeSim,
        hour: f64,
        time: f64,
    ) {
        // The survey owns observation. Grounded preferences govern only
        // disclosure, so a later session can recall an earlier paid lunch.
        let Some(dining) = &mut self.dining else {
            return;
        };
        let today = day(hour, time);
        let dated = today.saturating_add(self.day_offset);
        let mut receipts = Vec::new();
        for r in &self.residents {
            if r.observed != Some(dated) {
                continue;
            }
            let Some(c) = life
                .citizens
                .get(r.index)
                .filter(|c| r.matches(c) && c.materialized)
            else {
                continue;
            };
            let Some((day, block, place)) = r.active else {
                continue;
            };
            if day != today
                || block != c.active_block
                || r.visits.back() != Some(&Visit { day: dated, place })
                || !lunch(c, block).is_some_and(|[_, meal, back]| {
                    (meal.start_hour..back.start_hour).contains(&hour)
                })
            {
                continue;
            }
            if self
                .meals
                .iter()
                .any(|m| m.cid == c.id && m.day == dated && m.completed)
                || dining_place(life, c) != Some(place)
            {
                continue;
            }
            let Some(cue) = life.table_meal(c.id) else {
                continue;
            };
            if !cue.paid || !cue.served || cue.home || cue.unavailable || cue.object == 0 {
                continue;
            }
            let completed = cue.done
                && cue.eaten == 3
                && !cue.held
                && cue.hand.is_none()
                && cue.mouthfuls > 0
                && cue.mouthfuls == cue.total_mouthfuls;
            if let Some(row) = self
                .meals
                .iter_mut()
                .find(|m| m.cid == c.id && m.day == dated)
            {
                if row.place == place && dining.payments.get(&c.id) == Some(&(dated, cue.object)) {
                    row.completed |= completed;
                } else {
                    continue;
                }
            } else if let Some(p) = life.places.get(place) {
                dining.payments.insert(c.id, (dated, cue.object));
                self.meals.push(MealExperience {
                    cid: c.id,
                    day: dated,
                    place,
                    building: p.building_id.clone(),
                    completed,
                });
                receipts.push(json!({"event":"meal_memory","phase":"purchase","citizen":c.id,
                    "walker":c.walker_id,"day":dated,"time":time,"place":place,"object":cue.object}));
            } else {
                continue;
            }
            if completed {
                receipts.push(
                    json!({"event":"meal_memory","phase":"completion","citizen":c.id,
                    "walker":c.walker_id,"day":dated,"time":time,"place":place,"object":cue.object,
                    "mouthfuls":cue.mouthfuls}),
                );
            }
        }
        for receipt in receipts {
            self.log(receipt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::town;
    use super::*;

    fn paid_lunch(grounded: bool, same_object: bool) {
        let (mut life, _) = town();
        life.set_dining_choices(0).unwrap();
        life.set_grounded_dining_preferences(grounded).unwrap();
        let mut planner = life.planner.take().unwrap();
        let o = planner.outings.as_mut().unwrap();
        o.day_offset = 3;
        let c = &mut life.citizens[0];
        let id = c.id;
        let venue = life.venues.by_building("lunch-42").unwrap();
        let room = life.venues.get_mut(venue).unwrap();
        let seat = room
            .slots
            .iter_mut()
            .find(|s| s.kind == SmartSlotKind::CafeSeat)
            .unwrap();
        seat.occupant = id;
        c.profile.age_group = AgeGroup::Adult;
        c.materialized = true;
        c.active_block = 1;
        c.y = room.floor_y;
        c.yaw = seat.heading;
        c.pos = [seat.pos[0], seat.pos[2]];
        c.speed = 0.;
        c.held_prop = HeldPropKind::None;
        c.leg = CitizenLeg::InVenue {
            venue_id: venue,
            place_id: 42,
            stage: VenueStage::CafeSeated,
            nav_path: Vec::new(),
            nav_idx: 0,
            slot_id: Some(seat.id),
            dwell_s: 600.,
            shelves_left: 0,
            checkout_lane: None,
        };
        life.interactions.sync_venue(room);
        let r = &mut o.residents[0];
        r.active = Some((0, 1, 42));
        r.observed = Some(3);
        r.visits.push_back(Visit { day: 3, place: 42 });
        o.observe_dining(&life, 12., 43200.);
        assert!(o.meals.is_empty());
        life.update_table_meals(43200., 0.1);
        o.observe_dining(&life, 12., 43200.);
        assert_eq!(o.meals.len(), 1);
        assert!(!o.meals[0].completed);
        if !same_object {
            let payment = o.dining.as_mut().unwrap().payments.get_mut(&id).unwrap();
            payment.1 += 1;
        }
        for i in 1..=6000 {
            let time = 43200. + f64::from(i) * 0.1;
            life.update_table_meals(time, 0.1);
            o.observe_dining(&life, time / 3600., time);
            if life.table_meal(id).is_some_and(|cue| cue.done) {
                o.observe_dining(&life, time / 3600., time);
                break;
            }
        }
        assert!(
            life.table_meal(id)
                .is_some_and(|cue| cue.done && cue.mouthfuls == cue.total_mouthfuls)
        );
        assert_eq!(o.meals.len(), 1);
        assert_eq!(o.meals[0].completed, same_object);
        assert_eq!(o.meals[0].day, 3);
        let receipts: Vec<_> = o
            .events
            .iter()
            .filter(|e| e["event"] == "meal_memory")
            .collect();
        assert_eq!(receipts.len(), if same_object { 2 } else { 1 });
        assert_eq!(receipts[0]["phase"], "purchase");
        assert_eq!(receipts[0]["place"], 42);
        assert_eq!(receipts[0]["day"], 3);
        assert_eq!(receipts[0]["citizen"], id);
        if same_object {
            assert_eq!(receipts[1]["phase"], "completion");
            assert_eq!(receipts[1]["object"], receipts[0]["object"]);
        }
        assert_eq!(life.resident_balance_cents(id), Some(450));
    }

    #[test]
    fn an_arrival_alone_is_not_a_meal_and_completion_is_monotonic() {
        paid_lunch(true, true);
    }

    #[test]
    fn the_ordinary_survey_records_paid_meals_without_enabling_private_prompts() {
        paid_lunch(false, true);
    }

    #[test]
    fn another_serving_cannot_complete_the_original_payment() {
        paid_lunch(true, false);
    }

    #[test]
    fn meals_are_bound_to_the_diner_day_and_building() {
        let (life, _) = town();
        let id = life.citizens[0].id;
        let mut row = MealExperience {
            cid: id,
            day: 0,
            place: 42,
            building: life.places.get(42).unwrap().building_id.clone(),
            completed: true,
        };
        assert!(validate_meals(&life, &[id], &[row.clone()]).is_ok());
        assert!(validate_meals(&life, &[id], &[row.clone(), row.clone()]).is_err());
        assert!(validate_meals(&life, &[], &[row.clone()]).is_err());
        row.building.push('x');
        assert!(validate_meals(&life, &[id], &[row]).is_err());
    }
}
