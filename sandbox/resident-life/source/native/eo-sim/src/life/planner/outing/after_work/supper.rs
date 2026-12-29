//! Durable evidence of completed dinners. Never remember an offer as food.
//! The ledger is resident-local so a housemate's dinner is not a personal visit.
use super::*;
use serde::{Deserialize, Serialize};

const KEEP: usize = 4;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct Dinner {
    pub day: Day,
    pub place: PlaceId,
    pub home: bool,
    building: String,
    bites: u8,
}

pub(in crate::life::planner::outing) fn validate(
    life: &LifeSim,
    owner: &Resident,
    rows: &VecDeque<Dinner>,
) -> anyhow::Result<()> {
    anyhow::ensure!(rows.len() <= KEEP, "too many evening meal memories");
    let mut prior = None;
    for row in rows {
        let Some(p) = life.places.get(row.place) else {
            anyhow::bail!("unknown dinner address");
        };
        anyhow::ensure!(
            p.id == row.place
                && !row.building.is_empty()
                && row.building == p.building_id
                && row.home == (row.place == owner.home)
                && if row.home {
                    p.kind == PlaceKind::Home
                } else {
                    matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant)
                },
            "dinner address or household changed"
        );
        anyhow::ensure!(
            (1..=64).contains(&row.bites)
                && (-1..=i64::from(u32::MAX)).contains(&row.day)
                && prior.is_none_or(|at| at < row.day),
            "invalid dinner chronology or completion"
        );
        prior = Some(row.day);
    }
    Ok(())
}

fn observed(life: &LifeSim, c: &Citizen, dated: Day, hour: f64) -> Option<Dinner> {
    let (kind, [_, at, next]) = survey::window(c, c.active_block)?;
    if !c.materialized || kind != Purpose::Dinner || !(at.start_hour..next.start_hour).contains(&hour) {
        return None;
    }
    let (place, home, bites) = if let Some(bites) = life.settled_home_supper(c, dated, hour) {
        (c.home_place, true, bites)
    } else {
        // A restaurant can be a valid alternative to the scheduled address.
        // Keep the existing direct observation of its actual paid sitting.
        let cue = life.table_meal(c.id)?;
        if cue.home || !cue.paid || !cue.done || cue.unavailable || !cue.served
            || cue.eaten != 3 || cue.held || cue.mouthfuls == 0
            || cue.mouthfuls != cue.total_mouthfuls
        {
            return None;
        }
        (dining_place(life, c)?, false, cue.mouthfuls)
    };
    let p = life.places.get(place)?;
    if p.building_id.is_empty()
        || (home && p.kind != PlaceKind::Home)
        || (!home && !matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant))
    {
        return None;
    }
    Some(Dinner {
        day: dated,
        place,
        home,
        bites,
        building: p.building_id.clone(),
    })
}

impl Outings {
    pub(super) fn observe_supper(&mut self, life: &LifeSim, hour: f64, time: f64) {
        if !time.is_finite() || !(16. ..24.).contains(&hour) {
            return;
        }
        let now = day(hour, time).saturating_add(self.day_offset);
        for k in 0..self.residents.len() {
            let r = &mut self.residents[k];
            if r.suppers.back().is_some_and(|p| p.day >= now) {
                continue;
            }
            let Some(c) = life.citizens.get(r.index).filter(|c| r.matches(c)) else {
                continue;
            };
            let Some(d) = observed(life, c, now, hour) else {
                continue;
            };
            if r.suppers.len() == KEEP {
                r.suppers.pop_front();
            }
            let note = json!({"event":"dinner_memory","citizen":r.cid,"day":now,
                "time":time,"place":d.place,"home":d.home,"mouthfuls":d.bites,"paid":!d.home});
            r.suppers.push_back(d);
            self.log(note);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{fixture, ready};
    use super::*;

    fn old(life: &LifeSim, day: Day, place: PlaceId) -> Dinner {
        Dinner {
            day,
            place,
            home: place == 1,
            building: life.places.get(place).unwrap().building_id.clone(),
            bites: 15,
        }
    }

    #[test]
    fn kitchen_rise_keeps_one_personal_dinner_for_next_days_rating() {
        let (mut life, net) = fixture(true);
        let id = life.citizens[0].id;
        let plan = ready(&life, &net, 18.8, false);
        let away = plan.away;
        let label = plan.labels.iter().position(|&name| name == "home").unwrap();
        let outings = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        outings.after_work.as_mut().unwrap().slots[0].picked = Some(Decision { plan, label });
        let start = 19. * 3600.;
        assert_eq!(life.outing_target(&net, 0, 2, away, 19., start), Some(1));
        life.citizens[0].active_block = 2;
        life.behavior.restore_drives(id, CitizenDrives { hunger: 0.9, ..Default::default() });
        life.sync_cafe_mode(start);
        let fleet = Fleet::default();
        let mut ended = None;
        for tick in 1..=7000 {
            let time = start + f64::from(tick) * 0.1;
            let hour = time / 3600.;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, time, 0.1);
            life.sync_interactions(0.1);
            life.step_households(hour, time, 0.1);
            life.update_table_meals(time, 0.1);
            life.observe_settled_blocks(0, hour, time);
            life.step_kitchens(&net, hour, time, 0.1);
            if life.kitchen_action(id) == Some("leaving table") {
                ended = Some(time);
                break;
            }
        }
        let time = ended.expect("a completed home supper should start the rise");
        assert!(life.table_meal(id).is_none());
        let (_, _, cue) = life.recent_table_meals().find(|&(who, at, cue)| {
            who == id && at == time && cue.done && cue.served && cue.home && !cue.paid
        }).unwrap();
        let state = life.household(id).unwrap();
        assert_eq!((state.pantry, state.consumed), (1, 1));
        let mut planner = life.planner.take().unwrap();
        let outings = planner.outings.as_mut().unwrap();
        for at in [time, time + 0.1] {
            outings.observe_supper(&life, at / 3600., at);
        }
        let log = &outings.residents[0].suppers;
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].bites, cue.mouthfuls);
        assert_eq!(log[0].place, life.citizens[0].home_place);
        assert!(log[0].home);
        assert_eq!(outings.events.iter().filter(|e| e["event"] == "dinner_memory").count(), 1);
        assert_eq!(life.household(id), Some(state));

        let bytes = serde_json::to_vec(log).unwrap();
        let (mut next, net) = fixture(true);
        let plan = ready(&next, &net, 18.8, false);
        let mut restored = next.planner.take().unwrap();
        let owner = &mut restored.outings.as_mut().unwrap().residents[0];
        owner.suppers = serde_json::from_slice(&bytes).unwrap();
        validate(&next, owner, &owner.suppers).unwrap();
        let (visible, facts) = plan.rating_prompts(&next, &next.citizens[0], true, owner, 18.8).unwrap();
        assert_eq!(facts["completed_dinners"], json!(["home"]));
        assert!(visible[1].contains("1 of your last 1 dinner at home"));
        let (hidden, facts) = plan.rating_prompts(&next, &next.citizens[0], false, owner, 18.8).unwrap();
        assert!(facts["completed_dinners"].is_null());
        assert!(hidden.iter().all(|line| !line.contains("last 1 dinner")));
    }

    #[test]
    fn home_and_restaurant_recall_require_valid_addresses_and_increasing_dates() {
        let (l, _) = fixture(true);
        let me = &l
            .planner
            .as_ref()
            .unwrap()
            .outings
            .as_ref()
            .unwrap()
            .residents[0];
        let one = old(&l, 1, 1);
        let two = old(&l, 2, 42);
        let valid = VecDeque::from([one.clone(), two.clone()]);
        validate(&l, me, &valid).unwrap();
        let bytes = serde_json::to_vec(&valid).unwrap();
        assert_eq!(
            serde_json::from_slice::<VecDeque<Dinner>>(&bytes).unwrap(),
            valid
        );
        for bad in [
            Dinner {
                bites: 0,
                ..two.clone()
            },
            Dinner {
                day: 1,
                ..two.clone()
            },
            Dinner {
                home: true,
                ..two.clone()
            },
            Dinner {
                building: "other".into(),
                ..two.clone()
            },
            old(&l, 2, 41),
        ] {
            assert!(validate(&l, me, &VecDeque::from([one.clone(), bad])).is_err());
        }
        let five = (1..6).map(|i| old(&l, i, 1)).collect();
        assert!(validate(&l, me, &five).is_err());
    }

    #[test]
    fn supper_recall_is_scoped_to_the_person_and_the_offered_action() {
        let (mut l, n) = fixture(true);
        let menu = ready(&l, &n, 18.8, false);
        let log = VecDeque::from([old(&l, 1, 1), old(&l, 2, menu.away)]);
        l.planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .residents[0]
            .suppers = log;
        let r = &l
            .planner
            .as_ref()
            .unwrap()
            .outings
            .as_ref()
            .unwrap()
            .residents[0];
        let (visible, shown) = menu
            .rating_prompts(&l, &l.citizens[0], true, r, 18.8)
            .unwrap();
        let (hidden, omitted) = menu
            .rating_prompts(&l, &l.citizens[0], false, r, 18.8)
            .unwrap();
        assert!(visible[0].contains("1 of your last 2 dinners at this restaurant"));
        assert!(visible[1].contains("1 of your last 2 dinners at home"));
        assert!(!visible[1].contains("restaurant"));
        assert!(hidden.iter().all(|s| !s.contains("last 2 dinners")));
        assert_eq!(shown["completed_dinners"], json!(["home", "here"]));
        assert!(omitted["completed_dinners"].is_null());
        assert_eq!(shown["balance"], omitted["balance"]);
        assert_eq!(shown["pantry"], omitted["pantry"]);
    }
}
