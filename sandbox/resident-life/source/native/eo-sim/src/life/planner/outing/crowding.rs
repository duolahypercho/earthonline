//! A failed availability check is a dated observation, never evidence
//! that the resident reached the door, paid, or finished a meal there.
use super::*;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Note {
    pub(super) day: Day,
    citizen: CitizenId,
    walker: u32,
    household: u32,
    full: PlaceId,
    building: String,
    fallback: PlaceId,
    fallback_building: String,
}

impl Note {
    pub(super) fn observed(
        life: &LifeSim,
        c: &Citizen,
        day: Day,
        full: PlaceId,
        fallback: PlaceId,
    ) -> Option<Self> {
        let address = |id| {
            life.places.get(id).filter(|p| {
                p.id == id
                    && !p.building_id.is_empty()
                    && matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant)
            })
        };
        let first = address(full)?;
        let second = address(fallback)?;
        if full == fallback || first.building_id == second.building_id {
            return None;
        }
        Some(Self {
            day,
            citizen: c.id,
            walker: c.walker_id,
            household: c.profile.household_id,
            full,
            fallback,
            building: first.building_id.clone(),
            fallback_building: second.building_id.clone(),
        })
    }

    fn matches(&self, life: &LifeSim, c: &Citizen) -> bool {
        self.citizen == c.id
            && self.walker == c.walker_id
            && self.household == c.profile.household_id
            && Self::observed(life, c, self.day, self.full, self.fallback).as_ref() == Some(self)
    }
}

pub(super) fn validate(
    life: &LifeSim,
    roster: &[Resident],
    notes: &[Note],
    today: Option<Day>,
) -> Result<()> {
    ensure!(
        notes.len() <= roster.len() * VISIT_LIMIT,
        "too many availability records"
    );
    let mut prior = std::collections::BTreeMap::<CitizenId, (Day, usize)>::new();
    for note in notes {
        let owner = roster
            .iter()
            .find(|r| r.cid == note.citizen)
            .and_then(|r| life.citizens.get(r.index).filter(|c| r.matches(c)));
        ensure!(
            owner.is_some_and(|c| note.matches(life, c)),
            "lunch availability identity changed"
        );
        ensure!(
            (-1..=i64::from(u32::MAX)).contains(&note.day) && today.is_none_or(|d| note.day <= d),
            "invalid availability day"
        );
        let row = prior.entry(note.citizen).or_insert((Day::MIN, 0));
        ensure!(
            row.0 < note.day && row.1 < VISIT_LIMIT,
            "invalid availability sequence"
        );
        *row = (note.day, row.1 + 1);
    }
    Ok(())
}

impl Outings {
    pub(super) fn remember_full_lunch(&mut self, note: Note) {
        if self
            .crowding
            .iter()
            .rev()
            .find(|n| n.citizen == note.citizen)
            .is_some_and(|n| n.day >= note.day)
        {
            return;
        }
        if self
            .crowding
            .iter()
            .filter(|n| n.citizen == note.citizen)
            .count()
            >= VISIT_LIMIT
            && let Some(i) = self.crowding.iter().position(|n| n.citizen == note.citizen)
        {
            self.crowding.remove(i);
        }
        self.crowding.push(note);
    }

    pub(in crate::life::planner::outing) fn full_lunch(
        &self,
        life: &LifeSim,
        c: &Citizen,
        day: Day,
    ) -> Option<(PlaceId, PlaceId)> {
        if !self.history || !Arc::ptr_eq(&self.catalog, &life.places) {
            return None;
        }
        let note = self
            .crowding
            .iter()
            .rev()
            .find(|n| n.day == day && n.matches(life, c))?;
        Some((note.full, note.fallback))
    }

    pub(in crate::life::planner::outing) fn recall_crowding(
        &self,
        c: &Citizen,
        today: Day,
        options: &mut Value,
    ) {
        if !self.history {
            return;
        }
        let Some(options) = options.as_array_mut() else {
            return;
        };
        for row in options {
            if let Some(note) = self.crowding.iter().rev().find(|n| {
                n.citizen == c.id
                    && c.walker_id == n.walker
                    && c.profile.household_id == n.household
                    && row["place"] == n.full
                    && (1..=7).contains(&today.saturating_sub(n.day))
                    && self
                        .catalog
                        .get(n.full)
                        .is_some_and(|p| p.building_id == n.building)
            }) {
                row["full_days_ago"] = json!(today - note.day);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_lunch_is_not_a_visit_and_only_the_right_person_recalls_it() {
        let (mut life, _) = dining::tests::town();
        let note = Note::observed(&life, &life.citizens[0], 0, 43, 42).unwrap();
        assert!(Note::observed(&life, &life.citizens[0], 0, 43, 43).is_none());
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        o.remember_full_lunch(note.clone());
        o.remember_full_lunch(note);
        assert_eq!(o.crowding.len(), 1);
        let path = std::env::temp_dir().join(format!(
            "eo-full-at-lunch-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        assert_eq!(life.save_outing_memory(&path).unwrap(), 0);
        let (mut resumed, _) = dining::tests::town();
        assert_eq!(resumed.load_outing_memory(&path).unwrap(), 0);
        let c = &resumed.citizens[0];
        let o = resumed.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert_eq!(o.full_lunch(&resumed, c, 0), Some((43, 42)));
        assert_eq!(o.full_lunch(&resumed, &resumed.citizens[1], 0), None);
        assert!(o.meals.is_empty());
        assert!(o.residents[0].visits.is_empty());
        let mut menu = json!([{"place":42},{"place":43}]);
        o.recall_crowding(c, 1, &mut menu);
        assert_eq!(menu, json!([{"place":42},{"place":43,"full_days_ago":1}]));
        let mut expired = json!([{"place":43}]);
        o.recall_crowding(c, 8, &mut expired);
        assert_eq!(expired, json!([{"place":43}]));
        resumed.set_outing_history(false);
        let o = resumed.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert!(o.full_lunch(&resumed, &resumed.citizens[0], 0).is_none());
        o.recall_crowding(&resumed.citizens[0], 1, &mut expired);
        assert_eq!(expired, json!([{"place":43}]));
        let saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        for (field, value) in [
            ("building", json!("wrong")),
            ("walker", json!(0)),
            ("household", json!(u32::MAX)),
            ("fallback", json!(43)),
            ("day", json!(-2)),
        ] {
            let mut wrong = saved.clone();
            wrong["crowding"][0][field] = value;
            std::fs::write(&path, serde_json::to_vec(&wrong).unwrap()).unwrap();
            let (mut fresh, _) = dining::tests::town();
            assert!(fresh.load_outing_memory(&path).is_err(), "{field}");
            assert!(
                fresh
                    .planner
                    .as_ref()
                    .unwrap()
                    .outings
                    .as_ref()
                    .unwrap()
                    .crowding
                    .is_empty()
            );
        }
        std::fs::remove_file(path).unwrap();
    }
}
