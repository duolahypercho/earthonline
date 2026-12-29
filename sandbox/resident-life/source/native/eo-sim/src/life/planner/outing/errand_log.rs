//! One observed errand per registered resident per day. The first choice,
//! a closure, the actual visit and the return trip are distinct facts.
use super::{LifeSim, PlaceKind, VISIT_LIMIT, store::Address};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Errand {
    pub day: u32,
    pub id: u32,
    pub origin: u32,
    pub target: Option<u32>,
    pub closed: Option<u32>,
    pub visited: Option<u32>,
    pub returned: bool,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Location {
    address: Address,
    #[serde(deserialize_with = "crate::life::saved_number::point")]
    door: [f64; 2],
}

impl PartialEq for Location {
    fn eq(&self, other: &Self) -> bool {
        self.address == other.address
            && self
                .door
                .iter()
                .zip(other.door)
                .all(|(a, b)| (a - b).abs() < 1e-6)
    }
}

impl Location {
    fn bind(life: &LifeSim, id: u32, destination: bool) -> Result<Self> {
        let place = life.places.get(id).context("missing errand address")?;
        ensure!(
            !destination
                || matches!(
                    place.kind,
                    PlaceKind::Convenience
                        | PlaceKind::Supermarket
                        | PlaceKind::Cafe
                        | PlaceKind::Restaurant
                        | PlaceKind::ParkPlaza
                ),
            "invalid errand destination"
        );
        ensure!(
            place.door.pos.into_iter().all(f64::is_finite),
            "invalid errand door"
        );
        Ok(Self {
            address: Address::lookup(&life.places, id)?,
            door: place.door.pos,
        })
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    entry: Errand,
    walker: u32,
    household: u32,
    origin: Location,
    target: Option<Location>,
    // A direct visit already has a binding in target.
    alternate: Option<Location>,
}

impl Record {
    fn bind(life: &LifeSim, entry: Errand) -> Result<Self> {
        let roster = life.outing_memory()?;
        let resident = roster
            .residents
            .iter()
            .find(|r| r.cid == entry.id)
            .context("unregistered errand resident")?;
        let c = life
            .citizens
            .get(resident.index)
            .filter(|c| resident.matches(c))
            .context("errand resident changed")?;
        ensure!(
            entry.day > 0 && [c.home_place, c.work_place].contains(&entry.origin),
            "invalid errand day or origin"
        );
        ensure!(
            match entry.target {
                None => entry.closed.is_none() && entry.visited.is_none() && !entry.returned,
                Some(target) => {
                    target != entry.origin
                        && entry.visited != Some(entry.origin)
                        && match entry.closed {
                            None => entry.visited.is_none() || entry.visited == Some(target),
                            Some(closed) => closed == target && entry.visited != Some(closed),
                        }
                }
            },
            "inconsistent errand outcome"
        );
        let destination = |id| Location::bind(life, id, true);
        Ok(Self {
            walker: c.walker_id,
            household: c.profile.household_id,
            origin: Location::bind(life, entry.origin, false)?,
            target: entry.target.map(destination).transpose()?,
            alternate: entry
                .visited
                .filter(|&id| Some(id) != entry.target)
                .map(destination)
                .transpose()?,
            entry,
        })
    }
}

pub(super) fn validate(life: &LifeSim, records: &[Record]) -> Result<()> {
    let last = records.last().map_or(0, |r| r.entry.day);
    let mut previous = 0;
    let mut seen = HashSet::new();
    for r in records {
        let day = r.entry.day;
        ensure!(
            day >= previous
                && day <= last
                && last - day < VISIT_LIMIT as u32
                && seen.insert((day, r.entry.id)),
            "expired, unordered or duplicate errand"
        );
        ensure!(
            *r == Record::bind(life, r.entry.clone())?,
            "errand resident or address changed"
        );
        previous = day;
    }
    Ok(())
}

impl LifeSim {
    pub fn errand_history(&self, id: u32) -> Vec<Errand> {
        let Ok(roster) = self.outing_memory() else {
            return Vec::new();
        };
        roster
            .errands
            .iter()
            .filter(|r| {
                r.entry.id == id && Record::bind(self, r.entry.clone()).is_ok_and(|b| b == **r)
            })
            .map(|r| r.entry.clone())
            .collect()
    }

    pub fn remember_errand(&mut self, entry: Errand) -> Result<()> {
        let log = &self.outing_memory()?.errands;
        ensure!(
            log.last().is_none_or(|r| entry.day >= r.entry.day),
            "errand day moved backwards"
        );
        let mut history: Vec<_> = log
            .iter()
            .filter(|r| entry.day - r.entry.day < VISIT_LIMIT as u32)
            .cloned()
            .collect();
        history.push(Record::bind(self, entry)?);
        validate(self, &history)?;
        self.planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .errands = history;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_mind::WorldMindConfig;
    use eo_data::places::PlaceIndex;
    use std::{fs, sync::Arc};

    fn town() -> (LifeSim, Errand) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = life.places.all().to_vec();
        let mut alternate = places[0].clone();
        alternate.kind = PlaceKind::Convenience;
        alternate.building_id = "corner".into();
        alternate.door.pos = [12., 9.];
        let venue = places.len() as u32;
        places.push(alternate);
        life.places = Arc::new(PlaceIndex::from_places(places));
        let c = &mut life.citizens[0];
        c.work_place = 41;
        let entry = Errand {
            day: 1,
            id: c.id,
            origin: c.home_place,
            target: Some(0),
            closed: Some(0),
            visited: Some(venue),
            returned: true,
        };
        life.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        life.set_invitation_residents(&[entry.id]).unwrap();
        (life, entry)
    }

    #[test]
    fn outcome_must_match_the_original_choice_and_closure() {
        let (mut life, mut e) = town();
        let original = e.clone();
        e.closed = None;
        assert!(life.remember_errand(e.clone()).is_err());
        e.visited = e.target;
        life.remember_errand(e.clone()).unwrap();
        e.day += 1;
        e.closed = e.target;
        assert!(life.remember_errand(e.clone()).is_err());
        e.visited = None;
        life.remember_errand(e.clone()).unwrap();
        e.day += 1;
        e.closed = None;
        e.target = None;
        assert!(life.remember_errand(e.clone()).is_err());
        e.returned = false;
        life.remember_errand(e.clone()).unwrap();
        e.day += 1;
        e.target = Some(e.origin);
        assert!(life.remember_errand(e.clone()).is_err());
        e.target = Some(41);
        assert!(life.remember_errand(e.clone()).is_err());
        e.target = original.target;
        e.origin = 41;
        e.visited = e.target;
        life.remember_errand(e.clone()).unwrap();
        assert_eq!(life.errand_history(e.id).len(), 4);
    }

    #[test]
    fn history_expires_and_rejects_duplicate_or_replaced_residents() {
        let (mut life, mut e) = town();
        for day in 1..=9 {
            e.day = day;
            life.remember_errand(e.clone()).unwrap();
        }
        assert!(life.remember_errand(e.clone()).is_err());
        let entries = life.errand_history(e.id);
        assert_eq!(entries.len(), 7);
        assert_eq!(entries[0].day, 3);
        e.day = 8;
        assert!(life.remember_errand(e.clone()).is_err());
        life.citizens[0].walker_id += 1;
        e.day = 10;
        assert!(life.remember_errand(e.clone()).is_err());
        assert!(life.errand_history(e.id).is_empty());
    }

    #[test]
    fn snapshot_round_trip_and_corruption_checks_are_atomic() {
        let (mut life, entry) = town();
        let path = std::env::temp_dir().join(format!(
            "eo-errands-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        life.save_outing_memory(&path).unwrap();
        let legacy: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert!(legacy.get("errands").is_none());
        let (mut restored, _) = town();
        restored.load_outing_memory(&path).unwrap();
        life.remember_errand(entry.clone()).unwrap();
        life.save_outing_memory(&path).unwrap();
        restored.load_outing_memory(&path).unwrap();
        assert_eq!(restored.errand_history(entry.id), [entry.clone()]);
        let saved: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        for (field, bad) in [
            ("entry/closed", serde_json::json!(41)),
            ("entry/id", serde_json::json!(u32::MAX)),
            ("target/door/0", serde_json::json!(500.)),
            ("alternate/address/building", serde_json::json!("other")),
        ] {
            let mut corrupt = saved.clone();
            *corrupt.pointer_mut(&format!("/errands/0/{field}")).unwrap() = bad;
            fs::write(&path, serde_json::to_vec(&corrupt).unwrap()).unwrap();
            let (mut fresh, _) = town();
            assert!(fresh.load_outing_memory(&path).is_err());
            assert!(fresh.errand_history(entry.id).is_empty());
        }
        fs::remove_file(path).unwrap();
    }
}
