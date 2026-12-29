//! Optional first-generation assignment ledger. Preserve the original draws
//! before resolving missing destinations, spawning children, or starting trips.
use super::{
    AgeGroup, Citizen, CitizenId, CitizenProfile, Occupation, RESIDENT_WALKER_ID_BASE, WealthTier,
};
use crate::output::ID_NONE;
use anyhow::{Context, Result, ensure};
use eo_data::places::{PlaceId, PlaceIndex, PlaceKind};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

const VERSION: u8 = 1;
pub const MAX_PREFIX: usize = 4096;

/// Inputs to schedule generation. Missing shops retain the native ID_NONE
/// sentinel. A missing restaurant may instead use the original café.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choices {
    #[serde(rename = "h")]
    pub home: PlaceId,
    #[serde(rename = "w")]
    pub work: PlaceId,
    #[serde(rename = "m")]
    pub supermarket: PlaceId,
    #[serde(rename = "c")]
    pub cafe: PlaceId,
    #[serde(rename = "r")]
    pub restaurant: PlaceId,
    #[serde(rename = "s")]
    pub school: Option<PlaceId>,
    #[serde(rename = "p")]
    pub park: Option<PlaceId>,
    #[serde(rename = "b")]
    pub bay_market: Option<PlaceId>,
}

impl Choices {
    fn validate(self, places: &PlaceIndex) -> Result<()> {
        let valid = |id, kind| places.get(id).is_some_and(|p| p.id == id && p.kind == kind);
        ensure!(
            valid(self.home, PlaceKind::Home)
                && (self.work == self.home || valid(self.work, PlaceKind::Workplace))
                && (self.supermarket == ID_NONE || valid(self.supermarket, PlaceKind::Supermarket))
                && (self.cafe == ID_NONE || valid(self.cafe, PlaceKind::Cafe))
                && (self.restaurant == self.cafe || valid(self.restaurant, PlaceKind::Restaurant))
                && self.school.is_none_or(|id| valid(id, PlaceKind::School))
                && self.park.is_none_or(|id| valid(id, PlaceKind::ParkPlaza))
                && self
                    .bay_market
                    .is_none_or(|id| valid(id, PlaceKind::Supermarket)),
            "assignment references a missing or incompatible place"
        );
        Ok(())
    }
}

// Explicit wire labels keep the existing simulation enums free of archive
// dependencies and stable if a future version changes their declaration order.
#[derive(Serialize, Deserialize)]
#[serde(remote = "Occupation")]
enum Job {
    Executive,
    OfficeWorker,
    Cashier,
    BaristaChef,
    DeliveryDriver,
    NightShiftWorker,
    Student,
    Retiree,
    Homemaker,
    Unemployed,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AgeGroup")]
enum Age {
    Adult,
    Child,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "WealthTier")]
enum Tier {
    Affluent,
    MiddleClass,
    WorkingClass,
    StudentBudget,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "CitizenProfile", deny_unknown_fields)]
struct Profile {
    #[serde(rename = "w", with = "Tier")]
    wealth: WealthTier,
    #[serde(rename = "j", with = "Job")]
    occupation: Occupation,
    #[serde(rename = "a", with = "Age")]
    age_group: AgeGroup,
    #[serde(rename = "h")]
    household_id: u32,
    #[serde(rename = "p")]
    parent_id: Option<CitizenId>,
    #[serde(rename = "c")]
    child_id: Option<CitizenId>,
    #[serde(rename = "s")]
    school_place: Option<PlaceId>,
    #[serde(rename = "f")]
    favorite_park: Option<PlaceId>,
    #[serde(rename = "d")]
    has_dog: bool,
    #[serde(rename = "u")]
    is_unhoused: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Assignment {
    #[serde(rename = "i")]
    id: CitizenId,
    #[serde(rename = "w")]
    walker: u32,
    #[serde(rename = "p", with = "Profile")]
    profile: CitizenProfile,
    #[serde(rename = "a")]
    choices: Choices,
    #[serde(rename = "s")]
    shift: Option<PlaceId>,
}

impl Assignment {
    fn home(&self) -> PlaceId {
        if self.profile.is_unhoused {
            self.choices.park.unwrap_or(self.choices.home)
        } else {
            self.choices.home
        }
    }

    fn job_site(&self) -> Option<PlaceId> {
        let a = self.choices;
        match self.profile.occupation {
            Occupation::Cashier => Some(a.bay_market.unwrap_or(a.supermarket)),
            Occupation::BaristaChef if a.cafe != ID_NONE => Some(a.cafe),
            _ => None,
        }
    }

    fn check(&self, index: usize) -> Result<()> {
        let p = self.profile;
        ensure!(
            self.id as usize == index
                && self.walker == RESIDENT_WALKER_ID_BASE + self.id
                && p.household_id <= self.id
                && p.school_place == self.choices.school
                && p.favorite_park == self.choices.park
                && self.shift == self.job_site(),
            "inconsistent assignment for resident {index}"
        );
        match p.age_group {
            AgeGroup::Adult => ensure!(
                p.parent_id.is_none()
                    && p.child_id.is_none_or(|id| id == self.id + 1)
                    && (!p.is_unhoused
                        || p.occupation == Occupation::Unemployed && p.child_id.is_none())
                    && (p.occupation != Occupation::Cashier || self.choices.bay_market.is_some()),
                "invalid adult assignment for resident {index}"
            ),
            AgeGroup::Child => ensure!(
                p.parent_id == self.id.checked_sub(1)
                    && self.id > 0
                    && p.occupation == Occupation::Student
                    && p.child_id.is_none()
                    && !p.has_dog
                    && !p.is_unhoused,
                "invalid child assignment for resident {index}"
            ),
        }
        Ok(())
    }

    fn verify(&self, c: &Citizen) -> Result<()> {
        let a = self.choices;
        let work = if self.profile.age_group == AgeGroup::Child {
            a.school.unwrap_or(a.home)
        } else {
            a.work
        };
        ensure!(
            c.id == self.id
                && c.walker_id == self.walker
                && c.profile == self.profile
                && c.home_place == self.home()
                && c.work_place == work
                && c.favorite_supermarket == a.supermarket
                && c.favorite_cafe == a.cafe,
            "generated identity or address changed for resident {}",
            self.id
        );
        let mut shift = None;
        let mut work_seen = false;
        for block in &c.schedule {
            let expected = match block.place_kind {
                PlaceKind::Home => Some(self.home()),
                PlaceKind::Workplace => {
                    work_seen = true;
                    Some(a.work)
                }
                PlaceKind::Cafe => Some(a.cafe),
                PlaceKind::Restaurant => Some(a.restaurant),
                PlaceKind::Supermarket if block.is_cashier_shift => a.bay_market,
                PlaceKind::Supermarket => Some(a.supermarket),
                PlaceKind::School => a.school,
                PlaceKind::ParkPlaza => a.park,
                _ => None,
            };
            ensure!(
                expected == Some(block.place_id) && block.place_id != ID_NONE,
                "unexpected schedule destination for resident {}",
                self.id
            );
            if block.is_cashier_shift {
                ensure!(
                    shift.replace(block.place_id).is_none()
                        && matches!(
                            (c.profile.occupation, block.place_kind),
                            (Occupation::Cashier, PlaceKind::Supermarket)
                                | (Occupation::BaristaChef, PlaceKind::Cafe)
                        ),
                    "unexpected service shift for resident {}",
                    self.id
                );
            }
        }
        let office = matches!(
            self.profile.occupation,
            Occupation::OfficeWorker
                | Occupation::Executive
                | Occupation::DeliveryDriver
                | Occupation::NightShiftWorker
        );
        ensure!(
            !c.schedule.is_empty()
                && shift == self.shift
                && work_seen == (office && a.work != a.home),
            "missing or changed work shift for resident {}",
            self.id
        );
        Ok(())
    }
}

/// A contiguous, bounded prefix. The independent count makes a truncated
/// array an error even if the remaining records are individually valid.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assignments {
    version: u8,
    seed: u32,
    count: usize,
    rows: Vec<Assignment>,
}

impl Assignments {
    pub fn new(seed: u32) -> Self {
        Self {
            version: VERSION,
            seed,
            count: 0,
            rows: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn choices(&self, id: CitizenId) -> Option<Choices> {
        self.rows.get(id as usize).map(|r| r.choices)
    }

    pub fn occupation(&self, id: CitizenId) -> Option<Occupation> {
        self.rows.get(id as usize).map(|r| r.profile.occupation)
    }

    pub fn child(&self, id: CitizenId) -> Option<CitizenId> {
        self.rows.get(id as usize)?.profile.child_id
    }

    /// Replaying an existing index can only confirm it. New residents may
    /// append in generation order; a gap or changed record never overwrites.
    pub fn push(&mut self, c: &Citizen, choices: Choices) -> Result<()> {
        let index = c.id as usize;
        ensure!(
            self.count == self.rows.len() && index < MAX_PREFIX && index <= self.count,
            "assignment prefix gap or limit"
        );
        let row = Assignment {
            id: c.id,
            walker: c.walker_id,
            profile: c.profile,
            choices,
            shift: c
                .schedule
                .iter()
                .find(|b| b.is_cashier_shift)
                .map(|b| b.place_id),
        };
        row.check(index)?;
        row.verify(c)?;
        if let Some(old) = self.rows.get(index) {
            ensure!(*old == row, "changed assignment for resident {index}");
        } else {
            self.rows.push(row);
            self.count += 1;
        }
        Ok(())
    }

    /// Validate the entire sealed roster before any choice reaches the
    /// generator. Place IDs must be stable in the supplied catalog.
    pub fn validate(&self, seed: u32, places: &PlaceIndex) -> Result<()> {
        ensure!(
            self.version == VERSION
                && self.seed == seed
                && self.count == self.rows.len()
                && (1..=MAX_PREFIX).contains(&self.count),
            "invalid assignment version, seed or prefix"
        );
        let mut households = HashSet::new();
        for (i, row) in self.rows.iter().enumerate() {
            row.check(i)?;
            row.choices.validate(places)?;
            if row.profile.age_group == AgeGroup::Adult {
                ensure!(
                    households.insert(row.profile.household_id),
                    "duplicate household"
                );
                if let Some(id) = row.profile.child_id {
                    let child = self.rows.get(id as usize).context("truncated household")?;
                    ensure!(
                        child.profile.parent_id == Some(row.id)
                            && child.profile.household_id == row.profile.household_id
                            && child.profile.wealth == row.profile.wealth
                            && child.choices == row.choices,
                        "inconsistent child assignment"
                    );
                }
            } else {
                ensure!(
                    self.rows[i - 1].profile.child_id == Some(row.id),
                    "unbound child"
                );
            }
        }
        Ok(())
    }

    /// Verify the generated prefix before any daily enrollment or restore.
    /// Additional citizens are permitted but never substitute for missing IDs.
    pub fn verify(&self, citizens: &[Citizen]) -> Result<()> {
        ensure!(
            self.count == self.rows.len()
                && self.count <= citizens.len()
                && (1..=MAX_PREFIX).contains(&self.count),
            "incomplete generated assignment prefix"
        );
        for (i, row) in self.rows.iter().enumerate() {
            row.check(i)?;
            row.verify(&citizens[i])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        LifeSim, Network,
        cafe::tests::town_seed,
        stalls::{ParkingDims, StallRegistry},
    };
    use std::sync::Arc;

    fn town() -> (Network, LifeSim) {
        let (net, sample, _, _) = town_seed(0., 5);
        let mut life = LifeSim::new(
            sample.seed,
            sample.places,
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            sample.venues,
        );
        life.enable_vehicles = false;
        life.enable_social = false;
        (net, life)
    }

    fn original() -> (Network, LifeSim, Assignments) {
        let (net, mut life) = town();
        life.arm_assignments(Assignments::new(life.seed)).unwrap();
        life.populate_near(&net, [0., 0.], 300., 40, 0.);
        let pins = life.initial_assignments().unwrap().clone();
        assert_eq!(pins.len(), 40);
        pins.validate(life.seed, &life.places).unwrap();
        (net, life, pins)
    }

    #[test]
    fn appended_addresses_preserve_the_old_prefix_and_absent_choices() {
        let (net, old, pins) = original();
        let bytes = serde_json::to_vec(&pins).unwrap();
        assert!(bytes.len() < 16 * 1024);
        let decoded: Assignments = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, pins);
        let (_, mut next) = town();
        let catalog = Arc::make_mut(&mut next.places);
        let first_new = catalog.len() as u32;
        for kind in [
            PlaceKind::Home,
            PlaceKind::Workplace,
            PlaceKind::Cafe,
            PlaceKind::School,
            PlaceKind::ParkPlaza,
            PlaceKind::Supermarket,
            PlaceKind::Restaurant,
        ] {
            let mut place = catalog.get(1).unwrap().clone();
            place.building_id = format!("new-{kind:?}");
            place.kind = kind;
            place.door.pos = [0., 0.];
            catalog.push_place(place);
        }
        next.arm_assignments(decoded).unwrap();
        next.populate_near(&net, [0., 0.], 300., 64, 0.);
        let fresh = next.initial_assignments().unwrap();
        assert_eq!(fresh.len(), 64);
        assert_eq!(fresh.rows[..pins.len()], pins.rows);
        pins.verify(&next.citizens).unwrap();
        for (a, b) in old.citizens.iter().zip(&next.citizens) {
            assert_eq!(a.schedule, b.schedule);
            assert_eq!(a.pos, b.pos);
            assert_eq!(a.profile, b.profile);
            assert_eq!(a.favorite_supermarket, ID_NONE);
            assert!(a.profile.school_place.is_none() && a.profile.favorite_park.is_none());
        }
        assert!(next.citizens[40..].iter().any(|c| {
            c.profile.school_place.is_some_and(|p| p >= first_new)
                && c.favorite_supermarket >= first_new
                && c.favorite_supermarket != ID_NONE
        }));
    }

    #[test]
    fn a_changed_biography_or_actual_service_site_cannot_rewrite_the_prefix() {
        let (_, mut life, mut pins) = original();
        let index = life
            .citizens
            .iter()
            .position(|c| c.profile.occupation == Occupation::BaristaChef)
            .expect("town must include an actual cafe shift");
        let mut cafe = life.places.get(0).unwrap().clone();
        cafe.building_id = "other-cafe".into();
        let different = Arc::make_mut(&mut life.places).push_place(cafe);
        let c = &mut life.citizens[index];
        let site = c.schedule.iter_mut().find(|b| b.is_cashier_shift).unwrap();
        site.place_id = different;
        assert!(pins.verify(&life.citizens).is_err());
        let previous = pins.clone();
        assert!(
            pins.push(&life.citizens[index], pins.choices(index as u32).unwrap())
                .is_err()
        );
        assert_eq!(pins, previous);
        let mut wrong = previous.clone();
        wrong.rows[index].profile.occupation = Occupation::OfficeWorker;
        assert!(wrong.validate(life.seed, &life.places).is_err());
        let mut wrong = previous.clone();
        wrong.rows[index].choices.home = different;
        assert!(wrong.validate(life.seed, &life.places).is_err());
    }

    #[test]
    fn incomplete_prefixes_and_unbound_children_fail_closed() {
        let (_, life, pins) = original();
        assert!(pins.verify(&life.citizens[..39]).is_err());
        assert!(pins.validate(life.seed + 1, &life.places).is_err());
        let mut truncated = pins.clone();
        truncated.rows.pop();
        assert!(truncated.validate(life.seed, &life.places).is_err());
        let mut unknown = pins.clone();
        unknown.version += 1;
        assert!(unknown.validate(life.seed, &life.places).is_err());
        let mut orphan = pins.clone();
        let child = orphan
            .rows
            .iter_mut()
            .find(|r| r.profile.age_group == AgeGroup::Child)
            .expect("town must include a linked child");
        child.profile.parent_id = None;
        assert!(orphan.validate(life.seed, &life.places).is_err());
        let mut gap = Assignments::new(life.seed);
        assert!(
            gap.push(&life.citizens[2], pins.choices(2).unwrap())
                .is_err()
        );
        assert!(gap.is_empty());
    }
}
