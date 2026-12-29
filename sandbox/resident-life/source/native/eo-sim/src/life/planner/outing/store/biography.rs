//! Stable simulated attributes only. The enclosing identity binds the actor,
//! walker, household and addresses. The snapshot already binds the seed.
use crate::life::{AgeGroup, CitizenProfile, Occupation, WealthTier};
use serde::{Deserialize, Deserializer, Serialize};

/// The compact array stores job, age group, wealth, parent, child, school,
/// dog ownership and housing status. Codes are independent of enum order.
#[derive(Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Biography(u8, u8, u8, Option<u32>, Option<u32>, Option<u32>, bool, bool);

impl Biography {
    pub(super) fn capture(profile: CitizenProfile) -> Self {
        let job = match profile.occupation {
            Occupation::Executive => 0,
            Occupation::OfficeWorker => 1,
            Occupation::Cashier => 2,
            Occupation::BaristaChef => 3,
            Occupation::DeliveryDriver => 4,
            Occupation::NightShiftWorker => 5,
            Occupation::Student => 6,
            Occupation::Retiree => 7,
            Occupation::Homemaker => 8,
            Occupation::Unemployed => 9,
        };
        let age = match profile.age_group {
            AgeGroup::Adult => 0,
            AgeGroup::Child => 1,
        };
        let wealth = match profile.wealth {
            WealthTier::Affluent => 0,
            WealthTier::MiddleClass => 1,
            WealthTier::WorkingClass => 2,
            WealthTier::StudentBudget => 3,
        };
        Self(
            job, age, wealth, profile.parent_id, profile.child_id, profile.school_place,
            profile.has_dog, profile.is_unhoused,
        )
    }
}

/// An absent field is the legacy format. An explicit null is malformed.
pub(super) fn present<'de, D: Deserializer<'de>>(input: D) -> Result<Option<Biography>, D::Error> {
    Biography::deserialize(input).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{life::LifeSim, world_mind::WorldMindConfig};
    use eo_data::places::PlaceKind;
    use serde_json::Value;
    use std::{fs, path::PathBuf};

    fn cohort() -> (LifeSim, [u32; 2]) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let worker = life.citizens.iter().find(|c| {
            c.profile.age_group == AgeGroup::Adult
                && c.schedule.iter().any(|b| b.place_kind == PlaceKind::Workplace)
        }).unwrap();
        let other = life.citizens.iter().find(|c| {
            c.id != worker.id && c.profile.age_group == AgeGroup::Adult
                && c.profile.parent_id.is_none()
        }).unwrap();
        let ids = [worker.id, other.id];
        life.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        )).unwrap();
        life.planner_limits(0, 10.);
        life.set_outing_residents(&ids).unwrap();
        (life, ids)
    }

    fn saved() -> (PathBuf, [u32; 2]) {
        let path = std::env::temp_dir().join(format!(
            "eo-biography-{}-{:?}.json", std::process::id(), std::thread::current().id()
        ));
        let (mut life, ids) = cohort();
        assert!(life.set_cafe_balance(ids[0], 321));
        life.save_resident_memory(&path).unwrap();
        (path, ids)
    }

    #[test]
    fn changing_a_job_age_or_family_rejects_the_entire_cohort_before_restoring_cash() {
        let (path, ids) = saved();
        for change in 0..4 {
            let (mut life, _) = cohort();
            let profile = &mut life.citizens.iter_mut().find(|c| c.id == ids[1]).unwrap().profile;
            match change {
                0 => profile.occupation = if profile.occupation == Occupation::Cashier {
                    Occupation::Student
                } else {
                    Occupation::Cashier
                },
                1 => profile.age_group = AgeGroup::Child,
                2 => profile.parent_id = Some(ids[0]),
                _ => profile.child_id = Some(u32::MAX - 5),
            }
            assert!(life.load_resident_memory(&path).is_err(), "change {change}");
            assert!(life.cafe_decision(ids[0]).is_none());
            assert!(life.citizen_drives(ids[0]).is_none());
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_changed_shift_survives_restoration_without_replacing_the_live_schedule() {
        let (path, ids) = saved();
        let (mut life, _) = cohort();
        let c = life.citizens.iter_mut().find(|c| c.id == ids[0]).unwrap();
        let shift = c.schedule.iter_mut().find(|b| b.place_kind == PlaceKind::Workplace).unwrap();
        shift.start_hour += 0.01;
        let schedule = c.schedule.clone();
        life.load_resident_memory(&path).unwrap();
        assert_eq!(life.citizens.iter().find(|c| c.id == ids[0]).unwrap().schedule, schedule);
        assert_eq!(life.resident_balance_cents(ids[0]), Some(321));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn legacy_biographies_upgrade_together_and_partial_or_null_records_are_rejected() {
        let (path, ids) = saved();
        let mut old: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let records = old["residents"].as_array_mut().unwrap();
        records[0]["identity"]["biography"] = Value::Null;
        fs::write(&path, serde_json::to_vec(&old).unwrap()).unwrap();
        let (mut life, _) = cohort();
        assert!(life.load_resident_memory(&path).is_err());
        old["residents"][0]["identity"].as_object_mut().unwrap().remove("biography");
        fs::write(&path, serde_json::to_vec(&old).unwrap()).unwrap();
        assert!(life.load_resident_memory(&path).is_err());
        old["residents"][1]["identity"].as_object_mut().unwrap().remove("biography");
        fs::write(&path, serde_json::to_vec(&old).unwrap()).unwrap();
        life.load_resident_memory(&path).unwrap();
        assert_eq!(life.resident_balance_cents(ids[0]), Some(321));
        life.save_resident_memory(&path).unwrap();
        let upgraded: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert!(upgraded["residents"].as_array().unwrap().iter().all(|r| {
            let bio = &r["identity"]["biography"];
            bio.is_array() && bio.to_string().len() <= 64
        }));
        fs::remove_file(path).unwrap();
    }
}
