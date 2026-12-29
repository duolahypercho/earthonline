//! Optional process-to-process continuity for the existing outing cohort.
use super::*;
use crate::{
    behavior::CitizenDrives,
    cafe::decision::restart::Balance,
    life::carts::pack::inventory::{Inventory, Provenance},
    social::{RelationKind, RelationshipEdge},
};
use std::collections::HashSet;

#[derive(Serialize, Deserialize)]
#[serde(remote = "CitizenDrives", deny_unknown_fields)]
struct DriveFields {
    energy: f32,
    hunger: f32,
    rain_discomfort: f32,
    stress: f32,
    curiosity: f32,
    schedule_pressure: f32,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(transparent)]
struct Drives(#[serde(with = "DriveFields")] CitizenDrives);

#[derive(Serialize, Deserialize)]
#[serde(remote = "RelationKind")]
enum Kind {
    Stranger,
    Acquaintance,
    Neighbor,
    Coworker,
    Friend,
    Family,
    Rival,
    Enemy,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    id: u32,
    drives: Option<Drives>,
    cafe: Option<Balance>,
    #[serde(default,skip_serializing_if = "Vec::is_empty")]
    cafe_receipts: Vec<crate::cafe::CafeReceipt>,
    #[serde(default,skip_serializing_if = "Option::is_none")]
    phone: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    work_case: Option<crate::life::work_case::Saved>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    household: Option<crate::life::HouseholdState>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Relationship {
    a: u32,
    b: u32,
    #[serde(with = "Kind")]
    kind: RelationKind,
    affinity: f32,
    familiarity: f32,
    grievance: f32,
    // A seeded relationship may never have had an observed encounter.
    #[serde(default, deserialize_with = "crate::life::saved_number::optional")]
    age_s: Option<f64>,
}

impl Relationship {
    fn capture(a: u32, b: u32, edge: RelationshipEdge, now: f64) -> Result<Self> {
        let age_s =
            (edge.last_interaction_s != f64::NEG_INFINITY).then_some(now - edge.last_interaction_s);
        let saved = Self {
            a,
            b,
            kind: edge.kind,
            affinity: edge.affinity,
            familiarity: edge.familiarity,
            grievance: edge.grievance,
            age_s,
        };
        saved.edge(now)?;
        Ok(saved)
    }

    fn edge(&self, now: f64) -> Result<RelationshipEdge> {
        ensure!(
            (-1. ..=1.).contains(&self.affinity)
                && (0. ..=1.).contains(&self.familiarity)
                && (0. ..=1.).contains(&self.grievance)
                && self
                    .age_s
                    .is_none_or(|age| age.is_finite() && age >= 0. && (now - age).is_finite()),
            "invalid resident relationship"
        );
        Ok(RelationshipEdge {
            kind: self.kind,
            affinity: self.affinity,
            familiarity: self.familiarity,
            grievance: self.grievance,
            last_interaction_s: self.age_s.map_or(f64::NEG_INFINITY, |age| now - age),
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Continuity {
    residents: Vec<State>,
    relationships: Vec<Relationship>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inventory: Option<Inventory>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inventory_provenance: Option<Vec<Provenance>>,
}

impl Continuity {
    pub(super) fn has_inventory(&self) -> bool {
        self.inventory.is_some()
    }

    pub(super) fn check_inventory_version(&self, modern: bool) -> Result<()> {
        ensure!(self.inventory_provenance.is_some() == modern
            && (!modern || self.inventory.is_some()), "incomplete inventory snapshot");
        Ok(())
    }

    pub(super) fn has_household(&self, id: u32) -> bool {
        self.residents.iter().any(|s| s.id == id && s.household.is_some())
    }

    pub(super) fn capture(life: &LifeSim, cohort: &[u32], now: f64) -> Result<Self> {
        let mut residents = Vec::with_capacity(cohort.len());
        let mut relationships = Vec::new();
        let mut ids = cohort.to_vec();
        ids.sort_unstable();
        ids.push(PLAYER_ACTOR_ID);
        for (i, &id) in ids.iter().take(cohort.len()).enumerate() {
            residents.push(State {
                id,
                drives: life.behavior.drives_of(id).map(Drives),
                cafe: life.saved_balance(id, now),
                cafe_receipts: life.cafe_receipts(id).to_vec(),
                phone: life.personal_phone(id),
                work_case: life.saved_work_case(id)?,
                household: life.saved_household(id)?,
            });
            for &other in &ids[i + 1..] {
                if let Some(&edge) = life.social.graph.get(id, other) {
                    relationships.push(Relationship::capture(id, other, edge, now)?);
                }
            }
        }
        let inventory = life.saved_inventory()?;
        let inventory_provenance = inventory.as_ref().map(|i| i.provenance(life)).transpose()?;
        let data = Self {
            residents,
            relationships,
            inventory,
            inventory_provenance,
        };
        data.validate(life, cohort, now, false)?;
        Ok(data)
    }

    pub(super) fn validate(
        &self,
        life: &LifeSim,
        cohort: &[u32],
        now: f64,
        restoring: bool,
    ) -> Result<()> {
        ensure!(
            now.is_finite() && self.residents.len() == cohort.len(),
            "invalid continuity cohort"
        );
        life.check_handset_cohort(cohort)?;
        let mut ids = HashSet::new();
        let mut walkers = HashSet::new();
        for state in &self.residents {
            ensure!(
                cohort.contains(&state.id) && state.id < PLAYER_ACTOR_ID && ids.insert(state.id),
                "unknown or duplicate continuity resident"
            );
            let mut matches = life.citizens.iter().filter(|c| c.id == state.id);
            let resident = matches.next().context("missing continuity resident")?;
            ensure!(
                matches.next().is_none() && walkers.insert(resident.walker_id),
                "duplicate live resident identity"
            );
            if let Some(Drives(d)) = state.drives {
                ensure!(
                    [
                        d.energy,
                        d.hunger,
                        d.rain_discomfort,
                        d.stress,
                        d.curiosity,
                        d.schedule_pressure
                    ]
                    .into_iter()
                    .all(|v| (0. ..=1.).contains(&v)),
                    "invalid resident drives"
                );
            }
            ensure!(state.cafe_receipts.is_empty() || state.cafe.is_some(), "receipt without café account");
            // Validate historical buildings before applying any balance. The
            // live room may arrive later, and its slot is local to this run.
            life.check_cafe_receipts(state.id, &state.cafe_receipts, now)?;
            life.check_work_case(state.id, state.work_case)?;
            if let Some(phone)=state.phone {
                life.check_handset_owner(state.id,phone)?;
            } else {
                ensure!(life.personal_phone(state.id).is_none(),"refusing to discard an equipped phone");
            }
            if restoring {
                life.check_balance(state.id, state.cafe, now)?;
                life.check_household(state.id, state.household)?;
                ensure!(
                    life.behavior
                        .drives_of(state.id)
                        .is_none_or(|d| state.drives.as_ref().is_some_and(|s| s.0 == d)),
                    "different resident drives"
                );
            } else if let Some(cafe) = state.cafe {
                cafe.validate()?;
            }
        }
        let accounts: Vec<_> = self.residents.iter().filter_map(|s| s.household).collect();
        life.check_inventory(self.inventory.as_ref(), self.inventory_provenance.as_deref(), &accounts)?;
        let mut pairs = HashSet::new();
        for relation in &self.relationships {
            let (a, b) = (relation.a, relation.b);
            ensure!(
                a < b
                    && ids.contains(&a)
                    && (ids.contains(&b) || b == PLAYER_ACTOR_ID)
                    && pairs.insert((a, b)),
                "unbound or duplicate relationship"
            );
            let edge = relation.edge(now)?;
            if restoring && let Some(current) = life.social.graph.get(a, b) {
                // Deterministic roster seeds may be replaced, but never a
                // different relationship that has already had an encounter.
                ensure!(
                    *current == edge
                        || (current.last_interaction_s == f64::NEG_INFINITY
                            && current.grievance == 0.),
                    "different resident relationship"
                );
            }
        }
        Ok(())
    }

    pub(super) fn check_settled_date(&self,anchor:Option<calendar::Anchor>)->Result<()> {
        for row in &self.residents {
            if let Some(h)=row.household {
                h.validate_settled_day(anchor.map_or(i64::MIN,|a|a.day),anchor.map_or(-1.,|a|a.hour))?;
            }
        }
        Ok(())
    }
    pub(super) fn apply(self, life: &mut LifeSim, now: f64) {
        for state in self.residents {
            if state.phone.is_some() {
                life.bind_handset(state.id).expect("validated personal item");
            }
            if let Some(case) = state.work_case {
                life.restore_work_case(state.id, case);
            }
            if let Some(Drives(drives)) = state.drives {
                life.behavior.restore_drives(state.id, drives);
            }
            if let Some(household) = state.household {
                let index = life
                    .citizens
                    .iter()
                    .position(|c| c.id == state.id)
                    .expect("validated resident");
                life.restore_household(index, household);
            }
            if let Some(balance) = state.cafe {
                let index = life
                    .citizens
                    .iter()
                    .position(|c| c.id == state.id)
                    .expect("validated resident");
                life.restore_balance(index, balance, now);
                life.restore_cafe_receipts(state.id,state.cafe_receipts);
            }
        }
        if let Some(inventory) = self.inventory {
            life.restore_inventory(inventory, self.inventory_provenance);
        }
        for relation in self.relationships {
            life.social.graph.set_edge(
                relation.a,
                relation.b,
                relation.edge(now).expect("validated edge"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cafe_history_restores_once_before_the_room_streams() {
        let (_, mut source, venue, at) = crate::cafe::tests::town_seed(9., 5);
        let id = source.citizens[0].id;
        assert!(source.set_cafe_balance(id, 600));
        let mut data = Continuity::capture(&source, &[id], 0.).unwrap();
        data.residents[0].cafe_receipts.push(crate::cafe::CafeReceipt {
            serial: 1,
            guest: id,
            worker: source.citizens[1].id,
            venue,
            building_id: Some(source.venues.get(venue).unwrap().building_id.clone()),
            object: crate::interaction::belonging(id, crate::interaction::Use::Carry),
            item: crate::cafe::MenuItem::Espresso,
            ordered_s: 1.,
            paid_s: 2.,
            price_cents: 300,
            before_cents: 900,
            after_cents: 600,
            ready_s: None,
            handover_s: None,
            pickup_s: None,
            sips_s: Vec::new(),
        });
        let bytes = serde_json::to_vec(&data).unwrap();
        let (_, mut fresh, _, _) = crate::cafe::tests::town_seed(9., 5);
        fresh.venues = crate::venues::VenueRegistry::new();
        let before = fresh.resident_balance_cents(id);
        let mut invalid: Continuity = serde_json::from_slice(&bytes).unwrap();
        invalid.residents[0].cafe_receipts[0].building_id = Some("office".into());
        assert!(invalid.validate(&fresh, &[id], 0., true).is_err());
        assert_eq!(fresh.resident_balance_cents(id), before);
        assert!(fresh.cafe_receipts(id).is_empty());

        data.validate(&fresh, &[id], 0., true).unwrap();
        data.apply(&mut fresh, 0.);
        assert_eq!(fresh.resident_balance_cents(id), Some(600));
        assert_eq!(fresh.cafe_receipts(id).len(), 1);
        assert_eq!(fresh.cafe_receipt_venue(&fresh.cafe_receipts(id)[0]), None);
        let room = fresh.venues.register(crate::cafe::tests::record().layout("cafe", "Corner", &at));
        assert_eq!(fresh.cafe_receipt_venue(&fresh.cafe_receipts(id)[0]), Some(room));
        let saved = Continuity::capture(&fresh, &[id], 0.).unwrap();
        assert_eq!(serde_json::to_vec(&saved).unwrap(), bytes);
        assert_eq!(fresh.resident_balance_cents(id), Some(600));
        assert_eq!(fresh.cafe_diagnostics().payments, 0);
    }
}
