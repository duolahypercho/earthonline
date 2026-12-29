//! A restart restores the resident's account, never a live venue claim.
use super::*;
use anyhow::{Result, ensure};
use serde::Deserialize;

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Balance {
    balance_cents: u32,
    fatigue: f32,
    hunger: f32,
    social_need: f32,
    cooldown_s: f64,
}

impl Balance {
    fn read(account: &Account, now: f64) -> Self {
        let d = &account.decision;
        Self {
            balance_cents: d.balance_cents,
            fatigue: d.fatigue,
            hunger: d.hunger,
            social_need: d.social_need,
            cooldown_s: (account.available_at - now).max(0.),
        }
    }

    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            [self.fatigue, self.hunger, self.social_need]
                .into_iter()
                .all(|v| (0. ..=1.).contains(&v))
                && (0. ..=1500.).contains(&self.cooldown_s),
            "invalid resident cafe account"
        );
        Ok(())
    }

    fn matches(self, current: Self) -> bool {
        self.balance_cents == current.balance_cents
            && self.fatigue == current.fatigue
            && self.hunger == current.hunger
            && self.social_need == current.social_need
            && (self.cooldown_s - current.cooldown_s).abs() < 1e-6
    }
}

impl LifeSim {
    pub(crate) fn resident_clock(&self) -> f64 {
        self.last_time
            .max(self.cafe_decisions.last_tick.unwrap_or(0.))
    }

    pub(crate) fn residents_have_ticked(&self) -> bool {
        self.cafe_decisions.last_tick.is_some()
    }

    pub(crate) fn check_resident_checkpoint(&self, citizen: &Citizen) -> Result<()> {
        let id = citizen.id;
        // A fresh district can recreate the home station, never a live trip.
        ensure!(self.cycle_checkpoint(citizen), "return the bicycle and rider home before saving");
        ensure!(self.park_checkpoint(citizen), "return the car and driver home before saving");
        ensure!(!self.food_guest(id), "resolve the dining room order before saving");
        ensure!(!self.spatial_resting(id), "finish the chair rest and exit before saving");
        ensure!(!self.meal_in_progress(id), "resident is still eating");
        ensure!(self.kitchen_action(id).is_none(), "resident has unfinished food preparation");
        let book = &self.cafe_decisions;
        let account = book.accounts.get(&id).or_else(|| book.dormant.get(&id));
        ensure!(
            account.is_none_or(|a| !a.active
                && a.suspended_pickup.is_none()
                && !(a.paid && citizen.held_prop == HeldPropKind::CoffeeCup)),
            "resident has an unfinished cafe visit"
        );
        ensure!(
            !self
                .venues
                .all()
                .iter()
                .filter_map(|v| v.counter.as_ref())
                .any(|counter| {
                    counter.at_till == Some(id)
                        || counter
                            .ordered
                            .iter()
                            .chain(&counter.making)
                            .chain(&counter.ready)
                            .any(|cup| cup.guest == id)
                }),
            "resident holds an open cafe ticket"
        );
        ensure!(
            !matches!(
                citizen.leg,
                CitizenLeg::InVenue {
                    stage: VenueStage::CheckoutQueue
                        | VenueStage::CheckoutRegister
                        | VenueStage::CafeWait
                        | VenueStage::CafePickup
                        | VenueStage::CafeSitDown
                        | VenueStage::CafeSeated
                        | VenueStage::CafeStandUp,
                    ..
                }
            ) && !self.interactions.contacts().any(|claim| {
                matches!(
                    claim.action,
                    Use::Pay | Use::Collect | Use::SetDown | Use::Carry
                ) && (claim.occupant == Some(id)
                    || claim.reserved == Some(id)
                    || claim.waiting.contains(&id))
            }),
            "resident has an unfinished transaction or meal"
        );
        Ok(())
    }

    pub(crate) fn saved_balance(&self, id: u32, now: f64) -> Option<Balance> {
        let book = &self.cafe_decisions;
        book.accounts
            .get(&id)
            .or_else(|| book.dormant.get(&id))
            .map(|a| Balance::read(a, now))
    }

    pub(crate) fn check_balance(&self, id: u32, saved: Option<Balance>, now: f64) -> Result<()> {
        if let Some(balance) = saved {
            balance.validate()?;
        }
        ensure!(
            !self.cafe_decisions.has_active_visit(id)
                && !self.cafe_decisions.dormant.contains_key(&id)
                && self
                    .saved_balance(id, now)
                    .is_none_or(|a| saved.is_some_and(|s| s.matches(a))),
            "resident already has a different cafe account"
        );
        Ok(())
    }

    pub(crate) fn restore_balance(&mut self, index: usize, saved: Balance, now: f64) {
        let citizen = &self.citizens[index];
        let account = self.cafe_decisions.account(citizen, index, self.seed);
        account.decision.balance_cents = saved.balance_cents;
        account.decision.fatigue = saved.fatigue;
        account.decision.hunger = saved.hunger;
        account.decision.social_need = saved.social_need;
        account.checked_at = now;
        account.reconsider_at = now;
        account.available_at = now + saved.cooldown_s;
        account.observed_needs = self.behavior.drives_of(citizen.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_requires_settled_sales_and_preserves_ordinary_rest_and_desk_time() {
        let (_, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let id = life.citizens[0].id;
        life.enable_planner(crate::world_mind::WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        life.set_outing_residents(&[id]).unwrap();
        let path = std::env::temp_dir().join(format!(
            "eo-cafe-checkpoint-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        life.set_cafe_balance(id, 325);
        life.save_resident_memory(&path).unwrap();
        let previous = std::fs::read(&path).unwrap();
        let account = life.cafe_decisions.accounts.get_mut(&id).unwrap();
        account.active = true;
        account.paid = true;
        assert!(life.save_resident_memory(&path).is_err());
        assert!(life.load_resident_memory(&path).is_err());
        life.cafe_decisions
            .accounts
            .get_mut(&id)
            .unwrap()
            .finish(0.);
        let counter = life.venues.get_mut(vid).unwrap().counter.as_mut().unwrap();
        counter.ready.push(Cup {
            guest: id,
            milk: false,
        });
        assert!(life.save_resident_memory(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), previous);
        life.venues
            .get_mut(vid)
            .unwrap()
            .counter
            .as_mut()
            .unwrap()
            .take(id);
        for stage in [VenueStage::HomeRest, VenueStage::LeisureSeat] {
            life.citizens[0].leg = CitizenLeg::InVenue {
                venue_id: vid,
                place_id: life.citizens[0].home_place,
                stage,
                nav_path: vec![],
                nav_idx: 0,
                slot_id: None,
                dwell_s: 5.,
                shelves_left: 0,
                checkout_lane: None,
            };
            life.citizens[0].held_prop = HeldPropKind::None;
            life.save_resident_memory(&path).unwrap();
        }
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 325);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn first_tick_keeps_prior_sips_and_only_applies_new_drive_changes() {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let id = life.citizens[0].id;
        let drives = CitizenDrives {
            energy: 0.4,
            hunger: 0.8,
            ..Default::default()
        };
        life.behavior.restore_drives(id, drives);
        let saved = Balance {
            balance_cents: 325,
            hunger: 0.21,
            fatigue: 0.25,
            social_need: 0.41,
            cooldown_s: 120.,
        };
        life.restore_balance(0, saved, 86400.);
        life.sync_cafe_mode(86400.);
        let account = life.cafe_decisions.accounts.get_mut(&id).unwrap();
        account.update_needs(&life.citizens[0], Some(drives), 9., 86400.);
        assert!(saved.matches(Balance::read(account, 86400.)));
        assert!(!account.active && !account.paid && account.sips_left == 0);
        let changed = CitizenDrives {
            energy: 0.5,
            hunger: 0.7,
            ..drives
        };
        account.update_needs(&life.citizens[0], Some(changed), 9., 86400.);
        let reduced = Balance::read(account, 86400.);
        assert!((reduced.hunger - 0.11).abs() < 1e-6);
        assert!((reduced.fatigue - 0.15).abs() < 1e-6);
        account.update_needs(&life.citizens[0], Some(changed), 9., 86400.);
        assert!(reduced.matches(Balance::read(account, 86400.)));
    }
}
