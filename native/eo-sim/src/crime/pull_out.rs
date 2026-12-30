//! (`--car-pull-out`) What a driver does when someone comes to take the car.
//! Read from who they are (personality, age) and where they are, never rolled
//! again: the same person in the same spot does the same thing every time.
//! Children, and cars with a child in them, are never a target.

use super::CrimeCitizenProfile;
use crate::behavior::ExtendedPersonality;
use crate::social::Personality;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);
/// `--car-pull-out`, told by eo-agents' own switch.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// At the door.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorReaction {
    GiveUp,
    HoldOn,
    FightBack,
    LockDoor,
    DriveOff,
}

/// Once out on the road.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aftermath {
    Run,
    CallForHelp,
    Confront,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Spot {
    pub engine_running: bool,
    pub lane_clear: bool,
    pub armed: bool,
}

/// No car with a child in it is a target.
pub fn may_target(occupants: &[CrimeCitizenProfile]) -> bool {
    !occupants.iter().any(CrimeCitizenProfile::is_child)
}

/// The personality of a traffic driver the simulation does not follow as a
/// resident: fixed by the car's key, so it is the same driver every time.
pub fn unnamed_driver(key: u64) -> CrimeCitizenProfile {
    const SEED: u32 = 0x5ea7;
    let id = (key as u32) ^ ((key >> 32) as u32);
    let base = Personality::for_citizen(id, SEED);
    CrimeCitizenProfile {
        personality: ExtendedPersonality::for_citizen(id, SEED, base),
        ..Default::default()
    }
}

/// The driver just pulled out loses their balance for this long: a few quick
/// steps away from whoever did it, before turning on them or running.
pub const STAGGER_S: f64 = 1.1;
pub const STAGGER_MPS: f64 = 1.3;

/// Their speed away from the car `timer_s` after they are on their own feet.
pub fn stagger_mps(timer_s: f64) -> Option<f64> {
    (timer_s < STAGGER_S).then(|| STAGGER_MPS * (1.0 - 0.5 * (timer_s / STAGGER_S)))
}

/// `None` when this person must not be targeted at all.
pub fn react(driver: CrimeCitizenProfile, spot: Spot) -> Option<(DoorReaction, Aftermath)> {
    if driver.is_child() {
        return None;
    }
    let p = driver.personality;
    let (courage, temper, patience) = (p.courage, p.base.volatility, p.base.patience);
    let frail = driver.is_vulnerable();
    let can_leave = spot.engine_running && spot.lane_clear;
    let door = if spot.armed || frail {
        DoorReaction::GiveUp
    } else if courage >= 0.60 && temper >= 0.60 {
        DoorReaction::FightBack
    } else if can_leave && courage >= 0.35 && patience < 0.50 {
        DoorReaction::DriveOff
    } else if courage < 0.45 && patience >= 0.60 {
        DoorReaction::LockDoor
    } else if courage >= 0.45 {
        DoorReaction::HoldOn
    } else {
        DoorReaction::GiveUp
    };
    let after = if !frail && !spot.armed && courage >= 0.60 && temper >= 0.55 {
        Aftermath::Confront
    } else if courage < 0.40 && p.base.sociability < 0.60 {
        Aftermath::Run
    } else {
        Aftermath::CallForHelp
    };
    Some((door, after))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::AgeGroup;

    fn driver(courage: f32, temper: f32, patience: f32) -> CrimeCitizenProfile {
        let mut d = CrimeCitizenProfile::default();
        d.personality.courage = courage;
        d.personality.base.volatility = temper;
        d.personality.base.patience = patience;
        d
    }

    #[test]
    fn pull_out_reaction_is_fixed_by_who_the_driver_is() {
        let still = Spot::default();
        let go = Spot { engine_running: true, lane_clear: true, armed: false };
        assert_eq!(react(driver(0.8, 0.8, 0.5), go).unwrap().0, DoorReaction::FightBack);
        assert_eq!(react(driver(0.5, 0.3, 0.2), go).unwrap().0, DoorReaction::DriveOff);
        assert_eq!(react(driver(0.5, 0.3, 0.2), still).unwrap().0, DoorReaction::HoldOn);
        assert_eq!(react(driver(0.3, 0.3, 0.8), still).unwrap().0, DoorReaction::LockDoor);
        assert_eq!(react(driver(0.2, 0.3, 0.2), still).unwrap().0, DoorReaction::GiveUp);
        for key in 0..200u64 {
            assert_eq!(react(unnamed_driver(key), go), react(unnamed_driver(key), go));
            assert!(!unnamed_driver(key).is_child());
        }
        // Every reaction turns up on a street of drivers.
        let mut seen: Vec<_> = (0..2000).filter_map(|k| react(unnamed_driver(k), if k % 2 == 0 { go } else { still })).map(|r| r.0).collect();
        seen.sort_by_key(|r| *r as u8);
        seen.dedup();
        assert_eq!(seen.len(), 5, "{seen:?}");
    }

    #[test]
    fn pull_out_victim_staggers_then_is_their_own() {
        assert!(stagger_mps(0.0).unwrap() > 1.2);
        assert!(stagger_mps(1.0).unwrap() > 0.5);
        assert_eq!(stagger_mps(STAGGER_S), None);
    }

    #[test]
    fn pull_out_never_on_children() {
        let child = CrimeCitizenProfile { age_group: AgeGroup::Child, ..Default::default() };
        assert_eq!(react(child, Spot::default()), None);
        assert!(!may_target(&[CrimeCitizenProfile::default(), child]));
        assert!(may_target(&[CrimeCitizenProfile::default()]));
    }
}
