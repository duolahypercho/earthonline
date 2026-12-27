//! Additional walking speeds, slope and stair motion, carried objects
//! and street activities. Controlled by `--no-corridor-life`.
use crate::motion::{Family, GaitKind};
use eo_sim::output::HeldPropKind;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Command-line kill switch (`eo-app --no-corridor-life`) restoring prior output.
pub const SWITCH: &str = "--no-corridor-life";
/// Positive override switch (`eo-app --corridor-life`).
pub const SWITCH_ON: &str = "--corridor-life";

// 0 = read CLI args, 1 = forced off, 2 = forced on (for deterministic unit tests).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Zero-allocation deterministic `splitmix64` unit float in `[0, 1)` keyed by
/// `(walker_id, domain_salt)` for hot-loop per-walker street-life rolls.
#[inline]
fn city_hash_unit(walker_id: u32, salt: u64) -> f64 {
    let mut z = (u64::from(walker_id)).wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(salt);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    // Top 53 bits -> uniform [0, 1) f64.
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Force corridor street-life enhancements on or off (primarily for tests).
pub fn set_enabled(on: bool) {
    OVERRIDE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Clear any test override and fall back to CLI flags.
pub fn clear_override() {
    OVERRIDE.store(0, Ordering::Relaxed);
}

/// Whether corridor street-life enhancements are enabled (`--no-corridor-life`
/// turns them off; defaults to on when neither flag is passed).
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| {
                let mut on = true;
                for arg in std::env::args() {
                    if arg == SWITCH {
                        on = false;
                    } else if arg == SWITCH_ON {
                        on = true;
                    }
                }
                on
            })
        }
    }
}

// ------------------------------------------------------------------ Slope & stair locomotion math

/// Minimum positive ground grade (rise / run, 8%) that engages uphill walk posture
/// and pace reduction.
pub const UPHILL_GRADE_MIN: f32 = 0.08;
/// Minimum negative ground grade (-8%) that engages back-braced downhill walk posture.
pub const DOWNHILL_GRADE_MIN: f32 = -0.08;
/// Tobler-inspired uphill slowing coefficient (`pace_factor = 1 / (1 + k * grade)`).
/// At +18% Russian Hill grade this gives ~0.755x; at +24% ~0.698x.
pub const UPHILL_PACE_K: f32 = 1.80;
/// Gentle downhill pacing moderation on steep descents (`grade < -0.08`).
pub const DOWNHILL_PACE_K: f32 = 0.65;

/// Walking pace multiplier on terrain of `grade` (`dy / ds`, positive = uphill).
/// Flat ground returns `1.0`; steep SF uphill blocks slow naturally (~0.68-0.82x);
/// steep descents moderate cadence slightly (~0.85-0.95x) for controlled footing.
pub fn slope_pace_factor(grade: f32) -> f32 {
    if !grade.is_finite() {
        return 1.0;
    }
    if grade > 0.04 {
        (1.0 / (1.0 + UPHILL_PACE_K * (grade - 0.04))).clamp(0.55, 1.0)
    } else if grade < -0.06 {
        (1.0 / (1.0 + DOWNHILL_PACE_K * (-grade - 0.06))).clamp(0.78, 1.0)
    } else {
        1.0
    }
}

/// Classify a sampled street slope grade (`dy / ds`) into an uphill or downhill
/// `GaitKind` when steep enough to alter posture; `None` on gentle/flat streets.
pub fn classify_slope_gait(grade: f32) -> Option<GaitKind> {
    if !grade.is_finite() {
        return None;
    }
    if grade >= UPHILL_GRADE_MIN {
        Some(GaitKind::UphillWalk)
    } else if grade <= DOWNHILL_GRADE_MIN {
        Some(GaitKind::DownhillWalk)
    } else {
        None
    }
}

// ------------------------------------------------------------------ Citywide SF everyday life

/// Deterministic everyday San Francisco handheld prop assignment for ambient
/// simulated walkers on ANY SF street when `--corridor-life` is active.
///
/// Keyed stably on `walker_id` (zero frame-to-frame flicker) with gentle district
/// awareness: Downtown / Financial District / Nob Hill leans slightly more toward
/// briefcases and coffee cups, while neighborhood commercial streets & parks lean
/// toward coffee cups, shopping/grocery bags, and phones. Leaves ~50% free-handed
/// for natural Vicon walk variety and neighborhood dog walkers.
pub fn everyday_walker_prop(walker_id: u32, world_x: f64, world_z: f64) -> Option<HeldPropKind> {
    let r = city_hash_unit(walker_id, 0x517c_c1b7_2722_0a95);
    let inv = 1.0 / eo_data::groundscale::scale().max(1e-6);
    let (rx, rz) = (world_x * inv, world_z * inv);
    let is_downtown = (400.0..=2350.0).contains(&rx) && (-2100.0..=-850.0).contains(&rz);
    if is_downtown {
        if r < 0.18 {
            Some(HeldPropKind::CoffeeCup)
        } else if r < 0.34 {
            Some(HeldPropKind::Briefcase)
        } else if r < 0.43 {
            Some(HeldPropKind::GroceryBag)
        } else if r < 0.53 {
            Some(HeldPropKind::Phone)
        } else {
            None
        }
    } else if r < 0.16 {
        Some(HeldPropKind::CoffeeCup)
    } else if r < 0.31 {
        Some(HeldPropKind::GroceryBag)
    } else if r < 0.38 {
        Some(HeldPropKind::Briefcase)
    } else if r < 0.49 {
        Some(HeldPropKind::Phone)
    } else {
        None
    }
}

/// Whether a free-handed outdoor ambient sidewalk walker deterministically walks
/// a leashed French bulldog (~6.5% of free-handed solo walkers citywide).
#[inline]
pub fn everyday_dog_walker(walker_id: u32) -> bool {
    city_hash_unit(walker_id, 0x94d0_49bb_1331_11eb) < 0.065
}

/// Citywide standing/waiting pose family for ambient pedestrians when `--corridor-life`
/// is active: turns generic idle loops into realistic SF sidewalk moments (crosswalk
/// waiting, phone browsing/calls, social talk/listen, occasional view admiring).
#[inline]
pub fn everyday_standing_family(walker_id: u32, activity: u16, flags: u32, has_phone: bool) -> Family {
    if flags & eo_sim::output::FLAG_KERB_WAIT as u32 != 0 {
        if has_phone {
            return Family::PhoneBrowse;
        }
        return Family::Wait;
    }
    match activity {
        1 => {
            if has_phone {
                Family::PhoneBrowse
            } else {
                Family::Wait
            }
        }
        2 if walker_id % 2 == 0 => Family::Talk,
        2 => Family::Listen,
        3 => {
            if city_hash_unit(walker_id, 0xbf58_476d_1ce4_e5b9) < 0.52 {
                Family::Call
            } else {
                Family::PhoneBrowse
            }
        }
        _ => {
            let r = city_hash_unit(walker_id, 0x6c62_272e_07bb_0142);
            if has_phone {
                if r < 0.65 { Family::PhoneBrowse } else { Family::Call }
            } else if r < 0.32 {
                Family::Wait
            } else if r < 0.46 {
                Family::Point
            } else if r < 0.56 {
                Family::Photo
            } else {
                Family::Idle
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_pace_reduces_uphill_and_moderates_steep_downhill() {
        assert!((slope_pace_factor(0.0) - 1.0).abs() < 1e-6);
        let up_18 = slope_pace_factor(0.18);
        let up_25 = slope_pace_factor(0.25);
        assert!(up_18 < 0.85 && up_18 > 0.70, "18% uphill pace factor should be ~0.80, got {up_18}");
        assert!(up_25 < up_18, "steeper uphill must be slower");
        let dn_20 = slope_pace_factor(-0.20);
        assert!(dn_20 < 0.96 && dn_20 > 0.82, "20% downhill should moderate slightly, got {dn_20}");
    }

    #[test]
    fn classify_slope_gait_thresholds() {
        assert_eq!(classify_slope_gait(0.0), None);
        assert_eq!(classify_slope_gait(0.05), None);
        assert_eq!(classify_slope_gait(-0.05), None);
        assert_eq!(classify_slope_gait(0.12), Some(GaitKind::UphillWalk));
        assert_eq!(classify_slope_gait(-0.14), Some(GaitKind::DownhillWalk));
    }

    #[test]
    fn citywide_everyday_props_dogs_and_standing_families_are_balanced() {
        let s = eo_data::groundscale::scale();
        let (mut dt_brief, mut nb_bag, mut coffee, mut phone, mut none, mut dogs) = (0, 0, 0, 0, 0, 0);
        for id in 0..400u32 {
            match everyday_walker_prop(id, 1050.0 * s, -1100.0 * s) {
                Some(HeldPropKind::Briefcase) => dt_brief += 1,
                Some(HeldPropKind::CoffeeCup) => coffee += 1,
                Some(HeldPropKind::Phone) => phone += 1,
                None => {
                    none += 1;
                    if everyday_dog_walker(id) {
                        dogs += 1;
                    }
                }
                _ => {}
            }
            if everyday_walker_prop(id, -190.0 * s, 1900.0 * s) == Some(HeldPropKind::GroceryBag) {
                nb_bag += 1;
            }
        }
        assert!(dt_brief >= 35, "downtown should carry briefcases, got {dt_brief}");
        assert!(nb_bag >= 35, "neighborhood streets should carry shopping bags, got {nb_bag}");
        assert!(coffee >= 40, "SF streets should carry coffee cups, got {coffee}");
        assert!(phone >= 20, "SF streets should include phone walkers, got {phone}");
        assert!(none >= 140, "half of walkers stay free-handed, got {none}");
        assert!(dogs >= 4 && dogs <= 35, "natural dog-walker share expected, got {dogs}");

        assert_eq!(everyday_standing_family(1, 0, eo_sim::output::FLAG_KERB_WAIT as u32, false), Family::Wait);
        assert_eq!(everyday_standing_family(1, 0, eo_sim::output::FLAG_KERB_WAIT as u32, true), Family::PhoneBrowse);
        assert_eq!(everyday_standing_family(2, 2, 0, false), Family::Talk);
        assert_eq!(everyday_standing_family(3, 2, 0, false), Family::Listen);
    }
}