//! Realistic corridor street life (`--no-corridor-life`): curated everyday
//! San Francisco clothing & skin lighting-parity calibration, slope/stair gait
//! classification and pace scaling, and curated SF avatar pools for The
//! Embarcadero, Market Street, Russian Hill, and Filbert Steps.
//!
//! Kill switch: `--no-corridor-life` disables all corridor-life enhancements
//! (atlas calibration, slope/stair/carry locomotion cycles, slope-aware feeding,
//! and curated corridor pedestrian activities in `eo-app`), cleanly restoring
//! previous output and cache keys.

use crate::library::Library;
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

// ------------------------------------------------------------------ Human color & lighting parity

/// Broadened YCbCr skin detector covering pale through deep-melanin skin tones
/// on Rocketbox body atlases while keeping khaki/beige/olive cloth out of the
/// skin shading band (`PP_SKIN_BAND`). Inputs are sRGB in `[0, 1]`.
pub fn skin_like_broad(r: f32, g: f32, b: f32) -> bool {
    let (r255, g255, b255) = (r * 255.0, g * 255.0, b * 255.0);
    let y = 0.299 * r255 + 0.587 * g255 + 0.114 * b255;
    let cb = 128.0 - 0.168736 * r255 - 0.331264 * g255 + 0.5 * b255;
    let cr = 128.0 + 0.5 * r255 - 0.418688 * g255 - 0.081312 * b255;
    let min_rg = if y < 80.0 { 3.5 } else { 7.0 };
    let min_gb = if y < 80.0 { 2.0 } else { 4.0 };
    // Reject yellow-khaki fabrics where (g - b) dominates (r - g); human skin is warm-rosy.
    let rg = r255 - g255;
    let gb = g255 - b255;
    (28.0..=236.0).contains(&y)
        && (76.0..=125.0).contains(&cb)
        && (136.0..=172.0).contains(&cr)
        && rg > min_rg
        && gb > min_gb
        && rg >= gb * 0.62
}

/// Calibrate linear-light Rocketbox garment albedo for physically plausible
/// outdoor San Francisco sunlight and cool sky-shadow parity:
/// - Softly compresses oversaturated synthetic garment chroma while keeping
///   authentic athletic accents (crimson/royal-blue jackets, coral tops) natural.
/// - Applies a smooth reflectance knee above `0.42` linear (ceiling `~0.62`) so
///   white shirts never blow out chalky against sunlit concrete and sandstone.
/// - Lifts crushed near-zero dark cloth slightly (`>= 0.016` linear) so navy
///   jackets, charcoal coats, and dark denim retain fold depth in cool building shade.
pub fn calibrate_cloth_albedo(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);

    // 1. Softly tame excessive synthetic chroma while preserving natural SF hues
    //    (75-85% muted matte neutrals + 15-25% realistic garment accents).
    let sat = if max_c > 1e-4 { (max_c - min_c) / max_c } else { 0.0 };
    let desat = if sat > 0.38 {
        ((sat - 0.38) / 0.62).clamp(0.0, 1.0) * 0.28
    } else {
        0.0
    };
    let mut cr = r + (lum - r) * desat;
    let mut cg = g + (lum - g) * desat;
    let mut cb = b + (lum - b) * desat;

    // 2. Physical fabric reflectance range: soft highlight knee (0.42 -> ~0.62)
    //    and readable matte dark floor (~0.016 linear) for cool SF shadows.
    let lum2 = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
    let target_lum = if lum2 > 0.42 {
        0.42 + 0.20 * ((lum2 - 0.42) / 0.30).tanh()
    } else if lum2 < 0.024 {
        0.014 + lum2 * (0.010 / 0.024)
    } else {
        lum2
    };
    if lum2 > 1e-5 {
        let s = target_lum / lum2;
        cr *= s;
        cg *= s;
        cb *= s;
    } else {
        cr = target_lum;
        cg = target_lum;
        cb = target_lum;
    }
    // Slight cool-neutral grounding on very bright whites so they match outdoor daylight.
    if target_lum > 0.46 {
        let w = ((target_lum - 0.46) / 0.16).clamp(0.0, 1.0) * 0.04;
        cr *= 1.0 - w * 0.5;
        cg *= 1.0 - w * 0.2;
    }
    [cr.clamp(0.012, 0.66), cg.clamp(0.012, 0.66), cb.clamp(0.012, 0.66)]
}

/// Subtle linear-light skin calibration removing Rocketbox's slight studio
/// green-yellow cast and taming specularly baked skin highlights while preserving
/// full melanin diversity from very fair to deep brown.
pub fn calibrate_skin_albedo(rgb: [f32; 3]) -> [f32; 3] {
    let mut r = rgb[0].max(0.0) * 1.012;
    let mut g = rgb[1].max(0.0) * 0.982;
    let mut b = rgb[2].max(0.0) * 0.992;
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if lum > 0.48 {
        let target = 0.48 + 0.18 * ((lum - 0.48) / 0.28).tanh();
        let s = target / lum;
        r *= s;
        g *= s;
        b *= s;
    }
    [r.clamp(0.010, 0.70), g.clamp(0.008, 0.66), b.clamp(0.006, 0.64)]
}

/// Derive subtle fabric-fold cavity AO (`[0.78, 1.0]`) and matte cloth roughness
/// (`[0.82, 0.92]`) from calibrated linear cloth albedo and tangent normal.
///
/// The returned roughness stays strictly inside `eo-render`'s `PP_CLOTH_BAND`
/// (`[0.75, 0.95)`) with generous margin for BC1 6-bit green quantization so
/// cloth sheen and skin/hair material classification stay 100% accurate.
pub fn cloth_micro_ao_and_roughness(rgb_lin: [f32; 3], normal: [f32; 3]) -> (f32, f32) {
    let nz = normal[2].clamp(0.0, 1.0);
    let slope = (1.0 - nz).clamp(0.0, 1.0);
    let lum = (0.2126 * rgb_lin[0] + 0.7152 * rgb_lin[1] + 0.0722 * rgb_lin[2]).clamp(0.0, 1.0);
    // Creases where the normal tilts away from flat + dark folds receive gentle cavity AO.
    let dark_w = (1.0 - (lum / 0.28).clamp(0.0, 1.0)) * 0.06;
    let ao = (1.0 - slope * 0.42 - dark_w).clamp(0.78, 1.0);
    // Darker wool/denim/cotton jackets are slightly rougher (~0.91); lighter knit/windbreakers (~0.83).
    let rough = (0.915 - lum * 0.16 + slope * 0.04).clamp(0.82, 0.92);
    (ao, rough)
}

// ------------------------------------------------------------------ Curated SF avatar pools

/// Whether a Rocketbox avatar ID fits everyday San Francisco street attire
/// (excludes formal/traditional robes, neon graphic hoodies, high-chroma party
/// outfits, and reserved sports uniforms so SF corridors match real street-life
/// wardrobe diversity: ~75-85% muted matte neutrals + 15-25% natural accents).
pub fn is_everyday_sf_avatar(name: &str) -> bool {
    !matches!(
        name,
        "female-adult-03"
            | "female-adult-06"
            | "female-adult-10"
            | "female-adult-12"
            | "male-adult-04"
            | "male-adult-06"
            | "male-adult-15"
            | "male-adult-19"
            | "male-adult-21"
    ) && !name.starts_with("sports-")
}

/// Athletic joggers / runners along The Embarcadero waterfront: verified pool
/// avatars wearing athletic hoodies, track jackets, tees, shorts, and sneakers
/// (muted matte SF neutrals with occasional realistic athletic accents; zero
/// neon prints, swimwear, or sports uniforms).
pub const SF_JOGGER_AVATARS: &[&str] = &[
    "male-adult-17",   // royal blue/white sporty zip hoodie + sneakers
    "female-adult-08", // heather grey active tee + sneakers
    "male-adult-09",   // charcoal athletic tee + jeans/pants + sneakers
    "female-adult-17", // sage/teal athletic tee + light pants + sneakers
    "male-adult-10",   // crimson track jacket + dark athletic pants + sneakers
    "female-adult-09", // navy casual active top + white-sole sneakers
    "male-adult-01",   // striped tee + khaki shorts + sneakers
    "female-adult-01", // muted coral active top + casual pants
];

/// Market Street / Financial District weekday commuters: smart-casual jackets,
/// office shirts, blazers, coats, and everyday denim/neutrals.
pub const SF_COMMUTER_AVATARS: &[&str] = &[
    "business-female-01",
    "business-male-02",
    "female-adult-08",
    "business-male-04",
    "business-female-02",
    "male-adult-07",
    "business-male-01",
    "female-adult-15",
    "business-female-03",
    "male-adult-09",
    "business-male-05",
    "female-adult-13",
    "business-female-04",
    "male-adult-13",
    "business-male-03",
    "female-adult-04",
    "male-adult-02",
    "business-male-06",
    "female-adult-07",
    "male-adult-11",
    "business-male-07",
    "female-adult-11",
    "male-adult-16",
    "female-adult-09",
];

/// Everyday San Francisco neighborhood & waterfront attire: natural matte
/// jackets, hoodies, denim, knit sweaters, earth tones, dark neutrals, plus
/// occasional muted burgundy/coral/teal accents (strictly excluding formal
/// office skirts and traditional robes).
pub const SF_CASUAL_AVATARS: &[&str] = &[
    "female-adult-08", // heather grey tee + blue jeans
    "male-adult-07",   // dark casual jacket + blue jeans
    "female-adult-04", // brown jacket/cardigan + olive pants
    "male-adult-09",   // charcoal/black tee + blue jeans + sneakers
    "female-adult-15", // slate-blue shirt + dark pants
    "male-adult-11",   // olive casual shirt + blue jeans
    "female-adult-07", // warm brown jacket + blue jeans
    "male-adult-13",   // grey sweater + blue jeans
    "male-adult-18",   // heather grey knit henley + charcoal pants + sneakers
    "male-adult-02",   // warm beige polo + dark pants
    "female-adult-13", // charcoal knit top + blue jeans
    "male-adult-16",   // slate-blue tee + blue jeans
    "female-adult-11", // muted casual jacket + dark pants
    "male-adult-05",   // tan jacket + olive shirt + dark pants
    "female-adult-17", // sage/teal tee + jeans
    "male-adult-20",   // brown casual tee + dark jeans
    "female-adult-01", // muted coral top + blue jeans
    "male-adult-10",   // burgundy/crimson track jacket + dark pants
    "female-adult-09", // navy/denim casual + sneakers
    "male-adult-14",   // olive jacket + khaki pants
    "female-adult-02", // casual neutral sweater + pants
    "male-adult-08",   // light blue shirt + dark jeans
    "female-adult-14", // casual neutral cardigan + jeans
    "male-adult-12",   // denim casual + sneakers
    "female-adult-05", // soft muted top + blue jeans
    "male-adult-03",   // casual jacket + pants
    "wood-male-01",    // everyday workwear plaid/denim
];

/// Resolve a curated avatar name list into `(pool_index, model_id)` pairs from `lib`.
/// Falls back to the full street pool only if none of the curated IDs were cooked.
pub fn resolve_avatar_pool(lib: &Library, names: &[&str]) -> Vec<(usize, u32)> {
    let mut out = Vec::with_capacity(names.len());
    for &wanted in names {
        if let Some((pool_idx, &model_id)) = lib
            .meta
            .people_models
            .iter()
            .enumerate()
            .find(|&(_, &m)| lib.meta.model_names.get(m as usize).map(String::as_str) == Some(wanted))
        {
            out.push((pool_idx, model_id));
        }
    }
    if out.is_empty() {
        out = lib.meta.people_models.iter().copied().enumerate().collect();
    }
    out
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
    fn cloth_calibration_caps_chalky_whites_lifts_blacks_and_keeps_roughness_band() {
        // Blown-out pure white shirt (linear 0.92) compresses smoothly below 0.65.
        let white = calibrate_cloth_albedo([0.92, 0.92, 0.92]);
        let wl = 0.2126 * white[0] + 0.7152 * white[1] + 0.0722 * white[2];
        assert!(wl < 0.63 && wl > 0.50, "white shirt calibrated luma={wl:.3}");

        // Crushed black jacket (linear 0.002) lifts softly for cool-shadow readability.
        let black = calibrate_cloth_albedo([0.002, 0.002, 0.003]);
        assert!(black[0] >= 0.012 && black[0] <= 0.025, "dark jacket luma lifted softly: {black:?}");

        // Saturated neon red tamed slightly while remaining clearly red.
        let red = calibrate_cloth_albedo([0.85, 0.02, 0.02]);
        assert!(red[0] > red[1] * 4.0, "accent hue preserved: {red:?}");
        assert!(red[1] > 0.02, "excess synthetic chroma compressed slightly: {red:?}");

        // Roughness stays strictly inside `eo-render`'s PP_CLOTH_BAND = [0.75, 0.95) across all cloth inputs.
        for rgb in [white, black, red, [0.15, 0.18, 0.22], [0.45, 0.42, 0.38]] {
            for nz in [0.4f32, 0.75, 0.95, 1.0] {
                let (ao, rough) = cloth_micro_ao_and_roughness(rgb, [0.0, (1.0 - nz * nz).max(0.0).sqrt(), nz]);
                assert!((0.78..=1.0).contains(&ao), "ao={ao}");
                assert!(
                    (0.80..=0.93).contains(&rough),
                    "cloth roughness {rough} must stay safely inside PP_CLOTH_BAND [0.75, 0.95)"
                );
            }
        }
    }

    #[test]
    fn skin_detector_covers_fair_to_deep_melanin_and_rejects_khaki() {
        // Fair, olive, medium brown, and deep melanin skin tones in sRGB [0,1].
        assert!(skin_like_broad(0.86, 0.69, 0.57), "fair skin");
        assert!(skin_like_broad(0.71, 0.52, 0.39), "olive/tan skin");
        assert!(skin_like_broad(0.49, 0.33, 0.24), "medium-deep skin");
        assert!(skin_like_broad(0.28, 0.18, 0.13), "deep melanin skin");
        // Reject denim, olive jacket, charcoal, and bright khaki/yellow.
        assert!(!skin_like_broad(0.18, 0.27, 0.42), "blue denim rejected");
        assert!(!skin_like_broad(0.32, 0.34, 0.24), "olive jacket rejected");
        assert!(!skin_like_broad(0.12, 0.12, 0.13), "charcoal rejected");
        assert!(!skin_like_broad(0.78, 0.74, 0.56), "khaki pants rejected");
    }

    #[test]
    fn curated_pools_and_everyday_filter_exclude_neon_and_robe_outliers() {
        for &id in SF_JOGGER_AVATARS
            .iter()
            .chain(SF_COMMUTER_AVATARS.iter())
            .chain(SF_CASUAL_AVATARS.iter())
        {
            assert!(is_everyday_sf_avatar(id), "curated SF pool contains excluded outlier {id}");
        }
        for outlier in [
            "female-adult-03",
            "female-adult-12",
            "male-adult-04",
            "male-adult-19",
            "male-adult-21",
            "male-adult-15",
            "female-adult-10",
            "sports-male-01",
        ] {
            assert!(!is_everyday_sf_avatar(outlier), "outlier {outlier} must be filtered");
        }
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
