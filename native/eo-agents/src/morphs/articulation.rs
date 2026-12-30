//! Convert a continuously blended speech track to a single set of controls.
//! The jaw carries the lower teeth. The same lip shapes are reused for
//! articulation and emotion, so a clip never needs 14 more mesh streams.

use super::*;

// jaw, funnel, pucker, stretch, lower roll, upper lift, lower drop, lip seal.
// Values are fractions of the actor's range. Silence preserves authored motion.
const SPEECH: [[f32; 8]; VI_U + 1] = [
    [0.; 8],
    [0.00, 0.00, 0.20, 0.00, 0.04, 0.00, 0.00, 1.00], // bilabial
    [0.06, 0.00, 0.00, 0.03, 0.88, 0.23, 0.00, 0.00], // labiodental
    [0.10, 0.02, 0.00, 0.05, 0.05, 0.15, 0.08, 0.00],
    [0.13, 0.00, 0.00, 0.17, 0.00, 0.14, 0.13, 0.00],
    [0.24, 0.09, 0.00, 0.04, 0.00, 0.11, 0.08, 0.00],
    [0.06, 0.49, 0.16, 0.00, 0.00, 0.24, 0.12, 0.00],
    [0.03, 0.00, 0.00, 0.40, 0.00, 0.21, 0.29, 0.00],
    [0.07, 0.00, 0.00, 0.19, 0.05, 0.08, 0.08, 0.00],
    [0.15, 0.30, 0.21, 0.00, 0.00, 0.04, 0.03, 0.00],
    [0.54, 0.03, 0.00, 0.09, 0.00, 0.35, 0.24, 0.00], // open
    [0.28, 0.00, 0.00, 0.61, 0.00, 0.21, 0.17, 0.00],
    [0.10, 0.00, 0.00, 0.87, 0.00, 0.25, 0.22, 0.00], // spread
    [0.36, 0.90, 0.16, 0.00, 0.00, 0.02, 0.05, 0.00],
    [0.12, 0.26, 0.80, 0.00, 0.00, 0.02, 0.00, 0.00], // rounded
];

/// Resolve one imported head before copying its current and previous pose
/// to the GPU. Never apply this matrix to a rig with authored speech keys.
pub fn articulate_portrait(w: &mut [f32]) {
    if w.len() < HERO_MORPH_COUNT {
        return;
    }
    let mut mix = [0.; 8];
    let mut sum = 0.;
    for (key, &v) in SPEECH.iter().zip(w.iter()).skip(1) {
        let v = v.clamp(0., 1.);
        sum += v;
        for (m, &coeff) in mix.iter_mut().zip(key) {
            *m += coeff * v;
        }
    }
    let [jaw, funnel, pucker, spread, roll, lift, drop, seal] = mix.map(|v| v / sum.max(1.));
    // Full bilabial contact takes precedence over the decaying previous
    // phone. Normalizing the two together can leave a visible tongue tip.
    let seal = seal.max(w[VI_PP]).max(w[AK_MOUTH_CLOSE]).clamp(0., 1.);
    // The controller also supplies an opening envelope. Do not drive the
    // same jaw twice. Consonants can override the generic opening.
    let direct = w[AK_JAW_OPEN];
    let contact = (w[VI_PP] + w[VI_FF] + w[VI_SS] + w[VI_CH]).clamp(0., 1.);
    w[AK_JAW_OPEN] = jaw.max(direct * (1. - contact)).min(1.) * (1. - seal);
    w[AK_MOUTH_FUNNEL] = w[AK_MOUTH_FUNNEL].max(funnel);
    w[AK_MOUTH_PUCKER] = w[AK_MOUTH_PUCKER].max(pucker);
    w[AK_MOUTH_ROLL_LOWER] = w[AK_MOUTH_ROLL_LOWER].max(roll);
    // The tip moves toward the upper incisors on dental consonants.
    // Leave room for the strip of enamel ahead of it.
    let tip = 0.24 * w[VI_TH] + 0.072 * w[VI_DD] + 0.054 * w[VI_NN];
    w[AK_TONGUE_OUT] = w[AK_TONGUE_OUT].max(tip.min(0.24)) * (1. - seal);
    let front = w[AK_JAW_FORWARD].max(0.16 * w[AK_MOUTH_PUCKER]);
    w[AK_JAW_FORWARD] = front * (1. - seal);
    let drift = w[AK_JAW_LEFT] - w[AK_JAW_RIGHT];
    w[AK_JAW_LEFT] = drift.clamp(0., 1.);
    w[AK_JAW_RIGHT] = (-drift).clamp(0., 1.);
    // Keep opposites from tearing the commissures during a track change.
    let round = (w[AK_MOUTH_FUNNEL] + w[AK_MOUTH_PUCKER]).max(1.);
    w[AK_MOUTH_FUNNEL] /= round;
    w[AK_MOUTH_PUCKER] /= round;
    // The speech envelope raises both shapes for a rounded vowel. Keep its
    // total drive, but let the phone mix distinguish an open O from a tight U.
    let vowels = (w[VI_O] + w[VI_U]).clamp(0., 1.);
    let authored = funnel + pucker;
    if vowels > 0. && authored > 0. {
        let total = w[AK_MOUTH_FUNNEL] + w[AK_MOUTH_PUCKER];
        let shift = vowels * (total * (funnel / authored) - w[AK_MOUTH_FUNNEL]);
        w[AK_MOUTH_FUNNEL] += shift;
        w[AK_MOUTH_PUCKER] -= shift;
    }
    // Cover both incisal edges on rounded vowels. A following lip seal
    // releases the corrective without overriding a stronger authored pose.
    // The lower rim covers more enamel as the jaw opens for O.
    let cover = vowels * (1. - seal);
    let spread_o = w[VI_O].clamp(0., 1.) * (1. - seal);
    // A smiling corner retracts the inner lip toward the upper incisors.
    // Ease its competing speech roll, preserving any stronger authored roll.
    let left = w[AK_MOUTH_SMILE_L].clamp(0., 1.);
    let right = w[AK_MOUTH_SMILE_R].clamp(0., 1.);
    let pull = 0.65 * left.max(right) + 0.35 * left.min(right);
    let roll_upper = (0.44 * cover + 0.17 * spread_o) * (1. - 0.70 * pull);
    w[AK_MOUTH_ROLL_UPPER] = w[AK_MOUTH_ROLL_UPPER].max(roll_upper);
    // Ease the lower rim in as the jaw opens. A full shrug at the
    // onset of a tight U crowds the opposing inner lip.
    let tight_u = w[VI_U].clamp(0., 1.);
    let shrug_lower = 0.64 * spread_o + (0.07 + 0.10 * tight_u) * (cover - spread_o);
    // On the open vowel, keep the lower rim near its moving incisors
    // while the upper rim lifts independently to expose the fixed crowns.
    // A shared rim control cannot follow a strongly one-sided smile.
    // Let the following rounding or closure take over early in a blend.
    let balance = (1. - 2. * (left - right).abs()).max(0.);
    let aa = w[VI_AA].clamp(0., 1.);
    let release = (1. - 12. * seal).max(0.) * (1. - 4. * vowels).max(0.);
    let open = aa * balance * release;
    // Let the funnel carry the lip forward as the smiling corners release.
    // Limit this addition to the unused part of the rounded shape budget.
    let rounding = 1.2 * aa * vowels * (1. - vowels) * (pull / 0.4).min(1.);
    // At full corner pull a partial AA can tuck the inner lip behind
    // the incisor. Retain the forward component as the jaw takes up.
    let tension = 0.35 * aa * (1. - aa) * ((pull - 0.8) * 5.).max(0.) * (1. - vowels);
    let forward = (rounding + tension) * (1. - seal);
    let room = (1. - w[AK_MOUTH_FUNNEL] - w[AK_MOUTH_PUCKER]).max(0.);
    let travel = forward.min(room);
    w[AK_MOUTH_FUNNEL] += travel;
    // The funnel also opens the lips; retain lower cover during that motion.
    let lower = shrug_lower.max(0.60 * open) + travel;
    w[AK_MOUTH_SHRUG_LOWER] = w[AK_MOUTH_SHRUG_LOWER].max(lower.min(1.));
    w[AK_MOUTH_SHRUG_UPPER] = w[AK_MOUTH_SHRUG_UPPER].max(0.20 * open);
    for i in 0..2 {
        w[AK_MOUTH_STRETCH_L + i] = w[AK_MOUTH_STRETCH_L + i].max(spread);
        w[AK_MOUTH_PRESS_L + i] = w[AK_MOUTH_PRESS_L + i].max(seal);
        w[AK_MOUTH_UPPER_UP_L + i] = w[AK_MOUTH_UPPER_UP_L + i].max(lift) * (1. - seal);
        w[AK_MOUTH_LOWER_DOWN_L + i] = w[AK_MOUTH_LOWER_DOWN_L + i].max(drop) * (1. - seal);
    }
}

// As the open vowel gives way to rounding, the corner has to travel
// forward before the lips can close. The eased curve also handles a
// rounded phone releasing back into AA.
fn rounded_pull(aa: f32, vowels: f32) -> f32 {
    let progress = (2. * vowels * (1. + 1.25 * (2. * aa).min(1.))).min(1.);
    progress * progress * (3. - 2. * progress)
}

/// Couple a spontaneous smile to the orbital part of the expression. Keep
/// either side independent and preserve the stronger authored expression.
pub fn couple_expression(w: &mut [f32]) {
    couple_portrait_expression(w, false);
}

/// Paired heads carry the blink but lack independent orbital squint shapes.
pub fn couple_portrait_expression(w: &mut [f32], sparse_lids: bool) {
    if w.len() < HERO_MORPH_COUNT {
        return;
    }
    let vowels = (w[VI_O] + w[VI_U]).clamp(0., 1.);
    let seal = w[VI_PP].max(w[AK_MOUTH_CLOSE]).clamp(0., 1.);
    let overlap = rounded_pull(w[VI_AA].clamp(0., 1.), vowels) * (1. - seal);
    for i in 0..2 {
        let smile = w[AK_MOUTH_SMILE_L + i].clamp(0., 1.);
        // Couple the smile after articulation. A stronger lift already
        // present in the performance takes the available excursion first.
        // This keeps a laugh distinct and respects a bilabial seal.
        let upper = &mut w[AK_MOUTH_UPPER_UP_L + i];
        let lift = 0.25 * (1. - seal) - 0.06 * overlap;
        *upper += (lift - *upper).max(0.) * smile;
        let wide = w[AK_EYE_WIDE_L + i].clamp(0., 1.);
        let strength = smile * (1. - wide);
        // A vowel can open the jaw as far as a laugh. Only the controller
        // knows whether this is a laugh, so keep speech out of the smile.
        if sparse_lids {
            // Follow the smile with a small amount of upper lid travel.
            // A deeper blink or downward glance takes priority.
            let rest = 0.10 * strength;
            w[AK_EYE_BLINK_L + i] = w[AK_EYE_BLINK_L + i].max(rest);
        }
        let lid = 1. - w[AK_EYE_BLINK_L + i].clamp(0., 1.);
        let contraction = (1.09 * strength * lid).min(1.);
        w[AK_CHEEK_SQUINT_L + i] = w[AK_CHEEK_SQUINT_L + i].max(contraction);
        // Keep the authored blink in charge of contact. The lower lid and
        // upper lid must reach the same edge even on a smiling or surprised face.
        w[AK_EYE_WIDE_L + i] = wide * lid;
        w[AK_EYE_SQUINT_L + i] = w[AK_EYE_SQUINT_L + i].max(0.40 * strength) * lid;
        w[AK_MOUTH_DIMPLE_L + i] = w[AK_MOUTH_DIMPLE_L + i].max(0.065 * strength);
        w[AK_NOSE_SNEER_L + i] = w[AK_NOSE_SNEER_L + i].max(0.069 * strength);
        // Corner pull opposes the inward and forward excursion of a
        // rounded mouth. Reserve the original smile for the cheeks and
        // lids, then ease each lip toward its measured travel budget.
        let budget = 0.04;
        let rounded_smile = smile * budget / (smile + budget);
        w[AK_MOUTH_SMILE_L + i] += overlap * (rounded_smile - smile);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_transition_shares_lip_travel_without_changing_the_endpoints() {
        for phone in [VI_O, VI_U] {
            let pose = |vowel: f32, smile: f32| {
                let mut w = [0.; HERO_MORPH_WEIGHTS];
                w[VI_AA] = 1. - vowel;
                w[phone] = vowel;
                w[AK_MOUTH_SMILE_L] = smile;
                w[AK_MOUTH_SMILE_R] = smile;
                articulate_portrait(&mut w);
                couple_portrait_expression(&mut w, true);
                w
            };
            let open = pose(0., 0.42);
            let middle = pose(0.1, 0.42);
            let rounded = pose(1., 0.42);
            let unsmiling = pose(0.1, 0.);
            assert_eq!(open[AK_MOUTH_SMILE_L], 0.42);
            assert!(open[AK_MOUTH_SMILE_L] > middle[AK_MOUTH_SMILE_L]);
            assert!(middle[AK_MOUTH_SMILE_L] > rounded[AK_MOUTH_SMILE_L]);
            assert!(middle[AK_MOUTH_SHRUG_UPPER] > 0.);
            assert!(middle[AK_MOUTH_SHRUG_UPPER] < open[AK_MOUTH_SHRUG_UPPER]);
            assert!(middle[AK_MOUTH_FUNNEL] > unsmiling[AK_MOUTH_FUNNEL]);
            assert!(middle[AK_MOUTH_FUNNEL] + middle[AK_MOUTH_PUCKER] <= 1.);
            assert_eq!(unsmiling[AK_JAW_OPEN], middle[AK_JAW_OPEN]);
            assert_eq!(middle[AK_CHEEK_SQUINT_L], open[AK_CHEEK_SQUINT_L]);
            assert_eq!(middle[AK_EYE_BLINK_L], open[AK_EYE_BLINK_L]);
            assert_eq!(rounded[AK_MOUTH_SHRUG_UPPER], 0.);
        }
    }

    #[test]
    fn partial_aa_full_smile_uses_available_forward_travel() {
        let pose = |aa, smile, close| {
            let mut w = [0.; HERO_MORPH_WEIGHTS];
            w[VI_AA] = aa;
            w[AK_MOUTH_SMILE_L] = smile;
            w[AK_MOUTH_SMILE_R] = smile;
            w[VI_PP] = close;
            articulate_portrait(&mut w);
            w
        };
        let plain = pose(0.25, 0., 0.);
        let stressed = pose(0.25, 1., 0.);
        assert!(stressed[AK_MOUTH_FUNNEL] > plain[AK_MOUTH_FUNNEL]);
        assert_eq!(stressed[AK_JAW_OPEN], plain[AK_JAW_OPEN]);
        assert_eq!(stressed[AK_MOUTH_SMILE_L], 1.);
        assert_eq!(pose(1., 1., 0.)[AK_MOUTH_FUNNEL], pose(1., 0., 0.)[AK_MOUTH_FUNNEL]);
        assert_eq!(pose(0.25, 1., 1.)[AK_MOUTH_SHRUG_LOWER], 0.);
    }

    #[test]
    fn aa_shrug_tracks_the_vowel_and_releases_at_contact() {
        let pose = |vowel, seal, authored| {
            let mut w = [0.; HERO_MORPH_WEIGHTS];
            w[VI_AA] = vowel;
            w[VI_PP] = seal;
            w[AK_MOUTH_SHRUG_LOWER] = authored;
            w[AK_MOUTH_SHRUG_UPPER] = authored;
            articulate_portrait(&mut w);
            w
        };
        let full = pose(1., 0., 0.);
        let half = pose(1., 1. / 24., 0.);
        let closed = pose(1., 1., 0.);
        let strong = pose(1., 0., 0.8);
        for key in [AK_MOUTH_SHRUG_LOWER, AK_MOUTH_SHRUG_UPPER] {
            assert!(full[key] > 0.);
            assert_eq!(half[key], full[key] * 0.5);
            assert_eq!(closed[key], 0.);
            assert_eq!(strong[key], 0.8);
        }
        assert!(full[AK_MOUTH_SHRUG_LOWER] > full[AK_MOUTH_SHRUG_UPPER]);
        assert_eq!(full[AK_JAW_OPEN], 0.54);
        assert_eq!(closed[AK_JAW_OPEN], 0.);

        let mut transition = [0.; HERO_MORPH_WEIGHTS];
        transition[VI_AA] = 0.75;
        transition[VI_U] = 0.25;
        let mut rounded = transition;
        rounded[VI_AA] = 0.;
        articulate_portrait(&mut transition);
        articulate_portrait(&mut rounded);
        for key in [AK_MOUTH_SHRUG_LOWER, AK_MOUTH_SHRUG_UPPER] {
            assert_eq!(transition[key], rounded[key]);
        }

        let mut asymmetric = [0.; HERO_MORPH_WEIGHTS];
        asymmetric[VI_AA] = 1.;
        asymmetric[AK_MOUTH_SMILE_L] = 0.8;
        articulate_portrait(&mut asymmetric);
        assert_eq!(asymmetric[AK_MOUTH_SHRUG_UPPER], 0.);
        assert_eq!(asymmetric[AK_MOUTH_SHRUG_LOWER], 0.);
    }

    #[test]
    fn rounded_vowel_reserves_lip_travel_without_losing_the_smile() {
        for phone in [VI_O, VI_U] {
            let pose = |amount, seal, smile: f32, authored| {
                let mut w = [0.; HERO_MORPH_WEIGHTS];
                w[phone] = amount;
                w[VI_PP] = seal;
                w[AK_MOUTH_SMILE_L] = smile;
                w[AK_MOUTH_SMILE_R] = smile * 0.5;
                w[AK_MOUTH_ROLL_UPPER] = authored;
                articulate_portrait(&mut w);
                couple_portrait_expression(&mut w, true);
                w
            };
            let onset = pose(0., 0., 0.42, 0.);
            let half = pose(0.25, 0., 0.42, 0.);
            let round = pose(1., 0., 0.42, 0.);
            let seal = pose(1., 1., 0.42, 0.);
            let neutral = pose(1., 0., 0., 0.);
            assert!(onset[AK_MOUTH_SMILE_L] > half[AK_MOUTH_SMILE_L]);
            assert!(half[AK_MOUTH_SMILE_L] > round[AK_MOUTH_SMILE_L]);
            assert!(round[AK_MOUTH_SMILE_L] < 0.04);
            assert!(round[AK_MOUTH_SMILE_L] > round[AK_MOUTH_SMILE_R]);
            assert!(round[AK_MOUTH_SMILE_R] > 0.);
            assert_eq!(seal[AK_MOUTH_SMILE_L], onset[AK_MOUTH_SMILE_L]);
            assert_eq!(seal[AK_MOUTH_UPPER_UP_L], 0.);
            assert!(round[AK_MOUTH_ROLL_UPPER] < neutral[AK_MOUTH_ROLL_UPPER]);
            assert_eq!(pose(1., 0., 0.42, 0.9)[AK_MOUTH_ROLL_UPPER], 0.9);
            for key in [AK_CHEEK_SQUINT_L, AK_EYE_BLINK_L, AK_NOSE_SNEER_R] {
                assert_eq!(round[key], onset[key]);
            }
            for key in [AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER, AK_JAW_OPEN] {
                assert_eq!(round[key], neutral[key]);
            }
        }
    }

    #[test]
    fn upper_lip_lift_follows_the_smiling_side_and_releases_at_contact() {
        let mut w = [0.; HERO_MORPH_WEIGHTS];
        w[AK_MOUTH_SMILE_L] = 0.6;
        articulate_portrait(&mut w);
        assert_eq!(w[AK_MOUTH_UPPER_UP_L], 0.);
        couple_expression(&mut w);
        assert!((w[AK_MOUTH_UPPER_UP_L] - 0.15).abs() < 1e-6);
        assert_eq!(w[AK_MOUTH_UPPER_UP_R], 0.);
        w[VI_PP] = 1.;
        articulate_portrait(&mut w);
        couple_expression(&mut w);
        assert_eq!(w[AK_MOUTH_UPPER_UP_L], 0.);
        assert_eq!(w[AK_JAW_OPEN], 0.);
        let mut aa = [0.; HERO_MORPH_WEIGHTS];
        aa[VI_AA] = 1.;
        articulate_portrait(&mut aa);
        assert_eq!(aa[AK_MOUTH_UPPER_UP_L], 0.35);
        assert_eq!(aa[AK_MOUTH_UPPER_UP_R], 0.35);
        assert_eq!(aa[AK_JAW_OPEN], 0.54);
    }

    #[test]
    fn resident_rest_is_repeatable_and_yields_to_expression() {
        let mut input = FacialInput {
            citizen_id: 202,
            time: 0.05,
            dt: 0.016,
            look_target_local: Some(Vec3::Z),
            ..Default::default()
        };
        let rest = |input: &FacialInput, key, strength| {
            let mut w = FacialController::default().step_resident(input, key, strength).weights;
            articulate_portrait(&mut w);
            couple_portrait_expression(&mut w, true);
            w
        };
        let a = rest(&input, 15, 1.);
        let b = rest(&input, 16, 1.);
        assert_eq!(a, rest(&input, 15, 1.));
        assert_ne!(a[AK_MOUTH_SMILE_L], b[AK_MOUTH_SMILE_L]);
        assert_ne!(a[AK_BROW_INNER_UP], b[AK_BROW_INNER_UP]);
        assert_eq!(a[AK_JAW_OPEN], 0.);
        assert!(a[AK_EYE_BLINK_L] > 0. && a[AK_EYE_BLINK_L] < 0.3);
        let neutral = FacialController::default().step_portrait(&input).weights;
        assert_eq!(neutral, FacialController::default().step_resident(&input, 15, 0.).weights);
        for key in [AK_MOUTH_SMILE_L, AK_MOUTH_SMILE_R, AK_BROW_INNER_UP, AK_EYE_BLINK_L] {
            let mid = rest(&input, 15, 0.5)[key];
            assert!(mid >= neutral[key] && mid <= a[key]);
        }
        assert!(a[AK_EYE_BLINK_L] > neutral[AK_EYE_BLINK_L]);
        assert_eq!(a[AK_EYE_WIDE_L], neutral[AK_EYE_WIDE_L]);
        input.smile = 0.55;
        assert_eq!(rest(&input, 15, 1.), rest(&input, 15, 0.));
        input.smile = 0.;
        input.speaking = 0.65;
        assert_eq!(rest(&input, 15, 1.), rest(&input, 15, 0.));
        input.speaking = 0.;
        input.stare_lock = true;
        assert_eq!(rest(&input, 15, 1.), rest(&input, 15, 0.));
    }

    #[test]
    fn resident_lip_contact_releases_only_the_resting_lift() {
        let mut controller = FacialController::default();
        let mut input = FacialInput { time: 0.05, dt: 1. / 60., ..Default::default() };
        let idle = controller.step_resident(&input, 7, 1.);
        assert!(idle.weights[AK_MOUTH_SMILE_L] > 0.02);
        let mut speech = SpeechVisemeInput::default();
        speech.is_speaking = true;
        speech.vocal_energy = 0.8;
        speech.visemes[VI_PP] = 1.;
        input.speech_viseme = Some(speech);
        let mut previous = idle.weights[AK_MOUTH_SMILE_L];
        for _ in 0..30 {
            input.time += f64::from(input.dt);
            let mut w = controller.step_resident(&input, 7, 1.).weights;
            articulate_portrait(&mut w);
            let lift = w[AK_MOUTH_SMILE_L];
            assert!(lift <= previous && lift >= 0.);
            if w[VI_PP] >= 0.999 {
                assert_eq!(lift, 0.);
                assert!(w[AK_JAW_OPEN] <= 0.001);
            }
            previous = lift;
        }
        input.smile = 0.5;
        let w = controller.step_resident(&input, 7, 1.).weights;
        assert!(w[AK_MOUTH_SMILE_L] > 0.);
    }

    #[test]
    fn portrait_rest_uses_the_fitted_lids_and_downward_gaze_still_closes_them() {
        let mut input = FacialInput {
            citizen_id: 202,
            time: 0.05,
            dt: 0.016,
            look_target_local: Some(Vec3::new(0.4, 0., 1.)),
            ..Default::default()
        };
        let rest = FacialController::default().step_portrait(&input);
        let ordinary = FacialController::default().step(&input);
        input.look_target_local = Some(Vec3::new(0., -0.45, 1.));
        let down = FacialController::default().step_portrait(&input);
        for key in [AK_EYE_BLINK_L, AK_EYE_BLINK_R] {
            assert!(rest.weights[key] < ordinary.weights[key]);
            assert!(down.weights[key] > rest.weights[key]);
        }
    }

    #[test]
    fn portrait_blink_releases_opposing_lid_actions_on_that_side_only() {
        let mut w = [0.; HERO_MORPH_WEIGHTS];
        w[AK_EYE_BLINK_L] = 1.;
        w[AK_EYE_WIDE_L] = 0.6;
        w[AK_EYE_SQUINT_L] = 0.4;
        w[AK_EYE_WIDE_R] = 0.6;
        w[AK_MOUTH_SMILE_L] = 0.7;
        couple_expression(&mut w);
        assert_eq!(w[AK_EYE_BLINK_L], 1.);
        assert_eq!(w[AK_EYE_WIDE_L], 0.);
        assert_eq!(w[AK_EYE_SQUINT_L], 0.);
        assert_eq!(w[AK_EYE_WIDE_R], 0.6);
        assert_eq!(w[AK_MOUTH_SMILE_L], 0.7);
    }

    #[test]
    fn portrait_speech_preserves_a_steady_smile_across_vowels_and_lip_contact() {
        for sparse_lids in [false, true] {
            let pose = |phone| {
                let mut w = [0.; HERO_MORPH_WEIGHTS];
                w[phone] = 1.;
                w[AK_MOUTH_SMILE_L] = 0.64;
                w[AK_MOUTH_SMILE_R] = 0.48;
                articulate_portrait(&mut w);
                couple_portrait_expression(&mut w, sparse_lids);
                w
            };
            let closed = pose(VI_PP);
            let open = pose(VI_AA);
            assert_eq!(closed[AK_JAW_OPEN], 0.);
            assert!(open[AK_JAW_OPEN] > 0.5);
            for key in [AK_EYE_BLINK_L, AK_EYE_SQUINT_R, AK_CHEEK_SQUINT_L, AK_NOSE_SNEER_R] {
                assert_eq!(closed[key], open[key]);
            }
        }
    }

    #[test]
    fn portrait_laugh_raises_cheeks_and_nose_even_at_the_same_smile() {
        let mut input = FacialInput { smile: 0.85, ..Default::default() };
        let pose = |input: &FacialInput| {
            let mut w = FacialController::default().step_portrait(input).weights;
            articulate_portrait(&mut w);
            couple_expression(&mut w);
            w
        };
        let smile = pose(&input);
        input.laughing = true;
        let laugh = pose(&input);
        assert!(laugh[AK_NOSE_SNEER_L] > smile[AK_NOSE_SNEER_L]);
        assert!(laugh[AK_EYE_SQUINT_R] > smile[AK_EYE_SQUINT_R]);
        assert!(laugh[AK_MOUTH_UPPER_UP_L] > smile[AK_MOUTH_UPPER_UP_L]);
    }

    #[test]
    fn portrait_blink_attenuates_wide_eyes_once() {
        let mut w = [0.; HERO_MORPH_WEIGHTS];
        w[AK_EYE_WIDE_R] = 0.6;
        w[AK_EYE_BLINK_R] = 0.5;
        articulate_portrait(&mut w);
        couple_expression(&mut w);
        assert_eq!(w[AK_EYE_WIDE_R], 0.3);
    }

    #[test]
    fn portrait_laugh_recovers_smoothly_and_both_lids_can_meet() {
        for fps in [30, 60, 120] {
            let mut state = FacialController::default();
            let mut prev = 0.;
            let mut opening = 0f32;
            let mut blink = 0f32;
            for i in 0..(9 * fps) {
                let input = FacialInput {
                    citizen_id: 7,
                    time: i as f64 / fps as f64,
                    dt: 1. / fps as f32,
                    laughing: (fps..2 * fps).contains(&i),
                    ..Default::default()
                };
                let output = state.step_portrait(&input);
                let jaw = output.weights[AK_JAW_OPEN];
                assert!((jaw - prev).abs() * (fps as f32) < 5.01);
                assert!((output.jaw_open_rad - jaw * 0.22).abs() < 1e-5);
                opening = opening.max(jaw);
                blink = blink.max(output.weights[AK_EYE_BLINK_L].min(output.weights[AK_EYE_BLINK_R]));
                prev = jaw;
            }
            assert!(opening > 0.4 && prev < 0.03);
            assert!(blink > 0.92, "{fps} Hz, peak simultaneous closure {blink}");
        }
    }

    #[test]
    fn portrait_smile_raises_the_corresponding_cheek_and_respects_wide_eyes() {
        let mut w = [0.; HERO_MORPH_WEIGHTS];
        w[AK_MOUTH_SMILE_L] = 0.7;
        w[AK_MOUTH_SMILE_R] = 0.5;
        w[AK_EYE_WIDE_R] = 1.;
        couple_expression(&mut w);
        assert!(w[AK_CHEEK_SQUINT_L] > 0.5 && w[AK_EYE_SQUINT_L] > 0.2);
        assert_eq!(w[AK_CHEEK_SQUINT_R], 0.);
        assert_eq!(w[AK_EYE_SQUINT_R], 0.);
    }

    #[test]
    fn portrait_all_phones_are_distinct_and_silence_keeps_pose() {
        let mut outputs = Vec::new();
        for idx in VI_SIL..=VI_U {
            let mut w = [0.; HERO_MORPH_WEIGHTS];
            w[idx] = 1.;
            w[AK_MOUTH_SMILE_L] = 0.31;
            w[HERO_MORPH_COUNT] = -0.4;
            let input = w;
            articulate_portrait(&mut w);
            if idx == VI_SIL {
                assert_eq!(w, input);
            }
            assert_eq!(w[AK_MOUTH_SMILE_L], 0.31);
            assert_eq!(w[HERO_MORPH_COUNT], -0.4);
            let pose = w[AK_JAW_OPEN..HERO_MORPH_COUNT].to_vec();
            assert!(!outputs.contains(&pose));
            outputs.push(pose);
        }
    }

    #[test]
    fn portrait_rounded_vowels_keep_their_shape_under_the_live_envelope() {
        let speech = |o: f32, u: f32| {
            let mut frame = SpeechVisemeInput {
                is_speaking: true,
                vocal_energy: 1.,
                lip_round: 0.96,
                ..Default::default()
            };
            frame.visemes[VI_SIL] = 0.;
            frame.visemes[VI_O] = o;
            frame.visemes[VI_U] = u;
            let input = FacialInput {
                speech_viseme: Some(frame),
                smile: 0.4,
                ..Default::default()
            };
            let mut weights = FacialController::default().step_portrait(&input).weights;
            let total = (weights[AK_MOUTH_FUNNEL] + weights[AK_MOUTH_PUCKER]).min(1.);
            articulate_portrait(&mut weights);
            couple_expression(&mut weights);
            let funnel = weights[AK_MOUTH_FUNNEL];
            let pucker = weights[AK_MOUTH_PUCKER];
            assert!((funnel + pucker - total).abs() < 1e-5);
            assert!(weights[AK_MOUTH_SMILE_L] > 0.);
            (funnel, pucker)
        };
        let o = speech(1., 0.);
        let mixed = speech(0.5, 0.5);
        let u = speech(0., 1.);
        assert!(o.0 > 0.8 && u.1 > 0.7);
        assert!(o.0 > mixed.0 && mixed.0 > u.0);
        assert!(o.1 < mixed.1 && mixed.1 < u.1);
    }

    #[test]
    fn portrait_incisor_cover_releases_as_the_lips_seal() {
        for vowel in [VI_O, VI_U] {
            let pose = |contact, authored| {
                let mut w = [0.; HERO_MORPH_WEIGHTS];
                w[vowel] = 0.8;
                w[VI_PP] = contact;
                w[AK_MOUTH_ROLL_UPPER] = authored;
                w[AK_MOUTH_SHRUG_LOWER] = authored;
                articulate_portrait(&mut w);
                w
            };
            let open = pose(0., 0.);
            let overlap = pose(0.5, 0.);
            let sealed = pose(1., 0.);
            let authored = pose(0., 0.9);
            for i in [AK_MOUTH_ROLL_UPPER, AK_MOUTH_SHRUG_LOWER] {
                assert!(open[i] > overlap[i] && overlap[i] > sealed[i]);
                assert_eq!(sealed[i], 0.);
                assert_eq!(authored[i], 0.9);
            }
            assert!(open[AK_JAW_OPEN] > 0.);
            assert_eq!(sealed[AK_JAW_OPEN], 0.);
        }
    }

    #[test]
    fn portrait_dental_consonants_move_the_tongue_without_opposing_jaw_motion() {
        let mut w = [0.; HERO_MORPH_WEIGHTS];
        w[VI_TH] = 1.;
        w[AK_JAW_LEFT] = 0.3;
        w[AK_JAW_RIGHT] = 0.8;
        articulate_portrait(&mut w);
        assert!(w[AK_TONGUE_OUT] > 0.20);
        assert_eq!(w[AK_JAW_LEFT], 0.);
        assert!((w[AK_JAW_RIGHT] - 0.5).abs() < 1e-5);
        w[VI_PP] = 1.;
        articulate_portrait(&mut w);
        assert_eq!(w[AK_TONGUE_OUT], 0.);
    }

    #[test]
    fn portrait_blends_phones_and_seals_over_an_open_envelope() {
        let mut w = [0.; HERO_MORPH_WEIGHTS];
        w[VI_O] = 0.5;
        w[VI_U] = 0.5;
        articulate_portrait(&mut w);
        assert!((w[AK_JAW_OPEN] - 0.24).abs() < 1e-5);
        assert!(w[AK_MOUTH_PUCKER] > 0.4 && w[AK_MOUTH_FUNNEL] > 0.5);
        w[..=VI_U].fill(0.);
        w[AK_MOUTH_LOWER_DOWN_R] = 0.8;
        w[AK_MOUTH_UPPER_UP_L] = 0.4;
        w[VI_PP] = 1.;
        articulate_portrait(&mut w);
        for c in [AK_JAW_OPEN, AK_MOUTH_LOWER_DOWN_R, AK_MOUTH_UPPER_UP_L] {
            assert_eq!(w[c], 0.);
        }
        assert_eq!(w[AK_MOUTH_PRESS_L], 1.);
        assert_eq!(w[AK_MOUTH_PRESS_R], 1.);
    }
}
