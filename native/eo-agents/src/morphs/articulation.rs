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
    [0.54, 0.03, 0.00, 0.09, 0.00, 0.16, 0.24, 0.00], // open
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
    for i in 0..2 {
        w[AK_MOUTH_STRETCH_L + i] = w[AK_MOUTH_STRETCH_L + i].max(spread);
        w[AK_MOUTH_PRESS_L + i] = w[AK_MOUTH_PRESS_L + i].max(seal);
        w[AK_MOUTH_UPPER_UP_L + i] = w[AK_MOUTH_UPPER_UP_L + i].max(lift) * (1. - seal);
        w[AK_MOUTH_LOWER_DOWN_L + i] = w[AK_MOUTH_LOWER_DOWN_L + i].max(drop) * (1. - seal);
    }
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
    for i in 0..2 {
        let smile = w[AK_MOUTH_SMILE_L + i].clamp(0., 1.);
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
