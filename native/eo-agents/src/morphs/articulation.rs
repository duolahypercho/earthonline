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
    for i in 0..2 {
        w[AK_MOUTH_STRETCH_L + i] = w[AK_MOUTH_STRETCH_L + i].max(spread);
        w[AK_MOUTH_PRESS_L + i] = w[AK_MOUTH_PRESS_L + i].max(seal);
        w[AK_MOUTH_UPPER_UP_L + i] = w[AK_MOUTH_UPPER_UP_L + i].max(lift) * (1. - seal);
        w[AK_MOUTH_LOWER_DOWN_L + i] = w[AK_MOUTH_LOWER_DOWN_L + i].max(drop) * (1. - seal);
        w[AK_EYE_WIDE_L + i] *= 1. - w[AK_EYE_BLINK_L + i];
    }
}

/// Couple a spontaneous smile to the orbital part of the expression. Keep
/// either side independent and preserve the stronger authored expression.
pub fn couple_expression(w: &mut [f32]) {
    if w.len() < HERO_MORPH_COUNT {
        return;
    }
    for i in 0..2 {
        let smile = w[AK_MOUTH_SMILE_L + i].clamp(0., 1.);
        let strength = smile * (1. - w[AK_EYE_WIDE_L + i].clamp(0., 1.));
        let open = w[AK_JAW_OPEN].clamp(0., 1.);
        let laugh = strength * (2.6 * open).min(1.);
        let lid = 1. - w[AK_EYE_BLINK_L + i].clamp(0., 1.);
        let contraction = ((1.09 * strength + 0.27 * laugh) * lid).min(1.);
        w[AK_CHEEK_SQUINT_L + i] = w[AK_CHEEK_SQUINT_L + i].max(contraction);
        w[AK_EYE_SQUINT_L + i] = w[AK_EYE_SQUINT_L + i].max((0.40 * strength + 0.13 * laugh) * lid);
        w[AK_MOUTH_DIMPLE_L + i] = w[AK_MOUTH_DIMPLE_L + i].max(0.065 * strength + 0.048 * laugh);
        w[AK_NOSE_SNEER_L + i] = w[AK_NOSE_SNEER_L + i].max(0.069 * strength + 0.125 * laugh);
        w[AK_MOUTH_UPPER_UP_L + i] = w[AK_MOUTH_UPPER_UP_L + i].max(0.13 * laugh);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
