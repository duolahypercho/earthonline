// SPDX-License-Identifier: Apache-2.0
//! Speech goes through the native live controller. Isolated motion tests
//! explicitly name final morph weights and leave the sampled body pose alone.
use anyhow::{Context, Result, ensure};
use eo_agents::{HERO_MORPH_WEIGHTS, HeroFrameOutput, morphs::*};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Speech {
    viseme: String,
    jaw: f32,
    energy: f32,
    #[serde(default)]
    rounding: f32,
    #[serde(default)]
    stress: f32,
    #[serde(default)]
    valence: f32,
}

impl Speech {
    pub fn cue(&self) -> Result<SpeechVisemeInput> {
        let key = canonical_morph_index(&self.viseme).context("unknown speech shape")?;
        ensure!(
            (VI_PP..=VI_U).contains(&key)
                && [self.jaw, self.energy, self.rounding, self.stress]
                    .iter()
                    .all(|v| (0.0..=1.0).contains(v))
                && (-1.0..=1.0).contains(&self.valence),
            "invalid speech shape or range"
        );
        let mut visemes = [0.; 15];
        visemes[key] = 1.;
        Ok(SpeechVisemeInput {
            visemes,
            jaw_open: self.jaw,
            lip_round: self.rounding,
            vocal_energy: self.energy,
            stress_beat: self.stress,
            is_speaking: true,
            emotion_valence: self.valence,
            ..Default::default()
        })
    }
}

#[derive(Deserialize)]
pub struct Diagnostic(BTreeMap<String, f32>);

impl Diagnostic {
    pub fn weights(&self) -> Result<[f32; HERO_MORPH_WEIGHTS]> {
        let mut w = [0.; HERO_MORPH_WEIGHTS];
        let mut seen = [false; HERO_MORPH_WEIGHTS];
        for (name, &amount) in &self.0 {
            let k = canonical_morph_index(name)
                .with_context(|| format!("unknown facial action {name}"))?;
            ensure!(
                k >= AK_BROW_DOWN_L && !seen[k] && (0.0..=1.).contains(&amount),
                "use one weight per facial action"
            );
            seen[k] = true;
            w[k] = amount;
        }
        Ok(w)
    }
    pub fn apply(&self, frame: &mut HeroFrameOutput) -> Result<()> {
        let w = self.weights()?;
        ensure!(
            frame.morph_weights.len() == w.len() && frame.instances.len() == 1,
            "expected one live set of controls"
        );
        frame.morph_weights.copy_from_slice(&w);
        frame.instances[0].eye_target[3] = 0.5 * (w[AK_EYE_BLINK_L] + w[AK_EYE_BLINK_R]);
        frame.instances[0].physiology[2] = w[AK_BROW_INNER_UP]
            .max(w[AK_BROW_DOWN_L])
            .max(w[AK_BROW_DOWN_R]);
        frame.instances[0].physiology[3] = w[AK_MOUTH_SMILE_L].max(w[AK_MOUTH_SMILE_R]);
        Ok(())
    }
}

pub fn active(frame: &HeroFrameOutput) -> BTreeMap<&'static str, f32> {
    CORE_MORPH_NAMES
        .iter()
        .copied()
        .zip(frame.morph_weights.iter().copied())
        .filter(|(_, weight)| weight.abs() > 1e-6)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn speech_cannot_replace_the_diagnostic_path_and_vice_versa() {
        let parse = |name, rounding| {
            serde_json::from_value::<Speech>(
                json!({"viseme":name,"jaw":0.3,"energy":0.65,"rounding":rounding}),
            )
            .unwrap()
            .cue()
        };
        let o = parse("O", 0.4).unwrap();
        assert_eq!(o.visemes[VI_O], 1.);
        assert_eq!(o.visemes.iter().sum::<f32>(), 1.);
        assert!(parse("jawOpen", 0.).is_err() && parse("PP", 1.5).is_err());
        for value in [
            json!({"PP":1}),
            json!({"jawOpen":0.1,"AK_25_JawOpen":0.3}),
            json!({"bogus":0.3}),
            json!({"eyeWideRight":1.1}),
        ] {
            assert!(
                serde_json::from_value::<Diagnostic>(value)
                    .unwrap()
                    .weights()
                    .is_err()
            );
        }
    }
    #[test]
    fn diagnostic_records_actual_isolated_weights() {
        let control: Diagnostic =
            serde_json::from_value(json!({"EyeBlinkLeft":1.,"EyeBlinkRight":0.5})).unwrap();
        let mut frame = HeroFrameOutput::default();
        frame.instances.push(Default::default());
        frame.morph_weights = vec![0.5; HERO_MORPH_WEIGHTS];
        control.apply(&mut frame).unwrap();
        assert_eq!(frame.instances[0].eye_target[3], 0.75);
        assert_eq!(active(&frame).len(), 2);
    }
}
