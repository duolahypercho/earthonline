// SPDX-License-Identifier: Apache-2.0
//! Make a whole-frame green take close in the facial channels too.
//! A blink or breath has its own longer clock. Fade to the *moving* end
//! of the native pre-roll, never to a fixed face or a copied output image.

use anyhow::{Result, ensure};
use eo_agents::HeroFrameOutput;
use eo_agents::morphs::{AK_EYE_BLINK_L, AK_EYE_BLINK_R};

pub(crate) struct Tail {
    pub(crate) prior_tick: u32,
    weight: f32,
    expression: Option<(Vec<f32>, [f32; 4])>,
}

impl Tail {
    pub(crate) fn new(start: u32, period: u32, end: u32, warmup: u32) -> Option<Self> {
        let elapsed = end.checked_sub(start)?;
        let remaining = period.checked_sub(elapsed)?;
        let fade = (period / 3).clamp(1, 12);
        if remaining >= fade {
            return None;
        }
        let prior_tick = warmup.checked_add(end)?.checked_sub(period)?;
        let u = 1. - remaining as f32 / fade as f32;
        let weight = u * u * u * (10. + u * (6. * u - 15.));
        Some(Self {
            prior_tick,
            weight: weight.clamp(0., 1.),
            expression: None,
        })
    }

    pub(crate) fn sample(&mut self, frame: &HeroFrameOutput) -> Result<()> {
        ensure!(
            frame.instances.len() == 1 && frame.morph_weights.len() > AK_EYE_BLINK_R,
            "loop face requires one fitted actor"
        );
        let instance = &frame.instances[0];
        self.expression = Some((frame.morph_weights.clone(), instance.physiology));
        Ok(())
    }

    pub(crate) fn apply(self, frame: &mut HeroFrameOutput) -> Result<f32> {
        let (weights, skin) = self
            .expression
            .ok_or_else(|| anyhow::anyhow!("missing pre-roll for aligned face"))?;
        ensure!(
            frame.instances.len() == 1 && weights.len() == frame.morph_weights.len(),
            "loop expression changed shape"
        );
        let mix = |a: f32, b: f32| a * (1. - self.weight) + b * self.weight;
        for (a, b) in frame.morph_weights.iter_mut().zip(weights) {
            *a = mix(*a, b);
        }
        let instance = &mut frame.instances[0];
        // Preserve the native eyelid constraint if the more closed eye changes.
        instance.eye_target[3] =
            frame.morph_weights[AK_EYE_BLINK_L].max(frame.morph_weights[AK_EYE_BLINK_R]);
        for (a, b) in instance.physiology.iter_mut().zip(skin) {
            *a = mix(*a, b);
        }
        Ok(self.weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_only_inside_the_requested_loop() {
        for start in [0, 7, 500] {
            for period in [2, 16, 39, 64, 119] {
                let mut last = 0.;
                for i in 0..period + 2 {
                    if let Some(tail) = Tail::new(start, period, start + i, 60) {
                        assert!(i <= period && i > period.saturating_sub(12));
                        assert_eq!(tail.prior_tick + period, 60 + start + i);
                        assert!(tail.weight > last && tail.weight <= 1.);
                        last = tail.weight;
                    }
                }
                assert_eq!(last, 1.);
            }
        }
        assert!(Tail::new(8, 64, 7, 60).is_none());
    }

    #[test]
    fn blink_and_skin_close_with_an_unchanged_gaze_and_skeleton() {
        let mut frame = HeroFrameOutput::default();
        frame.instances.push(Default::default());
        frame.morph_weights = vec![0.; 67];
        frame.morph_weights[AK_EYE_BLINK_L] = 0.7;
        frame.morph_weights[0] = 0.6;
        frame.instances[0].eye_target = [3., 4., 5., 0.7];
        frame.instances[0].physiology = [0.1, 0.2, 0.3, 0.4];
        let mut tail = Tail::new(0, 64, 64, 60).unwrap();
        tail.sample(&frame).unwrap();
        frame.instances[0].eye_target = [0., 1., 2., 0.];
        frame.instances[0].physiology = [0.; 4];
        frame.morph_weights.fill(0.);
        assert_eq!(tail.apply(&mut frame).unwrap(), 1.);
        assert_eq!(frame.morph_weights[0], 0.6);
        assert_eq!(frame.morph_weights[AK_EYE_BLINK_L], 0.7);
        assert_eq!(frame.instances[0].eye_target, [0., 1., 2., 0.7]);
        assert_eq!(frame.instances[0].physiology, [0.1, 0.2, 0.3, 0.4]);
        assert!(frame.live_bones.is_empty());
        let mut middle = Tail::new(0, 64, 58, 60).unwrap();
        middle.sample(&frame).unwrap();
        frame.morph_weights[AK_EYE_BLINK_L] = 0.;
        frame.morph_weights[AK_EYE_BLINK_R] = 0.7;
        assert_eq!(middle.apply(&mut frame).unwrap(), 0.5);
        assert_eq!(frame.instances[0].eye_target[3], 0.35);
    }
}
