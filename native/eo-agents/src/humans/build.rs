// SPDX-License-Identifier: Apache-2.0
//! Adult rest dimensions. The rig stays in its authored units. Height is
//! the instance scale, so the head, clothes and foot contacts agree.
use crate::wardrobe::splitmix64;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// A positive frame blends toward the feminine starting proportions. The
/// signed regional controls work on either frame. Composition controls are
/// independent unit intervals, not measured percentages of body mass.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Build {
    pub height_m: f32,
    pub frame: f32,
    pub chest: f32,
    pub waist: f32,
    pub hips: f32,
    pub seat: f32,
    pub shoe: f32,
    pub fat: f32,
    pub muscle: f32,
    pub definition: f32,
}

impl Default for Build {
    fn default() -> Self {
        Self {
            height_m: 1.70,
            frame: 0.,
            chest: 0.,
            waist: 0.,
            hips: 0.,
            seat: 0.,
            shoe: 0.,
            fat: 0.30,
            muscle: 0.32,
            definition: 0.,
        }
    }
}

impl Build {
    pub fn starting(feminine: bool) -> Self {
        Self {
            height_m: eo_data::stature::drawn_height_m(feminine) as f32,
            frame: if feminine { 0.83 } else { -0.83 },
            ..Self::default()
        }
    }

    pub fn checked(self) -> Result<Self> {
        ensure!(
            (1.48..=2.05).contains(&self.height_m),
            "height_m must be in 1.48..=2.05 metres"
        );
        for (name, value) in [
            ("frame", self.frame),
            ("chest", self.chest),
            ("waist", self.waist),
            ("hips", self.hips),
            ("seat", self.seat),
            ("shoe", self.shoe),
        ] {
            ensure!((-1.0..=1.0).contains(&value), "{name} must be in -1..=1");
        }
        for (name, value) in [
            ("fat", self.fat),
            ("muscle", self.muscle),
            ("definition", self.definition),
        ] {
            ensure!((0.0..=1.0).contains(&value), "{name} must be in 0..=1");
        }
        Ok(self)
    }

    /// Use each body slot once. Permute the twelve builds of each bind
    /// group independently. The body index follows a garment change.
    pub fn seeded(seed: u64, body: usize) -> Self {
        let feminine = body % 2 == 1;
        let start = Self::starting(feminine);
        let key = splitmix64(seed ^ 0xd44d_ff70_16c7_a8af ^ u64::from(feminine));
        let step = [1, 5, 7, 11][(key >> 32) as usize & 3];
        let slot = ((body / 2 % 12) * step + (key % 12) as usize) % 12;
        // Fat, muscle, abdominal definition and change in stature (m).
        // These are artistic starting points, independent of the outfit.
        let [fat, muscle, definition, height] = [
            [0.30, 0.32, 0.00, 0.00],
            [0.12, 0.32, 0.05, -0.08],
            [0.69, 0.33, 0.00, 0.05],
            [0.11, 0.86, 0.92, 0.10],
            [0.45, 0.62, 0.25, -0.03],
            [0.23, 0.20, 0.00, 0.16],
            [0.82, 0.46, 0.00, -0.07],
            [0.34, 0.79, 0.12, 0.03],
            [0.18, 0.53, 0.26, -0.13],
            [0.25, 0.27, 0.00, 0.02],
            [0.49, 0.33, 0.00, -0.09],
            [0.17, 0.72, 0.77, 0.04],
        ][slot];
        let mut state = splitmix64(key ^ (body as u64).rotate_left(27));
        let mut signed = || {
            state = splitmix64(state);
            (state >> 40) as f32 * (2. / 16_777_215.) - 1.
        };
        let pelvis = signed();
        Self {
            height_m: (start.height_m + height + 0.019 * signed()).clamp(1.48, 2.05),
            frame: start.frame + 0.15 * signed(),
            chest: 0.86 * signed(),
            waist: 0.47 * signed(),
            hips: 0.77 * pelvis,
            seat: 0.26 * pelvis + 0.62 * signed(),
            shoe: 0.61 * signed(),
            fat: fat + 0.053 * signed(),
            muscle: muscle + 0.060 * signed(),
            definition,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_partial_profile_keeps_the_ordinary_starting_composition() {
        let build: Build = serde_json::from_str(r#"{"height_m":1.87,"seat":0.6}"#).unwrap();
        assert_eq!(
            build,
            Build {
                height_m: 1.87,
                seat: 0.6,
                ..Build::default()
            }
        );
        assert_eq!((build.fat, build.muscle), (0.30, 0.32));
        assert_eq!(build.checked().unwrap(), build);
    }

    #[test]
    fn build_dimensions_reject_nonphysical_and_nonfinite_inputs() {
        for invalid in [
            Build {
                height_m: f32::NAN,
                ..Build::default()
            },
            Build {
                frame: -1.1,
                ..Build::default()
            },
            Build {
                definition: f32::INFINITY,
                ..Build::default()
            },
            Build {
                shoe: f32::NEG_INFINITY,
                ..Build::default()
            },
            Build {
                fat: -0.2,
                ..Build::default()
            },
        ] {
            assert!(invalid.checked().is_err());
        }
        let full = Build {
            frame: 1.,
            height_m: 2.05,
            muscle: 1.,
            fat: 1.,
            seat: -1.,
            ..Build::default()
        };
        assert_eq!(full.checked().unwrap(), full);
        assert!(serde_json::from_str::<Build>(r#"{"waistt":0.3}"#).is_err());
    }

    #[test]
    fn build_cast_covers_both_frames_without_tying_size_to_muscle() {
        for seed in [0, 1, 42, 1563, u64::MAX] {
            for group in [0, 1] {
                let bodies = (0..12)
                    .map(|i| Build::seeded(seed, 2 * i + group).checked().unwrap())
                    .collect::<Vec<_>>();
                for (i, v) in bodies.iter().enumerate() {
                    assert_eq!(*v, Build::seeded(seed, 2 * i + group));
                    assert_eq!(v.frame > 0., group == 1);
                }
                assert!(
                    bodies
                        .iter()
                        .any(|b| b.muscle > 0.72 && b.definition == 0.12)
                );
                assert!(bodies.iter().any(|b| b.fat > 0.73));
                assert!(
                    bodies
                        .iter()
                        .any(|b| b.definition > 0.90 && b.muscle > 0.75)
                );
                assert!(bodies.iter().any(|b| b.fat < 0.20 && b.muscle < 0.4));
                let span = |field: fn(&Build) -> f32| {
                    let min = bodies.iter().map(field).fold(f32::MAX, f32::min);
                    let max = bodies.iter().map(field).fold(f32::MIN, f32::max);
                    max - min
                };
                assert!(span(|b| b.height_m) > 0.24);
                assert!(span(|b| b.hips) > 0.40 && span(|b| b.seat) > 0.40);
            }
        }
    }
}
