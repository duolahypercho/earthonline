// SPDX-License-Identifier: Apache-2.0
//! Time slicing for small, quiet resident faces. Body IK, contacts, hair
//! and the shared animation clock still advance on every published frame.
use crate::morphs::{FacialInput, FacialOutput};

#[derive(Clone, Copy, Debug)]
pub(super) struct Sample {
    model: u32,
    citizen: u64,
    time: f64,
    rate: u8,
    ev: f32,
    output: FacialOutput,
}

fn rate(distance: f32, quiet: bool, input: &FacialInput) -> u8 {
    if !quiet
        || distance < 10.0
        || !distance.is_finite()
        || input.laughing
        || input.shouting
        || input.stare_lock
        || input.in_conversation
        || input.is_listening
        || input.speaking > 0.
        || input.speech_viseme.is_some_and(|cue| cue.is_speaking)
        || input.look_target_local.is_some()
        || input.startle > 0.01
    {
        0
    } else if distance < 16.0 {
        30
    } else {
        15
    }
}

/// Offset by stable identity so a group does not all update on the same tick.
fn step(time: f64, hz: u8, id: u64) -> f64 {
    let h = id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let phase = ((h >> 40) as f64 + 0.5) / 16_777_216.;
    (time * f64::from(hz) + phase).floor()
}

pub(super) fn evaluate(
    cache: &mut Option<Sample>,
    model: u32,
    distance: f32,
    quiet: bool,
    mut input: FacialInput,
    run: impl FnOnce(&FacialInput) -> FacialOutput,
) -> FacialOutput {
    let hz = rate(distance, quiet, &input);
    if let Some(prev) = cache.as_ref()
        && prev.citizen == input.citizen_id
        && prev.model == model
    {
        let dt = input.time - prev.time;
        if hz != 0
            && hz == prev.rate
            && (0.0..1.0 / f64::from(hz)).contains(&dt)
            && (prev.ev - input.ev100).abs() < 1.0
            && step(input.time, hz, prev.citizen) == step(prev.time, hz, prev.citizen)
        {
            return prev.output;
        }
        // Integrate the elapsed time only once. Reused identities and long
        // gaps retain the normal controller's reappearance policy.
        if dt > 0. && dt <= 0.25 {
            input.dt = dt as f32;
        }
    }
    let output = run(&input);
    *cache = (hz != 0).then_some(Sample {
        model,
        citizen: input.citizen_id,
        time: input.time,
        rate: hz,
        ev: input.ev100,
        output,
    });
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_faces_keep_real_time_and_stagger_work_across_the_crowd() {
        for (distance, count) in [(9.99, 121), (10., 61), (15.99, 61), (16., 31), (21., 31)] {
            let mut slots = [None; 64];
            let mut calls = [0; 64];
            let mut elapsed = [0.0; 64];
            for tick in 0..=120 {
                let mut total = 0;
                for (i, cache) in slots.iter_mut().enumerate() {
                    let input = FacialInput {
                        citizen_id: (i + 1) as u64,
                        time: f64::from(tick) / 60.,
                        dt: 1. / 60.,
                        ..Default::default()
                    };
                    let out = evaluate(cache, 1, distance, true, input, |p| {
                        calls[i] += 1;
                        total += 1;
                        if tick > 0 {
                            elapsed[i] += p.dt;
                        }
                        FacialOutput {
                            blink: p.time as f32 * 0.25,
                            ..Default::default()
                        }
                    });
                    let age = tick as f32 / 60. - out.blink * 4.;
                    assert!((-1e-5..0.051).contains(&age));
                }
                if tick > 0 && distance >= 16. {
                    assert!((12..=20).contains(&total), "burst of {total} at {tick}");
                }
            }
            assert_eq!(calls, [count; 64]);
            assert!(elapsed.into_iter().all(|sum| (1.94..=2.001).contains(&sum)));
        }
    }

    #[test]
    fn attention_camera_changes_and_discontinuities_refresh_immediately() {
        let mut slot = None;
        let mut calls = 0;
        let mut eval = |time, distance, model, quiet, input: FacialInput| {
            let sample = evaluate(
                &mut slot,
                model,
                distance,
                quiet,
                FacialInput { time, ..input },
                |_| {
                    calls += 1;
                    FacialOutput {
                        jaw_open_rad: calls as f32 / 64.,
                        ..Default::default()
                    }
                },
            )
            .jaw_open_rad;
            (sample * 64.) as u32
        };
        let idle = FacialInput {
            citizen_id: 7,
            ..Default::default()
        };
        assert_eq!(eval(1., 18., 1, true, idle), 1);
        assert_eq!(eval(1., 18., 1, true, idle), 1);
        assert_eq!(eval(1., 18., 2, true, idle), 2);
        assert_eq!(
            eval(
                1.,
                18.,
                2,
                true,
                FacialInput {
                    ev100: idle.ev100 - 2.,
                    ..idle
                }
            ),
            3
        );
        assert_eq!(
            eval(
                1.,
                18.,
                2,
                true,
                FacialInput {
                    in_conversation: true,
                    ..idle
                }
            ),
            4
        );
        assert_eq!(eval(1., 18., 2, true, idle), 5);
        assert_eq!(eval(0.999, 18., 2, true, idle), 6);
        assert_eq!(eval(1., 2., 2, true, idle), 7);
        assert_eq!(eval(1., 18., 2, false, idle), 8);
        assert_eq!(eval(1., 18., 2, true, idle), 9);
        assert_eq!(
            eval(
                1.,
                18.,
                2,
                true,
                FacialInput {
                    citizen_id: 99,
                    ..idle
                }
            ),
            10
        );
    }
}
