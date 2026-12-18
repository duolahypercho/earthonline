//! Predict which way to extend the streamers' best-detail view.
//! The predictor lives for one observation. Its layout is private to the
//! current generation. The next observation resumes from the wire state.

use super::abi::*;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Seconds over which the turn rate is smoothed.
const RATE_TAU_S: f32 = 0.06;

struct Turn {
    last: Option<(f64, f32, f32)>,
    yaw_rate: f32,
    pitch_rate: f32,
}

impl Turn {
    fn resume(state: ViewState) -> Self {
        Self {
            last: (state.initialized != 0).then_some((state.t, state.yaw, state.pitch)),
            yaw_rate: state.yaw_rate,
            pitch_rate: state.pitch_rate,
        }
    }

    fn observe(&mut self, input: &ViewInput) -> ViewState {
        let now = (input.t, input.yaw, input.pitch);
        let (t, yaw, pitch) = match self.last {
            Some((t0, y0, p0)) if input.t > t0 => {
                let dt = (input.t - t0) as f32;
                let mut turn = (input.yaw - y0 + PI).rem_euclid(TAU) - PI;
                if turn <= -PI {
                    turn += TAU;
                }
                let (iy, ip) = (turn / dt, (input.pitch - p0) / dt);
                // A jump (teleport, path change) is not a turn.
                let (iy, ip) = if dt > 0.5 || iy.abs() > 60.0 { (0.0, 0.0) } else { (iy, ip) };
                let a = 1.0 - (-dt / RATE_TAU_S).exp();
                self.yaw_rate += (iy - self.yaw_rate) * a;
                self.pitch_rate += (ip - self.pitch_rate) * a;
                now
            }
            // Additional views at this instant still get their own frustum.
            Some(last) => last,
            None => now,
        };
        ViewState { t, yaw, pitch, yaw_rate: self.yaw_rate, pitch_rate: self.pitch_rate, initialized: 1 }
    }
}

pub fn predict(input: &ViewInput) -> ViewOutput {
    let state = Turn::resume(input.state).observe(input);
    let m = input.margin_deg.to_radians();
    let half_v = (input.fov_y_deg.to_radians() * 0.5).min(FRAC_PI_2);
    let half_h = (half_v.tan() * input.aspect.max(0.1)).atan();
    let (ty, tp) = (state.yaw_rate * input.predict_s, state.pitch_rate * input.predict_s);
    ViewOutput {
        state,
        left: (half_h + m + (-ty).max(0.0)).min(PI),
        right: (half_h + m + ty.max(0.0)).min(PI),
        up: (half_v + m + tp.max(0.0)).min(PI),
        down: (half_v + m + (-tp).max(0.0)).min(PI),
        half_h,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(t: f64, yaw: f32, pitch: f32, state: ViewState) -> ViewOutput {
        predict(&ViewInput {
            t, yaw: yaw.to_radians(), pitch: pitch.to_radians(), state,
            fov_y_deg: 52., aspect: 16. / 9., margin_deg: 35., predict_s: 0.3,
        })
    }

    #[test]
    fn across_north_and_an_earlier_clock_the_turn_survives() {
        let first = sample(1., 359., 2., ViewState::default());
        let second = sample(1.02, 1., 1., first.state);
        assert!(second.right > second.left && second.down > second.up);
        assert!(second.state.yaw_rate > 0. && second.state.pitch_rate < 0.);
        let other = sample(1., 180., 5., second.state);
        assert_eq!(other.state, second.state);
        assert_eq!(sample(1.02, 90., 9., other.state).state, second.state);
        assert_eq!(sample(1.04, 3., 0., second.state), sample(1.04, 3., 0., other.state));
    }

    #[test]
    fn jumps_do_not_generate_a_leading_edge() {
        let first = sample(0., 0., 0., ViewState::default());
        for jump in [sample(0.01, 130., -10., first.state), sample(2., 25., 20., first.state)] {
            assert_eq!(jump.left, jump.right);
            assert_eq!(jump.up, jump.down);
        }
    }
}
