//! Camera calculations shared by regular play and the reloadable module.
//! Only the host's scalar inputs and outputs survive a frame.

use super::abi::*;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

struct Flight {
    eye: [f64; 3],
    yaw: f64,
    pitch: f64,
}

impl Flight {
    fn advance(&mut self, input: &FlyInput) {
        self.yaw = (self.yaw + input.yaw_delta).rem_euclid(std::f64::consts::TAU);
        self.pitch = (self.pitch + input.pitch_delta).clamp(-input.pitch_limit, input.pitch_limit);

        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let forward = [sy * cp, sp, -cy * cp];
        let right = [cy, 0., sy];
        let up = [0., 1., 0.];
        let [f, r, u] = input.axes;
        let movement = std::array::from_fn(|i| forward[i] * f + right[i] * r + up[i] * u);
        // Normalize only once so diagonals keep the same cruising speed.
        let inverse = dot(movement, movement).sqrt().recip();
        let direction = if inverse.is_finite() && inverse > 0. {
            movement.map(|axis| axis * inverse)
        } else {
            [0.; 3]
        };
        for (pos, axis) in self.eye.iter_mut().zip(direction) {
            *pos += axis * input.speed * input.dt;
        }
    }
}

pub fn fly(input: &FlyInput) -> FlyOutput {
    let mut pose = Flight { eye: input.eye, yaw: input.yaw, pitch: input.pitch };
    pose.advance(input);
    FlyOutput { eye: pose.eye, yaw: pose.yaw, pitch: pose.pitch }
}

struct WalkingFocus {
    depths: std::ops::RangeInclusive<f64>,
    bias_dioptres: f64,
}

pub fn focus(input: &FocusInput) -> f64 {
    // Follow depth along the view axis. The camera already eases the boom.
    let offset = std::array::from_fn(|i| input.shoulders[i] - input.eye[i]);
    let depth = dot(offset, input.forward);
    // Bias focus down the path by 0.05 dioptres. At the walking FOV that
    // costs <0.75 px at 1080p even at night, within the in-focus band.
    let lens = WalkingFocus { depths: 1.0..=8.0, bias_dioptres: 0.05 };
    if lens.depths.contains(&depth) {
        (depth.recip() - lens.bias_dioptres).recip()
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_new_heading_applies_to_all_axes_in_the_same_step() {
        let mut input = FlyInput {
            eye: [1., 2., 3.],
            yaw: -0.125,
            pitch: -0.25,
            yaw_delta: std::f64::consts::FRAC_PI_2 + 0.125,
            pitch_delta: 0.25,
            pitch_limit: 1.5,
            axes: [1.; 3],
            speed: 12.,
            dt: 1. / 60.,
        };
        let moved = fly(&input);
        let travel = input.speed * input.dt / 3_f64.sqrt();
        for (x, start) in moved.eye.into_iter().zip(input.eye) {
            assert!((x - start - travel).abs() < 1e-12);
        }
        input.axes = [0.; 3];
        input.yaw_delta = 0.;
        input.pitch_delta = 9.;
        let still = fly(&input);
        assert_eq!(still.eye, input.eye);
        assert_eq!(still.pitch, input.pitch_limit);
        assert_eq!(still.yaw, std::f64::consts::TAU - 0.125);
    }

    #[test]
    fn focus_uses_projected_depth_and_releases_outside_the_band() {
        let at = |depth| focus(&FocusInput {
            shoulders: [100., 0., depth],
            eye: [-100., 0., 0.],
            forward: [0., 0., 1.],
        });
        for d in [1.0, 8.0] {
            assert!((at(d).recip() - (d.recip() - 0.05)).abs() < 1e-12);
        }
        assert!(at(0.99).is_nan());
        assert!(at(8.01).is_nan());
        assert!(at(f64::NAN).is_nan());
    }
}
