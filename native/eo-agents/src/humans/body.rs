//! Local offsets around the shared skeleton in metres. The same profile is
//! sampled at every detail level, independent of the outfit palette.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Body {
    pub(super) athletic: f32,
    pub(super) mass: f32,
    pub(super) hips: f32,
    pub(super) seat: f32,
    frame: Option<f32>,
}

impl Shape {
    pub(super) fn fitted(mut self) -> Self {
        if let Some(build) = self.build {
            // Measure around the fixed bind in metres. Keep limb volume
            // independent of the local changes to the rib cage and waist.
            let athletic = 1.6 * (build.muscle - 0.32);
            let mass = 1.7 * (build.fat - 0.30);
            self.body = Some(Body {
                athletic,
                mass,
                hips: 1.8 * build.hips + 0.4 * build.frame,
                seat: 19. * build.seat + 4. * build.frame,
                frame: Some(build.frame),
            });
            self.waist =
                0.143 - 0.011 * build.frame + 0.026 * build.waist + 0.028 * mass + 0.002 * athletic;
            self.chest =
                0.174 - 0.006 * build.frame + 0.010 * build.chest + 0.014 * athletic + 0.013 * mass;
            return self;
        }
        // Twelve builds per frame. Vary muscle, abdominal mass and pelvis
        // independently so wide shoulders need not imply a larger waist.
        let [athletic, mass, hips] = [
            [0.55, -0.10, 0.00],
            [-0.26, 0.62, 0.43],
            [-0.58, -0.67, -0.40],
            [0.89, 0.29, 0.12],
            [-0.21, 0.10, 0.81],
            [0.08, -0.41, -0.68],
            [-0.44, 0.86, 0.65],
            [0.27, 0.02, -0.50],
            [0.59, -0.47, 0.58],
            [-0.63, 0.23, -0.33],
            [0.05, 0.46, 0.22],
            [0.32, -0.23, 0.72],
        ][(self.body_index / 2 + 4 * usize::from(self.female)) % 12];
        self.body = Some(Body {
            athletic,
            mass,
            hips,
            seat: 6. * hips,
            frame: None,
        });
        self.waist = if self.female { 0.133 } else { 0.153 } + 0.031 * mass - 0.004 * athletic
            + 0.003 * hips;
        self.chest = if self.female { 0.164 } else { 0.182 } + 0.018 * athletic + 0.013 * mass;
        self
    }

    pub(super) fn waist_depth(&self) -> f32 {
        let Some(build) = self.build else {
            return 0.105;
        };
        let body = self.body.unwrap();
        0.105 + 0.016 * build.waist + 0.016 * body.mass - 0.005 * build.frame
            + 0.003 * body.athletic
    }

    pub(super) fn hip_width(&self) -> f32 {
        if let Some(b) = self.body {
            let base = if let Some(frame) = b.frame {
                0.185 + 0.005 * frame
            } else if self.female {
                0.19
            } else {
                0.18
            };
            base + 0.014 * b.hips + 0.013 * b.mass + 0.003 * b.athletic
        } else {
            0.179 + (self.waist - 0.155) * 0.5 + if self.female { 0.012 } else { 0. }
        }
    }
}

fn bell(t: f32) -> f32 {
    (-t * t).exp()
}

impl Body {
    pub(super) fn frame(self, female: bool) -> f32 {
        self.frame.unwrap_or(if female { 1. } else { -1. })
    }

    // Use the skull's meridians all the way to the collar. The last two
    // rows turn forward under the chin, between the two sides of the jaw.
    pub(super) fn neck(self, female: bool, row: usize, sn: f32, cs: f32) -> Vec3 {
        let [h, z, width, depth, underside] = [
            [1.395, -0.001, 0.064, 0.048, 0.],
            [1.438, -0.003, 0.062, 0.051, 0.],
            [1.462, -0.003, 0.062, 0.056, 0.],
            [1.481, -0.005, 0.061, 0.060, 0.],
            [1.498, -0.004, 0.057, 0.061, 0.],
            [1.511, -0.003, 0.055, 0.061, 0.],
            [1.522, -0.002, 0.055, 0.062, 0.002],
            [1.529, -0.001, 0.055, 0.063, 0.013],
            [1.533, 0.000, 0.055, 0.064, 0.023],
        ][row];
        let frame = 0.004 * self.athletic + 0.006 * self.mass - 0.003 * (1. + self.frame(female));
        let gain = frame * bell((h - 1.509) / 0.064);
        let path = 0.37 + (h - 1.46) * 9.9;
        let ridge = 0.0045 * bell((cs.acos() - path) / 0.24) * bell((h - 1.52) / 0.057);
        let nape = 0.006 * bell((h - 1.478) / 0.045) * (-cs).max(0.);
        let throat = if let Some(frame) = self.frame {
            0.0035 - 0.0015 * frame
        } else if female {
            0.002
        } else {
            0.005
        };
        let front = cs.max(0.);
        Vec3::new(
            sn * (width + gain + ridge + nape),
            h,
            z + cs * (depth + gain * 0.72 + ridge + nape * 0.56)
                + throat * bell((h - 1.514) / 0.011) * front.powi(16)
                + underside * front.powi(4),
        )
    }

    pub(super) fn shoe(self, m: &mut Mesh, s: &Shape, side: f32, boot: bool, cuff: f32) {
        // The sole widens across the ball, with an inset medial arch. The
        // toe turns up past the flex point used by the walk cycle.
        let boot = boot && !s.training;
        let sole = if boot {
            Vec3::splat(0.105)
        } else {
            Vec3::new(0.85, 0.84, 0.79)
        };
        let origin = Vec3::X * side * 0.116;
        let n = [48, 22, 12, 8][s.detail];
        let start = m.points.len();
        let opening = if s.training {
            cuff + 0.012
        } else {
            cuff + 0.026
        };
        let width = if boot { 0.048 } else { 0.045 };
        let tread = if boot { 0.031 } else { 0.024 };
        m.rings(
            origin,
            Quat::IDENTITY,
            &[
                [0., 0.002, 0.068, 0.051, 0.136],
                [0., 0.006, 0.067, 0.055, 0.141],
                [0., tread - 0.003, 0.067, 0.055, 0.141],
                [0., tread, 0.067, 0.054, 0.14],
            ],
            &[],
            Paint::Solid(sole),
            n,
        );
        m.rings(
            origin,
            Quat::IDENTITY,
            &[
                [0., tread - 0.002, 0.067, 0.053, 0.139],
                [0., 0.039, 0.066, 0.052, 0.139],
                [0., 0.049, 0.061, 0.051, 0.133],
                [0., 0.060, 0.049, 0.049, 0.119],
                [0., 0.075, 0.038, 0.046, 0.105],
                [0., 0.090, 0.026, 0.044, 0.089],
                [0., 0.098, 0.015, 0.044, 0.078],
                [0., opening - 0.004, 0.005, width, 0.064],
                [0., opening, 0., width - 0.006, 0.054],
            ],
            &[],
            Paint::Shoes(1.),
            n,
        );
        for (i, v) in m.points[start..].iter_mut().enumerate() {
            let (sn, cs) = (TAU * (i % n as usize) as f32 / n as f32).sin_cos();
            let z = v.p.z;
            let row = i / n as usize;
            let ground = ((0.104 - v.p.y) / 0.048).clamp(0., 1.);
            let ball = bell((z - 0.139) / 0.052);
            let arch = bell((z - 0.038) / 0.049);
            let heel = bell((z + 0.027) / 0.061);
            let inner = (-sn * side).max(0.);
            let contour =
                0.46 * cs * cs + 0.083 * ball - 0.23 * heel - (0.111 + inner * 0.156) * arch;
            v.p.x += (v.p.x - origin.x) * ground * contour;
            v.p.x -= side * ground * 0.008 * bell((z - 0.203) / 0.059);
            v.p.y += ground
                * (0.012 * ((z - 0.153) / 0.055).max(0.).powi(2) + (0.0015 + inner * 0.006) * arch);
            // Fold the padded opening over the collar. The tongue rises
            // between the laces and the heel cups the Achilles tendon.
            if row >= 9 {
                let rim = ((row - 9) as f32 * 0.5).min(1.);
                let tongue = cs.max(0.).powi(4);
                let counter = (-cs).max(0.).powi(3);
                v.p.y += rim * (0.020 * tongue + 0.011 * counter - 0.003 * sn * side);
                v.p.z += rim * (0.003 * tongue - 0.004 * counter);
            }
        }
        if let Some(build) = s.build {
            // Preserve the ankle opening, the tread height and the flex
            // point. Grow the forefoot more than the heel.
            for v in &mut m.points[start..] {
                let fade = ((0.108 - v.p.y) / 0.052).clamp(0., 1.);
                let size = build.shoe * fade;
                v.p.x += (v.p.x - origin.x) * (0.08 * size);
                let toe = ((v.p.z - 0.14) / 0.065).clamp(0., 1.);
                v.p.z += size * (0.028 * toe + 0.12 * v.p.z.min(0.));
            }
        }
        if s.detail < 2 {
            // Follow the curved vamp, including the crowns of the crossed laces.
            let stride = n as usize;
            let edge = (stride + 6) / 12;
            let vamp = [8, 9, 10].map(|row| {
                [stride - edge, 0, edge].map(|col| m.points[start + row * stride + col].p)
            });
            let at = |u: f32, t: f32| {
                let col = (u + 1.) as usize;
                let row = usize::from(t >= 0.5);
                let surface = vamp[row][col].lerp(vamp[row + 1][col], 2. * t - row as f32);
                surface + Vec3::new(0., 0.0032, 0.0015)
            };
            let lace = Paint::Solid(sole * 0.93);
            for j in 0..4 {
                for k in [-1., 1.] {
                    let t = j as f32 / 4.;
                    let b = at(0., t + 0.125) + Vec3::Y * (0.002 * k);
                    m.tube(at(k, t), b, 0.0022, 0.0023, lace);
                    m.tube(b, at(-k, t + 0.25), 0.0023, 0.0022, lace);
                }
            }
        }
    }
}
