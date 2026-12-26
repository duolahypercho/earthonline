//! Pivots for an instrumented workshop car in the existing vehicle palette.
use anyhow::{Result, ensure};
use glam::{Mat4, Vec3};

const PARTS: [&str; 9] = [
    "Needle_Speedometer",
    "Needle_RPM",
    "Needle_Fuel",
    "Needle_Temperature",
    "SteeringWheel_Rim",
    "Wheel_FL_Spin",
    "Wheel_FR_Spin",
    "Wheel_RL_Spin",
    "Wheel_RR_Spin",
];

/// A needle's swing from empty to full in degrees, unless its node's extras say otherwise.
const SWEEP: f32 = 264.;

#[derive(Clone, Copy, Debug)]
struct Pivot {
    origin: Vec3,
    axis: Vec3,
    rest: f32,
    sweep: f32,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct Dial {
    sweep_degrees: f32,
}

#[derive(Clone, Debug)]
pub struct Instruments {
    pivots: [Pivot; 9],
    pub first_row: usize,
}

#[derive(Clone, Debug)]
pub struct Pose {
    pub first_row: usize,
    pub rows: [[f32; 4]; 27],
}

impl Instruments {
    pub(super) fn read(g: &gltf::Gltf, tags: &mut [u32], first_row: usize) -> Result<Option<Self>> {
        if !g.nodes().any(|n| n.name() == Some("DashboardControls")) {
            return Ok(None);
        }
        let mut pivots = [None; 9];
        let scene = g.default_scene().or_else(|| g.scenes().next()).unwrap();
        let mut stack: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
        // The panel pass already checked this hierarchy for cycles and singular matrices.
        while let Some((n, parent)) = stack.pop() {
            let world = parent * Mat4::from_cols_array_2d(&n.transform().matrix());
            stack.extend(n.children().map(|child| (child, world)));
            let Some(i) = PARTS.iter().position(|&s| Some(s) == n.name()) else {
                continue;
            };
            ensure!(pivots[i].is_none(), "duplicate {}", PARTS[i]);
            let axis = world.transform_vector3(Vec3::X).normalize();
            let rest = if i < 4 {
                let [x, y, z, w] = n.transform().decomposed().1;
                ensure!(
                    y.abs() + z.abs() < 0.0001,
                    "expected local X rotation on {}",
                    PARTS[i]
                );
                2. * x.atan2(w)
            } else {
                0.
            };
            let sweep = n.extras().as_ref()
                .and_then(|e| serde_json::from_str::<Dial>(e.get()).ok())
                .map_or(SWEEP, |d| d.sweep_degrees);
            ensure!(sweep.is_finite() && sweep.abs() <= 360., "invalid sweep on {}", PARTS[i]);
            pivots[i] = Some(Pivot {
                origin: world.transform_point3(Vec3::ZERO),
                axis,
                rest,
                sweep: sweep.to_radians(),
            });
            tags[n.index()] = 17 + i as u32;
        }
        ensure!(
            pivots.iter().all(Option::is_some),
            "incomplete dashboard rig"
        );
        Ok(Some(Self {
            pivots: pivots.map(Option::unwrap),
            first_row,
        }))
    }

    /// Rigid transforms are relative to the baked GLB pose, including initial gauge readings.
    pub fn pose(&self, readings: [f32; 4], rack: f32, wheels: [(f32, f32); 4]) -> Pose {
        let mut pose = Pose {
            first_row: self.first_row,
            rows: [[0.; 4]; 27],
        };
        for (i, p) in self.pivots.iter().enumerate() {
            let r = match i {
                0..=3 => Mat4::from_axis_angle(
                    p.axis,
                    readings[i].clamp(0., 1.) * p.sweep - p.rest,
                ),
                // The authored steering clip gives 294 degrees at 28 degrees of rack lock.
                4 => Mat4::from_axis_angle(p.axis, -10.5 * rack),
                _ => {
                    let (spin, steer) = wheels[i - 5];
                    Mat4::from_rotation_y(steer) * Mat4::from_rotation_x(spin)
                }
            };
            let m = Mat4::from_translation(p.origin) * r * Mat4::from_translation(-p.origin);
            pose.rows[i * 3..i * 3 + 3].copy_from_slice(&m.transpose().to_cols_array_2d()[..3]);
        }
        pose
    }
}
