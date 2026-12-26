//! The parts the driver looks at that move: the steering wheel and the speed and engine needles
//! of any body that names them (`SteeringWheel_Rim` / `SteeringWheel_Hub`, `Needle_Speedometer`,
//! `Needle_RPM`). The cook marks their vertices and measures their pivots and axes; the renderer
//! puts a table of them after the joint rows, and `agents_common.wgsl` turns them from the
//! car's own instance: steer, speed and the engine's speed. The same table holds where each body's
//! two screens are, so their pictures (agents_draw.wgsl `ag_cockpit_screen`) sit on the glass.

use crate::library::Library;
use glam::{Mat3, Vec3};

/// Vertex parts (`AgentVertex::tag` bits 16..24), free between the workshop's 25 and the
/// local coupe's 32. agents_common.wgsl reads the same numbers.
pub const PART_STEERING_WHEEL: u32 = 27;
pub const PART_NEEDLE_SPEED: u32 = 28;
pub const PART_NEEDLE_RPM: u32 = 29;

/// The dials' full scales: the project's record (eo-player vehicle/instruments.rs `fractions`,
/// 120 mph and 8000 rpm).
pub const SPEED_FULL_MPS: f32 = 120.0 * 0.44704;
pub const RPM_FULL: f32 = 8000.0;

/// The car instance's `clip` bits that carry the engine's speed as a share of [`RPM_FULL`]
/// (bits 16..24 are the wear's, 24..32 the bus livery's).
pub const CLIP_RPM_MASK: u32 = 0xfff;

/// Eight rows a model: wheel hub, wheel axis, speed pivot, speed axis, rpm pivot, rpm axis,
/// cluster screen, centre screen. A zero axis: the body has no such part. A screen row is its
/// middle (x, y) and half size (x, y) in the body's own metres; a zero size: no such screen.
pub type Rows = [[f32; 4]; 8];

/// A screen farther than this from the middle is the driver's cluster, else the centre one:
/// every body's centre screen ends at 0.22 m or less, its cluster screen lies past it (the files).
const CLUSTER_X_M: f32 = 0.22;

/// The table's mark in its last row, so a shader reads it only when it is there.
pub const MAGIC: f32 = 27041.0;

pub fn part_of(node: &str) -> Option<u32> {
    match node {
        "SteeringWheel_Rim" | "SteeringWheel_Hub" => Some(PART_STEERING_WHEEL),
        "Needle_Speedometer" => Some(PART_NEEDLE_SPEED),
        "Needle_RPM" => Some(PART_NEEDLE_RPM),
        _ => None,
    }
}

pub fn clip_with_rpm(clip: u32, rpm: f64) -> u32 {
    let share = (rpm as f32 / RPM_FULL).clamp(0.0, 1.0);
    (clip & !CLIP_RPM_MASK) | (share * CLIP_RPM_MASK as f32).round() as u32
}

/// What the cook gathers from a body's nodes and turns into its [`Rows`].
#[derive(Clone, Debug, Default)]
pub struct Rig {
    pub wheel: Vec<Vec3>,
    /// Every needle's node origin, the still ones too: they lie on the dials' face.
    pub dials: Vec<Vec3>,
    pub speed: Option<Vec3>,
    pub rpm: Option<Vec3>,
    /// The cluster screen's and the centre screen's bounds.
    pub screens: [Option<(Vec3, Vec3)>; 2],
}

/// The direction the points spread least in, turned to +z (away from the driver): a ring's or a
/// flat face's normal. None when the points span no plane.
pub fn plane_normal(points: &[Vec3]) -> Option<Vec3> {
    if points.len() < 3 {
        return None;
    }
    let mean = points.iter().copied().sum::<Vec3>() / points.len() as f32;
    let mut c = Mat3::ZERO;
    for &p in points {
        let d = p - mean;
        c = c + Mat3::from_cols(d * d.x, d * d.y, d * d.z);
    }
    let trace = c.x_axis.x + c.y_axis.y + c.z_axis.z;
    // the largest direction of (trace - c) is the smallest of c
    let flipped = Mat3::from_diagonal(Vec3::splat(trace)) - c;
    let mut n = Vec3::new(0.0, -0.3, 0.95).normalize();
    for _ in 0..200 {
        n = (flipped * n).normalize_or_zero();
    }
    // points on one line leave the normal free
    let across = points.iter().map(|&p| (p - mean).cross(n).length_squared()).sum::<f32>();
    let spread = points.iter().map(|&p| (p - mean).length_squared()).sum::<f32>();
    if n == Vec3::ZERO || spread <= 0.0 || across <= 0.0 {
        return None;
    }
    Some(if n.z < 0.0 { -n } else { n })
}

impl Rig {
    /// A vertex of a screen's glass.
    pub fn screen(&mut self, at: Vec3) {
        let which = usize::from(at.x <= CLUSTER_X_M);
        let (lo, hi) = self.screens[which].get_or_insert((at, at));
        (*lo, *hi) = (lo.min(at), hi.max(at));
    }

    pub fn rows(&self) -> Option<Rows> {
        let mut rows = [[0.0; 4]; 8];
        if !self.wheel.is_empty() {
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for &p in &self.wheel {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            if let Some(axis) = plane_normal(&self.wheel) {
                rows[0] = ((lo + hi) * 0.5).extend(0.0).to_array();
                rows[1] = axis.extend(0.0).to_array();
            }
        }
        // the dial face's normal from the needle pivots; two dials alone leave it free, and a
        // cluster then leans some 15 degrees back to the eye (measured on the sedan and wagon)
        let face = plane_normal(&self.dials).filter(|n| n.z > 0.8).unwrap_or(Vec3::new(0.0, -0.26, 0.966));
        for (row, pivot) in [(2, self.speed), (4, self.rpm)] {
            if let Some(at) = pivot {
                rows[row] = at.extend(0.0).to_array();
                rows[row + 1] = face.extend(0.0).to_array();
            }
        }
        for (row, screen) in (6..).zip(self.screens) {
            if let Some((lo, hi)) = screen {
                let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
                rows[row] = [mid.x, mid.y, half.x.max(1e-3), half.y.max(1e-3)];
            }
        }
        (rows != [[0.0; 4]; 8]).then_some(rows)
    }
}

/// The joint rows as the GPU gets them: `lib.bones`, then eight rows a model, then one row with the
/// table's first row, the model count and [`MAGIC`].
pub fn bones_with_table(lib: &Library) -> Vec<[f32; 4]> {
    let mut out = lib.bones.clone();
    let cockpits = &lib.meta.vehicle_cockpits;
    if cockpits.is_empty() {
        return out;
    }
    let first = out.len();
    for model in 0..lib.models.len() as u32 {
        out.extend(cockpits.get(&model).copied().unwrap_or([[0.0; 4]; 8]));
    }
    out.push([first as f32, lib.models.len() as f32, MAGIC, 0.0]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(tilt: f32) -> Vec<Vec3> {
        let lean = glam::Quat::from_rotation_x(-tilt);
        (0..48)
            .map(|i| {
                let a = i as f32 / 48.0 * std::f32::consts::TAU;
                Vec3::new(0.37, 0.84, 0.4) + lean * Vec3::new(0.185 * a.cos(), 0.185 * a.sin(), 0.0)
            })
            .collect()
    }

    #[test]
    fn a_tilted_wheel_gives_its_hub_and_axis() {
        let rows = Rig { wheel: ring(0.45), ..Default::default() }.rows().unwrap();
        assert!((Vec3::from_slice(&rows[0]) - Vec3::new(0.37, 0.84, 0.4)).length() < 1e-3);
        let want = glam::Quat::from_rotation_x(-0.45) * Vec3::Z;
        assert!(Vec3::from_slice(&rows[1]).dot(want) > 0.999);
        assert_eq!(rows[3], [0.0; 4], "no needle");
    }

    #[test]
    fn needles_turn_about_the_dial_face() {
        let dials = vec![Vec3::new(0.317, 0.859, 0.691), Vec3::new(0.438, 0.859, 0.691), Vec3::new(0.523, 0.837, 0.685), Vec3::new(0.232, 0.837, 0.685)];
        let rows = Rig { speed: Some(dials[0]), dials, ..Default::default() }.rows().unwrap();
        let axis = Vec3::from_slice(&rows[3]);
        assert!(axis.z > 0.9 && axis.x.abs() < 0.02, "{axis}");
    }

    #[test]
    fn a_screen_past_the_middle_is_the_cluster() {
        let mut rig = Rig::default();
        for x in [0.33, 0.59, 0.02, 0.22] {
            rig.screen(Vec3::new(x, 1.3, 1.1));
            rig.screen(Vec3::new(x, 1.38, 1.14));
        }
        let rows = rig.rows().unwrap();
        assert!((rows[6][0] - 0.46).abs() < 1e-4 && (rows[6][2] - 0.13).abs() < 1e-4, "{:?}", rows[6]);
        assert!((rows[7][0] - 0.12).abs() < 1e-4 && (rows[7][3] - 0.04).abs() < 1e-4, "{:?}", rows[7]);
    }

    #[test]
    fn the_shader_knows_the_mirrors_slot() {
        // agents_draw.wgsl AG_SLOT_MIRROR is this place plus one
        assert_eq!(crate::automotive::SLOTS[19].0, "VehicleMirror");
    }

    #[test]
    fn the_engine_speed_keeps_the_other_bits() {
        let c = clip_with_rpm(0xabcd_0000, 4000.0);
        assert_eq!(c & !CLIP_RPM_MASK, 0xabcd_0000);
        assert!((c & CLIP_RPM_MASK) as i64 - 2048 < 2);
        assert_eq!(clip_with_rpm(0, 20000.0), CLIP_RPM_MASK);
    }

    #[test]
    fn the_table_sits_after_the_bones_and_says_so() {
        let mut lib = Library { bones: vec![[1.0; 4]; 3], models: vec![Default::default(); 2], ..Default::default() };
        assert_eq!(bones_with_table(&lib).len(), 3, "no cockpit, no table");
        lib.meta.vehicle_cockpits.insert(1, [[2.0; 4]; 8]);
        let out = bones_with_table(&lib);
        assert_eq!(out.len(), 3 + 16 + 1);
        assert_eq!(out[19], [3.0, 2.0, MAGIC, 0.0]);
        assert_eq!(out[11], [2.0; 4]);
    }
}
