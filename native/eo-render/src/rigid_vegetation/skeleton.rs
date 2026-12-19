//! The weather driver and bind hierarchy for the assembled street fig.
//! Pivots and GPU palette rows are tree-local, Y up, in metres. A joint
//! rotates about its bind pivot before inheriting its parent's displacement.

mod weather;

use super::assembly::wind::directional::Provider;
use super::{
    motion::{Bounds, Joint, subtree_bounds},
    source::VerifiedFig,
    wind_load::WindLoads,
};
use anyhow::{Result, ensure};
use glam::{Mat3, Quat, Vec3};
use std::sync::Arc;

pub type Transform = [[f32; 4]; 3];

/// Current and previous affine deltas in one contiguous GPU upload.
/// Both halves use the original joint order, with no palette remapping.
#[derive(Debug)]
pub struct Palette {
    rig: [u8; 32],
    rows: Arc<[Transform]>,
    history: Option<weather::History>,
}

impl Palette {
    /// A visitor never borrows mutable solver state. Rows are shared until
    /// a concurrent frame needs to write while the visitor is still active.
    pub(super) fn snapshot(&self) -> Self {
        Self {
            rig: self.rig,
            rows: self.rows.clone(),
            history: None,
        }
    }
    pub fn current(&self) -> &[Transform] {
        &self.rows[..self.rows.len() / 2]
    }

    pub fn previous(&self) -> &[Transform] {
        &self.rows[self.rows.len() / 2..]
    }

    pub fn rig_digest(&self) -> [u8; 32] {
        self.rig
    }

    pub fn matrices(&self) -> &[Transform] {
        &self.rows
    }

    pub(crate) fn stop_motion(&mut self) {
        let n = self.rows.len() / 2;
        Arc::make_mut(&mut self.rows).copy_within(..n, n);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Wind {
    pub seconds: f32,
    pub direction_xz: [f32; 2],
    pub amplitude_m: f32,
    /// Normalized sustained wind rate for rigs without source loads.
    pub speed: f32,
    /// Instantaneous world air speed, including the weather gust exactly once.
    pub speed_m_s: f32,
}

const IDENTITY: Transform = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];

#[derive(Debug)]
pub struct Skeleton {
    rig: [u8; 32],
    joints: Vec<Joint>,
    swept: Vec<Option<Bounds>>,
    loads: Option<Arc<WindLoads>>,
    exposure: Option<Arc<[Provider]>>,
}

impl Skeleton {
    pub fn new(rig: [u8; 32], joints: &[Joint]) -> Result<Self> {
        ensure!(rig != [0; 32], "missing wind rig digest");
        ensure!(
            !joints.is_empty() && joints.len() <= 65536,
            "invalid joint count"
        );
        for (i, j) in joints.iter().enumerate() {
            ensure!(
                j.parent.is_none() == (i == 0),
                "expected a single root at joint zero"
            );
            ensure!(
                j.angle_limit_rad <= std::f32::consts::PI,
                "unbounded joint {i}"
            );
            ensure!(
                (i != 0 && j.pivot[1] >= 1.90) || j.angle_limit_rad == 0.,
                "unfixed root or walking-height joint {i}"
            );
        }
        // Accumulate the entire ancestor chain. The margin is numerical, not
        // a substitute for validating the driver's rotations against the rig.
        let swept = subtree_bounds(joints, 0.001)?;
        Ok(Self {
            rig,
            joints: joints.to_vec(),
            swept,
            loads: None,
            exposure: None,
        })
    }

    /// Verify source connectivity before any device buffers are committed.
    pub fn from_fig(fig: &VerifiedFig) -> Result<Self> {
        let mut skel = Self::new(fig.rig_digest, &fig.joints)?;
        let loads = WindLoads::from_fig(fig)?;
        ensure!(
            loads.rig_digest == skel.rig && loads.joints.len() == skel.joints.len(),
            "weather loads belong to a different fig"
        );
        for (i, (load, joint)) in loads.joints.iter().zip(&skel.joints).enumerate() {
            ensure!(
                load.parent == joint.parent
                    && load.parent_pivot_m.to_array() == joint.pivot
                    && load.tip_m.is_finite()
                    && load.axis.is_finite()
                    && load.cop_m.is_finite()
                    && load.length_m.is_finite()
                    && load.length_m >= 0.
                    && (joint.angle_limit_rad == 0.
                        || (load.length_m > 0. && load.resolved.is_some())),
                "invalid weather attachment at joint {i}"
            );
        }
        skel.loads = Some(Arc::new(loads));
        Ok(skel)
    }

    /// Prepare the projected branch loads once during optional model admission.
    /// A pose update only borrows the immutable, shared provider table.
    pub(super) fn prepare_exposure(mut self, fig: &VerifiedFig) -> Result<Self> {
        use super::assembly::wind::directional::bake::bake;
        use glam::DVec3;
        use sha2::{Digest, Sha256};
        let loads = self
            .loads
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("directional response needs physical loads"))?;
        ensure!(
            self.exposure.is_none()
                && self.rig == fig.rig_digest
                && loads.joints.len() == fig.joints.len(),
            "duplicate or mismatched wind preparation"
        );
        let manifest: [u8; 32] = Sha256::digest(super::source::MANIFEST.as_bytes()).into();
        let tips: Vec<_> = loads
            .joints
            .iter()
            .map(|j| {
                let [x, y, z] = j.tip_m.as_dvec3().to_array();
                [x, z, y]
            })
            .collect();
        let data = bake(fig, &tips, manifest)?;
        let rows = data.rows(manifest, self.rig, loads.joints.len())?;
        let mut providers = Vec::with_capacity(loads.joints.len());
        for (load, row) in loads.joints.iter().zip(rows) {
            let drag = f64::from(load.branch.subtree_area_m2);
            let [x, y, z] = (load.cop_m - load.tip_m).as_dvec3().to_array();
            let physical = row.projected[..3].iter().sum();
            providers.push(Provider::from_bake(
                row,
                physical,
                drag,
                DVec3::new(x, z, y),
            )?);
        }
        self.exposure = Some(providers.into());
        Ok(self)
    }

    pub fn swept(&self) -> &[Option<Bounds>] {
        &self.swept
    }

    pub fn bind_pose(&self) -> Palette {
        Palette {
            rig: self.rig,
            rows: vec![IDENTITY; 2 * self.joints.len()].into(),
            history: self
                .loads
                .as_ref()
                .map(|_| weather::History::new(self.joints.len())),
        }
    }

    /// A missing previous frame (teleport, time jump, first frame or switch)
    /// copies current geometry. No velocities are reconstructed across a cut.
    pub fn update(
        &self,
        palette: &mut Palette,
        yaw: f32,
        now: Wind,
        prior: Option<Wind>,
    ) -> Result<()> {
        let n = self.joints.len();
        ensure!(
            self.rig == palette.rig && palette.rows.len() == 2 * n,
            "wind palette belongs to another rig"
        );
        ensure!(yaw.is_finite(), "nonfinite tree direction");
        let valid = |w: Wind| {
            w.seconds.is_finite()
                && w.seconds.abs() <= f32::MAX / 32.
                && w.direction_xz.into_iter().all(f32::is_finite)
                && w.amplitude_m.is_finite()
                && w.amplitude_m >= 0.
                && w.speed.is_finite()
                && w.speed_m_s.is_finite()
                && w.speed_m_s >= 0.
        };
        ensure!(valid(now) && prior.is_none_or(valid), "invalid wind");
        if let Some(loads) = self.loads.as_ref() {
            let history = palette
                .history
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("missing physical history"))?;
            let out = weather::advance(
                &self.joints,
                loads,
                self.exposure.as_deref(),
                Arc::make_mut(&mut palette.rows),
                history,
                yaw,
                now,
                prior,
            );
            if out.is_err() {
                palette.stop_motion();
            }
            return out;
        }
        ensure!(
            palette.history.is_none(),
            "weather palette used without source loads"
        );
        let (current, previous) = Arc::make_mut(&mut palette.rows).split_at_mut(n);
        let local = Quat::from_rotation_y(-yaw);
        let calculate = |dst: &mut [Transform], w: Wind| {
            let [dx, dz] = w.direction_xz;
            let direction = local * Vec3::new(dx, 0., dz).normalize_or_zero();
            let axis = Vec3::Y.cross(direction).normalize_or_zero();
            if axis == Vec3::ZERO || w.amplitude_m == 0. {
                dst.fill(IDENTITY);
                return;
            }
            let amplitude = (w.amplitude_m / 0.65).min(1.);
            let rate = 0.72 + 0.83 * w.speed.clamp(0., 1.);
            let t = w.seconds * rate;
            for (i, j) in self.joints.iter().enumerate() {
                let pivot = Vec3::from_array(j.pivot);
                let phase = direction.dot(pivot) * 0.35 - pivot.y * 0.19;
                // A spatially delayed gust drives the scaffold. The higher
                // frequency response grows with the joint's compliance.
                let response = (j.angle_limit_rad / 0.07).min(1.);
                let gust = 0.31
                    + 0.45 * (0.92 * t + phase).sin()
                    + 0.14 * (2.1 * t + phase * 1.7).sin()
                    + 0.1 * response * (5.3 * t + phase * 2.8).sin();
                let angle = j.angle_limit_rad * (gust * amplitude).clamp(-1., 1.);
                let q = Quat::from_axis_angle(axis, angle);
                let parent = j.parent.map_or(IDENTITY, |p| dst[p]);
                dst[i] = rotate_about(parent, pivot, q);
            }
        };
        calculate(current, now);
        if let Some(w) = prior {
            calculate(previous, w)
        } else {
            previous.copy_from_slice(current)
        }
        Ok(())
    }
}

fn linear(rows: Transform) -> Mat3 {
    Mat3::from_cols_array_2d(&[0, 1, 2].map(|col| rows.map(|r| r[col])))
}

fn rotate_about(parent: Transform, pivot: Vec3, local: Quat) -> Transform {
    let base = linear(parent);
    let r = base * Mat3::from_quat(local);
    let translation = Vec3::from_array(parent.map(|row| row[3])) + base * (pivot - local * pivot);
    let columns = r.to_cols_array_2d();
    [0, 1, 2].map(|i| [columns[0][i], columns[1][i], columns[2][i], translation[i]])
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIND: Wind = Wind {
        seconds: 0.71,
        direction_xz: [0.7, -0.3],
        amplitude_m: 0.63,
        speed: 0.7,
        speed_m_s: 9.5,
    };

    fn rig() -> [Joint; 3] {
        let mut joints = [Joint {
            parent: None,
            pivot: [0.; 3],
            angle_limit_rad: 0.,
            geometry: None,
        }; 3];
        joints[1] = Joint {
            parent: Some(0),
            pivot: [0.2, 2.3, 0.1],
            angle_limit_rad: 0.15,
            geometry: None,
        };
        joints[2] = Joint {
            parent: Some(1),
            pivot: [0., 4., -0.4],
            angle_limit_rad: 0.2,
            geometry: Some(Bounds {
                min: [-1., 4., -1.],
                max: [2., 7., 0.5],
            }),
        };
        joints
    }

    fn apply(rows: Transform, v: [f32; 3]) -> Vec3 {
        linear(rows) * Vec3::from_array(v) + Vec3::from_array(rows.map(|r| r[3]))
    }

    #[test]
    fn both_frames_keep_buds_attached_and_contain_the_swept_lamina() -> Result<()> {
        let joints = rig();
        let skeleton = Skeleton::new([1; 32], &joints)?;
        let mut palette = skeleton.bind_pose();
        for tick in 0..192 {
            let w = Wind {
                seconds: tick as f32 * 0.241,
                ..WIND
            };
            skeleton.update(&mut palette, 0.7, w, Some(WIND))?;
            for pose in [palette.current(), palette.previous()] {
                assert_eq!(pose[0], IDENTITY);
                for i in 1..3 {
                    let p = joints[i].pivot;
                    assert!(apply(pose[i], p).distance(apply(pose[i - 1], p)) < 1e-5);
                }
                let b = joints[2].geometry.unwrap();
                for mask in 0..8 {
                    let p = [0, 1, 2].map(|axis| {
                        if mask & (1 << axis) == 0 {
                            b.min[axis]
                        } else {
                            b.max[axis]
                        }
                    });
                    let q = apply(pose[2], p);
                    for a in skeleton.swept().iter().flatten() {
                        assert!(q.cmpge(a.min.into()).all() && q.cmple(a.max.into()).all());
                    }
                }
            }
        }
        let previous = palette.previous().to_vec();
        assert_ne!(palette.current(), &previous);
        skeleton.update(&mut palette, 0.7, WIND, None)?;
        assert_eq!(palette.current(), &previous);
        assert_eq!(palette.current(), palette.previous());
        skeleton.update(
            &mut palette,
            0.7,
            Wind {
                amplitude_m: 0.,
                ..WIND
            },
            None,
        )?;
        assert!(palette.matrices().iter().all(|x| *x == IDENTITY));
        Ok(())
    }

    #[test]
    fn conflicting_source_bad_clock_detached_roots_and_grade_movement_are_rejected() -> Result<()> {
        for (idx, parent) in [(0, Some(0)), (1, None), (1, Some(2)), (2, Some(3))] {
            let mut invalid = rig();
            invalid[idx].parent = parent;
            assert!(Skeleton::new([1; 32], &invalid).is_err());
        }
        let mut invalid = rig();
        invalid[1].pivot[1] = 1.7;
        assert!(Skeleton::new([1; 32], &invalid).is_err());
        let mut palette = Skeleton::new([2; 32], &rig())?.bind_pose();
        let skel = Skeleton::new([1; 32], &rig())?;
        assert!(skel.update(&mut palette, 0., WIND, None).is_err());
        let mut palette = skel.bind_pose();
        assert!(
            skel.update(
                &mut palette,
                0.,
                WIND,
                Some(Wind {
                    seconds: f32::NAN,
                    ..WIND
                })
            )
            .is_err()
        );
        assert!(palette.matrices().iter().all(|x| *x == IDENTITY));
        Ok(())
    }
}
