// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.

//! Reconstruct a previously selected voxel. Projection and visibility remain
//! external. Each pose maps rest grid coordinates to tree-local metres.
use super::{Brick, ClusterBricks, sampling::SurfaceVoxel};
use anyhow::{Context, Result, ensure};

type V = [f32; 3];
type Rows = [[f32; 4]; 3];

/// The part already contains its motion. Applying its bone again would
/// duplicate the displacement.
#[derive(Clone, Copy)]
pub enum Pose<'a> {
    Bind,
    Bones {
        current: &'a [Rows],
        previous: &'a [Rows],
    },
    Part {
        current: &'a Rows,
        previous: &'a Rows,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct SurfaceHit<'a> {
    pub surface: &'a SurfaceVoxel,
    pub local: V,
    pub previous: V,
    pub attribute: usize,
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross([x, y, z]: V, [u, v, w]: V) -> V {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}
fn inverse(m: &Rows, p: V) -> Result<V> {
    let [x, y, z] = [0usize, 1, 2].map(|k| m.map(|r| r[k]));
    let t = std::array::from_fn(|i| p[i] - m[i][3]);
    let yz = cross(y, z);
    let det = dot(x, yz);
    ensure!(det.is_normal(), "singular voxel pose");
    Ok([yz, cross(z, x), cross(x, y)].map(|n| dot(n, t) / det))
}
fn point(m: &Rows, [x, y, z]: V) -> V {
    m.map(|r| r[0] * x + r[1] * y + r[2] * z + r[3])
}

impl ClusterBricks {
    /// Recover the continuous hit and its previous-frame location. Provide
    /// surfaces in the original input order passed to group, before sorting.
    pub fn reconstruct<'a>(
        &self,
        index: usize,
        surfaces: &'a [SurfaceVoxel],
        pitch_m: f32,
        hit: V,
        pose: Pose<'_>,
    ) -> Result<Option<SurfaceHit<'a>>> {
        self.reconstruct_inner(index, surfaces, pitch_m, hit, pose, None)
    }

    /// Use the already checked traversal cell for attribute rank when the
    /// continuous position round-trips across a boundary. The tolerance is in
    /// voxel units. Neither the local point nor its previous position is moved.
    pub fn reconstruct_voxel<'a>(
        &self,
        index: usize,
        surfaces: &'a [SurfaceVoxel],
        pitch_m: f32,
        hit: V,
        pose: Pose<'_>,
        voxel: u32,
    ) -> Result<Option<SurfaceHit<'a>>> {
        self.reconstruct_inner(index, surfaces, pitch_m, hit, pose, Some(voxel))
    }

    fn reconstruct_inner<'a>(
        &self,
        index: usize,
        surfaces: &'a [SurfaceVoxel],
        pitch_m: f32,
        hit: V,
        pose: Pose<'_>,
        voxel: Option<u32>,
    ) -> Result<Option<SurfaceHit<'a>>> {
        ensure!(
            pitch_m.is_normal() && pitch_m > 0.0 && hit.iter().all(|x| x.is_finite()),
            "invalid voxel hit"
        );
        let brick = Brick::unpack(*self.blocks.get(index).context("unregistered brick")?)?;
        let transform = match pose {
            Pose::Bind => None,
            Pose::Bones { current, previous } => {
                let j = usize::from(brick.bone);
                Some((
                    current.get(j).context("missing current brick pose")?,
                    previous.get(j).context("missing previous brick pose")?,
                ))
            }
            Pose::Part { current, previous } => Some((current, previous)),
        };
        let (local, previous) = if let Some((now, prev)) = transform {
            let q = inverse(now, hit)?;
            (q, point(prev, q))
        } else {
            (hit, hit)
        };
        ensure!(
            local.iter().chain(&previous).all(|v| v.is_finite()),
            "invalid reconstructed position"
        );
        let grid = local.map(|c| c / pitch_m);
        ensure!(
            grid.iter().all(|x| x.is_finite()),
            "invalid voxel projection"
        );
        let cell = if let Some(v) = voxel {
            if v >= 64 || brick.occupied & (1u64 << v) == 0 {
                return Ok(None);
            }
            let c: [i32; 3] =
                std::array::from_fn(|k| brick.origin[k] + ((v >> (2 * k)) & 3) as i32);
            let margin = 1. / 1024.;
            if (0..3).any(|i| {
                let delta = grid[i] - c[i] as f32;
                delta < -margin || delta > 1. + margin
            }) {
                return Ok(None);
            }
            c
        } else {
            grid.map(|c| c.floor() as i32)
        };
        let Some(attribute) = brick.vertex(cell) else {
            return Ok(None);
        };
        let source = *self
            .sources
            .get(attribute)
            .context("invalid voxel attribute address")?;
        let surface = surfaces
            .get(usize::from(source))
            .context("missing sampled voxel")?;
        ensure!(
            surface.cell.position == cell
                && (voxel.is_none() || surface.cell.bone == brick.bone)
                && self.materials.get(index) == Some(&surface.cell.material),
            "voxel identity mismatch"
        );
        Ok(Some(SurfaceHit {
            surface,
            local,
            previous,
            attribute,
        }))
    }
}

impl SurfaceVoxel {
    /// Analytic distribution vector. Its magnitude is meaningful, including
    /// zero at isotropy. The view points toward the eye in the same local frame.
    pub fn analytic_vector(&self, view: V) -> V {
        let sign = if dot(self.axis, view) < 0.0 {
            -1.0
        } else {
            1.0
        };
        self.axis.map(|c| c * sign * (1.0 - 2.0 * self.axis_ratio))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid_vegetation::assembly::voxel::{Cell, group};
    const UNIT: Rows = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
    const LOCAL: V = [-0.375, 0.3125, -0.1875];
    fn sample(x: i32, bone: u16) -> SurfaceVoxel {
        SurfaceVoxel {
            cell: Cell {
                position: [x, 1, -1],
                material: 5,
                bone,
            },
            source_triangle: 123,
            barycentric: [1, 2],
            coverage: 0.75,
            axis: [0., 1., 0.],
            axis_ratio: 0.5,
            hit_normal: [0., 1., 0.],
            hits: 12,
            valid_rays: 16,
            rank_one: true,
        }
    }

    #[test]
    fn fractional_rotated_and_reflected_hits_reconstruct_previous_pose() -> Result<()> {
        let surfaces = [sample(-2, 3), sample(-3, 1), sample(-1, 1)];
        let b = group(&surfaces.map(|s| s.cell))?;
        assert_eq!(b.blocks.len(), 1);
        let now = [[0., -2., 0., 3.], [0.5, 0., 0., -1.], [0., 0., -1., 2.]];
        let mut prev = UNIT;
        prev[2][3] = 0.0625;
        let actual = [2.375, -1.1875, 2.1875];
        let currents = [UNIT, now];
        let previous = [UNIT, prev];
        for pose in [
            Pose::Part {
                current: &now,
                previous: &prev,
            },
            Pose::Bones {
                current: &currents,
                previous: &previous,
            },
        ] {
            let hit = b.reconstruct(0, &surfaces, 0.25, actual, pose)?.unwrap();
            assert_eq!(hit.local, LOCAL);
            assert_eq!(hit.previous, [-0.375, 0.3125, -0.125]);
            assert_eq!(hit.surface.cell.bone, 3); // The brick moved by bone 1.
            assert_eq!(hit.attribute, 1);
        }
        let face = b
            .reconstruct(0, &surfaces, 0.25, [-0.5, 0.25, -0.25], Pose::Bind)?
            .unwrap();
        assert_eq!(face.attribute, 1);
        assert!(
            b.reconstruct(0, &surfaces, 0.25, [0., 0.25, -0.25], Pose::Bind)?
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn invalid_hit_poses_masks_and_surface_addresses_fail_closed() -> Result<()> {
        let surfaces = [sample(-2, 0)];
        let mut b = group(&[surfaces[0].cell])?;
        let hit = |b: &ClusterBricks, p| b.reconstruct(0, &surfaces, 0.25, LOCAL, p).map(|_| ());
        assert!(
            hit(
                &b,
                Pose::Part {
                    current: &[[0.; 4]; 3],
                    previous: &UNIT
                }
            )
            .is_err()
        );
        assert!(
            hit(
                &b,
                Pose::Part {
                    current: &UNIT,
                    previous: &[[f32::NAN; 4]; 3]
                }
            )
            .is_err()
        );
        assert!(
            hit(
                &b,
                Pose::Bones {
                    current: &[],
                    previous: &[]
                }
            )
            .is_err()
        );
        assert!(b.reconstruct(0, &surfaces, 0., LOCAL, Pose::Bind).is_err());
        assert!(
            b.reconstruct(0, &surfaces, 0.25, [f32::NAN; 3], Pose::Bind)
                .is_err()
        );
        assert!(b.reconstruct(0, &[], 0.25, LOCAL, Pose::Bind).is_err());
        b.materials[0] = 2;
        assert!(hit(&b, Pose::Bind).is_err());
        b.materials[0] = 5;
        b.blocks[0][3] ^= 1 << 31;
        assert!(hit(&b, Pose::Bind).is_err());
        b.blocks[0][3] ^= 1 << 31;
        b.sources.clear();
        assert!(hit(&b, Pose::Bind).is_err());
        Ok(())
    }

    #[test]
    fn analytic_distribution_keeps_magnitude_and_view_sign() {
        let mut s = sample(-1, 0);
        for (ratio, y) in [(0., 1.), (0.5, 0.), (1., -1.)] {
            s.axis_ratio = ratio;
            assert_eq!(s.analytic_vector([0., 1., 0.]), [0., y, 0.]);
            assert_eq!(s.analytic_vector([0., -1., 0.]), [0., -y, 0.]);
            assert_eq!(s.analytic_vector([1., 0., 0.]), [0., y, 0.]);
        }
    }
}
