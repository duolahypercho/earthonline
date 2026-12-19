//! Conservative tree-local bounds for parts attached to one joint each.
//! Bake once for a given set of rotation limits. Pivot translations, procedural
//! offsets and changing scales require separate bounds from the motion source.

use anyhow::{Result, ensure};
use std::{array::from_fn, f64::consts::PI};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Bounds {
    fn include(&mut self, other: Self) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(other.min[i]);
            self.max[i] = self.max[i].max(other.max[i]);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Joint {
    /// Index of an earlier joint, or None for a root.
    pub parent: Option<usize>,
    /// Bind position in tree-local metres.
    pub pivot: [f32; 3],
    /// Maximum local rotation from bind pose, about any axis.
    pub angle_limit_rad: f32,
    /// The joint's own rigid geometry in tree-local bind coordinates, after
    /// applying instance transforms. Children are included by subtree_bounds.
    pub geometry: Option<Bounds>,
}

#[derive(Clone, Copy)]
struct Frame {
    low: [f64; 3],
    high: [f64; 3],
    angle: f64,
}

fn offset(p: [f32; 3], origin: [f32; 3]) -> [f64; 3] {
    from_fn(|i| f64::from(p[i]) - f64::from(origin[i]))
}

impl Frame {
    /// Every link can swing by at most the sum of its ancestors' angle limits.
    /// Project its cone onto each axis. If a signed axis is inside the cone,
    /// the full radius is attainable. Otherwise the cone rim is extremal.
    fn translated(mut self, link: [f64; 3]) -> Self {
        let radius = link[0].hypot(link[1]).hypot(link[2]);
        let (sin, cos) = self.angle.sin_cos();
        for i in 0..3 {
            let x = link[i];
            let perp = link[(i + 1) % 3].hypot(link[(i + 2) % 3]);
            self.low[i] += if -x >= radius * cos {
                -radius
            } else {
                x * cos - perp * sin
            };
            self.high[i] += if x >= radius * cos {
                radius
            } else {
                x * cos + perp * sin
            };
        }
        self
    }

    fn swept_box(self, pivot: [f32; 3], b: Bounds, pad: f64) -> Result<Bounds> {
        ensure!(
            (0..3).all(|i| b.min[i].is_finite() && b.max[i].is_finite() && b.min[i] <= b.max[i]),
            "invalid rigid part bounds"
        );
        let mut result = Bounds {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        };
        // At any given pose the rigid map is affine, so the eight transformed
        // corners enclose the entire part, including its unoccupied gaps.
        for mask in 0..8 {
            let corner = from_fn(|i| {
                if mask & (1 << i) == 0 {
                    b.min[i]
                } else {
                    b.max[i]
                }
            });
            let q = self.translated(offset(corner, pivot));
            // Cover cancellation when a packed rotation and the pivot translation
            // nearly cancel. The ulp of the result alone can be much smaller.
            let magnitude = pivot
                .into_iter()
                .chain(corner)
                .map(|x| f64::from(x).abs())
                .chain(q.low.into_iter().chain(q.high).map(f64::abs))
                .fold(0.0_f64, f64::max);
            let guard = pad + 4.0 * f64::from(f32::EPSILON) * magnitude;
            result.include(Bounds {
                min: q.low.map(|x| ((x - guard) as f32).next_down()),
                max: q.high.map(|x| ((x + guard) as f32).next_up()),
            });
        }
        ensure!(
            result.min.iter().chain(&result.max).all(|x| x.is_finite()),
            "rigid motion bounds exceed f32 range"
        );
        Ok(result)
    }
}

/// Tree-local motion bounds in parent-first joint order, including descendants.
/// Empty subtrees return None. The caller supplies an additional numerical
/// margin in metres for its packed transforms. No wind amplitude is assumed.
pub fn subtree_bounds(joints: &[Joint], margin_m: f32) -> Result<Vec<Option<Bounds>>> {
    ensure!(
        margin_m.is_finite() && margin_m >= 0.0,
        "invalid motion margin"
    );
    let mut frames: Vec<Frame> = Vec::with_capacity(joints.len());
    let mut result = Vec::with_capacity(joints.len());
    for (index, joint) in joints.iter().enumerate() {
        ensure!(
            joint.pivot.iter().all(|x| x.is_finite())
                && joint.angle_limit_rad.is_finite()
                && joint.angle_limit_rad >= 0.0,
            "invalid motion limit or pivot on joint {index}"
        );
        let mut frame = if let Some(p) = joint.parent {
            ensure!(p < index, "joint {index} requires an earlier parent");
            frames[p].translated(offset(joint.pivot, joints[p].pivot))
        } else {
            let center = joint.pivot.map(f64::from);
            Frame {
                low: center,
                high: center,
                angle: 0.0,
            }
        };
        frame.angle = (frame.angle + f64::from(joint.angle_limit_rad)).min(PI);
        result.push(
            joint
                .geometry
                .map(|b| frame.swept_box(joint.pivot, b, f64::from(margin_m)))
                .transpose()?,
        );
        frames.push(frame);
    }
    for i in (0..joints.len()).rev() {
        if let (Some(p), Some(child)) = (joints[i].parent, result[i]) {
            if let Some(parent) = &mut result[p] {
                parent.include(child);
            } else {
                result[p] = Some(child);
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joint(
        parent: Option<usize>,
        pivot: [f32; 3],
        degrees: f32,
        point: Option<[f32; 3]>,
    ) -> Joint {
        Joint {
            parent,
            pivot,
            angle_limit_rad: degrees.to_radians(),
            geometry: point.map(|p| Bounds { min: p, max: p }),
        }
    }

    fn contains(b: Bounds, p: [f32; 3]) -> bool {
        (0..3).all(|i| p[i] >= b.min[i] && p[i] <= b.max[i])
    }

    #[test]
    fn moving_parent_carries_leaf_through_both_rotation_limits() {
        let joints = [
            joint(None, [3., 2., -4.], 35., None),
            joint(Some(0), [3., 4., -4.], 25., Some([3., 5., -4.])),
            joint(Some(0), [3., 2., -4.], 0., None),
        ];
        let b = subtree_bounds(&joints, 2e-5).unwrap();
        assert_eq!(b[0], b[1]);
        assert_eq!(b[2], None);
        let b = b[1].unwrap();
        for a in -35i32..=35 {
            for k in -25i32..=25 {
                let (s, c) = (a as f32).to_radians().sin_cos();
                let (t, d) = ((a + k) as f32).to_radians().sin_cos();
                assert!(contains(b, [3. - 2. * s - t, 2. + 2. * c + d, -4.]));
            }
        }
        assert!(b.max[0] < 5.02 && b.min[0] > 0.98);
        assert!(b.max[1] < 5.001 && b.min[1] > 4.13);
    }

    #[test]
    fn fixed_and_full_rotation_include_every_rigid_corner() {
        let mut a = joint(None, [0., 5., 0.], 0., None);
        a.geometry = Some(Bounds {
            min: [-3., 4., 0.],
            max: [1., 5., 4.],
        });
        let b = subtree_bounds(&[a], 0.).unwrap()[0].unwrap();
        assert!(contains(b, [-3., 4., 4.]));
        assert!(contains(b, [1., 5., 0.]));
        assert!(!contains(b, [1.1, 4., 3.]));
        a.angle_limit_rad = std::f32::consts::PI;
        let b = subtree_bounds(&[a], 0.).unwrap()[0].unwrap();
        let r = 26f32.sqrt();
        for i in 0..3 {
            for sign in [-1., 1.] {
                let mut p = a.pivot;
                p[i] += sign * r;
                assert!(contains(b, p));
            }
        }
    }

    #[test]
    fn malformed_articulation_cannot_become_a_culling_bound() {
        let a = joint(None, [0.; 3], 0., Some([1.; 3]));
        for bad in [
            Joint {
                parent: Some(0),
                ..a
            },
            Joint {
                angle_limit_rad: -0.1,
                ..a
            },
            Joint {
                angle_limit_rad: f32::NAN,
                ..a
            },
            Joint {
                pivot: [f32::INFINITY; 3],
                ..a
            },
            Joint {
                geometry: Some(Bounds {
                    min: [1.; 3],
                    max: [0.; 3],
                }),
                ..a
            },
            Joint {
                geometry: Some(Bounds {
                    min: [0.; 3],
                    max: [f32::NAN; 3],
                }),
                ..a
            },
        ] {
            assert!(subtree_bounds(&[bad], 0.).is_err());
        }
        assert!(subtree_bounds(&[a], -0.1).is_err());
        assert!(subtree_bounds(&[a], f32::INFINITY).is_err());
    }
}
