// SPDX-License-Identifier: Apache-2.0
//! Measurements derived from the registered combined identity surface.
//! The body-only render mesh is open at the neckline and under clothing.
use super::{BodyFit, BodyModel, Definition, Mesh, RAW, SHAPES};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use std::collections::BTreeSet;

pub(super) const GLUTE: &str = "Glute Projection";
pub(super) const VOLUME: &str = "Body Volume";

/// Derived measurements on the unposed combined identity template.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyMeasurements {
    /// Posterior distance in cm from the femoral pivot to the furthest
    /// gluteus surface point on that side. Left first, then right.
    pub glute_projection_cm: [f64; 2],
    /// Enclosed volume of the combined identity surface, including the
    /// head. This geometric measurement gives no mass or body-fat estimate.
    pub volume_litres: f64,
}

impl BodyMeasurements {
    /// Local edit limits around this source. A body volume target is an
    /// absolute litre value, with a conservative relative limit per edit.
    pub fn limits(self, name: &str) -> Result<(f64, f64)> {
        match name {
            GLUTE => {
                let measured = self.mean_projection_cm();
                Ok((measured - 1.25, measured + 1.25))
            }
            VOLUME => Ok((self.volume_litres * 0.94, self.volume_litres * 1.06)),
            _ => anyhow::bail!("unknown derived measurement {name}"),
        }
    }

    pub fn mean_projection_cm(self) -> f64 {
        0.5 * (self.glute_projection_cm[0] + self.glute_projection_cm[1])
    }
}

pub(super) struct Geometry {
    glute: [Vec<usize>; 2],
    thigh: [usize; 2],
    faces: Vec<[usize; 3]>,
}

impl Geometry {
    pub fn new(mesh: &Mesh, definition: &Definition, weights: &[(usize, f64)]) -> Result<Self> {
        let mut glute = [Vec::new(), Vec::new()];
        for &(i, w) in weights {
            let p = mesh.positions.get(i).context("bad gluteus landmark")?;
            // The high-confidence part of the authored support mask excludes
            // neighbouring thigh and pelvis points. Freeze sides in rest space.
            if w >= 0.5 && p.x != 0. {
                glute[usize::from(p.x < 0.)].push(i);
            }
        }
        ensure!(glute.iter().all(|v| !v.is_empty()), "empty gluteus region");
        let mut thigh = [0; 2];
        for (i, name) in ["thigh_l", "thigh_r"].into_iter().enumerate() {
            thigh[i] = definition
                .joints
                .iter()
                .position(|s| s == name)
                .context("missing femoral pivot")?;
        }
        let faces: Vec<_> = mesh
            .triangles
            .iter()
            .map(|f| f.map(|i| mesh.corners[i as usize].position as usize))
            .collect();
        // The signed volume formula is meaningful only on a closed,
        // consistently oriented surface. Match edges by positions across UV cuts.
        let mut edges = BTreeSet::new();
        for &[a, b, c] in &faces {
            for e in [(a, b), (b, c), (c, a)] {
                ensure!(edges.insert(e), "duplicate directed body edge");
            }
        }
        ensure!(
            edges.iter().all(|&(a, b)| edges.contains(&(b, a))),
            "open body surface"
        );
        Ok(Self {
            glute,
            thigh,
            faces,
        })
    }

    fn apex(&self, positions: &[Vec3], side: usize) -> usize {
        self.glute[side]
            .iter()
            .copied()
            .min_by(|&a, &b| positions[a].z.total_cmp(&positions[b].z))
            .expect("validated gluteus region")
    }

    fn volume(&self, positions: &[Vec3]) -> f64 {
        // Six times the oriented tetrahedron volume, in cubic centimetres.
        // Moving the origin does not affect the sum on a closed surface.
        let origin = positions[0].as_dvec3();
        self.faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|i| positions[i].as_dvec3() - origin);
                a.dot(b.cross(c))
            })
            .sum::<f64>()
            / 6000.
    }
}

impl BodyModel {
    /// Measure fitted geometry separately from the 30 DNA contours.
    pub fn measurements(&self, fit: &BodyFit) -> Result<BodyMeasurements> {
        ensure!(
            fit.positions.len() == self.mesh.positions.len()
                && fit.joints.len() == self.definition.joints.len(),
            "incompatible body geometry"
        );
        let geometry = &self.geometry;
        let glute_projection_cm = [0, 1].map(|side| {
            let v = geometry.apex(&fit.positions, side);
            f64::from(fit.joints[geometry.thigh[side]].z) - f64::from(fit.positions[v].z)
        });
        let volume_litres = geometry.volume(&fit.positions);
        ensure!(
            glute_projection_cm.iter().all(|v| v.is_finite())
                && volume_litres > 0.
                && volume_litres.is_finite(),
            "invalid derived body measurements"
        );
        Ok(BodyMeasurements {
            glute_projection_cm,
            volume_litres,
        })
    }

    pub(super) fn projection_gradient(&self, fit: &BodyFit) -> [f64; RAW] {
        let mut row = [0.; RAW];
        for side in 0..2 {
            let v = self.geometry.apex(&fit.positions, side);
            for &(i, d) in &self.basis[v] {
                row[i] -= f64::from(d.z) * 0.5;
            }
            for (k, d) in self.joint_modes[self.geometry.thigh[side]]
                .iter()
                .enumerate()
            {
                row[SHAPES + k] += d.z * 0.5;
            }
        }
        row
    }

    pub(super) fn volume_gradient(&self, fit: &BodyFit) -> [f64; RAW] {
        // On a closed surface the derivative at a vertex is one third of
        // the summed oriented face areas. The constant includes cmÂ³ to L.
        let mut field = vec![DVec3::ZERO; fit.positions.len()];
        for &f in &self.geometry.faces {
            let [a, b, c] = f.map(|i| fit.positions[i].as_dvec3());
            let normal = (b - a).cross(c - a) / 6000.;
            for v in f {
                field[v] += normal;
            }
        }
        let mut row = [0.; RAW];
        for (normal, terms) in field.into_iter().zip(&self.basis) {
            for &(i, d) in terms {
                row[i] += normal.dot(d.as_dvec3());
            }
        }
        row
    }
}
