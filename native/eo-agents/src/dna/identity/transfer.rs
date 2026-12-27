// SPDX-License-Identifier: Apache-2.0

use super::{EYES, FaceFit, FaceSpace, FaceState, HEAD, LAYOUT, Model, TEETH, anatomy};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use serde_json::Value;

/// Stencils are built on the immutable source, so the correspondence
/// cannot jump to an adjacent eyelid or the other dental arch on an edit.
pub(super) struct Attachment {
    slot: usize,
    links: Vec<[(usize, usize, f32); 4]>,
}

pub(super) fn mask(bytes: &[u8]) -> Result<Vec<f32>> {
    let mask: Value = serde_json::from_slice(bytes)?;
    let mut weights = vec![1.; LAYOUT[HEAD].1];
    for key in ["body_blend2", "neck_seam"] {
        let rows = mask[key].as_array().context("missing face mask")?;
        ensure!(
            rows.len() == if key == "neck_seam" { 184 } else { 2501 },
            "unexpected {key} coverage"
        );
        let mut seen = vec![false; weights.len()];
        for row in rows {
            let id = row[0].as_u64().context("invalid face mask index")? as usize;
            let amount = super::pca::scalar(&row[1])?;
            ensure!(
                id < weights.len() && !seen[id] && (0. ..=1.).contains(&amount),
                "invalid {key}"
            );
            seen[id] = true;
            weights[id] = if key == "neck_seam" { 0. } else { 1. - amount };
        }
    }
    Ok(weights)
}

pub(super) fn attachments(model: &Model) -> Vec<Attachment> {
    let meshes = model.meshes();
    [2, 5, 6, 7, 8]
        .into_iter()
        .map(|slot| {
            let mut source = Vec::new();
            // Saliva tracks the dentition, the shell tracks the globes,
            // and the lash, edge and cartilage parts track the eyelids.
            let drivers: &[usize] = match slot {
                2 => &[TEETH],
                5 => &EYES,
                _ => &[HEAD],
            };
            for &s in drivers {
                for (i, &p) in meshes[s].positions.iter().enumerate() {
                    let nearby = if slot == 2 {
                        (139. ..=146.).contains(&p.y) && p.z > 4.5 && p.x.abs() < 4.5
                    } else {
                        (147. ..=152.).contains(&p.y) && p.z > 7. && p.x.abs() < 6.
                    };
                    if nearby {
                        source.push((s, i, p));
                    }
                }
            }
            let links = meshes[slot]
                .positions
                .iter()
                .map(|&p| {
                    let mut nearest = [(0, 0, f32::INFINITY); 4];
                    for &(s, i, q) in &source {
                        let d = p.distance_squared(q);
                        if d < nearest[3].2 {
                            nearest[3] = (s, i, d);
                            nearest.sort_by(|a, b| a.2.total_cmp(&b.2));
                        }
                    }
                    let mut sum = 0.;
                    for link in &mut nearest {
                        link.2 = 1. / link.2.max(1e-8);
                        sum += link.2;
                    }
                    for link in &mut nearest {
                        link.2 /= sum;
                    }
                    nearest
                })
                .collect();
            Attachment { slot, links }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registration_rejects_unrelated_correspondence() {
        let from = (0..1200)
            .map(|i| Vec3::new((i % 11) as f32, 150. + (i % 7) as f32, (i % 13) as f32))
            .collect::<Vec<_>>();
        let shift = Vec3::new(0.5, 2., -1.);
        let mut to = from.iter().map(|&p| p * 1.1 + shift).collect::<Vec<_>>();
        let (scale, offset, residual) = register(&from, &to).unwrap();
        assert!((scale - 1.1).abs() < 1e-6);
        assert!(offset.distance(shift) < 1e-4 && residual < 1e-4);
        to.swap(1, 1100);
        assert!(register(&from, &to).is_err());
    }
}

/// The Creator body frame adds uniform head scale and translation. Fit
/// only the face above the neck and check residuals across that surface.
fn register(source: &[Vec3], target: &[Vec3]) -> Result<(f32, Vec3, f32)> {
    let samples = source.iter().zip(target).filter(|(a, _)| a.y > 145.);
    let (mut from, mut to, mut count) = (DVec3::ZERO, DVec3::ZERO, 0);
    for (&a, &b) in samples.clone() {
        from += a.as_dvec3();
        to += b.as_dvec3();
        count += 1;
    }
    ensure!(count > 1000, "insufficient source correspondence");
    from /= count as f64;
    to /= count as f64;
    let mut numerator = 0.;
    let mut denominator = 0.;
    for (&a, &b) in samples.clone() {
        let p = a.as_dvec3() - from;
        numerator += p.dot(b.as_dvec3() - to);
        denominator += p.length_squared();
    }
    let scale = numerator / denominator;
    ensure!((0.8..=1.3).contains(&scale), "invalid body frame scale");
    let shift = to - from * scale;
    let mean_square = samples
        .map(|(&a, &b)| (a.as_dvec3() * scale + shift - b.as_dvec3()).length_squared())
        .sum::<f64>()
        / count as f64;
    ensure!(
        mean_square.sqrt() < 0.03,
        "face state and neutral head disagree after registration"
    );
    Ok((
        scale as f32,
        shift.as_vec3(),
        (mean_square.sqrt() * 10.) as f32,
    ))
}

impl FaceSpace<'_> {
    /// Evaluate a state on the stock DNA rest mesh. Preserve the stock
    /// submillimeter residual relative to the calibration mean.
    pub fn fit(&self, state: &FaceState) -> Result<FaceFit> {
        let anchor = self
            .model
            .meshes()
            .iter()
            .map(|m| m.positions.clone())
            .collect::<Vec<_>>();
        self.apply(
            &self.project(&self.neutral())?,
            &self.project(state)?,
            &anchor,
            (1., Vec3::ZERO),
            None,
        )
    }

    /// Apply only the change from a verified Creator source state to its
    /// corresponding ordered rest meshes, already in DNA axes and cm.
    /// This keeps the source body fit, seam, fine detail and UV splits.
    pub fn transfer(
        &self,
        source: &FaceState,
        target: &FaceState,
        anchor: &[Vec<Vec3>],
    ) -> Result<FaceFit> {
        self.transfer_with_detail(source, target, anchor, None)
    }

    /// Reapply the registered skin residual to a smooth fit, before
    /// rebinding the auxiliary surfaces and validating their anatomy.
    pub fn transfer_with_detail(
        &self,
        source: &FaceState,
        target: &FaceState,
        anchor: &[Vec<Vec3>],
        detail: Option<&super::SkinDetail>,
    ) -> Result<FaceFit> {
        ensure!(
            anchor.len() == LAYOUT.len()
                && anchor
                    .iter()
                    .zip(LAYOUT)
                    .all(|(p, (_, n))| p.len() == n && p.iter().all(|v| v.is_finite())),
            "invalid face anchor topology"
        );
        let reference = self.project(source)?;
        let n = self.model.rig().definition().joints.len();
        let (scale, shift, error) = register(&reference[n..n + LAYOUT[HEAD].1], &anchor[HEAD])?;
        let mut result = self.apply(
            &reference,
            &self.project(target)?,
            anchor,
            (scale, shift),
            detail,
        )?;
        result.registration_rms_mm = Some(error);
        Ok(result)
    }

    fn apply(
        &self,
        reference: &[Vec3],
        target: &[Vec3],
        anchor: &[Vec<Vec3>],
        frame: (f32, Vec3),
        detail: Option<&super::SkinDetail>,
    ) -> Result<FaceFit> {
        let (scale, shift) = frame;
        let mut at = self.model.rig().definition().joints.len();
        let mut joints = target[..at]
            .iter()
            .map(|&p| p * scale + shift)
            .collect::<Vec<_>>();
        let mut meshes = anchor.to_vec();
        for slot in [HEAD, TEETH, EYES[0], EYES[1]] {
            for (i, p) in meshes[slot].iter_mut().enumerate() {
                let weight = if slot == HEAD { self.skin_mask[i] } else { 1. };
                *p += (target[at + i] - reference[at + i]) * (scale * weight);
            }
            at += meshes[slot].len();
        }
        let detail = detail
            .map(|detail| detail.apply(self, &mut meshes[HEAD]))
            .transpose()?;
        for attachment in &self.attachments {
            for (index, links) in attachment.links.iter().enumerate() {
                let mut delta = Vec3::ZERO;
                for &(slot, i, w) in links {
                    delta += (meshes[slot][i] - anchor[slot][i]) * w;
                }
                meshes[attachment.slot][index] += delta;
            }
        }
        let seam = self
            .skin_mask
            .iter()
            .zip(&meshes[HEAD])
            .zip(&anchor[HEAD])
            .filter(|&((&w, _), _)| w == 0.)
            .map(|((_, a), b)| a.distance(*b))
            .fold(0., f32::max);
        let measurements =
            anatomy::inspect(&self.marks, &meshes, &mut joints, self.eye_joints, seam)?;
        self.check_surface(anchor, &meshes)?;
        Ok(FaceFit {
            meshes,
            joints,
            measurements,
            registration_rms_mm: None,
            detail,
        })
    }

    fn check_surface(&self, anchor: &[Vec<Vec3>], result: &[Vec<Vec3>]) -> Result<()> {
        for (slot, mesh) in self.model.meshes().iter().enumerate() {
            let from = &anchor[slot];
            let to = &result[slot];
            for triangle in &mesh.triangles {
                let [a, b, c] = triangle.map(|i| mesh.corners[i as usize].position as usize);
                let original = (from[b] - from[a]).cross(from[c] - from[a]);
                if original.length_squared() < 1e-12 {
                    continue;
                }
                let changed = (to[b] - to[a]).cross(to[c] - to[a]);
                let ratio = changed.length_squared() / original.length_squared();
                ensure!(
                    original.dot(changed) > 0. && (0.04..=25.).contains(&ratio),
                    "folded or collapsed triangle in {} at {a}/{b}/{c}",
                    mesh.name
                );
            }
        }
        Ok(())
    }
}
