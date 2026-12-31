// SPDX-License-Identifier: Apache-2.0
//! PCA landmark fitting. Solve in observation space so a dozen edits
//! require a 36-row system rather than a dense 1198-mode factorization.

use super::{FaceSpace, FaceState, checked};
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use std::collections::HashSet;

impl FaceSpace<'_> {
    /// Three repeatable studies built from a receiver and a donor. In order,
    /// the edits emphasize the lower face, brow and nose, then cheekbones
    /// and eyelids. The names "forhead" and "forheadTop" are source labels.
    pub fn studies(&self, source: &FaceState, donor: &FaceState) -> Result<[FaceState; 3]> {
        let jaw = self.blend_regions(
            source,
            donor,
            &[
                ("jaw_L", 0.74),
                ("jaw_R", 0.74),
                ("chin", 0.62),
                ("jaw", 0.45),
                ("cheekbone_L", 0.23),
                ("cheekbone_R", 0.23),
                ("eye_L", 0.3),
                ("eye_R", 0.3),
            ],
        )?;
        let jaw = self.adjust(
            &jaw,
            &[
                ("pt_mouth_corner_l", Vec3::new(1.7, 0.1, 0.)),
                ("pt_mouth_corner_r", Vec3::new(-1.7, 0.1, 0.)),
                ("pt_lip_upper_outer_m", Vec3::new(0., 0.4, 0.4)),
                ("pt_lip_lower_outer_m", Vec3::new(0., -0.2, 0.2)),
            ],
        )?;
        let brow = self.blend_regions(
            source,
            donor,
            &[
                ("forhead_L", 0.75),
                ("forhead_R", 0.75),
                ("forheadTop", 0.45),
                ("nose", 0.8),
                ("cheekbone_L", 0.65),
                ("cheekbone_R", 0.65),
                ("chin", 0.26),
                ("mouth", 0.22),
            ],
        )?;
        let brow = self.adjust(
            &brow,
            &[
                ("pt_mouth_corner_l", Vec3::new(-1.5, -0.2, 0.)),
                ("pt_mouth_corner_r", Vec3::new(1.5, -0.2, 0.)),
                ("pt_lip_upper_outer_m", Vec3::new(0., -0.65, -0.3)),
                ("pt_lip_lower_outer_m", Vec3::new(0., 0.7, -0.3)),
            ],
        )?;
        let cheek = self.blend_regions(
            source,
            donor,
            &[
                ("cheekbone_L", 0.9),
                ("cheekbone_R", 0.9),
                ("cheek_L", 0.7),
                ("cheek_R", 0.7),
                ("nose", 0.4),
                ("mouth", 0.56),
                ("eye_L", 0.78),
                ("eye_R", 0.78),
            ],
        )?;
        let cheek = self.adjust(
            &cheek,
            &[
                ("pt_browmiddle_ls", Vec3::new(0.4, 0.65, 0.)),
                ("pt_browmiddle_rs", Vec3::new(-0.4, 0.65, 0.)),
                ("pt_mouth_corner_l", Vec3::new(0.7, 0.2, 0.)),
                ("pt_mouth_corner_r", Vec3::new(-0.7, 0.1, 0.)),
                ("pt_eye_corner_outer_l", Vec3::new(0.25, 0.65, 0.)),
                ("pt_eye_corner_outer_r", Vec3::new(-0.25, 0.65, 0.)),
            ],
        )?;
        Ok([jaw, brow, cheek])
    }
}

impl FaceSpace<'_> {
    /// Move named region centres in the calibration frame (mm). Keep local
    /// PCA coefficients, scale and orientation intact. The original blend
    /// weights carry the shift to shared mesh points and joint centres.
    /// The neck attachment always stays with the receiver.
    pub fn translate_regions(
        &self,
        source: &FaceState,
        offsets: &[(&str, Vec3)],
    ) -> Result<FaceState> {
        let mut result = source.clone();
        let mut seen = HashSet::new();
        for &(name, delta) in offsets {
            ensure!(
                name != "neck" && seen.insert(name) && delta.is_finite() && delta.length() <= 5.,
                "invalid centre offset for {name}"
            );
            let slot = self
                .regions
                .iter()
                .position(|r| r.name == name)
                .with_context(|| format!("unknown face region {name}"))?;
            let t = &mut result.0[slot];
            t.center += delta * 0.1;
            checked(t, &self.regions[slot])?;
        }
        Ok(result)
    }

    /// Fit named head points from face_landmarks.json. Offsets are relative
    /// to the given identity, in mm. Side labels refer to the subject.
    pub fn adjust(&self, state: &FaceState, offsets: &[(&str, Vec3)]) -> Result<FaceState> {
        let edits = offsets
            .iter()
            .map(|&(name, delta)| {
                let id = self
                    .marks
                    .points
                    .get(name)
                    .with_context(|| format!("unknown head point {name}"))?;
                Ok((*id, delta))
            })
            .collect::<Result<Vec<_>>>()?;
        self.adjust_vertices(state, &edits)
    }

    /// Fit explicit LOD0 skin position IDs, including points selected from
    /// the nasal, lip and eyelid curves. Zero targets can hold adjacent
    /// features. Never change the neck or the region transforms.
    pub fn adjust_vertices(&self, state: &FaceState, edits: &[(usize, Vec3)]) -> Result<FaceState> {
        ensure!(
            (1..=64).contains(&edits.len()),
            "expected 1 to 64 landmark offsets"
        );
        let mut seen = HashSet::new();
        for &(i, v) in edits {
            ensure!(
                self.skin_mask.get(i) == Some(&1.)
                    && seen.insert(i)
                    && v.is_finite()
                    && v.length() <= 5.,
                "invalid landmark edit at {i}"
            );
        }
        let n = edits.len() * 3;
        let mut derivatives = Vec::new();
        let first = self.model.rig().definition().joints.len();
        for (region, t) in self.regions.iter().zip(&state.0) {
            let rows = edits
                .iter()
                .enumerate()
                .filter_map(|(i, &(v, _))| {
                    region
                        .ids
                        .binary_search(&(first + v))
                        .ok()
                        .map(|row| (i, row))
                })
                .collect::<Vec<_>>();
            let mut modes = Vec::new();
            if region.name != "neck" && !rows.is_empty() {
                for axis in &region.modes {
                    let mut column = vec![0.; n];
                    for &(i, row) in &rows {
                        let dp = t.rotation * axis[row] * (10. * t.scale * region.weights[row]);
                        for c in 0..3 {
                            column[3 * i + c] = f64::from(dp[c]);
                        }
                    }
                    modes.push(column);
                }
            }
            derivatives.push(modes);
        }
        let mut rhs = edits
            .iter()
            .flat_map(|(_, v)| v.to_array().map(f64::from))
            .collect::<Vec<_>>();
        let mut system = vec![vec![0.; n]; n];
        for d in derivatives.iter().flatten() {
            for i in 0..n {
                for j in 0..=i {
                    system[i][j] += d[i] * d[j];
                }
            }
        }
        // A 0.2 mm observation error has the same cost as moving one
        // principal component by one unit. This damps small, ill-conditioned
        // directions even for coincident or nearly parallel landmarks.
        for (i, row) in system.iter_mut().enumerate() {
            row[i] += 0.2_f64.powi(2);
        }
        solve(&mut system, &mut rhs)?;
        let mut result = state.clone();
        for ((modes, t), region) in derivatives.iter().zip(&mut result.0).zip(&self.regions) {
            let mut length_sq = 0.;
            for (d, x) in modes.iter().zip(&mut t.modes) {
                let delta = d.iter().zip(&rhs).map(|(a, b)| a * b).sum::<f64>();
                length_sq += delta * delta;
                *x += delta as f32;
            }
            ensure!(
                length_sq <= 9.,
                "landmark request exceeds local sensitivity in {}",
                region.name
            );
            checked(t, region)?;
        }
        Ok(result)
    }
}

/// In-place Cholesky solve on the lower triangle of a positive definite
/// regularized Gram matrix. No explicit inverse or third-party solver.
fn solve(matrix: &mut [Vec<f64>], rhs: &mut [f64]) -> Result<()> {
    let n = rhs.len();
    for i in 0..n {
        for j in 0..=i {
            let product = (0..j).map(|k| matrix[i][k] * matrix[j][k]).sum::<f64>();
            let value = matrix[i][j] - product;
            if i == j {
                ensure!(value > 0., "singular landmark solve");
                matrix[i][j] = value.sqrt();
            } else {
                matrix[i][j] = value / matrix[j][j];
            }
        }
        for j in 0..i {
            rhs[i] -= matrix[i][j] * rhs[j];
        }
        rhs[i] /= matrix[i][i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            rhs[i] -= matrix[j][i] * rhs[j];
        }
        rhs[i] /= matrix[i][i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registered_centre_moves_in_millimetres_and_keeps_the_rest() -> Result<()> {
        use std::{env, fs, path::Path};
        let (Some(input), Some(folder)) = (
            env::var_os("EO_METAHUMAN_FACE_DNA"),
            env::var_os("EO_METAHUMAN_FACE_TEMPLATE"),
        ) else {
            return Ok(());
        };
        let root = Path::new(&folder);
        let model = crate::dna::Model::read(&fs::read(input)?, 0)?;
        let space = FaceSpace::read(
            &model,
            &fs::read(root.join("rig_calibration_models/geo_and_bindpose.pca"))?,
            &fs::read(root.join("masks_face.json"))?,
            &fs::read(root.join("face_landmarks.json"))?,
            &fs::read(root.join("bounds_config.json"))?,
        )?;
        let source = space.neutral();
        let offset = ("jaw_L", Vec3::X);
        let shifted = space.translate_regions(&source, &[offset])?;
        let mut expected = source.clone();
        let jaw = space.regions.iter().position(|r| r.name == "jaw_L").unwrap();
        expected.0[jaw].center.x += 0.1;
        assert_eq!(expected.coefficients(), shifted.coefficients());
        let base = space.project(&source)?;
        let shape = space.project(&shifted)?;
        let mut weights = vec![0.; base.len()];
        let r = &space.regions[jaw];
        for (&id, &w) in r.ids.iter().zip(&r.weights) {
            weights[id] = w;
        }
        for ((before, after), w) in base.iter().zip(&shape).zip(weights) {
            assert!((*after - *before - Vec3::X * (0.1 * w)).length() < 2e-5);
        }
        for invalid in [
            ("unknown", Vec3::ZERO),
            ("neck", Vec3::X),
            ("jaw_L", Vec3::NAN),
            ("jaw_L", Vec3::splat(3.)),
        ] {
            assert!(space.translate_regions(&source, &[invalid]).is_err());
        }
        assert!(space.translate_regions(&source, &[offset, offset]).is_err());
        Ok(())
    }

    #[test]
    fn solves_correlated_observations() {
        let mut matrix = vec![vec![4., 0.], vec![2., 3.]];
        let mut rhs = [8., 8.];
        solve(&mut matrix, &mut rhs).unwrap();
        assert!((rhs[0] - 1.).abs() < 1e-12);
        assert!((rhs[1] - 2.).abs() < 1e-12);
        assert!(solve(&mut [vec![0.]], &mut [1.]).is_err());
    }
}
