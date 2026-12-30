// SPDX-License-Identifier: Apache-2.0
//! Rest-space fine geometry for a registered smooth body fit. All work
//! happens before fitting surface attachments, expression samples and LODs.
//! The detail is part of the measured skin. It adds no new face identity.

use super::{FaceSpace, HEAD, LAYOUT, pca};
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const N: usize = LAYOUT[HEAD].1;
pub const DETAIL_SHA256: &str = "e09f60096a84dbaa20409aa78e73e4f55859829b6d3d3c02c1f8e2f9119a17c0";

/// Two source fields and the per-vertex smoothing mask in DNA position order.
pub struct SkinDetail {
    mask: Vec<f32>,
    control: Vec<Vec3>,
    measured: Vec<Vec3>,
}

#[derive(Debug)]
pub struct DetailMetrics {
    pub before: [f64; 2],
    pub after: f64,
    pub moving: usize,
    pub peak_mm: f32,
    pub p95_mm: f32,
}

impl SkinDetail {
    /// Read only the row named by the registered skin and a control row.
    /// This calibration is specific to the version used by FaceSpace.
    pub fn read(model: &[u8], masks: &[u8], reference: &str) -> Result<Self> {
        for (bytes, expected) in [(model, DETAIL_SHA256), (masks, super::MASK_SHA256)] {
            ensure!(
                Sha256::digest(bytes)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    == expected,
                "unregistered skin detail input"
            );
        }
        let data: Value = serde_json::from_slice(masks)?;
        let mut mask = vec![0.; N];
        for row in data["delta_mush"]
            .as_array()
            .context("missing detail mask")?
        {
            let i = usize::try_from(row[0].as_u64().context("invalid detail index")?)?;
            let amount = pca::scalar(&row[1])?;
            ensure!(
                i < N && mask[i] == 0. && amount > 0. && amount <= 1.,
                "bad detail mask"
            );
            mask[i] = amount;
        }
        let [control, measured] = pca::skin_columns(model, &mask, reference)?;
        Ok(Self {
            mask,
            control,
            measured,
        })
    }

    pub(super) fn apply(&self, space: &FaceSpace<'_>, skin: &mut [Vec3]) -> Result<DetailMetrics> {
        let mesh = &space.model.meshes()[HEAD];
        ensure!(
            skin.len() == N && mesh.polygons.len() == 24_002,
            "unexpected skin layout"
        );
        // Work on the original quad edges, without UV duplicates or the
        // diagonal of the two render triangles. Open boundaries stay fixed.
        let mut edge = BTreeMap::<(usize, usize), usize>::new();
        for &polygon in &mesh.polygons {
            let quad = polygon.map(|i| mesh.corners[i as usize].position as usize);
            for k in 0..4 {
                let a = quad[k];
                let b = quad[(k + 1) % 4];
                ensure!(a != b && a < N && b < N, "invalid detail edge");
                *edge.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        let mut border = vec![false; N];
        for (&(a, b), &count) in &edge {
            ensure!(count <= 2, "nonmanifold skin edge");
            if count == 1 {
                border[a] = true;
                border[b] = true;
            }
        }
        ensure!(
            edge.len() == 48_050 && border.iter().filter(|&&b| b).count() == 92,
            "unregistered skin boundary"
        );
        let mut adjacent = vec![Vec::new(); N];
        for (a, b) in edge.into_keys() {
            if !border[a] {
                adjacent[a].push(b)
            }
            if !border[b] {
                adjacent[b].push(a)
            }
        }
        let mut interior = (0..N)
            .map(|i| self.mask[i] == 1. && space.skin_mask[i] == 1. && !border[i])
            .collect::<Vec<_>>();
        // Use only points with a complete, unblended neighbourhood to
        // distinguish a smooth source from one that already carries relief.
        for _ in 0..4 {
            interior = adjacent
                .iter()
                .enumerate()
                .map(|(i, row)| interior[i] && row.iter().all(|&j| interior[j]))
                .collect();
        }
        ensure!(
            interior.iter().filter(|&&i| i).count() > 1000,
            "insufficient detail support"
        );
        let high = |points: &[Vec3]| filter(&adjacent, points, 3, true);
        let source = high(skin);
        let pattern = high(&self.measured);
        let similarity = |x: &[Vec3], y: &[Vec3]| correlation(&interior, x, y);
        let before = [
            similarity(&source, &high(&self.control))?,
            similarity(&source, &pattern)?,
        ];
        ensure!(
            before.iter().all(|v| v.abs() < 0.8),
            "skin already carries measured relief"
        );
        let low = filter(&adjacent, skin, 10, false);
        let mut movement = Vec::new();
        for (i, p) in skin.iter_mut().enumerate() {
            if border[i] || self.mask[i] == 0. || space.skin_mask[i] == 0. {
                continue;
            }
            // The mode already has its measured support. Only the low
            // pass takes the smoothing mask. Keep the original body blend.
            let detailed = p.lerp(low[i], self.mask[i]) + self.measured[i];
            let original = *p;
            *p = original.lerp(detailed, space.skin_mask[i]);
            let mm = p.distance(original) * 10.;
            ensure!(mm < 3., "out-of-range skin detail at {i}");
            if mm > 0. {
                movement.push(mm);
            }
        }
        ensure!(!movement.is_empty(), "empty surface adjustment");
        let after = similarity(&high(skin), &pattern)?;
        ensure!(
            after > 0.98,
            "surface field failed its correspondence check"
        );
        movement.sort_unstable_by(f32::total_cmp);
        Ok(DetailMetrics {
            before,
            after,
            moving: movement.len(),
            peak_mm: movement[movement.len() - 1],
            p95_mm: movement[movement.len() * 95 / 100],
        })
    }
}

fn filter(adjacent: &[Vec<usize>], src: &[Vec3], steps: usize, high: bool) -> Vec<Vec3> {
    let mut current = src.to_vec();
    let mut next = src.to_vec();
    for _ in 0..steps {
        for (i, row) in adjacent.iter().enumerate() {
            let scale = 1. / (0.44 + row.len() as f32);
            let mut p = if high {
                Vec3::ZERO
            } else {
                current[i] * (0.44 * scale)
            };
            for &j in row {
                p += if high {
                    current[i] - current[j]
                } else {
                    current[j]
                } * scale;
            }
            next[i] = p;
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

fn correlation(mask: &[bool], a: &[Vec3], b: &[Vec3]) -> Result<f64> {
    let (mut xx, mut yy, mut xy) = (0., 0., 0.);
    for (i, &active) in mask.iter().enumerate() {
        if active {
            xx += f64::from(a[i].length_squared());
            yy += f64::from(b[i].length_squared());
            xy += f64::from(a[i].dot(b[i]));
        }
    }
    let v = xy / (xx * yy).sqrt();
    ensure!(v.is_finite(), "no resolvable high-frequency signature");
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_detail_rejects_unknown_calibration() {
        assert!(SkinDetail::read(b"short", b"{}", "chr_0060").is_err());
    }

    #[test]
    fn measured_detail_keeps_the_registered_boundary_and_rejects_a_second_application() -> Result<()>
    {
        use std::{env, fs, path::Path};
        let (Some(input), Some(folder)) = (
            env::var_os("EO_METAHUMAN_FACE_DNA"),
            env::var_os("EO_METAHUMAN_FACE_TEMPLATE"),
        ) else {
            return Ok(());
        };
        let root = Path::new(&folder);
        let masks = fs::read(root.join("masks_face.json"))?;
        let model = crate::dna::Model::read(&fs::read(input)?, 0)?;
        let space = FaceSpace::read(
            &model,
            &fs::read(root.join("rig_calibration_models/geo_and_bindpose.pca"))?,
            &masks,
            &fs::read(root.join("face_landmarks.json"))?,
            &fs::read(root.join("bounds_config.json"))?,
        )?;
        let field = fs::read(root.join("hf_variants.binary"))?;
        assert!(SkinDetail::read(&field, &masks, "unregistered").is_err());
        let detail = SkinDetail::read(&field, &masks, "chr_0060")?;
        let shape = space.project(&space.neutral())?;
        let start = model.rig().definition().joints.len();
        let base = &shape[start..start + N];
        let mut skin = base.to_vec();
        let stats = detail.apply(&space, &mut skin)?;
        assert!(stats.moving > 15000 && stats.after > 0.99 && stats.peak_mm < 3.);
        let mut fixed = 0;
        for i in 0..N {
            if space.skin_mask[i] == 0. || detail.mask[i] == 0. {
                assert_eq!(skin[i], base[i]);
                fixed += 1;
            }
        }
        assert!(fixed > 7500);
        let once = skin.clone();
        assert!(detail.apply(&space, &mut skin).is_err());
        assert_eq!(once, skin);
        Ok(())
    }

    #[test]
    fn surface_filter_uses_quad_neighbours_and_holds_the_border() {
        let points = [Vec3::X, Vec3::Y, -Vec3::X, -Vec3::Y, Vec3::Z];
        let rows = vec![vec![], vec![], vec![], vec![], vec![0, 1, 2, 3]];
        let low = filter(&rows, &points, 1, false);
        let high = filter(&rows, &points, 1, true);
        assert_eq!(&low[..4], &points[..4]);
        assert_eq!(&high[..4], &[Vec3::ZERO; 4]);
        assert!((low[4].z - 0.44 / 4.44).abs() < 1e-6);
        assert!((low[4] + high[4]).distance(points[4]) < 1e-6);
        assert!(correlation(&[true], &[Vec3::ZERO], &[Vec3::ZERO]).is_err());
        assert_eq!(
            correlation(&[true, false], &[Vec3::X, Vec3::Y], &[Vec3::X, -Vec3::Y]).unwrap(),
            1.
        );
    }
}
