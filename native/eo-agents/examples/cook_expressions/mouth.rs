// SPDX-License-Identifier: Apache-2.0
//! Limit a legacy bilateral smile residual only where the two singles
//! retain a face's orientation and the pair turns it over. Operate on
//! the registered source topology to keep independent UV corners aligned.

use eo_agents::{
    dna::Model,
    morphs::{AK_MOUTH_SMILE_L, AK_MOUTH_SMILE_R},
};
use crate::{
    mapping::Head,
    pairs::incisors,
    surface::{put, xyz},
};
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde_json::{Value, json};

pub(super) const PAIR: usize = 0x8000 | (AK_MOUTH_SMILE_L << 8) | AK_MOUTH_SMILE_R;
const STRENGTHS: [f32; 4] = [0.25, 0.5, 0.75, 1.];

#[derive(Clone, Copy, Default)]
struct Motion {
    single: Vec3,
    pair: Vec3,
}

fn normal(points: [Vec3; 3]) -> Vec3 {
    let [a, b, c] = points;
    (b - a).cross(c - a)
}

fn signed(rest: Vec3, posed: Vec3) -> f32 {
    rest.dot(posed) / rest.length_squared()
}

fn mask(
    points: &[Vec3],
    motion: &[Motion],
    faces: &[[usize; 3]],
    incisor: Vec3,
) -> Result<Option<(Vec<f32>, Value)>> {
    let mut hit = vec![false; points.len()];
    let mut before = 0;
    let mut worst = 0f32;
    for &face in faces {
        let p = face.map(|i| points[i]);
        if !p.iter().all(|&p| {
            let q = p - incisor;
            q.x.abs() < 0.036 && q.y.abs() < 0.014 && (-0.020..0.005).contains(&q.z)
        }) {
            continue;
        }
        let rest = normal(p);
        ensure!(rest.length_squared() > 1e-24, "degenerate oral triangle");
        for w in STRENGTHS {
            let single = normal(face.map(|i| points[i] + w * motion[i].single));
            let posed =
                normal(face.map(|i| points[i] + w * motion[i].single + w * w * motion[i].pair));
            if signed(rest, single) > 0. && signed(rest, posed) < 0. && signed(single, posed) < 0. {
                for i in face {
                    hit[i] = true;
                }
                before += 1;
                worst = worst.min(signed(single, posed));
            }
        }
    }
    if before == 0 {
        return Ok(None);
    }
    let seeds = hit.iter().filter(|&&v| v).count();
    let mut keep: Vec<_> = hit.iter().map(|&v| if v { 0. } else { 1. }).collect();
    // Eleven source triangle rings reduce displacement discontinuities at
    // the patch boundary. The incisor surfaces are excluded throughout.
    for step in 1..=11 {
        let t = step as f32 / 12.;
        let value = t * t * (3. - 2. * t);
        let mut next = hit.clone();
        for face in faces {
            if face.iter().any(|&i| hit[i]) {
                for &i in face {
                    if !hit[i] {
                        keep[i] = value;
                        next[i] = true;
                    }
                }
            }
        }
        hit = next;
    }
    let mut after = 0;
    let mut minimum = f32::INFINITY;
    for &face in faces {
        if !face.iter().any(|&i| hit[i]) {
            continue;
        }
        let rest = normal(face.map(|i| points[i]));
        for w in STRENGTHS {
            let single = normal(face.map(|i| points[i] + w * motion[i].single));
            let posed = normal(
                face.map(|i| points[i] + w * motion[i].single + w * w * keep[i] * motion[i].pair),
            );
            if signed(rest, single) > 0. {
                let area = signed(single, posed);
                minimum = minimum.min(area);
                if signed(rest, posed) <= 0. || area <= 0. {
                    after += 1;
                }
            }
        }
    }
    ensure!(
        after == 0 && minimum.is_finite(),
        "bilateral smile correction failed its local area test"
    );
    Ok(Some((
        keep,
        json!({
            "algorithm": "bilateral smile source triangle support v2",
            "seed_positions": seeds,
            "triangle_samples_before": before,
            "triangle_samples_after": after,
            "minimum_signed_fraction_before": worst,
            "minimum_signed_fraction_after": minimum
        }),
    )))
}

/// The caller has verified EOH2 dimensions and exact source corner order.
/// Preserve all other channels and the complete neutral vertex stream.
pub fn repair(bytes: &mut [u8], head: &Head, model: &Model) -> Result<Option<Value>> {
    if !head.actions.contains(&PAIR) {
        return Ok(None);
    }
    let mesh = model.meshes().first().context("missing face mesh")?;
    let ids = head.skin_indices();
    ensure!(
        mesh.name == "head_lod0_mesh" && ids.len() == mesh.corners.len(),
        "wrong face topology"
    );
    let n = mesh.positions.len();
    let mut points = vec![None; n];
    let mut source = vec![None; head.points.len()];
    for (&i, corner) in ids.iter().zip(&mesh.corners) {
        let j = corner.position as usize;
        let p = head.points[i];
        ensure!(points[j].is_none_or(|q| q == p), "inconsistent smile seam");
        points[j] = Some(p);
        source[i] = Some(j);
    }
    let points = points
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .context("incomplete skin map")?;
    let mut faces = Vec::new();
    for tri in &head.triangles {
        if let [Some(a), Some(b), Some(c)] = tri.map(|i| source[i]) {
            faces.push([a, b, c]);
        }
    }
    let start = 16 + 52 * head.points.len() + 12 * head.triangles.len();
    let rows = bytes.get_mut(start..).context("truncated smile data")?;
    ensure!(rows.len().is_multiple_of(32), "truncated smile row");
    let mut terms = vec![[None; 3]; head.points.len()];
    for row in rows.chunks_exact(32) {
        let key = u32::from_le_bytes(row[4..8].try_into()?) as usize;
        let slot = match key {
            AK_MOUTH_SMILE_L => 0,
            AK_MOUTH_SMILE_R => 1,
            PAIR => 2,
            _ => continue,
        };
        let i = u32::from_le_bytes(row[..4].try_into()?) as usize;
        ensure!(i < source.len(), "invalid smile index");
        if source[i].is_none() {
            continue;
        }
        let p = xyz(&row[8..]);
        ensure!(
            p.is_finite() && p.length() < 0.1 && terms[i][slot].replace(p).is_none(),
            "invalid or duplicate smile contribution"
        );
    }
    let mut motion = vec![None; n];
    for &i in ids {
        let j = source[i].unwrap();
        let [left, right, pair] = terms[i].map(|v| v.unwrap_or(Vec3::ZERO));
        let candidate = Motion {
            single: left + right,
            pair,
        };
        ensure!(
            motion[j].is_none_or(|v: Motion| v.single == candidate.single && v.pair == pair),
            "inconsistent smile displacements across a seam"
        );
        motion[j] = Some(candidate);
    }
    let motion = motion
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .context("missing smile rows")?;
    let Some((keep, mut report)) = mask(&points, &motion, &faces, incisors(head)?)? else {
        return Ok(None);
    };
    let mut changed = 0;
    for row in rows.chunks_exact_mut(32) {
        if u32::from_le_bytes(row[4..8].try_into()?) as usize != PAIR {
            continue;
        }
        let i = u32::from_le_bytes(row[..4].try_into()?) as usize;
        let Some(j) = source[i] else {
            continue;
        };
        if keep[j] == 1. {
            continue;
        }
        for group in row[8..].chunks_exact_mut(12) {
            let v = xyz(group);
            ensure!(v.is_finite(), "nonfinite smile motion");
            put(group, v * keep[j]);
        }
        changed += 1;
    }
    ensure!(changed > 0, "missing smile corrective");
    report["modified_rows"] = json!(changed);
    Ok(Some(report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrective_is_local_and_requires_a_pair_caused_turn() -> Result<()> {
        let points = [
            Vec3::ZERO,
            Vec3::X * 0.001,
            Vec3::Y * 0.001,
            Vec3::X * 0.001 + Vec3::Y * 0.001,
            Vec3::Z * 0.1,
            Vec3::Z * 0.1 + Vec3::X * 0.001,
            Vec3::Z * 0.1 + Vec3::Y * 0.001,
        ];
        let faces = [[0, 1, 2], [1, 3, 2], [4, 5, 6]];
        let mut motion = [Motion::default(); 7];
        motion[2].pair = -Vec3::Y * 0.002;
        motion[6].pair = -Vec3::Y * 0.002;
        let (keep, report) = mask(&points, &motion, &faces, Vec3::ZERO)?.unwrap();
        assert_eq!(&keep[..3], &[0., 0., 0.]);
        let t = 1. / 12.;
        assert_eq!(keep[3], t * t * (3. - 2. * t));
        assert_eq!(&keep[4..], &[1., 1., 1.]);
        assert_eq!(report["triangle_samples_after"], 0);
        motion[2].single = motion[2].pair;
        motion[2].pair = Vec3::ZERO;
        assert!(mask(&points, &motion, &faces, Vec3::ZERO)?.is_none());
        Ok(())
    }
}
