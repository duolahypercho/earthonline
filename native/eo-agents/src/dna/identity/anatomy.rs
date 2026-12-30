// SPDX-License-Identifier: Apache-2.0
//! Rest-shape checks use the source's actual eyelid curves, lip zipper,
//! nostril rims and incisor landmarks. Measurements are in millimeters.

use super::{EYES, HEAD, TEETH};
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3, Vec3};
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) struct Landmarks {
    pub points: BTreeMap<String, usize>,
    teeth: [usize; 4],
    lids: [[Vec<usize>; 2]; 2],
    nostrils: [Vec<usize>; 2],
    lips: [Vec<usize>; 2],
}

fn ids(value: &Value) -> Result<Vec<usize>> {
    let items = value.as_array().context("missing facial curve")?;
    ensure!(
        (3..=256).contains(&items.len()),
        "invalid facial curve length"
    );
    items
        .iter()
        .map(|v| {
            let i = v.as_u64().context("invalid curve index")? as usize;
            ensure!(i < super::LAYOUT[HEAD].1, "facial curve out of range");
            Ok(i)
        })
        .collect()
}

impl Landmarks {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let data: Value = serde_json::from_slice(bytes)?;
        let mut points = BTreeMap::new();
        for (k, v) in data.as_object().context("expected facial landmarks")? {
            if v["type"] != "landmark" || v.get("mesh").is_some_and(|m| m != "head_lod0_mesh") {
                continue;
            }
            let i = v["vID"].as_u64().context("missing point index")? as usize;
            ensure!(i < super::LAYOUT[HEAD].1, "facial landmark out of range");
            points.insert(k.clone(), i);
        }
        for name in [
            "pt_mouth_corner_l",
            "pt_mouth_corner_r",
            "pt_lip_upper_outer_m",
            "pt_lip_lower_outer_m",
            "pt_eye_corner_inner_l",
            "pt_eye_corner_inner_r",
            "pt_eye_corner_outer_l",
            "pt_eye_corner_outer_r",
        ] {
            ensure!(points.contains_key(name), "missing {name}");
        }
        let tooth = |key: &str| -> Result<usize> {
            let record = &data[key];
            let i = record["vID"].as_u64().context("missing incisor index")? as usize;
            ensure!(
                record["mesh"] == "teeth_lod0_mesh" && i < super::LAYOUT[TEETH].1,
                "invalid incisor"
            );
            Ok(i)
        };
        let lids = |side| -> Result<[Vec<usize>; 2]> {
            Ok([
                ids(&data[format!("crv_eyelid_upper_{side}")]["vIDs"])?,
                ids(&data[format!("crv_eyelid_lower_{side}")]["vIDs"])?,
            ])
        };
        let lips = [
            ids(&data["inner_lips"]["upperlip_zipper"])?,
            ids(&data["inner_lips"]["lowerlip_zipper"])?,
        ];
        ensure!(
            lips[0].len() == lips[1].len(),
            "mismatched lip contact lines"
        );
        Ok(Self {
            points,
            teeth: [
                tooth("pt_tooth_upper")?,
                tooth("pt_tooth_upper_2")?,
                tooth("pt_tooth_lower")?,
                tooth("pt_tooth_lower_2")?,
            ],
            lids: [lids("l")?, lids("r")?],
            nostrils: [
                ids(&data["crv_nostril_l"]["vIDs"])?,
                ids(&data["crv_nostril_r"]["vIDs"])?,
            ],
            lips,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Measurements {
    pub eye_span_mm: f32,
    pub aperture_mm: [f32; 2],
    pub globe_radius_mm: [f32; 2],
    pub lid_clearance_mm: [f32; 2],
    pub nose_width_mm: f32,
    pub nostril_width_mm: [f32; 2],
    pub mouth_width_mm: f32,
    pub lip_height_mm: f32,
    /// Signed upper minus lower height at the contact line.
    pub lip_gap_mm: [f32; 2],
    pub overbite_mm: f32,
    pub overjet_mm: f32,
    pub incisor_clearance_mm: f32,
    pub max_seam_shift_mm: f32,
}

/// Fit the sclera with a centered least-squares sphere. Omitting the most
/// anterior cap excludes the corneal bulge from the rotation center.
fn globe(points: &[Vec3]) -> Result<(Vec3, f32)> {
    let min = points.iter().map(|p| p.z).fold(f32::INFINITY, f32::min);
    let max = points.iter().map(|p| p.z).fold(f32::NEG_INFINITY, f32::max);
    let sample = points
        .iter()
        .filter(|p| p.z < min + 0.79 * (max - min))
        .map(|p| p.as_dvec3())
        .collect::<Vec<_>>();
    ensure!(sample.len() > 100, "insufficient sclera samples");
    let origin = sample.iter().sum::<DVec3>() / sample.len() as f64;
    let mut covariance = DMat3::ZERO;
    let mut rhs = DVec3::ZERO;
    for &p in &sample {
        let v = p - origin;
        covariance += DMat3::from_cols(v * v.x, v * v.y, v * v.z);
        rhs += v * (0.5 * v.length_squared());
    }
    ensure!(covariance.determinant() > 1e-7, "degenerate globe");
    let center = origin + covariance.inverse() * rhs;
    let mut radii = sample
        .iter()
        .map(|p| p.distance(center))
        .collect::<Vec<_>>();
    radii.sort_by(f64::total_cmp);
    let radius = radii[radii.len() / 2];
    ensure!(
        center.is_finite() && (0.9..=1.7).contains(&radius),
        "invalid eye radius"
    );
    ensure!(
        (radii[radii.len() * 95 / 100] - radii[radii.len() / 20]) < 0.055
            && points
                .iter()
                .all(|p| (p.as_dvec3().distance(center) - radius).abs() < 0.2),
        "distorted sclera"
    );
    Ok((center.as_vec3(), radius as f32))
}

pub(super) fn inspect(
    marks: &Landmarks,
    meshes: &[Vec<Vec3>],
    joints: &mut [Vec3],
    eye_joints: [usize; 2],
    seam_shift: f32,
) -> Result<Measurements> {
    let head = &meshes[HEAD];
    let at = |name: &str| head[marks.points[name]];
    let mut aperture = [0.; 2];
    let mut radius = [0.; 2];
    let mut clearance = [0.; 2];
    let mut nostril = [0.; 2];
    let mut rim = [0.; 2];
    for (side, suffix) in ["l", "r"].iter().enumerate() {
        let (center, r) = globe(&meshes[EYES[side]])?;
        joints[eye_joints[side]] = center;
        radius[side] = r * 10.;
        let inner = at(&format!("pt_eye_corner_inner_{suffix}"));
        let outer = at(&format!("pt_eye_corner_outer_{suffix}"));
        let middle = (inner.x + outer.x) * 0.5;
        let mut heights = [0.; 2];
        clearance[side] = f32::INFINITY;
        for (lid, ids) in marks.lids[side].iter().enumerate() {
            let mut points = ids.iter().map(|&id| head[id]).collect::<Vec<_>>();
            points.sort_by(|a, b| (a.x - middle).abs().total_cmp(&(b.x - middle).abs()));
            let mut mid = [points[0].y, points[1].y, points[2].y];
            mid.sort_by(f32::total_cmp);
            heights[lid] = mid[1];
            for p in points {
                clearance[side] = clearance[side].min((p.distance(center) - r) * 10.);
            }
        }
        aperture[side] = 10. * (heights[0] - heights[1]);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &v in &marks.nostrils[side] {
            let x = head[v].x * if side == 0 { 1. } else { -1. };
            min = min.min(x);
            max = max.max(x);
        }
        ensure!(min > 0., "nostril crossed the midline");
        rim[side] = max;
        nostril[side] = 10. * (max - min);
    }
    // Exported zipper arrays are unordered. Pair the two lines by lateral
    // coordinate, not by their JSON array offset.
    let lips = marks.lips.each_ref().map(|ids| {
        let mut points = ids.iter().map(|&id| head[id]).collect::<Vec<_>>();
        points.sort_by(|a, b| a.x.total_cmp(&b.x));
        points
    });
    let mut lip_gap = [f32::INFINITY, f32::NEG_INFINITY];
    for (a, b) in lips[0].iter().zip(&lips[1]) {
        let gap = 10. * (a.y - b.y);
        lip_gap[0] = lip_gap[0].min(gap);
        lip_gap[1] = lip_gap[1].max(gap);
    }
    let [a, b, c, d] = marks.teeth.map(|i| meshes[TEETH][i]);
    let upper = (a + b) * 0.5;
    let lower = (c + d) * 0.5;
    let front = lips[0]
        .iter()
        .map(|p| p.z)
        .fold(f32::NEG_INFINITY, f32::max);
    let measurements = Measurements {
        eye_span_mm: 10. * at("pt_eye_corner_inner_l").distance(at("pt_eye_corner_inner_r")),
        aperture_mm: aperture,
        globe_radius_mm: radius,
        lid_clearance_mm: clearance,
        nose_width_mm: 10. * (rim[0] + rim[1]),
        nostril_width_mm: nostril,
        mouth_width_mm: 10. * at("pt_mouth_corner_l").distance(at("pt_mouth_corner_r")),
        lip_height_mm: 10. * at("pt_lip_upper_outer_m").distance(at("pt_lip_lower_outer_m")),
        lip_gap_mm: lip_gap,
        overbite_mm: 10. * (lower.y - upper.y),
        overjet_mm: 10. * (upper.z - lower.z),
        incisor_clearance_mm: 10. * (front - upper.z),
        max_seam_shift_mm: seam_shift * 10.,
    };
    measurements.validate()?;
    Ok(measurements)
}

impl Measurements {
    fn validate(&self) -> Result<()> {
        ensure!(self.max_seam_shift_mm == 0., "neck seam moved");
        ensure!(
            (23. ..=45.).contains(&self.eye_span_mm)
                && self.aperture_mm.iter().all(|v| (5. ..=15.).contains(v))
                && self
                    .lid_clearance_mm
                    .iter()
                    .all(|v| (-0.7..=0.8).contains(v)),
            "eyelid clearance or opening outside the rest envelope"
        );
        ensure!(
            (20. ..=47.).contains(&self.nose_width_mm)
                && self
                    .nostril_width_mm
                    .iter()
                    .all(|v| (6. ..=19.).contains(v)),
            "nostril width outside the rest envelope"
        );
        ensure!(
            (36. ..=66.).contains(&self.mouth_width_mm)
                && (10. ..=25.).contains(&self.lip_height_mm)
                && self.lip_gap_mm[0] >= -0.9
                && self.lip_gap_mm[1] <= 0.85,
            "lip contact or span outside the rest envelope"
        );
        ensure!(
            (0. ..=5.).contains(&self.overbite_mm)
                && (0. ..=6.).contains(&self.overjet_mm)
                && self.incisor_clearance_mm > 1.5,
            "invalid incisor placement"
        );
        Ok(())
    }
}
