// SPDX-License-Identifier: Apache-2.0
//! Apply a calibrated identity delta to an already authored private actor.
//! The caller translates its complete head and hair by the returned offset.
//! Only the four requested EOM parts and the 55 rest pivots are replaced.
mod cloth;
mod mesh;
mod shoes;

use anyhow::{Context, Result, ensure};
use eo_agents::dna::{
    Model,
    body::{BodyFit, BodyMeasurements, BodyModel},
};
use glam::Vec3;
use mesh::Packed;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const BODY: &str = "body.eom";
const GARMENT: &str = "outfit.eom";
const ALTERNATE: &str = "outfit_alt.eom";
const SHOES: &str = "shoes.eom";
const VOLUME: &str = "Body Volume";

/// Both numbers come from the author. Their ratio is a geometric request
/// under constant average density, independent of simulation mass.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MassKg {
    reference: f64,
    target: f64,
}

#[derive(Serialize)]
pub struct MassReport {
    assumption: &'static str,
    surface: &'static str,
    reference_kg: f64,
    target_kg: f64,
    reference_volume_litres: f64,
    pub target_volume_litres: f64,
    achieved_volume_litres: f64,
}

impl MassKg {
    fn volume(self, reference: BodyMeasurements) -> Result<f64> {
        ensure!(
            self.reference.is_finite() && self.reference > 0.
                && self.target.is_finite() && self.target > 0.,
            "mass_kg requires two finite positive values"
        );
        let litres = reference.volume_litres * (self.target / self.reference);
        let (low, high) = reference.limits(VOLUME)?;
        ensure!(
            (low..=high).contains(&litres),
            "mass_kg implies an unsupported source volume, expected {low:.3} to {high:.3} L"
        );
        Ok(litres)
    }
}

fn fit_request(
    template: &BodyModel,
    before: &BodyFit,
    measurements: &BTreeMap<String, f64>,
    mass_kg: Option<MassKg>,
) -> Result<(BodyFit, Option<MassReport>)> {
    let mut pins: Vec<_> = measurements.iter().map(|(k, &v)| (k.as_str(), v)).collect();
    let mass = if let Some(mass) = mass_kg {
        ensure!(!measurements.contains_key(VOLUME), "mass_kg conflicts with Body Volume");
        let source = template.measurements(before)?;
        let target = mass.volume(source)?;
        pins.push((VOLUME, target));
        Some((mass, source.volume_litres, target))
    } else {
        None
    };
    // The fitter additionally checks the derived edit against the volume
    // after Height and any other requested tapes have been fitted.
    let after = template.fit_from(before, &pins)?;
    for &(name, value) in &pins {
        let err = (after.values[name] - value).abs();
        let tolerance = match name {
            "Fat" | "Muscularity" | "Masculine/Feminine" => 0.02,
            _ => 0.25,
        };
        ensure!(err <= tolerance, "could not fit {name} within tolerance ({err})");
    }
    let report = if let Some((mass, reference, target)) = mass {
        let measured = template.measurements(&after)?.volume_litres;
        ensure!((measured - target).abs() <= 0.25, "volume misses requested target");
        Some(MassReport {
            assumption: "constant average density",
            surface: "projected combined identity template including head",
            reference_kg: mass.reference,
            target_kg: mass.target,
            reference_volume_litres: reference,
            target_volume_litres: target,
            achieved_volume_litres: measured,
        })
    } else {
        None
    };
    Ok((after, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_uses_only_the_ratio_and_existing_volume_range() {
        let measured = BodyMeasurements {
            glute_projection_cm: [10., 10.],
            volume_litres: 80.,
        };
        for (reference, target, expected) in [(50., 47., 75.2), (50., 50., 80.), (100., 106., 84.8)] {
            let mass = MassKg { reference, target };
            assert!((mass.volume(measured).unwrap() - expected).abs() < 1e-10);
        }
        for invalid in [0., -1., f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for mass in [
                MassKg { reference: invalid, target: 70. },
                MassKg { reference: 70., target: invalid },
            ] {
                assert!(mass.volume(measured).is_err());
            }
        }
        for target in [93.99, 106.01] {
            assert!(MassKg { reference: 100., target }.volume(measured).is_err());
        }
    }

    #[test]
    fn mass_and_stature_use_the_measured_reference() -> Result<()> {
        let Some(path) = std::env::var_os("EO_METAHUMAN_BODY_MODEL") else {
            return Ok(());
        };
        let model = BodyModel::read(&std::fs::read(path)?)?;
        let before = model.fit(&[("Height", 170.)])?;
        let reference = model.measurements(&before)?.volume_litres;
        let mass = MassKg { reference: 70., target: 71. };
        let mut pins = BTreeMap::from([("Height".to_owned(), 171.)]);
        let (fit, report) = fit_request(&model, &before, &pins, Some(mass))?;
        let report = report.context("missing mass report")?;
        let requested = reference * (71. / 70.);
        assert_eq!(report.target_volume_litres, requested);
        assert_eq!(report.reference_volume_litres, reference);
        let achieved = model.measurements(&fit)?.volume_litres;
        assert_eq!(report.achieved_volume_litres, achieved);
        assert!((achieved - requested).abs() <= 0.25);
        assert!((fit.values["Height"] - 171.).abs() <= 0.25);
        pins.insert(VOLUME.into(), requested);
        assert!(fit_request(&model, &before, &pins, Some(mass)).is_err());
        let (explicit, report) = fit_request(&model, &before, &pins, None)?;
        assert!(report.is_none());
        assert_eq!(fit, explicit);
        Ok(())
    }

    #[test]
    fn mass_recipe_requires_a_complete_named_pair() {
        for invalid in [
            r#"{"reference":70}"#,
            r#"{"target":72}"#,
            r#"{"reference":70,"target":72,"other":1}"#,
            r#"{"reference":1e400,"target":72}"#,
        ] {
            assert!(serde_json::from_str::<MassKg>(invalid).is_err());
        }
        assert!(serde_json::from_str::<MassKg>(r#"{"reference":70,"target":72}"#).is_ok());
    }
}

/// The authored bind table uses left before right for the arms and fingers,
/// then the leg pairs. Jaw and eye centres come from the fitted face.
fn bind_names() -> Vec<String> {
    let mut names: Vec<_> = [
        "pelvis", "spine_01", "spine_03", "spine_05", "neck_01", "head", "", "", "",
    ]
    .map(str::to_owned)
    .to_vec();
    for side in ["l", "r"] {
        for bone in ["clavicle", "upperarm", "lowerarm", "hand"] {
            names.push(format!("{bone}_{side}"));
        }
        for finger in ["thumb", "index", "middle", "ring", "pinky"] {
            for ordinal in 1..=3 {
                names.push(format!("{finger}_{ordinal:02}_{side}"));
            }
        }
    }
    for side in ["l", "r"] {
        for bone in ["thigh", "calf", "foot", "ball"] {
            names.push(format!("{bone}_{side}"));
        }
    }
    names
}

fn blend_to_neck(p: Vec3, ring: &[Vec3]) -> f32 {
    let d = ring
        .iter()
        .map(|&v| v.distance(p))
        .fold(f32::INFINITY, f32::min);
    let t = (d / 0.11).clamp(0., 1.);
    1. - t * t * (3. - 2. * t)
}

fn adapt_bind(
    template: &BodyModel,
    before: &BodyFit,
    after: &BodyFit,
    bind: &[Vec3; 55],
    head: Vec3,
    ring: &[Vec3],
) -> Result<[Vec3; 55]> {
    let mut fitted = *bind;
    for (slot, name) in bind_names().into_iter().enumerate() {
        ensure!(bind[slot].is_finite(), "invalid authored pivot {slot}");
        if name.is_empty() {
            fitted[slot] += head;
            continue;
        }
        let id = template
            .definition()
            .joints
            .iter()
            .position(|s| s == &name)
            .with_context(|| format!("missing source joint {name}"))?;
        ensure!(
            (before.joints[id] * 0.01).distance(bind[slot]) < 0.0001,
            "bind mismatch for {name}"
        );
        let d = (after.joints[id] - before.joints[id]) * 0.01;
        fitted[slot] += match slot {
            4 => d.lerp(head, blend_to_neck(bind[slot], ring)),
            5 => head,
            _ => d,
        };
    }
    ensure!(
        fitted[7].x > fitted[8].x
            && fitted[10].x > fitted[29].x
            && fitted[7].y > fitted[10].y
            && fitted[10].y > fitted[47].y
            && fitted[47].y > fitted[48].y
            && fitted[48].y > fitted[49].y
            && fitted[49].y > fitted[50].y,
        "inconsistent fitted joint order"
    );
    Ok(fitted)
}

/// Absolute target measurements in centimetres or dimensionless scores.
/// The caller must include the matching original head.eom for collar checks.
/// The original head and hair bytes are left for the caller to translate.
pub fn reshape(
    template: &BodyModel,
    source: &Model,
    measurements: &BTreeMap<String, f64>,
    mass_kg: Option<MassKg>,
    toe_allowance_mm: Option<f32>,
    parts: &mut BTreeMap<String, Vec<u8>>,
    bind: &mut [Vec3; 55],
) -> Result<(Vec3, Vec<Vec3>, Option<MassReport>)> {
    let before = template.project_model(source)?;
    let (after, report) = fit_request(template, &before, measurements, mass_kg)?;
    let get = |name: &str| parts.get(name).with_context(|| format!("missing {name}"));
    let body = Packed::read(get(BODY)?, 0x52)?;
    let garment = Packed::read(get(GARMENT)?, 0x59)?;
    let shoes = Packed::read(get(SHOES)?, 0x09)?;
    ensure!(
        get(GARMENT)? == get(ALTERNATE)?,
        "r05 outfit variants do not share geometry"
    );
    let source_mesh = &source.meshes()[0];
    let ids = body.correspondence(source_mesh)?;
    let map = template
        .body_indices(0)
        .context("missing body vertex map")?;
    let mut original: Vec<_> = source_mesh.positions.iter().map(|p| *p * 0.01).collect();
    let displacement: Vec<_> = map
        .iter()
        .map(|&i| (after.positions[i] - before.positions[i]) * 0.01)
        .collect();

    // The first 24,049 combined positions belong to the head skin. The
    // garment hides the 92 shared positions in the rendered body, so use
    // the complete source ring instead of inferring it from the cut mesh.
    let seam: Vec<_> = map
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v < 24_049).then_some(i))
        .collect();
    ensure!(seam.len() == 92, "wrong body/head seam");
    let ring: Vec<_> = seam.iter().map(|&i| original[i]).collect();
    let head = seam.iter().map(|&i| displacement[i]).sum::<Vec3>() / seam.len() as f32;
    ensure!(head.length() <= 0.10, "head shift exceeds supported range");
    let fitted = adapt_bind(template, &before, &after, bind, head, &ring)?;
    let resized = after.raw != before.raw;
    if !resized && toe_allowance_mm.is_none() {
        return Ok((Vec3::ZERO, eo_agents::dna::knee::Knees::centres(source, &before, &before)?, report));
    }
    let mut target: Vec<_> = original
        .iter()
        .zip(displacement)
        .map(|(&p, d)| p + d.lerp(head, blend_to_neck(p, &ring)))
        .collect();
    let mut triangles: Vec<_> = source_mesh
        .triangles
        .iter()
        .map(|f| f.map(|c| source_mesh.corners[c as usize].position as usize))
        .collect();
    let visible: Vec<_> = ids.iter().map(|&i| target[i]).collect();
    let mut footwear = if resized {
        shoes::transfer(&shoes, &original, &target, &triangles, bind, &fitted)?
    } else {
        shoes.points.clone()
    };
    if let Some(mm) = toe_allowance_mm {
        shoes::toe_allowance(
            &shoes, get(SHOES)?, &mut footwear, &target, &triangles, &fitted, mm,
        )?;
    }
    let packed_shoes = shoes.encode(get(SHOES)?, &footwear, &shoes.normals_for(&footwear)?)?;
    if !resized {
        parts.insert(SHOES.into(), packed_shoes);
        return Ok((Vec3::ZERO, eo_agents::dna::knee::Knees::centres(source, &before, &before)?, report));
    }
    mesh::head_skin(
        get("head.eom")?,
        &ring,
        head,
        &mut original,
        &mut target,
        &mut triangles,
    )?;
    let clothing = cloth::transfer(&garment, &original, &target, &triangles)?;

    let packed_body = body.encode(get(BODY)?, &visible, &body.normals_for(&visible)?)?;
    let packed_clothing =
        garment.encode(get(GARMENT)?, &clothing, &garment.normals_for(&clothing)?)?;
    parts.insert(BODY.into(), packed_body);
    parts.insert(GARMENT.into(), packed_clothing.clone());
    parts.insert(ALTERNATE.into(), packed_clothing);
    parts.insert(SHOES.into(), packed_shoes);
    *bind = fitted;
    let centres = eo_agents::dna::knee::Knees::centres(source, &before, &after)?;
    Ok((head, centres, report))
}

/// Keep the source's body-type score and edit stature and proportions
/// together. The three builds are shorter and leaner, taller and more
/// muscular, and fuller through the waist and hips.
pub fn suggestions(template: &BodyModel, source: &Model) -> Result<Vec<Vec<(&'static str, f64)>>> {
    let fit = template.project_model(source)?;
    let keys = [
        "Height",
        "Chest",
        "Waist",
        "Hip",
        "Across Shoulder",
        "Fat",
        "Muscularity",
        "Masculine/Feminine",
    ];
    Ok([
        [-5., -3., -5., -4., -1., -0.30, 0.08, 0.],
        [5., 3., 1., 2., 1.5, -0.12, 0.15, 0.],
        [1., 5., 8., 6., 0.5, 0.35, -0.15, 0.],
    ]
    .into_iter()
    .map(|d| {
        keys.into_iter()
            .zip(d)
            .map(|(k, v)| (k, fit.values[k] + v))
            .collect()
    })
    .collect())
}
