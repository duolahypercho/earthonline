// SPDX-License-Identifier: Apache-2.0
//! Offline measurement and correspondence audit. Run with body_model.dna,
//! followed by zero or more pairs of Creator constraints.json and Body.dna.
use anyhow::{Context, Result, ensure};
use eo_agents::dna::{
    Model,
    body::{BodyFit, BodyModel},
};
use glam::{DQuat, DVec3, EulerRot, Vec3};
use serde::Deserialize;
use std::{env, fs};

#[derive(Deserialize)]
struct Constraint {
    name: String,
    is_active: bool,
    target_measurement: f64,
}

fn error(label: &str, actual: &[Vec3], expected: &[Vec3]) -> Result<()> {
    ensure!(
        actual.len() == expected.len() && !actual.is_empty(),
        "mismatched {label} samples"
    );
    let mut errors: Vec<_> = actual
        .iter()
        .zip(expected)
        .map(|(p, q)| 10. * p.as_dvec3().distance(q.as_dvec3()))
        .collect();
    let rms = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
    errors.sort_by(f64::total_cmp);
    println!(
        "{label} mm: RMS {rms:.3} p95 {:.3} max {:.3}",
        errors[errors.len() * 95 / 100],
        errors[errors.len() - 1]
    );
    Ok(())
}

fn report(template: &BodyModel, source: &Model, fit: &BodyFit) -> Result<()> {
    let d = source.rig().definition();
    ensure!(
        d.joints == template.definition().joints && d.parents == template.definition().parents,
        "incompatible source skeleton"
    );
    error(
        "surface",
        &template.body_positions(fit, 0)?,
        &source.meshes()[0].positions,
    )?;
    let mut global = vec![(DQuat::IDENTITY, DVec3::ZERO); d.joints.len()];
    for (i, &parent) in d.parents.iter().enumerate() {
        let (q, t) = global[parent as usize];
        let [x, y, z] = d.rotations[i].map(|v| f64::from(v).to_radians());
        let offset = DVec3::from_array(d.translations[i].map(f64::from));
        global[i] = (
            q * DQuat::from_euler(EulerRot::ZYX, z, y, x),
            t + q * offset,
        );
    }
    let centres: Vec<_> = global.iter().map(|(_, p)| p.as_vec3()).collect();
    error("joints", &fit.joints, &centres)?;
    Ok(())
}

fn derived(template: &BodyModel, fit: &BodyFit) -> Result<()> {
    let m = template.measurements(fit)?;
    println!(
        "Glute projection L/R {:.4}/{:.4} cm, body volume {:.4} L",
        m.glute_projection_cm[0], m.glute_projection_cm[1], m.volume_litres
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let path = args
        .next()
        .context("expected body_model.dna [constraints.json Body.dna]...")?;
    let template = BodyModel::read(&fs::read(path)?)?;
    let neutral = template.neutral()?;
    println!("Neutral measures (cm or semantic score)");
    for (name, value) in &neutral.values {
        println!("{name:<24}{value:>9.4}");
    }
    derived(&template, &neutral)?;
    while let Some(path) = args.next() {
        let dna = args
            .next()
            .context("expected Body.dna after constraints.json")?;
        let inputs: Vec<Constraint> = serde_json::from_slice(&fs::read(path)?)?;
        let source = Model::read(&fs::read(&dna)?, 0)?;
        let targets: Vec<_> = inputs
            .iter()
            .filter(|c| c.is_active)
            .map(|c| (c.name.as_str(), c.target_measurement))
            .collect();
        let fit = template.fit(&targets)?;
        let projection = template.project_model(&source)?;
        println!(
            "\n{}\nMeasurement               Target    Fit       Projection",
            dna.to_string_lossy()
        );
        for c in &inputs {
            let a = fit
                .values
                .get(&c.name)
                .context("unknown input measurement")?;
            let b = projection.values[&c.name];
            println!(
                "{:<23} {:>9.4}{} {:>9.4} {:>9.4}",
                c.name,
                c.target_measurement,
                if c.is_active { "*" } else { " " },
                a,
                b
            );
        }
        println!("Active measurements");
        report(&template, &source, &fit)?;
        println!("Dense projection");
        report(&template, &source, &projection)?;
        derived(&template, &projection)?;
    }
    Ok(())
}
