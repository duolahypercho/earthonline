// SPDX-License-Identifier: Apache-2.0
//! Offline face identity study. Input paths are private local files.
//! Run with the MetaHuman plugin root and two pairs of Creator exports,
//! ordered as face-state.json then Head.mesh for each subject.
//! The example reports geometry and coefficient digests without writing art.
mod face_input;
use anyhow::{Context, Result, ensure};
use eo_agents::dna::{
    Model,
    identity::{FaceFit, FaceSpace},
};
use face_input::rest;
use glam::Vec3;
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn verified(path: &Path, sha: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        hex(&Sha256::digest(&bytes)) == sha,
        "unexpected source: {}",
        path.display()
    );
    Ok(bytes)
}

fn report(label: &str, anchor: &[Vec<Vec3>], fit: &FaceFit) {
    let m = fit.measurements;
    let ds = anchor[0]
        .iter()
        .zip(&fit.meshes[0])
        .map(|(a, b)| a.distance(*b) * 10.);
    let rms = (ds.clone().map(|d| d * d).sum::<f32>() / anchor[0].len() as f32).sqrt();
    println!(
        "{label:<8} RMS {rms:.2} max {:.2} seam {:.3} mouth {:.2} lip {:.2} nose {:.2} aperture {:.2?} sclera {:.2?} lid {:.2?} zipper {:.2?} bite {:.2} jet {:.2}",
        ds.fold(0., f32::max),
        m.max_seam_shift_mm,
        m.mouth_width_mm,
        m.lip_height_mm,
        m.nose_width_mm,
        m.aperture_mm,
        m.globe_radius_mm,
        m.lid_clearance_mm,
        m.lip_gap_mm,
        m.overbite_mm,
        m.overjet_mm
    );
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 5,
        "usage: face_fit METAHUMAN_PLUGIN_ROOT A_face-state.json A_Head.mesh B_face-state.json B_Head.mesh"
    );
    let root = Path::new(&args[0]);
    let model = Model::read(
        &verified(
            &root.join("MetaHumanCoreTechLib/Content/ArchetypeDNA/SKM_Face.dna"),
            "9c4f1ded0eeb836e10d4735cab106a4be78117c408e0905de132a633d4d8d773",
        )?,
        0,
    )?;
    let template = root.join("MetaHumanCharacter/Content/Face/IdentityTemplate");
    let space = FaceSpace::read(
        &model,
        &fs::read(template.join("rig_calibration_models/geo_and_bindpose.pca"))?,
        &fs::read(template.join("masks_face.json"))?,
        &fs::read(template.join("face_landmarks.json"))?,
        &fs::read(template.join("bounds_config.json"))?,
    )?;
    let state_data = [fs::read(&args[1])?, fs::read(&args[3])?];
    let states = [space.state(&state_data[0])?, space.state(&state_data[1])?];
    for i in 0..2 {
        let source = &states[i];
        let donor = &states[1 - i];
        let mesh_data = fs::read(&args[2 + 2 * i])?;
        let anchor = rest(&model, &mesh_data)?;
        println!("Source {} (mm)", i + 1);
        let original = space.transfer(source, source, &anchor)?;
        ensure!(
            original.meshes == anchor,
            "identity transfer changed the source"
        );
        println!(
            "  Creator state SHA-256 {}",
            hex(&Sha256::digest(&state_data[i]))
        );
        println!(
            "  Creator head SHA-256 {}",
            hex(&Sha256::digest(&mesh_data))
        );
        println!(
            "  Upper-face registration RMS {:.4} mm",
            original
                .registration_rms_mm
                .context("missing registration")?
        );
        report("source", &anchor, &original);
        for (label, state) in ["jaw", "brow", "cheek"]
            .into_iter()
            .zip(space.studies(source, donor)?)
        {
            let fit = space.transfer(source, &state, &anchor)?;
            report(label, &anchor, &fit);
            let mut hash = Sha256::new();
            for x in state.coefficients() {
                hash.update(x.to_le_bytes());
            }
            println!("  state SHA-256 {}", hex(&hash.finalize()));
        }
    }
    Ok(())
}
