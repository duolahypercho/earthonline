// SPDX-License-Identifier: Apache-2.0
//! Check a private authored rig and optional scalar OpenRigLogic reference.
//! See sandbox/characters/RIG-STUDY.md. No model data are written.
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use eo_agents::dna::{Model, Output, Rig, Surface};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let source = args
        .next()
        .context("usage: dna_probe SOURCE.dna [REFERENCE.dvr]")?;
    let reference = args.next();
    ensure!(args.next().is_none(), "unexpected argument");
    let data = std::fs::read(source)?;
    let rig = Rig::read(&data)?;
    let def = rig.definition();
    println!(
        "DNA 2.{} {} levels={} raw={} gui={} joints={} correctives={} pose_outputs={} maps={}",
        def.version,
        def.database,
        def.levels,
        def.raw.len(),
        def.gui.len(),
        def.joints.len(),
        rig.corrective_count(),
        rig.pose_control_count(),
        def.maps.len()
    );
    let neutral = rig.neutral();
    let mut instance = rig.instance();
    ensure!(
        instance.evaluate(def.levels, &neutral).is_err(),
        "accepted missing level"
    );
    ensure!(
        instance.evaluate(0, &neutral[1..]).is_err(),
        "accepted incomplete pose"
    );
    let mut invalid = neutral.clone();
    invalid[0] = f32::NAN;
    ensure!(instance.evaluate(0, &invalid).is_err(), "accepted NaN");
    if let Some(i) = def.raw.iter().position(|s| s.ends_with(".qw")) {
        let mut invalid = neutral.clone();
        invalid[i] = 0.;
        ensure!(
            instance.evaluate(0, &invalid).is_err(),
            "accepted zero driver"
        );
    }
    for level in 0..def.levels {
        let m = Model::read(&data, level)?;
        check_surfaces(&m, &neutral)?;
    }
    if let Some(path) = reference {
        compare(&rig, Path::new(&path))?;
    }
    Ok(())
}

fn check_surfaces(m: &Model, neutral: &[f32]) -> Result<()> {
    let mut skin = m.skin();
    let mut s = Surface::default();
    ensure!(skin.deform(0, &mut s).is_err(), "missing initial pose");
    skin.pose(neutral)?;
    let mut max_mm = 0f32;
    let mut count = 0;
    for (i, mesh) in m.meshes().iter().enumerate() {
        skin.deform(i, &mut s)?;
        count += s.positions.len();
        ensure!(
            s.positions.len() == mesh.positions.len() && s.normals.len() == mesh.corners.len(),
            "surface count mismatch"
        );
        ensure!(
            s.normals.iter().all(|n| n.is_normalized()),
            "bad posed normal"
        );
        for (posed, rest) in s.positions.iter().zip(&mesh.positions) {
            max_mm = max_mm.max(posed.distance(*rest) * 10.);
        }
    }
    ensure!(max_mm < 0.01, "neutral pose moved a vertex {max_mm} mm");
    ensure!(
        skin.pose(&[]).is_err()
            && skin.animated_maps().is_none()
            && skin.deform(0, &mut s).is_err(),
        "stale pose after error"
    );
    println!(
        "lod={} meshes={} vertices={count} neutral_max_mm={max_mm:.7}",
        m.level(),
        m.meshes().len()
    );
    Ok(())
}

fn read_word(r: &mut impl Read) -> Result<usize> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b) as usize)
}

#[derive(Default)]
struct Errors {
    // Centimetres, degrees, scale, shape weights, material controls.
    peak: [f32; 5],
    bad: usize,
    elapsed: Duration,
}

impl Errors {
    fn check(&mut self, result: &Output<'_>, reference: &[f32], degree_factor: f32) -> Result<()> {
        let nj = result.joints.len();
        let ns = result.shapes.len();
        ensure!(
            reference.len() == nj + ns + result.maps.len(),
            "incorrect reference stride"
        );
        for (i, (&actual, &target)) in result
            .joints
            .iter()
            .chain(result.shapes)
            .chain(result.maps)
            .zip(reference)
            .enumerate()
        {
            let index = if i < nj {
                i % 9 / 3
            } else if i < nj + ns {
                3
            } else {
                4
            };
            let error = (actual - target).abs() * if index == 1 { degree_factor } else { 1. };
            ensure!(error.is_finite(), "non-finite sample");
            self.peak[index] = self.peak[index].max(error);
            if error > [2e-5, 2e-4, 2e-5, 2e-5, 2e-5][index] {
                if self.bad == 0 {
                    eprintln!("first difference at output {i}, got {actual}, reference {target}");
                }
                self.bad += 1;
            }
        }
        Ok(())
    }
}

fn compare(rig: &Rig, file: &Path) -> Result<()> {
    let d = rig.definition();
    let mut input = BufReader::new(File::open(file)?);
    let mut magic = [0u8; 4];
    input.read_exact(&mut magic)?;
    ensure!(&magic == b"DVR1", "wrong reference format");
    let counts = [
        d.levels,
        d.raw.len(),
        d.gui.len(),
        d.joints.len() * 9,
        d.shapes.len(),
        d.maps.len(),
    ];
    for expected in counts {
        ensure!(
            read_word(&mut input)? == expected,
            "reference belongs to a different rig"
        );
    }
    let nr = read_word(&mut input)?;
    let ng = read_word(&mut input)?;
    let rotations = d.raw.iter().filter(|s| s.ends_with(".qx")).count();
    ensure!(
        nr == 128 + d.raw.len() + 2 * rotations
            && ng
                == if d.gui.is_empty() {
                    0
                } else {
                    2 * d.gui.len() + 64
                },
        "incomplete reference set"
    );
    let width = d.joints.len() * 9 + d.shapes.len() + d.maps.len();
    let degree_factor = if d.degrees { 1. } else { 1f32.to_degrees() };
    let mut work = rig.instance();
    let mut error = Errors::default();
    let mut floats = Vec::new();
    let mut bytes = Vec::new();
    let mut saved = Vec::new();
    let neutral = rig.neutral();
    for lod in 0..d.levels {
        for row in 0..nr + ng {
            let gui = row >= nr;
            let n = if gui { d.gui.len() } else { d.raw.len() };
            bytes.resize((width + n) * 4, 0);
            input.read_exact(&mut bytes)?;
            floats.clear();
            floats.extend(
                bytes
                    .chunks_exact(4)
                    .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]])),
            );
            let (sample, expected) = floats.split_at(n);
            let start = Instant::now();
            let actual = if gui {
                work.from_gui(lod, sample)?
            } else {
                work.evaluate(lod, sample)?
            };
            error.elapsed += start.elapsed();
            error.check(&actual, expected, degree_factor)?;
            if row % 13 == 0 {
                saved.clear();
                saved.extend_from_slice(actual.joints);
                saved.extend_from_slice(actual.shapes);
                saved.extend_from_slice(actual.maps);
                work.evaluate((lod + 1) % d.levels, &neutral)?;
                let replay = if gui {
                    work.from_gui(lod, sample)?
                } else {
                    work.evaluate(lod, sample)?
                };
                ensure!(
                    replay
                        .joints
                        .iter()
                        .chain(replay.shapes)
                        .chain(replay.maps)
                        .eq(&saved),
                    "stale state on replay at LOD {lod} row {row}"
                );
            }
        }
    }
    ensure!(input.read(&mut magic)? == 0, "trailing reference data");
    let total = (nr + ng) * d.levels;
    println!(
        "reference={total} raw={} gui={} mean_us={:.2} max_error_cm_deg_scale_shape_map={:?} violations={}",
        nr * d.levels,
        ng * d.levels,
        error.elapsed.as_secs_f64() * 1e6 / total as f64,
        error.peak,
        error.bad
    );
    ensure!(error.bad == 0, "rig outputs diverged");
    Ok(())
}
