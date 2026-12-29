// SPDX-License-Identifier: Apache-2.0
//! Draw the same native controller history either live or against one or
//! two saved solves. A comparison exchanges bone rows only. The actor,
//! transforms, time, camera, clip phases and face controls must agree.
use super::super::{Library, Session, Subject};
use anyhow::{Context, Result, ensure};
use eo_agents::{GpuAgent, HeroFrameOutput};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

type Output = (GpuAgent, HeroFrameOutput, Value);

#[derive(Deserialize)]
struct Sample {
    tick: u32,
    segment: String,
    speed_m_s: f64,
    heading_deg: f64,
    rot_xyzw: [f32; 4],
    pos_scale: [f32; 4],
    pose_rows_sha256: String,
    skin_rows: Vec<[f32; 4]>,
    motion: Value,
}

#[derive(Deserialize)]
struct Reference {
    subject: String,
    model: u32,
    manifest: String,
    fit: String,
    hz: u32,
    performance: Value,
    sources: Value,
    frames: Vec<Sample>,
}

fn load(path: &Path, live: &[Output]) -> Result<Vec<Output>> {
    let saved: Reference = serde_json::from_slice(&std::fs::read(path)?)?;
    let first = &live.first().context("missing live samples")?.2;
    let canonical: Value = serde_json::from_slice(&serde_json::to_vec(first)?)?;
    ensure!(
        first["subject"] == saved.subject
            && first["model"] == saved.model
            && first["manifest"] == saved.manifest
            && first["fit"] == saved.fit
            && saved.hz == 60
            && saved.performance == canonical["performance"]
            && saved.sources == canonical["sources"]
            && saved.frames.len() == 541,
        "transition reference differs in actor, performance or source"
    );
    let mut result = Vec::with_capacity(live.len());
    for (actor, current, proof) in live {
        let tick = proof["tick"].as_u64().context("missing tick")? as usize;
        let sample = saved.frames.get(tick).context("missing reference sample")?;
        let inst = &current.instances[0];
        let canonical: Value = serde_json::from_slice(&serde_json::to_vec(proof)?)?;
        ensure!(
            sample.tick as usize == tick
                && canonical["segment"] == sample.segment
                && canonical["speed_m_s"] == sample.speed_m_s
                && canonical["heading_deg"] == sample.heading_deg
                && sample.pos_scale == inst.pos_scale
                && sample.rot_xyzw == inst.rot,
            "transition instance or path differs at {tick}"
        );
        // The accumulated f64 phase differs by one rounding step across
        // build profiles. Compare its source too: the exact f32 clip
        // phase and walk animation that addressed the packed palette.
        let recorded = sample.motion["phase"].as_f64().context("missing phase")?;
        let phase = proof["phase"].as_f64().context("missing live phase")?;
        ensure!(
            (recorded - phase).abs() <= f64::EPSILON,
            "transition phase differs at {tick}"
        );
        for key in [
            "controller",
            "sample_tick",
            "clip",
            "clip_phase",
            "walk_anim",
            "walk_weight",
            "weight_source",
            "stepping_turn",
            "yaw_rate_rad_s",
            "shown_speed_m_s",
            "roll_rad",
            "pitch_rad",
        ] {
            ensure!(
                sample.motion.get(key) == canonical.get(key),
                "transition motion differs at {tick} in {key}"
            );
        }
        ensure!(
            sample.skin_rows.len() == current.live_bones.len()
                && sample.skin_rows.iter().flatten().all(|v| v.is_finite())
                && eo_assets::glb::sha256_hex(bytemuck::cast_slice(&sample.skin_rows))
                    == sample.pose_rows_sha256,
            "invalid transition palette at {tick}"
        );
        let mut frame = current.clone();
        frame.live_bones.clone_from(&sample.skin_rows);
        let mut out = proof.clone();
        out["pose_rows_sha256"] = json!(sample.pose_rows_sha256);
        result.push((*actor, frame, out));
    }
    Ok(result)
}

pub fn prepare(spec: &Session, person: &Subject, lib: &Library) -> Result<Vec<Output>> {
    let live = super::transitions::film(spec, person, lib)?;
    if spec.studio_recordings.is_empty() {
        return Ok(live);
    }
    let mut output = Vec::new();
    for path in &spec.studio_recordings {
        output.extend(load(path, &live)?);
    }
    Ok(output)
}
