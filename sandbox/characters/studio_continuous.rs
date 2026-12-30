// SPDX-License-Identifier: Apache-2.0
//! Stream a continuous level walk on the ordinary fitted controller clock.
//! Keep a single history for both legs and all upper-body channels, including
//! source changes. The independently evaluated anchor guards the shared path.

use super::super::{
    GpuAgent, HeroFrameOutput, Library, Session, StudioSample, camera, evaluate_history,
    face_frame, perform,
};
use super::{lod, trace, transitions};
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde_json::{Value, json};
use std::{
    ffi::OsString,
    fs,
    io::{BufWriter, Stdout, Write},
};

pub(crate) struct Recorder<'a> {
    pub(crate) count: u32,
    written: u32,
    model: u32,
    anchor: StudioSample,
    lib: &'a Library,
    spec: &'a Session,
    geometry: Value,
    writer: BufWriter<Stdout>,
}

fn clean_take(take: &Value) -> bool {
    // No replay, alternate route, upper-body overrides or per-joint edits.
    take == &json!({"grade":0, "step":0, "clip":null,
        "hips":[0,0],"knees":[0,0],"elbows":[0,0],"biomechanics":true})
}

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let file = args
        .next()
        .context("expected a single fitted studio card")?;
    let count: u32 = args
        .next()
        .and_then(|n| n.to_str()?.parse().ok())
        .context("expected sample count")?;
    ensure!(
        args.next().is_none() && (2..=3601).contains(&count),
        "expected 2 to 3601 samples"
    );
    let bytes = fs::read(file)?;
    let spec: Session = serde_json::from_slice(&bytes)?;
    spec.validate()?;
    ensure!(
        spec.studio
            && spec.studio_poses_only
            && spec.subjects.len() == 1
            && spec.shots.len() == 1
            && spec.people_motions
            && spec.hero_locomotion != spec.live_motion
            && !spec.studio_activities
            && spec.studio_group.is_none()
            && !spec.studio_transitions
            && !spec.studio_floor
            && spec.studio_recordings.is_empty()
            && !spec.opaque_check
            && !spec.surface_only,
        "one fitted controller only"
    );
    let template = &spec.shots[0];
    let meta: Value = serde_json::from_slice(&bytes)?;
    ensure!(
        template.full
            && template.tick == 900.min((count - 1) / 2)
            && template.heading_deg == 0.
            && template.speech.is_none()
            && template.speech_path.is_none()
            && !template.follow_eyes
            && template.response_probes.is_empty()
            && template.diagnostic_weights.is_none()
            && template.partner.is_none()
            && (0.65..=1.65).contains(&template.speed)
            && clean_take(&meta["shots"][0]["take"]),
        "use an unedited straight walk with the anchor at half duration or tick 900"
    );
    eo_agents::npc_live_motion::set_enabled(spec.live_motion);
    let person = &spec.subjects[0];
    let performance = person.performance;
    let lib = person.library(&spec)?;
    let cast = lib.meta.metahuman_actor.as_ref().context("missing fit")?;
    let model = *cast.models.first().context("missing actor")?;
    let mut sink = Recorder {
        count,
        written: 0,
        model,
        lib: &lib,
        spec: &spec,
        geometry: lod::skin_geometry(&lib, model)?,
        anchor: perform(&lib, template, model, performance)?,
        writer: BufWriter::new(std::io::stdout()),
    };
    let frames = evaluate_history(&lib, &spec.shots, model, performance, Some(&mut sink))?;
    ensure!(
        frames.is_empty() && sink.written == count,
        "incomplete walk audit"
    );
    sink.writer.flush()?;
    Ok(())
}

impl Recorder<'_> {
    pub(crate) fn record(
        &mut self,
        sample: u32,
        agent: &GpuAgent,
        frame: &mut HeroFrameOutput,
        proof: &Value,
        phase: f64,
    ) -> Result<()> {
        let person = &self.spec.subjects[0];
        let shot = &self.spec.shots[0];
        let warmup = 60 + person.performance.start_tick;
        let tick = sample.checked_sub(warmup).context("sample before warmup")?;
        ensure!(
            tick == self.written
                && tick < self.count
                && frame.instances.len() == 1
                && frame.live_bones.len() == 3 * eo_agents::HERO_MAX_JOINTS,
            "missing fitted pose"
        );
        let palette = eo_assets::glb::sha256_hex(bytemuck::cast_slice(&frame.live_bones));
        if tick == shot.tick {
            let (mid, expected, original) = &self.anchor;
            ensure!(
                frame.live_bones == expected.live_bones
                    && mid.pos == agent.pos
                    && frame.instances[0].rot == expected.instances[0].rot
                    && frame.instances[0].pos_scale == expected.instances[0].pos_scale
                    && original["pose_rows_sha256"] == palette
                    && proof["matched"] == original["matched"]
                    && proof["gait"] == original["gait"],
                "walk differs from ordinary pose at anchor"
            );
        }
        // Only the disposable measurement copy leaves world space. Keep
        // the unmodified position for the interval and pivot audits.
        let origin = Vec3::from_slice(&frame.instances[0].pos_scale).to_array();
        frame.instances[0].pos_scale[..3].fill(0.);
        let cast = self
            .lib
            .meta
            .metahuman_actor
            .as_ref()
            .context("missing fit")?;
        let bind = cast.actor_bind(self.model).context("missing fitted bind")?;
        let (eyes, _) = face_frame(bind, frame)?;
        let cam = camera(
            self.lib,
            self.model,
            shot,
            self.spec.width as f32 / self.spec.height as f32,
            eyes,
        )?;
        let soles = lod::measure(self.lib, self.model, bind, frame, None, 0.)?;
        let inst = &frame.instances[0];
        let out = json!({
            "tick":tick,"hz":60,"name":format!("frame-{tick:04}"),"subject":person.name,
            "model":self.model,"fit":cast.fit_sha256,"manifest":cast.manifest_sha256,
            "speed_m_s":shot.speed,"heading_deg":0.,
            "instance_xyzw":inst.rot,"pos_scale":inst.pos_scale,"track_origin_m":origin,
            "studio_floor":false,"replayed_palette":false,
            "local_xyzw":transitions::Pose::read(bind,frame)?.relative.map(|q|q.to_array()).to_vec(),
            "joints":trace(bind,frame,&cam,None,0.),"tread_lods":soles,
            "sample":sample,"pose":palette,"controller":proof["controller"],
            "gait":proof["gait"],"matched":proof["matched"],"source":proof["second"],
            "phase":phase,"walk_transfer":proof["walk_transfer"],"recovery":proof["recovery"],
            "midpoint":tick==shot.tick,"skin_geometry":self.geometry,
        });
        serde_json::to_writer(&mut self.writer, &out)?;
        self.writer.write_all(b"\n")?;
        self.written += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_any_edited_or_replayed_take() {
        let good = json!({"grade":0,"step":0,"clip":null,"hips":[0,0],"knees":[0,0],
            "elbows":[0,0],"biomechanics":true});
        assert!(clean_take(&good));
        for (k, v) in [
            ("grade", json!(0.01)),
            ("elbows", json!([0, 5])),
            ("level", json!("right")),
            ("clip", json!([0, 1])),
            ("biomechanics", json!(false)),
            ("reference_pose", json!("old")),
        ] {
            let mut item = good.clone();
            item[k] = v;
            assert!(!clean_take(&item));
        }
    }
}
