// SPDX-License-Identifier: Apache-2.0
//! One shared fitted gait history for CPU export and native filming. Positions, joint centres
//! and tread samples are already in world metres. Never add travel to them.
use super::super::{Library, Session, Subject, baked_source};
use anyhow::{Context, Result, ensure};
use eo_agents::{
    GpuAgent, HeroFrameOutput,
    feed::player_body_loco,
    locomotion::LocomotionState,
    npc_live_motion::{BiomechAudit, NpcPoseTelemetry, audit_pose_frames},
    pose_pool::{JOINT_PARENT, LIVE_POSE_JOINTS, LiveHeroRequest, LivePosePool},
    skeleton::JOINTS,
};
use glam::{Mat3, Quat, Vec3};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    f64::consts::FRAC_PI_2,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

const HZ: u32 = 60;
const END: u32 = 9 * HZ;
const DT: f64 = 1. / HZ as f64;
const PACE: f64 = 1.30;
const CURVATURE_RATE: f64 = 1.2; // rad/s

struct Input {
    segment: &'static str,
    feet: [f64; 3],
    speed: f64,
    yaw: f64,
}

// Smooth speed ramp and its exact integral. The controller reads both
// instantaneous speed and distance travelled since the previous sample.
pub(super) fn ramp(t: f64, duration: f64) -> (f64, f64) {
    let u = (t / duration).clamp(0., 1.);
    let area = duration * u.powi(3) * (1. - 0.5 * u) + (t - duration).max(0.);
    (u * u * (3. - 2. * u), area)
}

fn path(tick: u32) -> Input {
    let segment = match tick {
        0..=45 => "start",
        46..=120 => "walk",
        121..=180 => "decelerate",
        181..=240 => "stop",
        241..=300 => "standing_turn",
        301..=360 => "settle",
        361..=405 => "restart",
        406..=450 => "resumed_walk",
        451..=510 => "curve",
        _ => "exit",
    };
    let t = f64::from(tick) * DT;
    let (start, approach) = ramp(t.min(3.), 0.75);
    let (brake, slowdown) = ramp(t.min(3.) - 2., 1.);
    let (pivot, _) = ramp(t - 4., 1.);
    let (restart, depart) = ramp(t.min(7.5) - 6., 0.75);
    // From +Z, step left through 90 degrees, resume toward +X, then
    // follow a right-hand circular arc and leave along its tangent.
    let angle = CURVATURE_RATE * (t - 7.5).clamp(0., 1.);
    let radius = PACE / CURVATURE_RATE;
    let exit = PACE * (t - 8.5).max(0.);
    let (s, c) = angle.sin_cos();
    Input {
        segment,
        feet: [
            PACE * depart + radius * s + exit * c,
            0.,
            PACE * (approach - slowdown) + radius * (1. - c) + exit * s,
        ],
        speed: PACE * (start - brake + restart),
        yaw: FRAC_PI_2 * pivot - angle,
    }
}

pub(super) struct Pose {
    world: [Vec3; LIVE_POSE_JOINTS],
    pub(super) relative: [Quat; LIVE_POSE_JOINTS],
}

impl Pose {
    // BipPose::write_skin_rows stores absolute bind-to-pose rotations.
    // Undo the parent's rotation as in npc_live_motion::pose_to_local_quats.
    // Exclude instance yaw and bank from angular speeds, including at the root.
    pub(super) fn read(bind: &[[f32; 3]], frame: &HeroFrameOutput) -> Result<Self> {
        let inst = frame.instances.first().context("missing fitted instance")?;
        ensure!(
            frame.instances.len() == 1
                && inst.rig_info[0] == 0
                && inst.rig_info[1] as usize == JOINTS.len()
                && frame.live_bones.len() == 3 * eo_agents::HERO_MAX_JOINTS
                && frame.live_bones.iter().flatten().all(|x| x.is_finite()),
            "invalid fitted pose palette"
        );
        let origin = Vec3::from_slice(&inst.pos_scale);
        let rot = Quat::from_array(inst.rot);
        let world = std::array::from_fn(|j| {
            origin + rot * (super::local(bind, frame, j) * inst.pos_scale[3])
        });
        let absolute: [Quat; LIVE_POSE_JOINTS] = std::array::from_fn(|j| {
            let rows = &frame.live_bones[3 * j..];
            let matrix = Mat3::from_cols(
                Vec3::from_slice(&rows[0]),
                Vec3::from_slice(&rows[1]),
                Vec3::from_slice(&rows[2]),
            )
            .transpose();
            Quat::from_mat3(&matrix).normalize()
        });
        let relative = std::array::from_fn(|j| {
            JOINT_PARENT[j].map_or(absolute[j], |p| {
                (absolute[p].inverse() * absolute[j]).normalize()
            })
        });
        ensure!(
            world.iter().all(|p| p.is_finite()) && relative.iter().all(|q| q.is_finite()),
            "invalid joint transform"
        );
        Ok(Self { world, relative })
    }
}

#[derive(Serialize)]
struct Sample {
    tick: u32,
    segment: &'static str,
    speed_m_s: f64,
    heading_deg: f64,
    pos_scale: [f32; 4],
    rot_xyzw: [f32; 4],
    tread: Value,
    telemetry: NpcPoseTelemetry,
    pose_rows_sha256: String,
    skin_rows: Vec<[f32; 4]>,
    joint_world_m: Vec<[f32; 3]>,
    joint_speed_m_s: Vec<f32>,
    joint_deg_s: Vec<f32>,
    motion: Value,
}

#[derive(Serialize)]
struct Recording<'a> {
    subject: &'a str,
    model: u32,
    manifest: &'a str,
    fit: &'a str,
    hz: u32,
    performance: Value,
    sources: Value,
    joint_names: Vec<&'static str>,
    joint_parents: &'a [Option<usize>],
    frames: Vec<Sample>,
    audit: BiomechAudit,
}

fn performance(person: &Subject) -> Value {
    let perf = person.performance;
    let warmup = HZ + perf.start_tick;
    json!({
        "citizen_key": perf.citizen_key.to_string(), "start_tick":perf.start_tick,
        "initial_stride_phase":perf.stride_phase, "warmup_ticks":warmup,
    })
}

struct Step<'a> {
    tick: u32,
    input: Input,
    agent: GpuAgent,
    frame: HeroFrameOutput,
    pose: &'a Pose,
    prev: &'a Pose,
    telemetry: NpcPoseTelemetry,
    motion: Value,
    sources: &'a Value,
}

// Advance every 60 Hz sample, including warmup and skipped camera ticks.
// The shot's bearing never sets gait yaw. No pose is loaded from disk.
fn rollout(
    spec: &Session,
    person: &Subject,
    lib: &Library,
    end: u32,
    mut visit: impl FnMut(Step<'_>) -> Result<()>,
) -> Result<Value> {
    ensure!(
        spec.studio
            && spec.studio_transitions
            && spec.people_motions
            && spec.live_motion
            && !spec.hero_locomotion,
        "transitions require a live studio with packed people motions"
    );
    let shot = spec.shots.first().context("missing studio camera")?;
    let ev100 = match (6.0..18.0).contains(&shot.hour) {
        false => 3.,
        true if shot.overcast || shot.under_awning => 10.,
        true => 14.,
    };

    let cast = lib.meta.metahuman_actor.as_ref().context("missing cast")?;
    let model = *cast.models.first().context("empty cast")?;
    let bind = cast.actor_bind(model).context("missing measured bind")?;
    ensure!(bind.len() >= JOINTS.len(), "incomplete fitted skeleton");
    let perf = person.performance;
    let warmup = HZ + perf.start_tick;
    let mut gait = LocomotionState::default();
    gait.seed_phase(perf.stride_phase);
    let mut pool = LivePosePool::new(1);
    let mut previous = None;
    let mut sources = Value::Null;
    for sample_tick in 0..=warmup + end {
        let tick = sample_tick.saturating_sub(warmup);
        let input = path(tick);
        let t = f64::from(sample_tick) / f64::from(HZ);
        let mut agent = player_body_loco(
            lib,
            &mut gait,
            input.feet,
            input.yaw,
            input.speed,
            false,
            false,
            t,
            DT,
        )
        .context("missing fitted locomotion")?;
        agent.flags = 0;
        agent.model = model;
        agent.scale = lib.meta.model_scale(model) as f32;
        let request = LiveHeroRequest {
            citizen_key: perf.citizen_key,
            agent_index: 0,
            agent: &agent,
            rich: None,
            region_origin: [0.; 2],
            dist_to_cam: shot.distance_m,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            emit_strands: true,
            pose_override: None,
        };
        let (frame, _) = pool.evaluate(lib, &[request], t, |_, _| 0.);
        // Keep the last idle sample so tick zero also has a measured speed.
        if sample_tick + 1 < warmup {
            continue;
        }
        let pose = Pose::read(bind, &frame)?;
        let Some(prev) = previous.replace(pose) else {
            continue;
        };
        let pose = previous.as_ref().unwrap();
        let tel = pool
            .last_live_motion_telemetry(perf.citizen_key)
            .context("missing live pose telemetry")?;
        ensure!(
            tel.dt_s > 0. && tel.dt_s.is_finite(),
            "invalid simulation step"
        );
        // Controller input. The pose pool attenuates this request
        // during a slow approach and overrides the swing on a pivot.
        let weight = agent.steer - 1.;
        ensure!((0. ..=1.).contains(&weight), "missing packed walk blend");
        if tick == 0 {
            // No clip overrides in this path. Resolve the fixed pair once.
            sources = json!({
                "first": baked_source(lib, agent.clip as usize, agent.clip_phase)?,
                "second": baked_source(lib, 0, agent.anim)?,
            });
        }
        let motion = json!({
            "controller": "player_body_loco", "sample_tick":sample_tick,
            "clip":agent.clip, "clip_phase":agent.clip_phase, "walk_anim":agent.anim,
            "walk_weight":weight, "weight_source":"controller",
            "phase":gait.phase, "stepping_turn":gait.stepping_turn,
            "yaw_rate_rad_s":gait.yaw_rate, "shown_speed_m_s":gait.shown_speed,
            "roll_rad":gait.roll_z, "pitch_rad":gait.pitch_x,
        });
        visit(Step {
            tick,
            input,
            agent,
            frame,
            pose,
            prev: &prev,
            telemetry: tel,
            motion,
            sources: &sources,
        })?;
    }
    Ok(sources)
}

/// Generate complete hero payloads in shot order. Only requested samples are
/// retained, so sparse review takes still use one continuous solver history.
pub fn film(
    spec: &Session,
    person: &Subject,
    lib: &Library,
) -> Result<Vec<(GpuAgent, HeroFrameOutput, Value)>> {
    let end = spec.shots.last().context("missing transition shots")?.tick;
    ensure!(
        !spec.studio_poses_only
            && end <= END
            && spec
                .shots
                .windows(2)
                .all(|pair| pair[0].tick < pair[1].tick),
        "transition film requires increasing shot ticks in 0..=540"
    );
    let cast = lib.meta.metahuman_actor.as_ref().context("missing cast")?;
    let fit = cast.fit_sha256.as_deref().context("missing fit digest")?;
    let performance = performance(person);
    let mut frames = Vec::with_capacity(spec.shots.len());
    rollout(spec, person, lib, end, |step| {
        if step.tick != spec.shots[frames.len()].tick {
            return Ok(());
        }
        let inst = &step.frame.instances[0];
        let mut proof = step.motion;
        proof["subject"] = json!(person.name);
        proof["model"] = json!(step.agent.model);
        proof["manifest"] = json!(cast.manifest_sha256);
        proof["fit"] = json!(fit);
        proof["hz"] = json!(HZ);
        proof["performance"] = performance.clone();
        proof["sources"] = step.sources.clone();
        proof["tick"] = json!(step.tick);
        proof["segment"] = json!(step.input.segment);
        proof["speed_m_s"] = json!(step.input.speed);
        proof["heading_deg"] = json!(step.input.yaw.to_degrees());
        proof["pos_scale"] = json!(inst.pos_scale);
        proof["rot_xyzw"] = json!(inst.rot);
        proof["pose_rows_sha256"] = json!(eo_assets::glb::sha256_hex(bytemuck::cast_slice(
            &step.frame.live_bones
        )));
        frames.push((step.agent, step.frame, proof));
        Ok(())
    })?;
    ensure!(frames.len() == spec.shots.len(), "missing transition shots");
    Ok(frames)
}

pub(super) fn export(spec: &Session, out: &Path) -> Result<()> {
    ensure!(
        spec.studio_poses_only,
        "transition export requires CPU pose mode"
    );
    for person in &spec.subjects {
        let lib = person.library(spec)?;
        let cast = lib.meta.metahuman_actor.as_ref().context("missing cast")?;
        let model = *cast.models.first().context("empty cast")?;
        let bind = cast.actor_bind(model).context("missing measured bind")?;
        ensure!(bind.len() >= JOINTS.len(), "incomplete fitted skeleton");
        let mut frames = Vec::with_capacity(END as usize + 1);
        let mut telemetry = Vec::with_capacity(frames.capacity());

        let sources = rollout(spec, person, &lib, END, |step| {
            let Step {
                tick,
                input,
                frame,
                pose,
                prev,
                telemetry: tel,
                motion,
                ..
            } = step;
            let inst = &frame.instances[0];
            let tread = super::lod::measure(&lib, model, bind, &frame, None, 0.)?;
            telemetry.push(tel);
            frames.push(Sample {
                tick,
                segment: input.segment,
                speed_m_s: input.speed,
                heading_deg: input.yaw.to_degrees(),
                pos_scale: inst.pos_scale,
                rot_xyzw: inst.rot,
                tread,
                telemetry: tel,
                pose_rows_sha256: eo_assets::glb::sha256_hex(bytemuck::cast_slice(
                    &frame.live_bones,
                )),
                skin_rows: frame.live_bones,
                joint_world_m: pose.world.iter().map(|p| p.to_array()).collect(),
                joint_speed_m_s: (0..JOINTS.len())
                    .map(|j| prev.world[j].distance(pose.world[j]) / tel.dt_s)
                    .collect(),
                joint_deg_s: (0..JOINTS.len())
                    .map(|j| {
                        prev.relative[j]
                            .angle_between(pose.relative[j])
                            .to_degrees()
                            / tel.dt_s
                    })
                    .collect(),
                motion,
            });
            Ok(())
        })?;
        let recording = Recording {
            subject: &person.name,
            model,
            manifest: &cast.manifest_sha256,
            fit: cast.fit_sha256.as_deref().context("missing fit digest")?,
            hz: HZ,
            performance: performance(person),
            sources,
            joint_names: JOINTS.iter().map(|&(_, name)| name).collect(),
            joint_parents: &JOINT_PARENT,
            frames,
            audit: audit_pose_frames(&telemetry),
        };
        let dir = out.join(&person.name);
        fs::create_dir_all(&dir)?;
        let mut file = BufWriter::new(File::create_new(dir.join("transitions.json"))?);
        serde_json::to_writer(&mut file, &recording)?;
        file.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_keeps_the_mark_and_the_bend_follows_the_restart() {
        let stopped = path(180).feet;
        for k in 180..=360 {
            assert_eq!(path(k).speed, 0.);
            assert_eq!(path(k).feet, stopped);
        }
        assert_eq!(path(240).yaw, 0.);
        assert_eq!(path(300).yaw, FRAC_PI_2);
        let (a, b) = (path(450), path(510));
        let r = PACE / CURVATURE_RATE;
        assert!((b.feet[0] - a.feet[0] - r * CURVATURE_RATE.sin()).abs() < 1e-10);
        assert!((b.feet[2] - a.feet[2] - r * (1. - CURVATURE_RATE.cos())).abs() < 1e-10);
        for tick in 1..=END {
            let (p, q) = (path(tick - 1), path(tick));
            let dx = q.feet[0] - p.feet[0];
            let dz = q.feet[2] - p.feet[2];
            assert!(dx.hypot(dz) <= PACE * DT + 1e-10);
            assert!((q.yaw - p.yaw).abs() < 0.04);
        }
    }
}
