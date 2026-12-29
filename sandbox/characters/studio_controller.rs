// SPDX-License-Identifier: Apache-2.0
//! Standalone CPU fixture. Pass one of these argument lists to the executable.
//!   turn SUBJECT GROUP.jsonl FRESH_OUTPUT_DIRECTORY CITIZEN_KEY STRIDE_PHASE
//!   wrap SUBJECT GOALS.json FRESH_OUTPUT_DIRECTORY CITIZEN_KEY STRIDE_PHASE START_TICK
//! SUBJECT contains actor/ and fit/. Only the turn uses recorded routing.
//! Both tests run live locomotion on a plane, without city collision or a renderer.
use anyhow::{Context, Result, ensure};
use eo_agents::{
    HERO_MAX_JOINTS, HeroFrameOutput, M_ROLE_CLOTH, PortraitHair,
    feed::player_body_loco,
    library::Library,
    locomotion::LocomotionState,
    motion::{self, Manifest},
    npc_live_motion,
    pose_pool::{J_L_CALF, J_L_FOOT, J_R_FOOT, JOINT_PARENT, LiveHeroRequest, LivePosePool},
    skeleton::JOINTS,
    vertex_role,
};
use eo_assets::glb::sha256_hex;
use glam::{Quat, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy)]
struct Timing {
    citizen_key: u64,
    stride_phase: f64,
    warmup: u32,
}

const HZ: f64 = 60.;
const DT: f64 = 1. / HZ;
const PACE: f64 = 1.30;
const LAST: u32 = 1800;
const CONTACT_M: f64 = 1e-5;

// Whitelist routing inputs. Recorded palettes, instance transforms, blends and
// tread results are never inputs to the motion solve or copied into its output.
#[derive(Deserialize, Serialize)]
struct Goal {
    trial: String,
    tick: u32,
    id: u64,
    actor_slot: u32,
    manifest: String,
    fit: String,
    fixture: String,
    verified_street: bool,
    world_m: [f64; 3],
    origin_xz: [f64; 2],
    yaw: f64,
    speed: f64,
    status: String,
    goal: u32,
    gait: f64,
}

struct Actor<'a> {
    lib: &'a Library,
    model: u32,
    bind: &'a [[f32; 3]],
    shoes: Vec<(u32, usize, usize)>,
    manifest: &'a str,
    fit: String,
    index: &'a str,
}

fn subject<'a>(lib: &'a Library, fit_dir: &Path, group: bool) -> Result<Actor<'a>> {
    let cast = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("missing fitted actor")?;
    cast.validate_knee_vertices(lib)?;
    let model = *cast.models.first().context("missing first model")?;
    ensure!(cast.target_index(0) == Some(0), "first model must use slot one");
    let bind = cast.actor_bind(model).context("missing measured bind")?;
    let rig = cast.knee_rig(model).context("missing registered knee rig")?;
    ensure!(
        bind.len() == 55 && rig.weights().iter().flatten().count() == 2708,
        "unexpected rig"
    );
    let index = cast.fit_sha256.as_deref().context("missing fit digest")?;
    let fit = if group {
        let bytes = fs::read(fit_dir.join("fit.json"))?;
        let meta: Value = serde_json::from_slice(&bytes)?;
        ensure!(
            sha256_hex(&bytes) == index && meta["targets"][0]["hair"] == "lob",
            "wrong group slot"
        );
        let hash = sha256_hex(&fs::read(fit_dir.join("1/fit.json"))?);
        ensure!(meta["targets"][0]["fit_sha256"] == hash, "slot one fit changed");
        hash
    } else {
        ensure!(cast.models.len() == 1, "wrap requires an individual fit");
        index.to_owned()
    };
    let mesh = &lib.meshes[lib.models[model as usize].meshes[0] as usize];
    let indices = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
    let mut seen = BTreeSet::new();
    let mut shoes = Vec::new();
    for &id in indices {
        let i = mesh.base_vertex as usize + id as usize;
        let v = &lib.vertices[i];
        if vertex_role(v.tag) == M_ROLE_CLOTH && v.pos[1] < bind[J_L_CALF][1] && seen.insert(id) {
            shoes.push((id, i, usize::from(v.pos[0] < 0.)));
        }
    }
    ensure!(
        shoes.len() == 1472,
        "unexpected LOD0 shoe population {}",
        shoes.len()
    );
    Ok(Actor {
        lib,
        model,
        bind,
        shoes,
        manifest: &cast.manifest_sha256,
        fit,
        index,
    })
}

fn transformed(rows: &[[f32; 4]], joint: usize, p: Vec4) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|k| Vec4::from(rows[3 * joint + k]).dot(p)))
}

impl Actor<'_> {
    fn measure(&self, frame: &HeroFrameOutput, floor: f64) -> Result<Value> {
        let [inst] = frame.instances.as_slice() else {
            anyhow::bail!("expected one live actor")
        };
        let rows = &frame.live_bones;
        ensure!(
            inst.rig_info[0] == 0
                && inst.rig_info[1] == 55
                && rows.len() == 3 * HERO_MAX_JOINTS
                && rows.len() == 384
                && rows.iter().flatten().all(|x| x.is_finite()),
            "invalid fitted palette"
        );
        let rig = self
            .lib
            .meta
            .metahuman_actor
            .as_ref()
            .unwrap()
            .knee_rig(self.model)
            .unwrap();
        ensure!(rig.evaluate(rows)? == rows[165..189], "incorrect live knee rows");
        let root = Vec3::from_slice(&inst.pos_scale);
        let rot = Quat::from_array(inst.rot);
        let scale = inst.pos_scale[3];
        ensure!(
            root.is_finite() && rot.is_normalized() && scale == 1.,
            "invalid instance"
        );
        let joints: Vec<_> = self
            .bind
            .iter()
            .enumerate()
            .map(|(j, p)| {
                let body = rot * (transformed(rows, j, Vec3::from(*p).extend(1.)) * scale);
                [body.to_array(), (root + body).to_array()]
            })
            .collect();
        let mut low = [f64::INFINITY; 2];
        let mut relative = low;
        let mut heel = low;
        let mut forefoot = low;
        let mut touching = [Vec::new(), Vec::new()];
        let mut candidates = [Vec::new(), Vec::new()];
        for &(id, i, side) in &self.shoes {
            let v = &self.lib.vertices[i];
            let p = Vec3::from(v.pos).extend(1.);
            let mut skin = Vec3::ZERO;
            for (j, w) in v.joints.into_iter().zip(v.weights) {
                if w != 0 {
                    skin += transformed(rows, j as usize, p) * (f32::from(w) / 255.);
                }
            }
            let body = rot * (skin * scale);
            let world = root + body;
            ensure!(world.is_finite(), "nonfinite footwear vertex");
            // Keep the world-f32 and double-precision addition paths separate.
            let gap = f64::from(world.y) - floor;
            let local = f64::from(root.y) - floor + f64::from(body.y);
            low[side] = low[side].min(gap);
            relative[side] = relative[side].min(local);
            let ankle = [J_L_FOOT, J_R_FOOT][side];
            if v.pos[2] <= self.bind[ankle][2] - 0.02 {
                heel[side] = heel[side].min(gap);
            }
            if v.pos[2] >= 0.5 * (self.bind[ankle][2] + self.bind[ankle + 1][2]) {
                forefoot[side] = forefoot[side].min(gap);
            }
            if gap <= CONTACT_M {
                touching[side].push((id, world.to_array()));
            }
            if gap <= CONTACT_M || local <= CONTACT_M {
                candidates[side].push((id, body.to_array(), world.to_array()));
            }
        }
        ensure!(
            heel.iter().chain(&forefoot).all(|h| h.is_finite()),
            "incomplete measured tread"
        );
        Ok(json!({
            "joint_pair":joints, "pos_scale":inst.pos_scale, "rotation":inst.rot, "root":root.to_array(),
            "world_low":low, "relative_low":relative, "contact_candidates":candidates,
            "tread":{"low_m":low, "touching":touching, "vertices_checked":self.shoes.len(),
                     "heel_low_m":heel, "forefoot_low_m":forefoot}
        }))
    }
}

struct Streams {
    frames: BufWriter<File>,
    rows: BufWriter<File>,
}

impl Streams {
    fn new(dir: &Path, name: &str) -> Result<Self> {
        Ok(Self {
            frames: BufWriter::new(File::create_new(dir.join(format!("{name}.jsonl")))?),
            rows: BufWriter::new(File::create_new(dir.join(format!("{name}-rows.f32le")))?),
        })
    }

    fn finish(mut self) -> Result<()> {
        self.frames.flush()?;
        self.rows.flush()?;
        Ok(())
    }
}

enum Trial<'a> {
    Turn(&'a [Goal]),
    Wrap([f64; 3]),
}

fn replay(
    actor: &Actor<'_>,
    trial: Trial<'_>,
    out: &mut Streams,
    timing: Timing,
) -> Result<()> {
    let lib = actor.lib;
    let mut gait = LocomotionState::default();
    gait.seed_phase(timing.stride_phase);
    let mut pool = LivePosePool::new(1);
    let count = match &trial {
        Trial::Turn(goals) => goals.len() as u32,
        Trial::Wrap(_) => timing.warmup + LAST + 1,
    };
    for sample in 0..count {
        // The reference programs use different time expressions and origins.
        // Subtract the fixed turn origin in f64 before the feed casts to f32.
        let (time, feet, yaw, speed, floor) = match &trial {
            Trial::Turn(goals) => {
                let g = &goals[sample as usize];
                let [x, y, z] = g.world_m;
                let [ox, oz] = g.origin_xz;
                (f64::from(sample) * DT, [x - ox, y, z - oz], g.yaw, g.speed, 0.)
            }
            Trial::Wrap([x, y, z]) => {
                let time = f64::from(sample) / HZ;
                let along = time * PACE - f64::from(timing.warmup) * PACE / HZ;
                (time, [*x, *y, *z + along], 0., PACE, *y)
            }
        };
        let mut agent = player_body_loco(lib, &mut gait, feet, yaw, speed, false, false, time, DT)
            .context("missing native locomotion")?;
        agent.flags = 0;
        agent.model = actor.model;
        agent.scale = lib.meta.model_scale(actor.model) as f32;
        let request = LiveHeroRequest {
            citizen_key: timing.citizen_key,
            agent_index: 0,
            agent: &agent,
            rich: None,
            region_origin: [0.; 2],
            dist_to_cam: 6.,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: 14.,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            emit_strands: true,
            pose_override: None,
        };
        let (frame, _) = pool.evaluate(lib, &[request], time, |_, _| floor);
        if matches!(&trial, Trial::Wrap(_)) && sample < timing.warmup {
            continue;
        }
        let telemetry = pool
            .last_live_motion_telemetry(timing.citizen_key)
            .context("missing live telemetry")?;
        let mut record = actor.measure(&frame, floor)?;
        let motion = &lib.meta.motion;
        let phase_frame = agent.anim.fract() * motion.slot_frames[0] as f32;
        let style = motion
            .styles
            .get(phase_frame as usize / (motion.walk_frames as usize + 1));
        ensure!(
            style.is_some_and(|s| s.name == "Neutral"),
            "wrong walk style at sample {sample}"
        );
        let palette: Vec<u8> = frame
            .live_bones
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let hash = sha256_hex(&palette);
        let obj = record.as_object_mut().unwrap();
        obj.extend(json!({
            "sample":sample, "time_s":time, "command":feet, "speed":speed, "yaw":yaw,
            "model":actor.model, "anim":agent.anim, "steer":agent.steer, "phase":gait.phase,
            "phase_frame":phase_frame, "shown_speed_m_s":gait.shown_speed, "stepping_turn":gait.stepping_turn,
            "yaw_rate_rad_s":gait.yaw_rate, "clip":agent.clip, "clip_phase":agent.clip_phase,
            "telemetry":telemetry, "pose_sha256":hash
        }).as_object().unwrap().clone());
        match &trial {
            Trial::Turn(goals) => {
                obj.extend(
                    serde_json::to_value(&goals[sample as usize])?
                        .as_object()
                        .unwrap()
                        .clone(),
                );
                obj.insert("fit_index".into(), json!(actor.index));
                obj.insert("animation".into(), json!(agent.anim));
                obj.insert("pose".into(), json!(hash));
            }
            Trial::Wrap(_) => {
                ensure!(agent.steer == 2., "wrap must stay in full walk");
                obj.insert("tick".into(), json!(sample - timing.warmup));
            }
        }
        out.rows.write_all(&palette)?;
        writeln!(out.frames, "{record}")?;
    }
    Ok(())
}

fn turn(actor: &Actor<'_>, input: &[u8], out: &Path, timing: Timing) -> Result<()> {
    let goals: Vec<Goal> = std::str::from_utf8(input)?
        .lines()
        .enumerate()
        .map(|(i, row)| serde_json::from_str(row).with_context(|| format!("invalid turn row {}", i + 1)))
        .collect::<Result<_>>()?;
    ensure!(
        goals.len() == 371 + 426,
        "expected the complete free and blocked traces"
    );
    let mut streams = Streams::new(out, "group")?;
    for (label, trace) in [("free", &goals[..371]), ("block", &goals[371..])] {
        for (i, g) in trace.iter().enumerate() {
            ensure!(
                g.trial == label
                    && g.tick as usize == i
                    && g.id == timing.citizen_key
                    && g.actor_slot == 1
                    && g.manifest == actor.manifest
                    && g.fit == actor.fit
                    && g.origin_xz == goals[0].origin_xz
                    && g.world_m[1] == 0.
                    && g.fixture == "flat CPU only"
                    && !g.verified_street,
                "wrong trial, identity or coordinate frame at {label} tick {i}"
            );
            let prev = &trace[i.saturating_sub(1)];
            let distance = (g.world_m[0] - prev.world_m[0]).hypot(g.world_m[2] - prev.world_m[2]);
            ensure!(
                (distance / DT - g.speed).abs() < 1e-7,
                "inconsistent travel at {label} tick {i}"
            );
        }
        replay(actor, Trial::Turn(trace), &mut streams, timing)?;
        eprintln!("{label} complete, {} samples", trace.len());
    }
    streams.finish()
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mode = args.next().context("expected turn or wrap")?;
    let group = mode == "turn";
    ensure!(group || mode == "wrap", "expected turn or wrap");
    let dir = PathBuf::from(args.next().context("expected subject directory")?);
    let input = fs::read(args.next().context("expected input file")?)?;
    let out = PathBuf::from(args.next().context("expected fresh output directory")?);
    let citizen_key: u64 = args
        .next()
        .and_then(|s| s.into_string().ok())
        .context("expected citizen key")?
        .parse()
        .context("invalid citizen key")?;
    let stride_phase: f64 = args
        .next()
        .and_then(|s| s.into_string().ok())
        .context("expected stride phase")?
        .parse()
        .context("invalid stride phase")?;
    ensure!((0.0..1.0).contains(&stride_phase), "expected phase in [0, 1)");
    let warmup = if group {
        0
    } else {
        let start: u32 = args
            .next()
            .and_then(|s| s.into_string().ok())
            .context("expected start tick")?
            .parse()
            .context("invalid start tick")?;
        ensure!(start <= 600, "expected start tick in 0..=600");
        60 + start
    };
    let timing = Timing {
        citizen_key,
        stride_phase,
        warmup,
    };
    ensure!(
        args.next().is_none() && !out.exists(),
        "unexpected arguments or occupied output directory"
    );
    eo_data::stature::set_real(false);
    let fit_dir = dir.join("fit");
    let lib = Library::motion_only_packed(42)?.with_styled_portrait(
        &dir.join("actor"),
        Some(&fit_dir),
        true,
        PortraitHair::Source,
    )?;
    let actor = subject(&lib, &fit_dir, group)?;
    let manifest = Manifest::styles()?;
    let path = motion::style_file("Neutral");
    let clip = manifest.file(&path).context("missing Neutral source")?;
    let mut meta = json!({
        "fixture":"flat CPU only", "verified_street":false, "input_sha256":sha256_hex(&input),
        "controller":"player_body_loco", "mode":mode.to_string_lossy(), "subject":dir.file_name().and_then(|s| s.to_str()),
        "model":actor.model, "model_scale":lib.meta.model_scale(actor.model), "actor_slot":1,
        "cast":actor.manifest, "fit":actor.fit, "fit_index":actor.index,
        "styles":lib.meta.motion.styles.len(), "slot_frames":lib.meta.clip_frames,
        "clip":clip.sha256, "revision":manifest.source.revision, "path":path,
        "citizen":timing.citizen_key, "phase":timing.stride_phase, "hz":HZ, "bind":actor.bind, "parents":JOINT_PARENT.to_vec(),
        "names":JOINTS.iter().map(|j| j.1).collect::<Vec<_>>(),
        "shoe_vertices":actor.shoes.len(), "knee_entries":lib.meta.metahuman_actor.as_ref().unwrap().knee_weights().count(),
        "palette_bytes":6144
    });
    // Preserve the original input digest. Decode either form of UTF-8.
    let input = input.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(input.as_slice());
    fs::create_dir(&out)?;
    npc_live_motion::set_enabled(true);
    if group {
        turn(&actor, input, &out, timing)?;
        meta["warmup"] = json!(0);
        meta["trials"] = json!([["free", 371], ["block", 426]]);
    } else {
        let goals: Value = serde_json::from_slice(input)?;
        let origin: [f64; 3] =
            serde_json::from_value(goals["ground_evidence"]["original_trace"]["start_xyz"].clone())
                .context("missing Powell start_xyz")?;
        let origins = [("local", [0.; 3]), ("powell", origin)];
        meta["origins"] = json!(origins);
        meta["warmup"] = json!(timing.warmup);
        meta["start"] = json!(timing.warmup - 60);
        meta["end_tick"] = json!(LAST);
        meta["speed"] = json!(PACE);
        for (name, xyz) in origins {
            let mut streams = Streams::new(&out, name)?;
            replay(&actor, Trial::Wrap(xyz), &mut streams, timing)?;
            streams.finish()?;
            eprintln!(
                "{name} complete, {} moving warmup samples and {} retained",
                timing.warmup,
                LAST + 1
            );
        }
    }
    // A missing run.json marks an incomplete run.
    fs::write(out.join("run.json"), serde_json::to_vec_pretty(&meta)?)?;
    Ok(())
}
