// SPDX-License-Identifier: Apache-2.0
//! Low-cost native lighting and motion studies. No city cook, substitute
//! meshes, image compositing or separate character shader. See README.md.
mod cue;
mod response;
mod stage;
mod surface;

use anyhow::{Context, Result, ensure};
use eo_agents::{
    GpuAgent, HeroFrameOutput, PortraitHair,
    cmu_retarget::{HeroManifest, MotionRegime, core_pose_from_bip},
    feed::{player_body, player_body_loco},
    hero_locomotion::{HeroLocoInput, HeroLocomotionController},
    library::Library,
    locomotion::LocomotionState,
    motion::{self, Manifest},
    pose_pool::{LiveCitizenSpeechCue, LiveHeroRequest, LivePosePool, sample_baked_slot},
};
use eo_render::{GpuContext, GpuOptions, Renderer, camera::Camera, look, people_hero, wgpu};
use glam::Vec3;
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeSet, fs, path::PathBuf, time::Instant};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Session {
    width: u32,
    height: u32,
    #[serde(default)]
    live_motion: bool,
    #[serde(default)]
    people_motions: bool,
    #[serde(default)]
    hero_locomotion: bool,
    #[serde(default)]
    screen_lighting: bool,
    #[serde(default)]
    atlas_only: bool,
    #[serde(default)]
    surface_only: bool,
    #[serde(default)]
    opaque_check: bool,
    subjects: Vec<Subject>,
    shots: Vec<Shot>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Subject {
    name: String,
    actor: PathBuf,
    fit: PathBuf,
    hair: String,
    #[serde(default)]
    performance: Performance,
}

/// Independent of the fitted identity and the motion library. Omitting
/// this keeps the original phase-locked comparison across subjects.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct Performance {
    citizen_key: u64,
    stride_phase: f64,
    #[serde(default)]
    start_tick: u32,
}

impl Default for Performance {
    fn default() -> Self {
        Self { citizen_key: 42, stride_phase: 0., start_tick: 0 }
    }
}

impl Performance {
    fn validate(self, hero: bool) -> Result<()> {
        ensure!((0. ..1.).contains(&self.stride_phase) && self.start_tick <= 600,
            "stride_phase must be in [0,1) and start_tick in 0..=600");
        ensure!(!hero || self.stride_phase == 0., "hero_locomotion chooses its own gait phase");
        Ok(())
    }
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct Partner {
    /// Partner's eye position relative to the final foot mark in metres.
    /// Local +Z follows the actor heading and local +Y is up.
    eye_m: [f32; 3],
    #[serde(default)]
    engagement: f32,
}

impl Partner {
    fn validate(self) -> Result<()> {
        let [x, h, z] = self.eye_m;
        ensure!((0.4..=6.).contains(&x.hypot(z)) && (0.4..=2.5).contains(&h)
            && (0. ..=1.).contains(&self.engagement), "invalid partner eye position or engagement");
        Ok(())
    }

    fn world(self, shot: &Shot) -> [f32; 3] {
        let [x, h, z] = self.eye_m;
        let (s, c) = shot.heading_deg.to_radians().sin_cos();
        [shot.center_x() + x * c + z * s, h, z * c - x * s]
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Shot {
    name: String,
    #[serde(default)]
    game_camera: bool,
    #[serde(default)]
    response_probes: Vec<[u32; 2]>,
    hour: f64,
    side_deg: f32,
    distance_m: f32,
    fov_deg: f32,
    #[serde(default)]
    full: bool,
    #[serde(default)]
    follow_eyes: bool,
    #[serde(default)]
    speed: f64,
    #[serde(default)]
    tick: u32,
    #[serde(default)]
    overcast: bool,
    #[serde(default)]
    under_awning: bool,
    #[serde(default)]
    heading_deg: f32,
    #[serde(default)]
    street_lamp_m: Option<[f64; 3]>,
    #[serde(default)]
    speech: Option<cue::Speech>,
    #[serde(default)]
    partner: Option<Partner>,
    #[serde(default)]
    speech_path: Option<Vec<cue::SpeechKey>>,
    #[serde(default)]
    diagnostic_weights: Option<cue::Diagnostic>,
}

impl Subject {
    fn library(&self, spec: &Session) -> Result<Library> {
        let palette = if spec.people_motions {
            Library::motion_only_packed(42)?
        } else {
            Library::motion_only(42)
        };
        let mut lib = palette.with_styled_portrait(
            &self.actor,
            Some(&self.fit),
            true,
            self.hair.parse::<PortraitHair>()?,
        )?;
        if spec.hero_locomotion {
            ensure!(lib.install_hero_locomotion(None)?, "missing verified hero-motions");
        }
        Ok(lib)
    }
}

impl Shot {
    fn sky(&self, mut sky: eo_render::sky::SkyOptions) -> eo_render::sky::SkyOptions {
        // A bare stage starts with both cloud switches off. A weather
        // preset alone leaves coverage zero in the lighting uniform.
        // The small stage starts with SkyOptions::off(). Choose the
        // display path on every cut so baseline shots stay reproducible.
        sky.filmic = self.game_camera;
        sky.clouds = self.overcast;
        sky.cloud_shadows = self.overcast;
        sky.lights = self.street_lamp_m.is_some();
        sky.weather = eo_render::sky::WeatherMode::Preset(if self.overcast {
            eo_sky::Kind::Overcast
        } else {
            eo_sky::Kind::Clear
        });
        sky
    }

    fn lamp(&self) -> Option<eo_sky::lights::LampLight> {
        use eo_sky::lights::{LampKind, LampLight, led_street_lamp_color};
        let [x, height, z] = self.street_lamp_m?;
        Some(LampLight {
            pos: [x + f64::from(self.center_x()), height, z],
            candela: eo_sky::photometry::nadir_candela_for_pool(height),
            color: led_street_lamp_color(),
            range: height * 2.6,
            dir: [0., -1., 0.],
            cos_outer: 75f64.to_radians().cos(),
            cos_inner: 60f64.to_radians().cos(),
            kind: LampKind::Street,
        })
    }

    fn center_x(&self) -> f32 {
        if self.under_awning {
            stage::SHADE_X
        } else {
            0.
        }
    }
}

fn label(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

impl Session {
    fn validate(&self) -> Result<()> {
        ensure!(!self.hero_locomotion || (self.people_motions && !self.live_motion),
            "hero_locomotion requires people_motions and bypasses the NPC live-motion layer");
        ensure!(!self.surface_only || !(self.people_motions || self.hero_locomotion),
            "surface_only does not sample motion");
        ensure!(!self.surface_only || !self.opaque_check, "opaque_check requires the camera");
        ensure!(
            self.width % 64 == 0
                && (256..=3840).contains(&self.width)
                && (256..=2160).contains(&self.height),
            "image dimensions or row stride"
        );
        ensure!(
            !self.subjects.is_empty() && (self.surface_only || !self.shots.is_empty()),
            "empty session"
        );
        let mut ids = BTreeSet::new();
        for person in &self.subjects {
            ensure!(
                label(&person.name) && ids.insert(&person.name),
                "duplicate or unsafe subject"
            );
            person.hair.parse::<PortraitHair>()?;
            person.performance.validate(self.hero_locomotion)?;
            ensure!(
                person.actor.join("cast.json").is_file() && person.fit.join("fit.json").is_file(),
                "missing actor or measured fit for {}",
                person.name
            );
        }
        ids.clear();
        for shot in &self.shots {
            ensure!(!(shot.follow_eyes && shot.full), "follow_eyes requires a close view");
            ensure!(
                shot.response_probes.len() <= 32
                    && shot.response_probes.iter().all(|&[x, y]| {
                        (8..=self.width - 8).contains(&x) && (8..=self.height - 8).contains(&y)
                    })
                    && (shot.response_probes.is_empty() || eo_render::scene_light::enabled()),
                "response probes require --scene-light-capture and a 16x16 patch inside the image"
            );
            if let Some(partner) = shot.partner {
                ensure!(self.live_motion && shot.diagnostic_weights.is_none(),
                    "partner requires live motion and no diagnostic weights");
                partner.validate()?;
            }
            if shot.speech.is_some() || shot.speech_path.is_some() {
                ensure!(
                    self.live_motion && shot.diagnostic_weights.is_none()
                        && !(shot.speech.is_some() && shot.speech_path.is_some()),
                    "use one speech input with live motion and no diagnostic weights"
                );
                if let Some(cue) = &shot.speech { cue.cue()?; }
                if let Some(keys) = &shot.speech_path { cue::SpeechTrack::new(keys, shot.tick)?; }
            }
            if let Some(control) = &shot.diagnostic_weights {
                control.weights()?;
            }
            ensure!(
                label(&shot.name) && ids.insert(&shot.name),
                "duplicate or unsafe shot"
            );
            ensure!(
                (0.0..24.0).contains(&shot.hour)
                    && (-180.0..=180.0).contains(&shot.heading_deg)
                    && (-135.0..=135.0).contains(&shot.side_deg)
                    && (0.35..=9.0).contains(&shot.distance_m)
                    && (8.0..=90.0).contains(&shot.fov_deg)
                    && (0.0..=3.6).contains(&shot.speed)
                    && shot.tick <= 900
                    && shot.street_lamp_m.is_none_or(|[x, h, z]| {
                        (2.5..=12.).contains(&h) && x.abs() <= 20. && z.abs() <= 20.
                    }),
                "bad shot {}",
                shot.name
            );
        }
        Ok(())
    }
}

/// Resolve the exact input loop from the phase passed to the native sampler.
/// The fitted palette uses one common reference group for every body.
fn baked_source(lib: &Library, slot: usize, phase: f32) -> Result<serde_json::Value> {
    let m = &lib.meta.motion;
    let frame = phase.fract() * m.slot_frames[slot] as f32;
    let (label, file, manifest) = if slot == 0 {
        let index = frame as usize / (m.walk_frames as usize + 1);
        let style = &m.styles.get(index).context("missing gait source")?.name;
        let file = motion::GAIT_CLIPS.iter().find(|(s, _, _)| *s == style)
            .map_or_else(|| motion::style_file(style), |(_, clip, _)| motion::style_clip_file(clip));
        (style, file, Manifest::styles()?)
    } else {
        let lp = m.loops[slot].iter()
            .find(|lp| (lp.first..=lp.first + lp.frames).contains(&(frame as u32)))
            .context("missing standing source")?;
        let clip = if m.group_female[0] { &lp.female } else { &lp.male };
        (&lp.role, motion::clip_file(clip), Manifest::clips()?)
    };
    let entry = manifest.file(&file).context("unverified motion source")?;
    Ok(json!({"slot":slot, "frame":frame, "phase":phase, "loop":label,
              "path":file, "sha256":entry.sha256, "revision":manifest.source.revision}))
}

fn perform(
    lib: &Library, shot: &Shot, model: u32, performance: Performance,
) -> Result<(GpuAgent, HeroFrameOutput, serde_json::Value)> {
    // Run a fixed step history per view. This preserves contact anchors
    // while making shots independent of readback time and capture order.
    let mut pool = LivePosePool::new(1);
    let mut gait = LocomotionState::default();
    gait.seed_phase(performance.stride_phase);
    if let Some(partner) = shot.partner {
        // Keep the partner stationary as the actor approaches. Speech
        // updates share this cue so the listener can reply without a cut.
        let cue = LiveCitizenSpeechCue {
            conversation_partner_world: Some(partner.world(shot)),
            listening_engagement: partner.engagement,
            ..Default::default()
        };
        pool.set_live_cues(std::collections::HashMap::from([(performance.citizen_key, cue)]));
    }
    let mut controller = HeroLocomotionController::default();
    let packed = lib.meta.motion.styled();
    let mut output = None;
    let path = shot.speech_path.as_deref()
        .map(|keys| cue::SpeechTrack::new(keys, shot.tick)).transpose()?;
    let warmup = 60 + performance.start_tick;
    let end = warmup + shot.tick;
    let speech = shot.speech.as_ref().map(|s| s.cue()).transpose()?;
    let heading = f64::from(shot.heading_deg.to_radians());
    for tick in 0..=end {
        let t = f64::from(tick) / 60.;
        let distance = t * shot.speed;
        let along = distance - f64::from(end) * shot.speed / 60.;
        let feet = [
            f64::from(shot.center_x()) + along * heading.sin(),
            0.,
            along * heading.cos(),
        ];
        let mut agent = if packed {
            player_body_loco(lib, &mut gait, feet, heading, shot.speed, false, false, t, 1. / 60.)
        } else {
            player_body(lib, feet, heading, shot.speed, performance.stride_phase + distance / 1.43, t)
        }.context("missing verified body")?;
        agent.flags = 0;
        agent.model = model;
        agent.scale = lib.meta.model_scale(model) as f32;
        let mut proof = serde_json::Value::Null;
        let mut override_pose = None;
        if let Some(hero) = &lib.hero_locomotion {
            let mesh = lib.meshes[lib.models[model as usize].meshes[0] as usize];
            let m = &lib.meta.motion;
            let idle = eo_agents::CLIP_IDLE as usize;
            let phase = m.clip_phase(idle, 0, t / f64::from(m.player_seconds[idle]));
            let rest = sample_baked_slot(lib, mesh.pad[0] as usize, mesh.pad[1] as usize,
                                        idle, phase, &hero.bind);
            let input = HeroLocoInput {
                pos: Vec3::from(agent.pos), yaw: heading as f32, look_yaw: Some(heading as f32),
                vel_xz: Some([(shot.speed * heading.sin()) as f32, (shot.speed * heading.cos()) as f32]),
                accel_xz: Some([0.; 2]), speed: shot.speed as f32, time: t, scale: agent.scale,
                idle_pose: Some(core_pose_from_bip(&rest)), ..Default::default()
            };
            let (pose, diag) = controller.step(&hero.db, &hero.bind, &input, |_, _| 0.);
            override_pose = Some(pose);
            if tick == end {
                proof = json!({"controller":"hero_locomotion", "regime":format!("{:?}", diag.regime),
                               "idle_input":baked_source(lib, idle, phase)?});
                if diag.regime != MotionRegime::Idle {
                    let span = hero.db.clips.get(diag.clip_idx as usize).context("missing matched clip")?;
                    let name = span.name.strip_suffix("_mirror").unwrap_or(&span.name);
                    let manifest = HeroManifest::load()?;
                    let source = manifest.files.iter().find(|f| f.clip.as_deref() == Some(name))
                        .context("unverified hero locomotion clip")?;
                    proof["matched"] = json!({"clip":name, "mirrored":span.mirrored, "db_frame":diag.frame,
                        "path":source.path, "sha256":source.sha256, "revision":manifest.source.revision});
                }
            }
        } else if packed && tick == end {
            let w = agent.steer - 1.;
            ensure!((0. ..=1.).contains(&w), "missing explicit gait blend");
            proof = json!({"controller":"player_body_loco", "walk_weight":w});
            if w < 1. - 1e-4 {
                proof["first"] = baked_source(lib, agent.clip as usize, agent.clip_phase)?;
            }
            if w > 1e-4 {
                proof["second"] = baked_source(lib, 0, agent.anim)?;
            }
        } else if tick == end {
            proof = json!({"controller":"built_in"});
        }
        let request = LiveHeroRequest {
            citizen_key: performance.citizen_key,
            agent_index: 0,
            agent: &agent,
            rich: None,
            region_origin: [0.; 2],
            dist_to_cam: shot.distance_m,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: if (6.0..18.0).contains(&shot.hour) {
                if shot.overcast || shot.under_awning {
                    10.
                } else {
                    14.
                }
            } else {
                3.
            },
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            emit_strands: true,
            pose_override: override_pose.as_ref(),
        };
        // Replay every earlier cue at the simulation rate so facial
        // smoothing sees the same history at a cut and in a sequence.
        if let Some(track) = &path {
            if tick + 12 >= warmup {
                pool.set_speech_viseme(request.citizen_key, track.at(tick.saturating_sub(warmup)));
            }
        } else if let Some(cue) = speech
            && tick + 12 >= end
        {
            pool.set_speech_viseme(request.citizen_key, cue);
        }
        let (frame, _) = pool.evaluate(lib, &[request], t, |_, _| 0.);
        if tick == end {
            output = Some((agent, frame, proof));
        }
    }
    let (agent, mut frame, mut proof) = output.context("empty pose")?;
    if let Some(control) = &shot.diagnostic_weights {
        control.apply(&mut frame)?;
    }
    ensure!(
        frame.instances.len() == 1 && !frame.live_bones.is_empty(),
        "no live pose"
    );
    if let Some(track) = &path {
        let q = track.at(shot.tick);
        proof["speech_sample"] = json!({
            "tick":shot.tick, "hz":60, "visemes":q.visemes,
            "jaw":q.jaw_open, "rounding":q.lip_round, "energy":q.vocal_energy,
            "stress":q.stress_beat, "valence":q.emotion_valence,
        });
    }
    proof["performance"] = json!({
        "citizen_key":performance.citizen_key.to_string(), "start_tick":performance.start_tick,
        "initial_stride_phase":performance.stride_phase, "sample_tick":end,
        "walk_anim":agent.anim, "clip":agent.clip, "clip_phase":agent.clip_phase,
        "partner_eye_world_m":shot.partner.map(|p| p.world(shot)),
        "listening_engagement":shot.partner.map(|p| p.engagement),
    });
    proof["pose_rows_sha256"] = json!(eo_assets::glb::sha256_hex(bytemuck::cast_slice(&frame.live_bones)));
    Ok((agent, frame, proof))
}

/// Recover the two globe pivots and the direction of the head from the
/// very same 3x4 palette and world transform sent to the GPU. Rotating
/// the eyes in their sockets does not move the focus of the camera.
fn face_frame(bind: &[[f32; 3]], frame: &HeroFrameOutput) -> Result<(Vec3, Vec3)> {
    let inst = frame.instances.first().context("no subject")?;
    ensure!(inst.rig_info[0] == 0, "unexpected sandbox pose slot");
    eo_agents::rig::live_face_frame(bind, inst, &frame.live_bones).context("invalid fitted face pose")
}

fn camera(lib: &Library, model: u32, shot: &Shot, aspect: f32, eyes: Vec3) -> Result<Camera> {
    let cast = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("missing portrait")?;
    let bind = cast.actor_bind(model).context("missing fitted bind")?;
    let scale = lib.meta.model_scale(model) as f32;
    let eye_height = (bind[7][1] + bind[8][1]) * 0.5 * scale;
    let target = if shot.full {
        cast.stature_for(model).context("missing stature")? * scale * 0.50
    } else {
        eye_height - 0.025
    };
    let side = (shot.heading_deg + shot.side_deg).to_radians();
    let heading = shot.heading_deg.to_radians();
    let forward = if shot.full { 0. } else { 0.055 };
    let focus = if shot.follow_eyes {
        eyes - 0.021 * Vec3::Y
    } else {
        Vec3::new(
            shot.center_x() + forward * heading.sin(),
            target,
            forward * heading.cos(),
        )
    };
    let eye = focus
        + Vec3::new(
            side.sin() * shot.distance_m,
            if shot.full { 0.22 } else { 0.035 },
            side.cos() * shot.distance_m,
        );
    let dir = (focus - eye).normalize();
    let mut camera = Camera::new(eye, dir.x.atan2(-dir.z), dir.y.asin(), aspect);
    camera.fov_y_deg = shot.fov_deg;
    camera.near = 0.035;
    camera.far = 100.;
    Ok(camera)
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let file = PathBuf::from(
        args.next()
            .context("expected session JSON and output directory")?,
    );
    let out = PathBuf::from(args.next().context("expected output directory")?);
    ensure!(!out.exists(), "use a fresh session directory");
    // The renderer reads --clip from argv to retain the camera scatter buffer.
    let mut clip = false;
    let overlays = args
        .filter(|arg| {
            if arg == "--clip" {
                clip = true;
                return false;
            }
            arg.as_os_str() != std::ffi::OsStr::new(eo_render::scene_light::SWITCH)
        })
        .map(|arg| PathBuf::from(arg).canonicalize())
        .collect::<std::io::Result<Vec<_>>>()?;
    ensure!(
        overlays.iter().all(|p| p.is_dir()),
        "expected a shader directory"
    );
    let mut passes = overlays.into_iter().map(Some).collect::<Vec<_>>();
    if passes.is_empty() {
        passes.push(None);
    }
    let spec: Session = serde_json::from_slice(&fs::read(&file)?)?;
    spec.validate()?;
    ensure!(!spec.opaque_check || clip, "opaque_check requires --clip after the output directory");
    fs::create_dir_all(&out)?;
    fs::copy(&file, out.join("session.json"))?;
    if spec.surface_only {
        ensure!(
            passes.len() == 1 && passes[0].is_none(),
            "surface audit uses no renderer"
        );
        for person in &spec.subjects {
            let lib = person.library(&spec)?;
            let metrics = surface::report(&lib)?;
            fs::write(
                out.join(format!("{}.json", person.name)),
                serde_json::to_vec_pretty(&metrics)?,
            )?;
        }
        return Ok(());
    }
    let start = Instant::now();
    people_hero::set_hero_features(people_hero::HeroPeopleFeatures {
        portrait_dof: false,
        hd_head: !spec.atlas_only,
        people_wardrobe: false,
        ..people_hero::HeroPeopleFeatures::ALL
    });
    eo_render::agents::set_npc_realism(true);
    eo_agents::npc_live_motion::set_enabled(spec.live_motion);
    let mut features = look::ShaderFeatures::NONE;
    features.npc_hero = true;
    features.soft_shadows = spec.screen_lighting;
    features.screen_gi = spec.screen_lighting;
    features.ao_albedo = spec.screen_lighting;
    look::set_shader_features(features);
    eo_render::pipeline_threads::set_reuse(true);
    let mut opts = GpuOptions::default();
    if let Some(backends) = wgpu::Backends::from_env() {
        opts.backends = backends;
    }
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    eprintln!(
        "character sandbox on {} ({:?})",
        ctx.info.name, ctx.info.backend
    );
    let stage = stage::scene(spec.shots.iter().any(|s| s.under_awning));
    let mut renderer = Renderer::new(&ctx, &stage, stage::FORMAT, 1)?;
    // Match the screen-based lighting switches that can run on this
    // small sweep. City probes and ray-traced scene lighting are separate.
    if spec.screen_lighting {
        let mut options = renderer.look.options;
        options.soft_shadows = true;
        options.screen_gi = true;
        options.ao_albedo = true;
        options.dome_env = true;
        renderer.look.set_options(&ctx.device, options);
    }
    let target = stage::Target::new(&ctx.device, spec.width, spec.height);
    eprintln!(
        "shared stage ready after {:.2}s",
        start.elapsed().as_secs_f64()
    );
    for person in &spec.subjects {
        let lib = person.library(&spec)?;
        let cast = lib
            .meta
            .metahuman_actor
            .as_ref()
            .context("no fitted portrait")?;
        let model = *cast.models.first().context("empty cast")?;
        let hero = lib
            .meta
            .hero_models
            .iter()
            .find(|h| h.model == model)
            .context("no hero data")?;
        for (pass, overlay) in passes.iter().enumerate() {
            if let Some(dir) = overlay {
                eo_render::shader_src::set_overlay(Some(dir.clone()))?;
            }
            eprintln!(
                "binding {} pass {} after {:.2}s",
                person.name,
                pass,
                start.elapsed().as_secs_f64()
            );
            if renderer.agents.get().is_none() {
                renderer.attach_agents(&ctx, &lib)?;
            } else {
                let mut next = renderer.agents_set(&ctx, &lib, 0)?;
                ensure!(renderer.swap_agents(&mut next), "failed to bind portrait");
            }
            let gpu = renderer.agents.get().context("missing people pass")?;
            let live = gpu.hero().context("missing hero pipeline")?;
            let directory = if passes.len() == 1 {
                out.join(&person.name)
            } else {
                out.join(format!("pass-{pass:02}")).join(&person.name)
            };
            fs::create_dir_all(&directory)?;
            // The first frames of a fresh renderer can have the right probe
            // counters while the sky and exposure history are still cold.
            // Replay the same short lead-in on each pass without saving it.
            const LEAD_IN: usize = 4;
            let settle = spec.shots.iter().cycle().take(LEAD_IN);
            for (index, shot) in settle.chain(&spec.shots).enumerate() {
                let (agent, frame, motion) = perform(&lib, shot, model, person.performance)?;
                let bind = cast.actor_bind(model).context("missing fitted bind")?;
                let (eyes, forward) = face_frame(bind, &frame)?;
                let cam = camera(&lib, model, shot, spec.width as f32 / spec.height as f32, eyes)?;
                renderer.look.set_time_of_day(shot.hour);
                let light = shot.lamp();
                let lamps = light.as_slice();
                let count = renderer.look.sky.set_lamps(&ctx.queue, lamps);
                ensure!(count == lamps.len(), "failed to install street light");
                let sky = shot.sky(renderer.look.sky.options());
                renderer.look.set_sky_options(sky);
                ensure!(
                    renderer.look.camera_look_active() == shot.game_camera,
                    "camera look disagrees with shot {}", shot.name
                );
                renderer.look.sky.set_clock(0., 0.);
                renderer.look.sky.lab_recut_shots();
                renderer.look.invalidate();
                renderer
                    .look
                    .align_frame_phase(eo_render::CAPTURE_PHASE_PERIOD);
                live.set_portrait_view(&cam, None);
                let (_, uploaded) = gpu.upload_hero_output(&ctx.queue, &[agent], &frame);
                ensure!(uploaded > 0, "empty upload");
                let probe = renderer
                    .hero_probe()
                    .context("missing local reflection probe")?;
                renderer.probe.reset();
                probe.reset();
                let scene_before = renderer.probe.stats();
                let local_before = probe.captures();
                let (rgba, depth_calls) = target.render(
                    &ctx, &renderer, &cam, spec.opaque_check && index >= LEAD_IN,
                )?;
                let local_after = probe.captures();
                let scene_after = renderer.probe.stats();
                ensure!(
                    local_after == local_before + 1
                        && scene_after.captures == scene_before.captures + 1
                        && scene_after.faces == scene_before.faces + 6,
                    "incomplete scene or character reflection capture"
                );
                if index < LEAD_IN {
                    continue;
                }
                let (_, actual) = live
                    .uploaded_portrait(model, hero.base_vertex)
                    .context("portrait absent from the final GPU upload")?;
                target.write(&directory.join(format!("{}.png", shot.name)), &rgba)?;
                let overlay_files = eo_render::shader_src::overlay_read();
                ensure!(
                    overlay.is_none() || !overlay_files.is_empty(),
                    "no shader loaded from overlay"
                );
                let look = renderer.look.frame();
                ensure!(
                    look.exposure.is_finite() && look.exposure > 0.,
                    "invalid exposure"
                );
                let mut receipt = json!({
                    "world_time_s": renderer.look.sky.world_time(),
                    "sun_altitude_deg": look.model.sun.altitude_deg,
                    "exposure": look.exposure,
                    "key": look.key, "key_dir": look.key_dir, "sky": look.hemi_sky,
                    "ambient": look.ambient, "shadows": look.shadow_strength,
                    "under_awning": shot.under_awning, "overcast": shot.overcast,
                    "clouds": renderer.look.sky.options().clouds,
                    "cloud_shadows": renderer.look.sky.options().cloud_shadows,
                    "live_motion": spec.live_motion, "heading_deg": shot.heading_deg,
                    "motion": motion,
                    "lamp": light.map(|l| json!({"position":l.pos,"candela":l.candela,"color":l.color,"range":l.range})),
                    "fov_y_deg": cam.fov_y_deg, "speed_m_s": shot.speed, "tick": shot.tick,
                    "shader_overlay": overlay_files,
                    "scope": "native character sandbox", "renderer": "eo-render",
                    "device": ctx.info.name, "backend": format!("{:?}", ctx.info.backend),
                    "subject": person.name, "name": shot.name,
                    "source_head": cast.source_head(0), "fitted_head": cast.fitted_head(0),
                    "manifest": cast.manifest_sha256, "fit": cast.fit_sha256,
                    "hair": cast.portrait_hair_for(model).map(|h| h.as_str()),
                    "scale": agent.scale, "model": model, "camera": cam.eye.to_array(),
                    "yaw": cam.yaw, "pitch": cam.pitch, "time_of_day": renderer.look.time_of_day(),
                    "mesh": actual.mesh_slice, "pose_rows": frame.live_bones.len(),
                    "strand_jobs": frame.strand_instances.len(), "draws": live.portrait_draws(),
                });
                if let Some(calls) = depth_calls {
                    ensure!(actual.mesh_slice[3] == 0, "unexpected portrait upload slot");
                    receipt["opaque_check"] = target.check_depth(&ctx, &renderer, &cam, calls)?;
                }
                if !shot.response_probes.is_empty() {
                    let scene = eo_render::scene_light::read(&ctx, &renderer)?;
                    ensure!(
                        (scene.width, scene.height) == (spec.width, spec.height)
                            && scene.exposure.is_finite() && scene.exposure > 0.
                            && scene.rgb.iter().flatten().all(|v| v.is_finite()),
                        "invalid display input"
                    );
                    receipt["response"] = response::responses(&scene, &shot.response_probes);
                }
                receipt["probes"] = json!({
                    "scene_captures":[scene_before.captures,scene_after.captures],
                    "scene_faces":scene_after.faces.saturating_sub(scene_before.faces),
                    "local_captures":[local_before,local_after],
                    "lead_in_shots":LEAD_IN,"prepass":6,"accumulation":8,
                });
                receipt["framing"] = json!({
                    "follow_eyes":shot.follow_eyes,
                    "globe_midpoint_m":eyes.to_array(), "head_forward":forward.to_array(),
                    "head_elevation_deg":forward.y.clamp(-1.,1.).asin().to_degrees(),
                });
                receipt["lighting"] = json!({
                    "game_camera":renderer.look.camera_look_active(),
                    "hd_head":!spec.atlas_only,
                    "soft_shadows":renderer.look.options.soft_shadows,
                    "screen_gi":renderer.look.options.screen_gi,
                    "ao_albedo":renderer.look.options.ao_albedo,
                    "dome_env":renderer.look.options.dome_env,
                });
                receipt["facial_controls"] = json!({
                    "input": if shot.speech_path.is_some() {"speech_path"}
                        else if shot.speech.is_some() {"speech"}
                        else if shot.diagnostic_weights.is_some() {"diagnostic"}
                        else {"live"},
                    "active_morphs":cue::active(&frame),
                    "eye_target":actual.eye_target, "physiology":actual.physiology,
                });
                fs::write(
                    directory.join(format!("{}.json", shot.name)),
                    serde_json::to_vec_pretty(&receipt)?,
                )?;
                eprintln!(
                    "{} {} after {:.2}s",
                    person.name,
                    shot.name,
                    start.elapsed().as_secs_f64()
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(lib: &Library, shot: &Shot, model: u32) -> Result<(GpuAgent, HeroFrameOutput, serde_json::Value)> {
        perform(lib, shot, model, Performance::default())
    }

    #[test]
    fn partner_uses_the_stage_mark_and_heading_independent_of_camera() {
        let mut shot: Shot = serde_json::from_value(json!({
            "name":"reply", "hour":12.5, "heading_deg":90., "side_deg":30.,
            "distance_m":1., "fov_deg":32., "under_awning":true,
            "partner":{"eye_m":[0.5,1.6,1.5], "engagement":0.7},
        })).unwrap();
        let partner = shot.partner.unwrap();
        partner.validate().unwrap();
        let [x, y, z] = partner.world(&shot);
        assert!((x - stage::SHADE_X - 1.5).abs() < 1e-5 && y == 1.6 && (z + 0.5).abs() < 1e-5);
        shot.side_deg = -60.;
        shot.distance_m = 3.;
        assert_eq!(partner.world(&shot), [x, y, z]);
        assert!(Partner { engagement: 1.1, ..partner }.validate().is_err());
        assert!(Partner { eye_m: [0., 1.5, 0.], ..partner }.validate().is_err());
        assert!(Partner { eye_m: [f32::NAN, 1.5, 1.], ..partner }.validate().is_err());
        let original = Performance::default();
        assert_eq!(original.citizen_key, 42);
        original.validate(true).unwrap();
        for phase in [-0.1, 1., f64::NAN] {
            assert!(Performance { stride_phase: phase, ..original }.validate(false).is_err());
        }
        assert!(Performance { start_tick: 601, ..original }.validate(false).is_err());
        assert!(Performance { stride_phase: 0.5, ..original }.validate(true).is_err());
    }

    #[test]
    fn installed_motion_sources_reach_the_fitted_pose() {
        use eo_data::external::{METAHUMAN_ACTOR, METAHUMAN_FIT};
        let roots = motion::MotionRoots::from_env();
        let (Some(actor), Some(fit)) = (METAHUMAN_ACTOR.root(), METAHUMAN_FIT.root()) else {
            eprintln!("skipping optional portrait packs");
            return;
        };
        if !actor.is_dir() || !fit.is_dir() || roots.clips.is_none() || roots.styles.is_none() {
            eprintln!("skipping optional fitted portrait and motion packs");
            return;
        }
        let mut lib = Library::motion_only_packed(42).unwrap()
            .with_styled_portrait(&actor, Some(&fit), true, PortraitHair::Source).unwrap();
        let model = lib.meta.player_model;
        let mut shot: Shot = serde_json::from_value(json!({
            "name":"walk", "hour":12.5, "side_deg":0., "distance_m":3.2, "fov_deg":37.,
        })).unwrap();
        let (_, frame, idle) = pose(&lib, &shot, model).unwrap();
        let cast = lib.meta.metahuman_actor.as_ref().unwrap();
        let (eyes, front) = face_frame(cast.actor_bind(model).unwrap(), &frame).unwrap();
        assert!(eyes.y > 1. && eyes.y < 2. && front.z > 0.8);
        shot.follow_eyes = true;
        let cam = camera(&lib, model, &shot, 1., eyes).unwrap();
        assert!((cam.eye.x - eyes.x).abs() < 1e-5);
        assert!((cam.eye.y - eyes.y - 0.014).abs() < 1e-5);
        assert!((cam.eye.z - eyes.z - shot.distance_m).abs() < 1e-5);
        assert_eq!(idle["first"]["path"], motion::clip_file("m-idle-neutral-01"));
        shot.speed = 1.31;
        let (_, _, walk) = pose(&lib, &shot, model).unwrap();
        assert_eq!(walk["second"]["path"], motion::style_file("Neutral"));
        assert_ne!(idle["pose_rows_sha256"], walk["pose_rows_sha256"]);
        let other = Performance { stride_phase: 0.37, ..Default::default() };
        let (agent, _, offset) = perform(&lib, &shot, model, other).unwrap();
        let (repeat, _, replay) = perform(&lib, &shot, model, other).unwrap();
        assert_eq!(agent.pos, repeat.pos);
        assert_eq!(offset, replay);
        assert_ne!(walk["performance"]["walk_anim"], offset["performance"]["walk_anim"]);
        assert_eq!(walk["second"]["path"], offset["second"]["path"]);
        assert_ne!(walk["pose_rows_sha256"], offset["pose_rows_sha256"]);
        shot.tick += 8;
        let (_, _, next) = pose(&lib, &shot, model).unwrap();
        assert_ne!(walk["pose_rows_sha256"], next["pose_rows_sha256"]);
        shot.speed = 3.6;
        let (_, _, run) = pose(&lib, &shot, model).unwrap();
        assert_ne!(run["pose_rows_sha256"], next["pose_rows_sha256"]);
        assert!(run["second"]["path"].as_str().is_some());
        assert_ne!(run["second"]["path"], next["second"]["path"]);
        shot.speed = 1.31;
        if eo_agents::cmu_retarget::root_from_env().is_some() {
            assert!(lib.install_hero_locomotion(None).unwrap());
            let (_, _, hero) = pose(&lib, &shot, model).unwrap();
            assert_eq!(hero["controller"], "hero_locomotion");
            assert!(hero["matched"]["sha256"].as_str().is_some());
            assert_ne!(next["pose_rows_sha256"], hero["pose_rows_sha256"]);
        }
    }

    #[test]
    fn overcast_requires_cloud_coverage_and_resets_on_clear_frames() {
        let mut shot: Shot = serde_json::from_value(json!({
            "name":"sky", "hour":14.5, "side_deg":24.,
            "distance_m":0.98, "fov_deg":19.
        })).unwrap();
        let clear = shot.sky(Default::default());
        assert!(!clear.clouds && !clear.cloud_shadows && !clear.lights);
        assert!(!clear.filmic);
        shot.game_camera = true;
        let viewed = shot.sky(clear);
        assert!(viewed.filmic);
        shot.game_camera = false;
        assert_eq!(shot.sky(viewed), clear);
        shot.overcast = true;
        let cloudy = shot.sky(clear);
        assert!(cloudy.clouds && cloudy.cloud_shadows);
        assert_eq!(cloudy.weather, eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Overcast));
        shot.street_lamp_m = Some([-1.65, 5.12, 4.2]);
        let lit = shot.sky(cloudy);
        assert!(lit.lights && lit.clouds && lit.cloud_shadows);
        shot.overcast = false;
        shot.street_lamp_m = None;
        assert_eq!(shot.sky(lit), clear);
    }

    #[test]
    fn street_lamp_follows_location_without_leaking_to_other_shots() {
        let mut shot: Shot = serde_json::from_value(json!({
            "name":"night", "hour":23.4, "side_deg":37.,
            "distance_m":1.07, "fov_deg":26.
        }))
        .unwrap();
        assert!(shot.lamp().is_none());
        shot.street_lamp_m = Some([-1.65, 5.12, 4.2]);
        let a = shot.lamp().unwrap();
        assert_eq!(a.pos, [-1.65, 5.12, 4.2]);
        assert_eq!(a.dir, [0., -1., 0.]);
        assert!(a.candela > 0. && a.cos_outer < a.cos_inner);
        shot.under_awning = true;
        let b = shot.lamp().unwrap();
        assert_eq!(a.pos[0] + f64::from(stage::SHADE_X), b.pos[0]);
        assert_eq!(a.candela, b.candela);
        shot.street_lamp_m = None;
        assert!(shot.lamp().as_slice().is_empty());
    }
}
