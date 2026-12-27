// SPDX-License-Identifier: Apache-2.0
//! Low-cost native lighting and motion studies. No city cook, substitute
//! meshes, image compositing or separate character shader. See README.md.
mod cue;
mod stage;
mod surface;

use anyhow::{Context, Result, ensure};
use eo_agents::{
    GpuAgent, HeroFrameOutput, PortraitHair,
    feed::player_body,
    library::Library,
    pose_pool::{LiveHeroRequest, LivePosePool},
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
    screen_lighting: bool,
    #[serde(default)]
    atlas_only: bool,
    #[serde(default)]
    surface_only: bool,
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
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Shot {
    name: String,
    hour: f64,
    side_deg: f32,
    distance_m: f32,
    fov_deg: f32,
    #[serde(default)]
    full: bool,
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
    diagnostic_weights: Option<cue::Diagnostic>,
}

impl Subject {
    fn library(&self) -> Result<Library> {
        Library::motion_only(42).with_styled_portrait(
            &self.actor,
            Some(&self.fit),
            true,
            self.hair.parse::<PortraitHair>()?,
        )
    }
}

impl Shot {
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
            ensure!(
                person.actor.join("cast.json").is_file() && person.fit.join("fit.json").is_file(),
                "missing actor or measured fit for {}",
                person.name
            );
        }
        ids.clear();
        for shot in &self.shots {
            if let Some(speech) = &shot.speech {
                ensure!(
                    self.live_motion && shot.diagnostic_weights.is_none(),
                    "speech requires live motion without diagnostic weights"
                );
                speech.cue()?;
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
                    && (0.0..=3.0).contains(&shot.speed)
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

fn pose(lib: &Library, shot: &Shot, model: u32) -> Result<(GpuAgent, HeroFrameOutput)> {
    // Run a fixed step history per view. This preserves contact anchors
    // while making shots independent of readback time and capture order.
    let mut pool = LivePosePool::new(1);
    let mut output = None;
    let end = 60 + shot.tick;
    let speech = shot.speech.as_ref().map(|s| s.cue()).transpose()?;
    let heading = f64::from(shot.heading_deg.to_radians());
    for tick in 0..=end {
        let t = f64::from(tick) / 60.;
        let distance = t * shot.speed;
        let along = distance - f64::from(end) * shot.speed / 60.;
        let mut agent = player_body(
            lib,
            [
                f64::from(shot.center_x()) + along * heading.sin(),
                0.,
                along * heading.cos(),
            ],
            heading,
            shot.speed,
            distance / 1.43,
            t,
        )
        .context("missing verified body")?;
        agent.flags = 0;
        agent.model = model;
        agent.scale = lib.meta.model_scale(model) as f32;
        let request = LiveHeroRequest {
            citizen_key: 42,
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
            pose_override: None,
        };
        if let Some(cue) = speech
            && tick + 12 >= end
        {
            pool.set_speech_viseme(request.citizen_key, cue);
        }
        let (frame, _) = pool.evaluate(lib, &[request], t, |_, _| 0.);
        if tick == end {
            output = Some((agent, frame));
        }
    }
    let (agent, mut frame) = output.context("empty pose")?;
    if let Some(control) = &shot.diagnostic_weights {
        control.apply(&mut frame)?;
    }
    ensure!(
        frame.instances.len() == 1 && !frame.live_bones.is_empty(),
        "no live pose"
    );
    Ok((agent, frame))
}

fn camera(lib: &Library, model: u32, shot: &Shot, aspect: f32) -> Result<Camera> {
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
    let focus = Vec3::new(
        shot.center_x() + forward * heading.sin(),
        target,
        forward * heading.cos(),
    );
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
    let overlays = args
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
    fs::create_dir_all(&out)?;
    fs::copy(&file, out.join("session.json"))?;
    if spec.surface_only {
        ensure!(
            passes.len() == 1 && passes[0].is_none(),
            "surface audit uses no renderer"
        );
        for person in &spec.subjects {
            let lib = person.library()?;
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
        let lib = person.library()?;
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
                let cam = camera(&lib, model, shot, spec.width as f32 / spec.height as f32)?;
                let (agent, frame) = pose(&lib, shot, model)?;
                renderer.look.set_time_of_day(shot.hour);
                let light = shot.lamp();
                let lamps = light.as_slice();
                let count = renderer.look.sky.set_lamps(&ctx.queue, lamps);
                ensure!(count == lamps.len(), "failed to install street light");
                let mut sky = renderer.look.sky.options();
                sky.lights = !lamps.is_empty();
                sky.weather = eo_render::sky::WeatherMode::Preset(if shot.overcast {
                    eo_sky::Kind::Overcast
                } else {
                    eo_sky::Kind::Clear
                });
                renderer.look.set_sky_options(sky);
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
                let rgba = target.render(&ctx, &renderer, &cam)?;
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
                    "live_motion": spec.live_motion, "heading_deg": shot.heading_deg,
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
                receipt["probes"] = json!({
                    "scene_captures":[scene_before.captures,scene_after.captures],
                    "scene_faces":scene_after.faces.saturating_sub(scene_before.faces),
                    "local_captures":[local_before,local_after],
                    "lead_in_shots":LEAD_IN,"prepass":6,"accumulation":8,
                });
                receipt["lighting"] = json!({
                    "hd_head":!spec.atlas_only,
                    "soft_shadows":renderer.look.options.soft_shadows,
                    "screen_gi":renderer.look.options.screen_gi,
                    "ao_albedo":renderer.look.options.ao_albedo,
                    "dome_env":renderer.look.options.dome_env,
                });
                receipt["facial_controls"] = json!({
                    "input": if shot.speech.is_some() {"speech"} else if shot.diagnostic_weights.is_some() {"diagnostic"} else {"live"},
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
