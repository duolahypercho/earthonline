//! A --shots camera that follows a scheduled run with the ordinary on-foot
//! player, camera collision and palette updates. No hand-placed character.
use super::*;
use crate::agents::PlayerVisual;
use anyhow::{Context, Result, ensure};
use eo_agents::library::Library;
use serde_json::{Value, json};

pub(crate) struct Still {
    pub view: CameraView,
    pub body: Vec<GpuAgent>,
    pub rows: Vec<[f32; 4]>,
    pub report: Value,
}

/// Inspect the same submitted frame that produced the pixels. The selected
/// options, the pipelines, and the live light lists describe different things.
pub(crate) fn rendering(
    ctx: &eo_render::GpuContext,
    r: &eo_render::Renderer,
    lib: &Library,
    eye: glam::Vec3,
) -> Result<Value> {
    let (rooms, lamps) = r.look.rail_light_counts();
    let positions = r.look.rail_light_positions();
    let (lights, clusters) = r.look.sky.lights_readback(ctx)?;
    let mut linked = vec![false; lights.len()];
    for &i in clusters.iter().flatten() {
        *linked
            .get_mut(i as usize)
            .context("unknown clustered light")? = true;
    }
    let (mut gathered, mut clustered, mut shadowed, mut peak) = (0, 0, 0, 0.0_f32);
    let mut shadow_candidates = 0;
    for (l, used) in lights.iter().zip(linked) {
        if l.intensity > 0.0 && l.range > 0.0 && positions.contains(&l.pos) {
            gathered += 1;
            shadow_candidates += i32::from(l.kind == 11);
            if used {
                clustered += 1;
                peak = peak.max(l.intensity);
                shadowed += i32::from(l.pad >= 1.);
            }
        }
    }
    let gpu = r
        .agents
        .get()
        .context("rail capture needs agent rendering")?;
    let scene = r.rt_scene();
    let (registered, built, triangles) = scene.map(|s| s.rail_static_counts()).unwrap_or_default();
    let mut fleet = 0;
    let mut traced = 0;
    for (id, model) in lib.models.iter().enumerate() {
        if eo_agents::rail::is_rolling_stock(model) {
            fleet += 1;
            traced += i32::from(scene.is_some_and(|s| gpu.model_ray_tracing(s, id as u32)));
        }
    }
    let opts = &r.look.options;
    let glass = gpu.rail_glass_report(ctx, eye)?;
    let trace = json!({
        "gi":r.rt_gi().map(|p|p.stats().json()),
        "reflections":r.rt_reflect().map(|p|p.stats().json()),
        "shadows":r.rt_shadow().map(|p|p.stats().json()),
    });
    Ok(json!({
        "requested": {"rail_cinema":opts.rail_cinema, "rail_rt":opts.rail_rt,
            "rail_finish":opts.rail_finish, "rail_lighting":opts.rail_lighting},
        "submitted_glass":glass, "ray_passes":trace,
        "rooms": rooms, "camera_in_enclosure":r.look.in_interior_volume(eye.into()),
        "practicals_registered":lamps, "gathered":gathered, "clustered":clustered,
        "shadow_candidates":shadow_candidates, "clustered_shadow_slots":shadowed, "clustered_peak":peak,
        "lamp_tiles":opts.lighting.shadowed_lamps(), "moving_shadows":opts.lighting.light_shadow_moving,
        "camera_in_vehicle":gpu.inside_train(eye), "compact":gpu.compact_pipeline_reason(),
        "reflection_shader":gpu.rail_reflection_shader(), "traced_glass_pipeline":gpu.rail_rt_ready(),
        "rt_scene_live":r.rt_scene_live(), "cars_loaded":fleet, "cars_registered_with_doors":traced,
        "track_cells_registered":registered,"track_cells_built":built,"track_triangles":triangles,
    }))
}

pub(crate) fn pose(
    network: &mut Network,
    lib: &Library,
    world: &mut CollisionWorld,
    spec: &Value,
    time: f64,
) -> Result<Still> {
    let fields = spec
        .as_object()
        .context("rail_passenger requires a line and optional first_person")?;
    ensure!(
        fields
            .keys()
            .all(|k| matches!(k.as_str(), "line" | "first_person")),
        "unknown rail_passenger field"
    );
    let line = spec["line"]
        .as_str()
        .context("rail_passenger.line is required")?;
    let first = fields
        .get("first_person")
        .map(|v| v.as_bool().context("first_person must be boolean"))
        .transpose()?
        .unwrap_or(false);
    ensure!(time.is_finite(), "invalid agent_sim_time_s");
    let begin = time - 29. * FIXED_STEP_S;
    let (id, frame) = network
        .initial(line, begin)
        .context("no scheduled train for this line at the requested time")?;
    let mut journey = Journey::new(None, true);
    let mut player = Player::new(frame.origin, frame.heading());
    player.pitch = 0.;
    let mut visual = PlayerVisual::default();
    visual.time = begin;
    journey.set_actor_height(visual.stature(lib));
    journey.attach(network, id, frame, None);
    let retained = network.retained;
    let mut body = vec![];
    let mut view = CameraView {
        eye: DVec3::ZERO,
        forward: DVec3::Z,
        fov_deg: 0.,
        roll: 0.,
        body_visible: false,
    };
    let mut complete = true;
    for step in 0..30 {
        let t = time - (29 - step) as f64 * FIXED_STEP_S;
        if !journey.advance(
            network,
            t,
            &mut player,
            world,
            &StepInput::default(),
            FIXED_STEP_S,
        ) {
            complete = false;
            break;
        }
        journey.lens(&player, first, &mut view);
        visual.set_rail_passenger(&journey);
        visual.set_bench_sit(journey.seat_pose(), 0.);
        body.clear();
        visual.instances(
            lib,
            &player,
            world,
            view.body_visible,
            FIXED_STEP_S,
            &mut body,
        );
    }
    network.retained = retained;
    ensure!(
        complete && journey.cabin(),
        "rail_passenger lost its train before the exposure"
    );
    body.retain(|p| p.flags & eo_agents::AGENT_PLAYER != 0);
    if view.body_visible {
        ensure!(
            body.len() == 1,
            "rail_passenger requires the installed player model"
        );
        ensure!(
            visual.rail_grip.is_none() || !visual.hero_rows.is_empty(),
            "rail_passenger hand needs the moving player rig"
        );
    }
    let report = json!({
        "line":line,"trip":id.trip,"car":id.car,"time_s":time,
        "eye":view.eye.to_array(),"forward":view.forward.to_array(),"fov_y_deg":view.fov_deg,
        "feet":player.character.feet().to_array(),"visible":view.body_visible,
        "actor":body.first().and_then(|p|lib.meta.model_names.get(p.model as usize)),
        "stature":visual.stature(lib),
        "grip":journey.rail_grip().map(|(p,w)|json!({"point":p.to_array(),"weight":w})),
    });
    Ok(Still {
        view,
        body,
        rows: visual.hero_rows,
        report,
    })
}
