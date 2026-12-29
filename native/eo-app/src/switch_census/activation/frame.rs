//! Startup requests. Only the selected adapter can confirm which draw
//! capabilities it offers, and only the running loaders can report cache hits.
use super::{Args, Values, last_switch_in};

pub(super) fn apply(args: &Args, raw: &[String], values: &mut Values) {
    let cache = crate::cache_dir(args).is_some();
    let hzb = values.get("cluster-hzb") == Some(&true)
        && last_switch_in(raw, "cluster-geometry") != Some(false);
    let clusters = crate::cluster_scene::cook_requested(args, hzb);
    let perf = &args.perf;
    let lighting = &args.look.lighting;
    let asked = |name: &str| last_switch_in(raw, name) == Some(true);
    let allows = |flag: &str| !raw.iter().any(|s| s == flag);
    let play_look = crate::play::look_by_default(raw, asked("play") && allows("--bench"));
    let mut on = false;
    let mut off = false;
    let mut toggle = false;
    for (i, word) in raw.iter().enumerate() {
        use crate::flags::{Action, ControlKind};
        if let Ok(Some((ControlKind::Action(action), _))) =
            crate::flags::parse_control(word, raw.get(i + 1).map(String::as_str))
        {
            match action {
                Action::On => on = true,
                Action::Off => off = true,
                Action::Toggle => toggle = true,
            }
        }
    }
    let (precise, visibility) = crate::models::cache_options(
        args.look.radiance_cache, lighting.rt_gi, lighting.path_trace,
        lighting.pt_restir_di && args.look.rt_local_lights, |name| last_switch_in(raw, name),
    );
    let icb = values.get("icb-draws") == Some(&true);
    let ranges = allows("--no-gg3-perf") && allows("--no-gg3");
    // An occlusion run returns its own verdict before any frame limits run.
    let timed = args.bench && !perf.occlusion_check;
    for &flag in crate::flags::RENDERER_KILLS {
        values.insert(flag.trim_start_matches("--no-").into(), allows(flag));
    }
    let probe = args.look.facade & eo_render::facade::RUN_PROBE != 0;
    let truth = eo_look::light_truth::LightTruth::from_args(raw);
    let scene_lights = args.look.radiance_cache || args.look.restir_di || lighting.pt_restir_di
        || lighting.sharc || lighting.path_trace;
    let options = [
        ("flags-on", on),
        ("flags-off", off),
        ("flags-toggle", toggle),
        ("look", args.look.look.is_cinematic()),
        ("play-look", play_look),
        ("play-round3", play_look && asked("play-round3")),
        ("capture", args.capture),
        ("one-cascade", perf.one_cascade.is_some()),
        ("shots", asked("shots")),
        ("clip", asked("clip")),
        ("view-detail", perf.view_detail.enabled),
        ("photo-mode", allows("--no-photo-mode")),
        ("capture-lock", asked("capture-lock")),
        ("sync-capture", asked("sync-capture")),
        ("scene-cards", asked("scene-cards")),
        ("scale-card", asked("scale-card")),
        ("switch-report", asked("switch-report")),
        ("player-stance", crate::player_stance_from_args(raw)),
        ("parked-occupants", asked("parked-occupants")),
        ("steer-slew", last_switch_in(raw, "steer-slew") != Some(false)),
        ("cladding-flood", last_switch_in(raw, "cladding-flood") != Some(false)),
        ("sensor-noise", eo_render::sensor_noise::in_args(raw)),
        ("uv0-maps", crate::uv0_maps_enabled_in(raw)),
        ("atlas2", args.look.facade & eo_render::facade::RUN_ATLAS2 != 0),
        ("rt-dynamic-lights", eo_render::rt_dynamic_lights::resolve_rt_dynamic_lights(
            raw, scene_lights, args.look.rt_local_lights,
        )),
        ("rt-screen-trace", eo_render::rt_gi::resolve_rt_screen_trace(raw, lighting.rt_gi)),
        ("prop-far-shadow", args.look.nature & eo_render::look::NATURE_PROP_FAR != 0),
        ("visible-bounce", crate::models::visible_bounce(args, |name| last_switch_in(raw, name))),
        ("light-balance", crate::quality::photoreal_light_balance(raw, args.look.photoreal)),
        ("shade-fix", crate::quality::photoreal_shade_fix(raw, args.look.photoreal)),
        ("real-sun", truth.real_sun),
        ("true-dark", truth.true_dark),
        ("one-lux-scale", truth.one_lux_scale),
        ("luminance-view", truth.luminance_view),
        ("palm-leaf-light", truth.palm_leaf_light),
        ("lamp-glow", last_switch_in(raw, "lamp-glow") != Some(false)),
        ("cinematic-surfaces", asked("cinematic-surfaces") && allows("--no-cinematic-surfaces")),
        ("probe", probe),
        ("probe-defer", probe && args.look.facade & eo_render::facade::RUN_PROBE_DEFER != 0),
        ("cache", cache),
        ("cache-precision", precise),
        ("cache-visibility", visibility),
        ("gg3-perf", ranges),
        ("draw-ranges", ranges && allows("--no-draw-ranges")),
        ("icb-colour-draws", icb && asked("icb-colour-draws")),
        ("icb-ray-draws", icb && asked("icb-ray-draws")),
        ("model-lods", asked("model-lods")),
        ("traced-near-hits", asked("traced-near-hits")),
        ("traced-cache-any-hit", asked("traced-cache-any-hit")),
        ("underground-cull", allows(eo_render::sky::UndergroundCull::SWITCH)),
        ("pbr-maps-cache", cache && !args.no_pbr_maps_cache),
        ("street-world-cache", cache && !args.no_street_world_cache),
        ("structures-cache", cache && crate::structures::cache_use(args).read),
        ("lawn-blades-cache", cache && crate::lawn_cache_use(args).read),
        ("cluster-cache", cache && clusters && last_switch_in(raw, "cluster-cache") != Some(false)),
        ("indirect-count", !args.no_indirect_count),
        ("count-emulation", !args.no_count_emulation),
        ("occlusion", perf.occlusion),
        ("upload-ring", perf.upload_ring),
        ("thread-priority", perf.thread_priority),
        ("submit-pacing", perf.submit_pacing),
        ("vsync", crate::display::present_mode(args) == eo_render::wgpu::PresentMode::AutoVsync),
        ("settle-pace", args.bench && !raw.iter().any(|s| s == "--play") && perf.settle_pace),
        ("check-budget", timed && args.check_budget),
        ("check-max", timed && perf.check_max),
        ("occlusion-check", args.bench && perf.occlusion_check),
        ("photo-bench", timed && raw.iter().any(|s| s == "--photo-bench")),
    ];
    values.extend(options.into_iter().map(|(name, on)| (name.to_owned(), on)));
}
