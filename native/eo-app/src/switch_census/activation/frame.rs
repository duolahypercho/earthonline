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
        ("ao-chain", asked("ao-chain")),
        ("fast-ray-structures", asked("fast-ray-structures")),
        ("trusted-loops", asked("trusted-loops")),
        ("drop-replaced-light", asked("drop-replaced-light")),
        ("idle-lamp-maps-rest", asked("idle-lamp-maps-rest")),
        ("keep-sun-pages", asked("keep-sun-pages")),
        ("shadow-draw-bounds", asked("shadow-draw-bounds")),
        ("light-field-link-history", asked("light-field-link-history")),
        ("light-samples", asked("light-samples")),
        ("probe-aim-rays", asked("probe-aim-rays")),
        ("stable-shadows", asked("stable-shadows")),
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
