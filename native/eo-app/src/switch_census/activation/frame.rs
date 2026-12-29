//! Startup requests. Only the selected adapter can confirm which draw
//! capabilities it offers, and only the running loaders can report cache hits.
use super::{Args, Values, last_switch_in};

pub(super) fn apply(args: &Args, raw: &[String], values: &mut Values) {
    let cache = crate::cache_dir(args).is_some();
    let hzb = values.get("cluster-hzb") == Some(&true)
        && last_switch_in(raw, "cluster-geometry") != Some(false);
    let clusters = crate::cluster_scene::cook_requested(args, hzb);
    let perf = &args.perf;
    // An occlusion run returns its own verdict before any frame limits run.
    let timed = args.bench && !perf.occlusion_check;
    let options = [
        ("cache", cache),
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
