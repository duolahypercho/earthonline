//! Launch experiments that keep the picture. Each is off by default and has a
//! lab toggle, so a running engine can time the old and new pass in turn.
use super::super::process_args;

pub const PROBE_CULL_SWITCHES: [&str; 2] = ["--lumen-probe-cull", "--no-lumen-probe-cull"];
const PROBE_CULL_TOGGLE: &str = "lumen_probe_cull";
pub const FALLBACK_LIST_SWITCHES: [&str; 2] = ["--lumen-fallback-list", "--no-lumen-fallback-list"];
const FALLBACK_LIST_TOGGLE: &str = "lumen_fallback_list";
pub const HIT_CACHE_SWITCHES: [&str; 2] = ["--lumen-hit-cache", "--no-lumen-hit-cache"];
const HIT_CACHE_TOGGLE: &str = "lumen_hit_cache";
pub const HIT_REGIONS_SWITCHES: [&str; 2] = ["--hit-cache-regions", "--no-hit-cache-regions"];
const HIT_REGIONS_TOGGLE: &str = "hit_cache_regions";
pub const LIST_ONCE_SWITCHES: [&str; 2] = ["--lumen-list-once", "--no-lumen-list-once"];
const LIST_ONCE_TOGGLE: &str = "lumen_list_once";
pub const PROBE_SHARE_SWITCHES: [&str; 2] = ["--lumen-probe-share", "--no-lumen-probe-share"];
const PROBE_SHARE_TOGGLE: &str = "lumen_probe_share";
pub const REFLECT_WAVES_SWITCHES: [&str; 2] = ["--reflect-waves", "--no-reflect-waves"];
const REFLECT_WAVES_TOGGLE: &str = "reflect_waves";
pub const REFLECT_HIT_CACHE_SWITCHES: [&str; 2] = ["--reflect-hit-cache", "--no-reflect-hit-cache"];
const REFLECT_HIT_CACHE_TOGGLE: &str = "reflect_hit_cache";

fn selected(pair: [&str; 2], args: &[String]) -> bool {
    crate::facade::last_switch(args, pair[0], pair[1])
}

/// Whether the room light brings the hits' cells: asked for, and the cells not refused by name.
fn brought_by_rooms(rooms: bool, args: &[String]) -> bool {
    rooms && !args.iter().any(|a| a == HIT_CACHE_SWITCHES[1])
}

/// The same launch choice as the real pipeline, before any live overrides.
pub fn hit_cache_in(args: &[String]) -> bool {
    selected(HIT_CACHE_SWITCHES, args) || brought_by_rooms(crate::rooms_traced_light::asked_in(args), args)
}

#[cfg(test)]
thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_experiments<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) { SCOPED.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(SCOPED.with(|s| s.replace(Some(on))));
    body()
}

#[cfg(test)]
thread_local! { static HIT_REGIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// (tests) Build and run `--hit-cache-regions` inside `body`.
#[cfg(test)]
pub(crate) fn with_hit_regions<R>(body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { HIT_REGIONS.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(HIT_REGIONS.with(|s| s.replace(true)));
    body()
}

#[cfg(test)]
thread_local! { static LIST_ONCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// (tests) Build and run `--lumen-list-once` inside `body`.
#[cfg(test)]
pub(crate) fn with_list_once<R>(body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { LIST_ONCE.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(LIST_ONCE.with(|s| s.replace(true)));
    body()
}

#[cfg(test)]
thread_local! { static PROBE_SHARE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// (tests) Build and run `--lumen-probe-share` inside `body`.
#[cfg(test)]
pub(crate) fn with_probe_share<R>(body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { PROBE_SHARE.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(PROBE_SHARE.with(|s| s.replace(true)));
    body()
}

/// An experiment's pipelines are built when its switch is on, or in the lab,
/// where the toggle can turn them on later. `launched` is the toggle's default.
#[derive(Clone, Copy)]
pub(crate) struct Experiment {
    launched: bool,
    toggle: &'static str,
}

impl Experiment {
    fn new(pair: [&str; 2], toggle: &'static str) -> Self {
        #[allow(unused_mut)]
        let mut launched = selected(pair, process_args());
        #[cfg(test)]
        if let Some(value) = SCOPED.with(std::cell::Cell::get) { launched = value; }
        Self { launched, toggle }
    }

    pub(crate) fn probe_cull() -> Self {
        Self::new(["--lumen-probe-cull", "--no-lumen-probe-cull"], PROBE_CULL_TOGGLE)
    }

    pub(crate) fn fallback_list() -> Self {
        Self::new(["--lumen-fallback-list", "--no-lumen-fallback-list"], FALLBACK_LIST_TOGGLE)
    }

    /// (`--lumen-adaptive-probes`) changes the picture a little, so tests name
    /// it on their own.
    pub(crate) fn adaptive_probes() -> Self {
        #[allow(unused_mut)]
        let mut it = Self::new(["--lumen-adaptive-probes", "--no-lumen-adaptive-probes"], super::adaptive::TOGGLE);
        #[cfg(test)]
        { it.launched = super::adaptive::test_on(); }
        it
    }

    /// (`--hit-cache-regions`) a cube of the world tells its cells that the light changed.
    pub(crate) fn hit_regions() -> Self {
        #[allow(unused_mut)]
        let mut it = Self::new(HIT_REGIONS_SWITCHES, HIT_REGIONS_TOGGLE);
        // Tests name it on their own.
        #[cfg(test)]
        { it.launched = HIT_REGIONS.with(std::cell::Cell::get); }
        it
    }

    /// (`--lumen-list-once`) the listed receivers' guide lobes, once a receiver.
    pub(crate) fn list_once() -> Self {
        #[allow(unused_mut)]
        let mut it = Self::new(LIST_ONCE_SWITCHES, LIST_ONCE_TOGGLE);
        // Tests name it on their own.
        #[cfg(test)]
        { it.launched = LIST_ONCE.with(std::cell::Cell::get); }
        it
    }

    /// (`--lumen-probe-share`) the listing pass reads each probe once a group.
    pub(crate) fn probe_share() -> Self {
        #[allow(unused_mut)]
        let mut it = Self::new(PROBE_SHARE_SWITCHES, PROBE_SHARE_TOGGLE);
        // Tests name it on their own.
        #[cfg(test)]
        { it.launched = PROBE_SHARE.with(std::cell::Cell::get); }
        it
    }

    /// (`--radiance-motion-moving-only`) the motion guard over moving instances.
    pub(crate) fn motion_guard() -> Self {
        Self::new(super::motion_guard::SWITCHES, super::motion_guard::TOGGLE)
    }

    pub(crate) fn reflect_waves() -> Self {
        Self::new(["--reflect-waves", "--no-reflect-waves"], REFLECT_WAVES_TOGGLE)
    }

    /// `--rooms-by-traced-light` takes a room's fixed light away and counts on these cells for every
    /// bounce after the first, so it brings them (`--no-lumen-hit-cache` still refuses).
    pub(crate) fn hit_cache() -> Self {
        #[allow(unused_mut)]
        let mut it = Self::cells(["--lumen-hit-cache", "--no-lumen-hit-cache"], HIT_CACHE_TOGGLE);
        #[cfg(not(test))]
        { it.launched |= brought_by_rooms(crate::rooms_traced_light::asked(), process_args()); }
        it
    }

    pub(crate) fn reflect_hit_cache() -> Self { Self::cells(["--reflect-hit-cache", "--no-reflect-hit-cache"], REFLECT_HIT_CACHE_TOGGLE) }

    /// These two change the picture a little. Tests name them on their own.
    fn cells(pair: [&str; 2], toggle: &'static str) -> Self {
        #[allow(unused_mut)]
        let mut it = Self::new(pair, toggle);
        #[cfg(test)]
        { it.launched = super::hit_cache::test_mode().is_some(); }
        it
    }

    pub(crate) fn build(self) -> bool {
        self.launched || crate::lab::enabled()
    }

    pub(crate) fn active(self) -> bool {
        crate::lab::toggle_bool(self.toggle, self.launched)
    }

    /// Named at the launch. What keeps another feature out asks this or
    /// `active`: `build` is true of every experiment in a lab process.
    pub(crate) fn launched(self) -> bool {
        self.launched
    }
}

/// Replace the one occurrence of `old`, which the assembled source must have.
fn swap(source: &mut String, old: &str, new: &str) {
    assert_eq!(source.matches(old).count(), 1, "Lumen experiment boundary: {old}");
    *source = source.replacen(old, new, 1);
}

/// The probe trace that skips the directions no receiver of the probe reads.
pub(crate) fn culled_trace(mut source: String) -> String {
    swap(&mut source, "fn rt_trace(@builtin(global_invocation_id) gid: vec3<u32>) {\n",
        "fn rt_trace(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lp_lane: u32) {\n    lp_cull_mask(gid.xy / 8u, lp_lane);\n");
    swap(&mut source, "    let d = lp_direction(gid.xy % 8u);\n",
        "    if (!lp_cull_read(lp_lane)) { textureStore(rt_out_a, hp, vec4f(0.)); return; }\n    let d = lp_direction(gid.xy % 8u);\n");
    source.push_str(&crate::thin_cloth::cull(crate::wgsl!("probe_cull.wgsl")));
    super::probe_filter::appended(super::jitter::appended(source))
}

const RECEIVER: &str = "    if (vd > 0. && lp_receiver(px, hp, c.xyz, n, vd)) { return; }\n";

pub(super) fn list_declarations() -> (&'static str, &'static str) {
    crate::wgsl!("fallback_list.wgsl").split_once("// fallback:defer").expect("fallback list parts")
}

/// The integrate pass that lists a refused receiver instead of integrating it.
pub(crate) fn deferring_integrate(mut source: String) -> String {
    swap(&mut source, RECEIVER, &format!("{RECEIVER}    lp_defer(hp);\n    return;\n"));
    let (list, defer) = list_declarations();
    source.push_str(list);
    source.push_str(defer);
    source
}

/// The listed receivers: the same body from the same pixel, so the same seeds
/// and inputs. The first dispatch has already written their donor support.
pub(crate) fn fallback_integrate(mut source: String) -> String {
    swap(&mut source, "@compute @workgroup_size(8, 8)\nfn rt_trace(@builtin(global_invocation_id) gid: vec3<u32>) {\n",
        "@compute @workgroup_size(64)\nfn rt_fallback(@builtin(global_invocation_id) item: vec3<u32>) {\n    if (item.x >= atomicLoad(&lp_list.count)) { return; }\n    let listed = lp_list.items[item.x];\n    let gid = vec3u(listed & 0xffffu, listed >> 16u, 0u);\n");
    swap(&mut source, "    lp_prepare(gid.xy);\n", "");
    swap(&mut source, "    textureStore(lp_support_out, hp, vec4f(0.));\n", "");
    swap(&mut source, RECEIVER, "");
    hoist(&mut source, "let escape = rt_escape(world);", "lp_escape", "escape");
    hoist(&mut source, "let hc_in_iv = smoothstep(0.05, 0.35, rt_iv_eval(world).weight);", "lp_house_weight", "hc_in_iv");
    source.push_str(list_declarations().0);
    source
}

/// Compute a value that depends only on the receiver once, before the eight
/// proposals, where the permutation computes it at all.
fn hoist(source: &mut String, statement: &str, held: &str, name: &str) {
    if !source.contains(statement) { return; }
    let value = statement.split_once(" = ").expect("a let statement").1;
    swap(source, statement, &format!("let {name} = {held};"));
    swap(source, "    for (var multi_index = 0u;", &format!("    let {held} = {value}\n    for (var multi_index = 0u;"));
}

#[cfg(test)]
#[path = "speed_tests.rs"]
pub(crate) mod gpu;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_light_supplies_the_hit_cache_unless_explicitly_overridden() {
        let enabled = |args: &[&str]| hit_cache_in(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>());
        assert!(!enabled(&[]));
        assert!(enabled(&["--interior-light"]));
        assert!(!enabled(&["--interior-light", "--no-rooms-by-traced-light"]));
        assert!(enabled(&["--no-interior-light", "--rooms-by-traced-light"]));
        assert!(!enabled(&["--interior-light", "--no-lumen-hit-cache"]));
        assert!(enabled(&["--no-rooms-by-traced-light", "--lumen-hit-cache"]));
    }

    /// Both rewrites find their boundaries and give valid modules in the
    /// permutations a launch can assemble, the cache receiver included.
    #[test]
    fn lumen_experiment_sources_validate_in_launch_permutations() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::radiance_cache::with_lumen_radiance_cache;
        use crate::rt_gi;
        use wgpu::naga;
        let validate = |source: &str, entry: &str| {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
            assert!(module.entry_points.iter().any(|e| e.name == entry), "{entry}");
        };
        let base = ShaderFeatures { rt_gi: true, ..ShaderFeatures::NONE };
        let play = ShaderFeatures {
            radiance_cache: true, light_field: true, rt_refine: true, surface_lighting: true,
            dynamic_lighting: true, enclosed_light: true, interior_pbr: true, interior_volumes: true,
            underwater_gi_atten: true, hybrid_reflect: true, supermarket: true, source_lighting: true,
            rt_interior_emitters: true, ..base
        };
        let house = ShaderFeatures { house_cycles_pbr: true, ..play };
        for features in [base, play, house] {
            for on in [false, true] {
                with_shader_features(features, || rt_gi::with_lumen_screen_probes(true, || {
                    rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(on, || {
                        rt_gi::with_lumen_screen_trace(on, || rt_gi::with_lumen_surface_cache(on, || {
                            rt_gi::with_lumen_radiosity(on, || with_lumen_radiance_cache(on, || {
                                crate::rt_gi::lumen::isolated::with_test_samples(true, || {
                                    validate(&culled_trace(rt_gi::lumen_source(true, false)), "rt_trace");
                                    let integrate = rt_gi::lumen_source(false, false);
                                    validate(&deferring_integrate(integrate.clone()), "rt_trace");
                                    validate(&fallback_integrate(integrate), "rt_fallback");
                                })
                            }))
                        }))
                    }))
                }));
            }
        }
    }

    #[test]
    fn the_room_light_brings_the_cells_that_carry_its_later_bounces() {
        assert!(brought_by_rooms(true, &["--rooms-by-traced-light".into()]));
        assert!(!brought_by_rooms(true, &["--rooms-by-traced-light".into(), "--no-lumen-hit-cache".into()]));
        assert!(!brought_by_rooms(false, &[]));
    }

    #[test]
    fn lumen_experiment_switches_are_off_until_named() {
        let [on, off] = PROBE_CULL_SWITCHES.map(str::to_owned);
        assert!(!selected(PROBE_CULL_SWITCHES, &["--lumen".into()]));
        assert!(selected(PROBE_CULL_SWITCHES, &[off.clone(), on.clone()]));
        assert!(!selected(PROBE_CULL_SWITCHES, &[on, off]));
        assert!(!selected(FALLBACK_LIST_SWITCHES, &["--lumen-isolated-gather".into()]));
        assert!(selected(FALLBACK_LIST_SWITCHES, &[FALLBACK_LIST_SWITCHES[0].into()]));
        assert!(!selected(super::super::adaptive::SWITCHES, &["--lumen-fallback-list".into()]));
        let [on, off] = HIT_CACHE_SWITCHES.map(str::to_owned);
        assert!(!selected(HIT_CACHE_SWITCHES, &["--ray-waves".into()]));
        assert!(selected(HIT_CACHE_SWITCHES, &[off.clone(), on.clone()]));
        assert!(!selected(HIT_CACHE_SWITCHES, &[on, off]));
        let [on, off] = REFLECT_HIT_CACHE_SWITCHES.map(str::to_owned);
        assert!(!selected(REFLECT_HIT_CACHE_SWITCHES, &["--lumen-hit-cache".into(), "--reflect-waves".into()]));
        assert!(selected(REFLECT_HIT_CACHE_SWITCHES, &[off.clone(), on.clone()]));
        assert!(!selected(REFLECT_HIT_CACHE_SWITCHES, &[on, off]));
        let [on, off] = REFLECT_WAVES_SWITCHES.map(str::to_owned);
        assert!(!selected(REFLECT_WAVES_SWITCHES, &["--ray-waves".into()]));
        assert!(selected(REFLECT_WAVES_SWITCHES, &[off.clone(), on.clone()]));
        assert!(!selected(REFLECT_WAVES_SWITCHES, &[on, off]));
    }
}
