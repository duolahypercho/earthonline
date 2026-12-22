//! Launch experiments that keep the picture. Each is off by default and has a
//! lab toggle, so a running engine can time the old and new pass in turn.
use super::super::process_args;

pub const PROBE_CULL_SWITCHES: [&str; 2] = ["--lumen-probe-cull", "--no-lumen-probe-cull"];
const PROBE_CULL_TOGGLE: &str = "lumen_probe_cull";
pub const FALLBACK_LIST_SWITCHES: [&str; 2] = ["--lumen-fallback-list", "--no-lumen-fallback-list"];
const FALLBACK_LIST_TOGGLE: &str = "lumen_fallback_list";

fn selected(pair: [&str; 2], args: &[String]) -> bool {
    args.iter().rev().find_map(|a| pair.contains(&a.as_str()).then(|| a == pair[0])).unwrap_or(false)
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
        Self::new(PROBE_CULL_SWITCHES, PROBE_CULL_TOGGLE)
    }

    pub(crate) fn fallback_list() -> Self {
        Self::new(FALLBACK_LIST_SWITCHES, FALLBACK_LIST_TOGGLE)
    }

    pub(crate) fn build(self) -> bool {
        self.launched || crate::lab::enabled()
    }

    pub(crate) fn active(self) -> bool {
        crate::lab::toggle_bool(self.toggle, self.launched)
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
    source.push_str(crate::wgsl!("probe_cull.wgsl"));
    source
}

const RECEIVER: &str = "    if (vd > 0. && lp_receiver(px, hp, c.xyz, n, vd)) { return; }\n";

fn list_declarations() -> (&'static str, &'static str) {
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
mod gpu;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_experiment_switches_are_off_until_named() {
        let [on, off] = PROBE_CULL_SWITCHES.map(str::to_owned);
        assert!(!selected(PROBE_CULL_SWITCHES, &["--lumen".into()]));
        assert!(selected(PROBE_CULL_SWITCHES, &[off.clone(), on.clone()]));
        assert!(!selected(PROBE_CULL_SWITCHES, &[on, off]));
        assert!(!selected(FALLBACK_LIST_SWITCHES, &["--lumen-isolated-gather".into()]));
        assert!(selected(FALLBACK_LIST_SWITCHES, &[FALLBACK_LIST_SWITCHES[0].into()]));
    }
}
