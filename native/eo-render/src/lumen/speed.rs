//! Launch experiments that keep the picture. Each is off by default and has a
//! lab toggle, so a running engine can time the old and new pass in turn.
use super::super::process_args;

pub const PROBE_CULL_SWITCHES: [&str; 2] = ["--lumen-probe-cull", "--no-lumen-probe-cull"];
const PROBE_CULL_TOGGLE: &str = "lumen_probe_cull";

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
    }
}
