//! `--probe-share-rest` (off): a receiver keeps the probes it sees.
//!
//! The gather refuses a receiver when the ray to any probe of nonzero weight is blocked
//! (probe_visibility.wgsl `lp_supported`), and then traces eight rays for it. On the recorded
//! frames most such receivers lie on a wall beside an object, with a probe on their own wall
//! that they see. With the switch a blocked probe loses its own weight only (probe_rest.wgsl).
//!
//! The lab's `probe_share_rest` picks the rule while a game runs: 0 as it was, 1 no ray and no
//! weight for a probe under 2^-20 of the weight, 2 also the blocked ones drop out when the open
//! ones hold `probe_rest_min` (0..1, default 0.5) of the weight. A lab builds the shader that
//! can do all three; a launch without the switch or a lab builds the text of before.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--probe-share-rest", "--no-probe-share-rest"];
/// The share of the weight the open probes must hold. On three recorded frames 79, 83 and 65 %
/// of the refused receivers reach it, and 81, 85 and 67 % reach a quarter: little is bought
/// below a half.
const LEAST: f32 = 0.5;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// (tests) `body` with the shader built, or not.
#[cfg(test)]
pub(crate) fn with_built<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let before = FORCED.with(|f| f.replace(Some(on)));
    let out = body();
    FORCED.with(|f| f.set(before));
    out
}

fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    on() || crate::lab::enabled()
}

/// The rule of this frame: the toggle, else the launch switch's.
pub fn mode() -> u32 {
    crate::lab::toggle_u32("probe_share_rest", if on() { 2 } else { 0 }).min(2)
}

fn least() -> f32 {
    crate::lab::toggle("probe_rest_min").and_then(|v| v.trim().parse().ok()).filter(|v: &f32| (0.0..=1.0).contains(v)).unwrap_or(LEAST)
}

/// What the shader reads as `rt.jitter.z`: mode * 2 + T (probe_rest.wgsl `lp_rest_code`).
pub(crate) fn code() -> f32 {
    code_of(mode(), least())
}

fn code_of(mode: u32, least: f32) -> f32 {
    if mode == 0 { 0.0 } else { 2.0 * mode as f32 + least }
}

/// `fn name(` to its closing brace at the start of a line.
fn function(source: &str, header: &str) -> std::ops::Range<usize> {
    let from = source.find(header).unwrap_or_else(|| panic!("no {header}"));
    let to = from + source[from..].find("\n}\n").expect("the function's end") + 3;
    from..to
}

fn swap(source: &mut String, old: &str, new: &str) {
    crate::rt_waves::swap(source, old, new);
}

/// The guard (probe_visibility.wgsl) and the integrate source with the rule in; as they are
/// where it is not built.
pub(crate) fn apply(guard: &mut String, integration: &mut String) {
    if !built() {
        return;
    }
    let old = function(guard, "fn lp_supported(");
    guard.replace_range(old, "");
    swap(guard, "stencil.weights > vec4f(0.));", "lp_used(stencil).weights > vec4f(0.));");
    swap(integration, "lp_integral(stencil, n,", "lp_integral(lp_used(stencil), n,");
    guard.push_str(crate::wgsl!("probe_rest.wgsl"));
    guard.push_str("fn lp_rest_code() -> f32 { return rt.jitter.z; }\n");
}

/// The uniform's field, where the moving directions have not put it in.
pub(crate) fn field(mut source: String) -> String {
    // (the sky's uniform has a `jitter` too: only the gather's own end tells)
    const END: &str = "    size: vec4<u32>,\n};";
    if source.contains("fn lp_rest_code(") && source.contains(END) {
        swap(&mut source, END, "    size: vec4<u32>,\n    jitter: vec4<f32>,\n};");
    }
    source
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_share_rest_follows_the_last_switch_and_codes_the_rule() {
        assert!(!requested(["--play"].iter()));
        assert!(requested([SWITCHES[0]].iter()));
        assert!(!requested(SWITCHES.iter()));
        assert!(!accepts("--probe-share"));
        for (mode, least) in [(1, 0.5), (2, 0.0), (2, 0.5), (2, 1.0)] {
            let code = code_of(mode, least);
            assert_eq!((code * 0.5) as u32, mode);
            assert_eq!(code - 2.0 * mode as f32, least);
        }
        assert_eq!(code_of(0, 0.5), 0.0);
    }

    #[test]
    fn probe_share_rest_unbuilt_is_the_old_text_and_every_form_validates() {
        let sources = || [(true, false), (false, false)].map(|(trace, inspect)| crate::rt_gi::lumen_source(trace, inspect));
        crate::look::with_shader_features(crate::look::ShaderFeatures { rt_gi: true, rt_reflect: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE }, || {
            crate::rt_gi::with_lumen_screen_probes(true, || crate::rt_gi::with_lumen_probe_visibility(true, || crate::rt_gi::with_lumen_screen_trace(true, || {
                let (before, after) = (with_built(false, sources), with_built(true, sources));
                assert!(!before[1].contains("lp_rest_code"));
                let receiver = &after[1];
                assert!(receiver.contains("fn lp_rest_code()") && receiver.contains("lp_integral(lp_used(stencil), n,"));
                assert_eq!(receiver.matches("fn lp_supported(").count(), 1);
                assert!(receiver.contains("size: vec4<u32>,\n    jitter: vec4<f32>,\n};"));
                for src in &after {
                    crate::cache_visibility_test::validate(src);
                }
                // the listing with the probes read once a group keeps its anchors
                with_built(true, || {
                    crate::cache_visibility_test::validate(&crate::rt_gi::lumen::probe_share::source(receiver));
                });
            })))
        });
    }
}
