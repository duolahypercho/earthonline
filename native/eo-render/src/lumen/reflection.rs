//! Launch request for the native opaque reflection path. An active
//! reflection pass and ray-query support are independent prerequisites.
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

static REQUEST: AtomicBool = AtomicBool::new(false);
thread_local! {static OVERRIDE:Cell<Option<bool>>=const{Cell::new(None)};}

pub fn set_lumen_reflections(on: bool) {
    REQUEST.store(on, Ordering::Relaxed)
}

pub fn lumen_reflections_enabled() -> bool {
    OVERRIDE.get().unwrap_or_else(|| REQUEST.load(Ordering::Relaxed))
}

pub fn with_lumen_reflections<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.set(self.0);
        }
    }
    let _scope = Restore(OVERRIDE.replace(Some(on)));
    body()
}

pub(crate) fn opaque_enabled() -> bool {
    let f = crate::look::shader_features();
    lumen_reflections_enabled() && f.rt_reflect && !f.pt_specular
}

const HORIZON_ON: &str = "--lumen-reflection-hemisphere";
const HORIZON_OFF: &str = "--no-lumen-reflection-hemisphere";
pub const HEMISPHERE_SWITCHES: [&str; 2] = [HORIZON_ON, HORIZON_OFF];

fn hemisphere_requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| match arg.as_str() {
        HORIZON_ON => Some(true),
        HORIZON_OFF => Some(false),
        _ => None,
    }).unwrap_or(false)
}

pub(super) fn hemisphere_active() -> bool {
    opaque_enabled() && hemisphere_requested(crate::rt_gi::process_args())
        && (!crate::lab::enabled() || crate::lab::toggle_bool("lr_hemisphere", true))
}

// Keep the licensed resolve unchanged on disk. Apply the shared receiver
// class before gathering, then the optional horizon after parallax correction.
fn resolve_shader(hemisphere: bool) -> String {
    let mut body = String::new();
    body.push_str(crate::wgsl!("reflection.wgsl"));
    let mut before = |anchor: &str, guard: &str| {
        assert_eq!(body.matches(anchor).count(), 1, "missing or ambiguous resolve anchor {anchor}");
        body.insert_str(body.find(anchor).unwrap(), guard);
    };
    // The direction samples are half resolution. A crossing person's rays
    // must stay on that class even when both materials share a tangent plane.
    before("    let seed = vec2u(", "    let raw = textureLoad(rr_gb_n, px, 0);\n");
    before("        let s = textureLoad(rr_in_a, neighbor", r#"        if (textureLoad(rr_gb_n, neighbor * 2, 0).a != raw.a) { continue; }
"#);
    if !hemisphere { return body; }
    before("    let seed = vec2u(", r#"    // The sea uses its geometric horizon independently of wave slope.
    var horizon = g.xyz;
    if (lk_regional_view()) {
        // (a pane's length holds bits of its direction, look_common.wgsl `lk_pane_pack`)
        if (raw.a < 0.85 && rr_is_sea(raw.xyz * 2. - 1.)) {
            horizon = rr_sea_up((origin + rr.cam.xyz).xz);
        }
    }
"#);
    before("        let dir = lr_to_neighbor(", r#"        if (any(neighbor != hp)) {
            let contact = delta + r.xyz * min(s.a, center.a);
            if (!(dot(horizon, contact) > 0.)) { continue; }
        }
"#);
    body
}

pub(super) fn shader(mut body: String, hemisphere: bool) -> String {
    if !opaque_enabled() {
        return body.replace("/* lr:legacy */ ", "").replace("/* ro:wall */ ", "");
    }
    body = crate::reflect_read_only::shader(body)
        .replace("// lr:opaque ", "")
        .replace("/* lr:legacy */", "!lumen_opaque &&");
    body.push_str(crate::wgsl!("reflection_weight.wgsl"));
    body.push_str(crate::wgsl!("reflection_math.wgsl"));
    body.push_str(&resolve_shader(hemisphere));
    if crate::rt_gi::lumen_screen_trace_enabled() {
        body = body.replace("// lr:screen ", "");
        body.push_str(&crate::rt_gi::lumen::screen::shader(true));
    }
    body
}

#[cfg(test)]
#[path = "reflection_tests.rs"]
mod tests;
