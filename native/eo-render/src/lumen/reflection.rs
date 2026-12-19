//! Launch request for the native opaque reflection path. An active
//! reflection pass and ray-query support are independent prerequisites.
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

pub const LUMEN_REFLECTION_SWITCHES: [&str; 2] = ["--lumen-reflections", "--no-lumen-reflections"];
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

pub(super) fn shader(mut body: String) -> String {
    if !opaque_enabled() {
        return body.replace("/* lr:legacy */ ", "");
    }
    body = body
        .replace("// lr:opaque ", "")
        .replace("/* lr:legacy */", "!lumen_opaque &&");
    body.push_str(crate::wgsl!("reflection_weight.wgsl"));
    body.push_str(crate::wgsl!("reflection_math.wgsl"));
    body.push_str(crate::wgsl!("reflection.wgsl"));
    if crate::rt_gi::lumen_screen_trace_enabled() {
        body = body.replace("// lr:screen ", "");
        body.push_str(&crate::rt_gi::lumen::screen::shader(true));
    }
    body
}

#[cfg(test)]
#[path = "reflection_tests.rs"]
mod tests;
