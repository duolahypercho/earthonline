//! (`--no-indirect-validation`) Who checks the arguments of indirect draws.
//!
//! wgpu's own check, on by default, puts a compute pass before every render pass that draws
//! indirectly. It copies the arguments into a buffer that the passes of an encoder share and
//! empties those that leave a bound buffer. Metal orders passes by whole buffers, so each such
//! pass waits for the draws before it, and the next draws wait for it: passes with nothing
//! else in common run one after another.
//!
//! Every argument this renderer writes is a copy of a range that was checked when its geometry
//! was uploaded. `vendor/wgpu-hal/src/metal/indirect_check.rs` looks at all of them as they are
//! drawn, by wgpu's rules, with `EO_CHECK_INDIRECT=1` or the lab toggle `check_indirect`.

/// The pair eo-app accepts. The last one given wins.
pub const SWITCHES: [&str; 2] = ["--indirect-validation", "--no-indirect-validation"];

/// Once a frame: the lab toggle `check_indirect`.
pub(crate) fn frame() {
    #[cfg(target_vendor = "apple")]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static ON: AtomicBool = AtomicBool::new(false);
        let on = crate::lab::toggle_bool("check_indirect", false);
        if ON.swap(on, Ordering::Relaxed) != on {
            wgpu_hal::metal::set_indirect_check(on);
        }
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests;
