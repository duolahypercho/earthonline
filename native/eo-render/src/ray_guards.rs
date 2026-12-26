//! Two rays that are cheaper to not trace (both off by default).
//!
//! `--mirror-shell-late` (rt_mirror.rs): the skip of a ray's own copy of a car (`rm_own_shell`, up
//! to three short rays) runs only after the ray itself met something within its reach, and the ray
//! is then traced again from past the copy. Without it every smooth, near receiver asks first. The
//! same picture: the skip moves a ray only when the first thing in that reach is a vehicle's
//! triangle, vehicles are opaque geometry (rt_scene.rs), so the ray itself meets it too.
//!
//! `--leaf-query-cards-only` (`--glass-detail`): solid instances drop the leaf cards' mask bit, so
//! the window glass's leaf query (rt_reflect.wgsl `rr_leaf_hit`) walks the card twins alone. It
//! already stops at the main ray's hit; what differs is a surface the main ray stepped past (the
//! canopy gaps of `--photoreal`, 0.48 m), which no longer hides a leaf behind it.
//!
//! Lab toggles `mirror_shell_late` and `leaf_query_cards_only` (0 or 1; the shell's code is built
//! only in a launch with its switch, or in the lab).

use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub const SWITCHES: [&str; 4] = ["--mirror-shell-late", "--no-mirror-shell-late", "--leaf-query-cards-only", "--no-leaf-query-cards-only"];
const SHELL_TOGGLE: &str = "mirror_shell_late";
const CARDS_TOGGLE: &str = "leaf_query_cards_only";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn launched(args: &[String], on: &str, off: &str) -> bool {
    crate::facade::last_switch(args, on, off)
}

#[cfg(test)]
thread_local! {
    static SHELL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// (tests) `body` with the late shell test built and on.
#[cfg(test)]
pub(crate) fn with_shell_late<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { SHELL.set(self.0); }
    }
    let _restore = Restore(SHELL.replace(on));
    body()
}

fn shell_launched() -> bool {
    #[cfg(test)]
    { SHELL.get() }
    #[cfg(not(test))]
    {
        static ON: LazyLock<bool> = LazyLock::new(|| launched(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]));
        *ON
    }
}

/// Whether the shaders hold the late test.
pub(crate) fn shell_built() -> bool {
    shell_launched() || (!cfg!(test) && crate::lab::enabled())
}

/// Whether this frame uses it.
pub(crate) fn shell_late() -> bool {
    shell_built() && crate::lab::toggle_bool(SHELL_TOGGLE, shell_launched())
}

fn cards_only() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| launched(crate::rt_gi::process_args(), SWITCHES[2], SWITCHES[3]));
    crate::lab::toggle_bool(CARDS_TOGGLE, *ON)
}

/// A solid instance's mask: with the switch, without the leaf cards' bit.
fn solid_in(mask: u8, on: bool) -> u8 {
    if on { mask & crate::rt_scene::RT_MASK_SCENE as u8 } else { mask }
}

pub(crate) fn solid(mask: u8) -> u8 {
    solid_in(mask, cards_only())
}

/// Whether the leaf switch changed since it was last asked: the instances' masks have to be
/// written again.
pub(crate) fn masks_changed() -> bool {
    static LAST: AtomicBool = AtomicBool::new(false);
    let on = cards_only();
    LAST.swap(on, Ordering::Relaxed) != on
}

#[cfg(test)]
#[path = "ray_guards_tests.rs"]
mod tests;
