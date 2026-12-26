//! `--reflect-read-only` (off by default): the Lumen reflection trace skips the
//! rays whose own value the composite never reads: a wall under a roof rougher
//! than its limit keeps the raster environment (rt_composite.wgsl
//! `rc_skip_refl`), a rule the trace applies itself only without Lumen.
//!
//! Not the same picture: `lr_resolve` lends a wall's ray to floor pixels near
//! it, so floors at a wall's foot change. A ray is skipped only when all four
//! pixels of its block are such a wall, well inside the sealed volume.
//!
//! Lab toggle `reflect_read_only` (only in a launch with the switch): 0 off,
//! 2 skip (the launch's value). 1, "only rays nobody borrows", is not built:
//! it needs a pass of its own and saves about a tenth of 2.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static ASKED: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ASKED.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(crate::facade::last_switch(&args, "--reflect-read-only", "--no-reflect-read-only"))
    })
}

pub fn accepts(arg: &str) -> bool {
    arg == "--reflect-read-only" || arg == "--no-reflect-read-only"
}

pub fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    cell().load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) The switch for this thread alone, inside `body`: other tests compose the
/// reflection's text at the same time.
#[cfg(test)]
pub(crate) fn with_asked<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) { FORCED.set(self.0); }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

/// Overrides the command line, for tests (before the pipelines are made).
pub fn set_asked(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// The shader's `rr.gates.x` this frame.
pub(crate) fn mode() -> u32 {
    if asked() { crate::lab::toggle_u32("reflect_read_only", 2) } else { 0 }
}

/// The trace's indoor wall rule in the Lumen variant (`/* ro:wall */`), and the
/// switch's own lines (`// ro:on `) when it is asked for.
pub(crate) fn shader(body: String) -> String {
    if asked() {
        body.replace("// ro:on ", "").replace("/* ro:wall */", "(!lumen_opaque || rr_read_only(px, hc_r_lim, iv_tr.seal_sky)) &&")
    } else {
        body.replace("/* ro:wall */", "!lumen_opaque &&")
    }
}
