//! `--glass-early-tests`, `--cutout-early-tests`: depth is tested before the
//! fragment shader runs.
//!
//! Blended glass and cut-out leaves add their virtual texture page requests to a
//! buffer. A Metal fragment function that writes a buffer runs for every
//! fragment, the ones the depth test rejects included, so a pane behind a wall
//! or a leaf behind a leaf is shaded in full. A module whose label carries
//! [`MARK`] gets `[[early_fragment_tests]]` from the vendored Metal backend
//! (wgpu-hal `metal/early_tests.rs`), in pipelines that write no depth.
//!
//! The colour is the same: a fragment that fails the test cannot write it. Its
//! page requests are gone too, so what only hidden glass or leaves asked for is
//! no longer streamed in.

use std::borrow::Cow;
use std::sync::{Arc, Mutex, OnceLock};

/// wgpu-hal's `metal::EARLY_TESTS_LABEL_MARK` (a test holds them equal).
pub const MARK: &str = "[early-tests]";

pub const SWITCHES: [&str; 4] = ["--glass-early-tests", "--no-glass-early-tests", "--cutout-early-tests", "--no-cutout-early-tests"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>, on: &str, off: &str) -> bool {
    args.fold(false, |set, arg| match arg.as_ref() {
        a if a == on => true,
        a if a == off => false,
        _ => set,
    })
}

/// (`--glass-early-tests`) The blended glass of the city and of the agents.
pub(crate) fn glass_switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), SWITCHES[0], SWITCHES[1]))
}

/// (`--cutout-early-tests`) The cut-out leaves: their depth first, then one
/// shade a pixel.
pub(crate) fn cutout_switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), SWITCHES[2], SWITCHES[3]))
}

/// Whether this frame's glass draws with early tests (lab toggle
/// `glass_early_tests`).
pub(crate) fn glass() -> bool {
    crate::lab::toggle_bool("glass_early_tests", glass_switch())
}

/// Whether this frame's cut-out leaves draw by depth first and early tests (lab
/// toggle `cutout_early_tests`).
pub(crate) fn cutout() -> bool {
    crate::lab::toggle_bool("cutout_early_tests", cutout_switch())
}

/// `label` for a shader module, with the mark if `marked`.
pub(crate) fn label(label: &str, marked: bool) -> Cow<'_, str> {
    if marked { Cow::Owned(format!("{label} {MARK}")) } else { Cow::Borrowed(label) }
}

/// The most pairs kept: a lab rebuild adds a set and a rollback still finds the
/// old one.
const KEPT: usize = 64;

/// The glass pipelines built both ways, for the lab's toggle: each the one the
/// renderer holds (built as `--glass-early-tests` says) and its other form.
/// Empty outside the lab. A pipeline reloaded from disk has no pair and draws
/// as it was built.
#[derive(Clone, Default)]
pub(crate) struct GlassPairs(Arc<Mutex<Vec<(wgpu::RenderPipeline, wgpu::RenderPipeline)>>>);

impl GlassPairs {
    /// The pipeline `make(marked)` for the switch's setting and, in the lab,
    /// the other one kept beside it.
    pub(crate) fn build(&self, make: impl Fn(bool) -> wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        let on = glass_switch();
        let built = make(on);
        if crate::lab::enabled() {
            let other = make(!on);
            let mut pairs = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if pairs.len() == KEPT {
                pairs.remove(0);
            }
            pairs.push((built.clone(), other));
        }
        built
    }

    /// The pipeline this frame draws `built` with.
    pub(crate) fn pick(&self, built: &wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        if glass() != glass_switch() {
            let pairs = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, other)) = pairs.iter().find(|(b, _)| b == built) {
                return other.clone();
            }
        }
        built.clone()
    }
}

#[cfg(test)]
#[path = "early_tests/tests.rs"]
mod tests;
