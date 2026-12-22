//! Depth is tested before the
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
use std::borrow::Cow;

/// wgpu-hal's `metal::EARLY_TESTS_LABEL_MARK` (a test holds them equal).
pub const MARK: &str = "[early-tests]";

/// `label` for a shader module, with the mark if `marked`.
pub(crate) fn label(label: &str, marked: bool) -> Cow<'_, str> {
    if marked { Cow::Owned(format!("{label} {MARK}")) } else { Cow::Borrowed(label) }
}

#[cfg(test)]
#[path = "early_tests/tests.rs"]
mod tests;
