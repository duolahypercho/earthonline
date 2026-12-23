//! `--strand-small-tiles` / `--no-strand-small-tiles` (off): the strands' deep opacity map in
//! tiles of 16 by 16 pixels.
//!
//! The map is 384 pixels wide and a head fills a quarter of it, so a dozen tiles of the usual
//! size take more than a million ribbon triangles in each of the map's two passes while most of
//! the GPU waits. Small tiles share them over four times as many cores. A texel's densities are
//! still added in the same order, so the map is the same to the bit.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--strand-small-tiles", "--no-strand-small-tiles"];

/// The labels of the map's depth and density passes. wgpu-hal looks for the mark
/// (`SMALL_TILES_LABEL_MARK`).
pub(super) fn labels() -> [&'static str; 2] {
    if wanted() {
        ["hero-strands-dom-depth [small-tiles]", "hero-strands-dom-accum [small-tiles]"]
    } else {
        ["hero-strands-dom-depth", "hero-strands-dom-accum"]
    }
}

/// Whether this frame's map is drawn so: the lab's `strand_small_tiles` picks while it is set.
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::args().filter(|a| SWITCHES.contains(&a.as_str())).last().is_some_and(|a| a == SWITCHES[0]));
    #[cfg(test)]
    if let Some(asked) = tests::ASKED.get() {
        return asked;
    }
    crate::lab::toggle_bool("strand_small_tiles", on)
}

#[cfg(test)]
mod tests;
