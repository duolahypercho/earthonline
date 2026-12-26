//! `--hex-weight-skip` (off by default): a cell of the hex tiling (cc0.wgsl `cc0_hex_tap`) that
//! weighs exactly nothing is not read. Lab toggle `hex_weight_skip` (0 or 1), with the switch.
//!
//! A cell's share is `max(height + 1.45 w - top, 0)` with `top` 0.16 under the best of the three.
//! The cell of the largest weight is read first; `top` is at least that cell's sum less 0.16. A
//! cell whose sum stays at or under that even at the scan's largest height has share 0 whatever
//! its texels say, so none of its maps is read. The largest height of each scan is taken from its
//! BC7 blocks when it loads (eo-assets `bc7`), a step of 1/255 added, and kept after the rows of
//! `cc0_layers` as what it is short of 1: a row nobody wrote says 1.
pub const SWITCHES: [&str; 2] = ["--hex-weight-skip", "--no-hex-weight-skip"];

/// The bit of the frame's CC0 switches (cc0.rs `RUN_*`; 10 and 11 are the planet ground's).
pub const RUN_HEX_SKIP: u32 = 1 << 12;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Whether the switch is on the command line: the shaders then hold the path.
pub fn asked() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        crate::facade::last_switch(&args, "--hex-weight-skip", "--no-hex-weight-skip")
    })
}

/// The frame's bit.
pub(crate) fn run_bit() -> u32 {
    if asked() && crate::lab::toggle_bool("hex_weight_skip", true) { RUN_HEX_SKIP } else { 0 }
}

/// The word of the rows after `cc0_layers` for a scan whose largest height is `most`.
pub(crate) fn short_of_one(most: f32) -> f32 {
    if most.is_finite() { 1.0 - (most + 1.0 / 255.0).clamp(0.0, 1.0) } else { 0.0 }
}

#[cfg(test)]
mod tests;
