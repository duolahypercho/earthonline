//! `--lawn-depth-first`: the blades' depth goes in before their colour.
//!
//! The blade shader can discard (the leaf margins), so the GPU cannot remove
//! hidden blades itself and every blade behind the front one is lit. Here the
//! blades are drawn twice: first coverage and depth only, then the unchanged
//! colour draw, whose depth test now rejects the hidden fragments before the
//! lighting runs.
//!
//! The first draw lies a little behind the surface (`city_solid::BIAS`), so the
//! nearest blade still passes `Greater` and writes the final depth, and of two
//! at one depth the first drawn stays: the same fragments win as without it.
//! Both take their positions from one `@invariant` vertex function.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--lawn-depth-first", "--no-lawn-depth-first"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--lawn-depth-first" => true,
        "--no-lawn-depth-first" => false,
        _ => on,
    })
}

/// Whether the renderers made from now on draw the depth first; by default the command line's.
static ON: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ON.get_or_init(|| AtomicBool::new(requested(std::env::args())))
}

pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests.
pub fn set_on(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// Built with the switch on, and in the lab, where the toggle turns it on and off.
pub(super) fn wanted() -> bool {
    on() || crate::lab::enabled()
}

/// Whether this frame draws the depth first (lab toggle `lawn_depth_first`).
pub(super) fn drawing() -> bool {
    crate::lab::toggle_bool("lawn_depth_first", on())
}

/// The depth draws so far.
pub(super) static DRAWS: AtomicU64 = AtomicU64::new(0);

/// How many times a blade list's depth went in first.
pub fn draws() -> u64 {
    DRAWS.load(Ordering::Relaxed)
}

pub(super) const FRAGMENT: &str = "lawn_fs_depth";

/// The blade module `src` with an invariant position and the depth draw's
/// fragment entry. Its one test is the colour draw's (`grass_cut` is what
/// `lb_shade` gives no alpha).
pub(super) fn source(src: &str) -> String {
    const POSITION: &str = "struct LbOut {\n    @builtin(position) clip: vec4<f32>,";
    assert_eq!(src.matches(POSITION).count(), 1, "the blades' vertex output has another form");
    let src = src.replacen(POSITION, "struct LbOut {\n    @builtin(position) @invariant clip: vec4<f32>,", 1);
    format!(
        "{src}\n@fragment\nfn {FRAGMENT}(in: LbOut) -> @location(0) vec4<f32> {{\n    if (grass_cut(in.blade, in.extra)) {{ discard; }}\n    return vec4<f32>(0.0);\n}}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lawn_depth_first_follows_the_last_switch() {
        let [on, off] = SWITCHES;
        assert!(accepts(on) && accepts(off) && !accepts("--lawn"));
        assert!(!requested(["--play"].iter()));
        assert!(requested([off, on].iter()));
        assert!(!requested([on, off].iter()));
    }
}
