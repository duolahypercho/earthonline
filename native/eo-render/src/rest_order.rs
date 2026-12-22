//! `--rest-far-last`: in the pass after the lighting composite (or the one city
//! pass without traced light), the far layer and the far trees are drawn after the near things instead of before them.
//!
//! Both can discard, so the GPU rejects their hidden fragments only against
//! depth that is already there. Drawn first, they are lit behind the leaves,
//! rocks and blades that then cover them.
//!
//! They stay ahead of everything that blends without writing depth (the agents'
//! ground patches and hair): those must find the far surfaces already drawn. A
//! frame that draws the ocean's life keeps the old order, for its sediment.
//! Where two groups meet at exactly one depth the first drawn stays, so only
//! there can the two orders differ.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--rest-far-last", "--no-rest-far-last"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--rest-far-last" => true,
        "--no-rest-far-last" => false,
        _ => on,
    })
}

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

/// Whether this frame draws the far surfaces late (lab toggle `rest_far_last`).
pub(crate) fn far_last() -> bool {
    crate::lab::toggle_bool("rest_far_last", on())
}

pub(crate) static DRAWS: AtomicU64 = AtomicU64::new(0);

/// The passes that drew the far surfaces late, so far.
pub fn draws() -> u64 {
    DRAWS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rest_far_last_follows_the_last_switch() {
        let [on, off] = SWITCHES;
        assert!(accepts(on) && accepts(off) && !accepts("--rest"));
        assert!(!requested(["--play"].iter()));
        assert!(requested([off, on].iter()));
        assert!(!requested([on, off].iter()));
    }
}
