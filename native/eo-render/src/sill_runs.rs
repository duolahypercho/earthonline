//! `--runs-from-sills`: a run of dirty water hangs from something that sheds water.
//!
//! Four effects draw vertical runs at the rhythm of the storeys, a sill there or not: the age model
//! under every 3.65 m, the decals' scanned leak in cells of 1.85 m under the same lines, and the
//! facade's wash under every 3.25 m, on the kit's walls that carry no mark and on the Blender
//! buildings. On a blind side wall or a sheltered cheek they begin at nothing. With the switch
//! their text is left out (age_model.wgsl, cc0.wgsl, facade_age.wgsl). What stays is drawn from a
//! cause: under each recorded sill and at its ends, under the coping, where it sheds its water, and
//! at a metal fixing. It names no building and no place.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--runs-from-sills", "--no-runs-from-sills"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The switch, or the lab's toggle `runs_from_sills` in a running engine.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    crate::lab::toggle_bool("runs_from_sills", on())
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    // (its shader text is built and checked with the foot's: foot_dirt_tests.rs)
    #[test]
    fn runs_from_sills_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-runs-from-sills", "--runs-from-sills"].into_iter()));
        assert!(!requested(["--runs-from-sills", "--no-runs-from-sills"].into_iter()));
    }
}
