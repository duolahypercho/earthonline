//! `--indoor-finish`: the weather, the street's dirt and the stone trim stay outdoors.
//!
//! The city's walls take rain streaks, splash, ground dirt and stone courses by their kind and
//! their height over the ground. None of it asks on which side of a wall a surface is, so a room
//! got a granite base and rain streaks. A surface that faces the inside of an interior volume
//! (interior_volumes.rs) sealed from the sky takes none of them: no rain falls there. The rule
//! knows no building and no place. The volume is looked up once a fragment (draw.wgsl
//! `ivf_look`), and the bounds test in front of it ends the look-up out in the street.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--indoor-finish", "--no-indoor-finish"];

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

/// The switch, or the lab's toggle `indoor_finish` in a running engine.
pub(crate) fn wanted() -> bool {
    crate::lab::toggle_bool("indoor_finish", on())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indoor_finish_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-indoor-finish", "--indoor-finish"].into_iter()));
        assert!(!requested(["--indoor-finish", "--no-indoor-finish"].into_iter()));
    }
}
