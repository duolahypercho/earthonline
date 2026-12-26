//! `--seamless-detail`: the close-range grain (`--detail-layer`) repeats without a visible border.
//!
//! A detail tile's grain fades out at its border. Flat grain is lighter than the rest, so every
//! repeat drew a thin light line on near walls, floors and trim. With this switch each tile is
//! cooked to run on into itself (eo-assets cc0.rs `cook_detail_cached_with_options`). It is read
//! when the tiles are cooked, at the start; there is nothing to toggle in a running engine.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--seamless-detail", "--no-seamless-detail"];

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seamless_detail_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-seamless-detail", "--seamless-detail"].into_iter()));
        assert!(!requested(["--seamless-detail", "--no-seamless-detail"].into_iter()));
    }
}
