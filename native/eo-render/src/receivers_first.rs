//! `--receivers-first`: with `--city-bins`, the opaque props, cars and people that take traced
//! light are drawn before the city's materials instead of after them.
//!
//! The city's depth is whole before its materials are drawn (`city-faces`), so these meet the
//! same depth in either order. Drawn first, the pixels they cover are never lit as street or
//! wall: at a kerb with parked cars that is every second pixel of the street.
//!
//! The materials' depth test has some play (city_bins.rs `bin_pipeline`), so where a thing lies
//! within microns before the city (a tyre's line on the road) the city can show instead of it.
//! A texture page that only covered pixels would need is no longer asked for.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub const SWITCHES: [&str; 2] = ["--receivers-first", "--no-receivers-first"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| if accepts(arg.as_ref()) { arg.as_ref() == SWITCHES[0] } else { on })
}

static ON: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ON.get_or_init(|| AtomicBool::new(requested(std::env::args())))
}

/// Whether this frame draws them first (lab toggle `receivers_first`).
pub fn on() -> bool {
    crate::lab::toggle_bool("receivers_first", cell().load(Ordering::Relaxed))
}

/// Overrides the command line, for tests.
pub fn set_on(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receivers_first_is_off_until_named() {
        for (line, want) in [
            (vec![], false),
            (vec!["--city-bins"], false),
            (vec!["--receivers-first"], true),
            (vec!["--receivers-first", "--no-receivers-first"], false),
            (vec!["--no-receivers-first", "--receivers-first"], true),
        ] {
            assert_eq!(requested(line.iter()), want, "{line:?}");
        }
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--receivers"));
    }
}
