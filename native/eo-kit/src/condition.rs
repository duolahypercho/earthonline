//! (`--wall-condition`, off by default) One building's condition: what has
//! happened to its walls, as a small seeded record. `wall_marks.rs` draws it
//! from the building's own plan; eo-render `street_life.rs` asks it whether a
//! home's wall may carry graffiti.
//!
//! Every tunable is in the `knobs!` list below and nowhere else, so that a
//! shared settings system can answer for them (`KNOBS`, `Knobs::set`). The
//! game reads the defaults today, at launch: the marks are cooked into the kit
//! tiles. No default is measured; each is INFERRED from the look of the walls
//! in the team's reference photos (refs/REFS.md, "b. Close stucco").

use crate::rng::Rng;
use std::sync::OnceLock;

/// Bump when what is drawn or a default changes (names the kit tile cache folder).
pub const VERSION: u32 = 1;

/// One tunable: its name, unit, range and default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knob {
    pub name: &'static str,
    pub unit: &'static str,
    pub min: f64,
    pub max: f64,
    pub default: f64,
}

macro_rules! knobs {
    ($($(#[doc = $doc:literal])* $name:ident: $unit:literal, $lo:literal ..= $hi:literal, $def:literal;)*) => {
        /// The tunables' values.
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct Knobs {
            $($(#[doc = $doc])* pub $name: f64,)*
        }

        impl Default for Knobs {
            fn default() -> Knobs {
                Knobs { $($name: $def,)* }
            }
        }

        pub const KNOBS: &[Knob] = &[$(Knob { name: stringify!($name), unit: $unit, min: $lo, max: $hi, default: $def },)*];

        impl Knobs {
            /// Set a tunable by name, held to its range; false for an unknown name.
            pub fn set(&mut self, name: &str, v: f64) -> bool {
                match name {
                    $(stringify!($name) => self.$name = v.clamp($lo, $hi),)*
                    _ => return false,
                }
                true
            }
        }
    };
}

knobs! {
    /// Darkening at the middle of a dirt run, a house's mean.
    run_strength: "share", 0.0..=0.6, 0.26;
    /// Chance that one end of a sill has a run.
    run_share: "share", 0.0..=1.0, 0.6;
    /// A run's mean length (each 0.5-1.5 of it).
    run_length_m: "m", 0.05..=1.2, 0.42;
    /// A run's mean width under a sill end (each 0.6-1.4 of it).
    run_width_m: "m", 0.02..=0.2, 0.06;
    /// How far rust tints the wall at the middle of its run.
    rust_strength: "share", 0.0..=0.8, 0.45;
    /// A rust run's mean length (each 0.5-1.5 of it).
    rust_length_m: "m", 0.05..=0.8, 0.26;
    /// Most repaint patches on one front (each house draws 0 to this).
    patches_max: "count", 0.0..=3.0, 3.0;
    /// A patch's mean width (each 0.5-1.4 of it).
    patch_size_m: "m", 0.2..=1.5, 0.6;
    /// How much lighter or darker than the wall a patch is painted.
    patch_contrast: "share", 0.0..=0.2, 0.07;
    /// Chance that a house has a torn peel beside one window.
    peel_share: "share", 0.0..=1.0, 0.3;
    /// A peel's width.
    peel_size_m: "m", 0.08..=0.6, 0.28;
    /// Darkening of the dirt line at the wall's foot, a house's middle value
    /// (houses draw 0.2 to 2 times it, most of them low).
    foot_strength: "share", 0.0..=0.3, 0.16;
    /// The dirt line's mean height.
    foot_height_m: "m", 0.02..=0.4, 0.11;
    /// Contrast of the patches, peel and foot line on the mid rung (near is 1, far none).
    mid_rung_strength: "share", 0.0..=1.0, 0.5;
    /// Share of homes whose walls may carry graffiti and posters.
    home_graffiti_share: "share", 0.0..=1.0, 0.0;
}

/// What one building's walls have been through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Condition {
    pub seed: u32,
    /// Darkening of its dirt runs.
    pub run: f64,
    /// Darkening of the dirt line at its foot.
    pub foot: f64,
    /// Tint of its rust runs.
    pub rust: f64,
    /// Repaint patches on its front.
    pub patches: u32,
    pub peel: bool,
    /// A home whose walls may be tagged (only asked for homes).
    pub home_graffiti: bool,
}

impl Condition {
    pub fn of(seed: u32, k: &Knobs) -> Condition {
        let mut r = Rng::new(&format!("{seed}|wall-condition"));
        let run = (k.run_strength * (0.4 + 1.2 * r.next())).min(0.6);
        let foot = k.foot_strength * (0.2 + 1.8 * r.next().powi(2));
        let rust = (k.rust_strength * (0.5 + r.next())).min(0.8);
        let max = k.patches_max.round().max(0.0);
        // (fewer patches more often: the square leans the draw to none)
        let patches = (r.next().powf(1.5) * (max + 1.0)).floor().min(max) as u32;
        let peel = r.next() < k.peel_share;
        let home_graffiti = r.next() < k.home_graffiti_share;
        Condition { seed, run, foot, rust, patches, peel, home_graffiti }
    }
}

fn last_of(args: impl Iterator<Item = String>) -> bool {
    args.fold(false, |on, a| match a.as_str() {
        "--wall-condition" => true,
        "--no-wall-condition" => false,
        _ => on,
    })
}

/// `--wall-condition` / `--no-wall-condition` (the last wins; neither: off). Never while a
/// region package's buildings are cooked: their digests are of walls without wear.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !crate::pcg::package::active()
        && ASKED.get().unwrap_or_else(|| *ON.get_or_init(|| last_of(std::env::args_os().filter_map(|a| a.into_string().ok()))))
}

thread_local! {
    static ASKED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `run` with the switch as given, on this thread: a building pinned by its digest is cooked
/// without the live city's wear.
pub fn with<T>(on: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ASKED.set(self.0);
        }
    }
    let _restore = Restore(ASKED.replace(Some(on)));
    run()
}

/// What the switch adds to the kit tile cache key (empty when off: the key is unchanged).
pub fn cache_tag() -> String {
    tag_for(enabled())
}

pub fn tag_for(on: bool) -> String {
    if on { format!("wall-condition-v{VERSION}") } else { String::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_seed_gives_the_same_record() {
        let k = Knobs::default();
        let mut patches = [0u32; 4];
        let mut peels = 0;
        for seed in 0..2000u32 {
            let c = Condition::of(seed, &k);
            assert_eq!(c, Condition::of(seed, &k));
            patches[c.patches as usize] += 1;
            peels += c.peel as u32;
            assert!(!c.home_graffiti, "no home is tagged by default");
        }
        assert!(patches.iter().all(|&n| n > 0), "{patches:?}");
        assert!(peels > 0 && peels < 1000, "{peels}");
        assert_ne!(Condition::of(1, &k), Condition::of(2, &k));
    }

    #[test]
    fn every_knob_has_a_unit_a_range_and_a_default_inside_it() {
        let mut k = Knobs::default();
        for n in KNOBS {
            assert!(!n.unit.is_empty() && n.min <= n.default && n.default <= n.max, "{n:?}");
            assert!(k.set(n.name, n.default));
        }
        assert_eq!(k, Knobs::default());
        assert!(k.set("run_share", 9.0));
        assert_eq!(k.run_share, 1.0);
        assert!(!k.set("nothing", 1.0));
    }

    #[test]
    fn off_unless_asked_for_and_the_last_switch_wins() {
        let of = |a: &[&str]| last_of(a.iter().map(|s| s.to_string()));
        assert!(!of(&[]));
        assert!(of(&["--wall-condition"]));
        assert!(!of(&["--wall-condition", "--no-wall-condition"]));
        assert!(tag_for(false).is_empty());
        assert_eq!(tag_for(true), format!("wall-condition-v{VERSION}"));
        assert!(!enabled() && cache_tag().is_empty());
        with(true, || {
            assert!(enabled());
            with(false, || assert!(!enabled()));
            assert!(enabled());
        });
        assert!(!enabled());
    }
}
