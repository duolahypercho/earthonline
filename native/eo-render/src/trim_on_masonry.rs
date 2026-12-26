//! `--trim-on-masonry`: stone trim belongs to stone, brick and concrete walls.
//!
//! The trim sheets (`--trim-sheets`, trim_sheet.wgsl) put a granite base, a limestone course
//! every 3.65 m and a cast coping on every city wall, whatever it is made of. A house of painted
//! stucco or of wood has none of them. With this switch the wall's own finish decides (cc0.wgsl
//! `trim_wears`): painted stucco, plaster, wood siding and shingles keep their plain face,
//! masonry keeps its trim. Of a kit building only a wall
//! of brick, block, stone or concrete (`cc0::stone_wall`) at least one course high wears it: not
//! its doors, casings, garage hood or concrete steps. The grooves between precast cladding panels
//! follow the same rule.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--trim-on-masonry", "--no-trim-on-masonry"];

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

/// The switch, or the lab's toggle `trim_on_masonry` in a running engine.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    crate::lab::toggle_bool("trim_on_masonry", on())
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_on_masonry_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-trim-on-masonry", "--trim-on-masonry"].into_iter()));
        assert!(!requested(["--trim-on-masonry", "--no-trim-on-masonry"].into_iter()));
    }
}
