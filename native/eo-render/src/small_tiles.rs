//! `--small-tiles` / `--no-small-tiles` (off): passes whose work falls on few tiles are drawn in
//! tiles of 16 by 16 pixels.
//!
//! One GPU core takes a tile, 32 by 32 pixels unless a pass asks for smaller ones. A head of hair,
//! skin, glass or a few cars cover few of them, so some cores shade for milliseconds while the
//! others wait. Small tiles share the same fragments over four times as many cores. Every pixel's
//! fragments keep their order and their bits.
//!
//! The table holds the passes that got faster in the game. Shadow maps and the virtual sun pages
//! got slower (each tile costs a little, and their fragments are cheap); the city's faces and the
//! velocity passes stayed the same.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--small-tiles", "--no-small-tiles"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

macro_rules! passes {
    ($($label:literal),* $(,)?) => {
        &[$(($label, concat!($label, " [small-tiles]"))),*]
    };
}

/// The passes, each with its label as wgpu-hal looks for it (`SMALL_TILES_LABEL_MARK`).
const PASSES: &[(&str, &str)] = passes![
    "hero-strands-dom-depth",
    "hero-strands-dom-accum",
    "water",
    "people-hero-sss-mask",
    "people-hero-fur-and-fringe-post",
    "city-rest",
    "city-late",
    "agents-contact",
    "Nanite hardware visibility",
];

/// The label of the render pass `pass` in this frame. The lab's `small_tiles` picks passes by bit
/// in the table's order, the first is 1.
pub(crate) fn label(pass: &'static str) -> &'static str {
    let picked = wanted();
    let listed = PASSES.iter().enumerate().find(|(_, (plain, _))| *plain == pass);
    listed.filter(|(i, _)| picked >> i & 1 == 1).map_or(pass, |(_, (_, marked))| marked)
}

fn wanted() -> u32 {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_some_and(|a| a == SWITCHES[0]));
    #[cfg(test)]
    if let Some(asked) = ASKED.get() {
        return asked;
    }
    crate::lab::toggle_u32("small_tiles", if on { u32::MAX } else { 0 })
}

#[cfg(test)]
thread_local! {
    pub(crate) static ASKED: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_tiles_mark_only_the_picked_passes() {
        ASKED.set(Some(0b100));
        assert_eq!(label("water"), "water [small-tiles]");
        assert_eq!(label("city-rest"), "city-rest");
        ASKED.set(Some(u32::MAX));
        assert!(PASSES.iter().all(|(plain, marked)| label(plain) == *marked));
        #[cfg(target_vendor = "apple")]
        assert!(PASSES.iter().all(|(_, marked)| marked.contains(wgpu_hal::metal::SMALL_TILES_LABEL_MARK)));
        assert_eq!(label("post"), "post");
        ASKED.set(Some(0));
        assert!(PASSES.iter().all(|(plain, _)| label(plain) == *plain));
        assert!(accepts("--small-tiles") && accepts("--no-small-tiles") && !accepts("--small-tile"));
    }

    /// Each listed pass, and no other, asks for its label.
    #[test]
    fn small_tiles_table_is_the_passes_that_ask() {
        fn read(dir: &std::path::Path, asked: &mut std::collections::BTreeSet<String>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    read(&path, asked);
                } else if path.extension().is_some_and(|e| e == "rs") && !path.ends_with("small_tiles.rs") {
                    let text = std::fs::read_to_string(&path).unwrap();
                    asked.extend(text.split("small_tiles::label(\"").skip(1).map(|rest| rest.split('"').next().unwrap().to_owned()));
                }
            }
        }
        let mut asked = Default::default();
        read(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")), &mut asked);
        assert_eq!(asked, PASSES.iter().map(|(plain, _)| (*plain).to_owned()).collect());
    }
}
