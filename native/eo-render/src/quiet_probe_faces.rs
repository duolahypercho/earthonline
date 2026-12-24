//! `--quiet-probe-faces`: a reflection probe's face asks for no texture pages.
//!
//! A probe's cube (probe.rs, probe_grid.rs) is drawn a face a frame with the city's shader, and
//! that shader adds its virtual texture page requests to a buffer. A Metal fragment function that
//! writes a buffer runs for every fragment, the ones behind other surfaces included, so a face
//! shades each layer of the city it looks at: 12,653 objects and 51 ms for one 128 px face in a
//! saved underground frame, 1.5 ms without the requests.
//!
//! The colour is the same for the same resident pages. The requests were of little use: a face's
//! texel covers 1/64 of its distance, so past about a metre it wants a level of the pinned tail,
//! which is always resident. A finer page that only a probe looked at is no longer streamed in.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--quiet-probe-faces", "--no-quiet-probe-faces"];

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

/// What the faces drawn now use: the launch switch, or the lab's `quiet_probe_faces` over it
/// (a lab builds both face shaders).
pub fn active() -> bool {
    crate::lab::toggle_bool("quiet_probe_faces", on())
}

/// The face's shader without its page requests; as it is if it has none.
pub(crate) fn source(src: String) -> String {
    if src.contains(crate::virtual_texture::specialization::WRITES) { crate::virtual_texture::specialization::no_feedback(src) } else { src }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_probe_faces_follow_the_last_switch() {
        assert!(!requested(["--play"].iter()));
        assert!(requested([SWITCHES[0]].iter()));
        assert!(!requested(SWITCHES.iter()));
        assert!(requested([SWITCHES[1], SWITCHES[0]].iter()));
        assert!(!accepts("--quiet-probe"));
    }

    #[test]
    fn a_quiet_face_differs_by_its_page_requests_alone() {
        let whole = format!("a\n{}\nb", crate::virtual_texture::specialization::WRITES);
        assert_eq!(source(whole), "a\n\nb");
        assert_eq!(source("no table".into()), "no table");
    }
}
