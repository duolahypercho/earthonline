//! `--plain-stucco`: a stucco wall is one coat, without a groove at every storey.
//!
//! The plain stucco scan drew a dark joint across the whole wall every 3.15 m above its foot, on
//! every building, whatever stands there (cc0.wgsl). The stucco of a wood-framed row house is laid
//! on by hand from corner to corner: none of the 19 fronts photographed in the Sunset has such a
//! line, and where a newer wall has joints they frame its openings, not a fixed height. With the
//! switch that text is left out. The coat's tooth, its stains and its cracks stay.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--plain-stucco", "--no-plain-stucco"];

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

/// The switch, or the lab's toggle `plain_stucco` in a running engine.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    crate::lab::toggle_bool("plain_stucco", on())
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};
    use wgpu::naga;

    #[test]
    fn plain_stucco_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-plain-stucco", "--plain-stucco"].into_iter()));
        assert!(!requested(["--plain-stucco", "--no-plain-stucco"].into_iter()));
    }

    /// The switch takes one block out of the city's text and changes nothing else.
    #[test]
    fn only_the_storey_joint_leaves_the_stucco() {
        const FROM: &str = "            if (keep_j > 0.01 && world.y > bldg_base_y + 0.3) {\n                let dv = min(fsv, 1.0 - fsv) * 3.15;\n";
        let text = |on: bool| {
            FORCED.with(|f| f.set(Some(on)));
            let f = ShaderFeatures { aaa_buildings: look::AAA_ALL, ..ShaderFeatures::ALL };
            let built = look::with_shader_features(f, || look::city_shader_source_class(look::CITY_GENERAL));
            FORCED.with(|f| f.set(None));
            built
        };
        let (off, on) = (text(false), text(true));
        for (name, src) in [("off", &off), ("on", &on)] {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        }
        assert_eq!((off.matches(FROM).count(), on.matches(FROM).count()), (1, 0));
        let at = off.find(FROM).unwrap();
        let end = at + off[at..].find("\n            }\n").unwrap() + "\n            }\n".len();
        assert!(off[at..end].contains("micro_tn.y") && off[at..end].lines().count() < 16, "{}", &off[at..end]);
        assert!(format!("{}{}", &off[..at], &off[end..]) == on, "more than the joint changed");
    }
}
