//! `--frontage-walk-tone`: a sidewalk is one concrete from the kerb to the house.
//!
//! The street's walks are drawn from a concrete scan with a cool cast, and weathering.wgsl
//! `wx_walk` brings them to the walk's aged, warmer tone. It leaves out slabs without a kerb line,
//! which keeps a plaza's pavers their own colour, but the inner slabs of a sidewalk and a
//! driveway's apron have no kerb line either: they stayed blue beside a warm walk. With this
//! switch poured concrete takes the walk's tone wherever it lies; pavers and laid paving keep
//! theirs.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--frontage-walk-tone", "--no-frontage-walk-tone"];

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

/// The switch, or the lab's toggle `frontage_walk_tone` in a running engine.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    crate::lab::toggle_bool("frontage_walk_tone", on())
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontage_walk_tone_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-frontage-walk-tone", "--frontage-walk-tone"].into_iter()));
        assert!(!requested(["--frontage-walk-tone", "--no-frontage-walk-tone"].into_iter()));
    }

    #[test]
    fn the_street_builds_with_the_frontage_tone_with_and_without_the_streetscape() {
        use crate::look::{self, ShaderFeatures};
        use wgpu::naga;
        for streetscape_look in [false, true] {
            for on in [false, true] {
                FORCED.with(|s| s.set(Some(on)));
                let f = ShaderFeatures { grime: true, street: if streetscape_look { look::STREETSCAPE_LOOK } else { 0 }, ..ShaderFeatures::NONE };
                let src = look::with_shader_features(f, || look::city_shader_source_class(look::CITY_STREET));
                assert_eq!(src.contains("aged = aged || wx_poured"), on, "streetscape {streetscape_look}");
                assert_eq!(src.contains("let wx_mid"), on && streetscape_look);
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("on {on}, streetscape {streetscape_look}: {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("on {on}, streetscape {streetscape_look}: {}", e.emit_to_string(&src)));
            }
        }
        FORCED.with(|s| s.set(None));
    }
}
