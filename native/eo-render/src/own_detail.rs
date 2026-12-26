//! `--own-detail`: a model material that brings its own normal map keeps it as it is.
//!
//! `--house-cycles-pbr` adds a made-up weave, glaze or wood pore to every textured model within
//! 9 m, chosen by roughness and laid along the world's axes. On a scanned material that is a second
//! grain, and on an upright board it runs across the first. With this switch only materials
//! without a normal map get it (draw.wgsl, `GpuMaterial::params[2]`).
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--own-detail", "--no-own-detail"];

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

/// The switch, or the lab's toggle `own_detail` in a running engine.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    crate::lab::toggle_bool("own_detail", on())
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
    fn own_detail_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-own-detail", "--own-detail"].into_iter()));
        assert!(!requested(["--own-detail", "--no-own-detail"].into_iter()));
    }

    /// One text or the other, and the shader builds with both.
    #[test]
    fn the_city_builds_with_and_without_own_detail() {
        use crate::look::{self, ShaderFeatures};
        use wgpu::naga;
        let f = ShaderFeatures { house_cycles_pbr: true, uv0_maps: true, ..ShaderFeatures::NONE };
        for own in [false, true] {
            FORCED.with(|s| s.set(Some(own)));
            let src = look::with_shader_features(f, || look::city_shader_source_class(look::CITY_GENERAL));
            assert_eq!(src.matches("if (hc_uv4k && (m.flags & F_GLASS) == 0u) {").count(), usize::from(!own));
            assert_eq!(src.matches("if (hc_uv4k && (m.flags & F_GLASS) == 0u && m.params.z <= 0.0) {").count(), usize::from(own));
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("own {own}: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("own {own}: {}", e.emit_to_string(&src)));
        }
        FORCED.with(|s| s.set(None));
    }
}
