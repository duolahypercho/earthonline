//! `--far-shade-by-ray`: a far building's shade is drawn by its ray alone.
//!
//! The traced sun (`--rt-shadows`) handed a texel back to the shadow map where its blocker stood
//! more than 85 to 130 m away. That distance is a mean over the denoiser's reach, so sun flecks
//! under a tree beside a tower's shade took the map's value too, and the map has the leaves
//! there with a hard edge: dark islands in the flecks, a hard rim along the crown's shadow. The
//! tower's own shade ended in a line, where 200 m of distance blur the sun's disc over 1.9 m.
//!
//! On, the ray's soft answer stands at every distance. People and cars read the map as before, so
//! in the soft band a person is lit or shaded whole.
//!
//! Off by default, the composite's text is byte for byte the one before; live in the lab as
//! `far_shade_by_ray`.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--far-shade-by-ray", "--no-far-shade-by-ray"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether shaders are built with it: the launch switch, or the lab's toggle over it.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(on) = SCOPED.get() {
        return on;
    }
    crate::lab::toggle_bool("far_shade_by_ray", *ON.get_or_init(|| requested(std::env::args())))
}

#[cfg(test)]
thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn composite(on: bool) -> String {
        SCOPED.set(Some(on));
        let f = crate::look::ShaderFeatures { rt_reflect: true, glass_rt: true, rt_shadows: true, ..crate::look::ShaderFeatures::NONE };
        let src = crate::look::with_shader_features(f, crate::rt_composite::shader_source);
        SCOPED.set(None);
        src
    }

    #[test]
    fn far_shade_by_ray_follows_the_last_switch() {
        assert!(!requested(["--play"].iter()));
        assert!(requested([SWITCHES[0]].iter()));
        assert!(!requested(SWITCHES.iter()));
        assert!(!accepts("--far-shade"));
    }

    #[test]
    fn only_the_hand_over_to_the_map_goes() {
        let (off, on) = (composite(false), composite(true));
        let hand_over = "vis_rt = mix(vis_rt, vis_csm, long_w);";
        assert_eq!((off.matches(hand_over).count(), on.matches(hand_over).count()), (1, 0));
        let start = off.find("            // Agents and props (`CityPart::Rest`) read CSM cascades").unwrap();
        let end = off[start..].find("            }\n").unwrap() + start + "            }\n".len();
        assert_eq!(on, format!("{}{}", &off[..start], &off[end..]), "nothing else changes");
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
}
