//! (`--lamp-glow`, on by default; `--no-lamp-glow`) A lamp's glowing face (F_TRUE_NITS) is as bright
//! at night as the light its lamp gives, also in a run without garage lights, and it shows in mirrors,
//! panes and car paint. The off form draws as before: the night's scale only with garage lights, and
//! a dark face in every mirror. It is a constant of the shaders, so a live A/B job can flip it.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--lamp-glow", "--no-lamp-glow"];

/// Whether `args` leave it on (neither switch: on; the last of the two wins).
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_none_or(|a| a == SWITCHES[0])
}

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("lamp_glow", on) // a live A/B job's side (lab.rs)
}

/// draw.wgsl's constant (`shade`).
pub(crate) fn wgsl() -> String {
    format!("const LAMP_GLOW: bool = {};\n", on())
}

/// The constant of a pass whose rays are mirrors (rt_scene.wgsl `rt_own_light`).
pub(crate) fn mirrors_wgsl() -> String {
    format!("const RT_LAMP_FACES: bool = {};\n", on())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};
    use wgpu::naga;

    #[test]
    fn it_is_on_and_the_last_switch_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(a(&[]) && !a(&["--no-lamp-glow"]) && a(&["--no-lamp-glow", "--lamp-glow"]) && !a(&["--lamp-glow", "--no-lamp-glow"]));
    }

    /// Off, the scale is the garage lights' again, and without them the face keeps the day's units.
    #[test]
    fn the_off_form_validates_and_has_the_scale_it_had() {
        for garage_lights in [false, true] {
            let f = ShaderFeatures { garage_lights, ..ShaderFeatures::ALL };
            let on = look::with_shader_features(f, look::city_shader_source);
            let off = on.replacen(&wgsl(), "const LAMP_GLOW: bool = false;\n", 1);
            assert!(on != off, "the constant is in the city's shader");
            assert_eq!(off.contains("m.emissive.rgb * (gl_units() / GL_DAY_UNITS)"), garage_lights);
            for src in [&on, &off] {
                let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            }
        }
    }

    #[test]
    fn mirrors_have_the_constant_once() {
        let mirrors = crate::rt_scene::city_blend_trace_wgsl(2);
        assert_eq!(mirrors.matches("const RT_LAMP_FACES").count(), 1);
        assert!(mirrors.contains(&mirrors_wgsl()));
    }
}
