//! `--true-sources` (off; `--no-true-sources`): nothing glows by itself. Light leaving a surface is
//! what it reflects of the light that reaches it, plus its own only where it is a real source
//! (work/LEAD/NOGLOW.md). Shaders read the constant `TRUE_SOURCES` and the live values
//! `look.sources`: x `lights_out`, y this switch.
//!
//! `lights_out` (lab toggle, 0 or 1, read every frame, no shader rebuild): the test with every source
//! at zero, whose linear picture must be black at every pixel. Each shader's owner multiplies what it
//! owns by `1.0 - look.sources.x`.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--true-sources", "--no-true-sources"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// `--true-sources`, or a lab job's `true_sources` (the constant: at start-up).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let launched = *ON.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_some_and(|a| a == SWITCHES[0]));
    crate::lab::toggle_bool("true_sources", launched)
}

/// Every source out (lab toggle `lights_out`), read each frame.
pub fn lights_out() -> bool {
    crate::lab::toggle_bool("lights_out", false)
}

/// Vehicle lamps come from what carries them alone (eo-agents `GpuModel::carries_lamps`), with the
/// switch; the lab toggle `lamp_owners` 0 shows the light list as it was.
pub fn lamp_owners() -> bool {
    on() && crate::lab::toggle_bool("lamp_owners", true)
}

/// `Look::sources`.
pub fn uniform() -> [f32; 4] {
    [f32::from(u8::from(lights_out())), f32::from(u8::from(on())), 0.0, 0.0]
}

/// The frame's look as the switch and the test take it. The constant ambient is no source: the
/// switch removes it and the test must show it. With `lights_out` the sun or moon, the sky's two
/// hemispheres, its dome and its harmonics are zero (real sources alone).
pub(crate) fn apply<const N: usize>(ambient: &mut [f32; 4], sources: [&mut [f32; 4]; N], sh: &mut [[f32; 4]]) {
    if on() {
        ambient[..3].fill(0.0);
    }
    if lights_out() {
        sources.into_iter().for_each(|v| v[..3].fill(0.0));
        sh.iter_mut().for_each(|v| v[..3].fill(0.0));
    }
}

/// The line look_common.wgsl declares the constant with.
const OFF: &str = "const TRUE_SOURCES: bool = false;";

/// `text` with the constant as this process runs.
pub fn patched(text: &'static str, on: bool) -> &'static str {
    if !on {
        return text;
    }
    static ON_TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ON_TEXT.get_or_init(|| text.replace(OFF, "const TRUE_SOURCES: bool = true;"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_opt_in_and_the_constant_follows_it() {
        let text = include_str!("look_common.wgsl");
        assert!(text.contains(OFF) && text.contains("sources: vec4<f32>,"));
        assert_eq!(patched(text, false), text);
        assert!(patched(text, true).contains("const TRUE_SOURCES: bool = true;"));
        assert!(!accepts("--true-source") && accepts("--no-true-sources"));
        // a lamp's face past the old clamps (6 diffuse, 16 specular) reaches the ray whole
        let rt = include_str!("rt_scene.wgsl");
        let (lamp, clamp) = (rt.find("    if (TRUE_SOURCES) {\n        return em;").unwrap(), rt.find("return rt_emissive_soft_clamp(em * gain").unwrap());
        assert!(lamp < clamp);
        assert_eq!(uniform(), [0.0; 4]);
        let mut all = [[1.0f32; 4]; 6];
        let [a, k, s, g, r, sh] = &mut all;
        apply(a, [k, s, g, r], std::slice::from_mut(sh));
        assert_eq!(all, [[1.0; 4]; 6], "as built: nothing is touched");
    }

    /// Lamps come from what carries them. The vehicles' class is every rigid body the agents draw,
    /// so a phone, a bag, a contact patch, a lead, a bicycle and a length of track are in it: each
    /// of them once threw two 12,000 cd headlamps at knee height, and people beside a dark wall
    /// stood in the light of what they held. The light list and the shadow maps' list are run here
    /// on such models, and every reader of the class in them must ask the rule.
    #[test]
    fn only_what_carries_lamps_gives_lamp_light() {
        use crate::wgsl_cpu::{Shader, V};
        use eo_agents::{CLASS_PERSON, CLASS_VEHICLE, GpuModel};
        let vehicle = GpuModel { class: CLASS_VEHICLE, ..Default::default() };
        let rail = GpuModel { skeleton: eo_agents::rail::RAIL, ..vehicle };
        let models = [
            ("a car", GpuModel { wheel_radius: 0.33, ..vehicle }, true),
            ("a bus", GpuModel { wheel_radius: 0.5, ..vehicle }, true),
            ("a rail car", GpuModel { pad: [eo_agents::rail::CAR, 0, 0, 0], ..rail }, true),
            ("a length of track", GpuModel { pad: [eo_agents::rail::MODULE, 0, 0, 0], ..rail }, false),
            ("a phone, a bag, a contact patch, a bicycle", vehicle, false),
        ];
        for (what, m, lamps) in &models {
            assert_eq!(m.carries_lamps(), *lamps, "{what}");
        }
        assert!(!GpuModel { class: CLASS_PERSON, wheel_radius: 1.0, ..Default::default() }.carries_lamps());
        // a rail car has lamps and is no road vehicle: it takes no car's reflection map
        assert_eq!(models.iter().filter(|(_, m, _)| m.is_road_vehicle()).count(), 2);
        assert!(include_str!("agents_car_rt.rs").contains("if cars_only { m.is_road_vehicle() }"));

        let parse = |text: &str| Shader::new(wgpu::naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(text))));
        let set = |s: &Shader, of: &str, v: V, name: &str, to: V| {
            let V::L(mut l) = v else { panic!("{of}") };
            l[s.member(of, name)] = to;
            V::L(l)
        };
        for (list, uniform_name, struct_name, rule) in [
            (crate::sky::lights_source(), "LtParams", "LtModel", "lt_carries_lamps"),
            (crate::light_shadow::compute_source(), "LsLt", "LsAgModel", "ls_carries_lamps"),
        ] {
            let s = parse(&list);
            for (flags, by_rule) in [(0.0, false), (1024.0, true), (1024.0 + 256.0 + 8.0 + 1.0, true)] {
                let lt = s.load(&s.global("lt"));
                s.store(&s.global("lt"), set(&s, uniform_name, lt, "props", V::vec(&[0.0, flags, 0.0, 0.0])));
                for (what, m, lamps) in &models {
                    let g = s.zeros(struct_name);
                    let g = set(&s, struct_name, g, "wheel_radius", V::F(m.wheel_radius));
                    let g = set(&s, struct_name, g, "skeleton", V::U(m.skeleton));
                    let g = set(&s, struct_name, g, "pad", V::L(m.pad.map(V::U).to_vec()));
                    let got = s.call(rule, vec![g]);
                    assert!(matches!(got, Some(V::B(b)) if b == (*lamps || !by_rule)), "{rule}, flags {flags}: {what}: {got:?}");
                }
            }
        }
        // no reader of the class hands out lamps without asking
        for (name, text, class, rule) in [
            ("sky_lights", include_str!("sky_lights.wgsl"), "model_class != LT_VEHICLE", "!lt_carries_lamps(m)"),
            ("sky_lamp_streaks", include_str!("sky_lamp_streaks.wgsl"), "model_class != LT_VEHICLE", "!lt_carries_lamps(m)"),
            ("light_shadow", include_str!("light_shadow.wgsl"), "model_class != LS_VEHICLE ||", "!ls_carries_lamps(m)"),
        ] {
            let readers: Vec<_> = text.lines().filter(|l| l.contains(class)).collect();
            assert!(!readers.is_empty() && readers.iter().all(|l| l.contains(rule)), "{name}: {readers:#?}");
        }
    }
}
