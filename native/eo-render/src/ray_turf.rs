//! `--ray-turf-tone` (off; lab toggle `ray_turf_tone`): the rays see a lawn in the colour it is drawn.
//!
//! The terrain carries a tone at its vertices. For grass it says where the turf is, not what colour:
//! the drawn lawn (`--one-lawn`) takes the measured colour of data/lawn-care.json, a luminance of
//! 0.08. A ray took the tone itself, 0.15 to 0.19 and greener. So the light a sunlit lawn threw was
//! twice what the picture showed of it, and high on a wall that faces a window over a lawn it stood
//! as a green band.
//!
//! With the switch a ray that ends on turf, by the rule the drawn ground has for it (the lawn's
//! weight in `nt_turf_weight`, the cover in `cs_apply_ground`), has the drawn lawn's mean colour.
//! Its straw is the mapped use's; its worn places and the light through its blades are left out. It
//! holds for every ray, outdoors too: a lawn's bounce on what stands about it is less by as much.

pub const SWITCHES: [&str; 2] = ["--ray-turf-tone", "--no-ray-turf-tone"];
const TOGGLE: &str = "ray_turf_tone";
/// In `RtWaterParams::lamps[2]`, over rooms_traced_light's four bits and thin_cloth's twelve.
const BIT: u32 = 1 << 16;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) The switch for this thread alone, inside `body`.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.set(self.0);
        }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    crate::one_lawn::on() && crate::facade::last_switch(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
}

/// The scene's text holds it: asked for, or a lab that may turn it on.
fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || (crate::lab::enabled() && crate::one_lawn::on())
}

pub fn on() -> bool {
    built() && crate::lab::toggle_bool(TOGGLE, asked())
}

pub(crate) fn card_word() -> u32 {
    if on() { BIT } else { 0 }
}

const AT: &str = "    if (kind == 6u || kind == 7u || kind == 1u) {\n";

/// rt_scene.rs `selected_scene`: the terrain's hit, once its finish is known.
pub(crate) fn scene(s: &mut String) {
    if !built() {
        return;
    }
    assert_eq!(s.matches(AT).count(), 1, "--ray-turf-tone: missing or ambiguous `{AT}`");
    *s = s.replacen(AT, &format!("    if (kind == 1u && (u32(rt_water.lamps.z + .5) & {BIT}u) != 0u) {{ r.albedo = ray_turf(r.albedo); }}\n{AT}"), 1);
    let c = crate::one_lawn::mean_albedo();
    s.push_str(&format!(
        "
// (`--ray-turf-tone`; ray_turf.rs) A ground tone as it is drawn: turf in the lawn's own colour.
fn ray_turf(c: vec3f) -> vec3f {{
    let l = dot(c, vec3f(.2126, .7152, .0722));
    let green = smoothstep(1.03, 1.12, c.g / max(c.r, 1e-4)) * smoothstep(1.12, 1.3, c.g / max(c.b, 1e-4));
    return mix(c, vec3f({:?}, {:?}, {:?}), smoothstep(.14, .44, green * smoothstep(.035, .06, l)));
}}
",
        c[0], c[1], c[2]
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};

    const RAYS: ShaderFeatures = ShaderFeatures { rt_gi: true, rt_reflect: true, ..ShaderFeatures::NONE };

    #[test]
    fn ray_turf_is_off_until_named_and_off_changes_no_text() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--ray-turf"));
        with_shader_features(RAYS, || {
            let text = |on| with(on, crate::rt_gi::shader_source);
            assert!(!text(false).contains("ray_turf") && text(true).matches("ray_turf(").count() == 2);
            assert_eq!((with(false, card_word), with(true, card_word)), (0, BIT));
        });
        // its lane is free: the bits under it are the rooms' and the cloth's
        assert!(200 << 4 < BIT);
    }

    #[test]
    fn ray_turf_shaders_validate_in_a_lab() {
        use wgpu::naga;
        crate::lab::with_lab(|| {
            for f in [RAYS, ShaderFeatures { surface_lighting: true, rt_refine: true, radiance_cache: true, physical_materials: true, ..RAYS }] {
                with_shader_features(f, || {
                    for text in with(true, || [crate::rt_gi::shader_source(), crate::rt_reflect::composed(false, "")]) {
                        let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
                    }
                });
            }
        });
    }

    /// The lawn's mean is the measured one: darker than the tone that stands for it, and still turf.
    #[test]
    fn a_ray_sees_the_lawn_that_is_drawn() {
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let drawn = crate::one_lawn::mean_albedo();
        assert!((0.075..0.09).contains(&luma(drawn)), "{drawn:?}");
        for tone in eo_landmarks::ground_cover::lawn_palette() {
            let tone = tone.map(|v| v as f32);
            assert!(luma(tone) > 1.7 * luma(drawn) && tone[1] / tone[0] > 1.12 && tone[1] / tone[2] > 1.3, "{tone:?}");
        }
    }
}
