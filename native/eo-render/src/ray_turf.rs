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
//! Its straw is the mapped use's; its worn places and the light through its blades are left out.
//!
//! Only for the gather's rays that start in a room and end in it or beyond its far side: outdoors the
//! house fronts over a lawn would go 3 to 4 % darker, and nothing outdoors is this switch's to change.
//! The cells that hold the light of ray hits (`--lumen-hit-cache`) are shared by all receivers, so a
//! lawn seen from a room has cells of its own.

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
    crate::one_lawn::on() && crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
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

fn swap(s: &mut String, at: &str, to: &str) {
    assert_eq!(s.matches(at).count(), 1, "--ray-turf-tone: missing or ambiguous `{at}`");
    *s = s.replacen(at, to, 1);
}

/// A tracing pass and its scene (rt_scene.rs `module_source`), after rooms_traced_light.rs: the
/// terrain's hit, once its finish is known. A pass that does not gather, or a scene without
/// interior volumes, keeps its text.
pub(crate) fn module(pass: &str, s: &mut String) {
    // (rt_scene.rs `module_source` names the constant where a pass does not)
    let gathers = if pass.contains("const RT_PASS_GI") { pass.contains("const RT_PASS_GI: bool = true;") } else { pass.contains("fn rt_trace(") };
    if !built() || !gathers || !s.contains("fn rt_iv_eval(") {
        return;
    }
    swap(s, AT, &format!("    if (kind == 1u && rtu_room(o, d, h.t)) {{ r.albedo = ray_turf(r.albedo); }}\n{AT}"));
    if !s.contains("fn room_left(") {
        s.push_str(crate::rooms_traced_light::OUT_OF_DOORS);
    }
    let c = crate::one_lawn::mean_albedo();
    s.push_str(&format!(
        "
// (`--ray-turf-tone`; ray_turf.rs) Whether a ray from `o` that ends `t` along `d` is a room's.
fn rtu_room(o: vec3f, d: vec3f, t: f32) -> bool {{
    if ((u32(rt_water.lamps.z + .5) & {BIT}u) == 0u || !(rt_iv_eval(o).seal_sky > .05)) {{ return false; }}
    return !room_left(o, d, t);
}}
// A ground tone as it is drawn: turf in the lawn's own colour.
fn ray_turf(c: vec3f) -> vec3f {{
    let l = dot(c, vec3f(.2126, .7152, .0722));
    let green = smoothstep(1.03, 1.12, c.g / max(c.r, 1e-4)) * smoothstep(1.12, 1.3, c.g / max(c.b, 1e-4));
    return mix(c, vec3f({:?}, {:?}, {:?}), smoothstep(.14, .44, green * smoothstep(.035, .06, l)));
}}
",
        c[0], c[1], c[2]
    ));
}

/// The end of the line that names the cell, whether --room-cell-blend has moved its point or not.
const FOUND: &str = ", n, size, face.what, 0u);";
const BOUNCED: &str = "br_cell(o + dir * t, nf, dir, t, face.what);";
const KEY: &str = "
// (`--ray-turf-tone`) What tells the cells of ground seen from a room from the street's. `id`: a
// hit's instance_custom_data and geometry_index.
fn rtu_key(id: vec2u, o: vec3f, d: vec3f, t: f32) -> u32 {
    if ((id.x & RT_DYN_BIT) != 0u || (rt_geos[id.x + id.y].kind & 255u) != 1u || !rtu_room(o, d, t)) { return 0u; }
    return 0x40000000u;
}
";

/// The kernel that finds each hit's cell (lumen/hit_cache.rs).
pub(crate) fn find(s: &mut String) {
    if s.contains("fn rtu_room(") {
        swap(s, FOUND, ", n, size, face.what ^ rtu_key(lh_ids(at).xz, o, d, t), 0u);");
        // (`--room-cell-blend` reads a neighbour by the same name)
        if s.contains(BLENDED) {
            swap(s, BLENDED, "n, size, face.what ^ rtu_key(lh_ids(at).xz, o, d, t), slot);");
        }
        s.push_str(KEY);
    }
}

/// room_cell_blend.rs's read of a neighbouring cell.
const BLENDED: &str = "n, size, face.what, slot);";

/// The ray a lit hit sends on to another cell (lumen/bounce_by_ray.wgsl).
pub(crate) fn bounce(s: &mut String) {
    if s.contains("fn rtu_room(") && s.contains(BOUNCED) {
        swap(s, BOUNCED, "br_cell(o + dir * t, nf, dir, t, face.what ^ rtu_key(vec2u(q.instance_custom_data, q.geometry_index), o, dir, t));");
        s.push_str(KEY);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};

    const RAYS: ShaderFeatures = ShaderFeatures { rt_gi: true, rt_reflect: true, interior_volumes: true, interior_pbr: true, supermarket: true, ..ShaderFeatures::NONE };

    #[test]
    fn ray_turf_is_off_until_named_and_off_changes_no_text() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--ray-turf"));
        with_shader_features(RAYS, || {
            let text = |on| with(on, crate::rt_gi::shader_source);
            assert!(!text(false).contains("ray_turf") && !text(false).contains("rtu_") && text(true).matches("ray_turf(").count() == 2);
            assert_eq!((with(false, card_word), with(true, card_word)), (0, BIT));
            // a mirror and the world's probes keep their text
            let others = |on| with(on, || [crate::rt_reflect::composed(false, ""), crate::radiance_cache::shader_source()]);
            assert_eq!(others(true), others(false));
        });
        // no rooms, no room's rays
        with_shader_features(ShaderFeatures { rt_gi: true, ..ShaderFeatures::NONE }, || {
            assert_eq!(with(true, crate::rt_gi::shader_source), with(false, crate::rt_gi::shader_source));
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
