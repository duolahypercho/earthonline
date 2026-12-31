//! `--coat-ledger` (off; lab toggle `coat_ledger`): a glazed or woven thing in a room keeps the light
//! that reaches it.
//!
//! The raster gives every face a stand-in for the light of its surroundings and writes the same
//! amounts to the G-buffer, where the composite takes them out again and puts the traced light in
//! their place. `--house-cycles-pbr` then lays a glaze over smooth things in a volume (porcelain,
//! enamel, lacquer) and a sheen over cloth. The glaze takes 2.6 % or more off what lies under it and
//! adds a reflection of its own, the sheen adds a share of the stand-in, and neither told the
//! G-buffer. So the composite took out more than was there: 3 cd/m2 too much on a bath tub, in a
//! room whose own light on it is 0.3. Its side was drawn black, and where the glaze's reflection of
//! the stand-in outweighed that, blue; cloth kept some of the stand-in's light at its edges.
//!
//! With the switch the G-buffer holds what the glaze and the sheen made of the stand-in, and the
//! same share of the traced light comes back. The volumes' own faces only: those two layers exist
//! nowhere else, so the light outdoors keeps its bits. No pass, no ray, no sample.

pub const SWITCHES: [&str; 2] = ["--coat-ledger", "--no-coat-ledger"];
const TOGGLE: &str = "coat_ledger";
/// In `LookU::lx[27].y`, over the twelve bits of transport.rs.
const BIT: u32 = 1 << 12;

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
    crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
}

/// The shaders hold it: asked for, or a lab that may turn it on.
fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

pub fn on() -> bool {
    built() && crate::lab::toggle_bool(TOGGLE, asked())
}

/// What the look's uniform carries for it.
pub(crate) fn card_word() -> u32 {
    if on() { BIT } else { 0 }
}

fn swap(s: &mut String, at: &str, to: &str) {
    assert_eq!(s.matches(at).count(), 1, "--coat-ledger: missing or ambiguous `{at}`");
    *s = s.replacen(at, to, 1);
}

const BEFORE: &str = "    lit = lit + local_lit;\n";
const GLAZE: &str = "        lit = lit * (1.0 - hc_w * fcc * 0.65) + hc_w * (hc_env_c + cc_sun + hc_coat_lights);\n";
const SHEEN: &str = "        lit = lit + sh_irr * sh_tint * (sh_r * sh_graze * iv.weight * ao * 0.24);\n";
/// The hook (rt_composite.rs `HOOK`): the coats' own reflection and its weight, and the diffuse light.
const COAT: &str = "        let rg_cc_ind = select(lk_cc_ind * (1.0 - fog), vec3<f32>(0.0), rg_thin);\n        let rg_cc_w = select(lk_cc_w * (1.0 - fog), vec3<f32>(0.0), rg_thin);\n";
const DIFFUSE: &str = "        rtg_n = vec4<f32>(normalize(lk_rt_n) * 0.5 + 0.5, select(0.67, 1.0, lk_rt_is_glass));\n";

/// look_light.wgsl with the G-buffer's hook in it (rt_composite.rs `splice_look_light`). The names
/// of the raster's own terms stay out of the new lines: city_bins/traced_near.rs follows every line
/// that has one.
pub(crate) fn look_light(mut s: String) -> String {
    if !built() {
        return s;
    }
    swap(&mut s, BEFORE, &format!("{BEFORE}    cl_keep = 1.0;\n    cl_sheen = vec3<f32>(0.0);\n    cl_env = vec3<f32>(0.0);\n    cl_env_w = 0.0;\n"));
    swap(&mut s, GLAZE, &format!("{GLAZE}        if (cl_on()) {{
            // (`--coat-ledger`; coat_ledger.rs) what the glaze left of the layers under it, and its own reflection
            cl_keep = 1.0 - hc_w * fcc * 0.65;
            cl_env = hc_w * hc_env_c;
            cl_env_w = hc_w * (0.04 * dfg_c.x + dfg_c.y) * spec_occ;
        }}\n"));
    swap(&mut s, SHEEN, &format!("{SHEEN}        if (cl_on()) {{
            cl_sheen = sh_tint * (sh_r * sh_graze * iv.weight * ao * 0.24) / max(diffuse, vec3<f32>(0.15));
        }}\n"));
    let coat = COAT.replace("rg_thin);\n", "rg_thin) + CL * (1.0 - fog);\n").replacen("CL", "cl_env", 1).replacen("CL", "vec3<f32>(cl_env_w)", 1);
    swap(&mut s, COAT, &format!("{coat}        rg_keep_s *= cl_keep;\n"));
    swap(&mut s, DIFFUSE, &format!("        rtg_a = vec4<f32>(rtg_a.rgb * (cl_keep + cl_sheen), rtg_a.a);\n        rtg_b = vec4<f32>(rtg_b.rgb * (cl_keep + cl_sheen), rtg_b.a);\n{DIFFUSE}"));
    s.push_str(&format!("
// (`--coat-ledger`; coat_ledger.rs) What the layers over a face did to the light under them.
var<private> cl_keep: f32 = 1.0;
var<private> cl_sheen: vec3<f32>;
var<private> cl_env: vec3<f32>;
var<private> cl_env_w: f32;
fn cl_on() -> bool {{ return (u32(look.lx[27].y) & {BIT}u) != 0u; }}
"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coat_ledger_is_opt_in_and_adds_only_its_own_lines() {
        let look = crate::shader_src::live_wgsl!("look_light.wgsl");
        let text = |on| with(on, || crate::rt_composite::splice_look_light(look, true));
        let (off, on) = (text(false), text(true));
        assert!(!off.contains("cl_keep") && !off.contains("cl_on(") && on.contains("cl_keep = 1.0 - hc_w * fcc * 0.65;"));
        // nothing without the G-buffer: no composite takes anything out there
        assert_eq!(with(true, || crate::rt_composite::splice_look_light(look, false)), look);
        let kept: Vec<&str> = off.lines().filter(|l| !on.contains(l)).collect();
        assert_eq!(kept.len(), 2, "the hook's coat lines alone are changed: {kept:?}");
        assert_eq!((with(false, card_word), with(true, card_word)), (0, BIT));
        assert_eq!(BIT, 1 << crate::transport::TRANSPORT_SWITCHES.len(), "over transport.rs's bits");
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--coat"));
    }

    /// The city's G-buffer shader, which draws a room's things, holds it and validates, with rooms and
    /// without; `--drop-replaced-light` still follows every line.
    #[test]
    fn coat_ledger_city_shader_validates() {
        use crate::look::{ShaderFeatures, with_shader_features};
        for (rooms, physical_materials) in [(true, true), (true, false), (false, true)] {
            let f = ShaderFeatures {
                rt_gi: true, rt_reflect: true, surface_lighting: true, interior_volumes: rooms, house_cycles_pbr: rooms, interior_pbr: true,
                supermarket: true, light_field: true, radiance_cache: true, phys_sky: true, physical_materials, ..ShaderFeatures::NONE
            };
            with_shader_features(f, || {
                let city = with(true, || crate::rt_composite::ensure_rt_gbuf_wgsl(crate::look::city_shader_source(), true, true, true));
                assert_eq!(city.contains("cl_keep = 1.0 - hc_w * fcc * 0.65;"), rooms, "rooms {rooms}");
                assert!(city.contains("rg_keep_s *= cl_keep;"));
                crate::cache_visibility_test::validate(&city);
            });
        }
    }

    /// The composite's sum on a glazed face: what is left once the stand-in is out is the traced
    /// light under the glaze, and no trace of the stand-in, whatever its size.
    #[test]
    fn a_glazed_face_keeps_the_rooms_light_alone() {
        let (albedo, response, weight, facing) = (0.8_f64, 0.05, 0.58, 0.9_f64);
        let fresnel = 0.04 + 0.96 * (1. - facing).powi(5);
        let (keep, own) = (1. - weight * fresnel * 0.65, weight * 0.045);
        for stand_in in [0., 1., 150., 1e4] {
            let traced = 0.3;
            let lit = (albedo * stand_in + response * stand_in) * keep + own * stand_in;
            let today = lit - (albedo + response) * stand_in + (albedo + response) * traced;
            let ledger = lit - (albedo * keep + response * keep + own) * stand_in + (albedo * keep + response * keep + own) * traced;
            assert!((ledger - ((albedo + response) * keep + own) * traced).abs() < 1e-9 * (1. + stand_in), "{stand_in}: {ledger}");
            assert!(stand_in < 100. || (today - ledger).abs() > 0.3, "{stand_in}: {today} against {ledger}");
        }
    }
}
