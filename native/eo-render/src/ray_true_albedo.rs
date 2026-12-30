//! `--ray-true-albedo` (off; on with `--interior-light`; lab toggle `ray_true_albedo`, read when the
//! tracing passes are built): a ray that ends on a street finds the albedo the street is drawn with.
//!
//! The drawn carriageway takes aged asphalt's albedo (cc0.wgsl `cc0_asphalt_base`, 0.10 at a
//! residential street's middle age) while a ray took the vertex tint times the material's base
//! fold, and the drawn footway and kerb are 0.30 while `--photoreal` gave a ray's the same times
//! 1.28. A sunlit street lighter than it is drawn lights every ceiling and wall that looks down
//! on it. With the switch a ray's street hit has the drawn law's mean, outdoors too.
//!
//! Only the street class is here. The terrain's lots and yards, walls and cars are as before.
pub const SWITCHES: [&str; 2] = ["--ray-true-albedo", "--no-ray-true-albedo"];
const TOGGLE: &str = "ray_true_albedo";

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

pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let asked = crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    crate::lab::toggle_bool(TOGGLE, asked)
}

/// rt_scene.wgsl `rt_albedo`'s last line.
const AT: &str = "    return clamp(a, vec3<f32>(0.0), vec3<f32>(0.95));\n";

/// A tracing pass's scene (rt_scene.rs `module_source`): every ray, mirrors too.
pub(crate) fn module(s: &mut String) {
    if !on() || !s.contains(AT) {
        return;
    }
    crate::rt_waves::swap(s, AT, &format!("    if (kind == 6u) {{ a = rta_street(c, a); }}\n{AT}"));
    let t = crate::cc0::asphalt_tint();
    s.push_str(&format!(
        "
// (`--ray-true-albedo`; ray_true_albedo.rs) The street as drawn: `c` its vertex colour (the class
// in alpha), `was` what the ray had.
fn rta_street(c: vec4f, was: vec3f) -> vec3f {{
    let cls = u32(round(c.a * 255.));
    let tint = rt_srgb(c.rgb);
    if (cls >= RT_SC_KERB_FACE) {{ return tint * ST_CONCRETE_BASE; }}
    if (cls == RT_SC_GUTTER) {{ return was; }}
    let worn = dot(tint * ST_ASPHALT_BASE, vec3f(.2126, .7152, .0722));
    return vec3f({:?}, {:?}, {:?}) * (pow(max(worn / {:?}, 0.), {:?}) * {:?});
}}
",
        t[0], t[1], t[2], crate::cc0::asphalt_ref_luma(), crate::cc0::ASPHALT_SPREAD, crate::cc0::ASPHALT_ALBEDO
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn ray_true_albedo_is_off_until_named_and_its_pass_validates() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--ray-true"));
        // what a ray took before, for the report: the residential carriageway's tint times the base fold
        println!("street asphalt: a ray had {:.3}, drawn {:.3}", crate::cc0::asphalt_ref_luma(), crate::cc0::ASPHALT_ALBEDO);
        let features = ShaderFeatures { rt_gi: true, rt_refine: true, surface_lighting: true, interior_volumes: true, ..ShaderFeatures::NONE };
        with_shader_features(features, || {
            let off = with(false, crate::rt_gi::shader_source);
            assert!(!off.contains("rta_street"));
            let source = with(true, crate::rt_gi::shader_source);
            assert!(source.contains("if (kind == 6u) { a = rta_street(c, a); }"));
            let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        });
    }
}
