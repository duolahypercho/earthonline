//! Match live clothes to the accepted crowd upload, preserving the pose
//! identity used by animation history, attachment and traced-skin selection.
use super::{ActiveHeroDraw, HeroInstanceData, MeshSplit, HERO_MAX_INSTANCES};
use std::borrow::Cow;
const MASK: u32 = 0x00ff_ffff;
const _: () = assert!(std::mem::size_of::<super::HeroFrame>() == 160);

pub(super) fn outfit(split: &MeshSplit, inst: &HeroInstanceData, crowd: &[eo_agents::GpuAgent]) -> u32 {
    let resident = split.resident_wardrobe && split.portrait;
    if !resident || inst.mesh_slice[3] >= crate::agents::AGENT_CAPACITY {
        return 0;
    }
    let Some(a) = crowd.get(inst.mesh_slice[3] as usize) else { return 0 };
    if a.model != split.model || a.pos != inst.pos_scale[..3] || !a.scale.is_finite()
        || a.scale <= 0. || a.scale.max(0.5) != inst.pos_scale[3]
    {
        return 0;
    }
    if resident && a.color == 0 { return 0; }
    !a.color & MASK
}

/// A compact record per submitted draw. All 24-bit outfit codes are
/// exactly representable. Reset the record when a slot changes owners.
pub(super) fn table(draws: &[ActiveHeroDraw]) -> [[f32; 4]; HERO_MAX_INSTANCES] {
    let mut rows = [[0.; 4]; HERO_MAX_INSTANCES];
    for (row, draw) in rows.iter_mut().zip(draws) {
        if draw.outfit != 0 {
            let [x, y, z] = draw.split.wardrobe_origin;
            *row = [x, y, z, draw.outfit as f32];
        }
    }
    rows
}

/// Skin alone consumes this optional tail. Strands and the other shared
/// frame users keep their original 160-byte uniform declaration.
pub(super) fn header(on: bool, prefix: &str) -> Cow<'_, str> {
    if !on { return Cow::Borrowed(prefix); }
    let slot = "// HERO_CLOTH_RECORDS";
    assert_eq!(prefix.matches(slot).count(), 1);
    Cow::Owned(prefix.replace(slot, &format!("outfits: array<vec4f, {HERO_MAX_INSTANCES}>,")))
}

pub(super) fn report(draws: &[ActiveHeroDraw], instances: &[HeroInstanceData]) -> serde_json::Value {
    use serde_json::json;
    let rows = draws.iter().zip(instances).enumerate().filter_map(|(slot,(d,i))| {
        d.split.resident_wardrobe.then(|| json!({
            "slot": slot, "agent_index": i.mesh_slice[3], "model": d.split.model,
            "lod": d.split.lod, "base": i.mesh_slice[0], "position": &i.pos_scale[..3],
            "code": d.outfit, "assigned": d.outfit != 0,
        }))
    }).collect::<Vec<_>>();
    json!({"accepted":draws.len(),"residents":rows})
}

/// Only the atlas-independent colour functions are shared with the crowd.
/// Preserve the live pass's own cloth roughness, weave, AO and shell shape.
pub(super) fn source(on: bool) -> String {
    const SIGNATURE: &str = "fn hero_cloth_color(base: vec3f, slot: u32, uv: vec2f, rest: vec3f, dist: f32, flags: u32) -> vec3f";
    const OWN: &str = "fn hero_unique(base: vec3f, slot: u32, hair: bool, skin: bool) -> vec3f";
    if !on {
        return format!("{SIGNATURE} {{ return base; }}\n{OWN} {{ return base; }}");
    }
    let shared = crate::agents::city_wardrobe(crate::wgsl!("../wardrobe.wgsl").to_string(), eo_agents::people_variety::on());
    let (fabric, _) = shared.split_once("// Redistribute the key").expect("wardrobe fabric section");
    let resident = &shared[shared.find("fn resident_dye(").expect("resident fabric section")..];
    let mask = eo_agents::M_RESIDENT_DYE;
    format!(r#"{fabric}
{resident}
{SIGNATURE} {{
    let outfit = hframe.outfits[slot];
    let code = u32(outfit.w);
    if ((flags & {mask}u) != 0u) {{
        return resident_fabric(base, code, uv, rest - outfit.xyz, dist);
    }}
    return base;
}}
{OWN} {{
    let code = u32(hframe.outfits[slot].w);
    if (UNIQUE_PEOPLE && code != 0u) {{
        if (hair) {{ return unique_hair(base, code); }}
        if (skin) {{ return unique_skin(base, code); }}
    }}
    return base;
}}
"#)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (`--true-sources`) Every floor a person's skin, eyes and hair had under
    /// their light is out with the switch, and the shaders still compile.
    #[test]
    fn true_sources_leaves_no_floor_under_a_person() {
        use super::super::{HeroPeopleFeatures, hero_shader_sources};
        use wgpu::naga;
        let common = include_str!("../people_hero_common.wgsl");
        for gate in ["select(night_glow, vec3<f32>(0.0), TRUE_SOURCES)", "select(0.34, 0.0, TRUE_SOURCES)"] {
            assert!(common.contains(gate), "{gate}");
        }
        // Both reflection and diffuse lighting have a probe fallback
        // and a sky minimum. Enclosed rooms also suppress the latter.
        for (function, floor, sky) in [
            ("hero_surface_env_iv", "iv_fb", "sky_ref"),
            ("hero_indirect_irradiance_iv", "iv_floor_col", "irr_raw"),
        ] {
            let body = common.split_once(&format!("fn {function}(")).unwrap().1
                .split("\nfn ").next().unwrap();
            let code: String = body.lines().map(|line| line.split("//").next().unwrap())
                .flat_map(str::split_whitespace).collect();
            let entry = |var: &str| code.split_once(&format!("let{var}=")).unwrap().1
                .split_once(';').unwrap().0;
            let fallback = entry(floor);
            assert!(fallback.ends_with("*select(1.0,0.0,TRUE_SOURCES)"), "{function}: {fallback}");
            let base = entry("sm_base");
            assert!(base.starts_with(&format!("select(max(lk_luma({sky})"))
                && base.ends_with(",0.0,SF_ENCLOSED_LIGHT||TRUE_SOURCES)"), "{function}: {base}");
        }
        // Both grooms now use the same indirect lighting as the body.
        for source in [include_str!("../people_hero_hair.wgsl"), include_str!("../people_hero_strands.wgsl")] {
            assert_eq!(source.matches("hero_indirect_irradiance_iv(world,").count(), 2);
            assert!(!source.contains("look.hemi_sky") && !source.contains("look.ambient.xyz"));
        }
        let validate = |code: &str| {
            let module = naga::front::wgsl::parse_str(code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(code)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap();
        };
        let features = HeroPeopleFeatures::ALL;
        let src = hero_shader_sources(features, false);
        validate(&src.morph);
        let strands = crate::people_strands::draw_shader_source(features, false);
        for code in [src.skin, src.eye, src.hair, src.fur, strands] {
            for on in [false, true] {
                let shader = crate::true_sources::enforced(code.clone(), on);
                assert!(shader.contains(&format!("const TRUE_SOURCES: bool = {on};")));
                validate(&shader);
            }
        }
    }

    #[test]
    fn people_wardrobe_composes_with_optics_fur_and_selection_ids() {
        use super::super::{HeroPeopleFeatures, hero_shader_sources};
        use wgpu::naga;
        for on in [false, true] {
            for debug in [false, true] {
                let src = hero_shader_sources(HeroPeopleFeatures { people_wardrobe: on, ..HeroPeopleFeatures::ALL }, debug);
                for code in [src.skin, src.fur, src.morph] {
                    let m = naga::front::wgsl::parse_str(&code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap();
                }
            }
        }
    }

}
