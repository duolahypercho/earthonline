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
    const DETAIL: &str = "fn hero_cloth_detail(n: vec3f, dpx: vec3f, dpy: vec3f, slot: u32, uv: vec2f, rest: vec3f, dlx: vec3f, dly: vec3f) -> vec4f";
    if !on {
        return format!("{SIGNATURE} {{ return base; }}\n{DETAIL} {{ return vec4f(n, 1.0); }}");
    }
    let shared = crate::cloth_detail::wardrobe(crate::wgsl!("../wardrobe.wgsl").to_string(), crate::cloth_detail::on());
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
{DETAIL} {{
    let outfit = hframe.outfits[slot];
    if (!CLOSET_DETAIL || u32(outfit.w) == 0u || uv.x <= 0.5 || uv.y >= 0.5) {{
        return vec4f(n, 1.0);
    }}
    return cloth_relief(n, dpx, dpy, rest - outfit.xyz, dlx, dly);
}}
"#)
}

#[cfg(test)]
mod tests {
    use super::*;

}
