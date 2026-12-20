//! Match live clothes to the accepted crowd upload, preserving the pose
//! identity used by animation history, attachment and traced-skin selection.
use super::{ActiveHeroDraw, HeroInstanceData, MeshSplit, HERO_MAX_INSTANCES};
use std::borrow::Cow;
const MASK: u32 = 0x00ff_ffff;
const _: () = assert!(std::mem::size_of::<super::HeroFrame>() == 160);

pub(super) fn outfit(split: &MeshSplit, inst: &HeroInstanceData, crowd: &[eo_agents::GpuAgent]) -> u32 {
    if !split.generated_wardrobe || split.portrait || inst.mesh_slice[3] >= crate::agents::AGENT_CAPACITY {
        return 0;
    }
    let Some(a) = crowd.get(inst.mesh_slice[3] as usize) else { return 0 };
    if a.model != split.model || a.pos != inst.pos_scale[..3] || !a.scale.is_finite()
        || a.scale <= 0. || a.scale.max(0.5) != inst.pos_scale[3]
    {
        return 0;
    }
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
    let assignments: Vec<_> = draws.iter().zip(instances).enumerate().filter_map(|(slot,(d,i))| {
        d.split.generated_wardrobe.then(|| json!({
            "slot": slot, "agent_index": i.mesh_slice[3], "model": d.split.model,
            "lod": d.split.lod, "base": i.mesh_slice[0], "position": &i.pos_scale[..3],
            "code": d.outfit, "assigned": d.outfit != 0,
        }))
    }).collect();
    json!({"accepted":draws.len(),"generated":assignments})
}

/// Only the atlas-independent colour functions are shared with the crowd.
/// Preserve the live pass's own cloth roughness, weave, AO and shell shape.
pub(super) fn source(on: bool) -> String {
    const SIGNATURE: &str = "fn hero_cloth_color(base: vec3f, slot: u32, uv: vec2f, rest: vec3f, dist: f32) -> vec3f";
    if !on {
        return format!("{SIGNATURE} {{ return base; }}");
    }
    let (fabric, _) = crate::wgsl!("../wardrobe.wgsl").split_once("fn skin_grain(").expect("wardrobe fabric section");
    format!(r#"{fabric}
{SIGNATURE} {{
    let outfit = hframe.outfits[slot];
    let code = u32(outfit.w);
    if (code == 0u || uv.x <= 0.5 || uv.y >= 0.5) {{
        return base;
    }}
    return dress_cloth(base, code, (uv - vec2f(0.5, 0.0)) * 2.0, rest - outfit.xyz, dist);
}}
"#)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn people_wardrobe_keeps_claims_when_slots_compact_or_outfits_change() {
        let mut crowd = [eo_agents::GpuAgent::default(); 3];
        let player = HeroInstanceData { pos_scale: [2., 3., 4., 1.],
            mesh_slice: [34, 120, 0, 0], ..Default::default() };
        let mut split = MeshSplit { model: 5, generated_wardrobe: true, wardrobe_origin: [0.012, 0.026, -0.021], ..Default::default() };
        crowd[0] = eo_agents::GpuAgent { model: 5, pos: [2., 3., 4.], scale: 1., color: 0x40ab_1234, ..Default::default() };
        crowd[2] = crowd[0];
        crowd[2].color = 0xff00_0000;
        let mut second = player;
        second.mesh_slice[3] = 2;
        let compact = [second, player];
        let jobs = compact.map(|raw| ActiveHeroDraw { split, outfit: outfit(&split, &raw, &crowd), ..Default::default() });
        let w = table(&jobs);
        assert_eq!(w[0][3] as u32, MASK);
        assert_eq!(w[1][3] as u32, 0x54_edcb);
        assert_eq!(w[0][..3], split.wardrobe_origin);
        assert_eq!(compact[0].mesh_slice[3], 2);
        assert_eq!(compact[1].mesh_slice[3], 0);
        assert_eq!(report(&jobs,&compact)["generated"][1]["agent_index"], 0);
        crowd[0].color = 0xffab_1234;
        assert_eq!(outfit(&split, &player, &crowd), 0x54_edcb);
        split.portrait = true;
        assert_eq!(outfit(&split, &player, &crowd), 0);
        split.portrait = false;
        split.generated_wardrobe = false;
        assert_eq!(outfit(&split, &player, &crowd), 0);
        split.generated_wardrobe = true;
        crowd[0].pos[0] += 0.01;
        assert_eq!(outfit(&split, &player, &crowd), 0);
        assert_eq!(outfit(&split, &player, &[]), 0);
        assert_eq!(table(&[ActiveHeroDraw::default()])[0], [0.; 4]);
        crowd[0].pos[0] = 2.;
        crowd[0].color = u32::MAX;
        assert_eq!(outfit(&split, &player, &crowd), 0);
        crowd[0].model = 3;
        crowd[0].color = 0xffab_1234;
        assert_eq!(outfit(&split, &player, &crowd), 0);
    }

    #[test]
    fn people_wardrobe_composes_with_optics_fur_and_selection_ids() {
        use super::super::{HeroPeopleFeatures, hero_shader_sources};
        for on in [false, true] {
            for debug in [false, true] {
                let src = hero_shader_sources(HeroPeopleFeatures { people_wardrobe: on, ..HeroPeopleFeatures::ALL }, debug);
                for code in [src.skin, src.fur, src.morph] {
                    let m = naga::front::wgsl::parse_str(&code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&m).unwrap();
                }
            }
        }
    }
}
