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
    source_with(on, eo_agents::people_variety::on())
}

fn source_with(on: bool, city: bool) -> String {
    const SIGNATURE: &str = "fn hero_cloth_color(base: vec3f, slot: u32, uv: vec2f, rest: vec3f, dist: f32) -> vec3f";
    const DETAIL: &str = "fn hero_cloth_detail(n: vec3f, dpx: vec3f, dpy: vec3f, slot: u32, uv: vec2f, rest: vec3f, dlx: vec3f, dly: vec3f) -> vec4f";
    if !on {
        return format!("{SIGNATURE} {{ return base; }}\n{DETAIL} {{ return vec4f(n, 1.0); }}");
    }
    // (`--people-variety`) the crowd's city colours here too, and its hair
    let wardrobe = crate::agents::city_wardrobe(crate::wgsl!("../wardrobe.wgsl").to_string(), city);
    let (fabric, rest) = wardrobe.split_once("fn skin_grain(").expect("wardrobe fabric section");
    let (_, hair) = rest.split_once("fn closet_hair(").expect("wardrobe hair section");
    let (hair, _) = hair.split_once("fn hair_fibres(").expect("wardrobe hair section");
    format!(r#"{fabric}
fn closet_hair({hair}
{SIGNATURE} {{
    let outfit = hframe.outfits[slot];
    let code = u32(outfit.w);
    if (CLOSET_CITY && code != 0u && uv.x > 0.25 && uv.x < 0.5 && uv.y < 0.25) {{
        return closet_hair(code) * hair_strands(rest - outfit.xyz, dist * 0.0008);
    }}
    if (code == 0u || uv.x <= 0.5 || uv.y >= 0.5) {{
        return base;
    }}
    return dress_cloth(base, code, (uv - vec2f(0.5, 0.0)) * 2.0, rest - outfit.xyz, dist);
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

    /// (`--people-variety`) The live pass's colour code with the crowd's city
    /// clothes and hair is valid WGSL.
    #[test]
    fn people_wardrobe_city_colors_validate() {
        let text = format!("struct H {{ outfits: array<vec4f, 64> }}\nvar<private> hframe: H;\n{}", crate::cloth_detail::wardrobe(source_with(true, true), true));
        assert!(text.contains("CLOSET_CITY: bool = true;") && text.contains("return closet_hair(code)"));
        let module = wgpu::naga::front::wgsl::parse_str(&text).expect("parses");
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).expect("validates");
    }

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
        use wgpu::naga;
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

    #[test]
    fn people_wardrobe_gpu_matches_crowd_colors_and_slot_reuse() {
        use crate::{GpuContext, GpuOptions, read_mapped};
        const PLAID: u32 = 0xa6_7d74;
        const PLAIN: u32 = 0x32_a159;
        // A generated person's nonzero shared-rig offset (GpuModel.wheel[0].xyz).
        let split = MeshSplit {
            model: 5, generated_wardrobe: true, wardrobe_origin: [0.05, 0.0625, 0.05],
            ..Default::default()
        };
        let crowd = [PLAID, 0, PLAIN].map(|code| eo_agents::GpuAgent {
            model: split.model, pos: [2., 3., 4.], scale: 1.,
            color: 0xab00_0000 | (!code & MASK), ..Default::default()
        });
        let draw = |index| {
            let instance = HeroInstanceData {
                pos_scale: [2., 3., 4., 1.], mesh_slice: [34, 120, 0, index],
                ..Default::default()
            };
            ActiveHeroDraw { split, outfit: outfit(&split, &instance, &crowd), ..Default::default() }
        };
        // Crowd index zero moves into hero slot zero. Its former slot becomes undyed.
        let frames = [[draw(2), draw(0), draw(1)], [draw(0), draw(1), draw(2)]];
        let opts = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP people wardrobe GPU test: {e}");
                return;
            }
            Err(e) => panic!("GPU context: {e}"),
        };
        let common = crate::wgsl!("../people_hero_common.wgsl");
        let fields = common.split_once("struct HeroFrame {").unwrap().1.split_once("};").unwrap().0;
        let prefix = format!("struct HeroFrame {{{fields}}};");
        let base = [0.25, 0.31, 0.40];
        let frame = super::super::HeroFrame {
            sun_color: [base[0], base[1], base[2], 1.], cam_pos: [0., 0., 0., 2.],
            ..Default::default()
        };
        let frame_size = std::mem::size_of_val(&frame) as u64;

        // Use the production live material helper, uniform declaration and Rust
        // upload rows. Compare with the shared crowd helper supplied explicit
        // atlas and corrected rest coordinates.
        let read_colors = |on: bool| {
            let mut shader = format!("{}\n{}\n", header(on, &prefix), source(on));
            shader.push_str(r#"
@group(0) @binding(0) var<uniform> hframe: HeroFrame;
@group(0) @binding(1) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let uv = array<vec2f, 4>(vec2f(0.625, 0.125), vec2f(0.875, 0.125),
        vec2f(0.625, 0.375), vec2f(0.25, 0.125))[id.x];
    let base = hframe.sun_color.rgb;
    let rest = vec3f(0.05, 1.1875, 0.05);
    let dist = hframe.cam_pos.w;
    let i = 4u * (id.y * 4u + id.x);
    results[i] = vec4f(hero_cloth_color(base, id.y, uv, rest, dist), 1.0);
    results[i + 1u] = vec4f(base, 1.0);
    results[i + 2u] = vec4f(base, 1.0);
    results[i + 3u] = vec4f(base, 1.0);
"#);
            if on {
                shader.push_str(&format!(r#"
    if (id.x < 3u) {{
        let cloth_uv = (uv - vec2f(0.5, 0.0)) * 2.0;
        let corrected = vec3f(0., 1.125, 0.);
        results[i + 1u] = vec4f(dress_cloth(base, {PLAID}u, cloth_uv, corrected, dist), 1.);
        results[i + 2u] = vec4f(dress_cloth(base, {PLAID}u, cloth_uv, rest, dist), 1.);
        results[i + 3u] = vec4f(dress_cloth(base, {PLAIN}u, cloth_uv, corrected, dist), 1.);
    }}
"#));
            }
            shader.push('}');
            let device = &ctx.device;
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("live wardrobe color probe"),
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some("probe"),
                compilation_options: Default::default(), cache: None,
            });
            use wgpu::BufferUsages as U;
            let make = |size, usage| device.create_buffer(&wgpu::BufferDescriptor {
                label: None, size, usage, mapped_at_creation: false,
            });
            let tail_size = if on { (HERO_MAX_INSTANCES * 16) as u64 } else { 0 };
            let uniform = make(frame_size + tail_size, U::UNIFORM | U::COPY_DST);
            let result_size = 3 * 4 * 64;
            let result = make(result_size, U::STORAGE | U::COPY_SRC);
            let staging = make(result_size, U::MAP_READ | U::COPY_DST);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: result.as_entire_binding() },
                ],
            });
            ctx.queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&frame));
            frames.iter().map(|draws| {
                if on {
                    ctx.queue.write_buffer(&uniform, frame_size, bytemuck::cast_slice(&table(draws)[..draws.len()]));
                }
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(4, 3, 1);
                }
                enc.copy_buffer_to_buffer(&result, 0, &staging, 0, result_size);
                ctx.queue.submit([enc.finish()]);
                bytemuck::pod_collect_to_vec::<u8, [f32; 16]>(&read_mapped(&ctx, &staging).unwrap())
            }).collect::<Vec<_>>()
        };
        let live = read_colors(true);
        let off = read_colors(false);
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x-y).abs()).fold(0.0, f32::max);
        for (frame, slots) in [[PLAIN, PLAID, 0], [PLAID, 0, PLAIN]].iter().enumerate() {
            assert_eq!(live[frame].len(), 12);
            assert_eq!(off[frame].len(), 12);
            for (slot, &code) in slots.iter().enumerate() {
                for sample in 0..4 {
                    let i = slot * 4 + sample;
                    let row = &live[frame][i];
                    let rgb = &row[..3];
                    let reference = match code {
                        PLAID if sample < 3 => &row[4..7],
                        PLAIN if sample < 3 => &row[12..15],
                        _ => &base[..],
                    };
                    assert!(rgb.iter().all(|v| v.is_finite()));
                    assert!(diff(rgb, reference) < 2e-5, "frame {frame}, slot {slot}, sample {sample}: {row:?}");
                    assert_eq!(&off[frame][i][..3], &base);
                    if code != 0 && sample < 3 {
                        assert!(diff(rgb, &base) > 0.02, "dye missing: {row:?}");
                    }
                    if code == PLAID && sample == 0 {
                        assert!(diff(rgb, &row[8..11]) > 0.02, "rest offset had no visible effect: {row:?}");
                    }
                }
            }
        }
    }
}
