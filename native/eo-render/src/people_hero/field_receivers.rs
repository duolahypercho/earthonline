//! Opt-in phase/depth-safe sampling of the existing late light-field feed.
//! Skin and eyes retain their authored lobes; grooming keeps its old source.
use crate::look::ShaderFeatures;

pub const SWITCHES: [&str; 2] = [
    "--hero-light-field-receivers",
    "--no-hero-light-field-receivers",
];

fn requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|s| match s.as_str() {
        "--hero-light-field-receivers" => Some(true),
        "--no-hero-light-field-receivers" => Some(false),
        _ => None,
    }).unwrap_or(false)
}

#[cfg(test)]
thread_local! {
    static TEST_SETTING: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_SETTING.get() {
        return v;
    }
    requested(crate::rt_gi::process_args())
}

fn eligible(f: ShaderFeatures, debug_ids: bool) -> bool {
    !debug_ids && f.lf_phase_correct_active() && f.gi_visibility
        && !f.pt_restir_di && !f.pt_specular
}

// Reuse the existing receiver phase correction and the actual bilinear
// visibility routine. Producer size comes from its own previous-camera
// stamp; never assume the current DRS rectangle describes that texture.
//
// A center must be admitted before any wider sampling. Other taps are
// weighted only if independently admitted against the current posed world
// point's previous-camera depth. A valid black/neutral texel is real support,
// unlike the explicit negative-alpha sentinel. This is depth-based support,
// not an assertion that congruent old/new depth came from the same actor.
const SUPPORT: &str = r#"
fn hero_lf_valid(s: vec4f) -> bool {
    return all(abs(s) <= vec4f(65504.)) && s.a >= 0. && s.a <= 1.001;
}

fn hero_lf_merge(center: vec4f, nearby: array<vec4f, 4>) -> vec4f {
    if (!hero_lf_valid(center)) { return vec4f(0., 0., 0., -1.); }
    var value = center * 2.;
    var weight = 2.;
    for (var i = 0u; i < 4u; i++) {
        if (hero_lf_valid(nearby[i])) {
            value += nearby[i];
            weight += 1.;
        }
    }
    return value / weight;
}

fn hero_lf_tap(px: vec2f, active_size: vec2f, alloc: vec2f, expect: f32) -> vec4f {
    if (any(px < vec2f(0.5)) || any(px > active_size - vec2f(0.5))) {
        return vec4f(0., 0., 0., -1.);
    }
    // Match the shared active-rectangle clamping; the epsilon prevents
    // bilinear access to an adjacent inactive allocation at the far edge.
    let uv = min(px, max(active_size - vec2f(0.501), vec2f(0.5))) / alloc;
    return gi_visible_bilinear(uv, expect, 0.04 * expect + 0.12,
                               lk_ao, lk_ao_z, lk_ao_samp);
}

fn hero_lf_gather(world: vec3f, dist: f32) -> vec4f {
    let none = vec4f(0., 0., 0., -1.);
    if (look.ao_params.x <= 0.5) { return none; }
    let clip = look.ao_vp * vec4f(world, 1.);
    if (!(clip.w > 0.001)) { return none; }
    let uv = vec2f(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
    // Keep the portrait's original inset offscreen guard.
    if (!all(uv >= vec2f(0.01)) || !all(uv <= vec2f(0.99))) { return none; }
    let z_alloc = textureDimensions(lk_ao_z);
    if (any(z_alloc != textureDimensions(lk_ao))) { return none; }
    let full = vec2f(look.ao_cam.w, look.ao_fwd.w);
    let dims = lf_phase_extent(full, z_alloc);
    if (any(dims <= vec2i(0))) { return none; }
// sf:!DRS+
    // The non-DRS producer must have written the entire allocation.
    if (any(dims != vec2i(z_alloc))) { return none; }
// sf:end
    let expect = dot(world - look.ao_cam.xyz, look.ao_fwd.xyz);
    if (!(expect > 0. && expect < 65504.)) { return none; }
    let active_size = vec2f(dims);
    let alloc = vec2f(z_alloc);
    let p = clamp(lf_phase_uv(uv, full, active_size) * active_size,
                  vec2f(0.5), max(active_size - vec2f(0.5), vec2f(0.5)));
    let center = hero_lf_tap(p, active_size, alloc, expect);
    if (!hero_lf_valid(center)) { return none; }
    if (dist >= 8.5) { return center; }
    let nearby = array(
        hero_lf_tap(p + vec2f(2., 0.), active_size, alloc, expect),
        hero_lf_tap(p - vec2f(2., 0.), active_size, alloc, expect),
        hero_lf_tap(p + vec2f(0., 2.), active_size, alloc, expect),
        hero_lf_tap(p - vec2f(0., 2.), active_size, alloc, expect));
    return hero_lf_merge(center, nearby);
}
"#;

fn install(original: &str) -> Option<String> {
    let phase_src = crate::wgsl!("../surfaces_ao_use.wgsl");
    let start = phase_src.find("fn lf_phase_extent(")?;
    let end = start + phase_src[start..].find("\n// sf:end")?;
    let phase = &phase_src[start..end];
    if !phase.contains("fn lf_phase_uv(") { return None; }

    let anchor = "    // 5-tap denoised screen-space AO fetch close-up";
    let stop = "    return max(irr, vec3<f32>(0.0));";
    if original.matches(anchor).count() != 1 || original.matches(stop).count() != 1 {
        return None;
    }
    let start = original.find(anchor)?;
    let end = start + original[start..].find(stop)?;
    // Keep the exact existing optical expression, including a resident lab
    // overlay that gates the previous-screen bounce for only the face.
    let mut optics = original[start..end].lines().filter_map(|l| {
        let trimmed = l.trim();
        trimmed.starts_with("irr = irr * mix(1.0, clamp(ao_s.a,").then_some(trimmed)
    });
    let optical = optics.next()?;
    if optics.next().is_some() || !optical.ends_with(';') { return None; }
    let receive = format!(
        "    let ao_s = hero_lf_gather(world, dist);\n    if (hero_lf_valid(ao_s)) {{\n        {optical}\n    }}\n"
    );
    let mut source = original.to_owned();
    source.replace_range(start..end, &receive);
    source.push_str("\n");
    source.push_str(phase);
    source.push_str("\n");
    source.push_str(crate::wgsl!("../gi_visible_bilinear.wgsl"));
    source.push_str(&crate::look::sf_select(SUPPORT));
    Some(source)
}

pub(super) fn header(original: &str, debug_ids: bool) -> Option<String> {
    if !enabled() { return None; }
    if !eligible(crate::look::shader_features(), debug_ids) {
        return None;
    }
    let source = install(original);
    if source.is_none() {
        eprintln!("hero light-field receivers unavailable: shared shader contract changed");
    }
    source
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{look::with_shader_features, people_hero::{hero_shader_sources, HeroPeopleFeatures}};

    fn setting<T>(on: bool, f: impl FnOnce() -> T) -> T {
        struct Reset(Option<bool>);
        impl Drop for Reset {
            fn drop(&mut self) { TEST_SETTING.set(self.0); }
        }
        let _reset = Reset(TEST_SETTING.replace(Some(on)));
        f()
    }

    #[test]
    fn hero_light_field_receiver_requires_shared_producer_and_validates() {
        let f = ShaderFeatures {
            rt_gi: true, rt_reflect: true, light_field: true,
            radiance_cache: true, gi_visibility: true, lf_phase_correct: true,
            physical_materials: true, interior_volumes: true,
            ..ShaderFeatures::NONE
        };
        assert!(!requested(&[]));
        assert!(requested(&[SWITCHES[1].into(), SWITCHES[0].into()]));
        assert!(!requested(&[SWITCHES[0].into(), SWITCHES[1].into()]));
        assert!(eligible(f, false));
        assert!(!eligible(f, true));
        assert!(!eligible(ShaderFeatures { lf_phase_correct: false, ..f }, false));
        for drs in [false, true] {
            let (off, on, debug) = with_shader_features(ShaderFeatures { drs, ..f }, || {
                let make = || hero_shader_sources(HeroPeopleFeatures::ALL, false);
                (setting(false, make), setting(true, make),
                 setting(true, || hero_shader_sources(HeroPeopleFeatures::ALL, true)))
            });
            // The ordinary groom and SSS compute modules keep the same source.
            assert_eq!(off.hair, on.hair);
            assert_eq!(off.fur, on.fur);
            assert_eq!(off.ssss_h, on.ssss_h);
            assert_eq!(off.ssss_v, on.ssss_v);
            assert!(!off.light_field_receivers);
            assert!(!debug.light_field_receivers);
            assert!(on.light_field_receivers);
            assert!(!off.skin.contains("fn hero_lf_gather("));
            assert!(!off.eye.contains("fn hero_lf_gather("));
            assert!(on.skin.contains("fn hero_lf_gather("));
            assert!(on.eye.contains("fn hero_lf_gather("));
            let guard = "if (any(dims != vec2i(z_alloc)))";
            assert_eq!(on.skin.contains(guard), !drs);
            assert_eq!(on.eye.contains(guard), !drs);
            crate::cache_visibility_test::validate(&on.skin);
            crate::cache_visibility_test::validate(&on.eye);
        }
    }

    #[test]
    #[ignore = "native GPU merge behavior; run explicitly on a local adapter"]
    fn hero_light_field_receiver_merge_keeps_black_and_rejects_invalid_center() {
        // Extract the exact helper used in the production source. The other
        // helper functions require the frame and two textures.
        let end = SUPPORT.find("fn hero_lf_tap(").unwrap();
        let code = format!(r#"
{}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    let none = vec4f(0.,0.,0.,-1.);
    let black = vec4f(0.,0.,0.,1.);
    let center = select(black, none, i == 0u);
    var nearby = array(none, none, none, none);
    if (i == 0u || i == 2u) {{
        nearby[0] = vec4f(3.,6.,9.,0.25);
    }}
    results[2u*i] = hero_lf_merge(center, nearby);
    results[2u*i+1u] = vec4f(0.);
}}
"#, &SUPPORT[..end]);
        let rows = crate::metal_energy_tests::read_grid(code, 3, 1)
            .expect("native GPU hero gather readback unavailable");
        assert_eq!(&rows[0][..4], &[0.,0.,0.,-1.]);
        assert_eq!(&rows[1][..4], &[0.,0.,0.,1.]);
        assert_eq!(&rows[2][..4], &[1.,2.,3.,0.75]);
    }

    #[test]
    fn hero_light_field_receiver_preserves_face_bounce_overlay() {
        let common = crate::wgsl!("../people_hero_common.wgsl");
        let original = "+ hero_ssgi_bounce(ao_s.rgb) * out_w;";
        let gated = "+ select(vec3f(0.), hero_ssgi_bounce(ao_s.rgb) * out_w, use_screen_bounce);";
        assert_eq!(common.matches(original).count(), 1);
        let overlay = common.replace(original, gated);
        let code = install(&overlay).expect("retains matching lab optical contract");
        assert!(code.contains(gated));
        assert!(!code.contains(original));
    }

    #[test]
    #[ignore = "native GPU producer depth and color textures; run explicitly on a local adapter"]
    fn hero_light_field_receiver_actual_gather_rejects_foreign_and_stale_history() {
        use crate::look::{AO_FORMAT, AO_Z_FORMAT};
        use wgpu::util::{DeviceExt, TextureDataOrder};

        let opts = crate::GpuOptions::default();
        let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts)
            .expect("native GPU hero gather fixture requires an adapter");
        let d = &ctx.device;
        let upload = |format, bytes: &[u8]| {
            d.create_texture_with_data(
                &ctx.queue,
                &wgpu::TextureDescriptor {
                    label: None, size: wgpu::Extent3d { width: 2, height: 2, depth_or_array_layers: 1 },
                    mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                    format, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
                },
                TextureDataOrder::LayerMajor, bytes,
            ).create_view(&Default::default())
        };
        // (0,1) shares depth with the black foreground but has bright color.
        // (1,0) is a different depth and a bright color. Neither may bleed
        // into an exact black sample in the producer rectangle.
        let colors: [[f32; 4]; 4] = [
            [0., 0., 0., 1.], [2., 4., 6., 0.25],
            [9., 9., 9., 0.5], [12., 12., 12., 0.5],
        ];
        let depths: [f32; 4] = [2., 20., 2., 20.];
        let color = upload(AO_FORMAT, bytemuck::cast_slice(&colors.map(|v| v.map(crate::ambient_bake::f16_bits))));
        let depth = upload(AO_Z_FORMAT, bytemuck::cast_slice(&depths));
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let tex = |filterable| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2, multisampled: false,
        };
        let types = [
            tex(true), tex(false),
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false, min_binding_size: None,
            },
        ];
        let entries: Vec<_> = types.into_iter().enumerate().map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None,
        }).collect();
        let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        const N: u32 = 8;
        const BYTES: u64 = N as u64 * 16;
        let output = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: BYTES, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: BYTES, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let resources = [
            wgpu::BindingResource::TextureView(&color), wgpu::BindingResource::TextureView(&depth),
            wgpu::BindingResource::Sampler(&sampler), output.as_entire_binding(),
        ];
        let entries: Vec<_> = resources.into_iter().enumerate().map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: binding as u32, resource,
        }).collect();
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &group, entries: &entries });

        for drs in [false, true] {
            let features = ShaderFeatures {
                rt_gi: true, rt_reflect: true, light_field: true, radiance_cache: true,
                gi_visibility: true, lf_phase_correct: true, drs, ..ShaderFeatures::NONE
            };
            let native = with_shader_features(features, || setting(true, || {
                hero_shader_sources(HeroPeopleFeatures::ALL, false)
            }));
            assert!(native.light_field_receivers);
            let mut code = String::from(r#"
struct Camera {
    ao_params: vec4f, ao_vp: mat4x4f, ao_cam: vec4f, ao_fwd: vec4f,
}
var<private> look: Camera;
@group(0) @binding(0) var lk_ao: texture_2d<f32>;
@group(0) @binding(1) var lk_ao_z: texture_2d<f32>;
@group(0) @binding(2) var lk_ao_samp: sampler;
@group(0) @binding(3) var<storage, read_write> rows: array<vec4f>;
"#);
            // Extract exact functions from the actual constructed skin source, including
            // the DRS specialization. Avoid an independently authored CPU approximation.
            for name in [
                "lf_phase_extent", "lf_phase_uv", "gi_visible_bilinear",
                "hero_lf_valid", "hero_lf_merge", "hero_lf_tap", "hero_lf_gather",
            ] {
                let start = native.skin.find(&format!("fn {name}(")).unwrap();
                let body = &native.skin[start..];
                let end = body.find("\n}").unwrap() + 2;
                code.push_str(&body[..end]);
                code.push('\n');
            }
            code.push_str(r#"
@compute @workgroup_size(1)
fn sample_edges(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    look.ao_params.x = select(1., 0., i == 5u);
    look.ao_vp = mat4x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.),
                         vec4f(0.,0.,1.,0.), vec4f(0.,0.,0.,1.));
    let full = select(select(4., 2., i == 4u), 0., i == 6u);
    look.ao_cam = vec4f(0.,0.,0.,full);
    look.ao_fwd = vec4f(0.,0.,1.,full);
    let point = array(
        vec3f(.125,.125,2.), vec3f(.325,.125,2.),
        vec3f(.375,.125,2.), vec3f(.625,.125,20.),
        vec3f(.7,.7,2.), vec3f(.125,.125,2.),
        vec3f(.125,.125,2.), vec3f(.625,.125,20.))[i];
    let world = vec3f(2.*point.x-1., 1.-2.*point.y, point.z);
    rows[i] = hero_lf_gather(world, select(4., 10., i == 7u));
}
"#);
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("hero LF producer depth probe"), source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: Some(&layout), module: &module, entry_point: Some("sample_edges"),
                compilation_options: Default::default(), cache: None,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(N, 1, 1);
            }
            enc.copy_buffer_to_buffer(&output, 0, &read, 0, BYTES);
            ctx.queue.submit([enc.finish()]);
            let pixels: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            let black = [0., 0., 0., 1.];
            let none = [0., 0., 0., -1.];
            let expected = [black, black, none, colors[1], if drs { black } else { none }, none, none, colors[1]];
            assert_eq!(pixels.len(), expected.len());
            for (i, (actual, want)) in pixels.into_iter().zip(expected).enumerate() {
                for (a, b) in actual.into_iter().zip(want) {
                    assert!((a-b).abs() < 1e-4, "DRS={drs}, test row {i}: actual {actual:?}, expected {want:?}");
                }
            }
        }
    }
}
