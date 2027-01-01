//! Compare physical toroidal slots on either side of the same camera crossing.
use super::{RadianceCache, with_lumen_radiance_cache};
use crate::look::{self, ShaderFeatures};
use crate::radiance_cache::{CASCADES, IRR_OCT, IRR_TILE, MAX_ACTIVE_PROBES, TOTAL_PROBES};
use crate::rt_scene::{RtGeom, RtKey, RtScene, RtSceneInit};
use crate::scene::{ObjectKind, Vertex};
use glam::Vec3;
use wgpu::BufferUsages as B;
use wgpu::util::DeviceExt;

fn sample(ctx: &crate::GpuContext, cache: &RadianceCache, x: u32) -> Vec<Vec<f32>> {
    // Read only the interior of one probe per level, from both the
    // irradiance and incident-radiance banks. Alpha encodes hit distance.
    let extent = wgpu::Extent3d {
        width: IRR_OCT,
        height: IRR_OCT,
        depth_or_array_layers: 2 * CASCADES as u32,
    };
    let row = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * extent.height * extent.depth_or_array_layers),
        mapped_at_creation: false,
        usage: B::COPY_DST | B::MAP_READ,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    let mut src = cache.irr_view().texture().as_image_copy();
    src.origin = wgpu::Origin3d {
        x: x * IRR_TILE + 1,
        y: 1,
        z: 0,
    };
    enc.copy_texture_to_buffer(
        src,
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(IRR_OCT),
            },
        },
        extent,
    );
    ctx.queue.submit([enc.finish()]);
    let rgb: Vec<Vec<f32>> = crate::read_mapped(ctx, &buf)
        .unwrap()
        .chunks_exact((IRR_OCT * row) as usize)
        .map(|layer| {
            layer
                .chunks_exact(row as usize)
                .flat_map(|line| line[..(IRR_OCT * 8) as usize].chunks_exact(8))
                .flat_map(|pixel| pixel[..6].chunks_exact(2))
                .map(|half| crate::ambient_bake::f16_value(u16::from_le_bytes([half[0], half[1]])))
                .collect()
        })
        .collect();
    assert_eq!(rgb.len(), 2 * CASCADES);
    for bank in &rgb {
        assert!(bank.iter().all(|x| x.is_finite() && *x >= 0.));
        assert!(bank.iter().any(|x| *x > 0.), "empty probe");
    }
    rgb
}

#[test]
fn lumen_radiance_cache_world_radiance_survives_scroll_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let f = ShaderFeatures {
        rt_gi: true,
        radiance_cache: true,
        surface_lighting: true,
        ..ShaderFeatures::NONE
    };
    look::with_shader_features(f, || {
        with_lumen_radiance_cache(true, || {
            let (d, q) = (&ctx.device, &ctx.queue);
            let upload = |contents: &[u8], usage| {
                d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage,
                })
            };
            let mut light = vec![0f32; look::LOOK_UNIFORM_BYTES / 4];
            light[2] = 1.;
            light[16..19].copy_from_slice(&[1., 0.5, 0.25]);
            light[20..23].copy_from_slice(&[0.25, 0.5, 1.]);
            let look_buf = upload(bytemuck::cast_slice(&light), B::UNIFORM);
            // A wall between the two world locations sharing physical slot 11.
            let verts =
                [[16.5, -300., -300.], [16.5, 0., 300.], [16.5, 300., -300.]].map(|pos| Vertex {
                    pos,
                    normal: 0x81,
                    color: 0xffffff,
                });
            let vb = upload(bytemuck::cast_slice(&verts), B::STORAGE | B::BLAS_INPUT);
            let ib = upload(
                bytemuck::cast_slice(&[0u32, 1, 2]),
                B::STORAGE | B::BLAS_INPUT,
            );
            let material = upload(bytemuck::cast_slice(&[0f32; 64]), B::STORAGE);
            let scene = RtScene::new(
                d,
                q,
                RtSceneInit {
                    vertex_buf: &vb,
                    index_buf: &ib,
                    material_buf: &material,
                    look_buf: &look_buf,
                    kit_albedo_view: None,
                    kit_orm_view: None,
                    kit_normal_view: None,
                    kit_layers: 1,
                },
            );
            scene.add(
                RtKey::Cell(0, 0),
                vec![RtGeom {
                    base_vertex: 0,
                    first_index: 0,
                    vertex_count: 3,
                    index_count: 3,
                    material: 0,
                    kind: ObjectKind::Terrain as u32,
                }],
                Vec3::new(16.5, -300., -300.),
                Vec3::new(16.5, 300., 300.),
            );
            let cache = RadianceCache::new(d, &scene);
            let cold = cache.lumen_radiance_cache_report();
            assert_eq!(cold["active"], false);
            assert_eq!(cold["refinement"]["directions_dispatched"], 0);
            let mut frame = 0;
            let mut run = |x: f32, count: usize| {
                let eye = Vec3::X * x;
                for _ in 0..count {
                    frame += 1;
                    let mut enc = d.create_command_encoder(&Default::default());
                    scene.update(&mut enc, eye);
                    cache.encode(q, &mut enc, eye, &scene, frame);
                    q.submit([enc.finish()]);
                }
                let report = cache.lumen_radiance_cache_report();
                assert_eq!(report["pending_cells"], 0);
                report
            };
            let sweep = TOTAL_PROBES.div_ceil(MAX_ACTIVE_PROBES);
            run(0.1, sweep);
            let center = sample(&ctx, &cache, 0);
            let east = sample(&ctx, &cache, 11);
            let scrolled = run(-0.1, 1);
            assert_eq!(scrolled["active"], true);
            assert_eq!(
                scrolled["refinement"]["directions_dispatched"],
                cache.stats().probes_updated * 64
            );
            for grid in scrolled["cascade_schedule"]["grids"].as_array().unwrap() {
                assert!(grid["scrolled_cells"].as_u64().unwrap() > 0);
            }
            let west = sample(&ctx, &cache, 11);
            let moved = sample(&ctx, &cache, 0);
            cache.reset();
            let reset = cache.lumen_radiance_cache_report();
            assert_eq!(reset["active"], false);
            assert_eq!(reset["refinement"]["fallback"], "world reset");
            run(-0.1, sweep);
            let fresh = sample(&ctx, &cache, 11);
            let peak = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
            };
            for layer in 0..2 * CASCADES {
                let stay = peak(&center[layer], &moved[layer]);
                let replaced = peak(&east[layer], &west[layer]);
                let residual = peak(&west[layer], &fresh[layer]);
                eprintln!(
                    "layer {layer} peak radiance delta retained {stay}, replaced {replaced}, fresh {residual}"
                );
                // Allow two binary16 steps at unit radiance after temporal blending.
                assert!(stay <= 2. / 1024. && residual <= 2. / 1024.);
                assert!(
                    replaced > 0.01,
                    "same slot must see opposite sides of the wall"
                );
            }
        })
    });
}

/// Aim 32 directions at each hemisphere. A single changed ray faces up,
/// so its light must be absent from all the other upward irradiance taps
/// on the first retrace. The other 31 may keep their steady history.
#[test]
fn lumen_radiance_cache_refines_static_directions_without_stale_irradiance_gpu() {
    let update = crate::wgsl!("radiance_update.wgsl");
    let start = update.find("fn lrc_refine(").unwrap();
    let end = update[start..].find("@compute").unwrap() + start;
    let src = format!(
        r#"
const LK_PI = 3.141592653589793;
@group(0) @binding(0) var<storage,read_write> output:array<vec4f>;
var<private> decision:u32;
fn lrc_observe(code:u32) {{ decision=code; }}
fn rc_sanitize_rgb(v:vec3f)->vec3f {{ return v; }}
fn lrc_ray(i:u32)->vec3f {{ return vec3f(0.,select(1.,-1.,i>=32u),0.); }}
{}
@compute @workgroup_size(8,8)
fn furnace(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) i:u32){{
    let test=select(0u,group.x,i==0u);
    var before=2.;
    var after=2.;
    var tag=1.;
    var alpha=.25;
    switch test {{
        case 1u: {{ before=3.; }}
        case 2u: {{ before=65504.; }}
        case 3u: {{ after=65504.; }}
        case 4u: {{ tag=2.; }}
        case 6u: {{ after=-2.; }}
        case 7u: {{ tag=0.; }}
        case 8u: {{ alpha=1.; }}
        case 9u: {{ before=65504.; after=65504.; }}
        default: {{}}
    }}
    let old=vec4f(4.,0.,0.,before);
    let sample=lrc_refine(vec4f(0.,0.,0.,after),old,tag,test==5u,alpha);
    let irradiance=lrc_convolve(i,sample.rgb);
    if(i==0u){{ output[group.x*2u]=vec4f(sample.r,sample.w,f32(decision),0.); }}
    if(i==1u){{ output[group.x*2u+1u]=vec4f(irradiance/LK_PI,sample.r); }}
}}
"#,
        &update[start..end]
    );
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 10, 1) else {
        return;
    };
    for (i, row) in rows.iter().enumerate() {
        let reason = [109., 111., 111., 111., 110., 110., 111., 108., 108., 109.][i];
        let expected = if reason == 109. { 3. } else { 0. };
        let depth = match i {
            3 | 9 => 65504.,
            6 => -2.,
            _ => 2.,
        };
        assert_eq!(row[..4], [expected, depth, reason, 0.], "trace {i}");
        let mean = (31. * 3. + expected) / 32.;
        assert!((row[4] - mean).abs() < 1e-5, "irradiance {i}: {row:?}");
        assert_eq!(row[5..], [0., 0., 3.], "stable neighbor {i}");
    }
}
