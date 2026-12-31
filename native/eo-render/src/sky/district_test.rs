//! The production light gather and the actual ground pool texture must
//! agree on who owns a district, including a resident tile with no lamps.
use super::{CLUSTERS, LAMP_MAP_ORIGIN_M, LAMP_MAP_TEXEL_M, SkyOptions};
use crate::camera::Camera;
use crate::look::{LightingOptions, LookOptions, ShaderFeatures, with_shader_features};
use crate::props::GpuLampLight;
use crate::scene::{GpuObject, ObjectKind, Vertex};
use crate::{GpuContext, GpuOptions, Renderer};
use eo_sky::lights::{LampKind, LampLight};
use wgpu::BufferUsages as Usage;

fn buffer(ctx: &GpuContext, size: u64, usage: Usage) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
}

#[test]
fn source_lighting_district_ownership_gpu() {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let d = &ctx.device;
    let q = &ctx.queue;
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);

    // The existing texture needs no COPY_SRC usage. Read its unfiltered
    // nominal lux at the exact foot of the street lamp, x=z=4 m.
    assert_eq!(LAMP_MAP_ORIGIN_M + 1536.5 * LAMP_MAP_TEXEL_M, 4.);
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("district lamp pool probe"),
        source: wgpu::ShaderSource::Wgsl(r#"
            @group(0) @binding(0) var pools: texture_2d<f32>;
            @group(0) @binding(1) var<storage, read_write> out_lux: f32;
            @compute @workgroup_size(1) fn read_pool() {
                out_lux = textureLoad(pools, vec2i(1536), 0).r;
            }
        "#.into()),
    });
    let probe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &shader, entry_point: Some("read_pool"),
        compilation_options: Default::default(), cache: None,
    });
    let lux = buffer(&ctx, 4, Usage::STORAGE | Usage::COPY_SRC);
    let read = buffer(&ctx, 4, Usage::MAP_READ | Usage::COPY_DST);
    let props = buffer(&ctx, 64, Usage::STORAGE | Usage::COPY_DST);
    let count = buffer(&ctx, 16, Usage::STORAGE | Usage::COPY_DST);

    let street = LampLight {
        pos: [4., 8., 4.], dir: [0., -1., 0.], color: [1.; 3], range: 13.6,
        candela: 480., cos_outer: 75_f64.to_radians().cos(),
        cos_inner: 60_f64.to_radians().cos(), kind: LampKind::Street,
    };
    let spot = LampLight { pos: [3., 7., 4.], candela: 180., range: 9., ..street };
    let point = LampLight {
        pos: [5., 7., 4.], kind: LampKind::Point, candela: 90., cos_outer: -1., cos_inner: 0., ..street
    };
    let district = GpuLampLight {
        pos: [4., 9., 4.], colour: eo_sky::lights::street_lamp_color().map(|v| v as f32),
        range: 17., intensity: 150., angle: 75_f32.to_radians(), penumbra: 0.2,
        decay: 2., source_lift: 2.85, kind: eo_props::Model::LampCobra as u32, pad: [0, 1, 0],
    };
    q.write_buffer(&props, 0, bytemuck::bytes_of(&district));
    let cam = Camera::new(glam::Vec3::new(4., 4., 8.), 0., 0., 16. / 9.);
    let cell = (8 + CLUSTERS[0] * (4 + CLUSTERS[1] * 7)) as usize;
    let key = (0, 0);

    // (`--lamp-ownership`) The third set adds the gather's bit per static lamp
    // to source lighting. Who owns a district is the same with or without it.
    for (source_lighting, lamp_ownership) in [(false, false), (true, false), (true, true)] {
        let f = ShaderFeatures { source_lighting, lamp_ownership, ..ShaderFeatures::NONE };
        with_shader_features(f, || {
            let floor = [[0., 0., 0.], [4., 0., 8.], [8., 0., 0.]]
                .map(|pos| Vertex { pos, normal: 0, color: 0xff80_8080 });
            let obj = GpuObject::new(ObjectKind::Building, [0.; 3], [8., 0., 8.], 0, 3, 0);
            let mut r = Renderer::from_parts(&ctx, &floor, &[0, 1, 2], &[obj], wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            let options = SkyOptions {
                lights: true, lamp_units: false, lamp_bounce: false, clouds: false, fog: false, taa: false,
                ..SkyOptions::default()
            };
            let opts = LookOptions { sky: options, lighting: LightingOptions::OFF, ..r.look.options };
            r.look.set_options(d, opts);
            r.look.set_time_of_day(21.);
            let sky = &r.look.sky;
            assert_eq!(sky.set_lamps_with_registered_prefix(q, &[spot, point, street], 2), 3);
            sky.bind_props(Some((&props, &count)));
            let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &probe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&sky.lamp_map_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: lux.as_entire_binding() },
                ],
            });

            let resident = std::slice::from_ref(&district);
            let empty: &[GpuLampLight] = &[];
            let phases = [
                ("initial", None), ("empty", Some(empty)), ("occupied", Some(resident)),
                ("repeated", Some(resident)), ("cleared", Some(empty)), ("evicted", None),
            ];
            for (phase, tile) in phases {
                if source_lighting {
                    if phase != "initial" {
                        sky.set_district_lights(q, key, tile);
                    }
                } else {
                    sky.set_props_tiles(q, tile.map(|_| key).into_iter());
                }
                let has_prop = tile.is_some_and(|lamps| !lamps.is_empty());
                q.write_buffer(&count, 0, bytemuck::bytes_of(&u32::from(has_prop)));
                r.update(q, &cam);
                let mut enc = d.create_command_encoder(&Default::default());
                sky.encode_lights(&mut enc, None);
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&probe);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                enc.copy_buffer_to_buffer(&lux, 0, &read, 0, 4);
                q.submit([enc.finish()]);
                let pool = f32::from_ne_bytes(crate::read_mapped(&ctx, &read).unwrap().try_into().unwrap());
                let (records, cells) = sky.lights_readback(&ctx).unwrap();
                let ids = &cells[cell];
                eprintln!("source_lighting={source_lighting} {phase}: {} frame lights, {} receiver lights, {pool:.5} lux", records.len(), ids.len());
                let registered = source_lighting || tile.is_none();
                let expected = 2 * usize::from(registered) + usize::from(tile.is_none()) + usize::from(has_prop);
                assert_eq!(records.len(), expected, "{phase} {records:?}");
                assert_eq!(ids.len(), expected, "{phase} receiver cluster");
                for (i, l) in records.iter().enumerate() {
                    assert!(l.intensity.is_finite() && l.intensity > 0.);
                    if source_lighting {
                        let mapped = l.pos[0] == 4.;
                        assert_eq!(l.pad, if mapped { 0.25 } else { 0. }, "{phase} wrong frame ownership {l:?}");
                    }
                    assert!(ids.contains(&(i as u32)), "{phase} missed {l:?}");
                }
                let find = |x: f32| records.iter().find(|l| l.pos[0] == x);
                assert_eq!(find(3.).is_some(), registered, "{phase} explicit spot");
                assert_eq!(find(5.).is_some(), registered, "{phase} explicit point");
                if registered {
                    let s = find(3.).unwrap();
                    let p = find(5.).unwrap();
                    assert_eq!(s.kind, if source_lighting { 3 } else { 0 });
                    assert_eq!(p.kind, 2);
                    if source_lighting {
                        assert_eq!((s.range, s.size), (9., 0.));
                        assert!((s.intensity / p.intensity - 2.).abs() < 1e-5);
                    }
                }
                if tile.is_none() {
                    let l = find(4.).expect("street fallback missing");
                    assert_eq!((l.kind, l.pos), (0, [4., 8., 4.]));
                } else if has_prop {
                    assert!(find(4.).expect("resident lamp missing").pos[1] >= 9.);
                } else {
                    assert!(find(4.).is_none(), "{phase} resident tile restored the fallback");
                }

                if source_lighting {
                    // Nadir E = I / h². The fallback has 480 cd at 4 m.
                    // Resident post calibration is 30 lx at its own foot.
                    let expected_lux = if has_prop {
                        30. * eo_look::math::luminance(district.colour.map(f64::from)) as f32
                    } else if tile.is_none() {
                        480. / (4. * 4.)
                    } else {
                        0.
                    };
                    // One binary16 ULP below 32 lux, exactly black without a lamp.
                    let tol = if expected_lux > 0. { 1. / 64. } else { 0. };
                    assert!((pool - expected_lux).abs() <= tol, "{phase} {pool} vs {expected_lux} lux");
                } else {
                    // The old map bakes the extra spot into the same texel
                    // and ignores residency, even with an empty tile.
                    assert!(pool > 30., "missing legacy contamination: {pool}");
                }
            }

            // The same two explicit lights and one fallback are visible to
            // both lens paths at 700 m. No local receiver is in range there.
            // Cross sprite reach, reload an empty district, then evict it.
            // The bits exist only with lamp ownership. Keep the eight draw
            // and count words and sample the claims after both histograms.
            assert_eq!(sky.lamp_ownership(), lamp_ownership);
            assert_eq!(sky.counter.size(), super::light_counter_bytes(lamp_ownership));
            assert_eq!(sky.counter.size(), if lamp_ownership { 552 + 8192 } else { 552 });
            if source_lighting {
                let claim_bytes = (sky.counter.size() - super::LIGHT_COUNTER_BYTES).min(4);
                let stats = buffer(&ctx, 32 + claim_bytes, Usage::MAP_READ | Usage::COPY_DST);
                let copy_stats = |enc: &mut wgpu::CommandEncoder| {
                    enc.copy_buffer_to_buffer(&sky.counter, 0, &stats, 0, 32);
                    if claim_bytes != 0 {
                        enc.copy_buffer_to_buffer(&sky.counter, super::LIGHT_COUNTER_BYTES, &stats, 32, claim_bytes);
                    }
                };
                for (distance, resident, sprites, claimed) in [
                    (700., false, 3, 7), (4050., false, 0, 0), (4050., true, 0, 4),
                    (700., true, 2, 7), (700., false, 3, 7),
                ] {
                    sky.set_district_lights(q, key, resident.then_some(empty));
                    let eye = glam::Vec3::new(4., 4., 4. + distance);
                    r.update(q, &Camera::new(eye, 0., 0., 16. / 9.));
                    let mut enc = d.create_command_encoder(&Default::default());
                    sky.encode_lights(&mut enc, None);
                    copy_stats(&mut enc);
                    q.submit([enc.finish()]);
                    let result: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &stats).unwrap());
                    assert_eq!((result[0], result[5]), (0, sprites),
                        "distance {distance} resident {resident} lamp ownership {lamp_ownership}");
                    if lamp_ownership {
                        assert_eq!(result[8], claimed, "distance {distance} resident {resident}");
                    } else {
                        assert_eq!(result.len(), 8, "no bit is kept without lamp ownership");
                    }
                }
                if lamp_ownership {
                    // With far sprites attached, the far sprite is the brighter draw of
                    // all three lamps at 700 m (its fade-in ends at 650 m): the lenses
                    // stand down, so no lamp is marked, and the sprites stay (their
                    // pools, glare and glitter). Detached, the lenses own the lamps again.
                    for (far_lamps, claimed) in [(3, 0), (0, 7)] {
                        sky.set_far_lamps(far_lamps);
                        sky.set_district_lights(q, key, None);
                        r.update(q, &Camera::new(glam::Vec3::new(4., 4., 704.), 0., 0., 16. / 9.));
                        let mut enc = d.create_command_encoder(&Default::default());
                        sky.encode_lights(&mut enc, None);
                        copy_stats(&mut enc);
                        q.submit([enc.finish()]);
                        let result: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &stats).unwrap());
                        assert_eq!((result[5], result[8]), (3, claimed), "{far_lamps} far sprites attached");
                    }
                }
            }
        });
    }
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "district fixture validation error: {error:?}");
}
