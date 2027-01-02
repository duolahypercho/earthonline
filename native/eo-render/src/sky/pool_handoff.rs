//! Exercise both producer permutations and the actual gather → rank → cluster sequence.
use super::SkyOptions;
use crate::camera::Camera;
use crate::look::{LightingOptions, LookOptions, ShaderFeatures, with_shader_features};
use crate::scene::{GpuObject, ObjectKind, Vertex};
use crate::{GpuContext, GpuOptions, Renderer};
use eo_sky::lights::{LampKind, LampLight};

#[test]
fn pool_handoff_tags_match_across_direct_and_clustered_gpu() {
    for restir_di in [false, true] {
        let features = ShaderFeatures { restir_di, source_lighting: true, ..ShaderFeatures::NONE };
        let source = with_shader_features(features, super::lights_source).replace(
            "@group(0) @binding(0) var<uniform> skyu: Sky;", "var<private> skyu: Sky;",
        );
        let probe = r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    skyu.cluster.y = 300.;
    skyu.cam_fwd.z = -1.;
    skyu.spare.w = select(1., 2., id.x == 1u);
    var l: SkyLight;
    l.kind = select(0u, 3u, id.x == 1u);
    l.pos.z = -282.;
    let at_edge = lt_pool_tag(l, 14., 282., 0.);
    let outside = lt_pool_tag(l, 13.9, 282., 0.);
    let registered_tag = lt_pool_tag(l, 0., 282., 200.);
    l.pos.z = -156.;
    let radial = lt_pool_tag(l, 14., 156., 200.);
    let inside = lt_pool_tag(l, 13.9, 156., 200.);
    let i = 2u * id.x;
    results[i] = vec4f(at_edge, outside, radial, inside);
    l.pad = -999.625;
    let floor_tag = lt_pool_tag(l, 14., 156., 200.);
    l.pad = 0.;
    skyu.spare.w = select(0., -1., id.x == 1u);
    let disabled = lt_pool_tag(l, 14., 156., 200.);
    l.kind = 4u;
    skyu.spare.w = 1.;
    results[i + 1u] = vec4f(registered_tag, disabled, floor_tag, lt_pool_tag(l, 14., 156., 200.));
}
"#;
        let tags = crate::metal_energy_tests::read_grid(source + probe, 2, 1).expect("GPU required");
        for row in tags {
            assert_eq!(row, [0.375, 0.25, 0.375, 0.25, 0., 0.25, -999.625, 0.], "DI {restir_di}");
        }
    }
}

#[test]
fn pool_handoff_holds_the_matching_list_cells_and_reach_gpu() {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("GPU required");
    let d = &ctx.device;
    let q = &ctx.queue;
    let features = ShaderFeatures { source_lighting: true, ..ShaderFeatures::NONE };
    with_shader_features(features, || {
        let floor = [[0., 0., 0.], [4., 0., 8.], [8., 0., 0.]]
            .map(|pos| Vertex { pos, normal: 0, color: 0xff80_8080 });
        let obj = GpuObject::new(ObjectKind::Building, [0.; 3], [8., 0., 8.], 0, 3, 0);
        let mut r = Renderer::from_parts(&ctx, &floor, &[0, 1, 2], &[obj], wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let options = SkyOptions {
            lights: true, lamp_units: false, lamp_bounce: false, clouds: false, fog: false, taa: false,
            ..SkyOptions::default()
        };
        let look = LookOptions { sky: options, lighting: LightingOptions::OFF, ..r.look.options };
        r.look.set_options(d, look);
        r.look.set_time_of_day(21.);
        let sky = &r.look.sky;
        let street = |z: f64| LampLight {
            pos: [0., 8., -z], dir: [0., -1., 0.], color: [1.; 3], range: 13.6, candela: 480.,
            cos_outer: 75_f64.to_radians().cos(), cos_inner: 60_f64.to_radians().cos(), kind: LampKind::Street,
        };
        let mut lamps = vec![street(293.)]; // Explicit spot adjacent to a mapped lamp.
        lamps.extend((40..58).map(|z| street(f64::from(z))));
        lamps.extend([street(165.), street(190.), street(294.)]);
        assert_eq!(sky.set_lamps_with_registered_prefix(q, &lamps, 1), lamps.len());
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 8, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gather = |yaw| {
            r.update(q, &Camera::new(glam::Vec3::new(0., 8., 0.), yaw, 0., 16. / 9.));
            let mut enc = d.create_command_encoder(&Default::default());
            sky.encode_lights(&mut enc, None);
            enc.copy_buffer_to_buffer(&sky.clusters, sky.clusters.size() - 4, &read, 0, 4);
            enc.copy_buffer_to_buffer(&sky.counter, 32, &read, 4, 4);
            q.submit([enc.finish()]);
            let bytes = crate::read_mapped(&ctx, &read).unwrap();
            let active = f32::from_ne_bytes(bytes[..4].try_into().unwrap());
            let next = f32::from_ne_bytes(bytes[4..].try_into().unwrap());
            let (records, cells) = sky.lights_readback(&ctx).unwrap();
            (records, cells, active, next)
        };
        let (uncapped, _, active, _) = gather(0.);
        assert_eq!(active, 0.);
        assert_eq!(uncapped.len(), lamps.len());
        for l in uncapped {
            let tag = if l.pos[2] == -293. { 0. } else if l.pos[2] == -294. { 0.375 } else { 0.25 };
            assert_eq!(l.pad, tag, "{l:?}");
        }
        // Simulate a prior full list. A sparse gather expands that reach
        // exactly once. The pool must see the cutoff used during admission.
        q.write_buffer(&sky.counter, 32, &200f32.to_ne_bytes());
        let (records, cells, active, next) = gather(0.);
        assert_eq!(records.len(), 20);
        assert!(cells.iter().any(|c| !c.is_empty()));
        for l in &records {
            assert_eq!(l.pad, if l.pos[2] <= -165. { 0.375 } else { 0.25 }, "{l:?}");
        }
        assert_eq!(active, 200.);
        assert!((next - 204.5).abs() < 1e-4, "unexpected next reach {next}");
        let away = std::f32::consts::PI;
        let (held, held_cells, held_reach, _) = gather(away);
        assert_eq!(held, records);
        assert_eq!(held_cells, cells);
        assert_eq!(held_reach, active);
        let (dark, empty, _, _) = gather(away);
        assert!(dark.is_empty() && empty.iter().all(Vec::is_empty));

        // An intentional switch-off must retire the prior list immediately.
        assert!(gather(0.).0.len() > 16);
        sky.set_options(SkyOptions { lights: false, ..options });
        assert!(gather(away).0.is_empty());
        sky.set_options(options);
        assert!(gather(away).0.is_empty());
    });
}
