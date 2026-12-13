//! A noon interior practical must cast a real shadow without any street,
//! vehicle or other night lighting waking the local shadow pass.
use eo_render::camera::Camera;
use eo_render::interior_volumes::{IV_SEAL_SKY, IV_SEAL_SUN, InteriorVolume};
use eo_render::look::{LightingOptions, LookOptions, ShaderFeatures, with_shader_features};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::shop_lights::{INTERIOR_SHADOW_LIGHT_KIND, INTERIOR_TUBE_X_KIND, interior_practical};
use eo_render::sky::{SkyOptions, WeatherMode};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};
use glam::Vec3;

const W: u32 = 320;
const H: u32 = 192;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const LIGHTING: LightingOptions = LightingOptions { light_shadows: 1, ..LightingOptions::OFF };

fn room(ctx: &GpuContext, blocker: bool) -> Renderer {
    let (mut verts, mut indices, mut objects) = (Vec::new(), Vec::new(), Vec::new());
    let mut slab = |min: [f32; 3], max: [f32; 3]| {
        let base = verts.len() as i32;
        let first = indices.len() as u32;
        for i in 0..8 {
            let pos = std::array::from_fn(|j| if i & (1 << j) == 0 { min[j] } else { max[j] });
            verts.push(Vertex { pos, normal: 0, color: 0xff80_8080 });
        }
        for [a, b, c, d] in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
            indices.extend([a, b, c, a, c, d]);
        }
        objects.push(GpuObject::new(ObjectKind::Building, min, max, first, 36, base));
    };
    slab([-5., 3.8, -5.], [5., 4., 5.]);
    if blocker {
        // At y=5.75 the lamp ray to (+1.4,4,0) crosses x=0.7,z=0.
        // The eye ray to that same patch crosses z=1.75, clear of the slab.
        slab([0.28, 5.5, -0.68], [1.15, 6., 0.68]);
    }
    let mut r = Renderer::from_parts(ctx, &verts, &indices, &objects, FORMAT, 1).unwrap();
    let sky = SkyOptions {
        lights: true, neon_lights: false, shop_light: 0, clouds: false, fog: false,
        shafts: false, bloom: false, taa: false, rain: false, wet: false, ssr: false,
        weather: WeatherMode::Preset(eo_sky::Kind::Clear), ..SkyOptions::default()
    };
    let opts = LookOptions { interior_volumes: true, ao: false, sky, lighting: LIGHTING, ..r.look.options };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(12.0);
    assert!(r.rt_gi().is_none());
    let volume = InteriorVolume::from_basis([-5.; 2], [1., 0.], [0., 1.], [10.; 2], 4., 8., IV_SEAL_SKY | IV_SEAL_SUN).unwrap();
    r.set_interior_volumes(&ctx.queue, &[volume]);
    r
}

fn measure(ctx: &GpuContext, source_lighting: bool, blocker: bool) -> [f64; 2] {
    let r = room(ctx, blocker);
    let cam = Camera::new(Vec3::new(0., 6., 2.), 0., -std::f32::consts::FRAC_PI_4, W as f32 / H as f32);
    let target = Targets::new(&ctx.device, W, H, FORMAT, 1);
    let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("noon interior shadows"),
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    }).create_view(&Default::default());
    let uv = [1.4, -1.4].map(|x| {
        let p = cam.view_proj() * Vec3::new(x, 4., 0.).extend(1.);
        [0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w]
    });
    let samples = eo_render::light_samples::Samples::new(&ctx.device, uv.to_vec()).unwrap();
    assert!(r.light_samples.set(samples).is_ok());
    let raster = || {
        for _ in 0..3 {
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out, None, &target.depth, None);
            ctx.queue.submit(r.finish_frame(enc));
        }
        let read = r.light_samples.get().unwrap().read(ctx).unwrap();
        [0, 1].map(|i: usize| read["layers"]["raster"]["patches"][i]["y"].as_f64().unwrap())
    };
    let lamp = |cd| interior_practical([0., 7.5, 0.], [0., -1., 0.], [1.; 3], cd, 7., 0.5, INTERIOR_TUBE_X_KIND, true);
    r.look.sky.set_shop_lights(&ctx.queue, &[lamp(0.)]);
    let unlit = raster();
    assert_eq!(r.light_shadow.stats().frames, 0, "inactive practical started the shadow pass");
    if source_lighting {
        let (lights, clusters) = r.look.sky.lights_readback(ctx).unwrap();
        assert!(lights.is_empty() && clusters.iter().all(Vec::is_empty));
    }
    r.look.sky.set_shop_lights(&ctx.queue, &[lamp(800.)]);
    let direct = |maps_read: bool| {
        r.light_shadow.set_maps_read(maps_read);
        let lit = raster();
        let (lights, clusters) = r.look.sky.lights_readback(ctx).unwrap();
        assert_eq!(lights.len(), 1);
        assert!(lights[0].intensity > 0. && clusters.iter().any(|c| c.contains(&0)));
        assert_eq!(lights[0].kind, INTERIOR_SHADOW_LIGHT_KIND);
        let delta = [0, 1].map(|i: usize| lit[i] - unlit[i]);
        eprintln!("noon source={source_lighting} box={blocker} maps_read={maps_read} pad={} linear Y dark={unlit:?} lit={lit:?} direct={delta:?}", lights[0].pad);
        if source_lighting {
            let sel = r.light_shadow.readback(ctx).expect("no interior shadow atlas");
            assert_eq!((sel.selected, sel.new_total), (1, 1), "one cached map: {sel:?}");
            assert_eq!(sel.lamps[0].1, 0, "{sel:?}");
            assert_eq!((sel.lamps_shadowed, sel.headlamps_shadowed), (u32::from(maps_read), 0), "{sel:?}");
            assert_eq!(lights[0].pad, if maps_read { 1. } else { -1. });
        } else {
            assert_eq!(r.light_shadow.stats().frames, 0, "the baseline ran the noon shadow pass");
            assert_eq!(lights[0].pad, 0.);
        }
        delta
    };
    let y = direct(true);
    if source_lighting && blocker {
        // Disable only the map read, preserving the light, geometry, cluster
        // order and tile allocation. The same tile must work on restoration.
        let unmasked = direct(false);
        let restored = direct(true);
        assert!(unmasked[0] > 0.005 && y[0].abs() <= 0.02 * unmasked[0]);
        assert!((unmasked[1] - y[1]).abs() <= 0.01 * y[1]);
        for i in 0..2 {
            assert!((restored[i] - y[i]).abs() <= 0.01 * unmasked[i]);
        }
    }
    y
}

#[test]
fn noon_interior_source_alone_shadows_the_blocked_receiver() {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let render = |source_lighting, blocker| {
        let features = ShaderFeatures {
            lx_bits: LIGHTING.mask(),
            interior_volumes: true,
            enclosed_light: true,
            source_lighting,
            ..ShaderFeatures::NONE
        };
        with_shader_features(features, || measure(&ctx, source_lighting, blocker))
    };
    let baseline = render(false, true);
    let bare = render(true, false);
    let blocked = render(true, true);
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "validation error: {err:?}");
    assert!(baseline.into_iter().chain(bare).all(|y| y > 0.005), "either unshadowed path is dark");
    assert!(blocked[0].abs() <= 0.02 * bare[0], "direct light leaks through the box: {blocked:?} vs {bare:?}");
    assert!((blocked[1] - bare[1]).abs() <= 0.01 * bare[1], "box darkens open floor: {blocked:?} vs {bare:?}");
}
