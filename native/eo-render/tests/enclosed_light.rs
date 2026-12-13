//! A matte room lit through a controllable roof and by one clustered light.
//! Read the same floor patch from the production linear HDR target in every state.
//! Requires a GPU adapter.
use eo_render::ambient_bake::f16_value;
use eo_render::camera::Camera;
use eo_render::interior_volumes::{IV_SEAL_SKY, IV_SEAL_SUN, InteriorVolume};
use eo_render::look::{LightingOptions, LookOptions, ShaderFeatures, with_shader_features};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::shop_lights::{INTERIOR_TUBE_X_KIND, interior_practical};
use eo_render::sky::SkyOptions;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::Vec3;

const W: u32 = 128;
const H: u32 = 80;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

// Four walls and a floor. The volume's translucent roof controls sun and sky
// transmission independently. A mesh lid would also cast a permanent shadow.
fn room(ctx: &GpuContext) -> Renderer {
    let verts = std::array::from_fn::<_, 8, _>(|i| Vertex {
        pos: [
            if i & 1 == 0 { -5.0 } else { 5.0 },
            if i & 2 == 0 { 4.0 } else { 8.0 },
            if i & 4 == 0 { -5.0 } else { 5.0 },
        ],
        normal: 0, // flat face normals
        color: 0xff80_8080,
    });
    let indices = [[0, 4, 5, 1], [0, 1, 3, 2], [4, 6, 7, 5], [0, 2, 6, 4], [1, 5, 7, 3]]
        .into_iter()
        .flat_map(|[a, b, c, d]| [a, b, c, a, c, d])
        .collect::<Vec<_>>();
    let obj = GpuObject::new(ObjectKind::Building, verts[0].pos, verts[7].pos, 0, indices.len() as u32, 0);
    // from_parts uses the non-emissive, rough vertex-colour material.
    let mut r = Renderer::from_parts(ctx, &verts, &indices, &[obj], FORMAT, 1).unwrap();
    let sky = SkyOptions { lights: true, clouds: false, fog: false, shafts: false, bloom: false, taa: false, ..SkyOptions::default() };
    let opts = LookOptions { interior_volumes: true, ao: false, sky, lighting: LightingOptions::OFF, ..r.look.options };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(12.0);
    assert!(r.rt_gi().is_none());
    r
}

// Mean linear luminance over the central 8x8 pixels, before exposure or tone mapping.
fn floor_sample(ctx: &GpuContext, r: &Renderer) -> (f32, [f32; 3]) {
    let hdr = r.look.hdr_target(W, H);
    assert_eq!(hdr.texture().format(), wgpu::TextureFormat::Rgba16Float);
    let row = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("room-floor"),
        size: u64::from(row) * 8,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    let mut src = hdr.texture().as_image_copy();
    src.origin = wgpu::Origin3d { x: W / 2 - 4, y: H / 2 - 4, z: 0 };
    enc.copy_texture_to_buffer(
        src,
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(8) } },
        wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).unwrap();
    let mut sum = 0.0;
    let mut rgb = [0.; 3];
    for line in raw.chunks_exact(row as usize) {
        for px in line[..8 * 8].chunks_exact(8) {
            let [r, g, b] = [0, 2, 4].map(|i| f16_value(u16::from_le_bytes([px[i], px[i + 1]])));
            assert!([r, g, b].iter().all(|x| x.is_finite() && *x >= 0.0));
            for (channel, value) in rgb.iter_mut().zip([r, g, b]) {
                *channel += value;
            }
            sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
    }
    (sum / 64.0, rgb.map(|v| v / 64.0))
}

// Optional capture uses the renderer's real post-process target, without
// converting HDR samples into a picture or applying an extra exposure.
fn save_display(ctx: &GpuContext, view: &wgpu::TextureView, enabled: bool, state: &str) {
    let Some(root) = std::env::var_os("EO_ROOM_FRAMES") else { return };
    let side = if eo_render::look::shader_features().source_lighting { "sources" } else if enabled { "on" } else { "off" };
    let dir = std::path::PathBuf::from(root).join(side);
    std::fs::create_dir_all(&dir).unwrap();
    let texture = view.texture();
    let size = texture.size();
    let row = size.width * 4;
    assert_eq!(texture.format(), wgpu::TextureFormat::Rgba8UnormSrgb);
    assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("room display"),
        size: u64::from(row) * u64::from(size.height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(size.height) },
        },
        size,
    );
    ctx.queue.submit([enc.finish()]);
    let pixels = read_mapped(ctx, &buf).unwrap();
    let file = std::fs::File::create_new(dir.join(format!("{state}.png"))).unwrap();
    let mut encoder = png::Encoder::new(file, size.width, size.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let rgb: Vec<_> = pixels.chunks_exact(4).flat_map(|p| p[..3].iter().copied()).collect();
    encoder.write_header().unwrap().write_image_data(&rgb).unwrap();
}

fn measure(ctx: &GpuContext, enabled: bool) {
    let mut r = room(ctx);
    let cam = Camera::new(Vec3::new(0.0, 6.0, 2.0), 0.0, -std::f32::consts::FRAC_PI_4, W as f32 / H as f32);
    let target = Targets::new(&ctx.device, W, H, FORMAT, 1);
    let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("room-screen"),
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    }).create_view(&Default::default());
    let volume = InteriorVolume::from_basis([-5.0, -5.0], [1.0, 0.0], [0.0, 1.0], [10.0; 2], 4.0, 8.0, IV_SEAL_SKY | IV_SEAL_SUN).unwrap();
    let lamp = interior_practical([0.0, 7.5, 0.0], [0.0, -1.0, 0.0], [1.0; 3], 800.0, 7.0, 0.5, INTERIOR_TUBE_X_KIND, false);
    let illuminate = |state: &str, v: InteriorVolume, lights: &[eo_render::shop_lights::GpuShopLight]| {
        r.set_interior_volumes(&ctx.queue, &[v]);
        r.look.sky.set_shop_lights(&ctx.queue, lights);
        for _ in 0..3 {
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out, None, &target.depth, None);
            ctx.queue.submit([enc.finish()]);
        }
        save_display(ctx, &out, enabled, state);
        floor_sample(ctx, &r)
    };
    let sample = |state: &str, v: InteriorVolume, light: bool| {
        illuminate(state, v, if light { std::slice::from_ref(&lamp) } else { &[] }).0
    };
    let sealed = sample("sealed", volume, false);
    let half = sample("half", volume.with_translucent_roof(0.5, 1.0), false);
    let shade = sample("shade", volume.with_translucent_roof(0.0, 1.0), false);
    let sun = sample("sun", volume.with_translucent_roof(0.0, 0.0), false);
    let closed = sample("closed", volume.with_translucent_roof(1.0, 1.0), false);
    let lit = sample("lit", volume, true);
    let off = sample("off", volume, false);
    let authored = sample("authored", volume.with_ambient_floor([1.0; 3], 0.5), false);
    let residual = sealed.max(closed).max(off) / shade;
    eprintln!("enclosed_light={enabled} linear Y: sealed={sealed:.7} half={half:.7} shade={shade:.7} sun={sun:.7} closed={closed:.7} lamp={lit:.7} off={off:.7} authored={authored:.7} direct={:.7} residual={residual:.6}", sun - shade);
    assert!(shade > 0.0 && sun > shade, "the floor must receive both sky and direct sun");
    assert!(sealed < half && half < shade, "opening the diffuse skylight must admit progressively more sky");
    assert!(lit > closed && lit > off, "a local light must switch on and off inside the sealed room");
    if enabled {
        assert!(authored > sealed, "the authored light floor must still reach the room");
        // A sealed room with no source should be black. Allow up to 1% of
        // open shade across devices, including after closing or switching off.
        assert!(residual <= 0.01, "sealed room retains {:.2}% of open shade", residual * 100.0);
        if eo_render::look::shader_features().source_lighting {
            // Same neutral surface, source records only. RGB is linear at
            // unit luminance, as in the runtime light table.
            let make = |colour: [f32; 3], cd: f32| {
                let y = colour[0] * 0.2126 + colour[1] * 0.7152 + colour[2] * 0.0722;
                eo_render::shop_lights::GpuShopLight { colour: colour.map(|c| c / y), candela: cd, ..lamp }
            };
            let warm = make([1., 0.52, 0.22], 200.);
            let cool = make([0.48, 0.72, 1.], 200.);
            let (_, a) = illuminate("warm", volume, &[warm]);
            let (_, b) = illuminate("cool", volume, &[cool]);
            let (_, both) = illuminate("mixed", volume, &[warm, cool]);
            let (_, dim) = illuminate("dim", volume, &[make([1., 0.52, 0.22], 100.)]);
            // Below the former absolute 0.012 incident-power cutoff.
            let (_, low) = illuminate("low", volume, &[make([1., 0.52, 0.22], 0.2)]);
            let (zero, _) = illuminate("zero", volume, &[make([1.; 3], 0.)]);
            let (lights, clusters) = r.look.sky.lights_readback(ctx).unwrap();
            assert!(lights.is_empty() && clusters.iter().all(Vec::is_empty), "unpowered record consumed a cluster slot");
            let short = eo_render::shop_lights::GpuShopLight { range: 0.75, ..lamp };
            let (past, _) = illuminate("outside", volume, &[short]);
            assert!(a[0] > a[1] && a[1] > a[2] && b[2] > b[1] && b[1] > b[0]);
            for i in 0..3 {
                assert!((both[i] - a[i] - b[i]).abs() <= (a[i] + b[i]) * 0.01, "additivity {a:?} {b:?} {both:?}");
                assert!((2. * dim[i] - a[i]).abs() <= a[i] * 0.01, "dimming {a:?} {dim:?}");
                assert!((1000. * low[i] - a[i]).abs() <= a[i] * 0.01, "low power {a:?} {low:?}");
            }
            assert!(zero.max(past) < 0.01 * shade, "non-contributing light leaked");
            eprintln!("HDR warm {a:?} cool {b:?} combined {both:?} half {dim:?} off {zero} out-of-range {past}");
        }
        calibrate_daylight(ctx, &mut r, volume);
    }
}

// Four equal-grey patches of the same floor at one exposure. Uniform reference
// frames isolate the direct and diffuse terms at each view angle. No temporal
// filtering, metering, or mesh shadow may change the analytic roof transmission.
fn calibrate_daylight(ctx: &GpuContext, r: &mut Renderer, room: InteriorVolume) {
    const SIDE: u32 = 256;
    const UV: [[f32; 2]; 4] = [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]];
    let opts = LookOptions { sky: SkyOptions::off(), shadows: false, ..r.look.options };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(12.0);
    r.look.sky.set_shop_lights(&ctx.queue, &[]);
    // Just off vertical to keep a well-defined camera up vector. The four
    // 31x31 footprints lie around (+/-0.93, +/-0.93), clear of the edge fades.
    let cam = Camera::new(Vec3::new(0.0, 7.8, 0.0), 0.0, -89.9_f32.to_radians(), 1.0);
    let target = Targets::new(&ctx.device, SIDE, SIDE, FORMAT, 1);
    let output = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("daylight calibration"),
        size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    }).create_view(&Default::default());
    let samples = eo_render::light_samples::Samples::new(&ctx.device, UV.to_vec()).unwrap();
    assert!(r.light_samples.set(samples).is_ok());
    let capture = |volumes: &[InteriorVolume]| {
        r.set_interior_volumes(&ctx.queue, volumes);
        r.update(&ctx.queue, &cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &output, None, &target.depth, None);
        ctx.queue.submit(r.finish_frame(enc));
        r.light_samples.get().unwrap().read(ctx).unwrap()
    };
    let luminance = |frame: &serde_json::Value, layer: &str| {
        let l = &frame["layers"][layer];
        assert_eq!(l["size"], serde_json::json!([SIDE, SIDE]));
        assert_eq!(l["patches"].as_array().unwrap().len(), UV.len());
        [0, 1, 2, 3].map(|i: usize| l["patches"][i]["y"].as_f64().unwrap())
    };

    let unlit = luminance(&capture(&[room]), "scene");
    let shade = luminance(&capture(&[room.with_translucent_roof(0.0, 1.0)]), "scene");
    let sun = luminance(&capture(&[]), "scene");
    // Off-centre transmission distinguishes the skylight from its complement.
    let sky_t = [1.0, 1.0, 0.375, 0.0];
    let sun_t = [1.0, 0.0, 0.0, 0.0];
    let volumes = [0, 1, 2, 3].map(|i: usize| {
        let origin = UV[i].map(|v| if v < 0.5 { -2.3 } else { 0.3 });
        InteriorVolume::from_basis(origin, [1.0, 0.0], [0.0, 1.0], [2.0; 2], 4.0, 8.0, IV_SEAL_SKY | IV_SEAL_SUN)
            .unwrap()
            .with_translucent_roof((1.0 - sky_t[i]) as f32, (1.0 - sun_t[i]) as f32)
    });
    let frame = capture(&volumes);
    save_display(ctx, &output, true, "transmission");
    let scene = luminance(&frame, "scene");
    let display = luminance(&frame, "display");
    let expected = [0, 1, 2, 3].map(|i: usize| {
        unlit[i] + sky_t[i] * (shade[i] - unlit[i]) + sun_t[i] * (sun[i] - shade[i])
    });
    eprintln!("daylight [sun, shade, 3/8 sky, sealed] linear Y {scene:.6?}, reference {expected:.6?}, display Y {display:.6?}");
    let exposure = r.look.frame().exposure;
    for i in 0..UV.len() {
        assert!(sun[i] > shade[i] && shade[i] > 0.0 && unlit[i] >= 0.0 && unlit[i] <= 0.01 * shade[i]);
        // One percent of open shade allows for half-float rounding across frames.
        assert!((scene[i] - expected[i]).abs() <= 0.01 * shade[i], "patch {i} daylight transmission");
        // The display transform is nonlinear. Apply the CPU reference to the
        // patch's measured HDR colour, then compare in sRGB code values.
        let mean = &frame["layers"]["scene"]["patches"][i]["mean"];
        let rgb = [0, 1, 2].map(|k: usize| mean[k].as_f64().unwrap());
        let [red, green, blue] = eo_look::tone::display(rgb, exposure, UV[i].map(f64::from)).map(eo_look::math::srgb_to_linear);
        let post_y = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
        let delta = (eo_look::math::linear_to_srgb(display[i]) - eo_look::math::linear_to_srgb(post_y)).abs();
        // Same two-code allowance as gpu_post_equals_cpu_display_transform.
        assert!(delta * 255.0 <= 2.0, "patch {i} display Y {} vs {post_y}", display[i]);
    }
    for values in [scene, display] {
        assert!(values.windows(2).all(|p| p[0] > p[1]), "daylight separation {values:?}");
    }
}

#[test]
fn source_lighting_gpu_tagged_lights_add_dim_and_respect_range() {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let features = ShaderFeatures {
        interior_volumes: true,
        source_lighting: true,
        enclosed_light: true,
        ..ShaderFeatures::NONE
    };
    with_shader_features(features, || measure(&ctx, true));
}

#[test]
fn closed_room_blocks_daylight_but_accepts_local_light() {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    for enclosed_light in [false, true] {
        let features = ShaderFeatures { interior_volumes: true, enclosed_light, ..ShaderFeatures::NONE };
        with_shader_features(features, || measure(&ctx, enclosed_light));
    }
}

// The centre patch is 3 cm inside the front wall. Keep one real floor,
// camera and sky while isolating lateral vs overhead transmission. Disable
// mesh shadows so the volume alone determines visibility in this control.
#[test]
fn enclosed_light_roof_sides_gpu_near_wall() {
    use eo_render::interior_volumes::{IV_PORTAL_BACK, IV_PORTAL_FRONT};
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let features = ShaderFeatures { interior_volumes: true, enclosed_light: true, ..ShaderFeatures::NONE };
    with_shader_features(features, || {
        let mut r = room(&ctx);
        let opts = LookOptions { sky: SkyOptions::off(), shadows: false, ..r.look.options };
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(12.0);
        r.look.sky.set_shop_lights(&ctx.queue, &[]);
        let mut cam = Camera::new(Vec3::new(0., 5., -4.96825), 0., -89.9_f32.to_radians(), W as f32 / H as f32);
        cam.fov_y_deg = 10.;
        let target = Targets::new(&ctx.device, W, H, FORMAT, 1);
        let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("roof sides"),
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }).create_view(&Default::default());
        let v = InteriorVolume::from_basis([-5.; 2], [1., 0.], [0., 1.], [10.; 2], 4., 8., IV_SEAL_SKY | IV_SEAL_SUN)
            .unwrap()
            .with_portal_fade(0.25);
        let sample = |name, volume| {
            r.set_interior_volumes(&ctx.queue, &[volume]);
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out, None, &target.depth, None);
            ctx.queue.submit(r.finish_frame(enc));
            save_display(&ctx, &out, true, name);
            floor_sample(&ctx, &r).0
        };
        let clear = sample("wall-clear", v.with_skylight(0., 0.));
        let sky = sample("wall-sky", v.with_skylight(0., 1.));
        let narrow = sample("wall-one-percent", v.with_skylight(0.99, 1.));
        let shut = sample("wall-shut", v.with_skylight(1., 1.));
        let back = sample("wall-back", v.with_roof_sides(1., 1., IV_PORTAL_BACK));
        let open = sample("wall-front", v.with_roof_sides(1., 1., IV_PORTAL_FRONT));
        let partial = sample("wall-front-partial", v.with_roof_sides(0.99, 1., IV_PORTAL_FRONT));
        let legacy = sample("wall-canopy", v.with_translucent_roof(0.99, 1.));
        eprintln!("near wall linear Y clear={clear} sky={sky} 1%={narrow} shut={shut} back={back} front={open} partial={partial} canopy={legacy}");
        assert!(clear > sky && sky > 0. && shut.max(back) <= 0.01 * sky);
        assert!(((narrow - shut) / (sky - shut) - 0.01).abs() <= 0.001);
        // At 3 cm into a 25 cm fade the predicted transmission is
        // 1 - smoothstep(0, .25, .03) = .960256. Allow for the 8x8 footprint.
        assert!((open / clear - 0.960256).abs() < 0.01);
        assert!((partial - legacy).abs() < 0.001 * clear);
        assert!((open - partial).abs() < 0.001 * clear);
    });
}
