//! Trace light from a white lamp bouncing off a red wall behind the camera.
//! The GPU readback uses the same world-space irradiance sampler as reflections.
use eo_render::ambient_bake::f16_value;
use eo_render::authored::GpuMaterial;
use eo_render::camera::Camera;
use eo_render::look::{LightingOptions, LookOptions, ShaderFeatures, with_shader_features};
use eo_render::radiance_cache::{self, RadianceCache};
use eo_render::rt_scene::{self, RtGeom, RtKey};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::shop_lights::{INTERIOR_TUBE_X_KIND, interior_practical};
use eo_render::sky::SkyOptions;
use eo_render::{GpuContext, GpuOptions, Renderer, RendererInit, Targets, read_mapped, wgpu};
use glam::Vec3;

const W: u32 = 128;
const H: u32 = 80;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const PANEL: RtKey = RtKey::Model(1);
const PANEL_MIN: Vec3 = Vec3::new(-12.0, -3.0, 4.99);
const PANEL_MAX: Vec3 = Vec3::new(12.0, 12.0, 5.01);

const RECEIVER_Z: f32 = -11.8;

const SHUTTER_Y: f32 = 9.0;

fn chamber(ctx: &GpuContext, explicit_gi: bool) -> (Renderer, RtGeom, RtGeom) {
    chamber_with_roof(ctx, explicit_gi, true)
}

fn chamber_with_roof(ctx: &GpuContext, explicit_gi: bool, roof: bool) -> (Renderer, RtGeom, RtGeom) {
    let mut verts = vec![];
    let mut indices = vec![];
    // Inward-facing walls. The red +Z wall and lamp are behind the camera.
    // The -Z wall is the diffuse receiver for GI and a mirror for reflections.
    let corners: [_; 8] = std::array::from_fn(|i| [
        if i & 1 == 0 { -12.0 } else { 12.0 },
        if i & 2 == 0 { -3.0 } else { 12.0 },
        if i & 4 == 0 { -12.0 } else { 7.0 },
    ]);
    for face in [[0, 1, 3, 2], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3], [4, 6, 7, 5]] {
        // The solar test leaves the roof open and closes it with the movable
        // shutter. All enclosed-light tests retain the original six faces.
        if !roof && face == [2, 3, 7, 6] {
            continue;
        }
        let color = match face {
            [4, 6, 7, 5] => 0xff00_00e8,
            [0, 1, 3, 2] if explicit_gi => 0xffaa_aaaa,
            _ => 0xff00_0000,
        };
        let start = verts.len() as u32;
        verts.extend(face.map(|i| Vertex { pos: corners[i], normal: 0, color }));
        indices.extend([0, 1, 2, 0, 2, 3].map(|i| start + i));
    }
    // Landmark carries exact vertex colours. Building would procedurally
    // stamp windows across these walls and the opaque shutter in rt_hit_ex.
    let mut mirror = GpuObject::new(ObjectKind::Landmark, corners[0], corners[3], 0, 6, 0);
    mirror.material = u32::from(!explicit_gi);
    let walls = GpuObject::new(ObjectKind::Landmark, corners[0], corners[7], 6, indices.len() as u32 - 6, 0);
    // Reserve a black shutter in the same geometry arena. It only enters the
    // traced scene when inserted below, between the light and the red wall.
    let panel = RtGeom {
        base_vertex: verts.len() as u32,
        vertex_count: 4,
        first_index: indices.len() as u32,
        index_count: 6,
        material: 0,
        kind: ObjectKind::Landmark as u32,
    };
    let shutter = if explicit_gi {
        [2, 3, 7, 6].map(|i| [corners[i][0], SHUTTER_Y, corners[i][2]])
    } else {
        [4, 6, 7, 5].map(|i| [corners[i][0], corners[i][1], 5.0])
    };
    for pos in shutter {
        verts.push(Vertex { pos, normal: 0, color: 0xff00_0000 });
    }
    indices.extend([0, 1, 2, 0, 2, 3]);
    // A separate neutral diffuse sheet on the opposite wall, only inserted
    // after the single-bounce run. Its near side lies beyond the lamp's range.
    let receiver = RtGeom { base_vertex: verts.len() as u32, first_index: indices.len() as u32, ..panel };
    for i in [0, 1, 3, 2] {
        let [x, y, _] = corners[i];
        verts.push(Vertex { pos: [x, y, RECEIVER_Z], normal: 0, color: 0xffaa_aaaa });
    }
    indices.extend([0, 1, 2, 0, 2, 3]);
    let mut polished = GpuMaterial::vertex_colour();
    polished.params[0] = 0.04; // below RR_MIRROR, and below the hybrid screen-space trace's roughness range
    let mut r = Renderer::from_init(ctx, &RendererInit {
        vertices: &verts,
        indices: &indices,
        objects: &[mirror, walls],
        extra_vertices: 0,
        extra_indices: 0,
        materials: &[GpuMaterial::vertex_colour(), polished],
        groups: &[],
        hlod_enter_m: 0.0,
        hlod_exit_m: 0.0,
        kit_layers: 0,
        kit_res: 1,
        color_format: FORMAT,
        sample_count: 1,
        multiplier: 1,
        debug_ids: false,
        blend_first_object: 0,
    }).unwrap();
    let sky = SkyOptions { lights: true, clouds: false, fog: false, shafts: false, bloom: false, taa: false, ..SkyOptions::default() };
    let opts = LookOptions {
        lighting: LightingOptions { rt_reflect: !explicit_gi, rt_gi: explicit_gi, ..LightingOptions::OFF },
        rt_refine: true,
        rt_local_lights: !explicit_gi,
        radiance_cache: true,
        dynamic_lighting: true,
        hybrid_reflect: !explicit_gi,
        interior_volumes: roof,
        ao: false,
        sky,
        ..r.look.options
    };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(12.0);
    (r, panel, receiver)
}

// Read only the production cache. No light data or material colours are bound here.
fn sampler<'a>(ctx: &'a GpuContext, rc: &'a RadianceCache) -> impl Fn() -> [[f32; 4]; 5] + 'a {
    let d = &ctx.device;
    let src = radiance_cache::sample_wgsl_at(0) + r#"
@group(1) @binding(0) var<storage, read_write> result: array<vec4f, 5>;
@compute @workgroup_size(1)
fn read_room() {
    let p = vec3f(0.0, 2.5, 0.0);
    let n = vec3f(0.0, 0.0, 1.0);
    result[0] = rc_sample_irradiance(p, n, n);
    result[1] = rc_sample_irradiance(p, -n, -n);
    // No X component of either bias, so this point is exactly on the near boundary.
    let edge = vec3f(rc.origin_spacing[0].x, p.y, p.z);
    result[2] = rc_eval_cascade(0u, edge, n, n);
    result[3] = rc_sample_irradiance(edge, n, n);
    result[4] = rc_sample_irradiance(vec3f(10000.0), n, n);
}
"#;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("sample-room"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(rc.sample_bind_group_layout()), Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("read-room"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("read_room"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = move |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 5 * 16, usage, mapped_at_creation: false });
    let result = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: result.as_entire_binding() }],
    });
    move || {
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, rc.sample_bind_group(), &[]);
            pass.set_bind_group(1, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let staging = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        enc.copy_buffer_to_buffer(&result, 0, &staging, 0, result.size());
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_read_unaligned(&read_mapped(ctx, &staging).unwrap())
    }
}

// Read the linear output before compositing and validate the receiving surface.
fn traced_rgb(ctx: &GpuContext, (rgb, z): (wgpu::TextureView, wgpu::TextureView)) -> Vec3 {
    let row = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let patch_bytes = u64::from(row) * 8;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("traced-patch-readback"),
        size: 2 * patch_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    for (view, offset) in [(&rgb, 0), (&z, patch_bytes)] {
        let tex = view.texture();
        let mut src = tex.as_image_copy();
        src.origin = wgpu::Origin3d { x: tex.width() / 2 - 4, y: tex.height() / 2 - 4, z: 0 };
        enc.copy_texture_to_buffer(
            src,
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(row), rows_per_image: Some(8) } },
            wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
        );
    }
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).unwrap();
    let (colour, depth) = raw.split_at(patch_bytes as usize);
    // Directional GI stores an angular ratio alongside the receiver depth.
    let depth_stride = z.texture().format().block_copy_size(None).expect("copyable traced depth") as usize;
    let mut sum = Vec3::ZERO;
    for y in 0..8 {
        for x in 0..8 {
            let j = y * row as usize + x * depth_stride;
            let z = f32::from_le_bytes(depth[j..j + 4].try_into().unwrap());
            assert!((z - 12.0).abs() < 0.05, "invalid traced receiver depth at ({x}, {y}): {z}");
            let i = y * row as usize + x * 8;
            let c = Vec3::from_array([i, i + 2, i + 4].map(|k| f16_value(u16::from_le_bytes([colour[k], colour[k + 1]]))));
            assert!(c.is_finite() && c.min_element() >= 0.0);
            sum += c;
        }
    }
    sum / 64.0
}

// The first frame that clears 90% of the change and stays there through
// the end of this observation. Counts are actual GPU probe updates, including
// other cascades, since the switch. Check the amplitude separately below.
fn response(label: &str, start: f32, samples: &[(f32, u64)]) {
    let end = samples.last().unwrap().0;
    assert!(start.is_finite() && end.is_finite() && start != end, "{label}: no change");
    let i = samples.iter().rposition(|(x, _)| (x - start) / (end - start) < 0.9).map_or(0, |k| k + 1);
    eprintln!("dynamic_light {label} sustained_90_frame={} probes={} start={start:.7} end={end:.7}", i + 1, samples[i].1);
}

fn frame_targets(ctx: &GpuContext) -> (Targets, wgpu::TextureView) {
    let targets = Targets::new(&ctx.device, W, H, FORMAT, 1);
    let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    }).create_view(&Default::default());
    (targets, out)
}

fn exercise(ctx: &GpuContext) {
    let (r, panel, receiver) = chamber(ctx, false);
    let rc = r.radiance_cache().expect("world-space radiance cache");
    let reflections = r.rt_reflect().expect("reflection pass");
    let read = sampler(ctx, rc);
    let cam = Camera::new(Vec3::new(0.0, 2.5, 0.0), 0.0, 0.0, W as f32 / H as f32);
    let (targets, out) = frame_targets(ctx);
    // Kind 11 joins the traced local-light list. The practical's range reaches
    // the view frustum, but its downward/backward cone points at the red wall.
    let lamp = interior_practical([0.0, 7.0, 3.0], [0.0, -0.75, 0.66], [1.0; 3], 5000.0, 14.0, 0.5, INTERIOR_TUBE_X_KIND, true);
    let frame = |camera: &Camera| {
        r.update(&ctx.queue, camera);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &out, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
        read()
    };
    let measure = |label: &str, frames: u32, start: Option<f32>| {
        let before = rc.stats();
        let prev_refl = reflections.stats().traced_frames;
        let mut samples = Vec::new();
        let mut last = [[0.0; 4]; 5];
        for _ in 0..frames {
            last = frame(&cam);
            if start.is_some() {
                assert!(last[0][0].is_finite() && last[0][3] > 0.5, "{label}: lost center coverage");
                samples.push((last[0][0], rc.stats().probes_updated - before.probes_updated));
            }
        }
        if let Some(initial) = start {
            response(label, initial, &samples);
        }
        let [toward, away, edge, next, outside] = last;
        let mirror = traced_rgb(ctx, reflections.result_views().unwrap());
        let after = rc.stats();
        let updates = after.probes_updated - before.probes_updated;
        let traced = reflections.stats().traced_frames - prev_refl;
        eprintln!("dynamic_light {label} probes={updates} reflected_frames={traced} mirror_rgb={mirror:?} toward={toward:?} away={away:?} edge={edge:?} next={next:?} outside={outside:?}");
        assert!(updates > 0 && after.traced_frames > before.traced_frames && traced > 0);
        for s in [toward, away, edge, next, outside] {
            assert!(s.iter().all(|v| v.is_finite() && *v >= 0.0) && s[3] <= 1.0, "{label}: {s:?}");
        }
        assert!(toward[3] > 0.5 && away[3] > 0.5, "{label}: valid probes inside the room");
        assert_eq!(edge[3], 0.0, "near grid weight must fade to zero at the boundary");
        assert!(next[3] > 0.0, "next cascade must cover the near grid boundary");
        assert_eq!(outside, [0.0; 4], "no wrapped cache data outside the district grid");
        (toward, away, mirror)
    };
    // Initial frames fill the 16,128 slots; a near-grid refresh takes 12
    // frames at the rolling 512 probes/frame share. Never reset between states.
    let (dark, _, mirror_dark) = measure("dark", 20, None);
    r.look.sky.set_shop_lights(&ctx.queue, &[lamp]);
    let (lit, away, mirror_lit) = measure("on", 18, Some(dark[0]));
    r.rt_add(PANEL, vec![panel], PANEL_MIN, PANEL_MAX);
    let (blocked, _, mirror_blocked) = measure("panel in", 18, Some(lit[0]));
    r.rt_remove(PANEL);
    let (reopened, _, mirror_open) = measure("panel out", 18, Some(blocked[0]));
    r.look.sky.set_shop_lights(&ctx.queue, &[]);
    let (off, _, mirror_off) = measure("off", 18, Some(reopened[0]));
    assert!(lit[0] > 1e-4 && lit[0] > 4.0 * lit[1].max(lit[2]), "white light must bounce red");
    assert!(lit[0] > 4.0 * away[0], "the reflected energy comes from behind the camera");
    assert!(dark[0] < lit[0] * 0.1 && off[0] < lit[0] * 0.1, "switching off must clear the bounce");
    assert!(blocked[0] < lit[0] * 0.1 && reopened[0] > lit[0] * 0.25, "the moving shutter must block and restore the bounce");
    assert!(mirror_lit.x > 1e-4 && mirror_lit.x > 4.0 * mirror_lit.y.max(mirror_lit.z), "the mirror must reflect the red wall");
    assert!(mirror_lit.x > 2.0 * mirror_dark.x && mirror_open.x > 2.0 * mirror_off.x, "lamp switches must reach the mirror");
    assert!(mirror_blocked.x < 0.1 * mirror_lit.x.min(mirror_open.x), "the mirror must reflect the shutter while it covers the wall");

    // The lamp cannot reach the neutral sheet directly. It must illuminate
    // the red wall first, then the sheet must return that red irradiance.
    // The same -Z samples above faced a black wall with the lamp switched on.
    assert!(lamp.pos[2] - RECEIVER_Z > lamp.range);
    r.rt_add(
        RtKey::Model(2),
        vec![receiver],
        Vec3::new(-12.0, -3.0, RECEIVER_Z - 0.01),
        Vec3::new(12.0, 12.0, RECEIVER_Z + 0.01),
    );
    // In steady state the near cascade refreshes 256 probes per frame.
    // Three complete sweeps allow the first return to reach the second wall.
    let sweep = radiance_cache::CASCADE_COUNTS[0].div_ceil(256);
    let secondary = |camera: &Camera, label: &str, start: Option<f32>| {
        let begin = rc.stats().probes_updated;
        let mut samples = Vec::new();
        let mut back = [0.0; 4];
        for _ in 0..3 * sweep {
            back = frame(camera)[1];
            assert!(back[3] > 0.5 && back.iter().all(|x| x.is_finite() && *x >= 0.0), "{label}: {back:?}");
            samples.push((back[0], rc.stats().probes_updated - begin));
        }
        if let Some(initial) = start {
            response(label, initial, &samples);
        }
        eprintln!("dynamic_light {label} return={back:?}");
        back
    };
    let unlit = secondary(&cam, "receiver dark", None);
    r.look.sky.set_shop_lights(&ctx.queue, &[lamp]);
    let returned = secondary(&cam, "receiver on", Some(unlit[0]));
    let gain = returned[0] - unlit[0];
    assert!(gain > 1e-3 && gain > 4.0 * away[0] && gain < lit[0], "the unlit sheet must return additional, attenuated red light");
    assert!(gain > 4.0 * (returned[1] - unlit[1]).abs().max((returned[2] - unlit[2]).abs()), "the extra bounce must carry the wall colour");

    // Turn around and move two near-grid cells. The red wall enters the view
    // and new probe slices are exposed while the sample point remains covered.
    let turned = Camera::new(Vec3::new(0.0, 2.5, -5.0), std::f32::consts::PI, 0.0, cam.aspect);
    let before = rc.stats().probes_scrolled;
    let [front, back, ..] = frame(&turned);
    let scrolled = rc.stats().probes_scrolled - before;
    eprintln!("dynamic_light disocclusion scrolled={scrolled} toward={front:?} away={back:?}");
    assert!(scrolled > 0 && scrolled < radiance_cache::TOTAL_PROBES as u64);
    assert!(front[3] > 0.5 && back[3] > 0.5 && front[0] > lit[0] * 0.25 && back[0] > gain * 0.25);
    r.look.sky.set_shop_lights(&ctx.queue, &[]);
    let cleared = secondary(&turned, "receiver off", Some(back[0]));
    assert!(cleared[0] < unlit[0] + gain * 0.1, "the second return must fade after the lamp goes out");
}

fn ray_context() -> Option<GpuContext> {
    let opts = GpuOptions::default();
    let was_wanted = rt_scene::wanted();
    rt_scene::set_wanted(true);
    let gpu = GpuContext::new(GpuContext::create_instance(&opts), None, opts);
    rt_scene::set_wanted(was_wanted);
    let ctx = gpu.expect("a GPU adapter is required");
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return None;
    }
    Some(ctx)
}

#[test]
fn offscreen_bounce_tracks_lamp_and_blocker() {
    let Some(ctx) = ray_context() else { return };
    let features = ShaderFeatures {
        dynamic_lighting: true,
        radiance_cache: true,
        rt_reflect: true,
        hybrid_reflect: true,
        rt_refine: true,
        interior_volumes: true,
        ..ShaderFeatures::NONE
    };
    with_shader_features(features, || exercise(&ctx));
}

#[test]
fn traced_gi_shadows_the_lamp_not_the_receiver() {
    let Some(ctx) = ray_context() else { return };
    let features = ShaderFeatures {
        dynamic_lighting: true,
        radiance_cache: true,
        rt_gi: true,
        rt_refine: true,
        interior_volumes: true,
        ..ShaderFeatures::NONE
    };
    with_shader_features(features, || {
        let (mut r, shutter, _) = chamber(&ctx, true);
        assert!(r.rt_reflect().is_none());
        let cam = Camera::new(Vec3::new(0.0, 2.5, 0.0), 0.0, 0.0, W as f32 / H as f32);
        let (targets, out) = frame_targets(&ctx);
        let lamp = interior_practical([0.0, 11.0, 3.0], [0.0, -0.9, 0.43], [1.0; 3], 5000.0, 14.0, 0.5, INTERIOR_TUBE_X_KIND, true);

        // Build the actual G-buffer, scene and lamp list with traced local light
        // disabled. Freeze these unlit probes for the entire GI measurement.
        r.set_keep_depth(true);
        r.look.sky.set_shop_lights(&ctx.queue, &[lamp]);
        r.update(&ctx.queue, &cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &out, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
        let (lights, _) = r.look.sky.lights_readback(&ctx).unwrap();
        assert!(lights.iter().any(|l| l.kind == 11 && l.intensity > 0.0), "missing practical");
        // The unlit frame skips the RT light-list merge. Populate it once
        // from the frozen sky lights before toggling the hit-light gate.
        // Running another complete frame would update the unlit probes.
        r.look.options.rt_local_lights = true;
        let scene = r.rt_scene().unwrap();
        let gi = r.rt_gi().unwrap();
        let rc = r.radiance_cache().unwrap();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        scene.sync_dynamic_lights(&mut enc, None, cam.eye, &r.look);
        ctx.queue.submit([enc.finish()]);

        let depth = r.scene_depth(&targets.depth);
        let normal = r.rt_composite().unwrap().view(eo_render::rt_composite::GSlot::N).unwrap();
        let probes = rc.stats().probes_updated;
        let frames = gi.stats().traced_frames;
        let instances = scene.stats().instances;
        assert!(probes > 0 && frames > 0 && instances > 0);
        const STEPS: u64 = 12;
        let measure = |enabled, expected_instances| {
            scene.set_local_lights_enabled(enabled);
            for _ in 0..STEPS {
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                scene.update(&mut enc, cam.eye);
                gi.encode_with_rc(&mut enc, scene, &r.look, &depth, &normal, Some(rc.sample_bind_group()), None).unwrap();
                ctx.queue.submit([enc.finish()]);
            }
            assert_eq!(scene.stats().instances, expected_instances);
            traced_rgb(&ctx, gi.result_views().unwrap())
        };

        let dark = measure(false, instances);
        // A horizontal shutter under the lamp leaves the paths from the
        // receiver to the lower red wall clear. A panel in front of the wall
        // would hide a missing hit-to-light visibility test.
        r.rt_add(
            PANEL,
            vec![shutter],
            Vec3::new(-12.0, SHUTTER_Y - 0.01, -12.0),
            Vec3::new(12.0, SHUTTER_Y + 0.01, 7.0),
        );
        let blocked = measure(true, instances + 1);
        r.rt_remove(PANEL);
        let open = measure(true, instances);
        let off = measure(false, instances);
        eprintln!("dynamic_light rt_gi dark={dark:?} shutter={blocked:?} open={open:?} off={off:?}");
        assert_eq!(rc.stats().probes_updated, probes, "probe feedback contaminated GI measurement");
        assert_eq!(gi.stats().traced_frames - frames, 4 * STEPS);
        assert!(open.x > 1e-4 && open.x > 4.0 * open.y.max(open.z), "missing red return");
        assert!(dark.x.max(off.x) < 0.1 * open.x, "local lamp control did not clear GI");
        assert!(blocked.x < 0.1 * open.x, "light leaked through the opaque shutter");
    });
}

// Read the actual per-frame light list and secondary shading on the same
// committed hit. No light values are bound by the probe. Only the comparison
// conductor finish is synthetic, to put both materials at identical incidence.
#[test]
fn source_practical_gpu() {
    // Same equipment, registrations and expiry checks on each launch setting.
    check_practicals(false);
    check_practicals(true);
}

fn practical_features(rt_interior_emitters: bool) -> ShaderFeatures {
    ShaderFeatures {
        dynamic_lighting: true,
        radiance_cache: true,
        rt_reflect: true,
        hybrid_reflect: true,
        rt_refine: true,
        interior_volumes: true,
        supermarket: true,
        interior_pbr: true,
        surface_lighting: true,
        rt_interior_emitters,
        source_lighting: true,
        ..ShaderFeatures::NONE
    }
}

fn practical_probe(features: ShaderFeatures) -> String {
    const PROBE: &str = r#"
@group(1) @binding(0) var<storage, read_write> result: array<vec4f, 11>;
@compute @workgroup_size(1)
fn read_practical() {
    // The eye ray starts behind the shutter. Only the light ray can be blocked.
    let o = vec3f(0., 2.5, 6.);
    let d = vec3f(0., 0., 1.);
    let h = rt_hit(o, d, 0.005, 60.);
    let p = o + d * h.t + h.n * clamp(h.t * 0.008, 0.004, 0.03);
    var copper = h;
    copper.albedo = vec3f(0.95, 0.64, 0.54);
    copper = rt_finish(copper, 0.5, 1.);
    var spec = vec3f(0.);
    let direct = rt_eval_local_lights(p, h.n, copper, -d, &spec);
    let diffuse = rt_hit_light_ex(h, o, d, 0., 60., 1., false);
    let metal = rt_hit_light_ex(copper, o, d, 0., 60., 1., true);
    let count = rt_local_count[0];
    var li: RtLocalLight;
    if (count > 0u) { li = rt_fetch_local_light(0u); }
    result[0] = vec4f(h.albedo, h.t);
    result[1] = vec4f(h.n, rt_water.lights.x);
    result[2] = vec4f(li.intensity, li.range, f32(li.kind), f32(count));
    result[3] = vec4f(diffuse, rt_interior_k());
    result[4] = vec4f(metal, rt_int.params.light_scale.w);
    result[5] = direct;
    result[6] = vec4f(spec, rt_in_interior_lights(p));
    result[7] = vec4f(li.pos, select(0., 1., h.hit));
    // Exercise the same helper compiled into the raster light loop.
    result[8] = vec4f(lk_interior_diffuser_d2(0., 0.),
        lk_interior_diffuser_d2(0.09, 1.2), lk_interior_diffuser_d2(1., 1.2),
        lk_interior_diffuser_d2(16., 1.2));
    result[9] = vec4f(li.dir, li.cos_outer);
    result[10] = vec4f(li.cos_inner, li.size, 0., 0.);
}

@compute @workgroup_size(1)
fn read_floor() {
    // Real chamber floor at y=-3. Only the diffuse swatch is synthetic.
    // A one-metre hit puts the refined shading point 8 mm above the plane.
    for (var i = 0u; i < 2u; i++) {
        let x = select(0., 5.492 * sqrt(1. / (0.45 * 0.45) - 1.), i == 1u);
        let o = vec3f(x, -2., 4.90);
        let d = vec3f(0., -1., 0.);
        var h = rt_hit(o, d, 0.005, 60.);
        h.albedo = vec3f(0.5);
        let p = o + d * h.t + h.n * clamp(h.t * 0.008, 0.004, 0.03);
        var spec = vec3f(0.);
        result[i * 3u] = vec4f(h.n, select(0., h.t, h.hit));
        result[i * 3u + 1u] = rt_eval_local_lights(p, h.n, h, -d, &spec);
        let bounce = rt_hit_light_ex(h, o, d, 0., 60., 0., false);
        result[i * 3u + 2u] = vec4f(bounce, rt_in_interior_lights(p));
    }
    result[6] = vec4f(f32(rt_local_count[0]), rt_int.params.light_scale.w, rt_interior_k(), rt_water.lights.x);
}
"#;
    with_shader_features(features, || rt_scene::module_source(PROBE))
}

// Compile the actual hit and floor probes even on hosts without a ray adapter.
#[test]
fn source_practical_shaders_validate() {
    use wgpu::naga;
    for emitters in [false, true] {
        for source_lighting in [false, true] {
            let src = practical_probe(ShaderFeatures { source_lighting, ..practical_features(emitters) });
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }
}

fn check_practicals(rt_interior_emitters: bool) {
    use eo_render::shop_lights::{GpuShopLight, INTERIOR_SHADOW_FLAG, INTERIOR_TUBE_Y_KIND, INTERIOR_TUBE_Z_KIND};
    use rt_scene::{RtInteriorBox, RtInteriorLight};
    use std::f32::consts::PI;

    let Some(ctx) = ray_context() else { return };
    let features = practical_features(rt_interior_emitters);
    with_shader_features(features, || {
        let (r, panel, _) = chamber(&ctx, false);
        r.look.set_time_of_day(0.0);
        let scene = r.rt_scene().expect("inline ray scene");
        let (targets, out) = frame_targets(&ctx);
        let cam = Camera::new(Vec3::new(0.0, 2.5, 0.0), PI, 0.0, W as f32 / H as f32);
        let d = &ctx.device;
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)],
            immediate_size: 0,
        });
        let compile = |source_lighting| {
            let src = practical_probe(ShaderFeatures { source_lighting, ..features });
            d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("practical-hit"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let pipeline = |module: &wgpu::ShaderModule, entry: &'static str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let shader = compile(true);
        let current = pipeline(&shader, "read_practical");
        let floor = pipeline(&shader, "read_floor");
        let legacy = pipeline(&compile(false), "read_practical");
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 11 * 16, usage, mapped_at_creation: false,
        });
        let result = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let staging = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: result.as_entire_binding() }],
        });
        let read = |pipe: &wgpu::ComputePipeline| {
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&result, 0, &staging, 0, result.size());
            ctx.queue.submit([enc.finish()]);
            bytemuck::pod_read_unaligned::<[[f32; 4]; 11]>(&read_mapped(&ctx, &staging).unwrap())
        };

        let practical = |shadowed| interior_practical(
            [0.0, 2.5, 4.90], [0.0, 0.0, 1.0], [1.0; 3], 5000.0, 8.0, 0.5, INTERIOR_TUBE_X_KIND, shadowed,
        );
        let tube = practical(false);
        let hero = practical(true);
        let dedicated = RtInteriorLight::from_shop_light(&tube).unwrap();
        assert!(RtInteriorLight::from_shop_light(&GpuShopLight { dir: [0.0; 3], ..tube }).is_none());
        assert!(RtInteriorLight::from_shop_light(&GpuShopLight { dir: [f32::NAN, 0.0, 1.0], ..tube }).is_none());
        let room = RtInteriorBox {
            origin_xz: [-12.0, -12.0], across_xz: [1.0, 0.0], back_xz: [0.0, 1.0],
            extent_xz: [24.0, 20.0], y_range: [1.0, 11.0],
        };
        let check_sources = |label: &str, lamps: &[GpuShopLight], inside: bool, extra: &[RtInteriorLight],
                             enabled: bool, sources: &[(f32, f32)]| {
            scene.set_interior(inside.then_some(room), extra);
            r.look.sky.set_shop_lights(&ctx.queue, lamps);
            r.update(&ctx.queue, &cam);
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
            // Flip only the hit-light gate, leaving the real frame list bound.
            if !enabled { scene.set_local_lights_enabled(false); }
            let a = read(&current);
            eprintln!("{label}: list={:?} diffuse={:?} metal={:?} incident={:?}", a[2], a[3], a[4], a[5]);
            assert!(a.iter().flatten().all(|v| v.is_finite()), "{label} {a:?}");
            assert_eq!(a[7][3], 1.0, "{label} missed wall");
            for (got, expected) in a[8].into_iter().zip([0.3725, 0.85, 1.76, 16.76]) {
                assert!((got - expected).abs() < 1e-5, "{label} raster diffuser: {got} != {expected}");
            }
            assert!((a[0][3] - 1.0).abs() < 1e-5 && a[0][0] > 0.5 && a[0][1] + a[0][2] < 1e-5);
            assert!(a[1][2] < -0.9999 && a[1][3] == u8::from(enabled) as f32);
            assert_eq!(a[4][3], extra.len() as f32, "{label} dedicated count");
            assert_eq!(a[6][3], u8::from(inside) as f32, "{label} enclosure");
            let terms = r.look.sky.terms().expect("the submitted sky must publish its lamp schedule");
            let requested = r.look.sky_terms().unwrap();
            assert_eq!(requested.lamp_units_per_lux, terms.lamp_units_per_lux);
            assert_eq!(requested.lamps_on, terms.lamps_on);
            assert!(terms.lamps_on > 0.9999);
            let k = (terms.lamp_units_per_lux * 0.48) as f32;
            assert!(k > 0.0);
            if inside || !extra.is_empty() {
                assert!((a[3][3] / k - 1.0).abs() < 1e-5, "{label} secondary lamp scale {:?} != {k}", a[3]);
            }
            if let Some(l) = lamps.first() {
                if l.range > 0.0 && l.candela > 0.0 {
                    assert_eq!(a[2][3], 1.0, "{label} frame count");
                    assert_eq!(a[2][2], if *l == tube { 4.0 } else { 11.0 }, "{label} tag");
                    assert_eq!(a[2][1], l.range);
                    assert_eq!(a[7][..3], l.pos);
                    let expected = RtInteriorLight::from_shop_light(l).unwrap();
                    assert_eq!(a[9][..3], expected.dir_pad[..3], "{label} direction");
                    assert_eq!(a[9][3], expected.size_cone_kind[1], "{label} outer cosine");
                    assert_eq!(a[10][0], expected.size_cone_kind[2], "{label} inner cosine");
                    assert_eq!(a[10][1], expected.size_cone_kind[0], "{label} width");
                    assert!((a[2][0] / (k * l.candela) - 1.0).abs() < 1e-4, "{label} upload");
                }
            } else {
                assert_eq!(a[2][3], 0.0, "{label} stale frame lights");
            }
            // Analytic head-on response. The traced hit is 1 m away so the
            // refined shading point is offset 8 mm from the z=7 wall.
            let dist = 7.0_f32 - 0.008 - 4.90;
            // Sum the expected physical sources independently of order and GPU ownership.
            let irradiance: f32 = sources.iter().map(|&(cd, size)| {
                let d2 = if rt_interior_emitters {
                    dist.powi(2).max(0.04) + 0.45 * size.clamp(0.25, 1.2) + 0.22
                } else {
                    dist.powi(2)
                };
                cd * k * (1.0 - (dist / 8.0).powi(4)).powi(2) / d2
            }).sum();
            for (c, f0) in [0.95, 0.64, 0.54].into_iter().enumerate() {
                let diffuse = irradiance * a[0][c] / PI;
                let metal = irradiance * f0 / (4.0 * PI * 0.5_f32.powi(4));
                for (i, expected) in [(3, diffuse), (4, metal), (5, irradiance), (6, metal)] {
                    // The raw integrator has no enable bit. Its caller gates
                    // both actual material responses on the runtime switch.
                    if !enabled && i >= 5 { continue; }
                    assert!((a[i][c] - expected).abs() <= 1e-6 + 0.001 * expected,
                        "{label}: [{i}][{c}] expected {expected} got {a:?}");
                }
            }
        };

        let check = |label: &str, lamps: &[GpuShopLight], inside: bool, extra: &[RtInteriorLight],
                     enabled: bool, expected_cd: f32| {
            let size = lamps.first().map(|l| l.area)
                .or_else(|| extra.first().map(|l| l.size_cone_kind[0])).unwrap_or(0.0);
            check_sources(label, lamps, inside, extra, enabled, &[(expected_cd, size)]);
        };
        check("empty", &[], false, &[], true, 0.0);
        check("tube", &[tube], false, &[], true, 5000.0);
        // Negative controls use the old specialization on identical GPU data.
        assert_eq!(read(&legacy)[5][0], 0.0, "legacy shader skipped kind 4");
        check("hero", &[hero], false, &[], true, 5000.0);
        check("half power", &[GpuShopLight { candela: 2500.0, ..hero }], false, &[], true, 2500.0);
        check("zero power", &[GpuShopLight { candela: 0.0, ..hero }], false, &[], true, 0.0);
        check("zero range", &[GpuShopLight { range: 0.0, ..hero }], false, &[], true, 0.0);
        check("disabled", &[hero], true, &[dedicated], false, 0.0);
        check("dedicated only", &[], true, &[dedicated], true, 5000.0);
        if rt_interior_emitters {
            let invalid = RtInteriorLight { dir_pad: [0.0; 4], ..dedicated };
            check("invalid dedicated direction", &[], true, &[invalid], true, 0.0);
        }
        check("duplicate tube", &[tube], true, &[dedicated], true, 5000.0);
        check("duplicate hero", &[hero], true, &[dedicated], true, 5000.0);
        if rt_interior_emitters {
            let wide_hero = GpuShopLight { area: 1.2, ..hero };
            let wide_dedicated = RtInteriorLight::from_shop_light(&wide_hero).unwrap();
            check("wide frame", &[wide_hero], false, &[], true, 5000.0);
            check("wide fallback", &[], true, &[wide_dedicated], true, 5000.0);
            check("wide duplicate", &[wide_hero], true, &[wide_dedicated], true, 5000.0);
            // Same centre, colour and range. Only the wide lamp made the frame list,
            // at half power. The narrow lamp must survive as a dedicated fallback.
            let dim_wide = GpuShopLight { candela: 2500.0, ..wide_hero };
            let both = [(5000.0, 0.5), (2500.0, 1.2)];
            check_sources("narrow first", &[dim_wide], true, &[dedicated, wide_dedicated], true, &both);
            check_sources("wide first", &[dim_wide], true, &[wide_dedicated, dedicated], true, &both);
            // At this head-height wall the downward fixtures have ca = 0.
            // Validate the same authored cone on frame, dedicated-only and overlap.
            let at_zero = |outer: f32, inner: f32| {
                let v = (-outer / (inner - outer)).clamp(0.0, 1.0);
                v * v * (3.0 - 2.0 * v)
            };
            for (kind, width, cone) in [
                (INTERIOR_TUBE_Z_KIND, 1.2, [-0.30, 0.45]),
                (INTERIOR_TUBE_Z_KIND, 0.16, [-0.30, 0.45]),
                (INTERIOR_TUBE_X_KIND, 1.2, [-0.33, 0.45]),
                (INTERIOR_TUBE_Y_KIND, 0.8, [-1.10, -0.40]),
            ] {
                let lamp = GpuShopLight { kind: kind | INTERIOR_SHADOW_FLAG,
                    area: width, dir: [0.0, -1.0, 0.0], ..hero };
                let fallback = RtInteriorLight::from_shop_light(&lamp).unwrap();
                assert_eq!(fallback.size_cone_kind, [width, cone[0], cone[1], 11.0]);
                let cd = lamp.candela * at_zero(cone[0], cone[1]);
                check("authored cone frame", &[lamp], false, &[], true, cd);
                check("authored cone fallback", &[], true, &[fallback], true, cd);
                check("authored cone overlap", &[lamp], true, &[fallback], true, cd);
            }
            // A horizontal ray has cosine -0.8 for this tilted source.
            // It sits in the cooler beam's ramp and outside the troffer.
            for (kind, gain) in [
                (INTERIOR_TUBE_Y_KIND, 135.0 / 343.0),
                (INTERIOR_TUBE_Z_KIND, 0.0),
            ] {
                let angled = GpuShopLight {
                    kind: kind | INTERIOR_SHADOW_FLAG,
                    area: 0.8,
                    dir: [0.6, 0.0, -0.8],
                    ..hero
                };
                let fallback = RtInteriorLight::from_shop_light(&angled).unwrap();
                let expected = gain * angled.candela;
                check("oblique beam", &[angled], false, &[], true, expected);
                check("oblique fallback", &[], true, &[fallback], true, expected);
                check("oblique overlap", &[angled], true, &[fallback], true, expected);
            }
            let down = GpuShopLight { dir: [0.0, -1.0, 0.0], ..hero };
            let down_fallback = RtInteriorLight::from_shop_light(&down).unwrap();
            let distinct = [(hero.candela, hero.area), (down.candela * at_zero(-0.33, 0.45), down.area)];
            // Same co-located width and colour, different physical direction.
            // Match only the corresponding dedicated record irrespective of order.
            check_sources("direction first", &[hero], true, &[dedicated, down_fallback], true, &distinct);
            check_sources("direction last", &[hero], true, &[down_fallback, dedicated], true, &distinct);
            let other = GpuShopLight { kind: INTERIOR_TUBE_Y_KIND | INTERIOR_SHADOW_FLAG, ..down };
            let other_fallback = RtInteriorLight::from_shop_light(&other).unwrap();
            let cones = [(down.candela * at_zero(-0.33, 0.45), down.area),
                         (other.candela * at_zero(-1.10, -0.40), other.area)];
            // Same direction/width/position, different emitted cone.
            check_sources("cone first", &[down], true, &[down_fallback, other_fallback], true, &cones);
            check_sources("cone last", &[down], true, &[other_fallback, down_fallback], true, &cones);
        }
        check("outside room", &[hero], false, &[dedicated], true, 5000.0);
        r.rt_add(PANEL, vec![panel], PANEL_MIN, PANEL_MAX);
        check("blocked hero", &[hero], false, &[], true, 0.0);
        // The old 50 cm endpoint exclusion misses the shutter 10 cm from
        // the lamp. Require a measurable leak to prove this pose catches it.
        let leaking = read(&legacy);
        assert!(leaking[5][0] > 0.01 && leaking[4][0] > 0.01, "negative control {leaking:?}");
        check("blocked tube", &[tube], false, &[], true, 0.0);
        check("blocked dedicated", &[], true, &[dedicated], true, 0.0);
        check("blocked duplicate", &[hero], true, &[dedicated], true, 0.0);
        r.rt_remove(PANEL);
        check("reopened", &[hero], true, &[dedicated], true, 5000.0);
        check("switched off", &[], true, &[], true, 0.0);

        // At ca=1 and 0.45 the base cone is saturated. The independent
        // reference includes a single receiver cosine, the range window,
        // and (only for downward X/Z tubes) the retail floor lobe.
        let floor_room = RtInteriorBox { y_range: [-3., 11.], ..room };
        for (kind, width, retail) in [
            (INTERIOR_TUBE_Z_KIND, 1.2, true),
            (INTERIOR_TUBE_X_KIND | INTERIOR_SHADOW_FLAG, 1.2, true),
            (INTERIOR_TUBE_Y_KIND, 0.8, false),
        ] {
            let lamp = GpuShopLight {
                kind, dir: [0., -1., 0.], range: 15., area: width, ..tube
            };
            let traced = RtInteriorLight::from_shop_light(&lamp).unwrap();
            for (frame, fallback) in [(true, false), (false, true), (true, true)] {
                let lamps = if frame { std::slice::from_ref(&lamp) } else { &[] };
                let extra = if fallback { std::slice::from_ref(&traced) } else { &[] };
                scene.set_interior(Some(floor_room), extra);
                r.look.sky.set_shop_lights(&ctx.queue, lamps);
                r.update(&ctx.queue, &cam);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &out, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
                let a = read(&floor);
                assert_eq!(a[6][0], lamps.len() as f32, "floor frame count");
                assert_eq!(a[6][1], extra.len() as f32, "floor fallback count");
                assert_eq!(a[6][3], 1., "RT local lights off");
                let k = (r.look.sky.terms().unwrap().lamp_units_per_lux * 0.48) as f32;
                assert!(k > 0. && (a[6][2] / k - 1.).abs() < 1e-5);
                for (i, ca) in [1.0_f32, 0.45].into_iter().enumerate() {
                    let [nx, ny, nz, depth] = a[i * 3];
                    assert!(nx.abs() + nz.abs() < 1e-5 && ny > 0.99999 && (depth - 1.).abs() < 1e-5);
                    let direct = a[i * 3 + 1];
                    let bounce = a[i * 3 + 2];
                    assert_eq!(direct[3], 1., "exactly one physical light");
                    assert_eq!(bounce[3], 1., "outside dedicated box");
                    let dist = (2.5 + 3. - 0.008) / ca;
                    let mut denom = dist * dist;
                    let mut gain = 1.;
                    if rt_interior_emitters {
                        denom += 0.45 * width + 0.22;
                        if retail { gain = 0.18 + 0.82 * 1.38 * ca.powf(2.05); }
                    }
                    let incident = 5000. * k * gain * ca * (1. - (dist / 15.).powi(4)).powi(2) / denom;
                    for (actual, expected) in [(direct, incident), (bounce, 0.5 * incident / PI)] {
                        assert!(actual[..3].iter().all(|&x| (x - expected).abs() < 1e-6 + 0.001 * expected),
                            "kind={kind} frame={frame} fallback={fallback} ca={ca} finite={rt_interior_emitters} got {actual:?}, expected {expected}");
                    }
                }
            }
        }
    });
}

// A row of parallel rays through actual dynamically instanced prop triangles.
// Inserting the chamber's wall at z=5 changes only the solid horizon.
#[test]
fn source_canopy_sun_gpu() {
    use rt_scene::{
        RT_DYN_PART_FOLIAGE, RT_DYN_PART_OPAQUE, RT_DYN_VTAG_FOLIAGE, RT_DYN_VTAG_OPAQUE,
        RtDynLibrary, RtDynModel, RtPropInstance,
    };

    let Some(ctx) = ray_context() else { return };
    let features = ShaderFeatures {
        rt_reflect: true, rt_refine: true, hybrid_reflect: true, dynamic_lighting: true,
        radiance_cache: true, interior_volumes: true, source_lighting: true,
        ..ShaderFeatures::NONE
    };
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    with_shader_features(features, || {
        let (r, panel, _) = chamber(&ctx, false);
        let scene = r.rt_scene().expect("inline ray scene");
        let eye = Vec3::new(0., 2.5, 0.);
        r.update(&ctx.queue, &Camera::new(eye, std::f32::consts::PI, 0., W as f32 / H as f32));
        let sheet = |model_id, part, tag: u8| RtDynModel {
            model_id,
            vertices: [[-0.48, -0.4, 0.], [0., 0.48, 0.], [0.48, -0.4, 0.]]
                .map(|pos| Vertex { pos, normal: 0, color: 0x0080_8080 | (u32::from(tag) << 24) }).to_vec(),
            parts: vec![(vec![0, 1, 2], part)],
            radius: 0.7,
        };
        scene.set_prop_library(RtDynLibrary { models: vec![
            sheet(41, RT_DYN_PART_FOLIAGE, RT_DYN_VTAG_OPAQUE),
            sheet(42, RT_DYN_PART_OPAQUE, RT_DYN_VTAG_FOLIAGE),
            sheet(43, RT_DYN_PART_OPAQUE, RT_DYN_VTAG_OPAQUE),
        ] });
        // 0: open. 1..5: 1, 60, 100, 139 and 160 mm before the wall.
        // 6..8 exceed the old traversal budgets. 9..10 have overlapping
        // crowns. 11 shares the wall's exact plane. 12 is a solid prop.
        const N: usize = 13;
        let lanes: [&[f32]; N] = [
            &[], &[4.999], &[4.94], &[4.9], &[4.861], &[4.84], &[4.1, 4.5],
            &[1., 1.5, 2., 2.5, 3., 3.5], &[1., 1.5, 2., 2.5, 3., 3.5, 4.],
            &[3., 3.03, 3.08, 3.13], &[2., 2.03, 2.05, 2.1, 2.2, 2.3, 2.6, 2.9],
            &[5.], &[3.5],
        ];
        let mut all = Vec::new();
        let mut first = Vec::new();
        let mut second = Vec::new();
        for (i, zs) in lanes.iter().enumerate() {
            let mut have_second = false;
            for (j, &z) in zs.iter().enumerate() {
                let p = RtPropInstance {
                    orientation: Default::default(),
                    pos: [(i as f32 - 6.) * 1.5, 2.5, z], yaw: 0., scale: [1.; 3], color: [1.; 3],
                    model: if i == 12 { 43 } else { 41 + (i + j + 1) as u32 % 2 }, variant: 0,
                };
                all.push(p);
                if j == 0 {
                    first.push(p);
                } else if !have_second && z >= zs[0] + 0.14 {
                    second.push(p);
                    have_second = true;
                }
            }
        }

        let d = &ctx.device;
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false, min_binding_size: None,
                },
            }],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)], immediate_size: 0,
        });
        let compile = |source_lighting| {
            let src = with_shader_features(ShaderFeatures { source_lighting, ..features }, || rt_scene::module_source(r#"
@group(1) @binding(0) var<storage, read_write> rays: array<vec4f>;
@compute @workgroup_size(1)
fn read_sun(@builtin(global_invocation_id) id: vec3u) {
    let o = vec3f((f32(id.x) - 6.) * 1.5, 2.5, 0.);
    let l = vec3f(0., 0., 1.);
    let s = rt_sun_visibility(o, l, 0.006, 6.);
    let p = rt_sun_visibility_primary(o, l, 0.006, 6.);
    rays[id.x] = vec4f(p, s.x);
}
"#));
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("canopy-sun"), source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("read-sun"), layout: Some(&layout), module: &module, entry_point: Some("read_sun"),
                compilation_options: Default::default(), cache: None,
            })
        };
        let fixed = compile(true);
        let legacy = compile(false);
        let buf = |usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: N as u64 * 16, usage, mapped_at_creation: false,
        });
        let result = buf(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let staging = buf(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: result.as_entire_binding() }],
        });
        let read = |pipe: &wgpu::ComputePipeline| {
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, &bg, &[]);
                pass.dispatch_workgroups(N as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(&result, 0, &staging, 0, result.size());
            ctx.queue.submit([enc.finish()]);
            bytemuck::pod_read_unaligned::<[[f32; 4]; N]>(&read_mapped(&ctx, &staging).unwrap())
        };
        let load = |props: &[RtPropInstance]| {
            scene.sync_props(eye, props);
            assert!(scene.prepare(&r.look) && scene.live(), "unbuilt TLAS: {:?}", scene.stats());
            assert_eq!(scene.stats().dyn_dropped_models, 0);
            read(&fixed)
        };

        // Resolve each relevant leaf separately at the same world position.
        // The combined result may take at most two distinct density samples.
        let first_only = load(&first);
        let second_only = load(&second);
        let canopy = load(&all);
        let old_canopy = read(&legacy);
        assert_eq!(canopy[0], [1., 6., 0., 1.], "clear lane");
        assert_eq!(canopy[12][0], 0.);
        assert_eq!(canopy[12][2..], [0., 0.], "untagged prop must be opaque");
        for i in 1..12 {
            assert_eq!(canopy[i][..3], [1., 6., 1.], "CSM handoff lane {i}");
            let expected = first_only[i][3] * second_only[i][3];
            assert!((0.17999..=0.56001).contains(&first_only[i][3]), "lane {i} missing first proxy");
            if matches!(i, 6 | 7 | 8 | 10) {
                assert!((0.17999..=0.56001).contains(&second_only[i][3]), "lane {i} missing second proxy");
            } else {
                assert_eq!(second_only[i][3], 1.);
            }
            assert!((canopy[i][3] - expected).abs() < 1e-5, "lane {i} density: {:?} vs {expected}", canopy[i]);
            assert!((canopy[i][3] - old_canopy[i][3]).abs() < 1e-5, "lane {i} changed unblocked transmission");
        }
        r.rt_add(PANEL, vec![panel], PANEL_MIN, PANEL_MAX);
        let blocked = load(&all);
        let old = read(&legacy);
        for i in 0..N {
            eprintln!("lane {i} z={:?} canopy={:?} wall old={:?} new={:?}", lanes[i], canopy[i], old[i], blocked[i]);
            assert!(blocked[i].iter().all(|x| x.is_finite()));
            let wall_t = if i == 12 { 3.5 } else { 5. };
            assert!((blocked[i][1] - wall_t).abs() < 1e-5, "lane {i} wrong blocker");
            assert_eq!((blocked[i][0], blocked[i][3]), (0., 0.), "lane {i} leaked sunlight");
        }
        // Negative controls exercise both old ray offsets and both old
        // traversal budgets. The 16 cm single-leaf lane already worked.
        for i in [1, 2, 7, 8] {
            assert!(old[i][0] == 1. && old[i][3] > 0., "lane {i} did not reproduce both leaks");
        }
        for i in [3, 4, 6] {
            assert!(old[i][0] == 0. && old[i][3] > 0., "lane {i} did not isolate the secondary leak");
        }
        assert_eq!((old[5][0], old[5][3]), (0., 0.));
        r.rt_remove(PANEL);
        assert_eq!(load(&all), canopy, "stale blocker after TLAS rebuild");
        assert_eq!(load(&[]), [[1., 6., 0., 1.]; N], "stale proxy after prop eviction");

        // Ray 12 is 20 cm above the pivot. Pitching the same triangle
        // in place moves the blocker, then clears the ray completely.
        let mut piece = *all.last().unwrap();
        piece.pos[1] -= 0.2;
        let gap = 2.5 - piece.pos[1];
        for pitch in [0.0, 0.8, 1.4, -0.8, 0.0] {
            let word = eo_props::boats::afloat_word(0.0, pitch);
            piece.orientation = rt_scene::RtPropOrientation::Loose(word);
            let hit = load(&[piece])[12];
            if pitch == 1.4 {
                assert_eq!(hit, canopy[0], "stale yaw-only blocker on the fallen sheet");
            } else {
                let z = piece.pos[2] + gap * (pitch as f32).tan();
                assert!((hit[1] - z).abs() < 1e-5, "pitch={pitch}, expected {z}, got {hit:?}");
                assert_eq!((hit[0], hit[3]), (0., 0.));
            }
        }
    });
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "validation error: {err:?}");
}

// Independent optical endpoint for these two actual presets. At full
// overcast the continuous deck has the reference optical depth, so neither
// the broken-cloud interpolation nor the rain multiplier is needed.
fn solar_expected(t: &eo_sky::SkyTerms, altitude: f64) -> f64 {
    assert!(altitude > 2.);
    match t.weather.kind {
        eo_sky::Kind::Clear => {
            assert!(t.decks.coverage <= 0.75);
            1.
        }
        eo_sky::Kind::Overcast => {
            assert!(t.decks.coverage >= 0.85);
            assert!(t.weather.profile.overcast >= eo_sky::night::OVERCAST_DECK_OVC);
            assert_eq!(t.weather.profile.beam, eo_sky::weather::OVERCAST.beam);
            (-eo_sky::night::OVERCAST_MIN_OPTICAL_DEPTH / altitude.to_radians().sin()).exp()
        }
        kind => panic!("unexpected weather {kind:?}"),
    }
}

#[test]
fn source_solar_reference_follows_actual_deck() {
    for kind in [eo_sky::Kind::Clear, eo_sky::Kind::Overcast] {
        let mut values = Vec::new();
        for hour in [10., 13.] {
            let c = eo_sky::Conditions { hour, weather: eo_sky::weather::preset(kind), moon_day: 0. };
            let (f, t) = eo_sky::frame::look_frame(&c, None);
            let alt = f.model.sun.altitude_deg;
            let expected = solar_expected(&t, alt);
            let actual = eo_sky::night::deck_mean_beam(&t.weather, alt);
            assert!((actual - expected).abs() < 1e-12, "{kind:?} altitude={alt}, {actual} vs {expected}");
            values.push(actual);
        }
        if kind == eo_sky::Kind::Overcast {
            assert!(0. < values[0] && values[0] < values[1] && values[1] < 0.01);
        } else {
            assert_eq!(values, [1., 1.]);
        }
    }
}

#[test]
fn source_solar_gpu_deck_at_secondary_hit() {
    use eo_render::sky::WeatherMode;
    use eo_sky::Kind;

    let Some(ctx) = ray_context() else { return };
    let features = ShaderFeatures {
        rt_gi: true, rt_refine: true, dynamic_lighting: true, radiance_cache: true,
        source_lighting: true, surface_lighting: true, ..ShaderFeatures::NONE
    };
    assert!(!features.interior_pbr && !features.interior_volumes_active());
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    with_shader_features(features, || {
        let (r, shutter, _) = chamber_with_roof(&ctx, true, false);
        let scene = r.rt_scene().expect("inline ray scene");
        let cam = Camera::new(Vec3::new(0., 2.5, 0.), 0., 0., W as f32 / H as f32);
        const PROBE: &str = r#"
@group(1) @binding(0) var<storage, read_write> result: array<vec4f, 8>;
@compute @workgroup_size(1)
fn read_solar() {
    let o = vec3f(0., 2.5, 0.);
    let d = vec3f(0., 0., -1.);
    let h = rt_hit(o, d, 0.005, 60.);
    let p = o + d * h.t + h.n * clamp(h.t * 0.008, 0.004, 0.03);
    let l = look.key_dir.xyz;
    // Isolate direct sunlight. The first call excludes only the diffuse
    // sky; the second restores it as a separate linear control.
    let direct = rt_hit_light_ex(h, o, d, 0., 60., 1., false);
    let with_sky = rt_hit_light_ex(h, o, d, 1., 60., 1., false);
    var copper = h;
    copper.albedo = vec3f(0.95, 0.64, 0.54);
    copper = rt_finish(copper, 0.35, 1.);
    let metal = rt_hit_light_ex(copper, o, d, 0., 60., 1., true);
    result[0] = vec4f(h.albedo, h.t);
    result[1] = vec4f(h.n, dot(h.emissive, h.emissive));
    result[2] = vec4f(look.key.rgb, look.sh[2].w);
    result[3] = look.key_dir;
    result[4] = vec4f(direct, rt_solar_transmission());
    result[5] = vec4f(metal, rt_sun_visible(p, l, 60.));
    result[6] = vec4f(with_sky, h.metal);
    result[7] = vec4f(rt_rig_irradiance(h.n), select(0., 1., h.hit));
}
"#;
        let fixed = hit_probe(&ctx, scene, PROBE, "read_solar");
        let legacy = with_shader_features(ShaderFeatures { source_lighting: false, ..features }, || {
            hit_probe(&ctx, scene, PROBE, "read_solar")
        });
        let sky = r.look.sky.options();
        for (kind, clouds, blocked) in [
            (Kind::Clear, true, false),
            (Kind::Overcast, true, false),
            (Kind::Overcast, true, true),
            (Kind::Overcast, false, false),
            (Kind::Clear, true, true),
            (Kind::Clear, true, false),
        ] {
            r.look.set_sky_options(SkyOptions {
                weather: WeatherMode::Preset(kind), deck_sun: true, clouds, cloud_shadows: true,
                volumetric_clouds: false, cloud_fringe: false, ..sky
            });
            if blocked {
                r.rt_add(PANEL, vec![shutter], Vec3::new(-12., SHUTTER_Y - 0.01, -12.), Vec3::new(12., SHUTTER_Y + 0.01, 7.));
            }
            r.update(&ctx.queue, &cam);
            assert!(scene.prepare(&r.look) && scene.live(), "solar TLAS: {:?}", scene.stats());
            let f = r.look.frame();
            let terms = r.look.sky.terms().expect("current weather");
            assert_eq!(terms.weather.kind, kind);
            let t = if clouds { solar_expected(&terms, f.model.sun.altitude_deg) } else { 1. };
            let a = fixed();
            let b = legacy();
            eprintln!("sun {kind:?} clouds={clouds} shutter={blocked}, T={t:.8} GPU T={:.8} raw key={:?} direct={:?} legacy={:?} copper={:?}",
                a[4][3], &a[2][..3], &a[4][..3], &b[4][..3], &a[5][..3]);
            assert!(a.iter().chain(&b).flatten().all(|v| v.is_finite()));
            assert_eq!(a[7][3], 1., "missed receiver");
            assert!((a[0][3] - 12.).abs() < 1e-4);
            assert_eq!(a[1], [0., 0., 1., 0.], "non-emitting front face");
            assert_eq!(a[6][3], 0., "diffuse receiver must be dielectric");
            assert!(a[3][3] > 0., "ray shadows disabled");
            for k in 0..4 { assert_eq!(a[k], b[k], "material or light changed between probes"); }
            for k in 0..3 {
                assert!((a[3][k] - f.key_dir[k] as f32).abs() < 1e-5);
                assert!(a[2][k] > 0. && (a[2][k] - f.key[k] as f32).abs() < 1e-5 * a[2][k]);
            }
            let visible = if blocked { 0. } else { 1. };
            assert_eq!(a[5][3], visible, "clouds must not change visibility rays");
            assert_eq!(b[5][3], visible);
            assert!((f64::from(a[2][3]) - (1. - t)).abs() < 1e-6);
            assert!((f64::from(a[4][3]) - t).abs() < 1e-6);
            assert_eq!(b[4][3], 1.);
            // At normal view the half-vector cosine is sqrt((1+N.L)/2).
            // Use an f64 Lambert / GGX reference independent of the shader.
            let nl = f.key_dir[2];
            assert!(nl > 0.1);
            let h2 = (1. + nl) * 0.5;
            let a2 = 0.35_f64.powi(4);
            let d = a2 / (std::f64::consts::PI * (1. - h2 + h2 * a2).powi(2));
            let g = 2. * nl / (nl + (a2 + (1. - a2) * nl * nl).sqrt());
            for (k, f0) in [0.95, 0.64, 0.54].into_iter().enumerate() {
                let albedo = f64::from(a[0][k]);
                assert!(albedo > 0.1 && albedo < 1.);
                let fr = f0 + (1. - f0) * (1. - h2.sqrt()).powi(5);
                let diffuse = f.key[k] * nl * albedo / std::f64::consts::PI;
                // The deterministic continuation points into the unlit,
                // non-emissive wall behind the eye, leaving only the key.
                let metal = f.key[k] * fr * d * g * 0.25;
                for (row, unfiltered) in [(4, diffuse), (5, metal)] {
                    let reference = unfiltered * f64::from(visible);
                    assert!((f64::from(a[row][k]) - reference * t).abs() < unfiltered * 1e-5,
                        "source row {row} ch {k}, actual {} expected {}", a[row][k], reference * t);
                    assert!((f64::from(b[row][k]) - reference).abs() < unfiltered * 1e-5,
                        "baseline row {row} ch {k}, actual {} expected {reference}", b[row][k]);
                    if kind == Kind::Overcast && clouds && !blocked {
                        assert!(b[row][k] > 100. * a[row][k] && a[row][k] > 0., "missed legacy excess");
                    }
                }
                let rig = f64::from(a[7][k]) * albedo / std::f64::consts::PI;
                assert!(rig > 0. && (f64::from(a[6][k] - a[4][k]) - rig).abs() < 1e-5 * (rig + diffuse),
                    "solar attenuation contaminated diffuse sky");
            }
            if blocked { r.rt_remove(PANEL); }
        }
    });
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "validation error: {err:?}");
}

fn hit_probe<'a>(
    ctx: &'a GpuContext, scene: &'a rt_scene::RtScene, probe: &str, entry: &str,
) -> impl Fn() -> [[f32; 4]; 8] + 'a {
    let d = &ctx.device;
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0, visibility: wgpu::ShaderStages::COMPUTE, count: None,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false, min_binding_size: None,
            },
        }],
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)], immediate_size: 0,
    });
    let src = rt_scene::module_source(probe);
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry), source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry), layout: Some(&layout), module: &module, entry_point: Some(entry),
        compilation_options: Default::default(), cache: None,
    });
    let buf = |usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 8 * 16, usage, mapped_at_creation: false,
    });
    let result = buf(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let staging = buf(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: result.as_entire_binding() }],
    });
    move || {
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&result, 0, &staging, 0, result.size());
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_read_unaligned::<[[f32; 4]; 8]>(&read_mapped(ctx, &staging).unwrap())
    }
}

// A single material slot spans both halves of a wall. Its glTF multipliers
// are neutral. The two UVs must keep different finishes in the ray scene,
// including when a texture layer lands after the acceleration structure.
#[test]
fn physical_materials_gpu() {
    use eo_render::authored::{F_UV0_MAPS, pack_uv0_f16};

    let Some(ctx) = ray_context() else { return };
    let features = ShaderFeatures {
        rt_reflect: true, uv0_maps: true, surface_lighting: true, physical_materials: true,
        ..ShaderFeatures::NONE
    };
    with_shader_features(features, || {
        const RES: usize = 32;
        let vertices = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]].map(|[u, v]| Vertex {
            pos: [2. * u - 1., 2. * v - 1., -2.],
            normal: 0x007f_0000,
            color: pack_uv0_f16([u, v]),
        });
        let wall = GpuObject::new(ObjectKind::Landmark, vertices[0].pos, vertices[2].pos, 0, 6, 0);
        let material = GpuMaterial {
            flags: F_UV0_MAPS, layer: 0, params: [1., 1., 1., 1.],
            ..GpuMaterial::vertex_colour()
        };
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &vertices, indices: &[0, 1, 2, 0, 2, 3], objects: &[wall],
            extra_vertices: 0, extra_indices: 0, materials: &[material], groups: &[],
            hlod_enter_m: 0., hlod_exit_m: 0., kit_layers: 1, kit_res: RES as u32,
            color_format: FORMAT, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: 0,
        }).unwrap();
        let scene = r.rt_scene().expect("inline ray scene");
        r.update(&ctx.queue, &Camera::new(Vec3::ZERO, 0., 0., W as f32 / H as f32));
        assert!(scene.prepare(&r.look) && scene.live(), "wall TLAS: {:?}", scene.stats());

        const PROBE: &str = r#"
@group(1) @binding(0) var<storage, read_write> result: array<vec4f, 8>;

fn wall_hit(x: f32) -> vec4f {
    let h = rt_hit(vec3f(x, -0.25, 0.), vec3f(0., 0., -1.), 0.005, 10.);
    if (!h.hit || abs(h.t - 2.) > 1e-4) { return vec4f(-1.); }
    return vec4f(h.n.x, h.rough, h.metal, h.albedo.r);
}

// Average across a patch so the test does not depend on a particular noise seed.
fn panel(code: f32, shore: f32, shelter: f32, rain: f32, metal: f32) -> vec4f {
    var total = vec4f(0.);
    for (var i = 0; i < 64; i++) {
        let p = vec3f(f32(i % 8) * 0.35, SKY_SEA_Y, f32(i / 8) * 0.35);
        let exposure = finish_exposure(p, 1., shore, shelter);
        let layer = finish_layer(vec3f(0.5), vec2f(0.36, metal), code, p, 1., exposure, rain);
        total += vec4f(layer.rm, layer.color.rb);
    }
    return total / 64.;
}

@compute @workgroup_size(1)
fn read_materials() {
    result[0] = wall_hit(-0.5);
    result[1] = wall_hit(0.5);
    result[2] = panel(FINISH_IRON, 0., 0., 0., 1.);
    result[3] = panel(FINISH_IRON, 0., 0., 1., 1.);
    result[4] = panel(FINISH_IRON, -400., 0., 0., 1.);
    result[5] = panel(FINISH_IRON, 0., 1., 0., 1.);
    result[6] = panel(FINISH_STAINLESS, 0., 0., 0., 1.);
    result[7] = panel(FINISH_PAINTED_STEEL, 0., 1., 1., 0.);
}
"#;
        const KIT_PROBE: &str = r#"
@group(1) @binding(0) var<storage, read_write> result: array<vec4f, 8>;

@compute @workgroup_size(1)
fn read_kit() {
    let seam = vec2f(0.42, 1.);
    let pending = finish_streamed(vec4f(0.), seam, 0., false);
    let loaded = finish_streamed(vec4f(1., 0.84, 0., 1.), seam, 0., false);
    result[0] = vec4f(pending, loaded);
    result[1] = vec4f(finish_roof_roughness(seam.x, seam.y, 0.78),
                      finish_roof_roughness(0.34, 0., 0.78), 0., 0.);
}
"#;
        let [finish, roof, ..] = hit_probe(&ctx, scene, KIT_PROBE, "read_kit")();
        for (actual, expected) in finish.into_iter().zip([0.42, 1., 0.84, 0.]) {
            assert!((actual - expected).abs() < 1e-4, "wrong pending or mapped kit finish {finish:?}");
        }
        assert!((roof[0] - 0.42).abs() < 1e-4, "metal top lost its roughness {roof:?}");
        assert!((roof[1] - 0.78).abs() < 1e-4, "dry mineral roof lost its roughness floor {roof:?}");

        let read = hit_probe(&ctx, scene, PROBE, "read_materials");
        let cold = read();
        for hit in &cold[..2] {
            assert!(hit[0].abs() < 1e-4 && hit[2] < 0.1, "unexpected unloaded surface {hit:?}");
        }
        let layer = eo_assets::kit::BakedMaps {
            res: RES, metres_per_tile: 1.,
            albedo: [180, 180, 180, 255].repeat(RES * RES),
            normal: (0..RES * RES).flat_map(|i| {
                if i % RES < RES / 2 { [204, 128, 230, 255] } else { [51, 128, 230, 255] }
            }).collect(),
            orm: (0..RES * RES).flat_map(|i| {
                if i % RES < RES / 2 { [255, 51, 255, 255] } else { [255, 204, 0, 255] }
            }).collect(),
        };
        r.upload_kit(&ctx.queue, &eo_render::KitUpload::build(&[layer])).unwrap();
        let samples = read();
        eprintln!("{} physical material hits and exposure {samples:?}", ctx.info.name);
        assert!(samples.iter().flatten().all(|x| x.is_finite()));
        let [bare, matte, coast, wet, inland, sheltered, stainless, paint] = samples;
        for (hit, nx, rough, metal) in [(bare, 0.6, 0.2, 1.), (matte, -0.6, 0.8, 0.)] {
            assert!((hit[0] - nx).abs() < 0.01, "wrong UV relief {hit:?}, expected normal.x {nx}");
            assert!((hit[1] - rough).abs() < 0.01 && (hit[2] - metal).abs() < 0.01,
                "wrong UV finish {hit:?}, expected roughness {rough}, metalness {metal}");
        }
        assert!(bare[3] < 0.01 && matte[3] > 0.4, "only the dielectric should return diffuse light");
        assert!(coast[0] > inland[0] && coast[1] < inland[1] && coast[2] > coast[3], "missing coastal oxidation");
        assert!(wet[0] < coast[0], "rain should narrow the reflection");
        assert!((wet[1] - coast[1]).abs() < 1e-4, "rain must leave the oxide coverage intact");
        for protected in [sheltered, stainless] {
            assert!(protected[1] > 0.99 && (protected[2] - protected[3]).abs() < 0.01, "unexpected rust {protected:?}");
        }
        assert!(paint[1] < 0.01, "wet intact paint must remain dielectric");
    });
}


// Run the real primary ReSTIR evaluator and its target PDF on the same
// fixture coordinates. The standalone entry uses only synthetic positions,
// no new light or visibility implementation.
#[test]
fn source_practical_restir_di_irradiance_and_pdf_gpu() {
    let Some(ctx) = ray_context() else { return };
    let features = ShaderFeatures {
        restir_di: true, dynamic_lighting: true, radiance_cache: true,
        supermarket: true, interior_pbr: true, source_lighting: true,
        station_patina: true, ..ShaderFeatures::NONE
    };
    const PROBE: &str = r#"
@group(0) @binding(31) var<storage, read_write> di_probe_out: array<vec4f, 28>;
fn di_probe_case(i: u32, y: f32, ca: f32, distance: f32, radius: f32, width: f32,
    cone: vec2f, normal: vec3f, kind: u32) {
    let lamp = vec3f(distance * sqrt(max(1. - ca * ca, 0.)), y, 0.);
    let world = vec3f(0., y - distance * ca, 0.);
    let li = RtLocalLight(lamp, 910., vec3f(1.), radius,
        vec3f(0.,-1.,0.), cone.x, cone.y, kind, width, 0.);
    let irr = rdi_eval_irradiance(world, normal, li);
    di_probe_out[i * 2u] = vec4f(irr, rdi_eval_p_hat(world, normal, 0.6, li));
    di_probe_out[i * 2u + 1u] = vec4f(select(0., 1., rdi_light_eligible(li)), 0., 0., 0.);
}
// Two positive, co-located but differently shaped emitters. For the
// stochastic cases the other 14 sampled candidates have zero target.
fn di_probe_pair(i: u32, u: f32, inv_q: f32, draws: f32, overflow: bool) {
    let lamp = vec3f(0., 4., 0.);
    let down = vec3f(0., -1., 0.);
    let a = RtLocalLight(lamp, 910., vec3f(1.), 9., down, -0.30, 0.45, 4u, 1.2, 0.);
    let b = RtLocalLight(lamp, 2730., vec3f(1.), 9., down, -1.10, -0.40, 11u, 0.8, 0.);
    let pa = rdi_eval_p_hat(vec3f(0.), -down, 0.6, a);
    let pb = rdi_eval_p_hat(vec3f(0.), -down, 0.6, b);
    var res = rdi_empty_reservoir();
    rdi_initial_offer(&res, 3u, a.pos, pa, inv_q, 0.5);
    for (var k = 2u; k < u32(draws); k++) {
        rdi_initial_offer(&res, 8u, lamp, 0., inv_q, 0.);
    }
    rdi_initial_offer(&res, 9u, b.pos, pb, inv_q, u);
    let w = rdi_initial_weight(res.weight_sum, res.p_hat, draws, overflow);
    di_probe_out[16u + i] = vec4f(f32(res.light_idx), res.weight_sum, res.p_hat, w);
}

@compute @workgroup_size(1) fn check_di_emitters() {
    let up = vec3f(0., 1., 0.);
    di_probe_case(0u,4.,1.,0.3,9.,1.2,vec2f(-0.30,0.45),up,4u);
    di_probe_case(1u,4.,0.45,4.,9.,1.2,vec2f(-0.33,0.45),up,11u);
    di_probe_case(2u,4.,0.45,4.,7.,0.8,vec2f(-1.10,-0.40),up,4u);
    di_probe_case(3u,0.9,1.,0.3,5.,0.16,vec2f(-0.30,0.45),up,4u);
    di_probe_case(4u,4.,0.45,4.,9.,1.2,vec2f(-0.30,0.45),vec3f(1.,0.,0.),4u);
    di_probe_case(5u,4.,1.,0.025,0.05,0.16,vec2f(-0.30,0.45),up,4u);
    di_probe_case(6u,4.,-0.5,2.,9.,1.2,vec2f(-0.30,0.45),vec3f(0.,-1.,0.),4u);
    di_probe_case(7u,4.,1.,10.,9.,1.2,vec2f(-0.30,0.45),up,4u);
    for (var i = 0u; i < 4u; i++) {
        let samples = array<f32, 4>(0.1, 0.5, 0.72, 0.9);
        let u = samples[i];
        di_probe_pair(i, u, 1., 1., false);
        di_probe_pair(i + 4u, u, 32., 16., false);
        di_probe_pair(i + 8u, u, 1024., 16., true);
    }
}
"#;
    let d = &ctx.device;
    // Supermarket + interior PBR compiles the room check for both emitter
    // modes. The zeroed Look has no active rooms in this numerical fixture.
    let look = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("DI emitter look"),
        size: eo_render::look::LOOK_UNIFORM_BYTES as u64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let interiors = eo_render::interior_volumes::create_buffer(d);
    let result = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("DI emitter numerical result"), size: 28 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("DI emitter numerical readback"), size: result.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // (height, ca, distance, radius, width, outer, inner, n.y, nl)
    let cases: [(f32,f32,f32,f32,f32,f32,f32,f32,f32); 8] = [
        (4.,1.,0.3,9.,1.2,-0.30,0.45,1.,1.),
        (4.,0.45,4.,9.,1.2,-0.33,0.45,1.,0.45),
        (4.,0.45,4.,7.,0.8,-1.10,-0.40,1.,0.45),
        (0.9,1.,0.3,5.,0.16,-0.30,0.45,1.,1.),
        (4.,0.45,4.,9.,1.2,-0.30,0.45,0.,(1.0_f32-0.45*0.45).sqrt()),
        (4.,1.,0.025,0.05,0.16,-0.30,0.45,1.,1.),
        (4.,-0.5,2.,9.,1.2,-0.30,0.45,-1.,0.5),
        (4.,1.,10.,9.,1.2,-0.30,0.45,1.,1.),
    ];
    let smooth = |a:f32,b:f32,x:f32| {
        let t = ((x-a)/(b-a)).clamp(0.,1.);
        t*t*(3.-2.*t)
    };
    for enabled in [false,true] {
        let src = with_shader_features(ShaderFeatures {
            rt_interior_emitters: enabled, ..features
        }, eo_render::restir_di::shader_source) + PROBE;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("DI real emitter evaluator"), source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("DI real emitter evaluator"), layout: None, module: &module,
            entry_point: Some("check_di_emitters"), compilation_options: Default::default(), cache: None,
        });
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("DI emitter scene inputs and results"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: look.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: interiors.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 31, resource: result.as_entire_binding() },
            ],
        });
        let mut enc=d.create_command_encoder(&Default::default());
        {
            let mut pass=enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0,&bg,&[]);
            pass.dispatch_workgroups(1,1,1);
        }
        enc.copy_buffer_to_buffer(&result,0,&staging,0,result.size());
        ctx.queue.submit([enc.finish()]);
        let a: [[f32;4];28] = bytemuck::pod_read_unaligned(&read_mapped(&ctx,&staging).unwrap());
        for (i,(height,ca,dist,range,width,outer,inner,ny,nl)) in cases.into_iter().enumerate() {
            let eligible = range > if enabled { 0. } else { 0.1 };
            let mut shape=smooth(outer,inner,ca);
            let mut denom=(dist*dist).max(0.08);
            if enabled {
                denom=(dist*dist).max(0.04) + 0.45*width.clamp(0.25,1.2)+0.22;
                if height>=1.5 && outer>=-0.7 {
                    let floor=smooth(0.55,0.80,ny)*0.82;
                    let ies=ca.clamp(0.,1.).powf(2.05)*1.38*smooth(0.02,0.32,ca);
                    shape=shape*(1.-floor)+ies*floor;
                }
            }
            let expected = if eligible && dist<range {
                910.*shape*nl*(1.-(dist/range).powi(4)).powi(2)/denom
            } else { 0. };
            for got in a[i*2][..3].iter() {
                assert!((*got-expected).abs() <= 1e-5 + expected*0.001,
                    "DI case {i}, opt-in={enabled}: {got} != {expected}");
            }
            assert!((a[i*2][3]-0.6*expected).abs()<=1e-5+expected*0.001,
                "target inconsistent with emitted irradiance, case {i}");
            assert_eq!(a[i*2+1][0], if eligible {1.} else {0.}, "tile support differs, case {i}");
        }
        // For exact enumeration one of the two lights wins. For the two
        // stochastic proposals account for uniform density and 16 draws.
        // u = 0.72 lies between the point and finite replacement probabilities.
        let common = 0.6_f32 * (1. - (4.0_f32 / 9.).powi(4)).powi(2);
        let pa = common * 910. * if enabled { (0.18 + 0.82 * 1.38) / 16.76 } else { 1. / 16. };
        let pb = common * 2730. / if enabled { 16.58 } else { 16. };
        for (mode, (inv_q, draws, cap)) in [(1., 1., f32::INFINITY), (32., 16., f32::INFINITY), (1024., 16., 24.)].into_iter().enumerate() {
            let mut winners = [false; 2];
            for (case, u) in [0.1_f32, 0.5, 0.72, 0.9].into_iter().enumerate() {
                let take_b = u * (pa + pb) < pb;
                winners[take_b as usize] = true;
                let target = if take_b { pb } else { pa };
                let sum = inv_q * (pa + pb);
                let expected = [if take_b { 9. } else { 3. }, sum, target, (sum / (draws * target)).min(cap)];
                let got = a[16 + mode * 4 + case];
                for (actual, expected) in got.into_iter().zip(expected) {
                    assert!((actual - expected).abs() < 1e-5 + expected * 0.001,
                        "pair mode={mode} case={case} finite={enabled}: {actual} vs {expected}");
                }
            }
            assert_eq!(winners, [true, true]);
        }
    }
}
