//! (the resident lab, eo-render lab.rs) Rebuilding the traced passes in place
//! gives the frame of a renderer that never rebuilt them, bit for bit, and a
//! shader overlay that only adds a comment changes nothing; a broken overlay
//! is reported as an error, not a crash. A small scene; needs a GPU with ray
//! queries (skipped, with a line, without them).
//! Stage 1 (`prove_group`): the sky, bloom and occlusion group, the water and glass group.

use eo_render::camera::Camera;
use eo_render::look::{LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::Vec3;

/// The shader overlay, the toggles and `keep_builders` are process-wide: one test at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const W: u32 = 320;
const H: u32 = 180;

fn quad_box(min: Vec3, max: Vec3, kind: ObjectKind, colour: u32, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color: colour });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

fn scene(ctx: &GpuContext) -> Renderer {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    quad_box(Vec3::new(-100.0, -1.0, -100.0), Vec3::new(100.0, 0.0, 100.0), ObjectKind::Terrain, 0xff80_8080, &mut v, &mut i, &mut o);
    quad_box(Vec3::new(10.0, 3.0, -15.0), Vec3::new(40.0, 3.5, 15.0), ObjectKind::Building, 0xff80_8080, &mut v, &mut i, &mut o);
    quad_box(Vec3::new(45.0, 0.0, -30.0), Vec3::new(47.0, 25.0, 30.0), ObjectKind::Building, 0xffc0_c0c0, &mut v, &mut i, &mut o);
    let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let opts = LookOptions { ao: false, ..r.look.options };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(15.0);
    r
}

fn readback(ctx: &GpuContext, tex: &wgpu::Texture) -> Vec<u8> {
    let texel = tex.format().block_copy_size(None).unwrap();
    let (w, h) = (tex.width(), tex.height());
    let row = (w * texel).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).unwrap();
    raw.chunks(row as usize).flat_map(|r| r[..(w * texel) as usize].to_vec()).collect()
}

/// `frames` frames from a fresh history; the HDR target's bytes.
fn render(ctx: &GpuContext, r: &Renderer, frames: u32) -> Vec<u8> {
    render_from(ctx, r, frames, &Camera::new(Vec3::new(25.0, 1.6, 12.0), 0.0, -0.4, W as f32 / H as f32))
}

/// `render` from `cam`.
fn render_from(ctx: &GpuContext, r: &Renderer, frames: u32, cam: &Camera) -> Vec<u8> {
    let d = &ctx.device;
    let out = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let ov = out.create_view(&Default::default());
    let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    for _ in 0..frames {
        r.update(&ctx.queue, cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    }
    readback(ctx, r.look.hdr_target(W, H).texture())
}

#[test]
fn rebuilt_traced_passes_draw_the_same_frame() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    eo_render::rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    if !ctx.ray_query {
        println!("SKIP: {} offers no inline ray queries", ctx.info.name);
        return;
    }
    let f = ShaderFeatures { rt_gi: true, rt_reflect: true, radiance_cache: true, ..ShaderFeatures::ALL };
    eo_render::look::with_shader_features(f, || {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let plain = render(&ctx, &scene(&ctx), 12);
        let mut r = scene(&ctx);
        let rebuilt = r.lab_rebuild_traced().unwrap();
        assert!(rebuilt.contains(&"rt_gi") && rebuilt.contains(&"rt_composite"), "{rebuilt:?}");
        assert!(render(&ctx, &r, 12) == plain, "a rebuild before the first frame draws the frame of no rebuild");
        assert!(pollster::block_on(scope.pop()).is_none());

        #[cfg(feature = "disk-shaders")]
        {
            let dir = std::env::temp_dir().join(format!("eo-lab-overlay-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/rt_gi.wgsl")).unwrap();
            std::fs::write(dir.join("rt_gi.wgsl"), format!("// lab overlay\n{src}")).unwrap();
            eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
            let mut r = scene(&ctx);
            r.lab_rebuild_traced().unwrap();
            assert!(render(&ctx, &r, 12) == plain, "an overlay that only adds a comment changes nothing");
            // a broken overlay: an error in a scope, never a panic.
            std::fs::write(dir.join("rt_gi.wgsl"), format!("{src}\nfn broken( {{")).unwrap();
            eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
            let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _ = r.lab_rebuild_traced();
            assert!(pollster::block_on(scope.pop()).is_some(), "a shader that does not parse is reported");
            eo_render::shader_src::set_overlay(None).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
        }
    });
}

/// (phase 2) The city's class pipelines built again and swapped in draw the frame of the set
/// the renderer started with; an overlay of look_light.wgsl reaches them, a broken one is
/// reported as an error, and the first set swapped back draws as before.
#[test]
fn rebuilt_city_classes_draw_the_same_frame() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    eo_render::rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    if !ctx.ray_query {
        println!("SKIP: {} offers no inline ray queries", ctx.info.name);
        return;
    }
    eo_render::lab::keep_builders(true);
    let f = ShaderFeatures { rt_gi: true, rt_reflect: true, radiance_cache: true, ..ShaderFeatures::ALL };
    eo_render::look::with_shader_features(f, || {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let plain = render(&ctx, &scene(&ctx), 6);
        let mut r = scene(&ctx);
        let set = r.lab_city_build().expect("a lab renderer keeps its city classes' builder");
        let _first = r.lab_city_swap(set);
        assert!(render(&ctx, &r, 6) == plain, "the city classes built again draw the same frame");
        assert!(pollster::block_on(scope.pop()).is_none());

        #[cfg(feature = "disk-shaders")]
        {
            let dir = std::env::temp_dir().join(format!("eo-lab-city-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/look_light.wgsl")).unwrap();
            std::fs::write(dir.join("look_light.wgsl"), format!("// lab overlay\n{src}")).unwrap();
            eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
            let mut r = scene(&ctx);
            let set = r.lab_city_build().unwrap();
            assert!(eo_render::shader_src::overlay_read().iter().any(|p| p.ends_with("look_light.wgsl")), "the city build reads the overlay");
            let _ = r.lab_city_swap(set);
            assert!(render(&ctx, &r, 6) == plain, "a comment-only overlay changes nothing");
            std::fs::write(dir.join("look_light.wgsl"), format!("{src}\nfn broken( {{")).unwrap();
            eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
            let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _ = r.lab_city_build();
            assert!(pollster::block_on(scope.pop()).is_some(), "a city shader that does not parse is reported");
            eo_render::shader_src::set_overlay(None).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
        }
        // a fresh renderer, a new set swapped in and its own first set back.
        let mut r = scene(&ctx);
        let set = r.lab_city_build().unwrap();
        let first = r.lab_city_swap(set);
        let _ = r.lab_city_swap(first);
        assert!(render(&ctx, &r, 6) == plain, "the first set swapped back draws as before");
    });
    eo_render::lab::keep_builders(false);
}

/// The pixels of `a` and `b` (RGBA8) that differ.
fn changed(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count()
}

/// (phase 3) The agents' pipelines and the sky's are in the swapped set: built again from the
/// built-in sources they draw the same frame; an overlay of agents_draw.wgsl that paints the
/// cars one colour changes the car's pixels, an overlay of look_sky.wgsl the sky's, and the
/// first set swapped back draws the frame as before. A sedan on the ground in front of the
/// camera; needs the game's vehicle GLBs (or the agent cache) and ray queries.
#[test]
fn rebuilt_agents_and_sky_draw_the_same_frame() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use eo_agents::library::{CookOptions, Library, PeopleSource};
    eo_render::rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    if !ctx.ray_query {
        println!("SKIP: {} offers no inline ray queries", ctx.info.name);
        return;
    }
    let root = eo_data::DataPaths::discover().expect("repo data").repo_root;
    let lib = Library::load_opts(&root, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off, CookOptions::default()).expect("agent library");
    let sedan = eo_agents::GpuAgent { pos: [25.0, 0.0, 23.0], model: lib.model("sedan").expect("a sedan"), rot: glam::Quat::from_rotation_y(0.4).to_array(), color: 0xff2b33a8, scale: 1.0, ..Default::default() };
    let cam = Camera::new(Vec3::new(25.0, 1.7, 30.0), 0.0, -0.08, W as f32 / H as f32);
    eo_render::lab::keep_builders(true);
    let f = ShaderFeatures { rt_gi: true, rt_reflect: true, radiance_cache: true, ..ShaderFeatures::ALL };
    eo_render::look::with_shader_features(f, || {
        let with_agents = || {
            let r = scene(&ctx);
            r.attach_agents(&ctx, &lib).unwrap();
            r.agents.get().unwrap().upload(&ctx.queue, &[sedan]);
            r
        };
        let shot = |r: &Renderer| render_from(&ctx, r, 6, &cam);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let plain = shot(&with_agents());
        let no_car = shot(&scene(&ctx));
        println!("the sedan covers {} pixels", changed(&plain, &no_car));
        assert!(changed(&plain, &no_car) > 100, "the sedan is in the shot");
        let mut r = with_agents();
        let t0 = std::time::Instant::now();
        let set = r.lab_city_build().expect("a lab renderer keeps its builders");
        println!("lab_city_build (city classes, far layer, props, lawn, agents, sky and post): {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        let _first = r.lab_city_swap(set);
        assert!(shot(&r) == plain, "the agents, sky and post built again draw the same frame");
        assert!(pollster::block_on(scope.pop()).is_none());

        #[cfg(feature = "disk-shaders")]
        {
            let src_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
            let edit = |dir: &std::path::Path, name: &str, from: &str, to: &str| {
                let src = std::fs::read_to_string(format!("{src_dir}/{name}")).unwrap();
                assert_eq!(src.matches(from).count(), 1, "{name}: one place to edit");
                std::fs::write(dir.join(name), src.replace(from, to)).unwrap();
            };
            // (b) the cars painted magenta, (c) the sky green: each its own overlay.
            for (name, from, to, what) in [
                ("agents_draw.wgsl", "fn ag_shade(in: AgOut) -> vec4<f32> {", "fn ag_shade(in: AgOut) -> vec4<f32> {\n    if (in.clip.w > 0.0) { return vec4<f32>(40.0, 0.0, 40.0, 1.0); }", "agents"),
                ("look_sky.wgsl", "fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {\n    return sky_color(in.ndc);", "fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {\n    return vec4<f32>(0.0, 30.0, 0.0, 1.0);", "sky"),
            ] {
                let dir = std::env::temp_dir().join(format!("eo-lab-{what}-{}", std::process::id()));
                std::fs::create_dir_all(&dir).unwrap();
                edit(&dir, name, from, to);
                eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
                let mut r = with_agents();
                let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
                let t0 = std::time::Instant::now();
                let set = r.lab_city_build().unwrap();
                println!("{what} overlay: lab_city_build {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
                assert!(pollster::block_on(scope.pop()).is_none(), "the {what} overlay builds");
                assert!(eo_render::shader_src::overlay_read().iter().any(|p| p.ends_with(name)), "the build reads the {what} overlay");
                eo_render::shader_src::set_overlay(None).unwrap();
                let first = r.lab_city_swap(set);
                let edited = shot(&r);
                let moved = changed(&edited, &plain);
                println!("{what} overlay: {moved} pixels changed");
                match what {
                    // the car's pixels (the sky's and the rest as before)
                    "agents" => assert!(moved > 100 && moved <= changed(&plain, &no_car) + 200, "the cars' colour changes the car alone ({moved})"),
                    // the sky: the top row is open sky in this shot
                    _ => {
                        let top = changed(&edited[..(W * 4 * 4) as usize], &plain[..(W * 4 * 4) as usize]);
                        assert!(top > W as usize, "the sky's colour changes the top rows ({top})");
                    }
                }
                // the first set back: the same frame. A swap with no frame between gives it to
                // the bit; after frames drawn with the edit the temporal history still holds the
                // edit, so a fresh history is compared too.
                let back = r.lab_city_swap(first);
                let after = shot(&r);
                println!("{what} overlay swapped back after 6 frames: {} pixels differ from the plain frame", changed(&after, &plain));
                let mut fresh = with_agents();
                let ours = fresh.lab_city_build().unwrap();
                let base = fresh.lab_city_swap(ours);
                let _ = fresh.lab_city_swap(back);
                let _ = fresh.lab_city_swap(base);
                assert!(shot(&fresh) == plain, "{what}: the first set swapped back draws the frame as before, to the bit");
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    });
    eo_render::lab::keep_builders(false);
}

/// A traced rebuild that stops half-way (a panic once the radiance cache is made) loses the
/// passes after it; the next rebuild brings every pass back, and the frame is the plain one.
#[test]
fn a_traced_rebuild_stopped_half_way_brings_every_pass_back() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    eo_render::rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    if !ctx.ray_query {
        println!("SKIP: {} offers no inline ray queries", ctx.info.name);
        return;
    }
    let f = ShaderFeatures { rt_gi: true, rt_reflect: true, radiance_cache: true, ..ShaderFeatures::ALL };
    eo_render::look::with_shader_features(f, || {
        let plain = render(&ctx, &scene(&ctx), 12);
        let mut r = scene(&ctx);
        let all = r.lab_rebuild_traced().unwrap();
        eo_render::lab::set_toggles(Some([("traced_stop_after".to_string(), "1".to_string())].into()));
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| r.lab_rebuild_traced()));
        eo_render::lab::set_toggles(None);
        assert!(stopped.is_err(), "the rebuild stopped half-way");
        assert!(r.rt_gi().is_none(), "the passes after the stop are gone");
        let again = r.lab_rebuild_traced().unwrap();
        assert_eq!(again, all, "every pass the renderer had is back");
        assert!(r.rt_gi().is_some() && r.rt_composite().is_some());
        assert!(render(&ctx, &r, 12) == plain, "and draws the plain frame");
    });
}

/// `frames` frames from `cam`; the output target's bytes (after post and bloom).
fn shot_out(ctx: &GpuContext, r: &Renderer, frames: u32, cam: &Camera) -> Vec<u8> {
    let d = &ctx.device;
    let out = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let ov = out.create_view(&Default::default());
    let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    for _ in 0..frames {
        r.update(&ctx.queue, cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    }
    readback(ctx, &out)
}

/// One overlay dir per test step: `name` from the built-in source with `from` replaced by `to`
/// (`from` must occur once).
fn overlay(tag: &str, name: &str, from: &str, to: &str) -> std::path::PathBuf {
    let src = std::fs::read_to_string(format!("{}/src/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    assert_eq!(src.matches(from).count(), 1, "{name}: one place to edit");
    let dir = std::env::temp_dir().join(format!("eo-lab-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(name), src.replace(from, to)).unwrap();
    dir
}

/// The lab's whole proof for one group of pipelines, on renderers from `make`:
/// - the set built again from the built-in sources and swapped in draws the plain frame, to the bit;
/// - a set built from a broken shader is reported, is not swapped in, and the old set draws on
///   (the frame of a renderer that never tried, drawn as many frames);
/// - each edit in `edits` (file, from, to, a check of the changed pixel count) reaches the frame.
type Edit<'a> = (&'a str, &'a str, &'a str, &'a dyn Fn(usize) -> bool);
fn prove_group(ctx: &GpuContext, group: &str, make: &dyn Fn() -> Renderer, cam: &Camera, broken: &str, edits: &[Edit]) {
    const N: u32 = 6;
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let t0 = std::time::Instant::now();
    let plain_r = make();
    println!("{group}: a renderer made in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t0 = std::time::Instant::now();
    let plain = shot_out(ctx, &plain_r, N, cam);
    println!("{group}: {N} frames in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let mut r = make();
    let t0 = std::time::Instant::now();
    let set = r.lab_city_build().expect("a lab renderer keeps its builders");
    println!("{group}: lab_city_build (the whole set) {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let _first = r.lab_city_swap(set);
    assert!(shot_out(ctx, &r, N, cam) == plain, "{group}: the set built again from the built-in sources draws the same frame");
    assert!(pollster::block_on(scope.pop()).is_none(), "{group}: the built-in sources build");

    #[cfg(feature = "disk-shaders")]
    {
        // a shader that does not parse: reported; the renderer keeps the set it draws with.
        let src = std::fs::read_to_string(format!("{}/src/{broken}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        let dir = std::env::temp_dir().join(format!("eo-lab-{group}-broken-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(broken), format!("{src}\nfn broken( {{")).unwrap();
        eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let bad = r.lab_city_build();
        eo_render::shader_src::set_overlay(None).unwrap();
        assert!(pollster::block_on(scope.pop()).is_some(), "{group}: a broken {broken} is reported");
        drop(bad); // the caller saw the error: not swapped in
        let _ = std::fs::remove_dir_all(&dir);
        let plain2 = shot_out(ctx, &plain_r, N, cam);
        assert!(shot_out(ctx, &r, N, cam) == plain2, "{group}: after a broken build the old pipelines draw the same frame");
        println!("{group}: broken {broken} reported, old set drawing");

        for (i, (name, from, to, check)) in edits.iter().enumerate() {
            let dir = overlay(&format!("{group}-{i}"), name, from, to);
            eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
            let mut r = make();
            let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let set = r.lab_city_build().unwrap();
            assert!(pollster::block_on(scope.pop()).is_none(), "{group}: the {name} edit builds");
            assert!(eo_render::shader_src::overlay_read().iter().any(|p| p.ends_with(name)), "{group}: the build reads {name}");
            eo_render::shader_src::set_overlay(None).unwrap();
            let _ = r.lab_city_swap(set);
            let moved = changed(&shot_out(ctx, &r, N, cam), &plain);
            println!("{group}: {name} edit: {moved} pixels changed");
            assert!(check(moved), "{group}: the {name} edit reaches the frame ({moved} pixels)");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// (stage 1, group 1) The sky's volume, its reconstruction and the clouds' passes, the resolve,
/// the bloom, the screen occlusion and (`--screen-gi`) its gather and filter are in the set.
#[test]
fn rebuilt_sky_bloom_and_occlusion_draw_the_same_frame() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    eo_render::rt_scene::set_wanted(false);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let cam = Camera::new(Vec3::new(25.0, 1.7, 30.0), 0.0, -0.08, W as f32 / H as f32);
    eo_render::lab::keep_builders(true);
    eo_render::look::with_shader_features(ShaderFeatures::ALL, || {
        let with = |screen_gi: bool| {
            let mut r = scene(&ctx);
            let o = r.look.options;
            let opts = LookOptions { ao: true, screen_gi, sky: eo_render::sky::SkyOptions { clouds: true, fog: true, bloom: true, ..o.sky }, ..o };
            r.look.set_options(&ctx.device, opts);
            r
        };
        let some = |n: usize| n > 50;
        prove_group(
            &ctx,
            "sky",
            &|| with(false),
            &cam,
            "sky_resolve.wgsl",
            &[
                ("sky_volume.wgsl", "textureStore(vol_out, hp, res);", "textureStore(vol_out, hp, vec4<f32>(0.0, 30.0, 0.0, 0.0));", &some),
                ("sky_resolve.wgsl", "fn rs_out(c: vec3<f32>, dist: f32) -> vec4<f32> {", "fn rs_out(c: vec3<f32>, dist: f32) -> vec4<f32> {\n    return vec4<f32>(0.0, 20.0, 0.0, 1.0);", &some),
                ("sky_bloom.wgsl", "vec4<f32>(lv + s, 1.0));", "vec4<f32>(lv + s + vec3<f32>(30.0, 0.0, 30.0), 1.0));", &some),
                ("surfaces_ao.wgsl", "textureStore(ao_out, hp, vec4<f32>(bounce + sun_b, vis));", "textureStore(ao_out, hp, vec4<f32>(bounce + sun_b + vec3<f32>(20.0, 0.0, 0.0), 0.0));", &some),
            ],
        );
        prove_group(
            &ctx,
            "screen-gi",
            &|| with(true),
            &cam,
            "surfaces_ao_gi_filter.wgsl",
            &[
                ("surfaces_ao_gi.wgsl", "textureStore(ao_out, hp, o);", "textureStore(ao_out, hp, vec4<f32>(o.rgb + vec3<f32>(20.0, 0.0, 0.0), 0.0));", &some),
                ("surfaces_ao_gi_filter.wgsl", "textureStore(gf_out, hp, vec4<f32>(o_rgb, clamp(o_a, 0.0, 1.0)));", "textureStore(gf_out, hp, vec4<f32>(o_rgb + vec3<f32>(20.0, 0.0, 0.0), 0.0));", &some),
            ],
        );
    });
    eo_render::lab::keep_builders(false);
}

/// Water east of x = -100 m (as tests/water.rs).
fn water_field() -> eo_water::field::ShoreField {
    use eo_water::field::{ShoreField, to_half_three};
    let (w, h) = (65usize, 65usize);
    let (origin, size) = ([-512.0, -512.0], [1024.0, 1024.0]);
    let mut half = vec![0u16; w * h * 2];
    for r in 0..h {
        for c in 0..w {
            let x = origin[0] + size[0] * c as f64 / (w - 1) as f64;
            half[(r * w + c) * 2] = to_half_three((x + 100.0).clamp(-400.0, 400.0));
            half[(r * w + c) * 2 + 1] = to_half_three(0.0);
        }
    }
    ShoreField { origin, size, width: w, height: h, half, range: [-400.0, 400.0], beach_texels: 0, bake_ms: 0.0 }
}

/// The sea scene of tests/water.rs, (`glass`) with a pane of blended glass over it.
fn sea_scene(ctx: &GpuContext, glass: bool) -> Renderer {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    quad_box(Vec3::new(-400.0, -8.0, -400.0), Vec3::new(400.0, -6.0, 400.0), ObjectKind::Terrain, 0xff60_7080, &mut v, &mut i, &mut o);
    quad_box(Vec3::new(-400.0, -6.0, -400.0), Vec3::new(-100.0, 3.0, 400.0), ObjectKind::Building, 0xff40_8040, &mut v, &mut i, &mut o);
    if glass {
        quad_box(Vec3::new(-10.0, 0.0, 150.0), Vec3::new(10.0, 15.0, 151.0), ObjectKind::Building, 0x80c0_c0c0, &mut v, &mut i, &mut o);
        o.last_mut().unwrap().kind |= eo_render::scene::BLEND_BIT;
    }
    let base = v.len() as i32;
    let first = i.len() as u32;
    let sea = -0.55f32;
    for (x, z) in [(-400.0f32, -400.0f32), (400.0, -400.0), (-400.0, 400.0), (400.0, 400.0)] {
        v.push(Vertex { pos: [x, sea, z], normal: 0, color: 0xff60_4a2e });
    }
    i.extend_from_slice(&[0, 2, 1, 1, 2, 3]);
    o.push(GpuObject::new(ObjectKind::Sea, [-400.0, sea, -400.0], [400.0, sea, 400.0], first, 6, base));
    let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    r.look.set_options(&ctx.device, LookOptions { ao: false, ..r.look.options });
    r.look.set_time_of_day(15.0);
    let data = eo_water::WaterData { field: water_field(), field_from_cache: false, ms: 0.0 };
    r.attach_water(ctx, &eo_render::water::WaterInit { data: &data, extent: [-400.0, -400.0, 400.0, 400.0] });
    let w = r.water.get().expect("water attached");
    w.set_always(true);
    w.set_time(2.0);
    r
}

/// (stage 1, group 2) The water's pipelines (FFT, spectrum, cull, projected reflection, the sea's
/// copy and blend draws, spray, submerged camera, velocity) and the glass's blend draw are in the set.
#[test]
fn rebuilt_water_and_glass_draw_the_same_frame() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    eo_render::rt_scene::set_wanted(false);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let cam = Camera::new(Vec3::new(0.0, 30.0, 200.0), 0.0, -0.3, W as f32 / H as f32);
    eo_render::lab::keep_builders(true);
    eo_render::look::with_shader_features(ShaderFeatures::ALL, || {
        let glass_px = changed(&shot_out(&ctx, &sea_scene(&ctx, true), 6, &cam), &shot_out(&ctx, &sea_scene(&ctx, false), 6, &cam));
        println!("the glass pane covers {glass_px} pixels");
        assert!(glass_px > 100, "the glass is in the shot");
        let some = |n: usize| n > 100;
        let glass_only = move |n: usize| n > 100 && n <= glass_px + 200;
        prove_group(
            &ctx,
            "water",
            &|| sea_scene(&ctx, true),
            &cam,
            "water.wgsl",
            &[
                (
                    "water.wgsl",
                    // (the FFT sea draws with the frame's copy: `fs_copy`)
                    "fn fs_copy(i: VsOut) -> @location(0) vec4<f32> {",
                    "fn fs_copy(i: VsOut) -> @location(0) vec4<f32> {\n    if (i.clip.w > -1.0) { return vec4<f32>(30.0, 0.0, 0.0, 1.0); }",
                    &some,
                ),
                (
                    "water_fft.wgsl",
                    "vec4<f32>(dx, height, dz, max(fo.x, fo.y))",
                    "vec4<f32>(dx, height * 4.0 + 1.5, dz, max(fo.x, fo.y))",
                    &some,
                ),
                (
                    "draw.wgsl",
                    "    var pos = pos_in + copy_offset(o.copy);",
                    "    var pos = pos_in + copy_offset(o.copy) + select(vec3<f32>(0.0), vec3<f32>(0.0, 1000.0, 0.0), (o.kind & 256u) != 0u);",
                    &glass_only,
                ),
            ],
        );
    });
    eo_render::lab::keep_builders(false);
}

/// The street props' library, cooked once per test (the JS street-prop GLBs, or their proxies).
fn prop_library() -> eo_render::props_lib::PropLibrary {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let lens = eo_data::CaStandards::load(&paths).unwrap().metric_key("signal-lens-size", "circularNewFaces").unwrap();
    eo_render::props_lib::PropLibrary::cook(&paths.repo_root, &js, lens).unwrap()
}

/// `scene` with a tree and a signal pole in front of the camera.
fn props_scene(ctx: &GpuContext, lib: &eo_render::props_lib::PropLibrary) -> Renderer {
    use eo_props::Model;
    let r = scene(ctx);
    r.attach_props(ctx, lib).unwrap();
    let inst = |model: Model, p: Vec3, scale: [f32; 3]| eo_render::props::GpuPropInstance { pos: p.to_array(), yaw: 0.0, scale, model: model as u32, variant: 0, lamp: 0, slope: 0.0, pad: 0 };
    let list = [inst(Model::Tree, Vec3::new(21.0, 0.0, 16.0), [5.0, 9.0, 5.0]), inst(Model::SignalPole, Vec3::new(28.0, 0.0, 20.0), [1.0, 6.9, 1.0])];
    r.write(&ctx.queue, eo_render::upload::Target::PropInstances, 0, bytemuck::cast_slice(&list));
    r.props.get().unwrap().set_high_water(list.len() as u32);
    r
}

/// (stage 2, groups 3 and 5) The props' cull, draws and sun casters, and the city's cull and sun
/// casters (cull and depth) are in the set.
#[test]
fn rebuilt_props_and_sun_casters_draw_the_same_frame() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    eo_render::rt_scene::set_wanted(false);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let cam = Camera::new(Vec3::new(25.0, 1.7, 30.0), 0.0, -0.08, W as f32 / H as f32);
    let t0 = std::time::Instant::now();
    let lib = prop_library();
    println!("props cooked in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    eo_render::lab::keep_builders(true);
    eo_render::look::with_shader_features(ShaderFeatures::ALL, || {
        let props_px = changed(&shot_out(&ctx, &props_scene(&ctx, &lib), 6, &cam), &shot_out(&ctx, &scene(&ctx), 6, &cam));
        println!("the props and their shadows cover {props_px} pixels");
        assert!(props_px > 100, "the props are in the shot");
        let some = |n: usize| n > 50;
        let props_only = move |n: usize| n > 50 && n <= props_px + 200;
        prove_group(
            &ctx,
            "props",
            &|| props_scene(&ctx, &lib),
            &cam,
            "props_shadow.wgsl",
            &[
                // nothing scattered: the props are drawn nowhere
                ("props_cull.wgsl", "fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {\n    let i = gid.x;\n    if (i >= pr.counts.x) {", "fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {\n    let i = gid.x;\n    if (true) {", &props_only),
                // the props' sun shadows lifted out of the map
                ("props_shadow.wgsl", "let world = pr_world_leaf(inst, pos, uv, sway, is_leaf);", "let world = pr_world_leaf(inst, pos, uv, sway, is_leaf) + vec3<f32>(0.0, 1000.0, 0.0);", &props_only),
            ],
        );
        prove_group(
            &ctx,
            "sun-casters",
            &|| scene(&ctx),
            &cam,
            "look_shadow_draw.wgsl",
            &[
                // no caster reaches the map
                ("look_shadow_draw.wgsl", "    return sv.view_proj * vec4<f32>(p, 1.0);", "    return vec4<f32>(2.0, 2.0, 0.5, 1.0);", &some),
                ("look_shadow_cull.wgsl", "    let n = sp.object_count;", "    let n = 0u;", &some),
                // the city's cull drops the tall wall (object 2)
                ("cull.wgsl", "    let ls = lod_select(i, o);", "    if (i == 2u) { return; }\n    let ls = lod_select(i, o);", &some),
            ],
        );
    });
    eo_render::lab::keep_builders(false);
}

// The ordinary scenes have no glTF extension atlas. Build this one through
// the material cook and upload so the lab retains a real mapped city layout.
#[cfg(feature = "disk-shaders")]
fn mapped_parallax_scene(ctx: &GpuContext) -> Renderer {
    use eo_assets::glb::{AlphaMode, CookedMaterial, pack_normal};
    use eo_assets::material_extensions::{ExtensionMap, MapKind};
    use eo_render::authored::{GpuMaterial, MaterialTable, pack_uv0_f16};

    let g = GpuMaterial { flags: 0, ..GpuMaterial::vertex_colour() };
    let material = CookedMaterial {
        name: "panel:height-2mm:wood".into(),
        extensions: Default::default(),
        extension_maps: vec![ExtensionMap {
            kind: MapKind::MetallicRoughness, uv_set: 0, alpha_cutoff: -2.,
            width: 2, height: 2, scale: [1.; 2], offset: [0.; 2], rotation: 0.,
            wrap: [0; 2], normal_scale: 1.,
            rgba: vec![255, 200, 0, 32, 255, 200, 0, 192, 255, 200, 0, 128, 255, 200, 0, 64].into(),
        }],
        base_color: g.base, roughness: g.params[0], metallic: g.params[1],
        emissive: [0.; 3], emissive_strength: 1., double_sided: false,
        alpha_mode: AlphaMode::Opaque, alpha_cutoff: 0.5,
    };
    let mut table = MaterialTable::new();
    table.gltf_materials = true;
    let id = table.gltf(&material.name, g, &material);
    assert!(table.uses_gltf_uv0(id as usize));
    let record = (-table.gpu[id as usize].emissive[3]) as usize;
    assert_ne!(table.gpu[record].flags, 0, "missing ORM height descriptor");

    let normal = pack_normal(Vec3::new(0., 1., 1.).normalize());
    let vertices = [
        ([-1., -1., -2.], [0., 0.]), ([1., -1., -2.], [1., 0.]), ([-1., 1., -4.], [0., 1.]),
    ].map(|(pos, uv)| Vertex { pos, normal, color: pack_uv0_f16(uv) });
    let mut panel = GpuObject::new(ObjectKind::Building, [-1., -1., -4.], [1., 1., -2.], 0, 3, 0);
    panel.material = id;
    let init = eo_render::RendererInit {
        vertices: &vertices, indices: &[0, 1, 2], objects: &[panel], materials: &table.gpu,
        extra_vertices: 0, extra_indices: 0, groups: &[], hlod_enter_m: 0., hlod_exit_m: 0.,
        kit_layers: 0, kit_res: 1, color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        sample_count: 1, multiplier: 1, debug_ids: false, blend_first_object: 0,
    };
    Renderer::from_init_with_maps(ctx, &init, None, None, None, Some(&table.gltf_maps)).unwrap()
}

/// Every .wgsl file under src/ is read by a pipeline the lab builds again (lab_city_build,
/// lab_rebuild_traced) in these scenes, or is listed: `lab::not_rebuilt` (parts that read it
/// and are not built again), `lab::REBUILT_ELSEWHERE` (built again, but by parts these scenes
/// do not attach) or `lab::NEVER_IN_FRAME`.
#[cfg(feature = "disk-shaders")]
#[test]
fn every_shader_file_is_rebuilt_or_listed() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let src = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "wgsl") {
                out.push(p);
            }
        }
    }
    let mut files = vec![];
    walk(&src, &mut files);
    let rel = |p: &std::path::Path, base: &std::path::Path| p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/");
    // an overlay of every file, unchanged
    let dir = std::env::temp_dir().join(format!("eo-lab-all-{}", std::process::id()));
    for f in &files {
        let to = dir.join(rel(f, &src));
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(f, &to).unwrap();
    }
    // SERIAL owns the process-wide lab settings. Reset them even when an
    // assertion about the rebuilt shaders fails.
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            let _ = eo_render::shader_src::set_overlay(None);
            eo_render::lab::set_toggles(None);
            eo_render::lab::keep_builders(false);
            eo_render::rt_scene::set_wanted(self.0);
        }
    }
    let reset = Reset(eo_render::rt_scene::wanted());
    eo_render::rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let lib = prop_library();
    eo_render::lab::keep_builders(true);
    let f = ShaderFeatures { rt_gi: true, rt_reflect: true, radiance_cache: true, ..ShaderFeatures::ALL };
    let mut read = eo_render::look::with_shader_features(f, || {
        let mut rich = props_scene(&ctx, &lib);
        let o = rich.look.options;
        rich.look.set_options(&ctx.device, LookOptions { ao: true, screen_gi: true, sky: eo_render::sky::SkyOptions { clouds: true, fog: true, bloom: true, ..o.sky }, ..o });
        let mut sea = sea_scene(&ctx, true);
        eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
        let t0 = std::time::Instant::now();
        for r in [&mut rich, &mut sea] {
            drop(r.lab_city_build());
            if ctx.ray_query {
                let _ = r.lab_rebuild_traced();
            }
        }
        println!("built again in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        let read: std::collections::BTreeSet<String> = eo_render::shader_src::overlay_read().iter().map(|p| rel(p, &dir)).collect();
        eo_render::shader_src::set_overlay(None).unwrap();
        read
    });
    // Only count the opt-in rebuild. Creating a renderer also assembles
    // shader sources and cannot by itself prove the lab can rebuild them.
    use eo_render::brdf::PbrFeatures as Pbr;
    let mapped = ShaderFeatures {
        pbr: Pbr(Pbr::SPECULAR | Pbr::SKIP_COMPRESSION),
        ..ShaderFeatures::NONE
    };
    eo_render::look::with_shader_features(mapped, || {
        let parallax = |v: &str| {
            eo_render::lab::set_toggles(Some([("material_parallax".to_owned(), v.to_owned())].into()));
        };
        parallax("0");
        let scene = mapped_parallax_scene(&ctx);
        parallax("1");
        eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _pipes = scene.lab_city_build().expect("mapped city needs a retained lab builder");
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "mapped city failed to rebuild: {error:?}");
        let files = eo_render::shader_src::overlay_read();
        for name in ["parallax.wgsl", "gltf_parallax.wgsl"] {
            assert!(files.contains(&dir.join(name)), "mapped rebuild missed {name}");
        }
        read.extend(files.iter().map(|p| rel(p, &dir)));
    });
    drop(reset);
    let _ = std::fs::remove_dir_all(&dir);
    let mut unlisted = vec![];
    for f in &files {
        let name = rel(f, &src);
        let listed = !eo_render::lab::not_rebuilt(&name).is_empty() || eo_render::lab::REBUILT_ELSEWHERE.contains(&name.as_str()) || eo_render::lab::NEVER_IN_FRAME.contains(&name.as_str());
        if !read.contains(&name) && !listed {
            unlisted.push(name);
        }
    }
    let names: std::collections::BTreeSet<String> = files.iter().map(|f| rel(f, &src)).collect();
    let stale: Vec<&str> = eo_render::lab::NOT_REBUILT.iter().map(|(f, _)| *f).chain(eo_render::lab::REBUILT_ELSEWHERE.iter().copied()).chain(eo_render::lab::NEVER_IN_FRAME.iter().copied()).filter(|f| !names.contains(*f)).collect();
    assert!(stale.is_empty(), "lab.rs lists files that are gone: {stale:?}");
    let partly: Vec<&str> = eo_render::lab::NOT_REBUILT.iter().map(|(f, _)| *f).collect();
    println!("only partly applied (lab::not_rebuilt): {partly:?}");
    println!("{} files, {} read by the rebuilt pipelines here, {} only partly applied", files.len(), read.len(), partly.len());
    println!("UNLISTED {}: {unlisted:?}", unlisted.len());
    assert!(unlisted.is_empty(), "files neither rebuilt here nor listed in lab.rs: {unlisted:?}");
}

/// (the lab, `pipeline_threads::set_reuse`) A pipeline built again from the same input takes the
/// kept Metal objects, also from a module made anew from the same text; one character of the
/// text, another entry point, another constant or another state field is compiled again, and
/// each draws its own picture. Counted per build scope (`PendingPipelines::reused`).
#[test]
fn an_unchanged_pipeline_is_reused_and_a_changed_one_is_not() {
    use eo_render::pipeline_threads::{detach, set_reuse};
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    if !cfg!(target_vendor = "apple") || eo_render::pipeline_threads::thread_count() == 0 {
        println!("SKIP: pipelines are reused on Metal, with pipeline threads");
        return;
    }
    let d = &ctx.device;
    // (a text no other test has made: the first build compiles)
    let tag = format!("{:?}", std::time::SystemTime::now());
    let text = |fs_scale: &str| {
        format!(
            "// reuse test {tag}
override k: f32 = 1.0;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}}
@fragment fn fs_a(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{
    return vec4<f32>(fract(p.x * {fs_scale} * k), fract(p.y * 0.11), 0.5, 1.0);
}}
@fragment fn fs_b(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{
    return vec4<f32>(0.2, fract(p.x * 0.31), fract(p.y * 0.05 * k), 1.0);
}}
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64) fn cs_a(@builtin(global_invocation_id) id: vec3<u32>) {{ out[id.x] = f32(id.x) * k; }}
@compute @workgroup_size(64) fn cs_b(@builtin(global_invocation_id) id: vec3<u32>) {{ out[id.x] = f32(id.x) + k; }}
"
        )
    };
    let module = |src: String| d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("reuse-test"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let pipe = |m: &wgpu::ShaderModule, fs: &str, k: f64, mask: wgpu::ColorWrites| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("reuse-test-draw"),
            layout: None,
            vertex: wgpu::VertexState { module: m, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: m,
                entry_point: Some(fs),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &[("k", k)], ..Default::default() },
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: mask })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let draw = |p: &wgpu::RenderPipeline| {
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                ..Default::default()
            });
            pass.set_pipeline(p);
            pass.draw(0..3, 0..1);
        }
        ctx.queue.submit([enc.finish()]);
        readback(&ctx, &tex)
    };
    // (pipeline, reused) for one build in its own scope
    let build = |f: &dyn Fn() -> wgpu::RenderPipeline| {
        let (p, pending) = detach(f);
        assert!(pending.failed().is_empty());
        assert_eq!(pending.total(), 1);
        (p, pending.reused() == 1)
    };
    set_reuse(true);
    let m = module(text("0.37"));
    let all = wgpu::ColorWrites::ALL;
    let (first, reused) = build(&|| pipe(&m, "fs_a", 1.0, all));
    assert!(!reused, "a new pipeline is compiled");
    let plain = draw(&first);
    let (again, reused) = build(&|| pipe(&m, "fs_a", 1.0, all));
    assert!(reused, "the same pipeline again is the kept one");
    assert!(draw(&again) == plain);
    let m2 = module(text("0.37"));
    let (fresh, reused) = build(&|| pipe(&m2, "fs_a", 1.0, all));
    assert!(reused, "a module made anew from the same text gets the kept pipeline");
    assert!(draw(&fresh) == plain);
    let m3 = module(text("0.38"));
    for (what, f) in [
        ("one character of the text", &(|| pipe(&m3, "fs_a", 1.0, all)) as &dyn Fn() -> wgpu::RenderPipeline),
        ("another entry point", &|| pipe(&m, "fs_b", 1.0, all)),
        ("another constant", &|| pipe(&m, "fs_a", 2.0, all)),
        ("another state field (write mask)", &|| pipe(&m, "fs_a", 1.0, wgpu::ColorWrites::RED | wgpu::ColorWrites::ALPHA)),
    ] {
        let (p, reused) = build(f);
        assert!(!reused, "{what}: compiled again");
        assert!(draw(&p) != plain, "{what}: draws its own picture");
        let (_, reused) = build(f);
        assert!(reused, "{what}: kept from then on");
    }
    // compute: the same again is kept, another entry point is not.
    let cp = |m: &wgpu::ShaderModule, e: &str| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("reuse-test-fill"), layout: None, module: m, entry_point: Some(e), compilation_options: Default::default(), cache: None });
    let reused = |f: &dyn Fn() -> wgpu::ComputePipeline| {
        let (_, pending) = detach(f);
        assert!(pending.failed().is_empty());
        pending.reused() == 1
    };
    assert!(!reused(&|| cp(&m, "cs_a")));
    assert!(reused(&|| cp(&m2, "cs_a")));
    assert!(!reused(&|| cp(&m, "cs_b")));
    // off: every build compiles, as in the game.
    set_reuse(false);
    let (_, reused) = build(&|| pipe(&m, "fs_a", 1.0, all));
    assert!(!reused, "with reuse off nothing is kept");
}

/// Where the time of a rebuild of the lab's set goes, and how many of its pipelines one file's
/// edit really changes: the rich scene's set built again without reuse (as before), then with
/// it, then with an edit of one file. Prints the numbers; checks that an unchanged set is all reused.
#[test]
fn rebuild_time_with_and_without_reuse() {
    use eo_render::pipeline_threads::{detach, set_reuse, take_stats};
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !cfg!(target_vendor = "apple") || eo_render::pipeline_threads::thread_count() == 0 {
        println!("SKIP: pipelines are reused on Metal, with pipeline threads");
        return;
    }
    eo_render::rt_scene::set_wanted(false);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    eo_render::lab::keep_builders(true);
    set_reuse(false);
    eo_render::look::with_shader_features(ShaderFeatures::ALL, || {
        let mut r = scene(&ctx);
        let o = r.look.options;
        r.look.set_options(&ctx.device, LookOptions { ao: true, screen_gi: true, sky: eo_render::sky::SkyOptions { clouds: true, fog: true, bloom: true, ..o.sky }, ..o });
        let mut rebuild = |what: &str| {
            take_stats();
            let t = std::time::Instant::now();
            let (set, pending) = detach(|| r.lab_city_build());
            let calling = t.elapsed().as_secs_f64() * 1e3;
            assert!(pending.failed().is_empty());
            let total = t.elapsed().as_secs_f64() * 1e3;
            drop(set);
            let s = take_stats();
            println!(
                "{what}: {} pipelines, {} new, {} reused; {} modules parsed, {} kept ones; {total:.0} ms in all, {calling:.0} ms on the calling thread (WGSL parse and validate, wgpu's checks); summed over the builds: {:.0} ms, naga MSL {:.0} ms, Metal libraries {:.0} ms, states {:.0} ms; kept {:?}",
                pending.total(),
                pending.total() - pending.reused(),
                pending.reused(),
                s.modules,
                s.modules_reused,
                s.build_ms,
                s.msl_ms,
                s.library_ms,
                s.state_ms,
                eo_render::pipeline_threads::reuse_kept(),
            );
            (pending.total(), pending.reused())
        };
        rebuild("before (no reuse)");
        set_reuse(true);
        rebuild("reuse on, first build (fills the stores)");
        let (n, kept) = rebuild("reuse on, nothing changed");
        assert_eq!(kept, n, "an unchanged set is all reused");
        #[cfg(feature = "disk-shaders")]
        for (name, from, to) in [
            ("sky_bloom.wgsl", "vec4<f32>(lv + s, 1.0));", "vec4<f32>(lv + s * 1.01, 1.0));"),
            ("look_light.wgsl", "    return 0.0204 + 0.9796 * grazing", "    return 0.0205 + 0.9796 * grazing"),
            ("draw.wgsl", "    var pos = pos_in + copy_offset(o.copy);", "    var pos = pos_in + copy_offset(o.copy) * 1.0001;"),
        ] {
            let src = std::fs::read_to_string(format!("{}/src/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
            let edited = if src.contains(from) && from != to { src.replacen(from, to, 1) } else { format!("{src}\nfn lab_unused_{}() -> f32 {{ return 1.0; }}\n", name.len()) };
            let dir = std::env::temp_dir().join(format!("eo-lab-reuse-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(name), edited).unwrap();
            eo_render::shader_src::set_overlay(Some(dir.clone())).unwrap();
            rebuild(&format!("reuse on, one edit of {name}"));
            rebuild(&format!("reuse on, the same edit of {name} again"));
            eo_render::shader_src::set_overlay(None).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
        }
    });
    set_reuse(false);
    eo_render::lab::keep_builders(false);
}
