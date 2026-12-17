//! (`--car-wear`, CM8's shader half of Docs/CAR-MATERIALS-PLAN.md) The fleet bodies'
//! baked masks in the car shader. Needs a GPU; the frames need the agent library and the
//! masks fetched (`scripts/assets/enhance-vehicles/build_masks.py --fetch`).
//!
//! The off path against the build before the switch: car_wear_frames.rs. Evidence:
//! `EO_CAR_WEAR_SAVE=<dir>` writes this file's frames as PNGs.

use super::car_split::{HOURS, ONE, differing};
use super::car_wear_frames::{BODIES, Cars, Pose, draw, gpu, library, module};
use eo_render::{read_mapped, wgpu};

/// The row's frames with `--car-wear` on (every masked body's masks loaded before the
/// first frame) or off; `view` the masks' debug view (car_wear.rs `set_view`); `top` the
/// finest level on the GPU (car_wear.rs `set_top_mip`); `age` CM3's layer with it
/// (car_age.rs `set_layer`; its textures and table loaded first). Also the masks' GPU bytes,
/// the bodies loaded and the masked bodies, and the bodies that failed.
#[allow(clippy::too_many_arguments)]
fn shot_with(ctx: &eo_render::GpuContext, wear: bool, age: bool, view: u32, top: u32, cars: Cars, size: (u32, u32), pose: Pose) -> (Vec<(Vec<u8>, Vec<u8>)>, (u64, usize, usize), Vec<String>) {
    use eo_render::car_wear::{set_car_wear, set_top_mip, set_view};
    set_car_wear(wear);
    eo_render::car_age::set_layer(age);
    set_view(view);
    set_top_mip(top);
    let out = std::cell::RefCell::new(((0, 0, 0), vec![]));
    let frames = draw(ctx, cars, size, pose, &|a, queue| {
        if cars == Cars::Play {
            assert!(a.car_receiver_ready(), "the play look draws the cars' opaque surfaces through the G-buffer receiver");
        }
        let t0 = std::time::Instant::now();
        let mut failed = if wear { a.car_wear_preload(queue) } else { vec![] };
        if wear {
            eprintln!("car wear: the masks loaded in {:.2} s ({:?})", t0.elapsed().as_secs_f64(), a.car_wear_loaded());
            let t1 = std::time::Instant::now();
            failed.extend(a.car_age_preload(queue));
            eprintln!("car wear: the age layer's textures and table in {:.2} s ({:?})", t1.elapsed().as_secs_f64(), a.car_age_loaded());
        }
        *out.borrow_mut() = (a.car_wear_loaded(), failed);
    });
    set_car_wear(false);
    eo_render::car_age::set_layer(true);
    set_view(0);
    set_top_mip(1);
    let (loaded, failed) = out.into_inner();
    (frames, loaded, failed)
}

/// [`shot_with`] for CM8's masks alone (CM3's layer off).
fn shot(ctx: &eo_render::GpuContext, wear: bool, view: u32, top: u32, cars: Cars, size: (u32, u32), pose: Pose) -> (Vec<(Vec<u8>, Vec<u8>)>, (u64, usize, usize), Vec<String>) {
    shot_with(ctx, wear, false, view, top, cars, size, pose)
}

/// CM3's layer reaches the frame: with the switch, the row with the layer differs from the
/// masks alone, and the switch off draws the bytes of before.
fn age_reaches_the_frame(cars: Cars) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    if !ctx.device.features().contains(eo_render::car_wear::FEATURES) {
        return;
    }
    let size = (320, 180);
    let module = module(cars);
    let (masks, _, _) = shot_with(&ctx, true, false, 0, 1, cars, size, Pose::Row);
    let (layer, _, failed) = shot_with(&ctx, true, true, 0, 1, cars, size, Pose::Row);
    assert!(failed.is_empty(), "{module}: the layer's textures load: {failed:?}");
    for (n, hour) in HOURS.iter().enumerate() {
        let moved = differing(&masks[n].0, &layer[n].0);
        let lighter = moved.iter().filter(|(_, _, a, b, _)| b[0] + b[1] + b[2] > a[0] + a[1] + a[2]).count();
        eprintln!("car wear, {module} {hour} h: the age layer moves {} of {} pixels, {lighter} of them lighter", moved.len(), masks[n].0.len() / 8);
        assert!(!moved.is_empty(), "{module} {hour} h: the age layer reaches the frame");
    }
}

#[test]
fn car_wear_age_reaches_the_cars_own_module() {
    age_reaches_the_frame(Cars::Own);
}

#[test]
fn car_wear_age_reaches_the_play_look() {
    age_reaches_the_frame(Cars::Play);
}

fn save(name: &str, rgba: &[u8], (w, h): (u32, u32)) {
    let Ok(dir) = std::env::var("EO_CAR_WEAR_SAVE") else { return };
    std::fs::create_dir_all(&dir).unwrap();
    let path = std::path::Path::new(&dir).join(format!("{name}.png"));
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(&path).unwrap()), w, h);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(rgba).unwrap();
    eprintln!("car wear: wrote {}", path.display());
}

/// Every body of the row has at least one measured handle in `car-age.json`
/// (`car/wear/handles`) for the age layer's print smudges.
#[test]
fn car_wear_row_bodies_have_their_handles() {
    let lib = library();
    let handles = eo_render::car_age::model_handles(lib);
    for id in BODIES {
        let model = *lib.meta.vehicle_models.get(id).unwrap_or_else(|| panic!("the library draws {id}"));
        let h = handles.get(model as usize).unwrap_or_else(|| panic!("{id}: a handle row"));
        assert!(h.iter().any(|p| p.iter().any(|&v| v != 0.0)), "{id}: no measured handle {h:?}");
    }
}

/// Every body of the row has masks in the library (fleet-v4 and the studio cars are the
/// masked sets), with its finest opaque triangles in runs.
#[test]
fn car_wear_row_bodies_carry_their_masks() {
    let lib = library();
    let masked: Vec<&String> = lib.meta.vehicle_masks.keys().collect();
    eprintln!("car wear: masked bodies {masked:?}");
    if masked.is_empty() {
        eprintln!("car wear: no masked body in the library (masks not fetched?)");
        return;
    }
    for id in BODIES {
        let m = lib.meta.vehicle_masks.get(id).unwrap_or_else(|| panic!("{id} carries masks"));
        assert_eq!(Some(&m.model), lib.meta.vehicle_models.get(id), "{id}: the masks' model is the body's");
        assert!(m.lod0_url.contains("-lod0"), "{id}: {}", m.lod0_url);
    }
}

/// With the switch the masks reach the frame (the masked bodies' ambient light darkens
/// where they occlude themselves); the switch put back draws the first bytes again.
fn masks_reach_the_frame(cars: Cars) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    if !ctx.device.features().contains(eo_render::car_wear::FEATURES) {
        eprintln!("car wear: the adapter lacks {:?}; the switch stays off", eo_render::car_wear::FEATURES);
        return;
    }
    let size = (320, 180);
    {
        let module = module(cars);
        let (off, off_loaded, _) = shot(&ctx, false, 0, 1, cars, size, Pose::Row);
        let (on, (bytes, loaded, masked), failed) = shot(&ctx, true, 0, 1, cars, size, Pose::Row);
        let (back, _, _) = shot(&ctx, false, 0, 1, cars, size, Pose::Row);
        eprintln!("car wear, {module}: {loaded} of {masked} masked bodies loaded, {:.1} MB on the GPU; failed: {failed:?}", bytes as f64 / 1e6);
        assert!(failed.is_empty(), "every masked body's masks load: {failed:?}");
        assert_eq!(off_loaded.0, 0, "off: nothing allocated past the stand-ins");
        for (n, hour) in HOURS.iter().enumerate() {
            assert!(differing(&off[n].0, &back[n].0).is_empty(), "{module} {hour} h: the switch put back draws the same bytes");
            if masked == 0 {
                eprintln!("car wear, {module}: no masked body in the library (masks not fetched?): nothing to draw");
                continue;
            }
            let moved = differing(&off[n].0, &on[n].0);
            let darker = moved.iter().filter(|(_, _, a, b, _)| b[0] + b[1] + b[2] < a[0] + a[1] + a[2]).count();
            eprintln!("car wear, {module} {hour} h: the masks move {} of {} pixels, {darker} of them darker", moved.len(), off[n].0.len() / 8);
            assert!(!moved.is_empty(), "{module} {hour} h: the masks reach the frame");
            assert!(darker * 10 >= moved.len() * 9, "{module} {hour} h: occlusion only darkens");
        }
    }
}

/// `masks_reach_the_frame` in the cars' own module (`--car-finish`).
#[test]
fn car_wear_masks_reach_the_cars_own_module() {
    masks_reach_the_frame(Cars::Own);
}

/// `masks_reach_the_frame` in the mixed module.
#[test]
fn car_wear_masks_reach_the_mixed_module() {
    masks_reach_the_frame(Cars::Mixed);
}

/// `masks_reach_the_frame` in the traced cars (`--car-rt-maps`' group 2).
#[test]
fn car_wear_masks_reach_the_traced_cars() {
    masks_reach_the_frame(Cars::Traced);
}

/// `masks_reach_the_frame` in the play look, where the G-buffer receiver draws the cars'
/// opaque surfaces (car_wear.rs `receiver_entry`).
#[test]
fn car_wear_masks_reach_the_play_look() {
    masks_reach_the_frame(Cars::Play);
}

/// Evidence (`EO_CAR_WEAR_SAVE`): the row and a close view, off, on, the masks themselves
/// (at the 2048 top and the 4096 one) and their coordinates, by day and by night, as the
/// play look draws the cars (traced).
#[test]
fn car_wear_evidence_frames() {
    let Ok(_) = std::env::var("EO_CAR_WEAR_SAVE") else {
        eprintln!("car wear: EO_CAR_WEAR_SAVE not set; no frames written");
        return;
    };
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    if !ctx.device.features().contains(eo_render::car_wear::FEATURES) {
        return;
    }
    let size = (960, 540);
    for (pose, place) in [(Pose::Row, "row"), (Pose::Close, "close")] {
        for (wear, view, top, what) in [(false, 0, 1, "off"), (true, 0, 1, "on"), (true, 1, 1, "masks-2048"), (true, 1, 0, "masks-4096"), (true, 2, 1, "coordinates")] {
            let (frames, (bytes, loaded, _), _) = shot(&ctx, wear, view, top, Cars::Traced, size, pose);
            eprintln!("car wear evidence, {place} {what}: {loaded} bodies, {:.1} MB", bytes as f64 / 1e6);
            for (n, hour) in HOURS.iter().enumerate() {
                save(&format!("{place}-{hour}h-{what}"), &frames[n].1, size);
            }
        }
    }
}

/// What the masks' lookup rests on (car_wear.rs): in an indexed indirect draw, as the
/// agents draw (one command a mesh, `first_index` past other meshes, `first_instance`
/// the slot), a fragment's `primitive_index` counts the draw's own triangles from 0,
/// again from 0 for each instance, and its barycentrics weigh its triangle's corners
/// in index order.
#[test]
fn car_wear_primitive_index_counts_each_draws_triangles_per_instance() {
    let ctx = gpu();
    if !ctx.device.features().contains(eo_render::car_wear::FEATURES) {
        eprintln!("car wear: the adapter lacks {:?}; the switch stays off", eo_render::car_wear::FEATURES);
        return;
    }
    let d = &ctx.device;
    const W: u32 = 64;
    const H: u32 = 16;
    let src = r#"
enable primitive_index;
struct VOut { @builtin(position) p: vec4f, @location(0) @interpolate(flat) inst: u32 };
@vertex fn vs(@location(0) pos: vec2f, @builtin(instance_index) inst: u32) -> VOut {
    var o: VOut;
    let px = pos + vec2f(f32(inst - 5u) * 32.0, 0.0);
    o.p = vec4f(px.x / 32.0 - 1.0, 1.0 - px.y / 8.0, 0.5, 1.0);
    o.inst = inst;
    return o;
}
@fragment fn fs(in: VOut, @builtin(primitive_index) prim: u32, @builtin(barycentric) b: vec3f) -> @location(0) vec4u {
    return vec4u(prim, in.inst, u32(round(b.x * 1000.0)), u32(round(b.y * 1000.0)));
}
"#;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("car wear contract"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    // Four triangles side by side, 8 px apart; corner 0 the left foot, 1 the right, 2 the top.
    let mut verts: Vec<[f32; 2]> = vec![];
    for t in 0..4 {
        let cx = t as f32 * 8.0 + 4.0;
        verts.extend([[cx - 3.5, 15.0], [cx + 3.5, 15.0], [cx, 1.0]]);
    }
    // Two other meshes' triangles first (never drawn), then the four, corners in order.
    let mut idx: Vec<u32> = vec![0, 0, 0, 1, 1, 1];
    idx.extend(0..12u32);
    use wgpu::util::DeviceExt;
    let vb = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::VERTEX });
    let ib = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&idx), usage: wgpu::BufferUsages::INDEX });
    // index_count, instance_count, first_index, base_vertex, first_instance
    let cmd: [u32; 5] = [12, 2, 6, 0, 5];
    let ind = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&cmd), usage: wgpu::BufferUsages::INDIRECT });
    let target = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x2] })],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), targets: &[Some(wgpu::TextureFormat::Rgba32Uint.into())], compilation_options: Default::default() }),
        multiview_mask: None,
        cache: None,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let view = target.create_view(&Default::default());
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 99.0, g: 99.0, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store } })],
            ..Default::default()
        });
        pass.set_pipeline(&pipe);
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.multi_draw_indexed_indirect(&ind, 0, 1);
    }
    let row = (W * 16).div_ceil(256) * 256;
    let b = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * H) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    enc.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(&ctx, &b).unwrap();
    let px = |x: u32, y: u32| -> [u32; 4] {
        let o = (y * row + x * 16) as usize;
        std::array::from_fn(|k| u32::from_le_bytes(raw[o + 4 * k..o + 4 * k + 4].try_into().unwrap()))
    };
    for inst in 0..2u32 {
        for t in 0..4u32 {
            // pixel (4, 14) of triangle t, its centre (4.5, 14.5): corner 2 weighs 0.5 / 14,
            // and corner 1, half a pixel nearer, a little more than corner 0 (0.554, 0.411)
            let p = px(inst * 32 + t * 8 + 4, 14);
            eprintln!("car wear: instance {inst}, triangle {t}: primitive_index {}, instance {}, barycentrics ({}, {}) / 1000", p[0], p[1], p[2], p[3]);
            assert_eq!(p[1], 5 + inst, "the pixel is the instance's");
            assert_eq!(p[0], t, "primitive_index counts the draw's triangles from 0 for each instance");
            assert!(p[2].abs_diff(411) <= 3 && p[3].abs_diff(554) <= 3, "barycentrics weigh the corners in index order: {p:?}");
        }
    }
}

/// (the resident lab) The lab's switches on for one test (`lab::keep_builders`: builders kept,
/// pipelines and shader modules reused), so the masks and the sticker atlas load with their
/// toggles off. Off again at the end, which drops the kept modules too: they are this test's
/// device's, and the next test's device, from a new instance, can carry the same id.
struct InTheLab;

impl InTheLab {
    fn on() -> Self {
        eo_render::lab::keep_builders(true);
        InTheLab
    }
}

impl Drop for InTheLab {
    fn drop(&mut self) {
        eo_render::lab::keep_builders(false);
    }
}

/// In the lab with `car_wear` and `car_decals` off, every masked body's masks and the atlas
/// are on the GPU and the frames are the bytes drawn outside it. One test at a time (`ONE`):
/// the lab's switches are the process's.
fn off_frames_in_the_lab(cars: Cars) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let outside = draw(&gpu(), cars, (320, 180), Pose::Row, &|_, _| {});
    let _lab = InTheLab::on();
    let ctx = gpu();
    let inside = draw(&ctx, cars, (320, 180), Pose::Row, &|a, queue| {
        let t0 = std::time::Instant::now();
        let failed = a.car_wear_preload(queue);
        let wear = t0.elapsed().as_secs_f64();
        let note = a.car_decals_preload(queue);
        let (wear_bytes, layers, bodies) = a.car_wear_loaded();
        let (decal_bytes, atlas) = a.car_decals_loaded();
        eprintln!(
            "car wear, {} in the lab: masks {layers} of {bodies} bodies, {:.1} MB in {wear:.2} s; stickers {:.1} MB in {:.2} s",
            module(cars),
            wear_bytes as f64 / 1e6,
            decal_bytes as f64 / 1e6,
            t0.elapsed().as_secs_f64() - wear
        );
        assert!(failed.is_empty(), "every body's masks load: {failed:?}");
        assert!(layers > 0 && layers == bodies, "the lab loads every masked body's masks");
        assert!(atlas, "the lab loads the sticker atlas: {note:?}");
    });
    for (n, hour) in HOURS.iter().enumerate() {
        let name = format!("{}-{hour}h.hdr", module(cars));
        let differ = differing(&outside[n].0, &inside[n].0);
        eprintln!("car wear, {name}: {} of {} pixels differ in the lab", differ.len(), inside[n].0.len() / 8);
        assert!(differ.is_empty(), "{name}: the lab with the toggles off draws the bytes drawn outside it");
    }
}

#[test]
fn car_wear_off_frames_in_the_lab_of_the_cars_own_module() {
    off_frames_in_the_lab(Cars::Own);
}

#[test]
fn car_wear_off_frames_in_the_lab_of_the_mixed_module() {
    off_frames_in_the_lab(Cars::Mixed);
}

#[test]
fn car_wear_off_frames_in_the_lab_of_the_traced_cars() {
    off_frames_in_the_lab(Cars::Traced);
}

#[test]
fn car_wear_off_frames_in_the_lab_of_the_play_look() {
    off_frames_in_the_lab(Cars::Play);
}
