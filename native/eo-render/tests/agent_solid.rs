//! (`agent_solid`, agents.rs `AgentsGpu::solid_depth`) The opaque agents with the depth of their
//! solid part drawn first give the same frame, byte for byte, as without it: every body of the
//! library (cars, trucks, buses, people, animals), rows of them behind one another, from the
//! street and from close by, by day and by night; and so with `--car-damage`'s dents, every
//! caged car of a shot dented at its front corner (the dents move the vertices in `agent_vs`,
//! which the solid part's depth draws too). Needs a GPU and the agent library (and for the
//! dents the vehicle cages).

use eo_agents::automotive::dent_stream::draw_block;
use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_agents::{CLASS_VEHICLE, GpuAgent, M_ATLAS};
use eo_render::agents_dents::{DentDraw, MAX_DENTED};
use eo_render::camera::Camera;
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3};

const W: u32 = 640;
const H: u32 = 360;
const HOURS: [f64; 2] = [13.0, 21.5];
const SETTLE: usize = 6;
/// Pictures without it, then with it: by day they come round every third, at night every second.
const PICTURES: [usize; 2] = [6, 3];

fn ground(v: &mut Vec<Vertex>, i: &mut Vec<u32>, o: &mut Vec<GpuObject>) {
    let (min, max) = (Vec3::new(-200.0, -1.0, -200.0), Vec3::new(200.0, 0.0, 200.0));
    for k in 0..8 {
        let p = Vec3::new(if k & 1 != 0 { max.x } else { min.x }, if k & 2 != 0 { max.y } else { min.y }, if k & 4 != 0 { max.z } else { min.z });
        v.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    o.push(GpuObject::new(ObjectKind::Terrain, min.to_array(), max.to_array(), 0, 36, 0));
}

/// The HDR target's bytes after a frame.
fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera) -> Vec<u8> {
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
    // a camera cut, then the same phase: every history starts afresh
    r.look.sky.set_clock(0.0, 0.0);
    r.look.sky.snap_adaptation();
    r.update(&ctx.queue, &Camera { eye: cam.eye + Vec3::Y * 100.0, ..*cam });
    r.look.align_frame_phase(1 << 14);
    r.lab_restart_frames();
    for _ in 0..12 {
        r.update(&ctx.queue, cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    }
    let hdr = r.look.hdr_target(W, H);
    let row = (W * 8).div_ceil(256) * 256;
    let b = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * H) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = d.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        hdr.texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &b).unwrap();
    (0..H as usize).flat_map(|y| raw[y * row as usize..y * row as usize + W as usize * 8].to_vec()).collect()
}

/// The pixels two frames differ in, the largest step in f16 units, and where.
fn differing(a: &[u8], b: &[u8]) -> (usize, u16, Vec<(u32, u32, u16)>) {
    let half = |p: &[u8], k: usize| u16::from_le_bytes([p[2 * k], p[2 * k + 1]]);
    let mut at: Vec<(u32, u32, u16)> = a
        .chunks(8)
        .zip(b.chunks(8))
        .enumerate()
        .filter(|(_, (p, q))| p != q)
        .map(|(i, (p, q))| (i as u32 % W, i as u32 / W, (0..4).map(|k| half(p, k).abs_diff(half(q, k))).max().unwrap_or(0)))
        .collect();
    at.sort_by_key(|d| std::cmp::Reverse(d.2));
    (at.len(), at.first().map_or(0, |d| d.2), at.into_iter().take(6).collect())
}

fn solid(on: bool) {
    eo_render::lab::set_toggles(Some([("agent_solid".to_string(), u32::from(on).to_string())].into()));
}

/// Test values, not data: a caged body's cage offsets for a hit at its front left corner,
/// `depth` deep (as eo-player `crash_marks::cage_offsets` presses a zone; CM11's sheet: a
/// quarter metre in from the side, 0.46 m up, straight back).
fn corner_offsets(points: &[[f32; 3]], depth: f32) -> Vec<[f32; 3]> {
    let left = points.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
    let front = points.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
    let (point, n, radius, zone) = (Vec3::new(left - 0.25, 0.46, front), Vec3::NEG_Z, 0.53f32, 0.74f32.max(depth));
    let geo: Vec<(f32, f32)> = points
        .iter()
        .map(|p| {
            let rel = Vec3::from(*p) - point;
            let along = rel.dot(n);
            (along, (rel - n * along).length())
        })
        .collect();
    let face = geo.iter().filter(|g| g.1 < radius).map(|g| g.0).fold(f32::MAX, f32::min);
    geo.iter()
        .map(|&(along, across)| {
            let behind = along - face;
            let t = across / radius;
            let fall = if t < 1.0 { (1.0 - t * t).powi(2) } else { 0.0 };
            let target = if behind < zone { depth * fall * (1.0 - behind.max(0.0) / zone) } else { 0.0 };
            (n * target).to_array()
        })
        .collect()
}

#[test]
fn solid_depth_first_draws_the_same_bytes() {
    draws_the_same_bytes(false);
}

/// (`--car-damage`) The dents move the solid part's depth with the car: no part of a dented car
/// drawn behind its own depth and lost.
#[test]
fn solid_depth_first_follows_the_dents() {
    draws_the_same_bytes(true);
}

/// The two cases one at a time: each turns on process-wide switches (`lab::keep_builders`, whose
/// shader-module and Metal pipeline reuse is shared by every device of the process; the people's
/// fade), so the other's GPU instance would be handed modules it never made.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn draws_the_same_bytes(dents: bool) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let cook = CookOptions { gltf_materials: true, car_materials: true, car_panels: true, fleet_v4: true, studio_cars: true, vehicle_materials: Some(Default::default()), car_damage: dents, ..Default::default() };
    let mut lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off, cook).expect("agent library");
    if dents && lib.dents.is_none() {
        eprintln!("agent solid: the vehicle cages are not fetched; the dents are not drawn");
        return;
    }
    // Exercise alpha cut-outs in every LOD even without a local actor pack.
    crate::agents::add_skinned_fixture(&mut lib);
    let model = lib.models[*lib.meta.people_models.last().unwrap() as usize];
    let atlas = lib.atlases.last_mut().unwrap();
    let width = atlas.res as usize;
    for (i, pixel) in atlas.maps[0].chunks_exact_mut(4).enumerate() {
        pixel[3] = if i % width < width / 2 { 0 } else { 255 };
    }
    let mesh = lib.meshes[model.meshes[0] as usize];
    let material = lib.vertices[mesh.base_vertex as usize].tag;
    let base_vertex = lib.vertices.len() as i32;
    let first_index = lib.indices.len() as u32;
    const SIDE: u32 = 24;
    for y in 0..=SIDE {
        for x in 0..=SIDE {
            let u = x as f32 / SIDE as f32;
            let v = y as f32 / SIDE as f32;
            lib.vertices.push(eo_agents::AgentVertex {
                pos: [0.8 * (u - 0.5), 1.8 * v, 0.],
                normal: [0, 0, 127, 0],
                uv: [(u * 65535.) as u16, (v * 65535.) as u16],
                weights: [255, 0, 0, 0], tag: material, ..Default::default()
            });
            if x < SIDE && y < SIDE {
                let i = y * (SIDE + 1) + x;
                lib.indices.extend([i, i + 1, i + SIDE + 1, i + 1, i + SIDE + 2, i + SIDE + 1]);
            }
        }
    }
    for id in model.meshes {
        lib.meshes[id as usize] = eo_agents::GpuMesh {
            first_index, base_vertex, index_count: 6 * SIDE * SIDE, ..mesh
        };
    }
    // perforated trim (family 9, no piece of this library has it) on every fourth finish of the cars
    for (n, m) in lib.materials.iter_mut().filter(|m| m.params[3] < 0.0 && m.layer != -2 && m.flags & M_ATLAS == 0).enumerate() {
        if n % 4 == 0 {
            (m.params[3], m.rough_flatten) = (-9.0, 60.0);
        }
    }
    // one material a triangle: what lets the vertices of one agree (`ag_holes`)
    let mut triangles = [0usize; 3]; // solid, atlas cut-outs, perforated trim
    for (n, m) in lib.meshes.iter().enumerate() {
        for t in lib.indices[m.first_index as usize..(m.first_index + m.index_count) as usize].chunks(3) {
            let tag = |k: usize| lib.vertices[(m.base_vertex + t[k] as i32) as usize].tag & 0xffff;
            assert!(tag(0) == tag(1) && tag(1) == tag(2), "mesh {n}: a triangle of two materials");
            let mat = &lib.materials[tag(0) as usize];
            triangles[if mat.flags & M_ATLAS != 0 { 1 } else if mat.params[3] == -9.0 { 2 } else { 0 }] += 1;
        }
    }
    eprintln!("agent solid: {} triangles without holes, {} of the atlases, {} of perforated trim", triangles[0], triangles[1], triangles[2]);
    assert!(triangles.iter().all(|&n| n > 1000), "every kind is drawn: {triangles:?}");
    eo_render::lab::keep_builders(true);
    let fade = eo_render::agents::npc_fade();
    eo_render::agents::set_npc_fade(true);
    let features = ShaderFeatures { car_materials: true, car_reflections: true, car_finish: false, car_signals: false, car_lamps: true, car_wet: true, ..ShaderFeatures::ALL };
    let (changed, holes) = look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        ground(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let options = LookOptions { car_materials: 1, car_lamps: 1, car_wet: 1, car_reflections: 1, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        let scopes = (ctx.device.push_error_scope(wgpu::ErrorFilter::Validation), ctx.device.push_error_scope(wgpu::ErrorFilter::Internal));
        r.attach_agents(&ctx, &lib).unwrap_or_else(|e| panic!("attach_agents: {e:#}"));
        for e in [pollster::block_on(scopes.1.pop()), pollster::block_on(scopes.0.pop())].into_iter().flatten() {
            panic!("{e}");
        }
        // from the street, and from beside the first row, where the cabins and the wheels are large
        let views = [
            Camera::new(Vec3::new(0.0, 1.6, 0.0), 0.0, -0.06, W as f32 / H as f32),
            Camera::new(Vec3::new(1.2, 1.5, -3.4), 0.3, -0.12, W as f32 / H as f32),
        ];
        let models: Vec<u32> = (0..lib.models.len() as u32).collect();
        let (mut changed, mut holes, mut shots) = (vec![], vec![], 0);
        for (s, some) in models.chunks(18).enumerate() {
            let agents: Vec<GpuAgent> = some
                .iter()
                .enumerate()
                    // (every fifth is half faded in)
                .map(|(n, &model)| {
                    let car = lib.models[model as usize].class == CLASS_VEHICLE;
                    let (row, col) = (n / 6, n % 6);
                    let x = (col as f32 - 2.5) * if car { 2.6 } else { 1.2 } + row as f32 * 0.7;
                    let z = -6.0 - row as f32 * if car { 5.0 } else { 1.5 };
                    GpuAgent { pos: [x, 0.0, z], model, rot: Quat::from_rotation_y(0.6 + n as f32).to_array(), color: (if n % 5 == 2 { 0x8000_0000 } else { 0xff00_0000 }) | (0x2b_33a8 + n as u32 * 0x0003_2a11), scale: 1.0, ..Default::default() }
                })
                .collect();
            let g = r.agents.get().unwrap();
            g.upload(&ctx.queue, &agents);
            // every caged car of the shot dented at its front corner, as deep as it is drawn
            let blocks: Vec<(u32, Vec<[u32; 4]>)> = lib
                .dents
                .iter()
                .flat_map(|d| agents.iter().enumerate().filter_map(move |(n, a)| d.model(a.model).map(|m| (n as u32, m))))
                .take(MAX_DENTED)
                .map(|(n, m)| (n, draw_block(m, &mut corner_offsets(&m.points, 0.25), &[]).0))
                .collect();
            if dents {
                eprintln!("agent solid: shot {s}: {} cars dented", blocks.len());
                assert!(!blocks.is_empty() || s > 0, "the first shot has caged cars");
                g.set_dents(&ctx.queue, &blocks.iter().map(|(n, b)| DentDraw { agent: *n, key: u64::from(*n), rev: s as u64, block: b }).collect::<Vec<_>>());
            }
            for hour in HOURS {
                r.look.set_time_of_day(hour);
                solid(false);
                for _ in 0..SETTLE {
                    frame(&ctx, &r, &views[0]); // (a new hour and new bodies settle first)
                }
                for (c, cam) in views.iter().enumerate() {
                    // some passes take turns over two or three pictures, and a few vary by a last bit: each
                    // picture with it must be one of those drawn without it, to the byte
                    solid(false);
                    let mut plain: Vec<Vec<u8>> = (0..PICTURES[0]).map(|_| frame(&ctx, &r, cam)).collect();
                    solid(true);
                    let mut open: Vec<Vec<u8>> = (0..PICTURES[1]).map(|_| frame(&ctx, &r, cam)).collect();
                    solid(false);
                    for _ in 0..4 {
                        open.retain(|f| !plain.contains(f));
                        if open.is_empty() {
                            break;
                        }
                        plain.extend((0..PICTURES[0]).map(|_| frame(&ctx, &r, cam))); // (a rarer one: look longer)
                    }
                    open.retain(|f| !plain.contains(f));
                    // a hole shows what is behind it: no pixel is left without its alpha
                    let empty = plain[0].chunks(8).filter(|p| p[6..8] == [0, 0]).count();
                    let d = open.first().map(|f| plain.iter().map(|p| differing(f, p)).min_by_key(|d| d.0).unwrap());
                    eprintln!("agent solid: shot {s}, {hour} h, view {c}: {} of {} pictures are not drawn without it, nearest {d:?}; {empty} empty pixels", open.len(), PICTURES[1]);
                    shots += 1;
                    // (at night the light varies by a last bit or two now and then, with it or without)
                    if let Some(d) = d.filter(|d| hour < 20.0 || d.1 > 2) {
                        changed.push((s, hour, c, d.0, d.1));
                    }
                    if empty > 0 {
                        holes.push((s, hour, c, empty));
                    }
                }
            }
        }
        eprintln!("agent solid (dents {dents}): {} bodies in {shots} views, {} changed, {} with black holes", models.len(), changed.len(), holes.len());
        (changed, holes)
    });
    eo_render::lab::set_toggles(None);
    eo_render::lab::keep_builders(false);
    eo_render::agents::set_npc_fade(fade);
    assert!(changed.is_empty(), "the solid part's depth first changes no byte (shot, hour, view, pixels, f16 steps): {changed:?}");
    assert!(holes.is_empty(), "a hole shows what is behind it (shot, hour, view, black pixels): {holes:?}");
}
