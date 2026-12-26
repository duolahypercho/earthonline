//! Moving things on the GPU (agents.rs): the GPU cull draws exactly the
//! agents in the frustum, applies the JS tier caps nearest first, a car casts
//! a sun shadow through the agent caster path (gone with the agents off), and
//! a skinned person and a car put pixels on screen. Needs a GPU and the
//! game's vehicles. The skinned draw checks supply their own small 55-joint mesh.

mod metahuman_shadow;

use eo_agents::library::Library;
use eo_agents::{GpuAgent, CLIP_IDLE};
use eo_render::camera::Camera;
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3};

const W: u32 = 320;
const H: u32 = 180;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn library() -> Library {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    Library::load(&paths.repo_root, Some(&eo_assets::default_cache_dir())).expect("agent library")
}

// A flat mesh for cull, pose and shadow tests. It exercises the imported
// material and joint layout without requiring an optional actor pack.
pub(super) fn add_skinned_fixture(lib: &mut Library) {
    use eo_agents::{AgentMaterial, AgentVertex, GpuMesh, GpuModel, M_ROLE_CLOTH};
    let res = lib.meta.atlas_res.max(4);
    lib.meta.atlas_res = res;
    let mut atlas = eo_agents::people::Atlas { res, ..Default::default() };
    atlas.maps = [[200, 160, 140, 255], [128, 128, 255, 255], [255, 180, 0, 255]]
        .map(|pixel| pixel.repeat((res * res) as usize));
    let layer = lib.atlases.len() as i32;
    lib.atlases.push(atlas);
    let material = lib.materials.len() as u32;
    lib.materials.push(AgentMaterial {
        flags: eo_agents::M_ATLAS | (M_ROLE_CLOTH << eo_agents::M_PERSON_ROLE_SHIFT),
        layer, base: [1.; 4], params: [0.01, 0., 1., 0.], ..Default::default()
    });
    let base_vertex = lib.vertices.len() as i32;
    let first_index = lib.indices.len() as u32;
    for (i, pos) in [[-0.4, 0., 0.], [0.4, 0., 0.], [0., 1.8, 0.], [0., 0.6, 0.]].into_iter().enumerate() {
        let mut vertex = AgentVertex {
            pos, uv: [41000, 11000], normal: [0, 0, 127, 0], weights: [255, 0, 0, 0],
            tag: eo_agents::tag_with_role(material, 0, M_ROLE_CLOTH), ..Default::default()
        };
        vertex.joints[0] = if i == 2 { 1 } else { 0 };
        lib.vertices.push(vertex);
    }
    lib.indices.extend([0, 1, 3, 1, 2, 3, 2, 0, 3, 0, 1, 2]);
    lib.meta.clip_frames = [2; 4];
    lib.meta.clip_base = [0; 4];
    let skeleton = lib.bones.len() as u32 / 3;
    for frame in 0..2 {
        for joint in 0..55 {
            let shift = if frame == 1 && joint == 1 { 0.1 } else { 0. };
            lib.bones.extend([[1., 0., 0., shift], [0., 1., 0., 0.], [0., 0., 1., 0.]]);
        }
    }
    let first_mesh = lib.meshes.len() as u32;
    let near = GpuMesh { base_vertex, first_index: first_index + 9, index_count: 3, pad: [skeleton, 55, 0], ..Default::default() };
    lib.meshes.extend([GpuMesh { first_index, index_count: 9, ..near }, near, near, near]);
    let model = lib.models.len() as u32;
    lib.models.push(GpuModel {
        class: eo_agents::CLASS_PERSON, meshes: [first_mesh, first_mesh + 1, first_mesh + 2, first_mesh + 3],
        skeleton, joints: 55, center: [0., 0.9, 0.], radius: 1.2, ..Default::default()
    });
    lib.meta.people_models.push(model);
    lib.meta.model_names.push("skinned-fixture".into());
}

fn mixed_library() -> Library {
    let mut lib = library();
    add_skinned_fixture(&mut lib);
    lib
}

fn slab(verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let (min, max) = (Vec3::new(-200.0, -1.0, -200.0), Vec3::new(200.0, 0.0, 200.0));
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(ObjectKind::Terrain, min.to_array(), max.to_array(), first, 36, base));
}

fn renderer(ctx: &GpuContext, lib: &Library) -> Renderer {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    slab(&mut v, &mut i, &mut o);
    let r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    r.attach_agents(ctx, lib).unwrap();
    r
}

fn car(lib: &Library, name: &str, pos: Vec3, heading: f32) -> GpuAgent {
    GpuAgent { pos: pos.to_array(), model: lib.model(name).unwrap(), rot: Quat::from_rotation_y(heading).to_array(), color: 0xff2b33a8, scale: 1.0, ..Default::default() }
}

fn person(lib: &Library, pos: Vec3, speed: f32) -> GpuAgent {
    let model = lib.meta.people_models[0];
    GpuAgent { pos: pos.to_array(), model, rot: Quat::IDENTITY.to_array(), color: 0xffffffff, speed, anim: 0.3, scale: 1.0, clip: CLIP_IDLE, clip_phase: 0.2, ..Default::default() }
}

/// Render frames and read back the HDR target's luminance.
fn render(ctx: &GpuContext, r: &Renderer, cam: &Camera, frames: usize) -> Vec<f32> {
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
    let f16 = |h: u16| -> f32 {
        let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
        let e = ((h >> 10) & 31) as i32;
        let m = (h & 1023) as f32;
        s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
    };
    let mut lum = vec![];
    for y in 0..H as usize {
        for x in 0..W as usize {
            let o = y * row as usize + x * 8;
            let c = |k: usize| f16(u16::from_le_bytes([raw[o + 2 * k], raw[o + 2 * k + 1]]));
            lum.push(0.2126 * c(0) + 0.7152 * c(1) + 0.0722 * c(2));
        }
    }
    lum
}

fn project(cam: &Camera, p: Vec3) -> (u32, u32) {
    let c = cam.view_proj() * p.extend(1.0);
    (((c.x / c.w * 0.5 + 0.5) * W as f32) as u32, ((0.5 - c.y / c.w * 0.5) * H as f32) as u32)
}

#[test]
fn worktree_previews_keep_pixels_private_and_reject_invalid_replacements() {
    use eo_render::reload::{Compiler, ModelInput, Output};
    use std::sync::Arc;
    let ctx = ctx();
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let lib = library();
    let r = renderer(&ctx, &lib);
    r.agents.get().unwrap().upload(&ctx.queue, &[car(&lib, "sedan", Vec3::new(2., 0., -8.), 0.)]);
    let paths = eo_data::DataPaths::discover().unwrap();
    let lens = eo_data::CaStandards::load(&paths).unwrap().metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let props = eo_render::props_lib::PropLibrary::cook(&paths.repo_root, &eo_props::JsProps::load().unwrap(), lens).unwrap();
    r.attach_props(&ctx, &props).unwrap();
    let tree = eo_render::props::GpuPropInstance { pos: [-3.,0.,-12.], yaw: 0., scale: [4.;3],
        model: eo_props::Model::Tree as u32, variant: 0, lamp: 0, slope: 0., pad: 0 };
    r.write(&ctx.queue, eo_render::upload::Target::PropInstances, 0, bytemuck::bytes_of(&tree));
    r.props.get().unwrap().set_high_water(1);
    let mut compiler = Compiler::new(&r).unwrap();
    let mut make = |color: &str| {
        let (bindings_and_vertex, _) = eo_render::wgsl!("../src/look_post.wgsl").split_once("@fragment").unwrap();
        let shader = format!("{bindings_and_vertex}\n@fragment fn post_fs()->@location(0) vec4f {{return {color};}}");
        compiler.build([("look_post.wgsl".into(), shader)].into(), &[])
    };
    let red = make("vec4f(1.,0.,0.,1.)").unwrap();
    let blue = make("vec4f(0.,0.,1.,1.)").unwrap();
    assert!(make("not_a_valid_value").is_err());
    let card = ModelInput { glb: None, maps: Default::default(), position: [0., 1.7, -3.], scale: 1., yaw: 0. };
    let model = compiler.build(Default::default(), std::slice::from_ref(&card)).unwrap();
    let post = eo_render::wgsl!("../src/look_post.wgsl");
    let combined = compiler.build([("look_post.wgsl".into(), post.into())].into(), std::slice::from_ref(&card)).unwrap();
    assert_eq!(combined.rebuilt, ["post"]);
    let reused = compiler.build([("look_post.wgsl".into(), post.into())].into(), &[card]).unwrap();
    assert!(reused.rebuilt.is_empty());
    let sky = eo_render::wgsl!("../src/look_sky.wgsl").replace("return sky_color(in.ndc);", "return vec4f(0., 2., 0., 1.);");
    let common = format!("{}\n// shared edit", eo_render::wgsl!("../src/look_common.wgsl"));
    let lit = compiler.build([("look_common.wgsl".into(), common), ("look_sky.wgsl".into(), sky)].into(), &[]).unwrap();
    let d = &ctx.device;
    let size = wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 };
    let target = || d.create_texture(&wgpu::TextureDescriptor {
        label: None, size, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    }).create_view(&Default::default());
    let main = target();
    let scratch = Arc::default();
    let outputs = [red, blue, model, lit].map(|v| Output { version: Arc::new(v), view: target(), scratch: Arc::clone(&scratch), measurement: None });
    let t = Targets::new(d, W, H, fmt, 1);
    let cam = Camera::new(Vec3::new(0., 1.7, 0.), 0., 0., W as f32 / H as f32);
    r.update(&ctx.queue, &cam);
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = d.create_command_encoder(&Default::default());
    r.encode_with_previews(&mut enc, &main, None, &t.depth, None, None, &outputs);
    let read = |enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView| {
        let b = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (W*H*4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        enc.copy_texture_to_buffer(view.texture().as_image_copy(), wgpu::TexelCopyBufferInfo {
            buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W*4), rows_per_image: Some(H) },
        }, size);
        b
    };
    let buffers = [&main, &outputs[0].view, &outputs[1].view, &outputs[2].view, &outputs[3].view].map(|v| read(&mut enc, v));
    ctx.queue.submit([enc.finish()]);
    assert_eq!(pollster::block_on(scope.pop()).map(|e|e.to_string()), None);
    let [game, a, b, c, sky] = buffers.map(|buf| read_mapped(&ctx, &buf).unwrap());
    assert!(a.chunks_exact(4).all(|p|p == [255,0,0,255]));
    assert!(b.chunks_exact(4).all(|p|p == [0,0,255,255]));
    assert!(game != a && game != b);
    let mid = (W*(H/2)+W/2) as usize*4;
    assert_ne!(&game[mid..mid+3], &c[mid..mid+3]);
    let green = |image: &[u8]| image.chunks_exact(4).take((W*H/4) as usize)
        .filter(|p| p[1] > p[0].saturating_add(50) && p[1] > p[2].saturating_add(50)).count();
    assert!(green(&sky) > green(&game) + (W*H/8) as usize, "the live dome changes only the preview");
    if ctx.timestamps {
        use eo_render::reload::{Measurement, Work};
        let (tx, rx) = std::sync::mpsc::channel();
        let isolated = Work::Models { indices: vec![0], baseline: None, copies: 10 };
        let mut trials = Vec::new();
        for (i, work, reverse) in [(2, isolated.clone(), false), (2, isolated, true),
                                    (0, Work::Shader, false), (3, Work::Shader, true)] {
            trials.push(Output {
                version: outputs[i].version.clone(), view: target(), scratch: scratch.clone(),
                measurement: Some(Measurement::new(work, reverse, tx.clone())),
            });
        }
        let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode_with_previews(&mut enc, &main, None, &t.depth, None, None, &trials);
        ctx.queue.submit([enc.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mut readback = d.create_command_encoder(&Default::default());
        scratch.resolve_completed(&mut readback);
        ctx.queue.submit([readback.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(pollster::block_on(scope.pop()).map(|e|e.to_string()), None);
        let samples = rx.try_iter().collect::<anyhow::Result<Vec<_>>>().unwrap();
        assert_eq!(samples.len(), 4);
        assert_eq!(samples.iter().filter(|s| s.candidate_visible==Some(true) && s.base_visible==Some(false)).count(), 2);
        assert_eq!(samples.iter().filter(|s| s.candidate_visible.is_none()).count(), 2);
        assert!(samples.iter().all(|s| s.base_ms>0. && s.candidate_ms>0.));
    }
}

#[test]
fn agent_colour_pipeline_draws_a_sedan_on_the_ground() {
    let ctx = ctx();
    let mut lib = library();
    // Real play installs the trains even when no train is in the camera.
    // Their presence changes shader specialization for every vehicle.
    let paths = eo_data::DataPaths::discover().expect("repo data");
    eo_agents::rail::install(&mut lib, &paths.repo_root, Some(&eo_assets::default_cache_dir()), false).unwrap();
    let r = renderer(&ctx, &lib);
    let a = r.agents.get().unwrap();
    let cam = Camera::new(Vec3::new(0., 1.7, 0.), 0., -0.10, W as f32 / H as f32);
    r.look.set_time_of_day(12.);
    let off = render(&ctx, &r, &cam, 3);
    a.upload(&ctx.queue, &[car(&lib, "sedan", Vec3::new(0., 0., -7.), 0.0)]);
    let on = render(&ctx, &r, &cam, 3);
    let stats = a.stats_readback(&ctx).unwrap();
    assert_eq!(stats[0], 1);
    let changed = on.iter().zip(off.iter()).filter(|(a, b)| (*a - *b).abs() > 0.005).count();
    assert!(changed > 100, "sedan absent from rendered colour target ({changed} changed pixels)");
}

#[test]
fn fitted_closeup_crowd_respects_the_lens_and_keeps_its_caster() {
    use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
    use eo_render::people_hero::{HeroPeopleFeatures, with_hero_features};
    let ctx = ctx();
    let mut lib = Library::default();
    add_skinned_fixture(&mut lib);
    let mut crowd = eo_agents::library::metahuman::Installed::default();
    crowd.models.push(0);
    lib.meta.metahuman_crowd = Some(crowd);
    let shaders = ShaderFeatures { npc_hero: true, ..ShaderFeatures::of(&LookOptions::default(), false, false, false) };
    with_shader_features(shaders, || {
        for enabled in [false, true] {
            let features = HeroPeopleFeatures {
                live_pose: true, people_portrait: enabled, ..HeroPeopleFeatures::NONE
            };
            with_hero_features(features, || {
                let r = renderer(&ctx, &lib);
                r.look.set_time_of_day(12.0);
                let agents = r.agents.get().unwrap();
                let mut cam = Camera::new(Vec3::Y * 1.6, 0., 0., W as f32 / H as f32);
                let mut draw = |fov, z: f32, flags, scale| {
                    cam.fov_y_deg = fov;
                    let a = GpuAgent {
                        flags, scale, pos: [0., 0., -z], rot: Quat::IDENTITY.to_array(),
                        color: 0xffffffff, clip: CLIP_IDLE, ..Default::default()
                    };
                    agents.upload(&ctx.queue, &[a]);
                    let image = render(&ctx, &r, &cam, 1);
                    let cmds = agents.commands_readback(&ctx).unwrap();
                    assert_eq!(cmds[0][1] + cmds[1][1], 1);
                    (cmds[1][1], image, cmds)
                };
                let (near, image, cmds) = draw(50., 1.1, 0, 1.);
                assert_eq!(near, u32::from(enabled));
                let n = agents.mesh_count as usize;
                let c0 = &cmds[2 * n..3 * n];
                assert_eq!((c0[0][1], c0[1][1], c0[2][1]), (0, 0, 1));
                assert_eq!(draw(50., 0.9, 0, 1.).0, 0);
                assert_eq!(draw(17., 1.1, 0, 1.).0, 0);
                assert_eq!(draw(50., 1.1, 0, 1.25).0, 0);
                assert_eq!(draw(50., 1.1, eo_agents::AGENT_PLAYER, 1.).0, 0);
                agents.upload(&ctx.queue, &[]);
                cam.fov_y_deg = 50.;
                let empty = render(&ctx, &r, &cam, 1);
                assert!(image.iter().zip(&empty).any(|(a, b)| (a - b).abs() > 0.01));
            });
        }
    });
}

#[test]
fn gpu_cull_draws_the_frustum_and_caps_the_near_tier() {
    let ctx = ctx();
    let lib = mixed_library();
    let r = renderer(&ctx, &lib);
    let a = r.agents.get().unwrap();
    // Camera at the origin looking north (-z).
    let cam = Camera::new(Vec3::new(0.0, 1.7, 0.0), 0.0, 0.0, W as f32 / H as f32);
    let mut list = vec![];
    // Six sedans 8-18 m ahead (inside the 22 m LOD0 radius), one behind the camera.
    for k in 0..6 {
        list.push(car(&lib, "sedan", Vec3::new(-6.0 + k as f32 * 2.5, 0.0, -8.0 - k as f32 * 2.0), 0.0));
    }
    list.push(car(&lib, "sedan", Vec3::new(0.0, 0.0, 30.0), 0.0));
    // Three people ahead, one far to the side out of view.
    for k in 0..3 {
        list.push(person(&lib, Vec3::new(k as f32, 0.0, -5.0), 1.2));
    }
    list.push(person(&lib, Vec3::new(400.0, 0.0, 0.0), 0.0));
    a.upload(&ctx.queue, &list);
    render(&ctx, &r, &cam, 1);
    let stats = a.stats_readback(&ctx).unwrap();
    assert_eq!(stats[8] + stats[9], list.len() as u32, "every agent submitted");
    assert_eq!(stats[0], 9, "camera draws the 6 cars and 3 people in view, not the one behind nor the one aside");
    let cmds = a.commands_readback(&ctx).unwrap();
    let m = lib.models[lib.model("sedan").unwrap() as usize];
    let lod = |k: usize| cmds[m.meshes[k] as usize][1];
    // `HERO_OVERLAY.nearMax` 2: the two nearest at LOD0, the rest demoted to LOD1.
    assert_eq!(lod(0), 2, "LOD0 capped at 2: {:?}", (0..4).map(lod).collect::<Vec<_>>());
    assert_eq!(lod(1), 4);
    // The person tiers: 5 m is the hero tier (within 6 m).
    let p = lib.models[lib.meta.people_models[0] as usize];
    assert_eq!(cmds[p.meshes[0] as usize][1], 3);
    // Shadow casters: cascade 0 casts a car at LOD1 or coarser; the car behind the camera casts too.
    let n = a.mesh_count as usize;
    let cascade0: u32 = (0..n).map(|k| cmds[2 * n + k][1]).sum();
    assert!(cascade0 >= 9, "cascade 0 casters {cascade0}");
    assert_eq!(cmds[2 * n + m.meshes[0] as usize][1], 0, "no LOD0 caster");
}

/// `--car-detail 1`: the library's far slot is each body's own simplified
/// body (in the same mesh slots, so the people's mesh budget is as before),
/// a car 300 m out draws it, and the six near sedans all keep LOD0 (cap 6)
/// where level 0 keeps two.
#[test]
fn car_detail_draws_a_far_body_and_keeps_more_near_cars_whole() {
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let people = eo_agents::library::PeopleSource::Off;
    let opts = eo_agents::library::CookOptions { far_body: true, ..Default::default() };
    let lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &people, opts).expect("agent library with far bodies");
    let boxed = library();
    assert_eq!(lib.meshes.len(), boxed.meshes.len(), "the far bodies take the boxes' mesh slots");
    let (m, mb) = (lib.models[lib.model("sedan").unwrap() as usize], boxed.models[boxed.model("sedan").unwrap() as usize]);
    let (far, bx, lod2) = (lib.triangles(m.meshes[3]), boxed.triangles(mb.meshes[3]), lib.triangles(m.meshes[2]));
    assert!(far > 10 * bx && far < lod2, "far body {far} triangles: more than the box's {bx}, fewer than LOD 2's {lod2}");
    // Six sedans 8-18 m ahead and one 300 m out, the camera looking north.
    let cam = Camera::new(Vec3::new(0.0, 1.7, 0.0), 0.0, 0.0, W as f32 / H as f32);
    let mut list: Vec<GpuAgent> = (0..6).map(|k| car(&lib, "sedan", Vec3::new(-6.0 + k as f32 * 2.5, 0.0, -8.0 - k as f32 * 2.0), 0.0)).collect();
    list.push(car(&lib, "sedan", Vec3::new(0.0, 0.0, -300.0), 0.0));
    let lods = |level: u8, lib: &Library| {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.attach_agents_with(&ctx, lib, level).unwrap();
        let a = r.agents.get().unwrap();
        a.upload(&ctx.queue, &list);
        render(&ctx, &r, &cam, 1);
        let cmds = a.commands_readback(&ctx).unwrap();
        let m = lib.models[lib.model("sedan").unwrap() as usize];
        (0..4).map(|k| cmds[m.meshes[k] as usize][1]).collect::<Vec<_>>()
    };
    assert_eq!(lods(0, &boxed), vec![2, 4, 0, 1], "level 0: two at LOD0, four at LOD1, the far car in the far slot");
    assert_eq!(lods(1, &lib), vec![6, 0, 0, 1], "level 1: all six at LOD0, the far car in the far slot");
}

#[test]
fn a_car_casts_a_sun_shadow_and_people_draw() {
    let ctx = ctx();
    let lib = mixed_library();
    let r = renderer(&ctx, &lib);
    r.look.set_time_of_day(12.0);
    let a = r.agents.get().unwrap();
    let f = r.look.frame();
    let sun = Vec3::new(f.key_dir[0] as f32, f.key_dir[1] as f32, f.key_dir[2] as f32);
    let away = -Vec3::new(sun.x, 0.0, sun.z).normalize();
    // Looking down from the shadow side (so the bus does not hide its own shadow).
    let look = -away;
    let cam = Camera::new(away * 25.0 + Vec3::Y * 40.0, look.x.atan2(-look.z), -1.0, W as f32 / H as f32);
    // A bus (12.5 m, 3 m tall) across the sun direction at the origin.
    a.upload(&ctx.queue, &[car(&lib, "cityBus", Vec3::ZERO, away.x.atan2(away.z) + std::f32::consts::FRAC_PI_2)]);
    let on = render(&ctx, &r, &cam, 6);
    let cmds = a.commands_readback(&ctx).unwrap();
    let n = a.mesh_count as usize;
    let per_list: Vec<u32> = (0..5).map(|l| (0..n).map(|k| cmds[l * n + k][1]).sum()).collect();
    assert_eq!(per_list[0], 1, "the bus is drawn by the camera: lists {per_list:?}");
    assert!(per_list[2] + per_list[3] + per_list[4] >= 1, "the bus casts into a cascade: lists {per_list:?} mask {}", r.look.encoded_shadow_mask());
    a.set_enabled(false);
    let off = render(&ctx, &r, &cam, 6);
    a.set_enabled(true);
    let at = |lum: &[f32], p: Vec3| {
        let (x, y) = project(&cam, p);
        lum[(y.min(H - 1) * W + x.min(W - 1)) as usize]
    };
    // 2.4 m from the bus's centre line on its far side from the sun: inside the
    // shadow of a 3 m body under a ~55 degree noon sun, in front of it as the camera sees it.
    let horizontal = (1.0 - sun.y * sun.y).sqrt().max(1e-3);
    let reach = 1.25 + 3.0 * horizontal / sun.y.max(0.1);
    assert!(reach > 2.6, "shadow reach {reach}");
    let shadow_pt = away * 2.4;
    assert!(at(&on, shadow_pt) < 0.6 * at(&off, shadow_pt), "shadow {} vs no agents {}", at(&on, shadow_pt), at(&off, shadow_pt));
    let lit_pt = -away * 9.0;
    assert!((at(&on, lit_pt) - at(&off, lit_pt)).abs() < 0.05 * at(&off, lit_pt).max(1e-3), "sunward ground unchanged");
    // The bus itself is drawn: pixels on its roof differ from the bare ground.
    assert!((at(&on, Vec3::new(0.0, 3.0, 0.0)) - at(&off, Vec3::new(0.0, 3.0, 0.0))).abs() > 1e-3);
    // A skinned person, walking, 4 m in front of a camera at eye height.
    let cam2 = Camera::new(Vec3::new(0.0, 1.6, 4.0), 0.0, -0.05, W as f32 / H as f32);
    a.upload(&ctx.queue, &[person(&lib, Vec3::ZERO, 1.3)]);
    let with = render(&ctx, &r, &cam2, 3);
    a.upload(&ctx.queue, &[]);
    let without = render(&ctx, &r, &cam2, 3);
    let changed = with.iter().zip(&without).filter(|(p, q)| (*p - *q).abs() > 1e-3).count();
    // 1.75 m at 4 m fills ~40 % of 180 px in height; a body is ~15-25 px wide.
    assert!(changed > 600, "person changed {changed} pixels");
}

/// With the camera's view culled late (against the occlusion pyramid,
/// `cull_camera`) and no sun cascade refreshed (the sun at the horizon: no
/// shadows), the camera still draws every car and person in view, as at noon:
/// the tier cutoffs its `assign` reads are made on every frame. (They were
/// made only on a frame with a cascade to refresh, so at sunrise and sunset no
/// agent but the player was drawn.)
#[test]
fn the_camera_draws_agents_on_a_frame_with_no_cascade() {
    let ctx = ctx();
    let lib = mixed_library();
    let r = renderer(&ctx, &lib);
    assert!(r.occlusion_on(), "the late camera cull needs the occlusion pass (the compacted lists)");
    let a = r.agents.get().unwrap();
    let cam = Camera::new(Vec3::new(0.0, 1.7, 0.0), 0.0, 0.0, W as f32 / H as f32);
    // Three sedans 12 m ahead and three people 5 m ahead, all in view.
    let mut list: Vec<GpuAgent> = (0..3).map(|k| car(&lib, "sedan", Vec3::new(-5.0 + k as f32 * 5.0, 0.0, -12.0), 0.0)).collect();
    list.extend((0..3).map(|k| person(&lib, Vec3::new(k as f32 - 1.0, 0.0, -5.0), 1.2)));
    a.upload(&ctx.queue, &list);
    let drawn = |hour: f64| {
        r.look.set_time_of_day(hour);
        render(&ctx, &r, &cam, 3);
        (r.look.encoded_shadow_mask(), a.stats_readback(&ctx).unwrap()[0])
    };
    let (mask, noon) = drawn(12.0);
    assert_ne!(mask, 0, "at noon a cascade is refreshed on every frame");
    assert_eq!(noon, 6, "at noon the camera draws the 3 cars and 3 people");
    // 07:00 on the game's 22 September: the sun 0.1 degrees under the horizon.
    let (mask, dawn) = drawn(7.0);
    assert_eq!(mask, 0, "with the sun under the horizon no cascade is refreshed");
    assert_eq!(dawn, 6, "at sunrise the camera draws the same 3 cars and 3 people");
}

/// A car in a tunnel's bore (eo_agents `AGENT_IN_BORE`, `--tunnels`) is lit by
/// the bore (structures.wgsl `sx_bore_light_at`), not by the sun and sky: at
/// noon its roof reads at the bore's interior level, far under the same car
/// in the open; the ground beside it is unchanged.
#[test]
fn a_car_in_a_bore_is_lit_by_the_bore_not_the_sun() {
    let ctx = ctx();
    let lib = library();
    let mut r = renderer(&ctx, &lib);
    r.look.set_time_of_day(12.0);
    // the sky's stages on (the clustered lights, the bore's interior level), as the app runs.
    r.look.set_options(&ctx.device, eo_render::look::LookOptions::default());
    // the bores' lamps lit (as a run with `--tunnels` draws them), the eye outside a bore.
    r.look.sky.set_bore(None, true);
    let a = r.agents.get().unwrap();
    // before the bores' pipelines exist a bore agent is drawn as any other (the bit taken off at upload).
    let open = car(&lib, "sedan", Vec3::ZERO, 0.3);
    let cam = Camera::new(Vec3::new(0.0, 9.0, 9.0), 0.0, -0.75, W as f32 / H as f32);
    a.upload(&ctx.queue, &[open]);
    let _ = render(&ctx, &r, &cam, 12); // the exposure and the histories settled
    let plain = render(&ctx, &r, &cam, 4);
    a.upload(&ctx.queue, &[GpuAgent { flags: eo_agents::bore_flags(200.0), ..open }]);
    assert!(!a.bores_drawn());
    let unmarked = render(&ctx, &r, &cam, 4);
    let total = |l: &[f32]| l.iter().map(|v| *v as f64).sum::<f64>();
    assert!((total(&unmarked) - total(&plain)).abs() <= 0.002 * total(&plain), "without the bores' pipelines a bore agent draws as before: {} vs {}", total(&unmarked), total(&plain));
    a.enable_bores();
    let deep = GpuAgent { flags: eo_agents::bore_flags(200.0), ..open };
    let near_portal = GpuAgent { flags: eo_agents::bore_flags(4.0), ..open };
    a.upload(&ctx.queue, &[open]);
    let lit = render(&ctx, &r, &cam, 4);
    a.upload(&ctx.queue, &[deep]);
    assert!(a.bores_drawn(), "a bore agent in the list draws the bores' pipelines");
    let bore = render(&ctx, &r, &cam, 4);
    a.upload(&ctx.queue, &[near_portal]);
    let mouth = render(&ctx, &r, &cam, 4);
    a.upload(&ctx.queue, &[]);
    let none = render(&ctx, &r, &cam, 4);
    assert!(!a.bores_drawn(), "no bore agent: the bores' pipelines draw nothing");
    // the car's pixels: those it changes against the bare slab, within its outline's box on screen.
    let (cx, cy) = project(&cam, Vec3::new(0.0, 0.8, 0.0));
    let (ex, _) = project(&cam, Vec3::new(2.5, 0.8, 0.0));
    let half = (ex as i32 - cx as i32).unsigned_abs().max(8);
    let inside = |i: usize| ((i as u32 % W) as i32 - cx as i32).unsigned_abs() <= half && ((i as u32 / W) as i32 - cy as i32).unsigned_abs() <= half;
    let body: Vec<usize> = (0..lit.len()).filter(|&i| inside(i) && (lit[i] - none[i]).abs() > 0.05 * none[i].max(1e-3)).collect();
    let at = |l: &[f32], p: Vec3| {
        let (x, y) = project(&cam, p);
        l[(y.min(H - 1) * W + x.min(W - 1)) as usize]
    };
    println!("roof: open {:.4}, bore {:.4}, mouth {:.4}, none {:.4}; ground: {:.4} {:.4} {:.4}", at(&lit, Vec3::new(0.0, 1.45, 0.0)), at(&bore, Vec3::new(0.0, 1.45, 0.0)), at(&mouth, Vec3::new(0.0, 1.45, 0.0)), at(&none, Vec3::new(0.0, 1.45, 0.0)), at(&lit, Vec3::new(5.0, 0.0, -3.0)), at(&bore, Vec3::new(5.0, 0.0, -3.0)), at(&none, Vec3::new(5.0, 0.0, -3.0)));
    assert!(body.len() > 400, "the car covers {} pixels", body.len());
    let mean = |l: &[f32]| body.iter().map(|&i| l[i] as f64).sum::<f64>() / body.len() as f64;
    let (m_lit, m_bore, m_mouth) = (mean(&lit), mean(&bore), mean(&mouth));
    println!("car mean luminance: in the open {m_lit:.4}, 200 m into a bore {m_bore:.4}, 4 m in from a portal {m_mouth:.4} ({} px)", body.len());
    assert!(m_bore < 0.2 * m_lit, "the car in the bore is not sunlit: {m_bore} vs {m_lit}");
    assert!(m_bore > 1e-5, "the bore's own light reaches the car: {m_bore}");
    assert!(m_mouth > m_bore, "the portal's daylight and the threshold zone near the mouth: {m_mouth} vs {m_bore}");
    // the slab away from the car: the same whatever the car's flag.
    let (x, y) = project(&cam, Vec3::new(5.0, 0.0, -3.0));
    let k = (y.min(H - 1) * W + x.min(W - 1)) as usize;
    assert!((lit[k] - bore[k]).abs() <= 0.02 * lit[k].max(1e-3), "the ground beside: {} vs {}", lit[k], bore[k]);
}

/// `--car-materials`: with every shader feature compiled in (the tests'
/// default, so the agents' pipelines carry the cars' own shading and Apple's
/// compiler takes them), a library cooked with the roles draws the frame of
/// the plain library while the level is 0, and with the level on the car's
/// pixels change and nothing else does.
#[test]
fn car_materials_change_the_car_alone_and_nothing_while_off() {
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let people = eo_agents::library::PeopleSource::Off;
    let cook = |car_materials| Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &people, eo_agents::library::CookOptions { car_materials, ..Default::default() }).expect("agent library");
    let (plain, roles) = (cook(false), cook(true));
    // A sedan side-on 7 m north of the camera, and the camera looking at it.
    let cam = Camera::new(Vec3::new(0.0, 1.5, 0.0), 0.0, -0.08, W as f32 / H as f32);
    let shot = |lib: &Library, level: u8| {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let options = eo_render::look::LookOptions { car_materials: level, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        r.attach_agents(&ctx, lib).unwrap();
        let a = r.agents.get().unwrap();
        a.upload(&ctx.queue, &[car(lib, "sedan", Vec3::new(0.0, 0.0, -7.0), std::f32::consts::FRAC_PI_2)]);
        render(&ctx, &r, &cam, 2)
    };
    let (base, off, on) = (shot(&plain, 0), shot(&roles, 0), shot(&roles, 1));
    let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| (*x - *y).abs() > 1e-3 * (1.0 + x.abs())).count();
    assert_eq!(differ(&base, &off), 0, "level 0: the roles and the plates' coordinates draw nothing");
    let changed = differ(&base, &on);
    assert!(changed > 200, "level 1 changes the car ({changed} pixels)");
    // Only pixels round the car: the slab's far corners are untouched.
    let corner = |img: &[f32]| (0..20).flat_map(|y| (0..20).map(move |x| y * W as usize + x)).chain((0..20).flat_map(|y| (0..20).map(move |x| (H as usize - 1 - y) * W as usize + W as usize - 1 - x))).map(|k| img[k]).collect::<Vec<_>>();
    assert_eq!(differ(&corner(&base), &corner(&on)), 0, "nothing but the car changes");
}

/// Compare raw scene radiance from the same frame, before exposure feedback.
/// Exercise both steered and fixed wheels on a stock car with no private assets.
#[test]
fn wheel_finish_changes_both_axles_and_only_the_wheel_areas() {
    use eo_agents::library::{CookOptions, PeopleSource};
    let ctx = ctx();
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let lib = Library::load_opts(&root, None, &PeopleSource::Off, CookOptions {
        car_materials: true, fleet_v4: true, vehicle_materials: Some(Default::default()), ..Default::default()
    }).unwrap();
    let origin = Vec3::new(0., 0., -5.5);
    let heading = std::f32::consts::FRAC_PI_2;
    let mut sedan = car(&lib, "sedan", origin, heading);
    sedan.steer = 0.22;
    sedan.anim = 0.7;
    let cam = Camera::new(Vec3::new(0., 0.85, 0.), 0., -0.04, W as f32 / H as f32);
    let shot = |wheel_finish, rotor_pbr, caliper_pbr| {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, eo_render::look::LookOptions { car_materials: 1, wheel_finish, rotor_pbr, caliper_pbr, ..r.look.options });
        r.attach_agents(&ctx, &lib).unwrap();
        r.agents.get().unwrap().upload(&ctx.queue, &[sedan]);
        render(&ctx, &r, &cam, 1)
    };
    let off = shot(false, false, false);
    let on = shot(true, false, false);
    let rotors = shot(true, true, false);
    let painted = shot(true, true, true);
    let model = lib.models[sedan.model as usize];
    let footprints = model.wheel.map(|[x,y,z,_]| {
        let p = origin + Quat::from_rotation_y(heading) * Vec3::new(x,y,z);
        let (cx,cy) = project(&cam, p);
        let (_,top) = project(&cam, p + Vec3::Y * model.wheel_radius);
        (cx, cy, (cy.abs_diff(top) as f32 * 1.20 + 2.) as u32)
    });
    let mut changed = [0usize; 2];
    for (i, (&x, &y)) in off.iter().zip(&on).enumerate() {
        assert!(x.is_finite() && y.is_finite());
        if (x-y).abs() <= 0.001 * (1. + x.abs()) { continue; }
        let (col, row) = (i as u32 % W, i as u32 / W);
        let hit = footprints.iter().position(|&(cx, cy, radius)|
            col.abs_diff(cx).pow(2) + row.abs_diff(cy).pow(2) <= radius.pow(2));
        let wheel = hit.unwrap_or_else(|| panic!("unrelated pixel changed at {col},{row} for {footprints:?}"));
        changed[wheel / 2] += 1;
    }
    assert!(changed.iter().all(|&n| n > 10), "wheel pixel counts {changed:?}");
    for (label, before, after) in [("rotor", &on, &rotors), ("caliper", &rotors, &painted)] {
        let mut pixels = [0usize; 2];
        for (i, (&x, &y)) in before.iter().zip(after).enumerate() {
            assert!(y.is_finite());
            if (x-y).abs() <= 0.001 * (1. + x.abs()) { continue; }
            let (col, row) = (i as u32 % W, i as u32 / W);
            let wheel = footprints.iter().position(|&(cx,cy,r)|
                col.abs_diff(cx).pow(2) + row.abs_diff(cy).pow(2) <= (r*2/3).pow(2))
                .unwrap_or_else(|| panic!("{label} edit outside the wheel interior at {col},{row}"));
            pixels[wheel/2] += 1;
        }
        assert!(pixels.iter().all(|&n| n > 0), "{label} pixel counts {pixels:?}");
    }
}

/// Optional offline rig test. Read the cluster through the regular agent pass on the GPU.
#[test]
fn workshop_instruments_move_independently_on_gpu() {
    use eo_agents::library::{CookOptions, local_coupe::{LocalCoupe, workshop::WORKSHOP}};
    if !WORKSHOP.from_env() {return;}
    let ctx = ctx();
    let mut lib = Library::default();
    LocalCoupe::for_play(true).unwrap().with_instruments(true).install(&mut lib, CookOptions {
        car_materials:true, vehicle_materials:Some(Default::default()), ..Default::default()
    }).unwrap();
    let Some(rig) = &lib.meta.instruments else {return};
    let mut cam = Camera::new(Vec3::new(0.443,0.974,0.42), std::f32::consts::PI, 0., W as f32/H as f32);
    // Clip the steering column for an unobstructed view of the four needles.
    cam.near = 0.459;
    cam.fov_y_deg = 39.;
    let car = car(&lib, "localCoupe",Vec3::ZERO,0.);
    let shot = |readings| {
        let r = renderer(&ctx,&lib);
        let gpu = r.agents.get().unwrap();
        gpu.upload(&ctx.queue,&[car]);
        gpu.upload_instruments(&ctx.queue,&rig.pose(readings,0.,[(0.,0.);4]));
        render(&ctx,&r,&cam,1)
    };
    let first = shot([0.;4]);
    for i in 0..4 {
        let mut readings = [0.;4];
        readings[i] = 0.5;
        let second = shot(readings);
        let mut changed=0;
        for (a,b) in first.iter().zip(second.iter()) {
            assert!(a.is_finite() && b.is_finite());
            if (a-b).abs() > 1e-5 {changed+=1;}
        }
        assert!(changed>0, "no visible response from instrument {i}");
    }
}

#[test]
fn automotive_profile_is_local_to_one_car() {
    use eo_agents::automotive::{Bindings, Profile, PROFILE_START, PROFILE_ROWS, SLOTS, part_override};
    use eo_agents::library::{CookOptions, PeopleSource};
    let ctx = ctx();
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let lib = Library::load_opts(&root, None, &PeopleSource::Off, CookOptions {
        car_materials: true, fleet_v4: true, vehicle_materials: Some(Bindings::default()), ..Default::default()
    }).unwrap();
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    slab(&mut v, &mut i, &mut o);
    let cam = Camera::new(Vec3::new(0., 2.2, 0.), 0., -0.16, W as f32/H as f32);
    let mut cars = [-1.65,1.65].map(|x|car(&lib,"sedan",Vec3::new(x,0.,-7.),0.));
    cars[0].clip = (PROFILE_START as u32) << 24;
    let mut profile: Profile = [Default::default(); PROFILE_ROWS];
    profile[0].flags = 1;
    profile[0].params = [1., 1., 0.65, 0.12];
    profile[0].rough_flatten = 1.;
    let shot = |rows: &Profile| {
        // Start each side from frame zero, including jitter and shadow history.
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, eo_render::look::LookOptions { car_materials: 1, ..r.look.options });
        r.attach_agents(&ctx, &lib).unwrap();
        let gpu = r.agents.get().unwrap();
        gpu.vehicle_profile(&ctx.queue, 0, rows);
        gpu.upload(&ctx.queue, &cars);
        // Read scene light before the preceding frame can feed exposure and reflections.
        render(&ctx, &r, &cam, 1)
    };
    let before = shot(&profile);
    let pane = SLOTS.iter().position(|s| s.0=="VehicleGlass").unwrap();
    profile[pane+1] = part_override(pane,"rear-lens").unwrap();
    profile[0].base = [0.04,0.83,0.14,1.];
    profile[0].emissive = [0.85,0.85,0.85,1.];
    let after = shot(&profile);
    let mut changed = [0usize;2];
    let mut right_bounds = [W,H,0,0];
    for (i, (&x,&y)) in before.iter().zip(&after).enumerate() {
        assert!(x.is_finite() && y.is_finite());
        if (x-y).abs()>0.001*(1.+x.abs()) {
            let (col,row)=(i as u32 % W,i as u32 / W);
            changed[(col/(W/2)) as usize] += 1;
            if col>=W/2 {
                let [l,t,r,b]=right_bounds;
                right_bounds=[l.min(col),t.min(row),r.max(col),b.max(row)];
            }
        }
    }
    assert!(changed[0]>20 && changed[1]==0,"expected a local change, got {changed:?}, right bounds {right_bounds:?}");
}

/// `--car-contact`: the cars' occlusion of the street (agents_contact.wgsl,
/// a pass of its own) darkens the slab at a car's foot and leaves the slab a
/// few metres off as it was; without the switch no pass is made. (The
/// screen-space occlusion is off here: the pass takes only what it left.)
#[test]
fn car_contact_darkens_the_street_at_the_car_alone() {
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let people = eo_agents::library::PeopleSource::Off;
    let lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &people, eo_agents::library::CookOptions { car_materials: true, ..Default::default() }).expect("agent library");
    // A sedan side-on 7 m north of the camera (its nose to +x), the camera 3 m up looking down at it.
    let cam = Camera::new(Vec3::new(0.0, 3.0, 0.0), 0.0, -0.35, W as f32 / H as f32);
    let shot = |contact: u8| {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        // (the screen-space occlusion off: where it already took the car's share the pass takes no more)
        let options = eo_render::look::LookOptions { car_contact: contact, ao: false, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        r.attach_agents(&ctx, &lib).unwrap();
        let a = r.agents.get().unwrap();
        a.upload(&ctx.queue, &[car(&lib, "sedan", Vec3::new(0.0, 0.0, -7.0), std::f32::consts::FRAC_PI_2)]);
        let made = a.contact_reads(&Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1).depth);
        (render(&ctx, &r, &cam, 2), made)
    };
    let ((off, made_off), (on, made_on)) = (shot(0), shot(1));
    assert!(!made_off && made_on, "the pass is made with the switch alone");
    let shape = eo_agents::vehicles::contact_shape(&eo_agents::vehicles::cook_body_with(&eo_agents::catalog::read_verified(&paths.repo_root, &eo_agents::catalog::AgentsJs::load().unwrap().vehicles["sedan"].lods[0].asset()).unwrap(), &eo_agents::vehicles::LampColours::from_js(&eo_agents::catalog::AgentsJs::load().unwrap()), true).unwrap());
    // the slab 5 cm out from the sill on the camera's side, along the car's
    // middle, and 10 cm in under the sill: darker (by the share of their light
    // that is the sky's: this slab is lit mostly by the key), under the sill most.
    let at = |p: Vec3| {
        let (x, y) = project(&cam, p);
        let k = (y.min(H - 1) * W + x.min(W - 1)) as usize;
        on[k] / off[k].max(1e-6)
    };
    let foot = at(Vec3::new(0.3, 0.0, -7.0 + shape.lower_half_w + 0.05));
    let under = at(Vec3::new(0.3, 0.0, -7.0 + shape.lower_half_w - 0.1));
    eprintln!("the slab at the car's foot keeps {foot}, under the sill {under}");
    assert!(foot < 0.99 && under < foot, "the slab at the car's foot keeps {foot}, under the sill {under}");
    // the slab's far corners (tens of metres off) are untouched.
    let corner = |img: &[f32]| (0..20).flat_map(|y| (0..20).map(move |x| (H as usize - 1 - y) * W as usize + x)).map(|k| img[k]).collect::<Vec<_>>();
    let (a, b) = (corner(&off), corner(&on));
    assert!(a.iter().zip(&b).all(|(p, q)| (p - q).abs() <= 1e-3 * (1.0 + p.abs())), "the far slab changed");
}

/// `--car-finish`: compiled in but at level 0 the frame is the one without it
/// (bit-identical, the one pipeline); at level 1 the car alone changes, drawn
/// with a person beside it by the cars' and the people's own pipelines (their
/// meshes held apart in the library: `person_mesh_split`), the person as before.
#[test]
fn car_finish_changes_the_car_alone_and_nothing_while_off() {
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let mut lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &eo_agents::library::PeopleSource::Off, eo_agents::library::CookOptions { car_materials: true, ..Default::default() }).expect("agent library");
    add_skinned_fixture(&mut lib);
    let k = eo_render::agents::person_mesh_split(&lib).expect("the bodies' meshes come before the people's");
    assert!(k > 0 && k < lib.meshes.len() as u32);
    let cam = Camera::new(Vec3::new(0.0, 1.5, 0.0), 0.0, -0.08, W as f32 / H as f32);
    let all = eo_render::look::ShaderFeatures::ALL;
    let shot = |finish: bool, level: u8| {
        eo_render::look::with_shader_features(eo_render::look::ShaderFeatures { car_finish: finish, ..all }, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            slab(&mut v, &mut i, &mut o);
            let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            let options = eo_render::look::LookOptions { car_materials: 1, car_finish: level, ..r.look.options };
            r.look.set_options(&ctx.device, options);
            r.attach_agents(&ctx, &lib).unwrap();
            let a = r.agents.get().unwrap();
            let mut agents = vec![car(&lib, "sedan", Vec3::new(0.0, 0.0, -7.0), std::f32::consts::FRAC_PI_2)];
            agents.push(person(&lib, Vec3::new(-3.0, 0.0, -5.0), 0.0));
            a.upload(&ctx.queue, &agents);
            render(&ctx, &r, &cam, 2)
        })
    };
    let (base, off, on) = (shot(false, 0), shot(true, 0), shot(true, 1));
    let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| (*x - *y).abs() > 1e-3 * (1.0 + x.abs())).count();
    assert_eq!(differ(&base, &off), 0, "level 0: the finish draws nothing");
    let changed = differ(&base, &on);
    assert!(changed > 50, "level 1 changes the car ({changed} pixels)");
    let region = |img: &[f32], x0: u32, x1: u32| (0..H).flat_map(|y| (x0..x1).map(move |x| (y * W + x) as usize)).map(|k| img[k]).collect::<Vec<_>>();
    // the person, left of the car (its own pipeline): as before
    let (px, _) = project(&cam, Vec3::new(-3.0, 0.9, -5.0));
    let (x0, x1) = (px.saturating_sub(12), (px + 12).min(W));
    assert_eq!(differ(&region(&base, x0, x1), &region(&on, x0, x1)), 0, "the person is drawn as before");
    let corner = |img: &[f32]| (0..20).flat_map(|y| (0..20).map(move |x| (H as usize - 1 - y) * W as usize + W as usize - 1 - x)).map(|k| img[k]).collect::<Vec<_>>();
    assert_eq!(differ(&corner(&base), &corner(&on)), 0, "nothing but the car changes");
}

/// The handheld props (`--subway` installs them, `--npc-life` too) keep the
/// cars' and the people's pipelines apart in the game's own library: every
/// vehicle body before the first person mesh, the props, the dog and both
/// phones after it. Lost, every agent was drawn with the one pipeline holding
/// all the code (about 3 ms of the street walk's frame, 5 at night).
#[test]
fn the_handheld_props_keep_the_person_mesh_split() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let mut lib = mixed_library();
    let before = eo_render::agents::person_mesh_split(&lib).expect("the split without the props");
    lib.install_handheld_props(&paths.repo_root);
    assert!(lib.meta.handheld_prop_models.iter().any(|&m| m != eo_agents::NO_MESH), "the props installed");
    let k = eo_render::agents::person_mesh_split(&lib).expect("the split with the props installed");
    assert_eq!(k, before, "the people start where they did");
}

/// Regression test for Apple Metal (`AGXMetalG17X`) `agent-opaque` pipeline compilation
/// across `high`, `hyper + structures + tunnels`, and full `--play` stack with Phase 4A
/// (`--streetscape-look`, `--structure-weather`, `--car-signals`).
#[test]
fn car_signals_pipelines_compile_across_high_hyper_and_play_stacks() {
    use eo_render::look::{AAA_ALL, LightingOptions, STREETSCAPE_LOOK, ShaderFeatures, with_shader_features};
    let ctx = ctx();
    let lib = library();
    let high_lx = LightingOptions {
        cascade_blend: true,
        far_shadows: 1,
        ambient_volume: 1,
        probe_grid: 0,
        light_shadows: 1,
        light_shadow_moving: false,
        headlight_shadows: 2,
        lit_fog: 1,
        smooth_time: true,
        ground_bounce: true,
        rt_gi: false,
        rt_reflect: false,
        path_trace: false,
        ..LightingOptions::OFF
    };
    let hyper_lx = LightingOptions {
        far_shadows: 2,
        ambient_volume: 2,
        probe_grid: 2,
        light_shadows: 3,
        light_shadow_moving: true,
        headlight_shadows: 8,
        lit_fog: 2,
        ..high_lx
    };
    let base_high = ShaderFeatures {
        lx_bits: high_lx.mask(),
        grime: true,
        street_life: true,
        facade_clutter: true,
        cinematic: true,
        aaa_buildings: AAA_ALL,
        street: STREETSCAPE_LOOK,
        car_signals: true,
        ..ShaderFeatures::NONE
    };
    let cases = [
        (
            "play+phase4a",
            ShaderFeatures {
                structures: true,
                tunnels: true,
                structure_weather: true,
                car_materials: true,
                car_reflections: true,
                car_finish: true,
                ..base_high
            },
        ),
        ("high+signals", base_high),
        (
            "hyper+structures+tunnels+signals",
            ShaderFeatures {
                lx_bits: hyper_lx.mask(),
                structures: true,
                tunnels: true,
                structure_weather: true,
                ..base_high
            },
        ),
        (
            "play-no-signals",
            ShaderFeatures {
                structures: true,
                tunnels: true,
                car_materials: true,
                car_reflections: true,
                car_finish: true,
                car_signals: false,
                ..base_high
            },
        ),
    ];
    for (label, f) in cases {
        eprintln!("testing Metal agent pipelines: {label}");
        with_shader_features(f, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            slab(&mut v, &mut i, &mut o);
            let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1)
                .unwrap_or_else(|e| panic!("{label}: renderer: {e:#}"));
            r.attach_agents(&ctx, &lib)
                .unwrap_or_else(|e| panic!("{label}: attach_agents: {e:#}"));
        });
    }
}

/// A creature (eo-agents `CLASS_CREATURE`, here the synthetic two-joint one)
/// is skinned from its own clip set, culled in tiers of its own (its cap
/// demotes the ninth nearest, and the cars' and people's tiers are as
/// without it), its walk weight is its steer, and a leash's segment draws
/// stretched by its steer.
#[test]
fn a_creature_is_skinned_from_its_own_clips_and_culled_in_its_own_tiers() {
    use eo_agents::creatures::testing::{TINY, tiny_dir};
    let ctx = ctx();
    let mut lib = library();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    lib.install_creatures(&paths.repo_root);
    let model = lib.install_creature_from(&tiny_dir("gpu"), &TINY).expect("the tiny creature");
    let leash = lib.meta.leash_model.expect("the leash's segment");
    let meta = lib.meta.creatures.iter().find(|c| c.name == "tiny").unwrap().clone();
    let r = renderer(&ctx, &lib);
    let a = r.agents.get().unwrap();
    let cam = Camera::new(Vec3::new(0.0, 1.7, 0.0), 0.0, 0.0, W as f32 / H as f32);
    let critter = |pos: Vec3, anim: f32, steer: f32| GpuAgent { pos: pos.to_array(), model, rot: Quat::IDENTITY.to_array(), color: 0xffffffff, anim, steer, scale: 1.0, clip: 1, ..Default::default() };
    let mut list = vec![];
    for k in 0..6 {
        list.push(car(&lib, "sedan", Vec3::new(-6.0 + k as f32 * 2.5, 0.0, -8.0 - k as f32 * 2.0), 0.0));
    }
    for k in 0..12 {
        list.push(critter(Vec3::new(-1.5 + (k % 4) as f32, 0.0, -3.0 - (k / 4) as f32), 0.0, 0.0));
    }
    list.push(GpuAgent { pos: [0.5, 0.5, -3.0], model: leash, rot: Quat::IDENTITY.to_array(), flags: eo_agents::AGENT_PLAYER, steer: 0.3, scale: 0.006, ..Default::default() });
    a.upload(&ctx.queue, &list);
    render(&ctx, &r, &cam, 1);
    let stats = a.stats_readback(&ctx).unwrap();
    assert_eq!((stats[8], stats[9], stats[10]), (6, 0, 13), "submitted per class: vehicles, people, creatures");
    let cmds = a.commands_readback(&ctx).unwrap();
    let sedan = lib.models[lib.model("sedan").unwrap() as usize];
    assert_eq!((cmds[sedan.meshes[0] as usize][1], cmds[sedan.meshes[1] as usize][1]), (2, 4), "the cars' tiers as without creatures");
    let m = lib.models[model as usize];
    let tiers: Vec<u32> = (0..4).map(|k| cmds[m.meshes[k] as usize][1]).collect();
    // the cap stops at a whole distance bin (0.5 m): at most 8 at LOD0, the rest at LOD1.
    assert!(tiers[0] > 0 && tiers[0] <= 8 && tiers[0] + tiers[1] == 12 && tiers[2] + tiers[3] == 0, "the creature cap: {tiers:?}");
    let lm = lib.models[leash as usize];
    assert_eq!(cmds[lm.meshes[0] as usize][1], 1, "the leash's segment is drawn");

    // Pixels: one creature 1.5 m before a camera at its height.
    let cam2 = Camera::new(Vec3::new(0.0, 0.3, 1.5), 0.0, 0.0, W as f32 / H as f32);
    let walk = meta.find("Walk").unwrap();
    let shot = |agents: &[GpuAgent]| {
        a.upload(&ctx.queue, agents);
        render(&ctx, &r, &cam2, 16)
    };
    let none = shot(&[]);
    let start = shot(&[critter(Vec3::ZERO, meta.phase(walk, 0.0, true), 1.0)]);
    let again = shot(&[critter(Vec3::ZERO, meta.phase(walk, 0.0, true), 1.0)]);
    let turned = shot(&[critter(Vec3::ZERO, meta.phase(walk, 0.97, true), 1.0)]);
    let standing = shot(&[critter(Vec3::ZERO, meta.phase(walk, 0.97, true), 0.0)]);
    // Only the pixels about the creature (the frame's exposure settles between shots).
    let (x0, y0) = project(&cam2, Vec3::new(-0.35, 0.65, 0.0));
    let (x1, y1) = project(&cam2, Vec3::new(0.35, 0.0, 0.0));
    let diff = |p: &[f32], q: &[f32]| {
        let mut n = 0;
        for y in y0.min(H - 1)..=y1.min(H - 1) {
            for x in x0.min(W - 1)..=x1.min(W - 1) {
                let i = (y * W + x) as usize;
                n += ((p[i] - q[i]).abs() > 0.25 * q[i].abs().max(1e-3)) as usize;
            }
        }
        n
    };
    let noise = diff(&again, &start);
    eprintln!("creature px: drawn {} turned {} standing {} noise {noise}", diff(&start, &none), diff(&turned, &start), diff(&standing, &start));
    assert!(diff(&start, &none) > 50 + noise, "the creature draws: {} px (noise {noise})", diff(&start, &none));
    assert!(diff(&turned, &start) > 20 + 2 * noise, "its walk clip turns its neck: {} px (noise {noise})", diff(&turned, &start));
    // steer 0: the standing slot's Idle at phase 0 (the bind), whatever the walk's phase.
    assert!(diff(&standing, &start) <= noise + diff(&turned, &start) / 4, "steer 0 plays the standing clip: {} vs {} (noise {noise})", diff(&standing, &start), diff(&turned, &start));
}

#[test]
fn virtual_shadow_maps_move_the_vehicle_shadow_on_the_upload_frame() {
    use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
    let ctx = ctx();
    let lib = library();
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let mut r = renderer(&ctx, &lib);
        r.look.set_options(&ctx.device, LookOptions { virtual_shadow_maps: true, ao: false, ..r.look.options });
        r.look.set_time_of_day(12.);
        let agents = r.agents.get().unwrap();
        let [x, _, z] = r.look.frame().key_dir;
        let away = -Vec3::new(x as f32, 0., z as f32).normalize();
        // Keep the old receiver visible past the bus at its SECOND pose.
        // The ray to the old point crosses the near edge of that body at
        // more than 5 m, above the 3 m roof.
        let cam = Camera::new(away * 3.5 + Vec3::Y * 12., (-away.x).atan2(away.z), -1.46, W as f32 / H as f32);
        let draw = || render(&ctx, &r, &cam, 1);
        let at = |image: &[f32], center: f32| {
            // The same sunward cross section as a_car_casts_a_sun_shadow_and_people_draw.
            let (x, y) = project(&cam, away * (center + 2.4));
            assert!(x < W && y < H);
            image[(y * W + x) as usize]
        };
        draw();
        let empty = draw();
        let upload = |center| agents.upload(&ctx.queue, &[car(&lib, "cityBus", away * center,
            away.x.atan2(away.z) + std::f32::consts::FRAC_PI_2)]);
        upload(-2.7);
        let first = draw();
        upload(2.7);
        let moved = draw();
        let stats = r.virtual_shadow_stats();
        assert_eq!(stats["active"], true, "{stats}");
        assert_eq!(stats["posed_redraws"], stats["mapped"]);
        for center in [-2.7, 2.7] {
            eprintln!("ground {center} empty/first/moved {} {} {}", at(&empty, center), at(&first, center), at(&moved, center));
        }
        assert!(at(&first, -2.7) < 0.6 * at(&empty, -2.7));
        assert!(at(&moved, 2.7) < 0.6 * at(&empty, 2.7));
        assert!((at(&moved, -2.7) - at(&empty, -2.7)).abs() < 0.05 * at(&empty, -2.7),
            "the old vehicle shadow survived a pose upload");
        agents.set_enabled(false);
        let gone = draw();
        assert!((at(&gone, 2.7) - at(&empty, 2.7)).abs() < 0.05 * at(&empty, 2.7));
    });
}

/// A narrow roof beam casts across a bus. The camera looks down and the
/// beam is overhead. With no city receiver, a changed pixel must belong to
/// the vehicle. The normal pipeline, material and pose stay fixed throughout.
#[test]
fn virtual_shadow_maps_compact_receivers_light_the_vehicle_itself() {
    use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
    let ctx = ctx();
    let lib = library();
    let features = LookOptions { virtual_shadow_maps: true, vsm_compact_receivers: true, ao: false, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&features, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let min = Vec3::new(-0.4, 9.4, -8.);
        let max = Vec3::new(0.4, 9.6, 8.);
        for vertex in &mut v {
            let [x, y, z] = vertex.pos;
            vertex.pos = [
                if x < 0. { min.x } else { max.x },
                if y < 0. { min.y } else { max.y },
                if z < 0. { min.z } else { max.z },
            ];
        }
        o[0] = GpuObject::new(ObjectKind::Building, min.to_array(), max.to_array(), 0, 36, 0);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.attach_agents(&ctx, &lib).unwrap();
        let off = LookOptions { sky: r.look.options.sky, virtual_shadow_maps: false, ..features };
        let on = LookOptions { virtual_shadow_maps: true, ..off };
        r.look.set_options(&ctx.device, off);
        r.look.set_time_of_day(12.);
        let sun = Vec3::from(r.look.frame().key_dir.map(|v| v as f32));
        let center = Vec3::Y * 6.5 - sun * (6.5 / sun.y);
        let cam = Camera::new(center + Vec3::new(0., 6., 3.5), 0., -0.76, W as f32 / H as f32);
        let agents = r.agents.get().unwrap();
        assert_eq!(agents.compact_pipeline_reason(), None);
        agents.upload(&ctx.queue, &[car(&lib, "cityBus", center, std::f32::consts::FRAC_PI_2)]);
        let draw = |r: &Renderer| render(&ctx, r, &cam, 1);
        let baseline = draw(&r);
        r.look.set_options(&ctx.device, on);
        assert!(draw(&r) == baseline, "cold frame diverged from the cascade");
        let resident = draw(&r);
        assert!(draw(&r) == resident, "stationary vehicle lighting drifted");
        let stats = r.virtual_shadow_stats();
        let samples = &stats["depth_samples"];
        for field in ["fine", "static_depth", "posed_depth"] {
            assert!(samples[field].as_u64().unwrap() > 0, "{field}: {stats}");
        }
        let changed = resident.iter().zip(&baseline).filter(|(a, b)| (*a - *b).abs() > 0.001).count();
        eprintln!("vehicle shadow changed {changed} HDR pixels, {stats}");
        assert!(changed > 0, "the vehicle never received a page");
        r.look.set_options(&ctx.device, off);
        assert!(draw(&r) == baseline, "page rollback changed vehicle lighting");
    });
}
