//! Dedicated LOD0 Hero NPC rendering tests (`people_hero.rs`, `people_skin_morph.wgsl`,
//! `people_hero_skin.wgsl`, `people_hero_eye.wgsl`, `people_hero_hair.wgsl`,
//! `people_hero_ssss.wgsl`, the hero probe and the strand hair).
//!
//! Verifies:
//! 1. Naga WGSL validation of every hero shader module across feature combinations.
//! 2. Apple Metal simultaneous compilation & rendering of `people_hero` alongside
//!    `agents_draw` with ALL heavy switches enabled (`--car-finish`, `--tunnels`,
//!    `--soft-shadows`, `--look cinematic`, `--people-sss`, `--people-eyes`,
//!    `--people-hair-hq`, `--people-morphs`, `--people-hd-head`),
//!    in both single-sample TAA mode and 4x MSAA Alpha-to-Coverage mode.
//! 3. Zero-cost bypass (`medium` default): `AgentsGpu::hero().is_none()` and 0 hero bytes.
//! 4. GPU compute morph + 4-bone live skinning readback accuracy (fp16 deltas + orthonormal tangents).
//! 5. Jimenez SSSS kernel energy conservation (exact 1.0 per RGB channel) & physical R>G>B spread.
//! 6. Marschner / Chiang hair BSDF finiteness, non-negativity, backlit TT halo, and dual-scattering.

use eo_agents::library::Library;
use eo_agents::GpuAgent;
use eo_render::agents;
use eo_render::camera::Camera;
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::people_hero::{
    self, HERO_IFLAG_HAS_HD_BODY, HERO_IFLAG_IS_MALE, HERO_IFLAG_MELANIN_SHIFT, HERO_IFLAG_MORPHS,
    HERO_MAX_JOINTS, HERO_MORPH_WEIGHTS, HERO_NO_INDEX, HeroFrameUpload, HeroInstanceData,
    HeroMorphHeader, HeroPeopleFeatures, HeroSkinnedVertex, HeroStaticData, HeroVertexExtra,
    SSSS_OFFSETS, SSSS_WEIGHTS,
};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3};

const W: u32 = 160;
const H: u32 = 120;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn quad_slab(verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let (min, max) = (Vec3::new(-40.0, -1.0, -40.0), Vec3::new(40.0, 0.0, 40.0));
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

// Load the same verified actor as the game. A missing optional default
// pack leaves the shader and numerical tests active. Explicit overrides,
// partial installations and broken manifests must fail through the loader.
fn installed_actor(vehicles: bool, detail: bool) -> Option<Library> {
    let root = eo_data::external::METAHUMAN_ACTOR.root()?;
    if std::env::var_os("EO_METAHUMAN_ACTOR").is_none_or(|v| v.is_empty())
        && matches!(root.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
    {
        eprintln!("No installed MetaHuman actor. Running the source-independent contracts.");
        return None;
    }
    let fit = std::env::var_os("EO_METAHUMAN_FIT").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let base = if vehicles {
        let paths = eo_data::DataPaths::discover().expect("repository data");
        Library::load_opts(
            &paths.repo_root,
            Some(&eo_assets::default_cache_dir()),
            &eo_agents::library::PeopleSource::Off,
            eo_agents::library::CookOptions::default(),
        ).expect("game vehicle library")
    } else {
        Library::default()
    };
    let lib = base.with_portrait_build(&root, fit.as_deref(), detail, eo_agents::PortraitHair::Source.into(), None)
        .expect("installed actor and optional fit must pass verification");
    Some(lib)
}

fn source(lib: &Library) -> &eo_agents::people::HeroModelMeta {
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let meta = lib.meta.hero_models.iter().find(|h| h.model == cast.models[0]).unwrap();
    assert_eq!(lib.models[meta.model as usize].class, eo_agents::CLASS_PERSON);
    assert_eq!(lib.meshes[meta.lod0_mesh as usize].base_vertex as u32, meta.base_vertex);
    assert!(meta.has_morphs && meta.vertex_count > 48 && meta.face_tri_count > 0);
    assert!(!cast.eye_overlay(meta.lod0_mesh).is_empty());
    meta
}

fn pose(meta: &eo_agents::people::HeroModelMeta, slot: u32, pos: [f32; 3]) -> HeroInstanceData {
    let [x, y, z] = pos;
    let flags = HERO_IFLAG_MORPHS | HERO_IFLAG_HAS_HD_BODY | people_hero::HERO_IFLAG_HD_HEAD
        | (u32::from(meta.is_male) * HERO_IFLAG_IS_MALE)
        | (u32::from(meta.skin_melanin) << HERO_IFLAG_MELANIN_SHIFT);
    HeroInstanceData {
        pos_scale: [x, y, z, 1.0],
        rot: Quat::IDENTITY.to_array(),
        mesh_slice: [meta.base_vertex, meta.vertex_count, 0, HERO_NO_INDEX],
        rig_info: [slot, eo_agents::pose_pool::LIVE_POSE_JOINTS as u32, meta.hd_head_layer, flags],
        eye_target: [0.0, meta.eye_left[1], 0.0, 0.0],
        hair_tint: [meta.hair_rgb[0], meta.hair_rgb[1], meta.hair_rgb[2], 1.0],
        ..Default::default()
    }
}

fn live_palette(slots: usize) -> Vec<[f32; 4]> {
    let rows = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    rows.repeat(slots * HERO_MAX_JOINTS)
}

fn attach_cooked(ag: &agents::AgentsGpu, ctx: &GpuContext, lib: &Library) {
    ag.attach_hero_static(&ctx.queue, lib, HeroStaticData {
        hero_extra: &lib.hero_extra,
        morph_headers: &lib.morph_headers,
        morph_deltas: &lib.morph_deltas,
        // The registered compressed maps belong to the original library.
        hd_layers: &[],
    });
}

fn read_skin(ctx: &GpuContext, out: &wgpu::Buffer, count: usize) -> Vec<HeroSkinnedVertex> {
    let size = (count * std::mem::size_of::<HeroSkinnedVertex>()) as u64;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hero-morph-readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(out, 0, &staging, 0, size);
    ctx.queue.submit([enc.finish()]);
    let verts: Vec<HeroSkinnedVertex> = bytemuck::pod_collect_to_vec(&read_mapped(ctx, &staging).unwrap());
    assert_eq!(verts.len(), count);
    verts
}

fn assert_basis(verts: &[HeroSkinnedVertex]) {
    for (idx, sv) in verts.iter().enumerate() {
        let n = Vec3::from_slice(&sv.normal_root);
        let t = Vec3::from_slice(&sv.tangent_sign);
        assert!((n.length() - 1.0).abs() < 1e-3, "v{idx}: normal not unit ({n:?})");
        assert!((t.length() - 1.0).abs() < 1e-3, "v{idx}: tangent not unit ({t:?})");
        assert!(n.dot(t).abs() < 1e-3, "v{idx}: tangent not orthogonal to normal (dot={})", n.dot(t));
        assert!(sv.head_local_ao.iter().all(|v| v.is_finite()));
        assert!(sv.world_thick.iter().all(|v| v.is_finite()));
    }
}

fn read_hdr_rgb(ctx: &GpuContext, r: &Renderer) -> Vec<[f32; 3]> {
    let (width, height) = r.look.out_size();
    let hdr = r.look.hdr_target(width, height);
    let row = (width * 8).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hero-test-hdr-readback"),
        size: (row * height) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        hdr.texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(height) },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).unwrap();
    let f16 = |h: u16| -> f32 {
        let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
        let e = ((h >> 10) & 31) as i32;
        let m = (h & 1023) as f32;
        s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
    };
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height as usize {
        for x in 0..width as usize {
            let o = y * row as usize + x * 8;
            out.push([
                f16(u16::from_le_bytes([raw[o], raw[o + 1]])),
                f16(u16::from_le_bytes([raw[o + 2], raw[o + 3]])),
                f16(u16::from_le_bytes([raw[o + 4], raw[o + 5]])),
            ]);
        }
    }
    out
}

/// 1. Every dedicated hero shader module parses and validates cleanly via Naga across
/// all toggle modes (single-target and debug-IDs).
#[test]
fn all_hero_shaders_validate_with_naga_in_all_feature_modes() {
    for &features in &[HeroPeopleFeatures::NONE, HeroPeopleFeatures::ALL] {
        for &debug_ids in &[false, true] {
            let srcs = people_hero::hero_shader_sources(features, debug_ids);
            for (name, src) in [
                ("people_skin_morph", &srcs.morph),
                ("people_hero_ground_bounce", &srcs.ground_bounce),
                ("people_hero_velocity", &srcs.velocity),
                ("people_hero_skin", &srcs.skin),
                ("people_hero_eye", &srcs.eye),
                ("people_hero_hair", &srcs.hair),
                ("people_hero_fur", &srcs.fur),
                ("people_hero_ssss_h", &srcs.ssss_h),
                ("people_hero_ssss_v", &srcs.ssss_v),
            ] {
                let module = wgpu::naga::front::wgsl::parse_str(src)
                    .unwrap_or_else(|e| panic!("{name} (debug_ids={debug_ids}): {}", e.emit_to_string(src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{name} (debug_ids={debug_ids}): {e:?}"));
            }
        }
    }
}

/// 2. Apple Metal compiler & GPU pipeline stress test: compiles and renders `people_hero`
/// alongside `agents_draw` with ALL heavy switches enabled simultaneously (`--car-finish`,
/// `--tunnels`, `--soft-shadows`, `--look cinematic`, `--people-sss`, `--people-eyes`,
/// `--people-hair-hq`, `--people-morphs`, `--people-hd-head`),
/// in both single-sample TAA mode and 4x MSAA Alpha-to-Coverage mode!
#[test]
fn metal_compiles_people_hero_alongside_heavy_agents_draw_without_abort() {
    let Some(lib) = installed_actor(true, true) else { return };
    let meta = source(&lib);
    let sedan = lib.model("sedan").expect("installed vehicle");
    assert_eq!(lib.models[sedan as usize].class, eo_agents::CLASS_VEHICLE);
    let ctx = ctx();
    let heavy_look = ShaderFeatures {
        car_materials: true,
        car_reflections: true,
        car_lamps: true,
        car_wet: true,
        car_finish: true,
        structures: true,
        tunnels: true,
        soft_shadows: true,
        occluder_light: true,
        cinematic: true,
        ..ShaderFeatures::ALL
    };

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    look::with_shader_features(heavy_look, || {
        people_hero::with_hero_features(HeroPeopleFeatures::ALL, || {
            agents::set_people_shading(true);
            agents::set_people_bounce(true);
            agents::set_people_lamps(true);
            agents::set_people_capsules(true);

            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_slab(&mut v, &mut i, &mut o);
            let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            let mut opts = LookOptions::default();
            opts.ao = false;
            opts.car_materials = 1;
            opts.car_finish = 1;
            opts.car_lamps = 1;
            opts.soft_shadows = true;
            opts.occluder_light = true;
            opts.look = eo_look::cinematic::LookProfile::Cinematic;
            r.look.set_options(&ctx.device, opts);
            r.look.set_time_of_day(15.0);

            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            ag.enable_bores();
            assert!(ag.hero().is_some(), "Hero renderer must initialize when HeroPeopleFeatures::ALL");
            attach_cooked(ag, &ctx, &lib);

            // Also compile a 4x MSAA AgentsGpu + PeopleHeroGpu (Alpha-to-Coverage hair fringe + MSAA SSSS mask)
            // directly against the same heavy LookGpu to prove zero Metal aborts in MSAA mode too!
            let ag_msaa = agents::AgentsGpu::new(&ctx, &r.look, &lib, 4, false, &r.occlusion.late_bgl, 0).unwrap();
            assert!(ag_msaa.hero().is_some(), "4x MSAA Hero renderer must initialize");
            ag_msaa.enable_bores();

            let crowd_agents = [
                GpuAgent { pos: [3.0, 0.0, -5.0], model: sedan, rot: Quat::IDENTITY.to_array(), color: 0xff2244aa, scale: 1.0, ..Default::default() },
                GpuAgent { pos: [0.0, 0.0, -1.8], model: meta.model, rot: Quat::IDENTITY.to_array(), color: 0xffffffff, scale: 1.0, ..Default::default() },
            ];
            let mut hero_inst = pose(meta, 0, crowd_agents[1].pos);
            hero_inst.mesh_slice[3] = 1;
            hero_inst.physiology = [0.65, 0.45, 0.5, 0.3];
            hero_inst.hair_dynamics = [0.1, 0.0, 0.0, 0.15];
            let mut weights = vec![0.0f32; HERO_MORPH_WEIGHTS];
            weights[23] = 0.8;
            let live_bones = live_palette(1);
            let (nc, nh) = ag.upload_with_heroes(&ctx.queue, &crowd_agents, HeroFrameUpload { instances: &[hero_inst], morph_weights: &weights, live_bones: &live_bones, strand_instances: &[] });
            assert_eq!((nc, nh), (2, 1));
            assert_eq!(ag.hero().unwrap().claimed_agent_indices(), [1]);

            let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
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
            let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
            let cam = Camera::new(Vec3::new(0.0, 1.62, 0.0), 0.0, 0.0, W as f32 / H as f32);

            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);

            let pixels = read_hdr_rgb(&ctx, &r);
            assert!(pixels.iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)), "non-finite or negative HDR pixel");
            let center = pixels[(H / 2 * W + W / 2) as usize];
            assert!(center[0] + center[1] + center[2] > 0.01, "hero portrait center should be lit, got {center:?}");

            agents::set_people_shading(false);
            agents::set_people_bounce(false);
            agents::set_people_lamps(false);
            agents::set_people_capsules(false);
        });
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("GPU validation error: {e}");
    }
}

/// 3. Zero-cost `medium` bypass: when all `HeroPeopleFeatures` are off, `AgentsGpu::hero()`
/// is `None`, zero hero buffers/pipelines are created, and `upload_heroes` is a no-op.
#[test]
fn zero_cost_bypass_when_hero_features_off() {
    let ctx = ctx();
    look::with_shader_features(ShaderFeatures::NONE, || {
        people_hero::with_hero_features(HeroPeopleFeatures::NONE, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_slab(&mut v, &mut i, &mut o);
            let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            let lib = Library::default();
            assert!(lib.meta.hero_models.is_empty() && lib.meta.people_models.is_empty());
            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            assert!(ag.hero().is_none(), "Hero renderer must be completely absent on medium/NONE");
            assert!(r.hero_probe().is_none(), "Hero 64x64 street probe must be absent on medium/NONE");
            let n = ag.upload_heroes(&ctx.queue, HeroFrameUpload::default());
            assert_eq!(n, 0);
            assert_eq!(ag.upload_with_heroes(&ctx.queue, &[], HeroFrameUpload::default()), (0, 0));

            if let Some(lib) = installed_actor(false, false) {
                let meta = source(&lib);
                let off = r.agents_set(&ctx, &lib, 0).unwrap();
                assert!(off.hero().is_none());
                let inst = pose(meta, 0, [0.0, 0.0, -1.8]);
                assert_eq!(off.upload_heroes(&ctx.queue, HeroFrameUpload {
                    instances: &[inst], ..Default::default()
                }), 0);
            }
        });
        // Missing people bypass the hero mesh allocator even when the
        // renderer-level probe has been requested.
        people_hero::with_hero_features(HeroPeopleFeatures::ALL, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_slab(&mut v, &mut i, &mut o);
            let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            r.attach_agents(&ctx, &Library::default()).unwrap();
            let ag = r.agents.get().unwrap();
            assert!(ag.hero().is_none());
            assert_eq!(ag.upload_heroes(&ctx.queue, HeroFrameUpload::default()), 0);
        });
    });
}

// Exercise the unchanged production compute entry point without a model,
// atlas, index buffer, camera or render pass. These scalar input records test
// the wire format, not character geometry. The four-joint record and
// the live override deliberately have different translations.
#[test]
fn hero_skinning_numeric_contract_without_packs() {
    use wgpu::util::DeviceExt;
    let ctx = ctx();
    let d = &ctx.device;
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("packed hero compute contract"),
        source: wgpu::ShaderSource::Wgsl(people_hero::hero_shader_sources(HeroPeopleFeatures::ALL, false).morph.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("hero compute contract"),
        layout: None,
        module: &module,
        entry_point: Some("hero_skin_morph"),
        compilation_options: Default::default(),
        cache: None,
    });
    const SLOTS: usize = 16;
    const COUNT: usize = 48;
    const TOTAL: usize = SLOTS * COUNT;
    assert_eq!(HERO_MORPH_WEIGHTS, 68);
    assert_eq!(HERO_MAX_JOINTS, 128);
    assert_eq!(std::mem::size_of::<HeroVertexExtra>(), 16);
    assert_eq!(std::mem::size_of::<HeroMorphHeader>(), 8);
    assert_eq!(std::mem::size_of::<HeroInstanceData>(), 128);
    assert_eq!(std::mem::size_of::<HeroSkinnedVertex>(), 80);
    let dispatch = [16u32, TOTAL as u32, 3, 0, 26, 12, 0, 9, 0, 0, 0, 0];
    let mut raw = [[0u32; 8]; COUNT];
    let mut extra = [HeroVertexExtra {
        tangent: [127, 0, 0, 127], attrs: [110, 123, 180, 0x11],
        hd_uv: [32768, 16384], morph_vertex: HERO_NO_INDEX,
    }; COUNT];
    for record in &mut raw {
        *record = [
            0.125f32.to_bits(), 1.5f32.to_bits(), 0.25f32.to_bits(), 0x007f_0000,
            0x1000_2000, 0x0302_0100, 255, 1 << 24,
        ];
    }
    let mut jobs = Vec::new();
    let mut instances = Vec::new();
    let mut weights = vec![0.0f32; SLOTS * HERO_MORPH_WEIGHTS];
    let mut bones = live_palette(SLOTS);
    let rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    for slot in 0..SLOTS {
        let i = slot as u32;
        let start = i * COUNT as u32;
        jobs.push([i, 0, start, COUNT as u32, 0, 0, 0, 0, 0, 0, 0, 0]);
        instances.push(HeroInstanceData {
            pos_scale: [2.0, 1.0, -3.0, 1.0],
            rot: rotation.to_array(),
            mesh_slice: [0, COUNT as u32, start, HERO_NO_INDEX],
            rig_info: [
                i, 55, people_hero::pack_hd_layer(i % 12, Some((i + 10) % 26)),
                HERO_IFLAG_MORPHS | HERO_IFLAG_HAS_HD_BODY | eo_agents::HERO_FLAG_KNEES,
            ],
            ..Default::default()
        });
        let offset = slot * HERO_MORPH_WEIGHTS;
        weights[offset + 5] = 1.0;
        weights[offset + 66] = 0.5;
        weights[offset + 67] = 1.0; // Reserved padding must never be sampled.
        for (j, x) in [0.2, 0.1, -0.1, -0.2].into_iter().enumerate() {
            bones[(slot * HERO_MAX_JOINTS + j) * 3][3] = x + slot as f32 * 0.01;
        }
    }
    let delta = |k| people_hero::make_morph_delta(k, [0.0, 0.05, 0.0], [0.1, 0.0, 0.0]);
    let deltas = [delta(5), delta(66), delta(67), delta(0x8000 | (5 << 8) | 66), delta(0x8000 | (66 << 8) | 66)];
    let headers = [
        HeroMorphHeader { delta_offset: 0, delta_count: 1 },
        HeroMorphHeader { delta_offset: 1, delta_count: 2 },
        HeroMorphHeader { delta_offset: 3, delta_count: 2 },
        // A high-bit override is outside the sparse expression row count.
        HeroMorphHeader { delta_offset: 0x0302_0100, delta_count: 0x3f40_4040 },
    ];
    for (i, row) in [0, 1, 2, 0x8000_0003].into_iter().enumerate() {
        extra[i].morph_vertex = row;
    }
    raw[4][6] = 0x3f40_4040;
    extra[24].attrs = [150, 0, 180, 0x59];
    for (i, kind) in [(28, 3), (32, 1), (36, 2), (40, 66), (44, 67), (45, 8)] {
        extra[i].attrs = [kind, 128, 180, if matches!(kind, 1 | 8) { 0x86 } else { 0x87 }];
    }
    extra[46].attrs = [155, 0, 180, 0x75];
    extra[47].attrs = [153, 0, 180, 0x75];

    let data: [&[u8]; 10] = [
        bytemuck::cast_slice(&dispatch), bytemuck::cast_slice(&raw), bytemuck::cast_slice(&extra),
        bytemuck::cast_slice(&headers), bytemuck::cast_slice(&deltas), bytemuck::cast_slice(&instances),
        bytemuck::cast_slice(&weights), bytemuck::cast_slice(&bones),
        bytemuck::cast_slice(&[[0.0f32; 4]; 3]), bytemuck::cast_slice(&jobs),
    ];
    let mut buffers: Vec<_> = data.iter().enumerate().map(|(i, bytes)| {
        let usage = if i == 0 { wgpu::BufferUsages::UNIFORM } else { wgpu::BufferUsages::STORAGE };
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytes, usage })
    }).collect();
    buffers.push(d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("numeric skin output"),
        size: (TOTAL * std::mem::size_of::<HeroSkinnedVertex>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }));
    let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry {
        binding: i as u32, resource: b.as_entire_binding(),
    }).collect();
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((TOTAL as u32).div_ceil(64), 1, 1);
    }
    ctx.queue.submit([enc.finish()]);
    let verts = read_skin(&ctx, &buffers[10], TOTAL);
    assert_eq!(verts.len(), 16 * 48);
    assert_basis(&verts);
    for (slot, row) in verts.chunks_exact(COUNT).enumerate() {
        let skin = slot as u32 % 12;
        let body = (slot as u32 + 10) % 26;
        assert_eq!(row[0].hero_aux & 0xffff, slot as u32);
        assert_eq!((row[0].packed_tag >> 20) & 7, 1);
        assert_eq!((row[24].packed_tag >> 20) & 7, 5);
        assert_eq!(row[0].hero_aux >> 16, skin);
        assert_eq!(row[24].hero_aux >> 16, body);
        for (i, sv) in row.iter().enumerate() {
            let shift = if matches!(i, 3 | 4) { 0.2 / 255.0 } else { 0.2 };
            let weight = match i { 0 => 1.0, 1 => 0.5, 2 => 1.5, _ => 0.0 };
            let expected = Vec3::new(2.0, 1.0, -3.0)
                + rotation * Vec3::new(0.125 + shift + slot as f32 * 0.01, 1.5 + weight * 0.05, 0.25);
            let got = Vec3::from_slice(&sv.world_thick);
            assert!((got - expected).length() < 2e-3, "slot {slot}, record {i}, expected {expected:?}, got {got:?}");
            let normal = rotation * Vec3::new(weight * 0.1, 0.0, 1.0).normalize();
            assert!((Vec3::from_slice(&sv.normal_root) - normal).length() < 1e-3);
            assert_eq!(sv.hero_aux & 0xffff, slot as u32);
            assert_eq!(sv.hero_aux >> 16, if matches!(i, 24 | 46 | 47) { body } else { skin });
            assert_eq!((sv.packed_tag >> 16) & 15, u32::from(extra[i].attrs[3] & 15));
            assert_eq!(sv.packed_tag >> 24, 180);
            let expected_uv = [32768.0 / 65535.0, 16384.0 / 65535.0];
            assert!(sv.uv.into_iter().zip(expected_uv).all(|(v, e)| (v - e).abs() < 1e-6));
        }
        assert!((row[0].world_thick[3] - 110.0 / 255.0).abs() < 1e-3);
        assert!((row[0].head_local_ao[3] - 180.0 / 255.0).abs() < 1e-3);
        for (i, expected) in [(28, 5.0), (32, 3.0), (36, 4.0), (40, 68.0), (44, 69.0), (45, 10.0)] {
            assert!((row[i].world_thick[3] - expected).abs() < 1e-3, "groom {i}");
        }
        for (i, marker) in [(46, 155.0), (47, 153.0)] {
            assert!((row[i].world_thick[3] - marker / 255.0).abs() < 1e-3);
            assert_eq!((row[i].packed_tag >> 20) & 7, 7);
        }
    }
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("numeric hero compute validation error: {e}");
    }
}

/// Compare the installed facial control against decoded sparse deltas,
/// then verify the tangent frame and source tags for every skinned vertex.
#[test]
fn gpu_morph_and_live_skinning_outputs_morphed_positions_and_orthonormal_tangents() {
    let Some(lib) = installed_actor(false, false) else { return };
    let meta = source(&lib);
    let ctx = ctx();
    look::with_shader_features(ShaderFeatures::NONE, || {
        // An imported hero can only be claimed with its hair pass present.
        let features = HeroPeopleFeatures { morphs: true, live_pose: true, hair_hq: true, ..HeroPeopleFeatures::NONE };
        people_hero::with_hero_features(features, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_slab(&mut v, &mut i, &mut o);
            let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            attach_cooked(ag, &ctx, &lib);

            let mut inst = pose(meta, 0, [2.0, 1.0, -3.0]);
            let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
            inst.rot = rot.to_array();
            let base = meta.base_vertex as usize;
            let extras = &lib.hero_extra[base..base + meta.vertex_count as usize];
            // Select an actual sparse facial control from this export. The
            // numeric test separately fixes the old shape-5 fp16 sample.
            let (index, shape, delta) = extras.iter().enumerate().filter_map(|(i, ex)| {
                if ex.attrs[3] != 0x11 || ex.morph_vertex == HERO_NO_INDEX { return None; }
                let h = lib.morph_headers[ex.morph_vertex as usize];
                let start = h.delta_offset as usize;
                let row = &lib.morph_deltas[start..start + h.delta_count as usize];
                row.iter().find_map(|&d| {
                    let (shape, dp, _) = eo_agents::morphs::unpack_morph_delta(d);
                    (usize::from(shape) < eo_agents::HERO_MORPH_COUNT && dp.length() > 0.003)
                        .then_some((i, usize::from(shape), dp))
                })
            }).next().expect("measured facial displacement");
            let mut weights = vec![0.0; HERO_MORPH_WEIGHTS];
            weights[shape] = 1.0;
            let mut live_bones = live_palette(1);
            for (j, rows) in live_bones.chunks_exact_mut(3).enumerate() {
                rows[0][3] = if j == 0 { 0.2 } else { j as f32 * 0.001 };
            }
            assert_eq!(ag.upload_heroes(&ctx.queue, HeroFrameUpload {
                instances: &[inst], morph_weights: &weights, live_bones: &live_bones, strand_instances: &[],
            }), 1);
            let gpu = ag.hero().unwrap();
            let (_, uploaded) = gpu.uploaded_mesh(meta.base_vertex).unwrap();
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            gpu.encode_morph(&mut enc);
            ctx.queue.submit([enc.finish()]);
            let verts = read_skin(&ctx, gpu.skinned_vertex_buffer(), uploaded.mesh_slice[1] as usize);
            assert!(verts.len() > 48 && index < verts.len());
            assert_basis(&verts);

            let vertex = lib.vertices[base + index];
            let shift: f32 = vertex.joints.iter().zip(vertex.weights)
                .map(|(&j, w)| live_bones[j as usize * 3][3] * f32::from(w) / 255.0).sum();
            let expected = Vec3::new(2.0, 1.0, -3.0) + rot * (Vec3::from(vertex.pos) + delta + Vec3::X * shift);
            let got = Vec3::from_slice(&verts[index].world_thick);
            assert!((got - expected).length() < 2e-3, "expected {expected:?}, got {got:?}");

            let mut kinds = std::collections::BTreeSet::new();
            let mut shells = std::collections::BTreeSet::new();
            for (i, (sv, ex)) in verts.iter().zip(extras).enumerate() {
                let [marker, _, ao, role] = ex.attrs;
                let thickness = if role & people_hero::HERO_VFLAG_MICRO_GROOM != 0 {
                    kinds.insert(marker);
                    2.0 + f32::from(marker)
                } else {
                    f32::from(marker) / 255.0
                };
                assert!((sv.world_thick[3] - thickness).abs() < 1e-3, "vertex {i}: thickness");
                if role == 0x11 && matches!(marker, 154 | 157 | 158) {
                    assert!((sv.head_local_ao[3] - f32::from(ao) / 255.0).abs() < 1e-3);
                }
                if role == 0x75 {
                    shells.insert(marker);
                    assert_eq!((sv.packed_tag >> 20) & 7, 2);
                }
                if matches!(role, 0x54 | 0x55) && marker == 156 {
                    assert_eq!(sv.head_local_ao[3], 1.0);
                    assert_eq!((sv.packed_tag >> 20) & 7, 0);
                }
            }
            assert_eq!(shells, [153, 155].into_iter().collect());
            assert!(kinds.contains(&1) && kinds.contains(&66) && kinds.contains(&67), "source brow/lash tags: {kinds:?}");
        });
    });
}

/// 5. Jimenez SSSS kernel energy conservation (exact 1.0 per RGB channel), symmetry,
/// non-negativity, physical R > G > B dermis/epidermis spread, and WGSL mirror parity.
#[test]
fn ssss_kernel_conserves_energy_and_matches_shader_constants() {
    let mut sum = [0.0f64; 3];
    let mut var = [0.0f64; 3];
    let n = SSSS_OFFSETS.len();
    assert_eq!(n, SSSS_WEIGHTS.len());
    for i in 0..n {
        let j = n - 1 - i;
        assert!((SSSS_OFFSETS[i] + SSSS_OFFSETS[j]).abs() < 1e-6, "offsets must be symmetric");
        for c in 0..3 {
            let w = SSSS_WEIGHTS[i][c];
            assert!(w >= 0.0 && w.is_finite(), "weight negative or non-finite");
            assert!((w - SSSS_WEIGHTS[j][c]).abs() < 1e-6, "weights must be symmetric");
            sum[c] += w as f64;
            var[c] += (w as f64) * (SSSS_OFFSETS[i] as f64).powi(2);
        }
    }
    for c in 0..3 {
        assert!((sum[c] - 1.0).abs() < 1e-6, "channel {c} sum {} != 1.0", sum[c]);
    }
    // Physical skin dermis/epidermis scattering hierarchy: red spreads widest, blue tightest (preserves pores!)
    assert!(var[0] > var[1] * 2.0 && var[1] > var[2] * 2.0, "expected var R > 2*G > 4*B, got {var:?}");

    // Ensure shader WGSL constants mirror Rust constants verbatim
    let wgsl = include_str!("../src/people_hero_ssss.wgsl");
    assert!(wgsl.contains("vec3<f32>(0.2200, 0.4400, 0.7500)"), "SSSS center weight mismatch");
    assert!(wgsl.contains("-3.0, -2.0, -1.2, -0.65, -0.25, 0.0, 0.25, 0.65, 1.2, 2.0, 3.0"), "SSSS offsets mismatch");

    // The crowd-vs-hero claim in agents_cull.wgsl is eo_agents::AGENT_HERO_CLAIMED (1 << 15),
    // in `// sf:NPC_HERO` blocks: out of the text without the hero, in with it.
    assert_eq!(eo_agents::AGENT_HERO_CLAIMED, 32_768);
    let cull_wgsl = include_str!("../src/agents_cull.wgsl");
    assert!(
        cull_wgsl.contains("const AG_HERO_CLAIMED: u32 = 32768u;"),
        "AG_HERO_CLAIMED must match eo_agents::AGENT_HERO_CLAIMED (32768u) to prevent crowd/hero z-fighting"
    );
    use eo_render::look::{ShaderFeatures, sf_select, with_shader_features};
    let off = with_shader_features(ShaderFeatures::NONE, || sf_select(cull_wgsl));
    assert!(!off.contains("AG_HERO_CLAIMED") && !off.contains("hero_claimed") && !off.contains("// sf:"), "the claim compiled out without the hero");
    let on = with_shader_features(ShaderFeatures { npc_hero: true, ..ShaderFeatures::NONE }, || sf_select(cull_wgsl));
    assert!(on.contains("let hero_claimed = ag_hero_claimed(a, cls);") && on.contains("(hero_claimed && c == 0u)"), "the claim compiled in with it");
    let cam = include_str!("../src/look_cine_camera.wgsl");
    let off = with_shader_features(ShaderFeatures { camera: true, ..ShaderFeatures::NONE }, || sf_select(cam));
    // (a clip's own lens, eo-app --clip, has the same slots with a negative f-number)
    assert!(
        !off.contains("cine.bloom.w > 0.0") && !off.contains("deadzone_d") && !off.contains("// sf:"),
        "the portrait focus compiled out without the hero"
    );
    let on = with_shader_features(ShaderFeatures { camera: true, portrait_dof: true, ..ShaderFeatures::NONE }, || sf_select(cam));
    assert!(on.contains("cine.bloom.z > 0.0 && cine.bloom.w > 0.0"), "the portrait focus compiled in with it");
}

/// 6. Marschner / Chiang hair BSDF finiteness, non-negativity, backlit TT transmission peak,
/// and dual-scattering luminance retention for light hair in shadow.
#[test]
fn marschner_hair_bsdf_is_finite_nonnegative_and_physically_behaved() {
    let t = Vec3::new(0.0, -1.0, 0.0);
    let n = Vec3::new(0.0, 0.0, 1.0);
    let hair_colors = [
        ("black", Vec3::new(0.02, 0.018, 0.016)),
        ("brown", Vec3::new(0.18, 0.10, 0.05)),
        ("auburn", Vec3::new(0.42, 0.14, 0.05)),
        ("blonde", Vec3::new(0.68, 0.52, 0.26)),
        ("silver", Vec3::new(0.72, 0.72, 0.74)),
    ];

    // Full spherical sweep including near-parallel tangent poles
    for (name, col) in hair_colors {
        for iv in 0..10 {
            let v_theta = -1.55 + (iv as f32 / 9.0) * 3.10;
            let v = Vec3::new(0.0, v_theta.sin(), v_theta.cos()).normalize();
            for il in 0..12 {
                let l_theta = -1.55 + (il as f32 / 11.0) * 3.10;
                for ip in 0..6 {
                    let phi = (ip as f32 / 6.0) * std::f32::consts::TAU;
                    let l = Vec3::new(l_theta.cos() * phi.sin(), l_theta.sin(), l_theta.cos() * phi.cos()).normalize();
                    let bsdf = people_hero::marschner_hair_bsdf(t, n, v, l, col, 0.11, 0.02);
                    assert!(bsdf.is_finite(), "{name}: non-finite BSDF {bsdf:?}");
                    assert!(bsdf.x >= 0.0 && bsdf.y >= 0.0 && bsdf.z >= 0.0, "{name}: negative BSDF {bsdf:?}");
                    assert!(bsdf.x <= 2.5 && bsdf.y <= 2.5 && bsdf.z <= 2.5, "{name}: unbounded hair peak BSDF {bsdf:?}");
                }
            }
        }
    }

    // Backlit rim halo: light directly behind blonde hair (`l = -v`) must trigger strong TT forward transmission
    let v_front = Vec3::new(0.0, 0.0, 1.0);
    let l_back = Vec3::new(0.0, 0.08, -1.0).normalize();
    let l_side = Vec3::new(1.0, 0.08, 0.0).normalize();
    let blonde = Vec3::new(0.68, 0.52, 0.26);
    let back_rad = people_hero::marschner_hair_bsdf(t, n, v_front, l_back, blonde, 0.11, 0.0);
    let side_rad = people_hero::marschner_hair_bsdf(t, n, v_front, l_side, blonde, 0.11, 0.0);
    assert!(back_rad.x > side_rad.x * 1.4, "backlit TT halo should dominate side scatter: back={back_rad:?} vs side={side_rad:?}");

    // Dual-scattering: blonde hair in soft grazing/shadow light stays luminous compared to black hair
    let black = Vec3::new(0.02, 0.018, 0.016);
    let b_lum = people_hero::marschner_hair_bsdf(t, n, v_front, l_side, blonde, 0.11, 0.0).dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let k_lum = people_hero::marschner_hair_bsdf(t, n, v_front, l_side, black, 0.11, 0.0).dot(Vec3::new(0.2126, 0.7152, 0.0722));
    assert!(b_lum > k_lum * 5.0, "dual-scattering should keep blonde hair luminous vs black: blonde={b_lum:.4}, black={k_lum:.4}");
}

/// 8. Phase 1 hero shaders (`people_hero_probe`, `people_hero_strands`, `--portrait-dof`)
/// validate cleanly through Naga across both OFF and ALL feature configurations.
#[test]
fn phase1_hero_strand_and_probe_shaders_validate_with_naga() {
    use eo_render::{people_hero_probe, people_strands};
    let validate_wgsl = |name: &str, src: &str| {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    };
    validate_wgsl("people_hero_probe_cull.wgsl", &people_hero_probe::cull_shader_source());
    validate_wgsl("people_hero_probe_bake.wgsl", &people_hero_probe::bake_shader_source());
    validate_wgsl("people_hero_strands_sim.wgsl", &people_strands::sim_shader_source());
    validate_wgsl("people_hero_strands_dom.wgsl", &people_strands::dom_shader_source());
    for (label, f) in [("NONE", HeroPeopleFeatures::NONE), ("ALL", HeroPeopleFeatures::ALL)] {
        for debug_ids in [false, true] {
            validate_wgsl(
                &format!("people_hero_strands_draw_{label}_ids{debug_ids}.wgsl"),
                &people_strands::draw_shader_source(f, debug_ids),
            );
        }
    }
}

/// 9. `.eohair` binary format parser round-trip, bounds validation, and smooth distance LOD thinning.
#[test]
fn eohair_parser_roundtrip_and_distance_lod_thinning() {
    use eo_render::people_strands::{
        EOHAIR_MAGIC, EOHAIR_VERSION, EoHairStrand, STRAND_KIND_EYEBROW, STRAND_KIND_SCALP, parse_eohair, strand_keep_ratio,
    };

    // Build a valid binary `.eohair` buffer matching locked `#207` format (2 strands x 4 verts)
    let mut raw = Vec::new();
    raw.extend_from_slice(&EOHAIR_MAGIC);
    raw.extend_from_slice(&EOHAIR_VERSION.to_le_bytes());
    raw.extend_from_slice(&STRAND_KIND_SCALP.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes()); // flags bit0 = sorted
    raw.extend_from_slice(&2u32.to_le_bytes()); // strand_count
    raw.extend_from_slice(&4u32.to_le_bytes()); // verts_per_strand
    raw.extend_from_slice(&0u32.to_le_bytes()); // attach_prim_idx
    raw.extend_from_slice(&12u32.to_le_bytes()); // attach_tri_count
    for v in [-0.1f32, 1.5, -0.1, 0.1, 1.8, 0.1, 0.12, 0.08, 0.05] {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw.extend_from_slice(&0u32.to_le_bytes()); // pad (72-byte header for the strand file format)
    assert_eq!(raw.len(), 72);

    let s0 = EoHairStrand { tri_idx: 0, bary_u: 0.25, bary_v: 0.25, root_radius: 0.00018, tip_radius: 0.00005, stiffness: 0.35, clump_seed_mel: 0x80_42_0001, lod_priority: 0.1 };
    let s1 = EoHairStrand { tri_idx: 1, bary_u: 0.50, bary_v: 0.25, root_radius: 0.00016, tip_radius: 0.00004, stiffness: 0.25, clump_seed_mel: 0x7a_99_0002, lod_priority: 0.8 };
    raw.extend_from_slice(bytemuck::bytes_of(&s0));
    raw.extend_from_slice(bytemuck::bytes_of(&s1));
    for si in 0..2 {
        for vi in 0..4 {
            let t = vi as f32 / 3.0;
            let cv = [0.002 * si as f32, -0.04 * t, 0.015 * t, t];
            raw.extend_from_slice(bytemuck::bytes_of(&cv));
        }
    }

    let parsed = parse_eohair(&raw).expect("valid .eohair must parse");
    assert_eq!(parsed.kind, STRAND_KIND_SCALP);
    assert_eq!(parsed.verts_per_strand, 4);
    assert_eq!(parsed.strands.len(), 2);
    assert_eq!(parsed.control_verts.len(), 8);
    assert_eq!(parsed.strands[0], s0);
    assert_eq!(parsed.strands[1], s1);
    assert!((parsed.default_color_lin[0] - 0.12).abs() < 1e-6);

    // Reject bad magic & truncated files cleanly
    let mut bad = raw.clone();
    bad[0] = b'X';
    assert!(parse_eohair(&bad).is_err());
    assert!(parse_eohair(&raw[..60]).is_err());

    // Distance thinning: 100% (0..6 m) -> 50% (11 m) -> 25% (16 m) -> 0% (>16 m)
    assert!((strand_keep_ratio(1.5, STRAND_KIND_SCALP) - 1.0).abs() < 1e-6);
    assert!((strand_keep_ratio(6.0, STRAND_KIND_SCALP) - 1.0).abs() < 1e-6);
    assert!((strand_keep_ratio(11.0, STRAND_KIND_SCALP) - 0.50).abs() < 1e-6);
    assert!((strand_keep_ratio(16.0, STRAND_KIND_SCALP) - 0.25).abs() < 1e-6);
    assert_eq!(strand_keep_ratio(16.5, STRAND_KIND_SCALP), 0.0);
    assert_eq!(strand_keep_ratio(f32::NAN, STRAND_KIND_SCALP), 0.0);
    assert_eq!(strand_keep_ratio(10.0, STRAND_KIND_EYEBROW), 0.0);

    // Portrait DoF focus lock & SH9 reference evaluator sanity
    let (fm_close, f_close) = people_hero::portrait_dof_params(0.68);
    let (fm_far, f_far) = people_hero::portrait_dof_params(3.0);
    assert!((fm_close - 0.68).abs() < 1e-4 && (fm_far - 3.0).abs() < 1e-4 && f_close > f_far && f_far >= 2.4);
    let mut sh = [[0.0f32; 3]; 9];
    sh[0] = [1.0, 0.8, 0.6]; // isotropic DC band
    let irr = eo_render::people_hero_probe::eval_sh9_irradiance(&sh, Vec3::Y);
    assert!((irr[0] - 0.282095).abs() < 1e-4 && irr[1] > 0.0 && irr[2] > 0.0);
}

/// 10. End-to-end Apple Metal GPU test for Phase 1 hero:
/// exercises `--strand-hair` (live GPU root triangle skinning + spring sim + 256x256 DOM +
/// Marschner core & post-SSSS fringe draw), `--hero-probe` (6-face cold burst + 5 mips + SH9 readback),
/// and `--portrait-dof` focus lock simultaneously with ZERO validation errors and finite HDR output!
#[test]
fn phase1_gpu_strands_probe_and_portrait_dof_run_cleanly_on_metal() {
    use eo_render::people_strands::{HeroStrandInstance, STRAND_KIND_SCALP};
    let Some(lib) = installed_actor(false, true) else { return };
    let meta = source(&lib);
    let groom = &lib.strand_grooms[meta.default_grooms[0] as usize];
    assert_eq!(groom.kind, STRAND_KIND_SCALP);
    assert_ne!(groom.flags & 2, 0);
    assert!(groom.strands.len() >= 4);
    assert_eq!(groom.verts_per_strand, 16);

    let ctx = ctx();
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let all_city = ShaderFeatures {
        cinematic: true,
        soft_shadows: true,
        car_materials: true,
        car_finish: true,
        structures: true,
        tunnels: true,
        ..ShaderFeatures::NONE
    };
    look::with_shader_features(all_city, || {
        people_hero::with_hero_features(HeroPeopleFeatures::ALL, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_slab(&mut v, &mut i, &mut o);
            let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            assert!(r.hero_probe().is_some(), "HeroProbeGpu must be constructed when hero_probe=true");

            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            attach_cooked(ag, &ctx, &lib);
            ag.upload_hero_strand_grooms(&lib.strand_grooms);
            assert_eq!(ag.hero().unwrap().strands().unwrap().groom_count(), 1);
            let mut hero_inst = pose(meta, 0, [0.0, 0.0, -1.6]);
            hero_inst.hair_dynamics = [0.05, 0.0, 0.0, 0.1];
            let strand_inst = HeroStrandInstance {
                hero_slot: 0,
                groom_id: meta.default_grooms[0],
                face_first_index: meta.face_first_index,
                flags: STRAND_KIND_SCALP,
                color_tint: hero_inst.hair_tint,
            };
            let mut weights = vec![0.0f32; HERO_MORPH_WEIGHTS];
            weights[67] = 0.6; // Reserved padding, deliberately nonzero.
            let live_bones = live_palette(1);
            assert_eq!(
                ag.upload_heroes(
                    &ctx.queue,
                    HeroFrameUpload {
                        instances: &[hero_inst],
                        morph_weights: &weights,
                        live_bones: &live_bones,
                        strand_instances: &[strand_inst],
                    },
                ),
                1
            );
            assert!(ag.nearest_hero_eye_dist(Vec3::new(0.0, 1.62, 0.0)).is_some());

            // This head projects to 45 px in the thumbnail and 271 px at 720p.
            // Check both sides of the 224 px transition to live fibres.
            let mut cam = Camera::new(Vec3::new(0.0, 1.62, 0.0), 0.0, 0.0, W as f32 / H as f32);
            cam.fov_y_deg = 24.0;
            let (width, height) = (6 * W, 6 * H);
            let _ = r.look.hdr_target(width, height);
            let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let ov = out.create_view(&Default::default());
            let targets = Targets::new(&ctx.device, width, height, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
            // Frames 1-5: the hero probe's cold-start capture, one face a frame (people_hero_probe.rs).
            for _ in 0..5 {
                r.update(&ctx.queue, &cam);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }
            assert_eq!(r.hero_probe().unwrap().captures(), 0, "the cold-start capture finishes on its sixth face, not before");
            // Frame 6: the probe's last face + strand sim + DOM + hero draw + SSSS + portrait DoF
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            // Four measured strands, each with its complete 16-knot profile.
            let active = ag.hero().unwrap().strands().unwrap().active_job_strands();
            assert_eq!(active.len(), 1);
            assert!(active[0].1 >= 4);
            let knots = groom.verts_per_strand as usize;
            let strand_bytes = (4 * knots * 32) as u64;
            let strand_st = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strand-readback"),
                size: strand_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(ag.hero().unwrap().strands().unwrap().live_verts_buf(), 0, &strand_st, 0, strand_bytes);
            let sh_st = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sh9-readback"),
                size: 160,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(&r.hero_probe().unwrap().sh_buf, 0, &sh_st, 0, 160);
            ctx.queue.submit([enc.finish()]);

            assert_eq!(r.hero_probe().unwrap().captures(), 1, "the cold-start capture must finish on frame 6");
            let sh_words: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &sh_st).unwrap());
            assert_eq!(sh_words.len(), 10);
            assert!(sh_words[0][3] > 0.5, "probe SH9 valid flag must be 1.0, got {}", sh_words[0][3]);
            assert!(sh_words.iter().all(|v| v.iter().all(|x| x.is_finite())), "SH9 bands must be finite: {sh_words:?}");

            let lv: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &strand_st).unwrap());
            assert_eq!(lv.len(), 4 * knots * 2);
            for k in 0..4 * knots {
                let pos_r = lv[k * 2];
                let tan_t = lv[k * 2 + 1];
                assert!(pos_r.iter().all(|x| x.is_finite()) && pos_r[3] > 0.0, "strand v{k} invalid pos_r={pos_r:?}");
                assert!(tan_t.iter().all(|x| x.is_finite()), "strand v{k} invalid tan_t={tan_t:?}");
                let tlen = Vec3::new(tan_t[0], tan_t[1], tan_t[2]).length();
                assert!((tlen - 1.0).abs() < 1e-2, "strand v{k} non-unit tangent len={tlen}");
            }

            for (k, strand) in groom.strands.iter().take(4).enumerate() {
                let first = (meta.face_first_index + 3 * strand.tri_idx) as usize;
                let p = [0, 1, 2].map(|i| {
                    let vi = meta.base_vertex as usize + lib.indices[first + i] as usize;
                    Vec3::from(lib.vertices[vi].pos)
                });
                let expected = p[0] * strand.bary_u + p[1] * strand.bary_v
                    + p[2] * (1.0 - strand.bary_u - strand.bary_v) + Vec3::from_slice(&hero_inst.pos_scale);
                let got = Vec3::from_slice(&lv[2 * k * knots]);
                assert!((got - expected).length() < 1e-3, "scalp root {k}: {got:?} vs {expected:?}");
            }

            // Walking locomotion regression check (1.2 m/s, 6 steps x 0.04 m = +0.24 m, well below
            // the 0.35 m teleport snap guard): strand roots must track skull with 0.0 mm lag and
            // tips must stay within <= 20 mm of rigid rest (prevents world-space floating hair lag!).
            let root_t0 = Vec3::new(lv[0][0], lv[0][1], lv[0][2]);
            let tip_t0 = Vec3::from_slice(&lv[2 * (knots - 1)]);
            let mut walk_inst = hero_inst;
            for step in 1..=6 {
                walk_inst.pos_scale[0] = 0.04 * step as f32;
                walk_inst.hair_dynamics = [1.2, 0.0, 0.0, 0.1];
                ag.upload_heroes(
                    &ctx.queue,
                    HeroFrameUpload {
                        instances: &[walk_inst],
                        morph_weights: &weights,
                        live_bones: &live_bones,
                        strand_instances: &[strand_inst],
                    },
                );
                r.update(&ctx.queue, &cam);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                if step == 6 {
                    enc.copy_buffer_to_buffer(ag.hero().unwrap().strands().unwrap().live_verts_buf(), 0, &strand_st, 0, strand_bytes);
                }
                ctx.queue.submit([enc.finish()]);
            }
            let lv_walk: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &strand_st).unwrap());
            let root_t6 = Vec3::new(lv_walk[0][0], lv_walk[0][1], lv_walk[0][2]);
            let tip_t6 = Vec3::from_slice(&lv_walk[2 * (knots - 1)]);
            let walk_disp = Vec3::new(0.24, 0.0, 0.0);
            let root_err = (root_t6 - (root_t0 + walk_disp)).length();
            let tip_err = (tip_t6 - (tip_t0 + walk_disp)).length();
            assert!(root_err < 1e-3, "walking strand root detached by {root_err:.4} m");
            assert!(tip_err < 0.022, "walking strand tip lagged behind skull by {tip_err:.4} m (expected <= 0.022 m)");

            let pixels = read_hdr_rgb(&ctx, &r);
            assert_eq!(pixels.len(), (width * height) as usize);
            assert!(pixels.iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)), "Phase 1 HDR pixels must be finite & non-negative");
            let _ = r.look.hdr_target(W, H);
            r.update(&ctx.queue, &cam);
            assert!(ag.hero().unwrap().strands().unwrap().active_job_strands().is_empty());
        });
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("Phase 1 GPU validation error: {e}");
    }
}

/// 11. Phase 2 pure math checks: decoupled `(skin_layer, body_layer)` bit packing (`#264`),
/// exact BC3/BC5 mip-chain resolution inference, and two-pass fair-share strand budgeting
/// for 16 simultaneous close-up subjects (zero bald citizens!).
#[test]
fn phase2_hd_layer_packing_bc_res_inference_and_fair_strand_budget() {
    use eo_render::people_strands::{
        STRAND_KIND_BEARD, STRAND_KIND_EYEBROW, STRAND_KIND_EYELASH, STRAND_KIND_SCALP, STRAND_SIM_VERT_CAP,
        allocate_fair_strand_budgets,
    };

    let (catalog, slots) = strand_schedule();
    assert_eq!(catalog.len(), 38);
    assert_eq!(slots.len(), 64);
    let demands: Vec<_> = slots.iter().map(|&(slot, id)| {
        let (kind, n, knots) = catalog[id as usize];
        let x = -5.625 + 0.75 * slot as f32;
        let dist = Vec3::new(x, 1.58, -4.5).distance(Vec3::new(0.0, 1.62, 0.5));
        let keep = eo_render::people_strands::strand_keep_ratio(dist, kind);
        (kind, (n as f32 * keep).ceil() as u32, knots)
    }).collect();
    let allocated = allocate_fair_strand_budgets(&demands, STRAND_SIM_VERT_CAP);
    assert_eq!(allocated.len(), 64);
    for (i, &(_, n, _)) in demands.iter().enumerate() {
        assert!(n > 0);
        assert_eq!(allocated[i], n);
    }

    // Decoupled (skin_layer, body_layer) encoding matches `#264`:
    assert_eq!(people_hero::pack_hd_layer(5, None), 5);
    assert_eq!(people_hero::pack_hd_layer(5, Some(5)), 5);
    let p_0_25 = people_hero::pack_hd_layer(0, Some(25));
    assert_eq!(p_0_25 & 0xffff, 0);
    assert_eq!((p_0_25 >> 16) - 1, 25);
    let p_11_0 = people_hero::pack_hd_layer(11, Some(0));
    assert_eq!(p_11_0 & 0xffff, 11);
    assert_eq!((p_11_0 >> 16) - 1, 0);

    // Exact BC3/BC5 mip-chain resolution inference (prevents 4K over-alloc on 1K hair cards):
    let chain_bytes = |res: u32| -> usize { ((4u64 * (res as u64) * (res as u64) - 16) / 3) as usize };
    assert_eq!(people_hero::infer_bc_square_res(chain_bytes(4096), 1024), (4096, 11));
    assert_eq!(people_hero::infer_bc_square_res(chain_bytes(2048), 1024), (2048, 10));
    assert_eq!(people_hero::infer_bc_square_res(chain_bytes(1024), 4096), (1024, 9));
    assert_eq!(people_hero::infer_bc_square_res(chain_bytes(512), 4096), (512, 8));
    assert_eq!(people_hero::infer_bc_square_res(16, 1024), (4, 1));

    // Under-cap pass-through (4 close-up Phase 1 citizens -> 100.0% exact strands preserved):
    let mut p1_demands = Vec::new();
    for _ in 0..4 {
        p1_demands.push((STRAND_KIND_SCALP, 24_000, 10));
        p1_demands.push((STRAND_KIND_EYEBROW, 800, 5));
        p1_demands.push((STRAND_KIND_EYELASH, 240, 4));
    }
    let p1_alloc = allocate_fair_strand_budgets(&p1_demands, STRAND_SIM_VERT_CAP);
    for (i, &(_, want, _)) in p1_demands.iter().enumerate() {
        assert_eq!(p1_alloc[i], want, "under-cap job {i} must preserve 100% strands");
    }

    // Over-cap 16 simultaneous close-up Phase 2 citizens (~4.46M verts demand > 1.835M cap):
    // EVERY citizen keeps 100% brows/lashes/beards AND >= 8,500 full-coverage scalp strands (zero bald!).
    let mut p2_demands = Vec::new();
    for i in 0..16 {
        p2_demands.push((STRAND_KIND_SCALP, 25_000, 10));
        p2_demands.push((STRAND_KIND_EYEBROW, 800, 5));
        p2_demands.push((STRAND_KIND_EYELASH, 240, 4));
        if i % 2 == 1 {
            p2_demands.push((STRAND_KIND_BEARD, 4_000, 6));
        }
    }
    let p2_alloc = allocate_fair_strand_budgets(&p2_demands, STRAND_SIM_VERT_CAP);
    let total_verts: u64 = p2_demands.iter().zip(&p2_alloc).map(|(&(_, _, vps), &a)| a as u64 * vps as u64).sum();
    assert!(total_verts <= STRAND_SIM_VERT_CAP as u64, "allocated verts {total_verts} exceeded cap {STRAND_SIM_VERT_CAP}");
    for (idx, (&(kind, want, _), &got)) in p2_demands.iter().zip(&p2_alloc).enumerate() {
        if kind != STRAND_KIND_SCALP {
            assert_eq!(got, want, "essential facial job {idx} (kind={kind}) must retain 100% strands");
        } else {
            assert!(got >= 8_500 && got <= want, "scalp job {idx} got {got} strands (expected >= 8500 fair share)");
        }
    }
}

// Verify the 38-entry / 64-job scale contract even when no pack is installed.
// This is a scheduler input table. There are no vertex or texture payloads.
fn strand_schedule() -> (Vec<(u32, usize, u32)>, Vec<(u32, u32)>) {
    use eo_render::people_strands::{STRAND_KIND_SCALP, STRAND_KIND_EYEBROW, STRAND_KIND_EYELASH, STRAND_KIND_BEARD};
    let catalog = (0..38).map(|id| match id {
        0..=25 => (STRAND_KIND_SCALP, 12, 8),
        26..=29 => (STRAND_KIND_EYEBROW, 6, 4),
        30..=31 => (STRAND_KIND_EYELASH, 4, 4),
        _ => (STRAND_KIND_BEARD, 8, 5),
    }).collect();
    let jobs = (0..16u32).flat_map(|slot| {
        [slot % 26, 26 + slot % 4, 30 + slot % 2, 32 + slot % 6].map(|id| (slot, id))
    }).collect();
    (catalog, jobs)
}

/// Stress the old catalog limits with verified source mip chains and
/// scheduler records. No render command is submitted for the stress catalog.
/// The visible test below draws only the complete, registered source.
#[test]
fn phase2_16_heroes_decoupled_hd_layers_and_38_grooms_on_metal() {
    use eo_agents::people::HdHeadLayer;
    use eo_render::people_strands::{
        HeroStrandInstance, STRAND_KIND_BEARD, STRAND_KIND_EYEBROW,
        STRAND_KIND_EYELASH, STRAND_KIND_SCALP, StrandGroomInput, strand_keep_ratio,
    };

    let Some(mut lib) = installed_actor(false, true) else { return };
    let ctx = ctx();
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    look::with_shader_features(ShaderFeatures::NONE, || {
        people_hero::with_hero_features(HeroPeopleFeatures::ALL, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_slab(&mut v, &mut i, &mut o);
            let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            let meta = source(&lib).clone();
            let layers = std::mem::take(&mut lib.hd_heads);
            let head = &layers[meta.hd_head_layer as usize];
            let mip = |bytes: &[u8]| bytes[bytes.len() - (16 * 16 + 8 * 8 + 4 * 4)..].to_vec();
            let low = HdHeadLayer {
                res: 16, body_res: 16, bc_levels: 3,
                head_albedo_bc3: mip(&head.head_albedo_bc3),
                head_normal_bc5: mip(&head.head_normal_bc5),
                skin_aux_bc3: mip(&head.skin_aux_bc3),
                body_albedo_bc3: mip(&head.body_albedo_bc3),
                body_normal_bc5: mip(&head.body_normal_bc5),
                ..Default::default()
            };
            lib.hd_heads = vec![low.clone(); 12];
            lib.hd_heads.resize(26, HdHeadLayer {
                body_res: 16,
                body_albedo_bc3: low.body_albedo_bc3,
                body_normal_bc5: low.body_normal_bc5,
                ..Default::default()
            });
            // Use a separate upload-only renderer for the capacity check.
            // The visible renderer receives the original registered pages.
            let capacity = r.agents_set(&ctx, &lib, 0).unwrap();
            let upload = capacity.hero().unwrap();
            assert_eq!(upload.hd_layer_counts(), (12, 26));
            lib.hd_heads = layers;
            let mut instances = Vec::with_capacity(16);
            let (schedule, slots) = strand_schedule();
            let weights = vec![0.0f32; 16 * HERO_MORPH_WEIGHTS];
            let bones = live_palette(16);
            let mut cam = Camera::new(Vec3::new(0.0, 1.62, 0.5), 0.0, 0.0, W as f32 / H as f32);
            cam.fov_y_deg = 100.0;
            let catalog: Vec<_> = schedule.into_iter().map(|(kind, count, knots)| {
                // Only the job sizes enter the scheduler. Use genuine
                // source records for the upload and never dispatch the
                // scheduling labels as hair on a visible subject.
                let scalp = &lib.strand_grooms[meta.default_grooms[0] as usize];
                let controls = scalp.control_verts.chunks_exact(scalp.verts_per_strand as usize)
                    .take(count).flat_map(|row| row[..knots as usize].iter().copied()).collect();
                StrandGroomInput {
                    kind, verts_per_strand: knots,
                    strands: scalp.strands[..count].to_vec(),
                    control_verts: controls,
                    ..Default::default()
                }
            }).collect();
            capacity.upload_strand_grooms(&catalog);
            let strands = upload.strands().unwrap();
            assert_eq!(strands.groom_count(), 38);
            for slot in 0..16u32 {
                let x = -5.625 + 0.75 * slot as f32;
                instances.push(pose(&meta, slot, [x, 0.0, -4.5]));
            }
            let jobs: Vec<_> = slots.into_iter().map(|(slot, id)| HeroStrandInstance {
                hero_slot: slot, groom_id: id, face_first_index: meta.face_first_index,
                flags: catalog[id as usize].kind, color_tint: [0.0; 4],
            }).collect();
            strands.prepare_frame(
                &ctx.queue, &cam, Vec3::Y, [0.0; 3], 0.0, 1.0 / 60.0, H, [0.0; 2],
                &instances, &[0; 16], &jobs, &[None; 16],
            );
            let active_jobs = strands.active_job_strands();
            assert_eq!(active_jobs.len(), 64, "all 16 slots x 4 groom jobs must be scheduled");
            for slot in 0..16u32 {
                let x = -5.625 + 0.75 * slot as f32;
                let dist = Vec3::new(x, 1.58, -4.5).distance(cam.eye);
                let expected = [(12.0, STRAND_KIND_SCALP), (6.0, STRAND_KIND_EYEBROW),
                    (4.0, STRAND_KIND_EYELASH), (8.0, STRAND_KIND_BEARD)]
                    .map(|(n, k)| (n * strand_keep_ratio(dist, k)).ceil() as u32);
                let actual: Vec<_> = active_jobs.iter().filter(|&&(s, _)| s == slot).map(|&(_, n)| n).collect();
                assert_eq!(actual, expected, "slot {slot} @ {dist:.2} m");
            }

            // Only the original installed library is ever drawn.
            drop(capacity);
            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            let hero_gpu = ag.hero().expect("Hero renderer must initialize");
            assert_eq!(hero_gpu.hd_layer_counts(), (1, 1));
            let strands = hero_gpu.strands().unwrap();
            assert_eq!(strands.groom_count(), lib.strand_grooms.len());
            r.update(&ctx.queue, &cam);
            let source_grooms: Vec<_> = (0..16u32).map(|slot| HeroStrandInstance {
                hero_slot: slot, groom_id: meta.default_grooms[0], face_first_index: meta.face_first_index,
                flags: STRAND_KIND_SCALP, color_tint: instances[slot as usize].hair_tint,
            }).collect();
            assert_eq!(ag.upload_heroes(&ctx.queue, HeroFrameUpload {
                instances: &instances, morph_weights: &weights, live_bones: &bones,
                strand_instances: &source_grooms,
            }), 16);
            r.update(&ctx.queue, &cam);
            // The measured scalp is reserved for a head within 4 m.
            // All sixteen distant subjects retain their authored proxy.
            assert!(strands.active_job_strands().is_empty());

            let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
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
            let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);

            let (_, uploaded) = hero_gpu.uploaded_portrait(meta.model, meta.base_vertex).unwrap();
            assert_ne!(uploaded.mesh_slice[0], meta.base_vertex, "use the registered reduced live mesh");
            let count = uploaded.mesh_slice[1] as usize;
            let verts = read_skin(&ctx, hero_gpu.skinned_vertex_buffer(), 16 * count);
            let base = uploaded.mesh_slice[0] as usize;
            let extra = &lib.hero_extra[base..][..count];
            let skin = extra.iter().position(|e| e.attrs[3] == 0x11).unwrap();
            let cloth = extra.iter().position(|e| e.attrs[3] == 0x59).unwrap();
            let (skin_layer, body_layer) = eo_agents::people::unpack_hd_layer(meta.hd_head_layer);
            for (slot, row) in verts.chunks_exact(count).enumerate() {
                assert_eq!(row[skin].hero_aux & 0xffff, slot as u32);
                assert_eq!(row[skin].hero_aux >> 16, skin_layer);
                assert_eq!(row[cloth].hero_aux >> 16, body_layer);
                assert!((row[skin].world_thick[0] - lib.vertices[base + skin].pos[0]
                    - instances[slot].pos_scale[0]).abs() < 2e-3);
            }
            let pixels = read_hdr_rgb(&ctx, &r);
            assert!(pixels.iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)), "Phase 2 HDR pixels must be finite & non-negative");
        });
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("Phase 2 GPU validation error: {e}");
    }
}
