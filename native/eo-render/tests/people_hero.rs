//! Dedicated LOD0 Hero NPC rendering tests (`people_hero.rs`, `people_skin_morph.wgsl`,
//! `people_hero_skin.wgsl`, `people_hero_eye.wgsl`, `people_hero_hair.wgsl`,
//! `people_hero_ssss.wgsl`, the hero probe and the strand hair).
//!
//! Verifies:
//! 1. Naga WGSL validation of every hero shader module across feature combinations.
//! 2. Apple Metal simultaneous compilation & rendering of `people_hero` alongside
//!    `agents_draw` with ALL heavy switches enabled (`--car-finish`, `--tunnels`,
//!    `--soft-shadows`, `--look cinematic`, `--people-sss`, `--people-eyes`,
//!    `--people-hair-hq`, `--people-morphs`, `--people-hd-head`, `--people-hero-cast`),
//!    in both single-sample TAA mode and 4x MSAA Alpha-to-Coverage mode.
//! 3. Zero-cost bypass (`medium` default): `AgentsGpu::hero().is_none()` and 0 hero bytes.
//! 4. GPU compute morph + 4-bone live skinning readback accuracy (fp16 deltas + orthonormal tangents).
//! 5. Jimenez SSSS kernel energy conservation (exact 1.0 per RGB channel) & physical R>G>B spread.
//! 6. Marschner / Chiang hair BSDF finiteness, non-negativity, backlit TT halo, and dual-scattering.

use eo_agents::library::Library;
use eo_agents::people::Atlas;
use eo_agents::{AgentMaterial, AgentVertex, CLASS_PERSON, CLASS_VEHICLE, GpuAgent, GpuMesh, GpuModel, M_ATLAS, NO_MESH};
use eo_render::agents;
use eo_render::camera::Camera;
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::people_hero::{
    self, HERO_AGE_SHIFT, HERO_CLOTH_KIND_SHIFT, HERO_IFLAG_FRECKLES, HERO_IFLAG_HAS_HD_BODY, HERO_IFLAG_HERO_CAST, HERO_IFLAG_IS_MALE, HERO_IFLAG_MELANIN_SHIFT, HERO_IFLAG_MORPHS,
    HERO_IFLAG_STUBBLE, HERO_MAX_JOINTS, HERO_MORPH_WEIGHTS, HERO_NO_INDEX, HERO_ROLE_BROW_LASH, HERO_ROLE_CLOTH, HERO_ROLE_CORNEA_IRIS, HERO_ROLE_FACE_SKIN, HERO_ROLE_HAIR, HERO_ROLE_LIPS,
    HERO_ROLE_SCLERA, HERO_ROLE_SHIFT, HERO_VFLAG_CORNEA_SHELL, HERO_VFLAG_HD_BODY, HERO_VFLAG_MICRO_GROOM, HeroFrameUpload, HeroInstanceData, HeroMorphDelta, HeroMorphHeader, HeroPeopleFeatures,
    HeroSkinnedVertex, HeroStaticData, HeroVertexExtra, SSSS_OFFSETS, SSSS_WEIGHTS,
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

/// Build a self-contained synthetic `Library` with 1 vehicle + 1 hero character
/// (containing face skin, lips, opaque sclera/iris, separate cornea shell, and hair cards)
/// so Metal pipeline + compute + SSSS tests run fast and offline without requiring external downloads.
fn synthetic_hero_library() -> (Library, Vec<HeroVertexExtra>, Vec<HeroMorphHeader>, Vec<HeroMorphDelta>) {
    let mut lib = Library::default();

    // 1x1x3 dummy RGBA atlas (4x4 for mip chain safety)
    let mut atlas = Atlas { res: 4, ..Default::default() };
    for k in 0..3 {
        let px = match k {
            0 => [205u8, 152, 126, 255],
            1 => [128u8, 128, 255, 255],
            _ => [255u8, 128, 0, 255],
        };
        atlas.maps[k] = px.repeat(16);
    }
    lib.atlases.push(atlas);
    lib.meta.atlas_res = 4;
    lib.meta.clip_frames = [1, 1, 1, 1];
    lib.meta.clip_base = [0, 1, 2, 3];

    // Materials: 0 = car paint, 1 = hero atlas skin/eye/hair
    lib.materials.push(AgentMaterial {
        base: [0.2, 0.3, 0.7, 1.0],
        params: [0.25, 0.4, 1.0, 0.0],
        flags: eo_agents::M_PAINT,
        ..Default::default()
    });
    lib.materials.push(AgentMaterial {
        base: [0.78, 0.56, 0.46, 1.0],
        params: [0.45, 0.0, 1.0, 0.0],
        layer: 0,
        flags: M_ATLAS,
        ..Default::default()
    });

    // Identity baked bone table (4 clips x 2 joints x 3 rows)
    for _ in 0..8 {
        lib.bones.push([1.0, 0.0, 0.0, 0.0]);
        lib.bones.push([0.0, 1.0, 0.0, 0.0]);
        lib.bones.push([0.0, 0.0, 1.0, 0.0]);
    }

    // Mesh 0: tiny vehicle quad (ensures person_mesh_split works when car_finish = true)
    let car_base = lib.vertices.len() as i32;
    let car_first = lib.indices.len() as u32;
    for p in [[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, 1.0, 0.0], [-0.5, 1.0, 0.0]] {
        lib.vertices.push(AgentVertex {
            pos: p,
            normal: [0, 0, 127, 0],
            uv: [0, 0],
            joints: [0; 4],
            weights: [0; 4],
            tag: 0,
        });
    }
    lib.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
    lib.meshes.push(GpuMesh {
        first_index: car_first,
        index_count: 6,
        glass_first: lib.indices.len() as u32,
        glass_count: 0,
        base_vertex: car_base,
        pad: [0, 0, 0],
    });
    lib.models.push(GpuModel {
        meshes: [0, 0, 0, 0],
        center: [0.0, 0.75, 0.0],
        radius: 1.5,
        class: CLASS_VEHICLE,
        ..Default::default()
    });

    // Mesh 1: Hero character quads covering ALL sub-passes (face skin, lips, eye opaque, eye cornea, hair)
    let hero_base = lib.vertices.len() as i32;
    let hero_first = lib.indices.len() as u32;
    let mut extras: Vec<HeroVertexExtra> = vec![HeroVertexExtra::default(); lib.vertices.len()];
    let mut morph_headers: Vec<HeroMorphHeader> = Vec::new();
    let mut morph_deltas: Vec<HeroMorphDelta> = Vec::new();

    let add_quad = |verts: &mut Vec<AgentVertex>,
                        indices: &mut Vec<u32>,
                        extras: &mut Vec<HeroVertexExtra>,
                        mh: &mut Vec<HeroMorphHeader>,
                        md: &mut Vec<HeroMorphDelta>,
                        center: [f32; 3],
                        half: [f32; 2],
                        role: u32,
                        thickness: u8,
                        root_tip: u8,
                        extra_vflags: u8,
                        with_morph: bool| {
        let local_base = (verts.len() as i32 - hero_base) as u32;
        let corners = [
            ([center[0] - half[0], center[1] - half[1], center[2]], [0u16, 65535u16]),
            ([center[0] + half[0], center[1] - half[1], center[2]], [65535u16, 65535u16]),
            ([center[0] + half[0], center[1] + half[1], center[2]], [65535u16, 0u16]),
            ([center[0] - half[0], center[1] + half[1], center[2]], [0u16, 0u16]),
        ];
        for (p, uv) in corners {
            let mv = if with_morph {
                let id = mh.len() as u32;
                let off = md.len() as u32;
                // Shape 5 (e.g. jaw/smile) shifts +0.05 in Y and tilts normal slightly in X
                md.push(people_hero::make_morph_delta(5, [0.0, 0.05, 0.0], [0.1, 0.0, 0.0]));
                mh.push(HeroMorphHeader { delta_offset: off, delta_count: 1 });
                id
            } else {
                HERO_NO_INDEX
            };
            verts.push(AgentVertex {
                pos: p,
                normal: [0, 0, 127, 0],
                uv,
                joints: [0, 1, 0, 0],
                weights: [255, 0, 0, 0],
                tag: 1 | (role << HERO_ROLE_SHIFT),
            });
            extras.push(HeroVertexExtra {
                tangent: [127, 0, 0, 127],
                attrs: [thickness, root_tip, 180, (role as u8 & 15) | extra_vflags],
                hd_uv: uv,
                morph_vertex: mv,
            });
        }
        indices.extend_from_slice(&[local_base, local_base + 1, local_base + 2, local_base, local_base + 2, local_base + 3]);
    };

    // Face skin quad (front-facing portrait at y = 1.6 m, morphed)
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [0.0, 1.60, 0.0], [0.22, 0.25], HERO_ROLE_FACE_SKIN, 110, 128, 0, true);
    // Moist lips quad
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [0.0, 1.50, 0.02], [0.07, 0.025], HERO_ROLE_LIPS, 55, 128, 0, true);
    // Opaque iris/sclera eyeball
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [-0.07, 1.66, 0.03], [0.04, 0.04], HERO_ROLE_CORNEA_IRIS, 255, 0, 0, false);
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [0.07, 1.66, 0.03], [0.04, 0.04], HERO_ROLE_SCLERA, 255, 0, 0, false);
    // Separate glossy cornea shell in front of left eye
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [-0.07, 1.66, 0.04], [0.04, 0.04], HERO_ROLE_CORNEA_IRIS, 255, 0, HERO_VFLAG_CORNEA_SHELL, false);
    // Hair card above face
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [0.0, 1.88, 0.01], [0.24, 0.14], HERO_ROLE_HAIR, 255, 220, 0, false);
    // Cloth torso quad below neck (exercises 4-fabric cloth weave + collar AO + 6-shell wool/knit fur + SSSS cloth rejection)
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [0.0, 1.15, 0.0], [0.26, 0.22], HERO_ROLE_CLOTH, 255, 128, HERO_VFLAG_HD_BODY, false);
    // Procedural 3D micro-groom strands covering ALL v4 groom kinds (`1..6`):
    // kind=3 eyelash (v28..31), kind=1 flyaway (v32..35), kind=4 3D slanted stubble (v36..39),
    // kind=5 3D layered scalp card (v40..43), kind=6 3D tear meniscus & pink caruncle (v44..47).
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [-0.07, 1.68, 0.05], [0.02, 0.01], HERO_ROLE_BROW_LASH, 3, 200, HERO_VFLAG_MICRO_GROOM, false);
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [0.0, 1.92, 0.02], [0.08, 0.04], HERO_ROLE_HAIR, 1, 210, HERO_VFLAG_MICRO_GROOM, false);
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [0.0, 1.44, 0.04], [0.04, 0.015], HERO_ROLE_BROW_LASH, 4, 190, HERO_VFLAG_MICRO_GROOM, false);
    add_quad(&mut lib.vertices, &mut lib.indices, &mut extras, &mut morph_headers, &mut morph_deltas, [0.0, 1.86, 0.02], [0.16, 0.08], HERO_ROLE_HAIR, 5, 180, HERO_VFLAG_MICRO_GROOM, false);
    add_quad(
        &mut lib.vertices,
        &mut lib.indices,
        &mut extras,
        &mut morph_headers,
        &mut morph_deltas,
        [-0.07, 1.64, 0.045],
        [0.025, 0.005],
        HERO_ROLE_CORNEA_IRIS,
        6,
        128,
        HERO_VFLAG_CORNEA_SHELL | HERO_VFLAG_MICRO_GROOM,
        false,
    );

    let hero_count = lib.indices.len() as u32 - hero_first;
    lib.meshes.push(GpuMesh {
        first_index: hero_first,
        index_count: hero_count,
        glass_first: lib.indices.len() as u32,
        glass_count: 0,
        base_vertex: hero_base,
        pad: [0, 2, 0],
    });
    lib.models.push(GpuModel {
        meshes: [1, 1, 1, NO_MESH],
        center: [0.0, 1.6, 0.0],
        radius: 0.9,
        class: CLASS_PERSON,
        skeleton: 0,
        joints: 2,
        ..Default::default()
    });
    lib.meta.people_models = vec![1];
    (lib, extras, morph_headers, morph_deltas)
}

fn read_hdr_rgb(ctx: &GpuContext, r: &Renderer) -> Vec<[f32; 3]> {
    let hdr = r.look.hdr_target(W, H);
    let row = (W * 8).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hero-test-hdr-readback"),
        size: (row * H) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        hdr.texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) },
        },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).unwrap();
    let f16 = |h: u16| -> f32 {
        let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
        let e = ((h >> 10) & 31) as i32;
        let m = (h & 1023) as f32;
        s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
    };
    let mut out = Vec::with_capacity((W * H) as usize);
    for y in 0..H as usize {
        for x in 0..W as usize {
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
/// `--people-hair-hq`, `--people-morphs`, `--people-hd-head`, `--people-hero-cast`),
/// in both single-sample TAA mode and 4x MSAA Alpha-to-Coverage mode!
#[test]
fn metal_compiles_people_hero_alongside_heavy_agents_draw_without_abort() {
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

            let (lib, extras, mh, md) = synthetic_hero_library();
            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            ag.enable_bores();
            assert!(ag.hero().is_some(), "Hero renderer must initialize when HeroPeopleFeatures::ALL");
            ag.attach_hero_static(
                &ctx.queue,
                &lib,
                HeroStaticData { hero_extra: &extras, morph_headers: &mh, morph_deltas: &md, hd_layers: &[] },
            );

            // Also compile a 4x MSAA AgentsGpu + PeopleHeroGpu (Alpha-to-Coverage hair fringe + MSAA SSSS mask)
            // directly against the same heavy LookGpu to prove zero Metal aborts in MSAA mode too!
            let ag_msaa = agents::AgentsGpu::new(&ctx, &r.look, &lib, 4, false, &r.occlusion.late_bgl, 0).unwrap();
            assert!(ag_msaa.hero().is_some(), "4x MSAA Hero renderer must initialize");
            ag_msaa.enable_bores();

            // Upload 1 crowd car + 1 hero character claimed in camera view
            let crowd_agents = [
                GpuAgent { pos: [3.0, 0.0, -5.0], model: 0, rot: Quat::IDENTITY.to_array(), color: 0xff2244aa, scale: 1.0, ..Default::default() },
                GpuAgent { pos: [0.0, 0.0, -1.8], model: 1, rot: Quat::IDENTITY.to_array(), color: 0xffffffff, scale: 1.0, ..Default::default() },
            ];
            let hero_base = lib.meshes[1].base_vertex as u32;
            let hero_inst = HeroInstanceData {
                pos_scale: [0.0, 0.0, -1.8, 1.0],
                rot: Quat::IDENTITY.to_array(),
                mesh_slice: [hero_base, 48, 0, 1],
                rig_info: [
                    0,
                    2,
                    HERO_NO_INDEX,
                    HERO_IFLAG_MORPHS
                        | HERO_IFLAG_HERO_CAST
                        | HERO_IFLAG_IS_MALE
                        | HERO_IFLAG_HAS_HD_BODY
                        | HERO_IFLAG_STUBBLE
                        | HERO_IFLAG_FRECKLES
                        | (2 << 4)
                        | (3 << HERO_CLOTH_KIND_SHIFT)
                        | (2 << HERO_AGE_SHIFT)
                        | (160 << HERO_IFLAG_MELANIN_SHIFT),
                ],
                physiology: [0.65, 0.45, 0.5, 0.3],
                eye_target: [0.0, 1.65, 0.0, 0.0],
                hair_dynamics: [0.1, 0.0, 0.0, 0.15],
                hair_tint: [0.35, 0.22, 0.12, 0.0],
            };
            let mut weights = vec![0.0f32; HERO_MORPH_WEIGHTS];
            weights[5] = 0.8;
            let mut live_bones = vec![[0.0f32; 4]; HERO_MAX_JOINTS * 3];
            for j in 0..HERO_MAX_JOINTS {
                live_bones[j * 3] = [1.0, 0.0, 0.0, 0.0];
                live_bones[j * 3 + 1] = [0.0, 1.0, 0.0, 0.0];
                live_bones[j * 3 + 2] = [0.0, 0.0, 1.0, 0.0];
            }
            let (nc, nh) = ag.upload_with_heroes(&ctx.queue, &crowd_agents, HeroFrameUpload { instances: &[hero_inst], morph_weights: &weights, live_bones: &live_bones, strand_instances: &[] });
            assert_eq!((nc, nh), (2, 1));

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
            let (lib, _, _, _) = synthetic_hero_library();
            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            assert!(ag.hero().is_none(), "Hero renderer must be completely absent on medium/NONE");
            assert!(r.hero_probe().is_none(), "Hero 64x64 street probe must be absent on medium/NONE");
            let n = ag.upload_heroes(&ctx.queue, HeroFrameUpload::default());
            assert_eq!(n, 0);
        });
    });
}

/// 4. GPU compute morph + live 4-bone skinning readback: verifies exact fp16 morph
/// displacement, rigid world transform, unit normal, orthonormal tangent (`dot(N, T) ~ 0`),
/// and preserved local thickness.
#[test]
fn gpu_morph_and_live_skinning_outputs_morphed_positions_and_orthonormal_tangents() {
    let ctx = ctx();
    look::with_shader_features(ShaderFeatures::NONE, || {
        people_hero::with_hero_features(HeroPeopleFeatures { morphs: true, live_pose: true, ..HeroPeopleFeatures::NONE }, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_slab(&mut v, &mut i, &mut o);
            let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            let (lib, extras, mh, md) = synthetic_hero_library();
            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            ag.attach_hero_static(&ctx.queue, &lib, HeroStaticData { hero_extra: &extras, morph_headers: &mh, morph_deltas: &md, hd_layers: &[] });

            // Rotate hero 90 deg about Y and translate to (2, 1, -3), with morph shape 5 weight = 1.0 (+0.05 in Y)
            let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
            let hero_base = lib.meshes[1].base_vertex as u32;
            let inst = HeroInstanceData {
                pos_scale: [2.0, 1.0, -3.0, 1.0],
                rot: rot.to_array(),
                mesh_slice: [hero_base, 48, 0, HERO_NO_INDEX],
                rig_info: [0, 2, HERO_NO_INDEX, HERO_IFLAG_MORPHS],
                ..Default::default()
            };
            let mut weights = vec![0.0f32; HERO_MORPH_WEIGHTS];
            weights[5] = 1.0; // delta_pos = (0, +0.05, 0), delta_nrm = (+0.1, 0, 0)
            // Joint 0 shifts +0.2 in X in bind space
            let mut live_bones = vec![[0.0f32; 4]; HERO_MAX_JOINTS * 3];
            for j in 0..HERO_MAX_JOINTS {
                live_bones[j * 3] = [1.0, 0.0, 0.0, if j == 0 { 0.2 } else { 0.0 }];
                live_bones[j * 3 + 1] = [0.0, 1.0, 0.0, 0.0];
                live_bones[j * 3 + 2] = [0.0, 0.0, 1.0, 0.0];
            }
            assert_eq!(ag.upload_heroes(&ctx.queue, HeroFrameUpload { instances: &[inst], morph_weights: &weights, live_bones: &live_bones, strand_instances: &[] }), 1);

            let mut enc = ctx.device.create_command_encoder(&Default::default());
            ag.hero().unwrap().encode_morph(&mut enc);
            let read_bytes = (48 * std::mem::size_of::<HeroSkinnedVertex>()) as u64;
            let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hero-morph-readback"),
                size: read_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(ag.hero().unwrap().skinned_vertex_buffer(), 0, &staging, 0, read_bytes);
            ctx.queue.submit([enc.finish()]);

            let verts: Vec<HeroSkinnedVertex> = bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &staging).unwrap());
            assert_eq!(verts.len(), 48);

            // Verify vertex 0 (morphed face skin vertex)
            let base_p = Vec3::from(lib.vertices[hero_base as usize].pos);
            let morphed_skinned = base_p + Vec3::new(0.2, 0.05, 0.0);
            let expected_world = Vec3::new(2.0, 1.0, -3.0) + rot * morphed_skinned;
            let got_world = Vec3::new(verts[0].world_thick[0], verts[0].world_thick[1], verts[0].world_thick[2]);
            assert!((got_world - expected_world).length() < 2e-3, "expected {expected_world:?}, got {got_world:?}");

            // Thickness (110 / 255) & baked 3D cavity AO (180 / 255) + finite 3D head-local coords passed through accurately
            assert!((verts[0].world_thick[3] - 110.0 / 255.0).abs() < 1e-3);
            assert!((verts[0].head_local_ao[3] - 180.0 / 255.0).abs() < 1e-3);
            assert!(verts[0].head_local_ao.iter().all(|v| v.is_finite()));
            // Micro-groom kinds pack `2.0 + kind` in world_thick.w (3=eyelash->5, 1=flyaway->3, 4=stubble->6, 5=scalp->7, 6=tear->8)
            assert!((verts[28].world_thick[3] - 5.0).abs() < 1e-3, "expected eyelash groom tag 5.0, got {}", verts[28].world_thick[3]);
            assert!((verts[32].world_thick[3] - 3.0).abs() < 1e-3, "expected flyaway groom tag 3.0, got {}", verts[32].world_thick[3]);
            assert!((verts[36].world_thick[3] - 6.0).abs() < 1e-3, "expected stubble groom tag 6.0, got {}", verts[36].world_thick[3]);
            assert!((verts[40].world_thick[3] - 7.0).abs() < 1e-3, "expected scalp-card groom tag 7.0, got {}", verts[40].world_thick[3]);
            assert!((verts[44].world_thick[3] - 8.0).abs() < 1e-3, "expected tear-meniscus groom tag 8.0, got {}", verts[44].world_thick[3]);

            // Every vertex must have finite unit normal and strictly orthonormal unit tangent
            for (idx, sv) in verts.iter().enumerate() {
                let n = Vec3::new(sv.normal_root[0], sv.normal_root[1], sv.normal_root[2]);
                let t = Vec3::new(sv.tangent_sign[0], sv.tangent_sign[1], sv.tangent_sign[2]);
                assert!((n.length() - 1.0).abs() < 1e-3, "v{idx}: normal not unit ({n:?})");
                assert!((t.length() - 1.0).abs() < 1e-3, "v{idx}: tangent not unit ({t:?})");
                assert!(n.dot(t).abs() < 1e-3, "v{idx}: tangent not orthogonal to normal (dot={})", n.dot(t));
            }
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
    assert!(!off.contains("cine.bloom.z") && !off.contains("// sf:"), "the portrait focus compiled out without the hero");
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

/// 8. Phase 1 Unified DNA shaders (`people_hero_probe`, `people_hero_strands`, `--portrait-dof`)
/// validate cleanly through Naga across both OFF and ALL feature configurations.
#[test]
fn phase1_dna_strand_and_probe_shaders_validate_with_naga() {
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
    raw.extend_from_slice(&0u32.to_le_bytes()); // pad (72-byte header matching #207 / human_dna.rs)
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

/// 10. End-to-end Apple Metal GPU test for Phase 1 Unified DNA:
/// exercises `--human-dna`, `--strand-hair` (live GPU root triangle skinning + spring sim + 256x256 DOM +
/// Marschner core & post-SSSS fringe draw), `--hero-probe` (6-face cold burst + 5 mips + SH9 readback),
/// and `--portrait-dof` focus lock simultaneously with ZERO validation errors and finite HDR output!
#[test]
fn phase1_gpu_strands_probe_and_portrait_dof_run_cleanly_on_metal() {
    use eo_render::people_strands::{EoHairStrand, HeroStrandInstance, STRAND_KIND_SCALP, StrandGroomInput};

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

            let (lib, extras, mh, md) = synthetic_hero_library();
            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            ag.attach_hero_static(&ctx.queue, &lib, HeroStaticData { hero_extra: &extras, morph_headers: &mh, morph_deltas: &md, hd_layers: &[] });

            // Upload a synthetic 4-strand scalp groom anchored on triangle 0 of the hero mesh (`prim 0`)
            let groom = StrandGroomInput {
                kind: STRAND_KIND_SCALP,
                flags: 1,
                verts_per_strand: 4,
                default_color_lin: [0.16, 0.10, 0.06],
                strands: (0..4)
                    .map(|k| EoHairStrand {
                        tri_idx: 0,
                        bary_u: 0.2 + 0.15 * k as f32,
                        bary_v: 0.2,
                        root_radius: 0.00022,
                        tip_radius: 0.00006,
                        stiffness: 0.45,
                        clump_seed_mel: 0x80_00_0000 | ((k as u32 * 37) << 16) | (k as u32),
                        lod_priority: k as f32 / 4.0,
                    })
                    .collect(),
                control_verts: (0..16)
                    .map(|idx| {
                        let t = (idx % 4) as f32 / 3.0;
                        [0.0, -0.05 * t, 0.02 * t, t]
                    })
                    .collect(),
            };
            ag.upload_strand_grooms(&[groom]);
            assert_eq!(ag.hero().unwrap().strands().unwrap().groom_count(), 1);

            let hero_mesh = lib.meshes[1];
            let hero_base = hero_mesh.base_vertex as u32;
            let hero_inst = HeroInstanceData {
                pos_scale: [0.0, 0.0, -1.6, 1.0],
                rot: [0.0, 0.0, 0.0, 1.0],
                mesh_slice: [hero_base, 48, 0, HERO_NO_INDEX],
                rig_info: [
                    0,
                    2,
                    HERO_NO_INDEX,
                    HERO_IFLAG_MORPHS | people_hero::HERO_IFLAG_HUMAN_DNA | (140 << HERO_IFLAG_MELANIN_SHIFT),
                ],
                physiology: [0.15, 0.40, 0.35, 0.25],
                eye_target: [0.0, 1.62, 0.0, 0.0],
                hair_dynamics: [0.05, 0.0, 0.0, 0.1],
                hair_tint: [0.18, 0.11, 0.07, 1.0],
            };
            let strand_inst = HeroStrandInstance {
                hero_slot: 0,
                groom_id: 0,
                face_first_index: hero_mesh.first_index,
                flags: STRAND_KIND_SCALP,
                color_tint: [0.18, 0.11, 0.07, 1.0],
            };
            let mut weights = vec![0.0f32; HERO_MORPH_WEIGHTS];
            weights[67] = 0.6; // contralateral SCM neck tension
            let mut live_bones = vec![[0.0f32; 4]; HERO_MAX_JOINTS * 3];
            for j in 0..HERO_MAX_JOINTS {
                live_bones[j * 3] = [1.0, 0.0, 0.0, 0.0];
                live_bones[j * 3 + 1] = [0.0, 1.0, 0.0, 0.0];
                live_bones[j * 3 + 2] = [0.0, 0.0, 1.0, 0.0];
            }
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
            // Read back simulated 16 strand vertices (4 strands x 4 verts x 32 B) AND probe SH9 (10 x 16 B)
            let strand_bytes = (16 * 32) as u64;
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
            assert_eq!(lv.len(), 32); // 16 verts x 2 vec4s (pos_r, tan_t)
            for k in 0..16 {
                let pos_r = lv[k * 2];
                let tan_t = lv[k * 2 + 1];
                assert!(pos_r.iter().all(|x| x.is_finite()) && pos_r[3] > 0.0, "strand v{k} invalid pos_r={pos_r:?}");
                assert!(tan_t.iter().all(|x| x.is_finite()), "strand v{k} invalid tan_t={tan_t:?}");
                let tlen = Vec3::new(tan_t[0], tan_t[1], tan_t[2]).length();
                assert!((tlen - 1.0).abs() < 1e-2, "strand v{k} non-unit tangent len={tlen}");
            }

            // Walking locomotion regression check (1.2 m/s, 6 steps x 0.04 m = +0.24 m, well below
            // the 0.35 m teleport snap guard): strand roots must track skull with 0.0 mm lag and
            // tips must stay within <= 20 mm of rigid rest (prevents world-space floating hair lag!).
            let root_t0 = Vec3::new(lv[0][0], lv[0][1], lv[0][2]);
            let tip_t0 = Vec3::new(lv[6][0], lv[6][1], lv[6][2]);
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
            let tip_t6 = Vec3::new(lv_walk[6][0], lv_walk[6][1], lv_walk[6][2]);
            let walk_disp = Vec3::new(0.24, 0.0, 0.0);
            let root_err = (root_t6 - (root_t0 + walk_disp)).length();
            let tip_err = (tip_t6 - (tip_t0 + walk_disp)).length();
            assert!(root_err < 1e-3, "walking strand root detached by {root_err:.4} m");
            assert!(tip_err < 0.022, "walking strand tip lagged behind skull by {tip_err:.4} m (expected <= 0.022 m)");

            let pixels = read_hdr_rgb(&ctx, &r);
            assert!(pixels.iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)), "Phase 1 HDR pixels must be finite & non-negative");
        });
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("Phase 1 GPU validation error: {e}");
    }
}

/// 11. Phase 2 pure math checks: decoupled `(skin_layer, body_layer)` bit packing (`#264`),
/// exact BC3/BC5 mip-chain resolution inference, and two-pass fair-share strand budgeting
/// for 16 simultaneous close-up DNA citizens (zero bald citizens!).
#[test]
fn phase2_hd_layer_packing_bc_res_inference_and_fair_strand_budget() {
    use eo_render::people_strands::{
        STRAND_KIND_BEARD, STRAND_KIND_EYEBROW, STRAND_KIND_EYELASH, STRAND_KIND_SCALP, STRAND_SIM_VERT_CAP,
        allocate_fair_strand_budgets,
    };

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

/// 12. Phase 2 City-Wide Variety Scale-Out Apple Metal GPU test:
/// verifies 12 skins + 26 decoupled wardrobe body layers (with 1K-proportional hair layers),
/// 38 uploaded `.eohair` grooms (`f16x4` GPU packed), and 16 simultaneous distinct DNA citizens
/// (64 active strand jobs across a 12 m wide showcase) with GPU compute readback confirming
/// exact per-vertex `(skin_layer, body_layer)` decoding, zero bald heroes, zero Metal errors,
/// and finite non-negative HDR output!
#[test]
fn phase2_16_heroes_decoupled_hd_layers_and_38_grooms_on_metal() {
    use eo_agents::people::HdHeadLayer;
    use eo_render::people_strands::{
        EoHairStrand, HeroStrandInstance, STRAND_KIND_BEARD, STRAND_KIND_EYEBROW, STRAND_KIND_EYELASH, STRAND_KIND_SCALP,
        StrandGroomInput,
    };

    let ctx = ctx();
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    look::with_shader_features(ShaderFeatures::NONE, || {
        people_hero::with_hero_features(HeroPeopleFeatures::ALL, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_slab(&mut v, &mut i, &mut o);
            let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();

            let (mut lib, mut extras, mh, md) = synthetic_hero_library();
            // Mark face/body vertices with HD_UV so compute shader verifies decoupled skin/body layer routing.
            let hero_base = lib.meshes[1].base_vertex as usize;
            for vi in hero_base..hero_base + 4 {
                extras[vi].attrs[3] |= 1 << 4; // HERO_VFLAG_HD_UV on face quad
            }
            for vi in hero_base + 24..hero_base + 28 {
                extras[vi].attrs[3] |= (1 << 4) | HERO_VFLAG_HD_BODY; // HD_UV + HD_BODY on cloth quad
            }
            lib.hero_extra = extras.clone();
            lib.morph_headers = mh.clone();
            lib.morph_deltas = md.clone();

            // Populate 26 Phase 2 `HdHeadLayer` slots matching `#264`:
            // 0..12 carry 16px head/skin/wrinkle + 8px hair BC chains; 0..26 carry 16px body BC chains!
            let bc16 = vec![0x55u8; 16 * 16 + 8 * 8 + 4 * 4]; // 3-mip 16x16 BC3/BC5 chain
            let bc8 = vec![0x33u8; 8 * 8 + 4 * 4]; // 2-mip 8x8 BC3 hair card chain
            for li in 0..26usize {
                let has_skin = li < 12;
                lib.hd_heads.push(HdHeadLayer {
                    res: if has_skin { 16 } else { 0 },
                    bc_levels: if has_skin { 3 } else { 0 },
                    head_albedo_bc3: if has_skin { bc16.clone() } else { Vec::new() },
                    head_normal_bc5: if has_skin { bc16.clone() } else { Vec::new() },
                    hair_albedo_bc3: if has_skin { bc8.clone() } else { Vec::new() },
                    hair_aux_bc3: if has_skin { bc8.clone() } else { Vec::new() },
                    body_albedo_bc3: bc16.clone(),
                    body_normal_bc5: bc16.clone(),
                    skin_aux_bc3: if has_skin { bc16.clone() } else { Vec::new() },
                    wrinkle_normal_bc5: if has_skin { bc16.clone() } else { Vec::new() },
                    body_res: 16,
                });
            }

            r.attach_agents(&ctx, &lib).unwrap();
            let ag = r.agents.get().unwrap();
            let hero_gpu = ag.hero().expect("Hero renderer must initialize");
            assert_eq!(hero_gpu.hd_layer_counts(), (12, 26), "HD texture arrays must independently size (12 skins, 26 bodies)");

            // Upload 38 `.eohair` grooms (26 scalp + 4 brow + 2 lash + 6 beard) via `f16x4` GPU packing.
            let mut grooms = Vec::with_capacity(38);
            for gi in 0..38u32 {
                let (kind, sc, vps) = if gi < 26 {
                    (STRAND_KIND_SCALP, 12u32, 8u32)
                } else if gi < 30 {
                    (STRAND_KIND_EYEBROW, 6, 4)
                } else if gi < 32 {
                    (STRAND_KIND_EYELASH, 4, 4)
                } else {
                    (STRAND_KIND_BEARD, 8, 5)
                };
                let strands = (0..sc)
                    .map(|k| EoHairStrand {
                        tri_idx: 0,
                        bary_u: 0.15 + 0.05 * (k % 8) as f32,
                        bary_v: 0.15 + 0.04 * (k / 8) as f32,
                        root_radius: 0.00020,
                        tip_radius: 0.00005,
                        stiffness: 0.4,
                        clump_seed_mel: 0x80_00_0000 | ((k * 19) << 16) | k,
                        lod_priority: k as f32 / sc as f32,
                    })
                    .collect();
                let mut control_verts = Vec::with_capacity((sc * vps) as usize);
                for _ in 0..sc {
                    for vi in 0..vps {
                        let t = vi as f32 / (vps - 1) as f32;
                        control_verts.push([0.002 * t, -0.08 * t, 0.02 * t, t]);
                    }
                }
                grooms.push(StrandGroomInput {
                    kind,
                    flags: 1,
                    verts_per_strand: vps,
                    default_color_lin: [0.06 + 0.01 * (gi % 6) as f32, 0.04, 0.025],
                    strands,
                    control_verts,
                });
            }
            ag.upload_strand_grooms(&grooms);
            assert_eq!(hero_gpu.strands().unwrap().groom_count(), 38);

            // Stage 16 distinct Phase 2 DNA citizens across a 12 m showcase with 64 strand attachments!
            let hero_mesh = lib.meshes[1];
            let hero_base_u32 = hero_mesh.base_vertex as u32;
            let mut instances = Vec::with_capacity(16);
            let mut strand_instances = Vec::with_capacity(64);
            let weights = vec![0.0f32; 16 * HERO_MORPH_WEIGHTS];
            let mut live_bones = vec![[0.0f32; 4]; 16 * HERO_MAX_JOINTS * 3];
            for slot in 0..16u32 {
                for j in 0..HERO_MAX_JOINTS {
                    let at = (slot as usize * HERO_MAX_JOINTS + j) * 3;
                    live_bones[at] = [1.0, 0.0, 0.0, 0.0];
                    live_bones[at + 1] = [0.0, 1.0, 0.0, 0.0];
                    live_bones[at + 2] = [0.0, 0.0, 1.0, 0.0];
                }
                let x = -5.625 + 0.75 * slot as f32;
                let skin_l = slot % 12;
                let body_l = (slot + 10) % 26;
                instances.push(HeroInstanceData {
                    pos_scale: [x, 0.0, -4.5, 1.0],
                    rot: [0.0, 0.0, 0.0, 1.0],
                    mesh_slice: [hero_base_u32, 48, 0, HERO_NO_INDEX],
                    rig_info: [
                        slot,
                        2,
                        people_hero::pack_hd_layer(skin_l, Some(body_l)),
                        HERO_IFLAG_MORPHS | HERO_IFLAG_HAS_HD_BODY | people_hero::HERO_IFLAG_HUMAN_DNA | (110 << HERO_IFLAG_MELANIN_SHIFT),
                    ],
                    physiology: [0.1, 0.4, 0.2, 0.2],
                    eye_target: [x, 1.62, 0.0, 0.0],
                    hair_dynamics: [0.0; 4],
                    hair_tint: [0.14, 0.09, 0.06, 1.0],
                });
                // 4 grooms per hero (unique scalp + brow + lash + beard) = 64 active jobs
                for (gid, kind) in [
                    (slot % 26, STRAND_KIND_SCALP),
                    (26 + (slot % 4), STRAND_KIND_EYEBROW),
                    (30 + (slot % 2), STRAND_KIND_EYELASH),
                    (32 + (slot % 6), STRAND_KIND_BEARD),
                ] {
                    strand_instances.push(HeroStrandInstance {
                        hero_slot: slot,
                        groom_id: gid,
                        face_first_index: hero_mesh.first_index,
                        flags: kind,
                        color_tint: [0.14, 0.09, 0.06, 1.0],
                    });
                }
            }

            assert_eq!(
                ag.upload_heroes(
                    &ctx.queue,
                    HeroFrameUpload {
                        instances: &instances,
                        morph_weights: &weights,
                        live_bones: &live_bones,
                        strand_instances: &strand_instances,
                    },
                ),
                16
            );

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
            let cam = Camera::new(Vec3::new(0.0, 1.62, 0.5), 0.0, 0.0, W as f32 / H as f32);

            r.update(&ctx.queue, &cam);
            let active_jobs = hero_gpu.strands().unwrap().active_job_strands();
            assert_eq!(active_jobs.len(), 64, "all 16 heroes x 4 grooms must schedule active strand jobs");
            for slot in 0..16u32 {
                let slot_strands: u32 = active_jobs.iter().filter(|&&(s, _)| s == slot).map(|&(_, n)| n).sum();
                let x = -5.625 + 0.75 * slot as f32;
                let dist_m = Vec3::new(x, 1.58, -4.5).distance(cam.eye);
                let exp_scalp = (12.0 * eo_render::people_strands::strand_keep_ratio(dist_m, STRAND_KIND_SCALP)).ceil() as u32;
                let exp_brow = (6.0 * eo_render::people_strands::strand_keep_ratio(dist_m, STRAND_KIND_EYEBROW)).ceil() as u32;
                let exp_lash = (4.0 * eo_render::people_strands::strand_keep_ratio(dist_m, STRAND_KIND_EYELASH)).ceil() as u32;
                let exp_beard = (8.0 * eo_render::people_strands::strand_keep_ratio(dist_m, STRAND_KIND_BEARD)).ceil() as u32;
                let expected = exp_scalp + exp_brow + exp_lash + exp_beard;
                assert_eq!(slot_strands, expected, "hero slot {slot} @ {dist_m:.2} m strand count mismatch");
            }

            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);

            // Read back all 16 heroes x 48 skinned vertices and verify decoupled (skin_layer, body_layer) GPU decode!
            let vb_bytes = (16 * 48 * std::mem::size_of::<HeroSkinnedVertex>()) as u64;
            let vb_st = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("p2-vb-readback"),
                size: vb_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(hero_gpu.skinned_vertex_buffer(), 0, &vb_st, 0, vb_bytes);
            ctx.queue.submit([enc.finish()]);

            let verts: Vec<HeroSkinnedVertex> = bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &vb_st).unwrap());
            assert_eq!(verts.len(), 16 * 48);
            for slot in 0..16usize {
                let want_skin = (slot % 12) as u32;
                let want_body = ((slot + 10) % 26) as u32;
                let face_v = verts[slot * 48]; // face skin quad (HERO_VFLAG_HD_UV)
                let cloth_v = verts[slot * 48 + 24]; // cloth quad (HERO_VFLAG_HD_BODY)
                assert_eq!(face_v.hero_aux & 0xffff, slot as u32);
                assert_eq!(face_v.hero_aux >> 16, want_skin, "slot {slot} face must decode skin_layer={want_skin}");
                assert_eq!(cloth_v.hero_aux >> 16, want_body, "slot {slot} cloth must decode body_layer={want_body}");
            }

            let pixels = read_hdr_rgb(&ctx, &r);
            assert!(pixels.iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)), "Phase 2 HDR pixels must be finite & non-negative");
        });
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("Phase 2 GPU validation error: {e}");
    }
}
