//! the instanced street-prop class on the GPU. A planted scene: a
//! slab, a wall, prop instances in front of the camera, behind it, behind the
//! wall, and far away. Checks (frame three, occlusion on and off): the camera
//! lists hold exactly the instances in the frustum, unoccluded and within
//! their model's draw distance; the Hi-Z test removes the one behind the wall
//! (and rising over the wall brings it back the same frame); a tree casts a
//! sun shadow through the props caster path (darker than with props off);
//! a lit vehicle-head lens follows the lamp channel. Needs a GPU and the JS
//! street-prop GLBs / vegetation atlas (or proxies when missing).

use eo_props::Model;
use eo_render::camera::Camera;
use eo_render::props::GpuPropInstance;
use eo_render::props_lib::PropLibrary;
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::upload::Target;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::Vec3;

const W: u32 = 320;
const H: u32 = 180;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn boxed(verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>, min: Vec3, max: Vec3) {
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

fn setup(ctx: &GpuContext, expand_mesh_table: bool) -> Renderer {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    boxed(&mut v, &mut i, &mut o, Vec3::new(-300.0, -1.0, -300.0), Vec3::new(300.0, 0.0, 300.0));
    // A wall 30 m north, 8 m high, 40 m wide.
    boxed(&mut v, &mut i, &mut o, Vec3::new(-20.0, 0.0, -31.0), Vec3::new(20.0, 8.0, -30.0));
    let r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let mut lib = PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();
    if expand_mesh_table {
        // Require an actual high-index draw, regardless of the installed GLBs.
        // The lit lens pixel check below observes this particular model.
        lib.meshes.resize(lib.meshes.len().max(256), Default::default());
        for mesh_id in &mut lib.models[Model::SignalHead as usize].meshes[..3] {
            if *mesh_id != eo_render::props_lib::NONE {
                let mesh = lib.meshes[*mesh_id as usize];
                *mesh_id = lib.meshes.len() as u32;
                lib.meshes.push(mesh);
            }
        }
    }
    r.attach_props(ctx, &lib).unwrap();
    r
}

fn inst(model: Model, p: Vec3, scale: [f32; 3]) -> GpuPropInstance {
    GpuPropInstance { pos: p.to_array(), yaw: 0.0, scale, model: model as u32, variant: 0, lamp: 0, slope: 0.0, pad: 0 }
}

fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera, frames: usize) -> Vec<f32> {
    let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    frame_at_depth(ctx, r, cam, frames, &targets.depth)
}

fn frame_at_depth(ctx: &GpuContext, r: &Renderer, cam: &Camera, frames: usize, depth: &wgpu::TextureView) -> Vec<f32> {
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
    for _ in 0..frames {
        r.update(&ctx.queue, cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, depth, None);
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
    let mut px = vec![];
    for y in 0..H as usize {
        for x in 0..W as usize {
            let o = y * row as usize + x * 8;
            let c = |k: usize| f16(u16::from_le_bytes([raw[o + 2 * k], raw[o + 2 * k + 1]]));
            px.extend_from_slice(&[c(0), c(1), c(2)]);
        }
    }
    px
}

fn project(cam: &Camera, p: Vec3) -> (usize, usize) {
    let c = cam.view_proj() * p.extend(1.0);
    (((c.x / c.w * 0.5 + 0.5) * W as f32) as usize, ((0.5 - c.y / c.w * 0.5) * H as f32) as usize)
}

#[test]
fn props_cull_lod_occlusion_shadow_and_lamps() {
    check_cull_shadow_and_lamps(false);
}

#[test]
fn high_mesh_ids_draw_visible_lenses_and_preserve_cull_results() {
    check_cull_shadow_and_lamps(true);
}

fn check_cull_shadow_and_lamps(expand_mesh_table: bool) {
    let ctx = ctx();
    let r = setup(&ctx, expand_mesh_table);
    let p = r.props.get().unwrap();
    let cam = Camera::new(Vec3::new(0.0, 1.7, 0.0), 0.0, 0.0, W as f32 / H as f32);
    let list = vec![
        inst(Model::SignalPole, Vec3::new(2.0, 0.0, -10.0), [1.0, 6.9, 1.0]), // 0 visible
        inst(Model::Tree, Vec3::new(-3.0, 0.0, -15.0), [5.0, 9.0, 5.0]),      // 1 visible
        inst(Model::SignalHead, Vec3::new(0.0, 2.0, -8.0), [1.0; 3]),        // 2 visible (lamp 0)
        inst(Model::SignPost, Vec3::new(0.0, 0.0, 12.0), [1.0, 3.0, 1.0]),   // 3 behind the camera
        inst(Model::SignPost, Vec3::new(0.0, 0.0, -45.0), [1.0, 3.0, 1.0]),  // 4 behind the wall
        inst(Model::SignPost, Vec3::new(0.0, 0.0, -900.0), [1.0, 3.0, 1.0]), // 5 past its draw distance
        inst(Model::TactilePad, Vec3::new(1.0, 0.01, -6.0), [1.6, 1.0, 0.914]), // 6 visible
    ];
    r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::cast_slice(&list));
    p.set_high_water(list.len() as u32);
    p.write_lamps(&ctx.queue, &[2]); // the head shows green
    let _ = frame(&ctx, &r, &cam, 3);
    let s = p.stats_readback(&ctx).unwrap();
    assert_eq!(s[0], 4, "camera view: the four visible instances drawn (got {s:?})");
    // The sign post behind the wall is culled by the Hi-Z test only: with occlusion off it is drawn.
    r.set_occlusion(false);
    let _ = frame(&ctx, &r, &cam, 3);
    let s = p.stats_readback(&ctx).unwrap();
    assert_eq!(s[0], 5, "occlusion off: the post behind the wall is drawn too (got {s:?})");
    // Rising over the wall: the post it hid is drawn in that same frame (late
    // pass), i.e. the first occlusion-on frame up there draws what occlusion off draws.
    let high = Camera::new(Vec3::new(0.0, 20.0, 0.0), 0.0, -0.36, W as f32 / H as f32);
    let _ = frame(&ctx, &r, &high, 3);
    let off = p.stats_readback(&ctx).unwrap()[0];
    r.set_occlusion(true);
    let _ = frame(&ctx, &r, &cam, 3);
    let _ = frame(&ctx, &r, &high, 1);
    let s = p.stats_readback(&ctx).unwrap();
    assert!(off >= 1 && s[0] == off, "over the wall the hidden post is drawn in the first frame ({} with occlusion, {off} without; {s:?})", s[0]);
    // Casters: some cascade has the tree.
    assert!(s[2] + s[4] + s[6] > 0, "props cast into the sun cascades (got {s:?})");
    // The lamp channel drives the lens: green lit vs red lit changes the head's pixels.
    let green = frame(&ctx, &r, &cam, 3);
    p.write_lamps(&ctx.queue, &[0]);
    let red = frame(&ctx, &r, &cam, 3);
    let (hx, hy) = project(&cam, Vec3::new(0.0, 2.0, -8.0));
    let mut changed = 0;
    for y in hy.saturating_sub(12)..(hy + 12).min(H as usize) {
        for x in hx.saturating_sub(8)..(hx + 8).min(W as usize) {
            let o = (y * W as usize + x) * 3;
            if (green[o] - red[o]).abs() + (green[o + 1] - red[o + 1]).abs() > 0.05 {
                changed += 1;
            }
        }
    }
    assert!(changed > 4, "the head's lens follows its lamp channel ({changed} pixels changed)");
    // A tree's sun shadow: the ground around it is darker with props than without.
    let with = frame(&ctx, &r, &high, 3);
    p.set_enabled(false);
    let without = frame(&ctx, &r, &high, 3);
    p.set_enabled(true);
    let lum = |v: &[f32], i: usize| 0.2126 * v[i * 3] + 0.7152 * v[i * 3 + 1] + 0.0722 * v[i * 3 + 2];
    let darker = (0..(W * H) as usize).filter(|&i| lum(&without, i) - lum(&with, i) > 0.02).count();
    assert!(darker > 50, "props darken the frame (drawn and shadowing): {darker} pixels");
}

// ---- props2: the furniture GLB kinds, the ez-tree trees, sign legends, the overhead sign
// assemblies, the dithered level cross-fade, the wires (cull, Hi-Z, one draw), the lamp-light
// side table and the detectable-warning domes' standards.

use eo_render::props::{GpuLampLight, GpuWireSeg};
use eo_render::props_lib2::{self as lib2, LibExtras};

#[test]
fn props2_dome_standards_equal_the_js() {
    // `DETECTABLE_WARNING_PAD` as the JS computes it (street-surface-detail.js over
    // california-street-standards.js `caMetric`; evaluated headless with node:
    // depthM 0.914, domeBaseDiaM 0.023, domeHeightM 0.0055, domePitchMaxM 0.044).
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let d = lib2::dome_standards(&ca).unwrap();
    for (got, js) in d.iter().zip([0.023f32, 0.0055, 0.044, 0.914]) {
        assert!((got - js).abs() < 1e-6, "dome standards {d:?} differ from the JS");
    }
}

fn setup2(ctx: &GpuContext) -> (Renderer, eo_render::props_lib::PropLibrary) {
    setup2_with(ctx, false)
}

/// `setup2`, with the procedural stand-ins for absent GLBs (`LibExtras::stand_ins`) or without.
fn setup2_with(ctx: &GpuContext, stand_ins: bool) -> (Renderer, eo_render::props_lib::PropLibrary) {
    setup2_configured(ctx, stand_ins, |_| {})
}

#[path = "props/foliage_receivers.rs"]
mod foliage_receivers;

fn setup2_configured(ctx: &GpuContext, stand_ins: bool, prepare: impl FnOnce(&mut PropLibrary)) -> (Renderer, PropLibrary) {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    boxed(&mut v, &mut i, &mut o, Vec3::new(-300.0, -1.0, -300.0), Vec3::new(300.0, 0.0, 300.0));
    boxed(&mut v, &mut i, &mut o, Vec3::new(-20.0, 0.0, -31.0), Vec3::new(20.0, 8.0, -30.0));
    let r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let cache = eo_assets::default_cache_dir();
    let ez = eo_props::eztree::cook_all(Some(&cache)).unwrap();
    let fonts = eo_props::sign_atlas::Fonts::system().unwrap();
    let (signs, _) = eo_props::sign_atlas::load_or_cook(&cache, &js, &fonts, &[], eo_props::sign_atlas::SIGN_FALLBACK_STREETS).unwrap();
    let oh = eo_props::overhead::OverheadJs::load().unwrap();
    let x = LibExtras { ez: Some(&ez), signs: Some(&signs), overhead: Some(&oh), stand_ins, ..Default::default() };
    let mut lib = eo_render::props_lib::PropLibrary::cook_full(&paths.repo_root, &js, lens, &x, lib2::dome_standards(&ca).unwrap()).unwrap();
    prepare(&mut lib);
    r.attach_props(ctx, &lib).unwrap();
    (r, lib)
}

fn inst_id(model: u32, p: Vec3, scale: [f32; 3], variant: u32) -> GpuPropInstance {
    GpuPropInstance { pos: p.to_array(), yaw: 0.0, scale, model, variant, lamp: 0, slope: 0.0, pad: 0 }
}

#[test]
#[ignore = "isolated native device fixture with process-wide foliage specialization"]
fn nanite_foliage_mixed_instances_and_casters() {
    use eo_render::props_lib2::vegetation_models::{V_TREE, V_SHRUB, V_GRASS};
    eo_render::rigid_vegetation::set_foliage_enabled(true);
    // Keep the existing tree-on-ground contrast check and object occlusion oracle.
    check_cull_shadow_and_lamps(false);
    let ctx = ctx();
    let (r, lib) = setup2(&ctx);
    let p = r.props.get().unwrap();
    let mut cam = Camera::new(Vec3::new(0.0, 1.7, 0.0), 0.0, -0.12, W as f32 / H as f32);
    let mut plants = Vec::new();
    for (i, model) in [V_TREE, V_SHRUB, V_GRASS].into_iter().enumerate() {
        assert_ne!(lib.models[model as usize].meshes[0], u32::MAX);
        plants.push(inst_id(model, Vec3::new(2.0 * (i as f32 - 1.0), 0.0, -7.0), [1.; 3], 0));
    }
    r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::cast_slice(&plants));
    p.set_high_water(plants.len() as u32);
    r.set_occlusion(false);
    for (z, fov) in [(0., 52.), (4., 32.), (0., 52.)] {
        cam.eye.z = z;
        cam.fov_y_deg = fov;
        // frame() waits for a readback. The next update consumes the completed cut.
        let _ = frame(&ctx, &r, &cam, 3);
        let hdr = frame(&ctx, &r, &cam, 1);
        assert!(hdr.iter().all(|v| v.is_finite()));
        let stats = p.foliage_diagnostics().unwrap();
        println!("{stats}");
        assert_eq!(stats["feedback"]["camera_instances"], serde_json::json!([1,1,1]));
        let (_, texel) = r.look.cascade_summary()[0];
        let h0 = lib2::plant_cast_h0(texel, r.look.frame().model.sun.altitude_deg);
        let height = f32::from_bits(lib.models[V_GRASS as usize].cast[3]);
        // Both positions are inside the clump's unthinned 12 m radius.
        assert_eq!(stats["feedback"]["c0_casters"], serde_json::json!([1, 1, u32::from(height >= h0)]));
    }
    eo_render::rigid_vegetation::set_foliage_enabled(false);
}

#[test]
fn props2_kinds_fade_wires_lights() {
    let ctx = ctx();
    let (r, lib) = setup2(&ctx);
    kinds_fade_wires_lights(&ctx, r, lib);
}

/// The same checks with the procedural stand-ins on (`--stand-ins`): a checkout
/// without the hydrant GLB then has a hydrant with the GLB's level edges, so its
/// level-0 fade band exists (without them its proxy has none).
#[test]
fn props2_kinds_fade_wires_lights_with_stand_ins() {
    let ctx = ctx();
    let (r, lib) = setup2_with(&ctx, true);
    kinds_fade_wires_lights(&ctx, r, lib);
}

#[test]
fn park_hedge_and_turf_have_independent_model_cache_keys() {
    let js = eo_props::JsProps::load().unwrap();
    let mut keys = std::collections::HashSet::new();
    for polo_hedge in [false, true] {
        for turf_fibres in [false, true] {
            let extras = LibExtras { polo_hedge, turf_fibres, ..Default::default() };
            let key = eo_render::props_lib::PropLibrary::key_with(&js, &extras, [0.; 4]);
            assert!(keys.insert(key), "cached model library reused for different park assets");
        }
    }
}

/// The stand-ins switch: off, the library is the grey proxies' (no stand-in material
/// is pushed, an absent hydrant's levels are one proxy box); on, every absent kind with
/// a stand-in gets three levels. The cache keys differ.
#[test]
fn props2_stand_ins_only_with_their_switch() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let oh = eo_props::overhead::OverheadJs::load().unwrap();
    let off = LibExtras { overhead: Some(&oh), ..Default::default() };
    let on = LibExtras { stand_ins: true, ..off };
    assert!(!LibExtras::default().stand_ins, "off by default");
    let lib_off = eo_render::props_lib::PropLibrary::cook_full(&paths.repo_root, &js, lens, &off, dome).unwrap();
    let lib_on = eo_render::props_lib::PropLibrary::cook_full(&paths.repo_root, &js, lens, &on, dome).unwrap();
    assert_ne!(eo_render::props_lib::PropLibrary::key_with(&js, &off, dome), eo_render::props_lib::PropLibrary::key_with(&js, &on, dome), "on and off cook different libraries");
    let hydrant_absent = lib_off.missing.iter().any(|m| m.contains("hydrant"));
    if !hydrant_absent {
        // Every GLB of this checkout present: the switch changes nothing.
        assert_eq!(lib_off.materials.len(), lib_on.materials.len());
        return;
    }
    assert!(lib_on.materials.len() > lib_off.materials.len(), "the stand-ins push their materials only when on");
    let h = Model::Hydrant as usize;
    let (m_off, m_on) = (lib_off.models[h], lib_on.models[h]);
    assert!(m_on.meshes[0] != m_on.meshes[1] && m_on.meshes[1] != m_on.meshes[2], "on: the stand-in's three levels");
    let hydrant_note = lib_off.missing.iter().find(|m| m.contains("hydrant")).unwrap();
    if eo_render::props_lib2::furniture_models::enabled() {
        // off, with the furniture models (on by default): the hydrant is drawn in code, not as a box.
        assert!(hydrant_note.contains("drawn in code instead"), "off: the furniture model stands in ({hydrant_note})");
        assert!(m_off.meshes[0] != eo_render::props_lib::NONE, "off: the furniture model is built");
    } else {
        assert!(m_off.meshes[0] == m_off.meshes[1] && m_off.meshes[1] == m_off.meshes[2], "off: one proxy box at every level");
        assert!(m_on.lod[0] < m_off.lod[0], "on: the GLB's own level edges (off: the proxy's near ring)");
    }
}

/// (`--luminaires`) Every district light's lamp stands inside its fixture: the sockets
/// of each lamp GLB of this checkout are its lit glass's parts (a twin post's two
/// lanterns, a cobra head's one lens), each socket inside its part's box and its
/// GLB's; the historic post's JS head (`lampHead.column`, on its shaft) is in no
/// glass (the light the switch moves). The cook with the switch splits the glass onto
/// a material of its own, keyed apart from the cook without it.
#[test]
fn props2_luminaire_sockets_stand_in_their_glass() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    // the v2 files where this checkout has them (eo-app's default), else the manifest's
    let v2 = eo_props::props_v2::load(&paths.repo_root).ok();
    let sockets = eo_render::props_lib::district_light_sockets_with(&paths.repo_root, |k| v2.as_ref().and_then(|v| v.props.get(k).cloned()).or_else(|| js.street_prop(k).ok().cloned()));
    for (model, s) in &sockets {
        assert!(!s.is_empty());
        let want = if *model == Model::LampHistoric { 2 } else { 1 };
        assert_eq!(s.len(), want, "{model:?}: its lit glass's parts");
        for (c, params) in s {
            let flat = params[0] > 1.5;
            assert_eq!(flat, *model != Model::LampHistoric, "{model:?}: a cobra's lens is flat, a lantern is not");
            assert!(params[1] > 0.01 && params[1] < 0.5, "{model:?}: glass area {}", params[1]);
            assert!((params[2] - c[1]).abs() < 1e-6 && c[1] > 5.0 && c[1] < 7.62, "{model:?}: the socket's height {}", c[1]);
            assert!((params[3] * want as f32 - 1.0).abs() < 1e-6, "{model:?}: the parts share the post's light");
        }
        if *model == Model::LampHistoric {
            // the JS column head (5.12 m on the shaft) is under both lanterns
            assert!(s.iter().all(|(c, _)| c[1] - 5.12 > 0.8 && c[0].abs() > 1.0), "the lanterns hang on the arms, over the JS head: {s:?}");
        }
    }
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let off = LibExtras::default();
    let on = LibExtras { luminaires: true, ..off };
    assert_ne!(eo_render::props_lib::PropLibrary::key_with(&js, &off, dome), eo_render::props_lib::PropLibrary::key_with(&js, &on, dome), "on and off cook different libraries");
    if sockets.is_empty() || js.street_prop("lampCobra").ok().is_none_or(|p| !paths.repo_root.join(&p.path).is_file()) {
        eprintln!("luminaires: the manifest's district light GLBs are not in this checkout (the cook below reads them)");
        return;
    }
    let lib_off = eo_render::props_lib::PropLibrary::cook_full(&paths.repo_root, &js, lens, &off, dome).unwrap();
    let lib_on = eo_render::props_lib::PropLibrary::cook_full(&paths.repo_root, &js, lens, &on, dome).unwrap();
    let glow = |l: &eo_render::props_lib::PropLibrary| l.materials.iter().filter(|m| m.flags & eo_render::props_lib::P_LAMP_GLOW != 0).count();
    assert_eq!(glow(&lib_off), 0, "off: no glass material");
    assert_eq!(glow(&lib_on), sockets.len(), "on: one glass material per district light GLB");
}

/// (eo-app `--no-pole-lamps` off) The utility poles' cobra arm: its light stands in its lens
/// (`overhead::COBRA_LENS_M`, read back from the GLB here), and its glass is lit at the lens's
/// height over the ground, not over the arm's own mount.
#[test]
fn props2_the_pole_arms_lens_is_lit_at_its_height() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let mut js = eo_props::JsProps::load().unwrap();
    // the v2 files, eo-app's default (put in the list here: its switch is the whole process's)
    let v2 = eo_props::props_v2::load(&paths.repo_root).unwrap();
    let arm = v2.props["cobraArm"].clone();
    let there = paths.repo_root.join(&arm.path).is_file();
    js.street_props.insert("cobraArm".into(), arm);
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let mount = ca.metric_key("streetlight-sf-residential-pole", "shaftHeight").unwrap() as f32;
    let dome = lib2::dome_standards(&ca).unwrap();
    let oh = eo_props::overhead::OverheadJs::load().unwrap();
    let off = LibExtras { overhead: Some(&oh), luminaires: true, ..Default::default() };
    let on = LibExtras { arm_lamp_m: Some(mount), ..off };
    use eo_render::props_lib::{P_LAMP_GLOW, PropLibrary};
    assert_ne!(PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &on, dome), "on and off cook different libraries");
    let glass = |x: &LibExtras| -> Option<Vec<([f32; 3], [f32; 4])>> {
        let l = PropLibrary::cook_full(&paths.repo_root, &js, lens, x, dome).unwrap();
        let m = l.meshes.get(l.models[lib2::OH_COBRA_ARM as usize].meshes[0] as usize)?;
        let ix = &l.indices[m.first as usize..(m.first + m.count) as usize];
        let v = ix.iter().map(|&i| l.vertices[(m.base_vertex + i as i32) as usize]);
        Some(v.filter(|v| l.materials[v.material as usize].flags & P_LAMP_GLOW != 0).map(|v| (v.pos, l.materials[v.material as usize].emissive)).collect())
    };
    if !there {
        eprintln!("SKIP: no cobra arm GLB in this checkout");
        return;
    }
    let (dark, lit) = (glass(&off).unwrap(), glass(&on).unwrap());
    assert!(dark.is_empty(), "off: the arm's glass as before");
    assert!(!lit.is_empty(), "on: the lens is lit");
    for a in 0..2 {
        let (lo, hi) = lit.iter().fold((f32::MAX, f32::MIN), |(lo, hi), (p, _)| (lo.min(p[a]), hi.max(p[a])));
        let want = eo_props::overhead::COBRA_LENS_M[a] as f32;
        assert!(((lo + hi) * 0.5 - want).abs() < 0.005, "axis {a}: the glass {lo}..{hi}, the light at {want}");
    }
    let [kind, _, height, share] = lit[0].1;
    assert_eq!((kind, share), (2.0, 1.0), "one flat lens");
    assert!((height - mount - 0.203).abs() < 0.005, "the lens's height over the ground: {height}");
}

/// The species' own distant forms (`--species-lod`, `LibExtras::species_lod`):
/// off, every street species' window and far forms are one tree (street-ash, the
/// export's silhouette 0) as before; on, they are as varied as the near forms
/// (each species' own, from the same cooked species as its near form), the near
/// forms and level edges are untouched, and the cache keys differ.
#[test]
fn props2_species_lod_only_with_its_switch() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let off = LibExtras { ez: Some(&ez), ..Default::default() };
    let on = LibExtras { species_lod: true, ..off };
    assert!(!LibExtras::default().species_lod, "off by default");
    assert_ne!(PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &on, dome), "on and off cook different libraries");
    let lib_off = PropLibrary::cook_full(&paths.repo_root, &js, lens, &off, dome).unwrap();
    let lib_on = PropLibrary::cook_full(&paths.repo_root, &js, lens, &on, dome).unwrap();
    assert_eq!(lib_off.tree_species, lib_on.tree_species);
    let n = lib_on.tree_species.len();
    assert!(n > 1, "{n} street species");
    let model = |l: &PropLibrary, i: usize| l.models[lib2::TREE_BASE as usize + i];
    let distinct = |l: &PropLibrary, k: usize| (0..n).map(|i| model(l, i).meshes[k]).collect::<std::collections::BTreeSet<_>>().len();
    assert_eq!(distinct(&lib_off, 1), 1, "off: one window form for every species (the bug kept as the off path)");
    assert_eq!(distinct(&lib_off, 2), 1, "off: one far form for every species");
    let near = distinct(&lib_on, 0);
    assert_eq!(distinct(&lib_on, 1), near, "on: the window forms as varied as the near forms");
    assert_eq!(distinct(&lib_on, 2), near, "on: the far forms as varied as the near forms");
    for i in 0..n {
        let (mo, mn) = (model(&lib_off, i), model(&lib_on, i));
        assert_eq!(mo.lod, mn.lod, "{}: level edges untouched", lib_on.tree_species[i]);
        let tris = |l: &PropLibrary, m: u32| l.meshes[m as usize].count + l.meshes[m as usize].cut_count;
        assert_eq!(tris(&lib_off, mo.meshes[0]), tris(&lib_on, mn.meshes[0]), "{}: near form untouched", lib_on.tree_species[i]);
    }
    // two species with different near forms have different window and far forms.
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (model(&lib_on, i), model(&lib_on, j));
            if a.meshes[0] != b.meshes[0] {
                assert!(a.meshes[1] != b.meshes[1] && a.meshes[2] != b.meshes[2], "{} and {} share a distant form", lib_on.tree_species[i], lib_on.tree_species[j]);
            }
        }
    }
}

/// The crown cores' switch (`--tree-crowns`, `LibExtras::tree_crowns`): off, the
/// library is the one before it (no crown material, the trees' meshes and level
/// edges as they were); on, every leafy species' window and far forms gain the
/// core's triangles in their cutout part, the near forms are untouched, the trees
/// end at the distant cards' hand-over, and the cache keys differ.
#[test]
fn props2_tree_crowns_only_with_their_switch() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let off = LibExtras { ez: Some(&ez), ..Default::default() };
    let on = LibExtras { tree_crowns: true, ..off };
    assert!(!LibExtras::default().tree_crowns, "off by default");
    let lib_off = PropLibrary::cook_full(&paths.repo_root, &js, lens, &off, dome).unwrap();
    let lib_on = PropLibrary::cook_full(&paths.repo_root, &js, lens, &on, dome).unwrap();
    assert_ne!(PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &on, dome), "on and off cook different libraries");
    assert!(lib_off.materials.iter().all(|m| m.flags & lib2::P_CROWN == 0), "off: no crown material");
    assert_eq!(lib_on.materials.iter().filter(|m| m.flags & lib2::P_CROWN != 0).count(), 1, "on: one crown material");
    for (i, sp) in lib_off.tree_species.iter().enumerate() {
        let (mo, mn) = (lib_off.models[(lib2::TREE_BASE as usize) + i], lib_on.models[(lib2::TREE_BASE as usize) + i]);
        assert_eq!(mo.lod[3], 360.0, "{sp}: off, the trees end where they did");
        assert_eq!(mn.lod[3], eo_render::hlod_trees::CROWN_FAR_M, "{sp}: on, at the distant cards' hand-over");
        assert_eq!(mo.lod[..3], mn.lod[..3]);
        let tris = |l: &PropLibrary, m: u32| {
            let g = l.meshes[m as usize];
            (g.count / 3, g.cut_count / 3)
        };
        assert_eq!(tris(&lib_off, mo.meshes[0]), tris(&lib_on, mn.meshes[0]), "{sp}: the near form is untouched");
        let leafy = eo_props::eztree::ez_species(sp).unwrap().crown_cover;
        for k in 1..3 {
            let (o, n) = (tris(&lib_off, mo.meshes[k]), tris(&lib_on, mn.meshes[k]));
            assert_eq!(o.0, n.0, "{sp} form {k}: the opaque part is untouched");
            if leafy {
                assert!(n.1 > o.1, "{sp} form {k}: a crown core in the cutout part");
            }
        }
    }
}

/// The arbor trees' switches (`--arbor`, `--leaf-pbr`; `LibExtras::arbor`, `leaf_pbr`): off, the
/// library is the one before them, byte for byte (`--leaf-pbr` alone changes nothing); on, the
/// arbor models past the render range, their meshes the library's last (the far forms shared by
/// their group), every earlier vertex, index, mesh, model and material as before, one kit layer
/// and leaf material a species; with `--leaf-pbr` the leaf materials carry their optics and the
/// geometry is the same; the three cook different libraries.
#[test]
fn props2_arbor_only_with_its_switch() {
    use eo_render::props_lib2::arbor_models::{ARBOR_BASE, ARBOR_MODELS};
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let arbor = eo_props::arbor::cook_all(None).unwrap();
    let off = LibExtras { ez: Some(&ez), ..Default::default() };
    let pbr_alone = LibExtras { leaf_pbr: true, ..off };
    let on = LibExtras { arbor: Some(&arbor), ..off };
    let pbr = LibExtras { leaf_pbr: true, ..on };
    assert!(LibExtras::default().arbor.is_none() && !LibExtras::default().leaf_pbr, "off by default");
    let cook = |x: &LibExtras| PropLibrary::cook_full(&paths.repo_root, &js, lens, x, dome).unwrap();
    let (lib_off, lib_alone, lib_on, lib_pbr) = (cook(&off), cook(&pbr_alone), cook(&on), cook(&pbr));
    let bytes = |l: &PropLibrary| {
        [bytemuck::cast_slice::<_, u8>(&l.vertices).to_vec(), bytemuck::cast_slice(&l.indices).to_vec(), bytemuck::cast_slice(&l.meshes).to_vec(), bytemuck::cast_slice(&l.models).to_vec(), bytemuck::cast_slice(&l.materials).to_vec()]
    };
    // off
    assert!(lib_off.arbor.is_none() && !lib_off.leaf_pbr);
    assert_eq!(lib_off.models.len(), (lib2::RENDER_MODEL_COUNT).max(eo_props::MODEL_COUNT), "off: the models array as before");
    assert!(bytes(&lib_off) == bytes(&lib_alone) && lib_off.layers == lib_alone.layers && !lib_alone.leaf_pbr, "--leaf-pbr without --arbor changes nothing");
    assert_eq!(PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &pbr_alone, dome));
    // on
    let a = lib_on.arbor.clone().expect("on: the arbor trees cooked");
    assert_eq!(a.first_mesh as usize, lib_off.meshes.len(), "the arbor meshes are the library's last");
    let groups = eo_props::arbor::TAXA.len() * eo_props::arbor::VARIANTS / eo_props::arbor::FAR_SHARE;
    assert_eq!(lib_on.meshes.len() - lib_off.meshes.len(), 2 * ARBOR_MODELS as usize + groups, "near and mid a variant, far a group");
    let prefix = |on: &[u8], off: &[u8]| on.len() >= off.len() && on[..off.len()] == *off;
    let (bo, bn) = (bytes(&lib_off), bytes(&lib_on));
    for (k, what) in ["vertices", "indices", "meshes", "models", "materials"].iter().enumerate() {
        assert!(prefix(&bn[k], &bo[k]), "on: every earlier {what} as before");
    }
    assert_eq!(lib_on.models.len(), (ARBOR_BASE + ARBOR_MODELS) as usize);
    assert_eq!(&lib_on.layers[..lib_off.layers.len()], &lib_off.layers[..]);
    assert_eq!(a.layers.len(), eo_props::arbor::TAXA.len(), "a kit layer a species");
    for m in 0..ARBOR_MODELS {
        let model = lib_on.models[(ARBOR_BASE + m) as usize];
        assert!(model.meshes[..3].iter().all(|&k| k >= a.first_mesh && (k as usize) < lib_on.meshes.len()), "arbor model {m}: its own meshes");
        assert_eq!(model.lod, lib_on.models[lib2::TREE_BASE as usize].lod, "arbor model {m}: the street trees' level edges");
        let tris = |k: u32| (lib_on.meshes[k as usize].count + lib_on.meshes[k as usize].cut_count) / 3;
        assert!(tris(model.meshes[0]) <= 6000 && tris(model.meshes[1]) <= 900, "arbor model {m}: {} / {} triangles", tris(model.meshes[0]), tris(model.meshes[1]));
    }
    let leaf = |l: &PropLibrary| l.materials.iter().filter(|m| m.flags & eo_render::props_lib::P_LEAF != 0 && m.flags & eo_render::props_lib::P_GLB_MAPS != 0 && m.flags & eo_render::props_lib::P_BIG == 0).copied().collect::<Vec<_>>();
    assert_eq!(leaf(&lib_on).len(), eo_props::arbor::TAXA.len(), "a leaf material a species");
    assert!(leaf(&lib_on).iter().all(|m| m.emissive == [0.0; 4]), "without --leaf-pbr no optics in the leaf materials");
    // --leaf-pbr
    assert!(lib_pbr.leaf_pbr && !lib_on.leaf_pbr);
    assert!(leaf(&lib_pbr).iter().all(|m| m.emissive[3] > m.params[0] && m.rough_flatten > 0.0 && m.thin_absorption > 0.0), "the leaf optics: the lower face rougher, transmission, thickness");
    assert_eq!(bn[0], bytes(&lib_pbr)[0], "the same geometry");
    let keys = [PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &on, dome), PropLibrary::key_with(&js, &pbr, dome)];
    assert!(keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2], "three libraries");
}

/// (`--grown-trees`) Off by default (no heroes given): the arbor library as before. On: each
/// pollarded London plane slot takes its hero level (eo-props `arbor::hero3`, every leaf on its
/// shoot) as its close mesh (`meshes[3]`, to `HERO_RANGE_M`), one mesh a hero after every earlier
/// one; every earlier vertex, index, mesh, material and kit layer as before, every other model
/// as before byte for byte, a hero slot's three levels and other edges as before; a kit layer and
/// a leaf material a leaf map, plus the bark's; nothing missing; the keys differ.
#[test]
fn props2_grown_trees_only_with_their_switch() {
    use eo_props::arbor::{Taxon, hero3, slot};
    use eo_render::props_lib2::arbor_hero::HERO_RANGE_M;
    use eo_render::props_lib2::arbor_models::ARBOR_BASE;
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let arbor = eo_props::arbor::cook_all(None).unwrap();
    let heroes = hero3::cook_heroes(None, eo_props::arbor::grow3::Season::May).unwrap();
    assert!(LibExtras::default().heroes.is_none(), "off by default");
    let off = LibExtras { ez: Some(&ez), arbor: Some(&arbor), leaf_pbr: true, ..Default::default() };
    let on = LibExtras { heroes: Some(heroes.as_slice()), ..off };
    let cook = |x: &LibExtras| PropLibrary::cook_full(&paths.repo_root, &js, lens, x, dome).unwrap();
    let (lib_off, lib_on) = (cook(&off), cook(&on));
    assert!(!lib_on.missing.iter().any(|m| m.contains("grown trees")), "{:?}", lib_on.missing);
    assert!(lib_on.sources.iter().any(|s| s.starts_with(&format!("grown trees: {} pollarded plane hero levels", heroes.len()))), "{:?}", lib_on.sources.last());
    let prefix = |on: &[u8], off: &[u8]| on.len() > off.len() && on[..off.len()] == *off;
    assert!(prefix(bytemuck::cast_slice(&lib_on.vertices), bytemuck::cast_slice(&lib_off.vertices)), "every earlier vertex as before");
    assert!(prefix(bytemuck::cast_slice(&lib_on.indices), bytemuck::cast_slice(&lib_off.indices)), "every earlier index as before");
    assert!(prefix(bytemuck::cast_slice(&lib_on.meshes), bytemuck::cast_slice(&lib_off.meshes)), "every earlier mesh as before");
    assert!(prefix(bytemuck::cast_slice(&lib_on.materials), bytemuck::cast_slice(&lib_off.materials)), "every earlier material as before");
    assert_eq!(lib_on.meshes.len() - lib_off.meshes.len(), heroes.len(), "one mesh a hero");
    assert_eq!(lib_on.layers.len() - lib_off.layers.len(), 5, "a kit layer a leaf map and the bark's");
    assert_eq!(lib_on.materials.len() - lib_off.materials.len(), 5, "a leaf material a leaf map and the wood's");
    assert_eq!(&lib_on.layers[..lib_off.layers.len()], &lib_off.layers[..]);
    let slots: Vec<usize> = heroes.iter().map(|h| (ARBOR_BASE as usize) + slot(Taxon::LondonPlane, h.variant)).collect();
    assert_eq!(lib_on.models.len(), lib_off.models.len());
    for (k, (a, b)) in lib_off.models.iter().zip(&lib_on.models).enumerate() {
        if slots.contains(&k) {
            assert_eq!(a.meshes[3], eo_render::props_lib::NONE, "model {k}: no close level before");
            assert!(b.meshes[3] as usize >= lib_off.meshes.len(), "model {k}: its hero level among the new meshes");
            assert_eq!(a.meshes[..3], b.meshes[..3], "model {k}: its three levels as before");
            assert_eq!(b.lod, [a.lod[0], a.lod[1], HERO_RANGE_M, a.lod[3]], "model {k}: its close level to {HERO_RANGE_M} m");
            assert!(b.radius >= a.radius, "model {k}: its sphere holds every level");
            let m = lib_on.meshes[b.meshes[3] as usize];
            assert!(m.cut_count > 0 && m.count > 0, "model {k}: wood and leaves");
        } else {
            assert_eq!(bytemuck::bytes_of(a), bytemuck::bytes_of(b), "model {k}: as before");
        }
    }
    assert_ne!(PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &on, dome));
}

/// (`--tree-impostors`) Off by default, the library as before byte for byte; on, every street
/// tree model (the ez species' and the arbor slots') takes its mid level's end as its camera end
/// (`cast[2]`, props_cull.wgsl `ti:`) and nothing else changes; the keys differ.
#[test]
fn props2_tree_impostors_only_with_their_switch() {
    use eo_render::props_lib2::arbor_models::{ARBOR_BASE, ARBOR_MODELS};
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let arbor = eo_props::arbor::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    assert!(!LibExtras::default().tree_impostors, "off by default");
    let off = LibExtras { ez: Some(&ez), arbor: Some(&arbor), ..Default::default() };
    let on = LibExtras { tree_impostors: true, ..off };
    let cook = |x: &LibExtras| PropLibrary::cook_full(&paths.repo_root, &js, lens, x, dome).unwrap();
    let (lib_off, lib_on) = (cook(&off), cook(&on));
    let geometry = |l: &PropLibrary| [bytemuck::cast_slice::<_, u8>(&l.vertices).to_vec(), bytemuck::cast_slice(&l.indices).to_vec(), bytemuck::cast_slice(&l.meshes).to_vec(), bytemuck::cast_slice(&l.materials).to_vec()];
    assert!(geometry(&lib_off) == geometry(&lib_on) && lib_off.layers == lib_on.layers, "the same geometry, materials and maps");
    assert!(lib_off.models.iter().all(|m| m.cast[2] == 0), "off: no camera end anywhere");
    let species = lib_off.tree_species.len() as u32;
    assert!(species > 0);
    let street = |k: usize| (lib2::TREE_BASE..lib2::TREE_BASE + species).contains(&(k as u32)) || (ARBOR_BASE..ARBOR_BASE + ARBOR_MODELS).contains(&(k as u32));
    for (k, (a, b)) in lib_off.models.iter().zip(&lib_on.models).enumerate() {
        if street(k) && a.meshes[0] != eo_render::props_lib::NONE {
            assert_eq!(b.cast[2], 1, "model {k}: a camera end, at its mid level's end");
            assert_eq!(b.lod[1], lib2::TREE_MID_END_M);
            assert_eq!(b.lod, a.lod, "model {k}: its levels and draw distance (its sun casters') as before");
            assert!(a.meshes == b.meshes && a.center == b.center && a.radius == b.radius && [a.cast[0], a.cast[1], a.cast[3]] == [b.cast[0], b.cast[1], b.cast[3]]);
        } else {
            assert_eq!(bytemuck::bytes_of(a), bytemuck::bytes_of(b), "model {k}: as before");
        }
    }
    assert_ne!(PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &on, dome));
}

fn kinds_fade_wires_lights(ctx: &GpuContext, r: Renderer, lib: eo_render::props_lib::PropLibrary) {
    let ctx = ctx;
    // A prop file left out of this checkout draws a proxy; one that is there must verify.
    let refused: Vec<&String> = lib.missing.iter().filter(|m| m.contains("refused")).collect();
    assert!(refused.is_empty(), "every props2 asset present verifies: {refused:?}");
    if !lib.missing.is_empty() {
        eprintln!("props2: not in this checkout, proxies drawn: {:?}", lib.missing);
    }
    assert!(!lib.tree_species.is_empty(), "the ez-tree species are in the library");
    for m in [Model::Hydrant as u32, Model::Planter as u32, Model::SignalCabinet as u32, lib2::TREE_BASE, lib2::OH_DIST_POLE, lib2::OH_SIGN_BASE] {
        assert!(lib.models[m as usize].lod[3] > 0.0 && lib.models[m as usize].meshes[0] != eo_render::props_lib::NONE, "model {m} is built");
    }
    let p = r.props.get().unwrap();
    let cam = Camera::new(Vec3::new(0.0, 1.7, 0.0), 0.0, 0.0, W as f32 / H as f32);
    // A hydrant whose sphere distance is inside its level-0 cross-fade band (edge lod.x, band 12 %).
    let hm = lib.models[Model::Hydrant as usize];
    let want = hm.lod[0] * (1.0 - 0.06);
    let z = -((want + hm.radius).powi(2) - (1.7 - hm.center[1]).powi(2)).max(1.0).sqrt();
    let stop = eo_props::JsProps::load().unwrap().signs.faces.iter().position(|f| f == "stop").unwrap_or(0) as u32;
    let list = vec![
        inst_id(lib2::TREE_BASE, Vec3::new(-7.0, 0.0, -15.0), [1.0; 3], 0),                 // 0 visible (ez-tree)
        inst_id(Model::Hydrant as u32, Vec3::new(1.5, 0.0, -6.0), [1.0; 3], 0),           // 1 visible (GLB, level 0)
        inst_id(Model::SignPlate as u32, Vec3::new(-1.0, 1.6, -5.0), [0.75, 0.75, 1.0], stop), // 2 visible (legend)
        inst_id(Model::Hydrant as u32, Vec3::new(0.0, 0.0, z), [1.0; 3], 0),               // 3 in the fade band: views 4 and 5
        inst_id(Model::Hydrant as u32, Vec3::new(0.0, 0.0, -140.0), [1.0; 3], 0),          // 4 past the JS near ring: not drawn
        inst_id(lib2::OH_SIGN_BASE, Vec3::new(4.0, 0.0, -12.0), [1.0; 3], 0),              // 5 visible (sign assembly)
    ];
    r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::cast_slice(&list));
    p.set_high_water(list.len() as u32);
    // Wires: one in view, one behind the wall (Hi-Z), one far away (past the fade).
    let wires = [
        GpuWireSeg { a: [-10.0, 6.0, -20.0], radius: 0.014, b: [10.0, 6.0, -20.0], kind: 0 },
        GpuWireSeg { a: [-5.0, 2.0, -45.0], radius: 0.014, b: [5.0, 2.0, -45.0], kind: 0 },
        GpuWireSeg { a: [-5.0, 6.0, -600.0], radius: 0.014, b: [5.0, 6.0, -600.0], kind: 0 },
    ];
    r.write(&ctx.queue, Target::PropWires, 0, bytemuck::cast_slice(&wires));
    p.set_wire_high_water(wires.len() as u32);
    let without_wires = {
        p.set_wire_high_water(0);
        let f = frame(&ctx, &r, &cam, 3);
        p.set_wire_high_water(wires.len() as u32);
        f
    };
    let with_wires = frame(&ctx, &r, &cam, 3);
    let s = p.stats_readback(&ctx).unwrap();
    assert_eq!(s[0], 4, "camera view: tree, hydrant, plate, sign assembly (got {s:?})");
    assert_eq!((s[8], s[10]), (1, 1), "the fading hydrant is drawn twice, leaving level and arriving level (got {s:?})");
    assert_eq!(p.wire_drawn_readback(&ctx).unwrap(), 1, "only the wire in view and in front of the wall is drawn");
    r.set_occlusion(false);
    let _ = frame(&ctx, &r, &cam, 3);
    assert_eq!(p.wire_drawn_readback(&ctx).unwrap(), 2, "occlusion off: the wire behind the wall is drawn too");
    r.set_occlusion(true);
    // The wire darkens its pixels (a thin ribbon at least a pixel wide along its length).
    let (wx0, wy) = project(&cam, Vec3::new(-1.0, 6.0, -20.0));
    let (wx1, _) = project(&cam, Vec3::new(6.0, 6.0, -20.0));
    let lum = |v: &[f32], i: usize| 0.2126 * v[i * 3] + 0.7152 * v[i * 3 + 1] + 0.0722 * v[i * 3 + 2];
    let mut cols = 0;
    for x in wx0.min(wx1)..wx0.max(wx1) {
        if (wy.saturating_sub(2)..(wy + 3).min(H as usize)).any(|y| lum(&without_wires, y * W as usize + x) - lum(&with_wires, y * W as usize + x) > 0.01) {
            cols += 1;
        }
    }
    let span = wx0.abs_diff(wx1);
    assert!(cols * 10 >= span * 8, "the wire is continuous across the frame: {cols} of {span} columns darkened");
    // Without the fade feature the band hydrant is a plain level-0 instance.
    p.set_features(eo_render::props::F_ALL & !eo_render::props::F_FADE);
    let _ = frame(&ctx, &r, &cam, 3);
    let s = p.stats_readback(&ctx).unwrap();
    assert_eq!((s[0], s[8], s[10]), (5, 0, 0), "no cross-fade with the feature off (got {s:?})");
    p.set_features(eo_render::props::F_ALL);
    // The lamp-light side table round-trips.
    let lights = [GpuLampLight { pos: [1.0, 7.4, 2.0], range: 24.0, colour: [1.0, 0.8, 0.6], intensity: 150.0, angle: 1.1, penumbra: 0.4, decay: 2.0, source_lift: 0.5, kind: Model::LampCobra as u32, pad: [0; 3] }; 2];
    r.write(&ctx.queue, Target::PropLights, 64, bytemuck::cast_slice(&lights));
    p.set_light_count(&ctx.queue, 3);
    let read = |b: &wgpu::Buffer, n: u64| {
        let st = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b, 0, &st, 0, n);
        ctx.queue.submit([enc.finish()]);
        read_mapped(&ctx, &st).unwrap()
    };
    let got: Vec<GpuLampLight> = bytemuck::pod_collect_to_vec(&read(p.lights_buffer(), 192));
    assert_eq!(&got[1..3], &lights, "the lights are where the tile's range put them");
    let count: Vec<u32> = bytemuck::pod_collect_to_vec(&read(p.light_count_buffer(), 16));
    assert_eq!(count[0], 3, "the light count is the high-water mark");
}

#[test]
fn props2_boats_cook_only_with_their_bodies() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let bodies = eo_props::boats::load_bodies(&paths.repo_root).unwrap();
    let off = LibExtras::default();
    let on = LibExtras { boats: Some(&bodies), ..off };
    assert!(LibExtras::default().boats.is_none(), "off by default");
    assert_ne!(PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &on, dome), "on and off cook different libraries");
    let lib_off = PropLibrary::cook_full(&paths.repo_root, &js, lens, &off, dome).unwrap();
    let lib_on = PropLibrary::cook_full(&paths.repo_root, &js, lens, &on, dome).unwrap();
    assert!(lib_on.missing.iter().all(|m| !m.starts_with("boat ")), "every boat file read: {:?}", lib_on.missing);
    assert_eq!(lib_on.meshes.len(), lib_off.meshes.len() + 3 * eo_props::boats::BODIES.len(), "three levels per body");
    assert!(lib_on.meshes.len() as u32 <= eo_render::props::PROP_MESH_MAX, "the cull pass takes PROP_MESH_MAX meshes");
    for (i, b) in bodies.iter().enumerate() {
        let id = lib2::BOAT_BASE as usize + i;
        assert!(lib_off.models[id].meshes[0] == eo_render::props_lib::NONE, "off: no {} model", b.name);
        let m = lib_on.models[id];
        assert!(m.meshes[0] != m.meshes[1] && m.meshes[1] != m.meshes[2], "{}: three levels", b.name);
        assert!(lib_on.triangles(m.meshes[0]) > lib_on.triangles(m.meshes[2]), "{}: the far level is the lighter", b.name);
        assert_eq!(m.lod, lib2::BOAT_LOD);
        // The bounding sphere holds the hull (half its length) and reaches the masthead.
        assert!(m.radius >= b.loa as f32 / 2.0 - 0.05 && m.radius < (b.loa + b.height + b.draft) as f32, "{}: radius {}", b.name, m.radius);
    }
}

/// The SFMTA sign plates' Blender models (eo-props `sign_models`, eo-app `--no-sign-models`):
/// cooked only when given, one model of three levels per modelled inventory face, in the
/// code-built plate's frame (the plate frame a unit square about the origin, the post axis
/// behind it), the library within the cull pass's mesh limit with the boats as well.
#[test]
fn props2_sign_models_cook_only_when_given() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let signs = eo_props::sign_models::load(&paths.repo_root, &js.signs.faces).unwrap();
    let bodies = eo_props::boats::load_bodies(&paths.repo_root).unwrap();
    let off = LibExtras { boats: Some(&bodies), ..Default::default() };
    let on = LibExtras { sign_models: Some(&signs), ..off };
    assert!(LibExtras::default().sign_models.is_none(), "off by default");
    assert_ne!(PropLibrary::key_with(&js, &off, dome), PropLibrary::key_with(&js, &on, dome), "on and off cook different libraries");
    let lib_off = PropLibrary::cook_full(&paths.repo_root, &js, lens, &off, dome).unwrap();
    let lib_on = PropLibrary::cook_full(&paths.repo_root, &js, lens, &on, dome).unwrap();
    assert!(lib_on.missing.iter().all(|m| !m.starts_with("sign model ")), "every sign model file read: {:?}", lib_on.missing);
    // per face: two levels per wear variant and the far level they share.
    let per_face = |f: &eo_props::sign_models::SignModel| 2 * f.variants.len() + 1;
    assert_eq!(lib_on.meshes.len(), lib_off.meshes.len() + signs.faces.iter().map(per_face).sum::<usize>(), "two levels per variant and one far level per face");
    assert!(lib_on.meshes.len() as u32 <= eo_render::props::PROP_MESH_MAX, "within the cull pass's mesh limit: {}", lib_on.meshes.len());
    assert!(signs.faces.iter().any(|f| f.face == "stop"), "the STOP plate has a model");
    for f in &signs.faces {
        for wear in 0..f.variants.len() as u32 {
            let id = lib2::sign_model_id(f.face_index as u32, wear) as usize;
            assert!(lib_off.models[id].meshes[0] == eo_render::props_lib::NONE, "off: no {} model", f.face);
            let m = lib_on.models[id];
            assert!(m.meshes.iter().take(3).all(|&k| k != eo_render::props_lib::NONE), "{} {wear}: three levels", f.face);
            assert!(lib_on.triangles(m.meshes[0]) > lib_on.triangles(m.meshes[2]), "{} {wear}: the far level is the lighter", f.face);
            assert_eq!(m.meshes[2], lib_on.models[lib2::sign_model_id(f.face_index as u32, 0) as usize].meshes[2], "{} {wear}: the far level shared", f.face);
            assert_eq!(m.lod, lib2::SIGN_MODEL_LOD);
            // the plate frame is a unit square: the sphere holds it, and no more than the plate and its bracket.
            assert!(m.radius > 0.45 && m.radius < 1.0, "{} {wear}: radius {}", f.face, m.radius);
        }
    }
}

/// A moored boat drawn in its pose on the sea (props_types.wgsl `pr_afloat`; the pose is
/// eo-player's physics, eo-app boats.rs): a roll and a pitch in its instance word turn it;
/// with the switch off (eo-app `--no-boat-motion`) it is drawn at rest whatever the word
/// says. The shader's constants are the Rust ones.
#[test]
fn props2_boats_drawn_in_their_pose_only_with_their_switch() {
    let src = include_str!("../src/props_types.wgsl");
    assert!(src.contains(&format!("const PR_F_AFLOAT: u32 = {}u;", eo_render::props::F_AFLOAT)), "PR_F_AFLOAT is F_AFLOAT");
    assert!(src.contains(&format!("const PR_AFLOAT_BIT: u32 = 0x{:08x}u;", eo_props::boats::AFLOAT_BIT)), "PR_AFLOAT_BIT is boats::AFLOAT_BIT");
    assert!(eo_render::props::F_ALL & eo_render::props::F_AFLOAT != 0, "on by default");
    let ctx = ctx();
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    boxed(&mut v, &mut i, &mut o, Vec3::new(-300.0, -3.0, -300.0), Vec3::new(300.0, -2.0, 300.0));
    let r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let bodies = eo_props::boats::load_bodies(&paths.repo_root).unwrap();
    let x = LibExtras { boats: Some(&bodies), ..Default::default() };
    let lib = PropLibrary::cook_full(&paths.repo_root, &js, lens, &x, lib2::dome_standards(&ca).unwrap()).unwrap();
    r.attach_props(&ctx, &lib).unwrap();
    // each frame on its own: no resolve history, no exposure adaptation.
    r.look.set_sky_options(eo_render::sky::SkyOptions { taa: false, adaptation: false, rain: false, wet: false, ssr: false, ..Default::default() });
    let p = r.props.get().unwrap();
    // The sail yacht side on, 16 m off, its mast in view.
    let cam = Camera::new(Vec3::new(0.0, 4.0, 0.0), 0.0, 0.15, W as f32 / H as f32);
    let boat = |pad: u32| GpuPropInstance { pos: [0.0, 0.0, -16.0], yaw: std::f32::consts::FRAC_PI_2, scale: [1.0; 3], model: lib2::BOAT_BASE, variant: 0, lamp: 0, slope: 0.0, pad };
    let heeled = eo_props::boats::afloat_word(0.08, 0.03);
    let draw = |inst: GpuPropInstance, features: u32| {
        r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::cast_slice(&[inst]));
        p.set_high_water(1);
        p.set_features(features);
        frame(&ctx, &r, &cam, 3)
    };
    // This renderer's frames carry a little noise that turns with the frame count (dither,
    // shadow and sky sampling): a channel counts as changed past 0.1 (HDR), and two draws of
    // one still scene set the bound a still boat keeps (20 to 40 channels of 172,800 here).
    let changed = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| (*x - *y).abs() > 0.1).count();
    let on = eo_render::props::F_ALL;
    let off = on & !eo_render::props::F_AFLOAT;
    let (p1, p2) = (draw(boat(0), on), draw(boat(0), on));
    let noise = changed(&p1, &p2);
    assert!(noise < 200, "two draws of a still scene differ in {noise} channels");
    let still = 2 * noise + 20;
    let s = draw(boat(heeled), off);
    assert!(changed(&p2, &s) <= still, "--no-boat-motion: drawn at rest ({} channels)", changed(&p2, &s));
    let h = draw(boat(heeled), on);
    assert!(changed(&s, &h) > 10 * still, "a roll and a pitch turn the hull ({} channels)", changed(&s, &h));
    // eo-app's boats write their poses every frame through `write_prop_poses`: the same
    // pose as a write, but not a visibility write, so a still view stays quiet and the
    // city's emulated lists keep their motion-aware bounds.
    let rest = draw(boat(0), on);
    let seen = r.vis_writes();
    r.write_prop_poses(&ctx.queue, 0, bytemuck::cast_slice(&[boat(heeled)]));
    assert_eq!(r.vis_writes(), seen, "a pose write is not a visibility write");
    let q = frame(&ctx, &r, &cam, 3);
    // (the frames' noise grows with their count, so the pose is checked against the hull at rest)
    assert!(changed(&rest, &q) > 10 * still, "a pose write turns the hull as a write does ({} channels)", changed(&rest, &q));
    let seen = r.vis_writes();
    r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::cast_slice(&[boat(heeled)]));
    assert!(r.vis_writes() > seen, "a write is a visibility write");
}

/// (G2, `--no-plant-cast-rule`) The plant cast rule's census over a library cooked with the
/// park's plant families on: every model `plant_casters` marks is a plant of
/// `plant_cast_flags` with its drawn height, nothing else is marked, and every model that draws
/// a leaf or meadow material and casts into no cascade of its own is a plant the rule reaches.
/// Prints each family's plant models, the ones the rule alone casts, and their heights against
/// the rule's height for the play camera's near cascade.
#[test]
fn plant_cast_rule_census() {
    use eo_render::props_lib::{NONE, P_LEAF};
    use eo_render::props_lib2::vegetation_models::P_MEADOW;
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let x = LibExtras { ez: Some(&ez), verge_life: true, polo_hedge: true, turf_fibres: true, bedding: true, bed_edges: true, cycle_verge: true, bank_flowers: true, park_birds: true, ..Default::default() };
    let lib = PropLibrary::cook_full(&paths.repo_root, &js, lens, &x, dome).unwrap();
    let foliage = |m: &eo_render::props_lib::GpuPropModel| {
        m.meshes[..3].iter().filter(|&&k| k != NONE).any(|&k| {
            let g = lib.meshes[k as usize];
            [g.first..g.first + g.count, g.cut_first..g.cut_first + g.cut_count].into_iter().flatten().any(|i| {
                let v = lib.vertices[(g.base_vertex + lib.indices[i as usize] as i32) as usize];
                lib.materials[v.material as usize].flags & (P_LEAF | P_MEADOW) != 0
            })
        })
    };
    // h0 for the 60-degree play camera's near cascade (as the look fits it) at the capture
    // set's 13:00 sun on day 265, 52.73 degrees up
    let alt = 52.73f64.to_radians();
    let cam = eo_look::shadow::CascadeCamera { eye: [0.0, 1.7, 0.0], forward: [0.0, 0.0, -1.0], right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], fov_y_deg: 60.0, aspect: 16.0 / 9.0, near: 0.5, far: 20_000.0 };
    let texel = eo_look::shadow::fit_cascades(&cam, [0.0, alt.sin(), alt.cos()], eo_look::shadow::MAP_SIZE)[0].texel_world;
    let h0 = lib2::plant_cast_h0(texel, 52.73);
    let (mut plants, mut ruled, mut over, mut emergent) = (0, 0, 0, 0);
    let mut unreached = vec![];
    for (k, m) in lib.models.iter().enumerate() {
        let flags = lib2::plant_cast_flags(k as u32);
        if m.meshes[..3].iter().all(|&i| i == NONE) {
            assert_eq!(m.cast[1], 0, "model {k}: nothing cooked, nothing marked");
            continue;
        }
        assert_eq!(m.cast[1], flags, "model {k}: its flags");
        let top = f32::from_bits(m.cast[3]);
        if flags == 0 {
            assert_eq!(m.cast[3], 0, "model {k}: no plant, no height");
            if m.cast[0] == 0 && foliage(m) {
                unreached.push(k);
            }
            continue;
        }
        assert!(top > 0.0, "model {k}: a plant with its drawn height");
        plants += 1;
        if flags & lib2::CAST_EMERGENT != 0 {
            emergent += 1;
        } else if m.cast[0] == 0 {
            ruled += 1;
            over += usize::from(top >= h0);
            println!("rule casts model {k}: top {top:.3} m ({})", if top >= h0 { "over h0 at scale 1" } else { "under h0 at scale 1" });
        }
    }
    println!("plant cast census: {plants} plant models, {ruled} cast by the rule alone ({over} over h0 {h0:.4} m at scale 1, near texel {texel:.4} m), {emergent} in water never");
    assert!(unreached.is_empty(), "leaf or meadow models that cast nothing and are no plant: {unreached:?}");
    assert!(ruled >= 20 && over >= 15 && emergent == 2, "{ruled} ruled, {over} over h0, {emergent} emergent");
}

/// Look down at the ground from below the canopy on the shadow side.
/// Moving leaf pixels in the camera must not be mistaken for moving shade.
#[test]
fn virtual_shadow_maps_follow_the_current_tree_wind_phase() {
    use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
    let ctx = ctx();
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut r, lib) = setup2(&ctx);
        // Preserve setup2's fixed sky. A moving subpixel jitter would
        // change the sample positions even at identical wind phases.
        r.look.set_options(&ctx.device, LookOptions { sky: r.look.options.sky, ..opts });
        r.look.set_time_of_day(15.);
        let [x, y, z] = r.look.frame().key_dir.map(|v| v as f32);
        let away = -Vec3::new(x, 0., z).normalize();
        let props = r.props.get().unwrap();
        let tree = lib.models[lib2::TREE_BASE as usize];
        let scale = 3.5 / tree.center[1];
        let instance = inst_id(lib2::TREE_BASE, Vec3::ZERO, [scale; 3], 0);
        r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::bytes_of(&instance));
        props.set_high_water(1);
        props.set_features(eo_render::props::F_WIND);
        let reach = 4.5 * x.hypot(z) / y;
        let cam = Camera::new(away * (reach + 1.) + Vec3::Y * 2., (-away.x).atan2(away.z), -1.11, W as f32 / H as f32);
        let draw = |time| {
            props.set_time(time);
            frame(&ctx, &r, &cam, 1)
        };
        draw(1.);
        let a = draw(1.);
        let b = draw(5.);
        let repeat = draw(1.);
        let st = r.virtual_shadow_stats();
        assert_eq!(st["active"], true, "{st}");
        assert_eq!(st["posed_redraws"], st["mapped"], "{st}");
        assert_eq!(st["static_redraws"], 0, "{st}");
        assert!(a == repeat, "wind phase did not restore the same canopy shadow");
        let changed = a.chunks_exact(3).zip(b.chunks_exact(3))
            .filter(|(a,b)| (a[1] - b[1]).abs() > 0.01).count();
        eprintln!("{changed} wind-responsive ground pixels, pages {st}");
        assert!(changed > 8, "only {changed} ground pixels followed the wind");
        props.set_features(0);
        assert!(draw(1.) == draw(5.), "time changed the receiver with wind disabled");
    });
}
