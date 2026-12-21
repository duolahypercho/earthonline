//! One offscreen device and the ordinary flight worker, terrain and kit draws.
//! Requires both local packages. No live host, window or simulation loop.
use super::*;
use eo_assets::kit::{self as maps, KitLibrary};
use eo_render::{
    GpuContext, GpuOptions, KitUpload, Renderer, RendererInit,
    authored::{AuthoredSet, F_GLASS},
    kit::{KitSet, is_glass_part},
    scene::{GpuObject, ObjectKind, Vertex},
    wgpu,
};
use std::{collections::HashSet, path::Path};

// Shader profiles are process-wide. Keep libtest arguments separate
// from the options passed to the game renderer.
fn require_serial_gpu_case(exact: bool) -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).take_while(|s| s != "--").collect();
    anyhow::ensure!(args.iter().any(|s| s == "--test-threads=1"),
        "isolate the city shader profile");
    anyhow::ensure!(!exact || args.iter().any(|s| s == "--exact"),
        "select only the requested regional GPU test");
    Ok(())
}

const W: u32 = 512;
const H: u32 = 384;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

// Both debug IDs are cleared to u32::MAX over terrain and sky.
struct FrameReadback {
    z_stabilize: bool,
    rgba: Vec<u8>,
    hdr: Vec<u64>,
    ids: Vec<(u32, u32)>,
    depth: Vec<f32>,
}

fn capture(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    scene: &Arc<Scene>,
    cam: &Camera,
    label: &str,
) -> Result<FrameReadback> {
    let size = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let texture = |format| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            format,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let color = texture(FORMAT);
    let ids = texture(eo_render::IDS_FORMAT);
    let depth = texture(eo_render::DEPTH_FORMAT);
    let plane = u64::from(W * H * 4);
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: plane * 6,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    renderer.set_planet(ctx, Some(scene), false);
    renderer.look.sky.snap_adaptation();
    renderer.update(&ctx.queue, cam);
    assert_eq!(renderer.look.sky.jitter(), [0.; 2]);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    renderer.encode_with_ids(
        &mut encoder,
        &color.create_view(&Default::default()),
        None,
        &depth.create_view(&Default::default()),
        Some(&ids.create_view(&Default::default())),
        None,
    );
    let hdr = renderer.look.hdr_target(W, H);
    assert_eq!(hdr.texture().format(), eo_render::look::HDR_FORMAT);
    for (t, offset, bpp) in [
        (&color, 0, 4), (&ids, plane, 8), (&depth, 3 * plane, 4),
        (hdr.texture(), 4 * plane, 8),
    ] {
        let mut src = t.as_image_copy();
        if offset == 3 * plane {
            src.aspect = wgpu::TextureAspect::DepthOnly;
        }
        encoder.copy_texture_to_buffer(
            src,
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(W * bpp),
                    rows_per_image: Some(H),
                },
            },
            size,
        );
    }
    ctx.queue.submit([encoder.finish()]);
    let bytes = eo_render::read_mapped(ctx, &buffer)?;
    let (rgba, data) = bytes.split_at(plane as usize);
    let (ids, data) = data.split_at(2 * plane as usize);
    let (depth, hdr) = data.split_at(plane as usize);
    if let Some(dir) = std::env::var_os("EO_PLANET_TEST_FRAMES") {
        std::fs::create_dir_all(&dir)?;
        let file = std::fs::File::create(Path::new(&dir).join(format!("{label}.png")))?;
        let mut png = png::Encoder::new(file, W, H);
        png.set_color(png::ColorType::Rgba);
        png.write_header()?.write_image_data(rgba)?;
    }
    Ok(FrameReadback {
        z_stabilize: renderer.look.compiled_features().z_stabilize,
        rgba: rgba.to_vec(),
        hdr: bytemuck::pod_collect_to_vec(hdr),
        ids: ids
            .chunks_exact(8)
            .map(|b| {
                (
                    u32::from_le_bytes(b[..4].try_into().unwrap()),
                    u32::from_le_bytes(b[4..].try_into().unwrap()),
                )
            })
            .collect(),
        depth: depth
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    })
}

fn verify_pixels(
    name: &str,
    frame: &FrameReadback,
    bare: &FrameReadback,
    scene: &Scene,
    camera: &Camera,
    authored: &AuthoredSet,
) {
    let b = &scene.buildings;
    let inv = camera.view_proj_rel().inverse();
    let mut kinds = [0usize; 2];
    let mut slots = HashSet::new();
    let mut changed = 0;
    let mut max_outside = 0f32;
    for (i, &(id, material)) in frame.ids.iter().enumerate() {
        if id == u32::MAX {
            assert_eq!(material, u32::MAX);
            continue;
        }
        let object = &b.objects[id as usize];
        assert!((object.lod_group as usize) < b.appearances.len());
        let part = &b.primitives[id as usize];
        assert_eq!((part.scene_id, part.resolved_material), (id, material));
        let glass = authored.materials.gpu[material as usize].flags & F_GLASS != 0;
        assert_eq!(glass, is_glass_part(object));
        kinds[usize::from(glass)] += 1;
        slots.insert((part.key.object, material));
        let z = frame.depth[i];
        assert!(z.is_finite() && z > 0. && z >= bare.depth[i]);
        let x = (i as u32 % W) as f32 + 0.5;
        let y = (i as u32 / W) as f32 + 0.5;
        let local = inv.project_point3(glam::vec3(
            2. * x / W as f32 - 1.,
            1. - 2. * y / H as f32,
            z,
        ));
        let point = camera.eye + local;
        assert!(point.is_finite());
        let outside = point.distance(point.clamp(object.min.into(), object.max.into()));
        max_outside = max_outside.max(outside);
        // Allow one projected pixel for raster coverage at silhouettes.
        let pixel = 2. * local.length() * (camera.fov_y_deg.to_radians() * 0.5).tan() / H as f32;
        assert!(
            outside < pixel + 0.002,
            "{name} {id} {material} missed bounds by {outside} m"
        );
        if (0..3).any(|c| frame.rgba[i * 4 + c].abs_diff(bare.rgba[i * 4 + c]) > 8) {
            changed += 1;
        }
    }
    eprintln!(
        "{name}: opaque {} glass {} changed {changed} unique way/material {} max outside {max_outside:.5} m",
        kinds[0],
        kinds[1],
        slots.len()
    );
    assert!(kinds[0] > 100 && kinds[1] > 0 && changed > 100 && slots.len() >= 2);
}

pub(super) fn registry(
    grid: &ElevationGrid,
    lib: &KitLibrary,
) -> Result<(Arc<KitSet>, Arc<AuthoredSet>)> {
    let mut authored = AuthoredSet::empty();
    let set = Arc::new(KitSet::prepare(
        &eo_data::City::load(&DataPaths::discover()?)?,
        grid,
        &HashSet::new(),
        0,
        &mut authored.materials,
        lib,
    ));
    Ok((set, Arc::new(authored)))
}

fn across_campus(height: f64) -> GeoPos {
    GeoPos::new(-35.27795, 149.1196, height).unwrap()
}

#[test]
fn planet_canberra_kit_rebase() -> Result<()> {
    tests::with_canberra("uv", |path| {
        let opts = tests::region_options(path, false, "-35.278,149.1186,895")?;
        let mut cook = Cook::new(&opts, None)?;
        let (set, authored) = registry(&tests::grid(), &KitLibrary::load()?)?;
        cook.palette = Some((set, authored.clone()));
        let a = cook.build(opts.start.unwrap(), None)?;
        let b = cook.build(across_campus(895.), Some(a.scene.frame))?;
        assert_ne!(a.focus, b.focus);
        let old = &a.scene.buildings;
        let new = &b.scene.buildings;
        // Exercise both halves of binding 11 and signed base vertices. The
        // source may move to a different group/slot in the new cut.
        let sample = |cut: &eo_render::planet::Buildings, index: usize| {
            let packed: &[f32] = bytemuck::cast_slice(&cut.uv0);
            let at = (index >> 1) * 4 + (index & 1) * 2;
            [packed[at], packed[at + 1]]
        };
        let mut shift = 0f32;
        let mut corners = [0usize; 2];
        for p in &old.primitives {
            let Some(q) = new.primitives.iter().find(|q| q.key == p.key) else {
                continue;
            };
            let left = &old.objects[p.scene_id as usize];
            let right = &new.objects[q.scene_id as usize];
            let glass = is_glass_part(left);
            assert_eq!(is_glass_part(right), glass);
            assert_eq!(p.resolved_material, q.resolved_material);
            assert_eq!(left.index_count, right.index_count);
            assert_eq!(
                old.appearances[left.lod_group as usize][0],
                new.appearances[right.lod_group as usize][0]
            );
            let source = cook
                .models
                .iter()
                .find(|m| m.placement.object.key == p.key.object)
                .unwrap();
            let brick = p.key.object == 37526819
                && authored.materials.names[p.resolved_material as usize] == "brick-running-bond";
            for obj in [left, right] {
                assert_eq!(obj.far_first_index == u32::MAX, !glass);
                assert_eq!(obj.lod_role, 0);
            }
            for i in 0..left.index_count {
                let local = old.indices[(left.first_index + i) as usize];
                assert_eq!(local, new.indices[(right.first_index + i) as usize]);
                let l = local.checked_add_signed(left.base_vertex).unwrap() as usize;
                let r = local.checked_add_signed(right.base_vertex).unwrap() as usize;
                let uv = source.model.uv0[local as usize];
                assert!(uv.iter().all(|x| x.is_finite()));
                assert_eq!(sample(old, l), uv);
                assert_eq!(sample(new, r), uv);
                assert_eq!(old.vertices[l].color, new.vertices[r].color);
                corners[usize::from(glass)] += 1;
                if brick {
                    // Measure what a world-projected wall would have done.
                    let along = |v: Vertex| {
                        let n = eo_assets::glb::unpack_normal(v.normal);
                        let axis = glam::Vec3::new(n.z, 0., -n.x).normalize_or_zero();
                        glam::Vec3::from_array(v.pos).dot(axis)
                    };
                    shift = shift.max((along(old.vertices[l]) - along(new.vertices[r])).abs());
                }
            }
        }
        assert!(shift > 50. && corners[0] > 0 && corners[1] > 0);
        eprintln!(
            "rebase {:016x} -> {:016x}, max old brick shift {shift:.4} m, stable opaque/glass corners {corners:?}",
            a.focus.raw(),
            b.focus.raw()
        );
        Ok(())
    })
}

fn registered_renderer(
    ctx: &GpuContext,
    lib: &KitLibrary,
    authored: &AuthoredSet,
    debug_ids: bool,
) -> Result<Renderer> {
    Ok(renderer_and_means(ctx, lib, authored, debug_ids)?.0)
}

fn renderer_and_means(
    ctx: &GpuContext,
    lib: &KitLibrary,
    authored: &AuthoredSet,
    debug_ids: bool,
) -> Result<(Renderer, Vec<[f32; 3]>)> {
    let table = &authored.materials;
    let base = GpuObject::new(ObjectKind::Terrain, [-1.; 3], [1.; 3], 0, 3, 0);
    let vertices = [[-1., 0., -1.], [1., 0., -1.], [0., 0., 1.]].map(|pos| Vertex {
        pos,
        normal: 0,
        color: u32::MAX,
    });
    let mut renderer = Renderer::from_init(
        ctx,
        &RendererInit {
            vertices: &vertices,
            indices: &[0, 2, 1],
            objects: &[base],
            extra_vertices: 0,
            extra_indices: 0,
            materials: &table.gpu,
            groups: &[],
            hlod_enter_m: 0.,
            hlod_exit_m: 0.,
            kit_layers: table.layers.len() as u32,
            kit_res: maps::HIGH_RES as u32,
            color_format: FORMAT,
            sample_count: 1,
            multiplier: 1,
            debug_ids,
            blend_first_object: 1,
        },
    )?;
    let maps = maps::bake_all(
        lib,
        &table.layers,
        maps::HIGH_RES,
        Some(&eo_assets::default_cache_dir()),
    )?;
    let kit = KitUpload::build(&maps);
    let means = crate::cc0_runtime::kit_means(&kit);
    renderer.upload_kit(&ctx.queue, &kit)?;
    drop(kit);
    drop(maps);
    // Compare the same optical samples at every cut, including after
    // re-entry. IDs and depth are read before temporal reconstruction.
    let mut sky = renderer.look.sky.options();
    sky.taa = false;
    sky.metalfx = false;
    sky.tsr = false;
    sky.render_scale = 1.;
    renderer.look.set_sky_options(sky);
    renderer.look.set_time_of_day(13.);
    Ok((renderer, means))
}

#[path = "lighting_gpu.rs"]
mod lighting_gpu;

#[path = "roof_gpu.rs"]
mod roof_gpu;

#[path = "neighborhood_gpu.rs"]
mod neighborhood_gpu;

#[test]
fn planet_registered_regions_gpu() -> Result<()> {
    let (Some(campus), Some(berlin)) = (
        std::env::var_os("EO_PLANET_CANBERRA"),
        std::env::var_os("EO_PLANET_BERLIN"),
    ) else {
        eprintln!("optional Canberra and Berlin package pair absent");
        return Ok(());
    };
    let grid = tests::grid();
    let lib = KitLibrary::load()?;
    let (set, authored) = registry(&grid, &lib)?;
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    let mut renderer = registered_renderer(&ctx, &lib, &authored, true)?;
    for (name, file, pos, way, triangles) in [
        ("campus", campus, "-35.278,149.1186,806", 37526820, 66086),
        ("berlin", berlin, "52.51994,13.405,100", 1571120657, 111624),
    ] {
        let path = Path::new(&file);
        let options = tests::region_options(path, false, pos)?;
        let start = options.start.unwrap();
        let mut cook = Cook::new(&options, None)?;
        cook.palette = Some((set.clone(), authored.clone()));
        let mut fly = FlyMode::default();
        let mut flight = Flight::start_cooked(
            cook,
            &options,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        let placement = &flight
            .active()
            .scene
            .objects
            .iter()
            .find(|(p, _)| p.object.key == way)
            .context("fixture missing target way")?
            .0;
        let mut dir =
            DVec3::from_array(placement.in_frame(flight.active().scene.frame).translation)
                - fly.eye;
        dir.y += (placement.local_bounds.max[1] + placement.local_bounds.min[1]) * 0.5;
        fly.yaw = dir.x.atan2(-dir.z);
        fly.pitch = dir.y.atan2(dir.x.hypot(dir.z));
        let aspect = W as f32 / H as f32;
        let (cam, scene, _) = flight.view(&fly, aspect).context("remote view")?;
        assert!(
            scene
                .frame
                .world(cam.eye.as_dvec3().to_array())
                .distance(start.ecef())
                < 0.001
        );
        let empty =
            Cook::new(&tests::region_options(path, true, pos)?, None)?.build(start, None)?;
        assert_eq!(scene.triangles() - empty.scene.triangles(), triangles);
        let bare = capture(
            &ctx,
            &mut renderer,
            &empty.scene,
            &cam,
            &format!("{name}-terrain"),
        )?;
        assert!(bare.ids.iter().all(|&ids| ids == (u32::MAX, u32::MAX)));
        let on = capture(&ctx, &mut renderer, scene, &cam, &format!("{name}-kit"))?;
        verify_pixels(name, &on, &bare, scene, &cam, &authored);
        let retired = Arc::downgrade(scene);
        let uv0 = scene.buildings.uv0.clone();
        let keys = |s: &Scene| {
            s.buildings
                .primitives
                .iter()
                .map(|p| {
                    (
                        p.key.clone(),
                        p.revision,
                        p.original_material,
                        p.resolved_material,
                    )
                })
                .collect::<Vec<_>>()
        };
        let expected = keys(scene);
        if name == "campus" {
            // Keep the optical pose in ECEF while the worker changes cells.
            let old = scene.frame;
            let initial = flight.active().focus;
            flight.jump = Some(across_campus(start.height()));
            tests::settle(&mut flight, &mut fly, &grid);
            let moved = &flight.active().scene;
            assert_ne!(initial, flight.active().focus);
            let mut fixed = cam;
            let eye = old.world(cam.eye.as_dvec3().to_array());
            fixed.eye = DVec3::from_array(moved.frame.local(eye)).as_vec3();
            let rotate = |v: glam::Vec3| {
                DVec3::from_array(old.rotate_into(moved.frame, v.as_dvec3().to_array())).as_vec3()
            };
            let dir = rotate(cam.forward());
            fixed.yaw = dir.x.atan2(-dir.z);
            fixed.pitch = dir.y.atan2(dir.x.hypot(dir.z));
            let right = rotate(cam.right());
            fixed.roll = (-right.dot(fixed.up())).atan2(right.dot(fixed.right()));
            assert!(
                moved
                    .frame
                    .world(fixed.eye.as_dvec3().to_array())
                    .distance(eye)
                    < 0.001
            );
            assert!(fixed.right().distance(right) < 1e-5);
            let after = capture(&ctx, &mut renderer, moved, &fixed, "campus-rebase")?;
            let mut visible = 0usize;
            let mut same = 0usize;
            let mut delta = 0u64;
            for (i, &(id, material)) in on.ids.iter().enumerate() {
                if id == u32::MAX || authored.materials.gpu[material as usize].flags & F_GLASS != 0
                {
                    continue;
                }
                visible += 1;
                let (next, mat) = after.ids[i];
                if mat == material
                    && next != u32::MAX
                    && moved.buildings.primitives[next as usize].key == expected[id as usize].0
                {
                    same += 1;
                    for c in 4 * i..4 * i + 3 {
                        delta += u64::from(on.rgba[c].abs_diff(after.rgba[c]));
                    }
                }
            }
            assert!(same > 100 && same * 100 > 99 * visible);
            eprintln!(
                "fixed ECEF rebase {same}/{visible} opaque pixels retain way, group and material, mean RGB delta {:.4}/255",
                delta as f64 / (3 * same) as f64
            );
        }
        assert!(flight.key("Digit4"));
        tests::settle(&mut flight, &mut fly, &grid);
        let (pole, away, _) = flight.view(&fly, aspect).context("polar eviction")?;
        assert!(away.objects.is_empty());
        let evicted = capture(&ctx, &mut renderer, away, &pole, &format!("{name}-evicted"))?;
        assert!(evicted.ids.iter().all(|&ids| ids == (u32::MAX, u32::MAX)));
        assert!(retired.upgrade().is_none());
        flight.jump = Some(start);
        tests::settle(&mut flight, &mut fly, &grid);
        let back = &flight.active().scene;
        assert_eq!(expected, keys(back));
        assert_eq!(uv0, back.buildings.uv0);
        let again = capture(&ctx, &mut renderer, back, &cam, &format!("{name}-return"))?;
        assert!(
            on.ids == again.ids,
            "material or object pixels changed on re-entry"
        );
        renderer.set_planet(&ctx, None, false);
        assert!(renderer.planet_scene().is_none());
    }
    Ok(())
}
