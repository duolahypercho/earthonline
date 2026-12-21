//! The actual Bay package, indexed regional draws and their ordinary debug ID
//! attachment. This isolates opaque raster shading, not traced lighting.
use super::*;
use eo_render::{authored::F_TEXTURED, cc0, look, pbr_pipeline as pbr, upload::UploadQueue};
use glam::{Vec2, Vec3};
use std::time::{Duration, Instant};

const FINISH: &str = "membrane-roof";
const SCAN: &str = "concrete_floor_worn_001";

struct Receiver {
    scene: Arc<Scene>,
    material: u32,
    draw: u32,
    corners: [Vec3; 3],
}

fn receiver(package: &Path, kit: Arc<KitSet>, authored: &Arc<AuthoredSet>) -> Result<Receiver> {
    let pkg = Package::open(&DataPaths::discover()?.repo_root, package)?;
    let meta = pkg.osm.as_ref().context("Bay OSM metadata")?;
    let start = format!("{},{},100", meta.lat, meta.lon);
    let opts = tests::region_options(package, false, &start)?;
    let mut cook = Cook::new(&opts, None)?;
    let material = kit.palette_base + u32::from(*kit.palette_index.get(FINISH).context("missing membrane slot")?);
    cook.palette = Some((kit, authored.clone()));
    let scene = cook.build(opts.start.context("survey focus")?, None)?.scene;
    let b = &scene.buildings;
    let mt = &authored.materials;
    assert_eq!(mt.names[material as usize], FINISH);
    assert_eq!(mt.gpu[material as usize].flags & (F_GLASS | F_TEXTURED), F_TEXTURED);
    let mut best = None;
    let mut radius = 0.5f32;
    let mut eligible = 0usize;
    for (id, p) in b.primitives.iter().enumerate() {
        if p.resolved_material != material { continue; }
        let o = &b.objects[id];
        assert_eq!(p.scene_id as usize, id);
        assert_eq!((o.kind & 255, o.lod_role, o.far_first_index), (ObjectKind::Kit as u32, 0, u32::MAX));
        assert!(!is_glass_part(o));
        let site = &cook.models[o.lod_group as usize];
        let pose = site.placement.in_frame(scene.frame);
        let basis = glam::DMat3::from_cols_array_2d(&pose.basis);
        let origin = DVec3::from_array(pose.translation);
        let producer = site.collision.as_ref().context("missing PCG producer")?;
        assert_eq!(b.producer_revisions[o.lod_group as usize], producer.producer_revision);
        assert_eq!(p.key.object, site.placement.object.key);
        assert_eq!(p.key.source, site.placement.object.source);
        let m = &site.model;
        let part = &m.parts[p.key.part as usize];
        assert_eq!(part.material, p.original_material);
        assert_eq!(eo_kit::pipeline::base_material_name(&m.materials[part.material as usize].name), FINISH);
        let start = o.first_index as usize;
        let source = part.first_index as usize;
        let ids = &b.indices[start..start + o.index_count as usize];
        assert_eq!(ids, &m.indices[source..source + part.index_count as usize]);
        assert_eq!(ids.len() % 3, 0);
        let base = usize::try_from(o.base_vertex)?;
        for tri in ids.chunks_exact(3) {
            let corners = [0, 1, 2].map(|i| {
                let local = tri[i] as usize;
                let v = &b.vertices[base + local];
                assert_eq!(o.material + (v.color >> 24), material, "packed palette is not the source finish");
                assert_eq!(b.uv0[base + local], m.uv0[local]);
                let pos = origin + basis * Vec3::from_array(site.positions()[local]).as_dvec3();
                assert!(Vec3::from_array(v.pos).distance(pos.as_vec3()) < 0.001);
                Vec3::from_array(v.pos)
            });
            let [a, c, d] = corners;
            let cross = (c - a).cross(d - a);
            let perimeter = c.distance(a) + d.distance(a) + c.distance(d);
            if cross.y <= 0.999 * cross.length() || perimeter <= 0. { continue; }
            if !tri.iter().all(|&t| eo_assets::glb::unpack_normal(b.vertices[base + t as usize].normal).y > 0.999) {
                continue;
            }
            // A lower bound on face size plus independent three-edge metric
            // checks. The actual shader still tests projected derivatives.
            let r = cross.length() / perimeter;
            if r <= 0.5 { continue; }
            let uv = [0, 1, 2].map(|i| Vec2::from_array(b.uv0[base + tri[i] as usize]));
            if !(0..3).all(|i| {
                let j = (i + 1) % 3;
                let metres = corners[i].distance(corners[j]);
                (uv[i].distance(uv[j]) - metres).abs() <= 0.005 * metres
            }) { continue; }
            eligible += 1;
            if r > radius {
                radius = r;
                best = Some((id as u32, corners));
            }
        }
    }
    let (draw, corners) = best.context("no indexed upward membrane receiver with metre UVs")?;
    let primitive = &b.primitives[draw as usize];
    eprintln!("Bay {} eligible={eligible} way={} part={} draw={draw} material={material} radius={radius:.3}m",
        meta.sha256, primitive.key.object, primitive.key.part);
    Ok(Receiver { scene, material, draw, corners })
}

#[test]
fn bay_membrane_indexed_transfer() -> Result<()> {
    let Some(path) = std::env::var_os("EO_PLANET_BAY_PARKING") else {
        eprintln!("SKIP optional Bay survey absent");
        return Ok(());
    };
    let (kit, authored) = registry(&tests::grid(), &KitLibrary::load()?)?;
    receiver(Path::new(&path), kit, &authored)?;
    Ok(())
}

struct Restore((u32, u32), bool);
impl Drop for Restore {
    fn drop(&mut self) {
        pbr::restore(self.0);
        eo_assets::cc0::set_rough_mips(self.1);
    }
}

#[test]
fn bay_membrane_indexed_raster() -> Result<()> {
    let (Some(package), Some(cache)) = (
        std::env::var_os("EO_PLANET_BAY_PARKING"),
        std::env::var_os("EO_PLANET_TEST_SHARED_VT"),
    ) else {
        eprintln!("SKIP optional Bay survey or prepared city VT cache absent");
        return Ok(());
    };
    require_serial_gpu_case(true)?;
    let cache = PathBuf::from(cache);
    ensure!(cache.join("cc0").is_dir(), "expected a prepared CC0 cache");
    let _restore = Restore(pbr::snapshot(), eo_assets::cc0::rough_mips());
    eo_assets::cc0::set_rough_mips(true);
    assert_eq!(eo_assets::cc0::material_res(), 4096);
    pbr::set_from_args(&["--vt-expanded-sources", "--virtual-texturing-city", "--virtual-texturing"]);
    let lib = KitLibrary::load()?;
    let (kit, authored) = registry(&tests::grid(), &lib)?;
    let face = receiver(Path::new(&package), kit, &authored)?;
    eo_render::virtual_texture::freeze_city_sources_with_shared(authored.materials.gpu.len())?;
    ensure!(eo_render::virtual_texture::city_source(SCAN), "membrane scan outside city VT");
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)?;
    ensure!(ctx.bc, "requires BC for the shared city scans");
    let f = look::ShaderFeatures { planet_roof_laps: true, ..look::ShaderFeatures::NONE };
    look::with_shader_features(f, || {
        let (mut renderer, means) = renderer_and_means(&ctx, &lib, &authored, true)?;
        assert!(renderer.look.compiled_features().planet_roof_laps);
        assert!(renderer.attach_cc0(&ctx) > 0);
        renderer.cc0.set_options(cc0::RUN_DEFAULT);
        let now = Instant::now();
        let mut runtime = crate::cc0_runtime::Cc0Runtime::start(Some(cache), now, vec![], None);
        let mut uploads = UploadQueue::new(32 << 20);
        while !runtime.settled() {
            ensure!(now.elapsed() < Duration::from_secs(45), "prepared CC0 upload did not settle");
            runtime.pump(&renderer, &ctx.queue, &mut uploads, &authored.materials, Some(&means));
            let (stats, done) = uploads.pump(&renderer, &ctx.queue);
            runtime.after_pump(&done);
            if stats.bytes > 0 {
                ctx.queue.submit([]);
                ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
            } else {
                std::thread::yield_now();
            }
        }
        assert_eq!(runtime.report()["all_sources_loaded"], true);
        assert_eq!(renderer.cc0.virtual_report()["active"], true);
        let layer = cc0::layer_of(SCAN).context("missing scan")?;
        assert_eq!(renderer.cc0.material_layer_status(layer).source, cc0::LayerSource::Virtual);
        renderer.set_planet(&ctx, Some(&face.scene), false);
        assert!(crate::flags::planet_roof_laps_active(&renderer));
        compare(&ctx, &mut renderer, &face, &authored, layer)?;
        renderer.set_planet(&ctx, None, false);
        assert!(!crate::flags::planet_roof_laps_active(&renderer));
        Ok(())
    })
}

fn compare(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    face: &Receiver,
    authored: &AuthoredSet,
    layer: u32,
) -> Result<()> {
    let [a, b, c] = face.corners;
    let aim = (a + b + c) / 3.;
    let eye = aim + Vec3::new(0., 14., 1.);
    let camera = Camera::new(eye, 0., -14f32.atan(), W as f32 / H as f32);
    let (mats, _) = renderer.cc0.table_buffers().context("missing CC0 material rows")?;
    // The material table follows the VT prefix. Keep the page table and all
    // other rows byte-identical. Read only the selected finish, after upload.
    let stride = (cc0::MAT_VEC4 * 16) as u64;
    let count = authored.materials.gpu.len() as u64;
    let prefix = mats.size().checked_sub(count * stride).context("truncated material table")?;
    let offset = prefix + u64::from(face.material) * stride;
    let mats: wgpu::Buffer = (*mats).clone();
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("registered membrane row"), size: stride,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&mats, offset, &staging, 0, stride);
    ctx.queue.submit([enc.finish()]);
    let row: Vec<f32> = bytemuck::pod_collect_to_vec(&eo_render::read_mapped(ctx, &staging)?);
    assert_eq!(row[0], layer as f32);
    let code = row[7] as u32;
    assert_eq!(row[7], code as f32);
    assert_ne!(code & cc0::MEMBRANE_ROOF_BIT, 0);
    let write = |value: u32| ctx.queue.write_buffer(&mats, offset + 28, &(value as f32).to_le_bytes());
    let off = code & !cc0::MEMBRANE_ROOF_BIT;
    // The bare renderer has a one-frame diffuse bounce, with no sky history
    // or screen reflections. Keep that precondition explicit for attribution.
    let sky = renderer.look.sky.options();
    assert!(!sky.ssr && !sky.any_post());
    let pair = |r: &mut Renderer, label: &str, seed: u32, current: u32, produce: bool|
        -> Result<(FrameReadback, FrameReadback)> {
        assert!(r.look.options.ao);
        r.invalidate_planet_history();
        r.look.sky.set_clock(20., 0.);
        r.look.align_frame_phase(eo_render::CAPTURE_PHASE_PERIOD);
        r.lab_restart_frames();
        write(seed);
        // Only the extra controls omit the prior post-draw AO producer.
        // Without it, request the same depth store explicitly for readback.
        if !produce {
            r.set_keep_depth(true);
            r.look.options.ao = false;
        }
        let previous = capture(ctx, r, &face.scene, &camera, &format!("{label}-seed"));
        if !produce {
            r.look.options.ao = true;
            r.set_keep_depth(false);
        }
        let previous = previous?;
        assert_eq!(r.look.ao_target_views().is_some(), produce, "{label} seed AO");
        write(current);
        let frame = capture(ctx, r, &face.scene, &camera, label)?;
        assert!(r.look.ao_target_views().is_some(), "{label} current AO missing");
        Ok((previous, frame))
    };
    let read = |r: &mut Renderer, label: &str, seed, current| {
        pair(r, label, seed, current, true).map(|(_, frame)| frame)
    };
    // No VT pump or scene change across the comparison. The row-off arm
    // isolates the material branch. Separate tests cover shader specialization.
    // Cross the two previous-frame inputs with both present-frame inputs.
    // Only the current row may differ when testing direct material ownership.
    let _ = read(renderer, "membrane-warm", code, code)?;
    let (seed_on, first) = pair(renderer, "membrane-on", code, code, true)?;
    let baseline = read(renderer, "membrane-row-off", code, off)?;
    let repeat = read(renderer, "membrane-return", code, code)?;
    let fresh = read(renderer, "membrane-first-on", off, code)?;
    let (seed_off, control) = pair(renderer, "membrane-both-off", off, off, true)?;
    renderer.cc0.set_options(cc0::RUN_DEFAULT & !cc0::RUN_WALLS);
    assert!(!crate::flags::planet_roof_laps_active(renderer));
    let masked = read(renderer, "membrane-no-walls", code, code)?;
    let masked_off = read(renderer, "membrane-no-walls-row-off", off, off)?;
    write(code);
    renderer.cc0.set_options(cc0::RUN_DEFAULT);
    assert!(crate::flags::planet_roof_laps_active(renderer));
    for other in [&baseline, &repeat, &fresh, &control, &masked, &masked_off] {
        assert!(first.ids == other.ids, "membrane material changed object or material ID");
        assert!(first.depth == other.depth, "membrane material changed depth");
    }
    assert!(first.rgba == repeat.rgba && first.hdr == repeat.hdr, "repeat changed native roof lighting");
    assert!(masked.hdr == masked_off.hdr, "masked row affected linear radiance");
    // Resolve same-draw triangles using the actual reverse-Z sample. Require
    // a strict interior point and coplanarity before counting any response.
    let inv = camera.view_proj_rel().inverse();
    let normal = (b - a).cross(c - a).normalize();
    let rgb = |i: usize, left: &FrameReadback, right: &FrameReadback| {
        (4*i..4*i + 3).map(|j| left.rgba[j].abs_diff(right.rgba[j])).max().unwrap()
    };
    // FrameReadback packs the native bytes of Rgba16Float. Alpha carries
    // material metadata and cannot establish a radiance change.
    const RGB_BITS: u64 = u64::from_ne_bytes([255, 255, 255, 255, 255, 255, 0, 0]);
    let (mut interior, mut reached, mut noise, mut spill, mut masked_changes) = (0, 0, 0, 0, 0);
    let (mut prior_only, mut fresh_spill, mut fresh_reached) = (0, 0, 0);
    let (mut held, mut unexplained, mut hdr_spill, mut peak) = (0, 0, 0, 0);
    for (i, &(id, mat)) in first.ids.iter().enumerate() {
        let introduced = rgb(i, &fresh, &control) > 2;
        if mat != face.material {
            if introduced { fresh_spill += 1; }
            // Off-material linear radiance must be bit-identical with a common
            // predecessor. Account for every changed neighbour in the fully
            // held comparison using both independent previous-row toggles.
            if first.hdr[i] != baseline.hdr[i] || fresh.hdr[i] != control.hdr[i] {
                hdr_spill += 1;
            }
            if rgb(i, &first, &control) > 2 && rgb(i, &repeat, &control) > 2 {
                held += 1;
                peak = peak.max(rgb(i, &first, &control));
                if rgb(i, &first, &fresh) > 2 && rgb(i, &baseline, &control) > 2
                    && (first.hdr[i] ^ fresh.hdr[i]) & RGB_BITS != 0
                    && (baseline.hdr[i] ^ control.hdr[i]) & RGB_BITS != 0
                {
                    prior_only += 1;
                } else {
                    unexplained += 1;
                }
            }
        }
        let changed = rgb(i, &first, &baseline) > 2 && rgb(i, &repeat, &baseline) > 2;
        if rgb(i, &masked, &masked_off) > 2 { masked_changes += 1; }
        if mat != face.material && changed { spill += 1; }
        if (id, mat) != (face.draw, face.material) { continue; }
        let z = first.depth[i];
        assert!(z.is_finite() && z > 0.);
        let x = (i as u32 % W) as f32 + 0.5;
        let y = (i as u32 / W) as f32 + 0.5;
        let p = eye + inv.project_point3(Vec3::new(2.*x/W as f32-1., 1.-2.*y/H as f32, z));
        if !p.is_finite() || (p - a).dot(normal).abs() > 0.003 { continue; }
        if ![(a,b), (b,c), (c,a)].into_iter().all(|(u,v)| {
            (v - u).normalize().cross(p - u).dot(normal) > 0.05
        }) { continue; }
        interior += 1;
        if changed { reached += 1; }
        if introduced { fresh_reached += 1; }
        if rgb(i, &first, &repeat) > 2 { noise += 1; }
    }
    eprintln!("opaque raster draw {} inside={interior} changed={reached} repeat={noise} spill={spill} walls_off={masked_changes}", face.draw);
    eprintln!("first-frame roof pixels={fresh_reached} spill={fresh_spill} previous-only neighbours={prior_only}");
    eprintln!("held neighbours={held} peak={peak} unexplained={unexplained} direct HDR spill={hdr_spill}");
    assert_eq!((unexplained, hdr_spill), (0, 0));
    assert_eq!(fresh_spill, 0);
    assert!(fresh_reached > 8 && fresh_reached > 5 * noise);
    assert!(interior > 100 && reached > 8 && reached > 5 * noise);
    assert_eq!((spill, masked_changes), (0, 0));
    drop((baseline, repeat, fresh, control, masked, masked_off));

    // Repeat both fixed-current history toggles without the AO producer.
    // The seed itself must still be exactly the one from the ordinary pair.
    // The current frame always runs with AO enabled and the same geometry.
    let without_seed_ao = |r: &mut Renderer, label: &str, seed, current| -> Result<FrameReadback> {
        let (previous, frame) = pair(r, label, seed, current, false)?;
        let reference = if seed == code { &seed_on } else { &seed_off };
        assert!(previous.ids == reference.ids && previous.depth == reference.depth
            && previous.hdr == reference.hdr && previous.rgba == reference.rgba,
            "{label} changed the seed draw");
        assert!(frame.ids == first.ids && frame.depth == first.depth, "{label} changed geometry");
        Ok(frame)
    };
    let mut fixed = |a: &str, b: &str, current| -> Result<FrameReadback> {
        let on = without_seed_ao(renderer, a, code, current)?;
        let off = without_seed_ao(renderer, b, off, current)?;
        assert!(on.hdr == off.hdr && on.rgba == off.rgba, "{a} vs {b} retained seed contrast");
        Ok(on)
    };
    let dry_off = fixed("membrane-no-seed-ao-AB", "membrane-no-seed-ao-BB", off)?;
    let dry_on = fixed("membrane-no-seed-ao-AA", "membrane-no-seed-ao-BA", code)?;
    let mut direct = 0;
    for (i, &(id, mat)) in first.ids.iter().enumerate() {
        if mat != face.material {
            assert_eq!(dry_on.hdr[i], dry_off.hdr[i], "no-seed-AO HDR spill at {i}");
            assert_eq!(rgb(i, &dry_on, &dry_off), 0, "no-seed-AO display spill at {i}");
        } else if id == face.draw && (dry_on.hdr[i] ^ dry_off.hdr[i]) & RGB_BITS != 0 {
            direct += 1;
        }
    }
    assert!(direct > 0, "no-seed-AO control lost direct response on the selected draw");
    eprintln!("AO producer controls matched both history pairs, direct={direct} held neighbours={held}");
    Ok(())
}
