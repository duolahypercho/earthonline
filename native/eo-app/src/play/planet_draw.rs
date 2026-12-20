//! Opt-in real play renderer, offscreen. Pass the preview arguments after
//! libtest's second -- so the switches read directly by the renderer see
//! exactly the same command line. Run the same case with --no-city-glass
//! before --play for the general-pipeline fallback. No window or game loop.
use super::*;
use anyhow::ensure;

const W: u32 = 512;
const H: u32 = 384;

fn launch() -> Result<Option<(Args, PlayOpts)>> {
    let raw: Vec<_> = std::env::args().skip_while(|a| a != "--play").collect();
    if raw.is_empty() {
        eprintln!("requires isolated play flags and a local Canberra package");
        return Ok(None);
    }
    let mut raw = startup_args(raw, local_drive_enabled);
    apply_population_default(&mut raw);
    let (args, opts, _) = prepare_play(&raw)?;
    ensure!(opts.planet.enabled(crate::fly::enabled()) && opts.planet.package.is_some());
    ensure!(args.geometry == crate::cluster_scene::Geometry::Virtual);
    ensure!(
        crate::last_switch("nanite-pages") == Some(true)
            && crate::last_switch("nanite-lod") == Some(true)
    );
    ensure!(
        args.look.lighting.rt_gi && args.look.lighting.rt_reflect && eo_render::rt_match::enabled()
    );
    ensure!(
        args.props2.photoreal_trees
            && args.props2.fig_assembly
            && args.props2.fig_trace
            && args.props2.fig_visible_normals
    );
    ensure!(
        args.msaa == 1 && eo_render::CityClasses::wanted() && eo_render::VolumeClasses::wanted()
    );
    Ok(Some((args, opts)))
}

#[test]
fn combined_play_options() -> Result<()> {
    if let Some((args, opts)) = launch()? {
        let path = opts.planet.package.unwrap();
        let pkg =
            eo_assets::region::Package::open(&eo_data::DataPaths::discover()?.repo_root, &path)?;
        ensure!(pkg.osm.is_some() && args.kit_detail);
        eprintln!(
            "combined play arguments validated, split requested {}",
            eo_render::CityGlass::wanted()
        );
    }
    Ok(())
}

// The selected SF pages cover a larger area than the spawn camera sees.
// Aim both comparison frames directly at a full-size face of an admitted
// object. The material raster is two-sided and uses building-local indices.
fn survey_camera(
    scene: &eo_render::scene::Scene,
    slots: &[[u32; 4]],
    aspect: f32,
) -> Result<Camera> {
    let mut seen = std::collections::HashSet::new();
    let mut largest = 0.;
    let mut target = None;
    for &[id, ..] in slots {
        if !seen.insert(id) {
            continue;
        }
        let o = &scene.objects[id as usize];
        let range = o.first_index as usize..(o.first_index + o.index_count) as usize;
        for tri in scene.indices[range].chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| {
                let index = tri[i].checked_add_signed(o.base_vertex).unwrap();
                Vec3::from_array(scene.vertices[index as usize].pos)
            });
            let cross = (b - a).cross(c - a);
            let area = cross.length();
            if area > largest {
                largest = area;
                let n = cross.normalize();
                target = Some((id, (a + b + c) / 3., if n.y < 0. { -n } else { n }));
            }
        }
    }
    let (id, center, normal) = target.context("empty Nanite face set")?;
    let dir = -(normal + Vec3::new(0.12, 0.18, 0.09)).normalize();
    let eye = center - dir * largest.sqrt().clamp(3., 25.);
    eprintln!(
        "target SF object {id} of {} routed objects, eye {eye:?}, face {center:?}",
        seen.len()
    );
    Ok(Camera::new(eye, dir.x.atan2(-dir.z), dir.y.asin(), aspect))
}

#[test]
fn combined_play_reentry() -> Result<()> {
    let _guard = world_lock();
    let Some((args, opts)) = launch()? else {
        return Ok(());
    };
    let mut world = load_world(&args)?;
    let terrain = Arc::new(eo_farshore::planet::terrain(
        &world.paths,
        world.farshore.clone(),
    )?);
    let mut fly = crate::fly::FlyMode::default();
    let flight = crate::planet::Flight::in_world(&opts.planet, terrain, &mut world, &mut fly)?;
    let aspect = W as f32 / H as f32;
    let (remote, scene, space) = flight
        .view(&fly, aspect)
        .context("missing regional scene")?;
    let objects = &scene.buildings.objects;
    let glass = objects
        .iter()
        .filter(|o| eo_render::kit::is_glass_part(o))
        .count();
    ensure!(objects.len() == 22 && glass == 4 && !space);
    let gpu = GpuOptions {
        indirect_validation: args.indirect_validation,
        force_no_indirect_count: args.no_indirect_count,
        force_no_count_emulation: args.no_count_emulation,
        bounded_draws: args.bounded_draws,
        ..Default::default()
    };
    let ctx = GpuContext::new(GpuContext::create_instance(&gpu), None, gpu)?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (mut r, _) = make_renderer(&ctx, &mut world, &args, format, false)?;
    ensure!(
        ctx.compaction() && !ctx.bounded_draws && r.rt_gi().is_some() && r.rt_reflect().is_some()
    );
    let split = eo_render::city_glass_active();
    ensure!(
        split == eo_render::CityGlass::wanted(),
        "unexpected glass pipeline"
    );
    let clusters = r.cluster_draw.as_ref().context("no clustered city")?;
    let stats = clusters.stats();
    ensure!(stats.shared_geometry && stats.page_report.applied && stats.page_report.nanite_lod);
    ensure!(
        clusters.material_visibility_active() == Some(false),
        "missing ownership layout at startup"
    );

    let targets = Targets::new(&ctx.device, W, H, format, 1);
    let extent = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("combined planet play"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output = color.create_view(&Default::default());
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("combined planet readback"),
        size: u64::from(W * H * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let [x, z] = crate::bench::spawn();
    let mut city = Camera::new(Vec3::new(x, 125., z + 95.), 0., -0.85, aspect);
    let mut sf = None;
    for (label, regional) in [
        ("first", true),
        ("locate", false),
        ("sf", false),
        ("region", true),
        ("return", false),
    ] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        r.set_planet(&ctx, regional.then_some(scene), false);
        r.update(&ctx.queue, if regional { &remote } else { &city });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &output, None, &targets.depth, None);
        let draw = r.cluster_draw.as_ref().unwrap();
        assert_eq!(
            draw.material_visibility_active(),
            Some(!regional),
            "{label}"
        );
        enc.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(W * 4),
                    rows_per_image: Some(H),
                },
            },
            extent,
        );
        ctx.queue.submit([enc.finish()]);
        if let Some(error) = pollster::block_on(scope.pop()) {
            anyhow::bail!("{label}: {error}");
        }
        let rgba = eo_render::read_mapped(&ctx, &read)?;
        let pixels = rgba.chunks_exact(4).filter(|c| c[..3] != [0; 3]).count();
        ensure!(pixels > 100, "empty {label}");
        eprintln!(
            "{label}: filtered={} split={split} nonblack={pixels} regional_groups={} glass={}",
            !regional,
            if regional { objects.len() } else { 0 },
            if regional { glass } else { 0 }
        );
        if !regional {
            let view = draw.visibility().context("SF has no visibility output")?;
            if label == "locate" {
                city = survey_camera(&world.scene, &view.slots, aspect)?;
                continue;
            }
            let copy = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("city visibility readback"),
                size: view.pixels.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&view.pixels, 0, &copy, 0, copy.size());
            ctx.queue.submit([enc.finish()]);
            let bytes = eo_render::read_mapped(&ctx, &copy)?;
            let ids: Vec<_> = bytemuck::cast_slice::<u8, [u32; 2]>(&bytes)
                .iter()
                .map(|p| view.decode(*p).map(|(slot, _, _)| (slot[0], slot[1])))
                .collect();
            let hits = ids.iter().filter(|id| id.is_some()).count();
            ensure!(hits > 0, "no SF page hits");
            eprintln!("{label}: {hits} SF page hits");
            if let Some(old) = sf.replace(ids) {
                let same = old
                    .iter()
                    .zip(sf.as_ref().unwrap())
                    .filter(|(a, b)| a.is_some() && a == b)
                    .count();
                ensure!(same > 0, "no overlapping SF owner and material on return");
                eprintln!("{same} SF hits retain the same owner and material after reentry");
            }
        }
    }
    Ok(())
}
