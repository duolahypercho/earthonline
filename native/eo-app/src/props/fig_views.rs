//! Test-only, isolated site proof. Resolve the actual site from the installed
//! survey and use the ordinary cooker, library, draw lists and material code.
//! Place its exact model, scale and yaw on a level plane for inspection.
use super::super::{LibFacts, TiFacts, cook, lib2, surveyed};
use super::{SURVEY_ROW, TREE_ID, admit, list_id, only, requested};
use anyhow::{Context, Result, ensure};
use eo_render::camera::Camera;
use eo_render::props::{PropRegion, ResidentPropBounds};
use eo_render::props_lib::PropLibrary;
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};
use glam::Vec3;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Mutex;

#[path = "fig_motion.rs"]
mod fig_motion;
#[path = "fig_rt.rs"]
mod fig_rt;

struct SourceTarget {
    width: u32,
    height: u32,
    out: wgpu::Texture,
    view: wgpu::TextureView,
    targets: Targets,
}

impl SourceTarget {
    fn new(ctx: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let (width, height) = (1920, 1080);
        let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("survey-model-view"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = out.create_view(&Default::default());
        let targets = Targets::new(&ctx.device, width, height, format, 1);
        Self {
            width,
            height,
            out,
            view,
            targets,
        }
    }

    fn capture(
        &self,
        ctx: &GpuContext,
        r: &Renderer,
        cam: &Camera,
        draws: usize,
        file: &std::path::Path,
    ) -> Result<usize> {
        for _ in 0..draws {
            r.update(&ctx.queue, cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &self.view, None, &self.targets.depth, None);
            ctx.queue.submit([enc.finish()]);
        }
        self.read_frame(ctx, file)
    }

    fn read_frame(&self, ctx: &GpuContext, file: &std::path::Path) -> Result<usize> {
        let data = crate::bench::read_color(ctx, &self.out)?;
        ensure!(data.len() == (self.width * self.height * 4) as usize);
        // Check the canopy independently of ground shadows.
        let crown = data[..(self.width * self.height * 2) as usize]
            .chunks_exact(4)
            .filter(|p| p[0].max(p[1]).max(p[2]) < 140)
            .count();
        crate::bench::write_png(file, self.width, self.height, &data)?;
        ensure!(
            crown > 32,
            "missing crown in {} ({crown} dark pixels)",
            file.display()
        );
        Ok(crown)
    }
}

#[test]
#[ignore = "requires installed fig, a GPU, and a separate output directory per launch profile"]
fn stock_site_controls() -> Result<()> {
    site_controls(false)
}

#[test]
#[ignore = "requires installed fig, Metal ray queries, explicit RT options and its own output directory"]
fn posed_fig_rt_site() -> Result<()> {
    site_controls(true)
}

fn site_controls(traced: bool) -> Result<()> {
    let dir = std::path::PathBuf::from(
        std::env::var_os("EO_FIG_PROBE_OUT").context("set EO_FIG_PROBE_OUT")?,
    );
    std::fs::create_dir_all(&dir)?;
    let args: Vec<String> = std::env::var("EO_FIG_PROBE_OPTIONS")?
        .split_whitespace()
        .map(String::from)
        .collect();
    let on = args.iter().any(|x| x == "--fig-assembly");
    ensure!(on != args.iter().any(|x| x == "--no-fig-assembly"));
    let play = args.iter().any(|x| x == "--play");
    let marine = args.iter().any(|x| x == "marine");
    let swap = std::env::var("EO_FIG_PROBE_SWATCH").as_deref() == Ok("swap");
    ensure!(!swap || (on && !marine));
    let flags = args;
    let args = if play {
        crate::play::parse_play_for_test(&flags)?
    } else {
        crate::parse_args_from(&flags)?
    };
    args.play_globals
        .as_ref()
        .context("missing play globals")?
        .apply();
    let p2 = args.props2;
    ensure!(p2.fig_assembly == on && args.props && p2.photoreal_trees && p2.tree_impostors);
    if marine {
        ensure!(
            args.look.foliage_velocity
                && args.look.sky.weather_fx
                && args.look.sky.taa
                && args.look.shadows
        );
    }
    if traced {
        ensure!(!play && marine && !swap && requested(&args, |s| crate::last_switch_in(&flags, s)));
        ensure!(
            ["rt-scene-match", "rt-shadows", "rt-leaf-shadows"]
                .iter().all(|s| crate::last_switch_in(&flags, s) == Some(true))
                && args.look.rt_shadows && args.look.rt_leaf_shadows
                && eo_render::rt_match::enabled() && eo_render::rt_scene::wanted()
                && p2.features & eo_render::props::F_WIND != 0,
            "posed RT needs --play-look, --rt-scene-match, --rt-shadows, --rt-leaf-shadows and tree wind"
        );
    }
    eprintln!("isolated flags {flags:?} marine={marine} swap={swap}");
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    ensure!(!traced || ctx.ray_query, "posed fig test requires a Metal ray-query adapter");
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut features = eo_render::look::ShaderFeatures::of(&args.look, false, false, false);
    use eo_ui::light_switches as light_sw;
    let light = args.light.effective();
    features.source_lighting = light.has(light_sw::SOURCE_LIGHTING);
    // (`--lamp-ownership`, `--far-lamp-photometry`) as asked for; each works only with what it
    // stands on (`ShaderFeatures::lamp_ownership_active`, `far_lamp_photometry_active`).
    features.lamp_ownership = light.has(light_sw::LAMP_OWNERSHIP);
    features.far_lamp_photometry = crate::last_switch("far-lamp-photometry").unwrap_or(false);
    // (`--pool-return`, `--cluster-fit`, `--true-lamp-colour`) as asked for; each works only
    // with source lighting (`pool_return_active`, `cluster_fit_active`, `true_lamp_colour_active`).
    features.pool_return = light.has(light_sw::POOL_RETURN);
    features.cluster_fit = light.has(light_sw::CLUSTER_FIT);
    features.true_lamp_colour = light.has(light_sw::TRUE_LAMP_COLOUR);
    features.visible_bounce = crate::last_switch("visible-bounce").unwrap_or_else(|| {
        args.look.lighting.ground_bounce_on()
            && crate::last_switch("ground-transport") == Some(true)
    });
    features.sky_transport = light.has(light_sw::SKY_TRANSPORT);
    // (`--shadow-grain`) on only where the camera's grain has the limiter (look_cine_camera.wgsl): the
    // cinematic camera with its tone and the cinematic shaders, without `--photoreal`, `--clear-water`
    // or `--game-cinematic`. Elsewhere the shader's two forms are the same frame, and the sidecar's
    // `shader_features.shadow_grain` would say on with nothing limited. Every field read here is as
    // `ShaderFeatures::of` set it above; nothing below changes one.
    features.shadow_grain = light.has(light_sw::SHADOW_GRAIN)
        && features.camera
        && features.camera_bits & eo_render::cine_post::CAM_BIT_TONE != 0
        && features.cinematic_shaders
        && !features.photoreal
        && !features.clear_water
        && !features.game_cinematic;
    features.gi_visibility = crate::last_switch("gi-visibility").unwrap_or(false);
    features.stable_shadows = crate::last_switch("stable-shadows").unwrap_or(false);
    features.daylight_highlights = crate::last_switch("daylight-highlights").unwrap_or(false);
    features.shade_tone = light.has(light_sw::SHADE_TONE);
    features.tree_tone = args.props && args.props2.tree_tone;

    features.night_sky = light.has(light_sw::NIGHT_SKY);
    eo_render::look::set_shader_features(features);
    crate::set_tree_list_switches(&args);
    crate::configure_survey_foliage(&args)?;
    eo_props::basins::set_tree_basins(p2.tree_basins);
    eo_props::furniture::set_tree_keep(p2.tree_keep);
    eo_props::furniture::set_tree_sizes(p2.tree_sizes);
    eo_props::furniture::set_tree_species(p2.tree_species);
    eo_props::furniture::set_species_table(p2.species_table);
    eo_props::furniture::set_allometry_fix(p2.allometry_fix);
    eo_props::furniture::set_young_trees(p2.young_trees);
    eo_props::furniture::set_tree_walk_room(p2.tree_walk_room);
    eo_props::furniture::set_steady_far_trees(p2.steady_far_trees);
    let paths = eo_data::DataPaths::discover()?;
    let world = eo_props::load_world(&paths)?;
    let ca = eo_data::CaStandards::load(&paths)?;
    let city = eo_data::City::load(&paths)?;
    eo_props::overhead::set_lamp_standards(p2.shared_poles && p2.furniture && p2.overhead);
    eo_props::overhead::set_joint_dedupe(p2.joint_dedupe);
    world.install_furniture(&city.buildings)?;
    // Furniture clearance queries the installed pole footprints from the
    // first plan. A lazy installation during cook would change later plans.
    if p2.overhead || p2.wires {
        eo_props::overhead::install(
            &world,
            eo_props::overhead::DropBuilding::from_city(&city.buildings),
        )?;
    }
    let cache = eo_assets::default_cache_dir();
    let ez = eo_props::eztree::cook_all(Some(&cache))?;
    let extras = lib2::LibExtras {
        ez: Some(&ez),
        stand_ins: p2.stand_ins,
        tree_impostors: p2.tree_impostors,
        tree_crowns: eo_props::eztree::crown::tree_crowns_enabled(),
        species_lod: eo_props::eztree::species_lod_enabled(),
        ..Default::default()
    };
    let mut lib = PropLibrary::load_full(
        &paths.repo_root,
        &world.js,
        ca.metric_key("signal-lens-size", "circularNewFaces")?,
        &extras,
        lib2::dome_standards(&ca)?,
        None,
    )?;

    let limits = ctx.device.limits();
    eo_render::props::check_survey_buffers(&lib, &limits)?;
    let (layout, dims) = eo_render::impostor_bake::layout_dims(&ez, None, &paths.repo_root)?;
    let facts = LibFacts {
        species: lib.tree_species.len(),
        tree_dims: lib.tree_dims.clone(),
        ti: Some(TiFacts { layout, dims }),
        ..Default::default()
    };

    let mut facts = facts;
    let original = lib.models.len();
    let old_maps = lib.hero_pbr.len();
    let old_materials = lib.materials.len();
    let old_layers = lib.layers.len();
    let paired = requested(&args, |s| crate::last_switch_in(&flags, s));
    facts.fig = admit(&world, &mut lib, p2, &limits, paired);
    if paired {
        ensure!(lib.fig_bricks_active(), "brick cook fell back before admission");
    }
    ensure!(facts.fig.is_some() == on);
    let id = list_id(&world)?;
    let record = eo_props::trees::record(&world, id);
    let key = eo_street::tile_key(record.x, record.z);
    let source = eo_sim::native::load(&paths)?;
    let junctions = Mutex::new(HashMap::new());
    let tile = world.plan_tile(key);
    let at = only(tile.trees.iter().filter(|(k, _)| *k == id))
        .context("no settled list id")?
        .1
        .context("unsettled foot")?;
    let site = only(
        tile.props
            .iter()
            .filter(|p| p.model == eo_props::Model::Tree && [p.pos[0], p.pos[2]] == at),
    )
    .context("no settled fig")?;
    let (donor, _) = surveyed::model(&facts, site, SURVEY_ROW).context("no selected donor")?;
    let cooked = cook(&world, &source, &junctions, key, &p2, &facts);
    let selected = facts.fig.as_ref().map_or(donor, |s| s.selection.model());
    let mut inst = *only(
        cooked
            .instances
            .iter()
            .filter(|p| p.model == selected && [p.pos[0], p.pos[2]] == at.map(|v| v as f32)),
    )
    .context("actual fitted tree absent")?;
    let origin = inst.pos;
    // The brick owner must match the installed survey placement exactly.
    // Keep the original stock fixture at the origin for matched controls.
    if !paired {
        inst.pos = [0.; 3];
    }
    let base = Vec3::from_array(inst.pos);
    let m = lib.models[inst.model as usize];
    let mesh_triangles = m.meshes.map(|id| {
        lib.meshes
            .get(id as usize)
            .map(|mesh| [mesh.count / 3, mesh.cut_count / 3])
    });
    let blade_batches = lib
        .meshes
        .get(m.meshes[3] as usize)
        .map_or(0, |e| e.pad & 65535);
    if on {
        ensure!(
            selected as usize == original
                && donor != selected
                && lib.hero_pbr.len() == old_maps + 2
                && m.lod[2] == 12.
        );
    }
    if swap {
        lib.hero_pbr.swap(old_maps, old_maps + 1);
    }
    let hero: Vec<_> = lib.hero_pbr[old_maps..]
        .iter()
        .map(|h| h.sha256.as_str())
        .collect();
    let tag = eo_render::pbr_pipeline::tag_materials();
    let bc7 = ctx
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    let res = eo_assets::cc0::material_res();
    let expects_2k = flags.iter().any(|s| s == "--no-cc0-4k")
        || flags
            .windows(2)
            .any(|s| s[0] == "--cc0-res" && s[1] == "2048");
    let nohero = flags.iter().any(|s| s == "--no-tag-materials");
    ensure!(tag == !nohero, "play material tag state mismatch");
    ensure!(
        res == if expects_2k { 2048 } else { 4096 },
        "actual texture cap does not match request"
    );
    let hero_expected = !nohero || features.photoreal;
    let mut role_table = Vec::new();
    if on {
        ensure!(lib.materials.len() == old_materials + 6 && lib.layers.len() == old_layers + 2);
        for (i, role) in ["trunk", "branch", "twig", "rachis", "petiole", "lamina"]
            .iter()
            .enumerate()
        {
            let idx = old_materials + i;
            let s = usize::from(i == 5);
            let mat = &lib.materials[idx];
            let hero_index = old_maps + s;
            let normal_strength = if s == 1 { 1. } else { 0.48 };
            let neutral =
                [153., 149., 139.].map(|c: f64| (((c / 255. + 0.055) / 1.055).powf(2.4)) as f32);
            let matches_gain = if matches!(i, 3 | 4) {
                mat.base[3] == 1.0
                    && neutral
                        .iter()
                        .zip(mat.base)
                        .all(|(q, b)| (q * b - 1.0).abs() < 2e-6)
            } else {
                mat.base == [1.; 4]
            };
            ensure!(
                mat.params[2] == normal_strength
                    && mat.params[3] == -((hero_index + 1) as f32)
                    && mat.layer as usize == old_layers + s
                    && matches_gain,
                "wrong material dispatch {role}"
            );
            role_table.push(json!({"role":role,"material":idx,"base_layer":mat.layer,"flags":mat.flags,
               "params":mat.params,"base":mat.base,"hero_texture_index":hero_index,"hero_asset":lib.hero_pbr[hero_index].label,
               "hero_digest":lib.hero_pbr[hero_index].sha256}));
        }
    }
    let idx = &lib.models[donor as usize];
    ensure!(m.meshes[..3] == idx.meshes[..3] && m.cast[2] == idx.cast[2]);
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../../../assets/fig-manifest.json"))?;
    let admission = json!({"tree_id":TREE_ID,"row":SURVEY_ROW,"list_id":id,"origin_m":origin,
        "yaw":inst.yaw,"scale":inst.scale,"pad":inst.pad,"material_sha256":hero,
        "donor":donor,"selected":selected,"mesh_ids":m.meshes,"model_center":m.center,
        "radius":m.radius,"lod":m.lod,"casts":m.cast,"meshes_opaque_cut":mesh_triangles,
        "blade_batches":blade_batches,"swatch":swap,"manifest":manifest,"roles":role_table,
        "rt_leaf":if traced {"see posed-rt.json for per-frame TLAS ownership"} else {"rest-pose donor proxy, no traced scene in this test"}});
    std::fs::write(
        dir.join("identity.json"),
        serde_json::to_vec_pretty(&admission)?,
    )?;
    eprintln!(
        "isolated fig {selected} {origin:?} yaw={} scale={:?}, donor={donor}, boundaries={:?}",
        inst.yaw, inst.scale, m.lod
    );
    let terrain = [
        [-500., 0., -500.],
        [-500., 0., 500.],
        [500., 0., 500.],
        [500., 0., -500.],
    ]
    .map(|pos| Vertex {
        pos: (base + Vec3::from_array(pos)).to_array(),
        normal: 0x00007f00,
        color: 0xff898982,
    });
    let objects = [GpuObject::new(
        ObjectKind::Terrain,
        (base + Vec3::new(-500., -0.1, -500.)).to_array(),
        (base + Vec3::new(500., 0., 500.)).to_array(),
        0,
        6,
        0,
    )];
    let mut r = Renderer::from_parts(&ctx, &terrain, &[0, 1, 2, 0, 2, 3], &objects, format, 1)?;

    r.attach_props(&ctx, &lib)?;
    let p = r.props.get().context("props absent")?;
    p.set_enabled(true);
    p.set_features(p2.features);
    if !traced {
        r.write(
            &ctx.queue,
            eo_render::upload::Target::PropInstances,
            0,
            bytemuck::bytes_of(&inst),
        );
        p.set_high_water(1);
    }
    p.set_resident_bounds(ResidentPropBounds {
        street: PropRegion::from_instances(&[inst]),
        ..Default::default()
    });
    let target = SourceTarget::new(&ctx, format);
    r.look.set_options(&ctx.device, args.look);
    r.look.set_time_of_day(13.5);
    let sky = r.look.sky.options();
    let actual_layers = p.fig_diagnostics()["bound_hero_layers"]
        .as_u64()
        .context("missing binding metadata")? as usize;
    let bindings = json!({"tag_materials":tag,"bc7_supported":bc7,"requested_pixels":res,
        "effective_pixels":if actual_layers!=0 {res}else{0},"bound_hero_layers":actual_layers,
        "fallback_pixels":[eo_render::props_lib::ALBEDO_RES,eo_render::props_lib::AUX_RES],
        "library_layers":lib.hero_pbr.len(),"mips":eo_render::props_lib::hero_mip_count(res),
        "effective_bytes":actual_layers*3*eo_render::props_lib::hero_bc7_chain_bytes(res),
        "formats":["Bc7RgbaUnormSrgb","Bc7RgbaUnorm","Bc7RgbaUnorm"]});
    eprintln!("fig bindings {bindings}");
    let profile = json!({"hero":bindings,"isolated":true,"full_play":false,"options":flags,"width":target.width,"height":target.height,
         "ground":"level plane","city_lights_and_probes":false,"impostor_inventory_rendered":false,
         "gpu_bytes":p.bytes,"adapter":ctx.info.name,"hour":13.5,"shadows":args.look.shadows,
         "weather_fx":sky.weather_fx,"wind_flags":p2.features,"velocity":args.look.foliage_velocity,
         "taa":sky.taa,"render_scale":sky.render_scale,"map_size":args.look.shadow_map,"sky_seed":sky.seed,
         "source_lighting":features.source_lighting,"sky_transport":features.sky_transport,
         "tree_tone":features.tree_tone,"shade_tone":features.shade_tone,"photoreal":features.photoreal});
    std::fs::write(
        dir.join("profile.json"),
        serde_json::to_vec_pretty(&profile)?,
    )?;
    ensure!(!traced || (paired && p2.fig_trace && eo_render::rt_match::skin()),
        "posed_fig_rt_site requires --fig-assembly --nanite-pages --nanite-lod --fig-trace --rt-scene-match and a traced pass");
    if paired {
        ensure!(p.fig_diagnostics()["nanite"]["visible_normals"] == p2.fig_visible_normals);
        ensure!(
            p.fig_diagnostics()["hero_resolution"] == res
                && if hero_expected {
                    bc7 && actual_layers == lib.hero_pbr.len()
                } else {
                    actual_layers == 0
                },
            "hero binding failure {bindings}"
        );
        if traced {
            return fig_rt::run(&ctx, &r, &target, &args, inst, key, old_materials as u32, &dir);
        }
        return paired_views(&ctx, &r, &target, &args, inst, &dir);
    }
    let mut poses = vec![("site-close", 11., 62.)];
    if marine {
        poses.extend([("site-calm", 11., 62.), ("site-weather", 11., 62.)]);
    } else if !swap {
        poses.extend([
            ("site-under", 3.5, 42.),
            ("site-16", 16., 62.),
            ("site-17", 17., 62.),
            ("site-18", 18., 62.),
            ("site-19", 19., 62.),
            ("site-21", 21., 62.),
            ("site-mid", 28., 44.),
            ("site-zoom", 28., 16.),
            ("site-wide", 75., 60.),
            ("site-mid-zoom", 75., 14.),
            ("site-far", 180., 60.),
            ("site-far-zoom", 180., 14.),
        ]);
    }
    let mut assembled = false;
    let mut ordinary = false;
    let mut dual = false;
    for (name, distance, fov) in poses {
        let eye = Vec3::new(0., 1.7, distance);
        let mut cam = Camera::new(
            eye,
            0.,
            ((5.2 * inst.scale[1] - 1.7) / distance).atan(),
            16. / 9.,
        );
        cam.fov_y_deg = fov;
        let path = dir.join(format!("{name}.png"));
        let probe = matches!(name, "site-calm" | "site-weather");
        let (crown, comparison) = if probe {
            let kind = if name == "site-weather" {
                eo_sky::Kind::Marine
            } else {
                eo_sky::Kind::Clear
            };
            fig_motion::capture(&ctx, &r, &cam, &target, 4, &path, kind, on)?
        } else {
            p.set_time(0.7);
            (
                target.capture(&ctx, &r, &cam, 4, &path)?,
                serde_json::Value::Null,
            )
        };
        let samples = p.stats_readback(&ctx)?;
        let pose = p.fig_diagnostics();
        let is_close = samples[1] == 640436 || samples[9] == 640436;
        let is_full = samples[0] == 1 && samples[8] == 0 && samples[10] == 0;
        let pair = samples[0] == 0 && samples[8] == 1 && samples[10] == 1;
        let data = json!({"view":name,"eye":eye.to_array(),"pitch":cam.pitch,"fov":fov,
            "crown_pixels":crown,"model":inst.model,"draws":samples,"pose":pose,"depth":comparison,
            "cascade_updates":r.look.encoded_shadow_mask(),"jitter":r.look.sky.jitter()});
        std::fs::write(
            path.with_extension("json"),
            serde_json::to_vec_pretty(&data)?,
        )?;
        eprintln!("isolated {name} model={selected} draws={samples:?} pose={pose}");
        ensure!(
            pose["admitted"] == on && (is_full || pair),
            "missing or duplicate owner at {name}"
        );
        if !on {
            ensure!(!is_close && samples[3] != 640436);
        }
        if on && distance <= 11. {
            ensure!(
                samples[..4] == [1, 640436, 1, 640436],
                "missing fig in sun or camera"
            );
            ensure!(
                pose["hero_resolution"] == res
                    && if hero_expected {
                        bc7 && actual_layers == lib.hero_pbr.len()
                    } else {
                        actual_layers == 0
                    },
                "hero binding failure {bindings}"
            );
        }
        if on && name == "site-weather" {
            ensure!(
                pose["moving_joints"].as_u64().unwrap_or(0) > 0
                    && pose["velocity_pipeline"] == true
                    && pose["motion"] == true
            );
        }
        if distance >= 28. {
            ensure!(
                !is_close && samples[3] != 640436,
                "stock distant close leak"
            );
        }
        assembled |= is_close;
        ordinary |= !is_close;
        dual |= pair;
    }
    if on && !marine && !swap {
        ensure!(
            assembled && ordinary && dual,
            "missed either crossover or interior frames"
        );
    }
    Ok(())
}

/// Repeat the renderer's prop velocity draw against the retained scene depth.
/// Isolate foliage from rain and read the tag and two half-float UV components.
fn velocity_pixels(
    ctx: &GpuContext,
    r: &Renderer,
    target: &SourceTarget,
) -> Result<[usize; 2]> {
    let depth = r.scene_depth(&target.targets.depth);
    let size = depth.texture().size();
    let (w, h) = r.look.render_size();
    ensure!(w <= size.width && h <= size.height);
    let format = eo_render::sky::vel_format();
    ensure!(format == wgpu::TextureFormat::Rgba16Float);
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fig prop velocity probe"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    let row = (w * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fig velocity readback"),
        size: u64::from(row) * u64::from(h),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: eo_render::sky::VEL_NONE,
                        g: eo_render::sky::VEL_NONE,
                        b: 0.,
                        a: 0.,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: None,
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_viewport(0., 0., w as f32, h as f32, 0., 1.);
        pass.set_scissor_rect(0, 0, w, h);
        r.props
            .get()
            .context("missing prop draw")?
            .draw_velocity(&mut pass, &r.look);
    }
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = eo_render::read_mapped(ctx, &buf)?;
    let mut tagged = 0;
    let mut moving = 0;
    for line in raw.chunks_exact(row as usize) {
        for px in line[..w as usize * 8].chunks_exact(8) {
            let half = |i: usize| u16::from_le_bytes([px[i], px[i + 1]]);
            if half(4) == 0x3c00 {
                let (x, y) = (half(0) & 0x7fff, half(2) & 0x7fff);
                ensure!(x < 0x7c00 && y < 0x7c00, "non-finite foliage velocity");
                tagged += 1;
                moving += usize::from((x | y) != 0);
            }
        }
    }
    Ok([tagged, moving])
}

/// The only raised geometry is the installed tree. Measure coverage in both
/// projections from their actual depth buffers, independently of fog or TAA.
fn raised_pixels(
    values: &[f32],
    stride: u32,
    size: (u32, u32),
    local_to_clip: glam::Mat4,
    clear: f32,
) -> Result<usize> {
    let (w, h) = size;
    ensure!(w > 0 && h > 0 && w <= stride && values.len() >= (stride * h) as usize);
    let inverse = local_to_clip.inverse();
    ensure!(inverse.is_finite());
    let mut count = 0;
    for y in 0..h {
        let row = (y * stride) as usize;
        let ny = 1. - (y as f32 + 0.5) * (2. / h as f32);
        for (x, &z) in values[row..row + w as usize].iter().enumerate() {
            if z == clear {
                continue;
            }
            ensure!((0.0..=1.0).contains(&z), "invalid depth {z}");
            let nx = (x as f32 + 0.5) * (2. / w as f32) - 1.;
            let point = inverse.project_point3(Vec3::new(nx, ny, z));
            if point.y > 1. && point.x.abs() < 20. && point.z.abs() < 20. {
                count += 1;
            }
        }
    }
    Ok(count)
}

fn paired_views(
    ctx: &GpuContext,
    r: &Renderer,
    target: &SourceTarget,
    args: &crate::Args,
    inst: eo_render::props::GpuPropInstance,
    dir: &std::path::Path,
) -> Result<()> {
    use crate::bench::{read_resolved, ts_chunk_stride};
    use eo_render::props::{EMPTY, F_FADE};
    const VIEW_FRAMES: usize = 12;
    const MAIN: u32 = eo_render::QUERIES_PER_FRAME;
    const PROPS: u32 = eo_render::props::QUERIES_PER_FRAME;
    let p = r.props.get().context("props absent")?;
    let base = Vec3::from_array(inst.pos);
    let fade = args.props2.features & F_FADE != 0;
    let velocity = args.look.foliage_velocity && r.look.sky.options().taa;
    r.set_keep_depth(true);
    let mut frame = 0;
    let mut resident_frame = None;
    // The last two views use the same eye and field of view. Remove only the
    // uploaded instance, keeping the conservative bounds and scan range live
    // so the GPU must retire the previous frame's nonzero indirect command.
    for (name, distance, fov) in [
        ("site-150", 150., 62.),
        ("site-150-zoom", 150., 14.),
        ("site-moving", 9., 62.),
        // Wide lens to include the tree in C0's caster projection. This
        // tests caster depth only, independent of receiver cascade choice.
        ("site-brick-sun", 63., 100.),
        ("site-fine-sun", 58., 100.),
        // Keep the same tree centred on either side of one projected pixel.
        ("site-112", 112., 62.),
        ("site-115", 115., 62.),
        ("site-180", 180., 62.),
        ("site-190", 190., 62.),
        ("site-resident", 150., 62.),
        ("site-evicted", 150., 62.),
    ] {
        let sun_pair = matches!(name, "site-brick-sun" | "site-fine-sun");
        let focused = sun_pair || matches!(name, "site-112" | "site-115");
        // These distances bracket the installed tree's cut at 1080p. Use
        // the active scene size, since the output can be upscaled.
        if focused && (r.look.render_size() != (1920, 1080) || (sun_pair && !args.look.shadows)) {
            eprintln!("skipping {name} because the projection or shadow settings differ");
            continue;
        }
        let check_c0 = args.look.shadows && (name == "site-moving" || sun_pair);
        let fine = matches!(
            name,
            "site-moving" | "site-150-zoom" | "site-fine-sun" | "site-112"
        );
        let retiring = name == "site-190" && fade;
        let evicted = name == "site-evicted";
        if evicted {
            r.write(
                &ctx.queue,
                eo_render::upload::Target::PropInstances,
                0,
                bytemuck::bytes_of(&EMPTY),
            );
        }
        let eye = base + Vec3::new(0., 1.7, distance);
        let mut cam = Camera::new(
            eye,
            0.,
            ((5.2 * inst.scale[1] - 1.7) / distance).atan(),
            target.width as f32 / target.height as f32,
        );
        cam.fov_y_deg = fov;
        let path = dir.join(format!("{name}.png"));
        let mut history = Vec::new();
        // Use the benchmark's two query layouts with a fresh slot for every
        // frame. Do not reuse an unwritten optional pass from another view.
        let queries = ctx.timestamps.then(|| {
            [MAIN, PROPS].map(|width| {
                let set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("fig view timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: width * VIEW_FRAMES as u32,
                });
                let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("fig view timestamp resolve"),
                    size: ts_chunk_stride(width),
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                (set, buffer)
            })
        });
        // The seven pages upload two per frame. Keep the first three frames
        // in the evidence, including the ordinary donor before publication.
        let draws = loop {
            frame += 1;
            p.set_time(0.7 + f64::from(frame - 1) / 60.);
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            let slot = history.len() as u32;
            let ts = queries.as_ref().map(|[main, props]| {
                p.set_timestamps(Some((props.0.clone(), slot * PROPS)));
                (&main.0, slot * MAIN)
            });
            r.encode(&mut enc, &target.view, None, &target.targets.depth, ts);
            p.set_timestamps(None);
            ctx.queue.submit([enc.finish()]);
            let stats = p.stats_readback(ctx)?;
            ensure!(stats.len() >= 16 && stats[15] == 0, "{name} frame {frame}: {stats:?}");
            if frame < 4 {
                ensure!(
                    stats[12..16] == [0; 4] && stats[0] == 1 && stats[1] > 0 && stats[1] != 640436,
                    "incomplete page set did not retain the donor {stats:?}"
                );
                if frame == 1 {
                    crate::bench::write_png(
                        &dir.join("site-cold.png"),
                        target.width,
                        target.height,
                        &crate::bench::read_color(ctx, &target.out)?,
                    )?;
                }
            }
            let mask = r.look.encoded_shadow_mask();
            history.push(json!({
                "frame":frame,"draws":stats,"shadow_mask":mask,
                "timestamp_query":ctx.timestamps,"gpu":null,
            }));
            if evicted {
                ensure!(stats[..16] == [0; 16], "stale draw after eviction {stats:?}");
                if history.len() == 1 {
                    let first = p.fig_brick_readback(ctx)?;
                    let prior: u64 = resident_frame.context("missing resident control")?;
                    ensure!(
                        first["frame"] == prior + 1
                            && first["indirect"] == json!([0, 0])
                            && first["cuts"] == json!([0, 0]),
                        "stale command or skipped eviction frame {first}"
                    );
                    history[0]["brick"] = first;
                }
            }
            if history.len() >= 4 && frame >= 6 && (!check_c0 || mask & 1 != 0) {
                break stats;
            }
            ensure!(history.len() < VIEW_FRAMES, "no near cascade refresh");
        };
        if let Some([(main, main_out), (props, props_out)]) = &queries {
            // stats_readback has waited for the last submission. On Metal,
            // resolving in the draw itself can race the last timestamp.
            let count = history.len() as u32;
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.resolve_query_set(main, 0..count * MAIN, main_out, 0);
            enc.resolve_query_set(props, 0..count * PROPS, props_out, 0);
            ctx.queue.submit([enc.finish()]);
            let main_ticks = read_resolved(ctx, main_out, 1, MAIN, ts_chunk_stride(MAIN))?;
            let prop_ticks = read_resolved(ctx, props_out, 1, PROPS, ts_chunk_stride(PROPS))?;
            let period = f64::from(ctx.queue.get_timestamp_period());
            let ms = |a: u64, b: u64| {
                (period.is_finite() && period > 0. && a != 0 && b > a)
                    .then(|| (b - a) as f64 * period / 1e6)
            };
            // Match the benchmark's GPU span from cull begin to post end.
            // Prop passes may overlap and are separate observations.
            for (i, row) in history.iter_mut().enumerate() {
                let frame_ticks = &main_ticks[i * MAIN as usize..(i + 1) * MAIN as usize];
                let props_ticks = &prop_ticks[i * PROPS as usize..(i + 1) * PROPS as usize];
                row["gpu"] = json!({
                    "timestamp_period_ns":period,
                    "frame_ticks":frame_ticks,
                    "props_ticks":props_ticks,
                    "frame_ms_cull_begin_to_post_end":ms(frame_ticks[0], frame_ticks[eo_render::look::Q_POST as usize + 1]),
                    "props_cull_ms":ms(props_ticks[0], props_ticks[1]),
                    "props_casters_ms":ms(props_ticks[2], props_ticks[3]),
                    "props_wires_ms":ms(props_ticks[4], props_ticks[5]),
                });
            }
        }
        let pose = p.fig_diagnostics();
        let gpu = p.fig_brick_readback(ctx)?;
        let viewport = r.look.render_size();
        ensure!(!focused || viewport == (1920, 1080), "active viewport changed at {name}");
        let jitter = r.look.sky.jitter();
        cam.jitter = jitter;
        let clip = cam.view_proj_rel() * glam::Mat4::from_translation(base - eye);
        let image = crate::bench::fig_scene_depth(ctx, r, &target.targets.depth, &cam)?;
        let raised = raised_pixels(&image.d, image.w, viewport, clip, 0.)?;
        let mut shadow = None;
        if check_c0 {
            ensure!(r.look.encoded_shadow_mask() & 1 != 0, "stale C0 at {name}");
            let vp = r.look.shadow_cascade_vps()[0];
            let layer = r.look.shadow_layer_views().first().context("missing C0")?.clone();
            let sun = crate::bench::fig_layer_depth(ctx, layer, &cam)?;
            let local = glam::Mat4::from_cols_array_2d(&vp) * glam::Mat4::from_translation(base);
            let covered = raised_pixels(&sun.d, sun.w, (sun.w, sun.h), local, 1.)?;
            shadow = Some(json!({
                "raised_pixels":covered,"size":[sun.w,sun.h],"vp":vp,"caster_only":sun_pair,
            }));
            ensure!(covered > 0, "no raised geometry in C0 depth at {name}");
        }
        let motion = velocity.then(|| velocity_pixels(ctx, r, target)).transpose()?;
        crate::bench::write_png(
            &path,
            target.width,
            target.height,
            &crate::bench::read_color(ctx, &target.out)?,
        )?;
        let data = json!({
            "view":name,"eye":eye.to_array(),"origin_m":inst.pos,"pitch":cam.pitch,"fov":fov,
            "viewport":viewport,"depth_size":[image.w,image.h],"jitter":jitter,
            "view_projection":cam.view_proj().to_cols_array_2d(),
            "focal_px":0.5 * viewport.1 as f32 * cam.proj().y_axis.y.abs(),
            "model":inst.model,"draws":draws,"history":history,"pose":pose,"brick":gpu,
            "camera_raised_pixels":raised,"velocity_replay_tagged_nonzero":motion,
            "cascade_updates":r.look.encoded_shadow_mask(),"c0":shadow,"fade":fade,
        });
        std::fs::write(path.with_extension("json"), serde_json::to_vec_pretty(&data)?)?;
        eprintln!("fig {name} {viewport:?} raised={raised} velocity={motion:?} draws={draws:?} gpu={gpu}");

        let [camera, sun]: [u32; 2] = serde_json::from_value(gpu["indirect"].clone())?;
        let [camera_cut, sun_cut]: [u32; 2] = serde_json::from_value(gpu["cuts"].clone())?;
        ensure!(
            gpu["error"] == 0
                && gpu["owner"] == draws[14]
                && gpu["points"] == json!(&draws[12..14])
                && camera == (if camera_cut == 2 { draws[12] } else { 0 })
                && sun == (if sun_cut == 2 { draws[13] } else { 0 }),
            "indirect or compaction mismatch at {name}"
        );
        if evicted {
            ensure!(camera_cut == 0 && sun_cut == 0 && raised == 0);
            ensure!(motion.is_none_or(|v| v == [0, 0]));
            continue;
        }
        ensure!(raised > 0 && pose["admitted"] == true, "missing tree at {name}");
        ensure!(
            draws[14] == (if fine { 0x8000_0001 } else { 1 })
                && gpu["pages"].as_u64().unwrap_or_default() > 0
                && gpu["pages"] == pose["nanite"]["page_count"]
                && gpu["runs"].as_u64().unwrap_or_default() > 0
                && gpu["runs"] == pose["nanite"]["published_runs"]
                && gpu["pose"].as_u64().unwrap_or_default() > 0
                && gpu["pose"] == pose["nanite"]["pose"]
                && gpu["frame"] == pose["nanite"]["frame"],
            "owner, residency or pose mismatch at {name}"
        );
        if retiring {
            ensure!(
                camera_cut == 0 && draws[0] == 0 && draws[8] == 1 && draws[10] == 0,
                "terminal fade was replaced"
            );
        } else if fine {
            ensure!(camera_cut == 1 && draws[..2] == [1, 640436] && draws[12] == 0);
            if check_c0 {
                ensure!(sun_cut == 1 && draws[2..4] == [1, 640436] && draws[13] == 0);
            }
        } else {
            let roles: [u32; 6] = serde_json::from_value(gpu["roles"].clone())?;
            ensure!(
                camera_cut == 2 && camera > 0 && draws[..2] == [0, 0]
                    && gpu["triangles"].as_u64().unwrap_or_default() > 0
                    && roles.iter().sum::<u32>() == camera
                    && roles[5] > 0,
                "missing brick geometry or source material at {name}"
            );
        }
        if name == "site-brick-sun" {
            let sun_roles: [u32; 6] = serde_json::from_value(gpu["sun_roles"].clone())?;
            ensure!(
                [camera_cut, sun_cut] == [2, 2]
                    && camera > 0
                    && sun > 0
                    && draws[12..14] == [camera, sun]
                    && draws[2..4] == [0, 0]
                    && sun_roles.iter().sum::<u32>() == sun,
                "missing brick caster or mismatched C0 materials at {name}"
            );
            if velocity || pose["moving_joints"].as_u64().unwrap_or_default() > 0 {
                let moving = gpu["sun_moving"].as_u64().context("missing caster motion")?;
                ensure!(moving > 0 && moving <= u64::from(sun), "invalid caster motion {moving}");
            }
        }
        if name == "site-resident" {
            resident_frame = gpu["frame"].as_u64();
        }
        if velocity && !retiring {
            ensure!(
                pose["velocity_pipeline"] == true && pose["motion"] == true
                    && pose["moving_joints"].as_u64().unwrap_or_default() > 0
                    && motion.is_some_and(|v| v[1] > 0)
                    && (fine || gpu["moving"].as_u64().unwrap_or_default() > 0),
                "no visible posed motion at {name}"
            );
        }
    }
    r.set_keep_depth(false);
    Ok(())
}
