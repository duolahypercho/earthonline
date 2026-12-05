//! Streamed content at run time: the kit texture maps, the Blender-built
//! buildings' models and (slice 3) the kit buildings' packs. Everything goes
//! through one budgeted upload queue (`eo_render::upload`): at most
//! `--upload-budget-mb` bytes are written to the GPU per frame, a large model
//! or pack is spread over several frames, and its object entries and LOD
//! readiness are written only once all of its data is on the GPU.

use crate::{Args, World, cache_dir};
use anyhow::Result;
use eo_assets::LoadSource;
use eo_render::authored::{ArenaBase, GpuLodGroup, Streamer};
use eo_render::kit::{KitArena, KitRuntime};
use eo_render::scene::{GpuObject, Vertex};
use eo_render::upload::{Data, Job, PumpStats, Target, UploadQueue, Write};
use eo_render::{GpuContext, Renderer, RendererInit, hitch, wgpu};
use glam::Vec3;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

static PLAY_STREET_DEFAULTS: AtomicBool = AtomicBool::new(false);
static PLAY_ROAD_WEAR: AtomicBool = AtomicBool::new(false);
static PLAY_PAVEMENT_AGE: AtomicBool = AtomicBool::new(false);

/// Enable the street PBR & round-2 street detail passes by default in interactive
/// play (`--play`), while still letting every `--no-<feature>` switch turn any off.
pub fn set_play_street_defaults(on: bool) {
    PLAY_STREET_DEFAULTS.store(on, Ordering::Relaxed);
}

/// Set interactive `--play` default for `--road-wear` (`--no-road-wear` overrides).
pub fn set_play_road_wear(on: bool) {
    PLAY_ROAD_WEAR.store(on, Ordering::Relaxed);
}

/// Set interactive `--play` default for `--pavement-age` (`--no-pavement-age` overrides).
pub fn set_play_pavement_age(on: bool) {
    PLAY_PAVEMENT_AGE.store(on, Ordering::Relaxed);
}

fn opt_street_switch(name: &str, default: bool) -> bool {
    let (on, off) = (format!("--{name}"), format!("--no-{name}"));
    let last = std::env::args().rev().find(|a| *a == on || *a == off);
    match last.as_deref() {
        Some(s) => s == on,
        None => default,
    }
}

pub struct Bases {
    pub models: ArenaBase,
    pub kit: KitArena,
    pub street: eo_render::street::StreetArena,
    /// Some when the Blender models share an arena of these
    /// vertices and indices (view detail on), instead of a slot each.
    pub model_arena: Option<(u32, u32)>,
    /// the near packs' own part of the kit arena (view detail on).
    pub kit_near: Option<(u32, u32, u32)>,
    /// The far layer's GPU side is attached. It needs multi-draw-indirect-count
    /// (absent on Metal); without it the far layer's CPU side is not started
    /// either, since nothing would draw what it bakes and it would never settle.
    pub far_layer: bool,
    /// the grade-separated roads' part of the arenas, after the street's
    /// (all zero unless `--structures` built a non-empty world; structures.rs).
    pub structures: eo_render::structures::StructuresArena,
    /// where their groups and materials are (default unless drawn).
    pub structures_placement: eo_render::structures::Placement,
}

/// Slice 4 street arena (near packs): vertices, indices, objects.
/// (the street ground, eo-street `ground`, adds up to 4,225 vertices, 24,576
/// indices and an object a tile: the sizes below make room for it.)
pub const STREET_ARENA: (u32, u32, u32) = (2_200_000, 5_000_000, 1536);

/// The kit arena's sizes without `--kit-arena-*` (main.rs defaults).
const KIT_ARENA_DEFAULT: (u32, u32, u32) = (16_000_000, 26_000_000, 32_768);

/// with view detail on the arenas are sized from the peaks the
/// bench measured with it on (README "View-gated detail"), with a margin;
/// `--full-arenas` (or `--no-view-detail`) keeps today's sizes. The kit
/// arena is split: the mid packs (radial) and the near packs (in view) each
/// have a part of their own, so near packs can never keep a mid pack out.
/// A part that fills defers the pack (it shows the other rung or the box)
/// until space frees.
/// Measured with view detail on and today's arenas (2026-11-15, nine bench
/// paths incl. Castro, the drive and the elevated sweep, `--stream-all-paths`):
/// resident mid packs at most 8.30 M vertices / 12.90 M indices / 3,413
/// objects, near packs 2.50 M / 3.82 M / 394, the street 163 k / 235 k / 52.
/// Sized at about 1.33x (mid), 1.4x (near) and 2.5x (street).
pub const VD_KIT_MID: (u32, u32, u32) = (11_000_000, 17_000_000, 4_608);
pub const VD_KIT_NEAR: (u32, u32, u32) = (3_500_000, 5_400_000, 640);
pub const VD_STREET_ARENA: (u32, u32, u32) = (640_000, 1_400_000, 384); // with the street ground (eo-street `ground`): up to 4,225 vertices, 24,576 indices and one more object a tile

/// the most model vertices and indices that can stand within
/// MODEL_DROP_M of any point (a 40 m grid over the models, each counted
/// within MODEL_DROP_M + the grid's half diagonal): the model arena never
/// fills, whatever the view.
pub fn model_arena_bound(set: &eo_render::authored::AuthoredSet) -> (u32, u32) {
    if set.buildings.is_empty() {
        return (0, 0);
    }
    let pts: Vec<(Vec3, f32, u32, u32)> = set
        .buildings
        .iter()
        .map(|b| {
            let g = &set.groups[b.group as usize];
            let extra = far_model_extra(&b.id, eo_render::far_city::FarCity::current().landmark_models);
            (Vec3::new(g.center[0], 0.0, g.center[2]), g.radius + extra, b.slot.vertex_count, b.slot.index_count)
        })
        .collect();
    let step = 40.0f32;
    let reach = MODEL_DROP_M + step * std::f32::consts::FRAC_1_SQRT_2;
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &pts {
        lo = lo.min(p.0);
        hi = hi.max(p.0);
    }
    let (mut best_v, mut best_i) = (0u64, 0u64);
    let mut x = lo.x - MODEL_DROP_M;
    while x <= hi.x + MODEL_DROP_M {
        let mut z = lo.z - MODEL_DROP_M;
        while z <= hi.z + MODEL_DROP_M {
            let c = Vec3::new(x, 0.0, z);
            let (mut v, mut i) = (0u64, 0u64);
            for p in &pts {
                if (p.0 - c).length() - p.1 <= reach {
                    v += p.2 as u64;
                    i += p.3 as u64;
                }
            }
            best_v = best_v.max(v);
            best_i = best_i.max(i);
            z += step;
        }
        x += step;
    }
    (best_v.min(set.vertex_capacity as u64) as u32, best_i.min(set.index_capacity as u64) as u32)
}

/// Threads baking the ambient volume (`--ambient-volume`; below the render thread).
const AMBIENT_THREADS: usize = 4;
/// (`--look cinematic`, stage L2) the street lamp palette's cell (m): fine
/// enough that a lamp near a corner finds its own street, not the crossing one.
const PALETTE_CELL_M: f64 = 16.0;

/// The renderer, with the static scene uploaded; the world's CPU copy of the scene's
/// vertices and indices is freed after (`World::release_scene_geometry`), so a world
/// makes one renderer.
/// (`--supermarket`) The market's practicals as shop lights for the sky's gather (sky_lights.wgsl
/// `lt_interior_shop`): open all day (`span` 24), aimed down, each tube's axis in its kind
/// (shop_lights.rs `INTERIOR_TUBE_*_KIND`), linear colour at unit luminance. The ceiling
/// troffers and the gallery lights shift toward a neutral 3600-3850 K, the pendants keep their
/// 2700 K and the coolers their 5500 K; the troffers reach 15 m (at 0.8 x their candela) so the
/// honed floor's reflections run the aisle's length.
fn supermarket_shop_lights(sm: &crate::supermarket::Supermarket) -> Vec<eo_render::shop_lights::GpuShopLight> {
    supermarket_shop_lights_from(&sm.lights)
}

fn supermarket_shop_lights_from(lights: &[crate::supermarket::PracticalLight]) -> Vec<eo_render::shop_lights::GpuShopLight> {
    use eo_render::shop_lights::{INTERIOR_TUBE_X_KIND, INTERIOR_TUBE_Y_KIND, INTERIOR_TUBE_Z_KIND};
    lights
        .iter()
        .map(|l| {
            let mut lin = l.color.map(|c| c.clamp(0.0, 1.0).powf(2.2));
            let white_mix = match l.kind.as_str() {
                "troffer_z" | "troffer_x" => 0.55,
                "gallery_warm" => 0.62,
                "pendant_warm" => 0.25,
                "undershelf_led" | "undershelf_x" => 0.15,
                _ => 0.0,
            };
            for c in &mut lin {
                *c += (1.0 - *c) * white_mix;
            }
            let lum = (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]).max(1e-4);
            let ceiling = l.radius_m >= 8.5 && matches!(l.kind.as_str(), "troffer_z" | "troffer_x" | "gallery_warm");
            let (kind, half_len_m) = match l.kind.as_str() {
                "cooler_cool" => (INTERIOR_TUBE_Y_KIND, 0.8),
                "troffer_x" | "undershelf_x" => (INTERIOR_TUBE_X_KIND, 1.2),
                "pendant_warm" => (INTERIOR_TUBE_Z_KIND, 0.16),
                _ => (INTERIOR_TUBE_Z_KIND, 1.2), // troffer_z, gallery_warm, undershelf_led: along the market's z
            };
            eo_render::shop_lights::GpuShopLight {
                pos: l.position.to_array(),
                range: if ceiling { l.radius_m.max(15.0) } else { l.radius_m }.clamp(4.0, 16.0),
                colour: lin.map(|c| c / lum),
                candela: (l.intensity * 65.0 * if ceiling { 0.80 } else { 1.0 }).clamp(120.0, 1600.0),
                dir: [0.0, -1.0, 0.0],
                area: half_len_m,
                open: 0.0,
                span: 24.0,
                security: 1.0,
                kind,
            }
        })
        .collect()
}

/// (`--interior-pbr` with `--rt-gi` or `--rt-reflect`) The market's enclosure and practicals for the traced scene.
fn supermarket_rt_interior(sm: &crate::supermarket::Supermarket, lights: &[eo_render::shop_lights::GpuShopLight]) -> (eo_render::rt_scene::RtInteriorBox, Vec<eo_render::rt_scene::RtInteriorLight>) {
    let l = &sm.layout;
    let enclosure = eo_render::rt_scene::RtInteriorBox {
        origin_xz: [l.origin.x as f32, l.origin.y as f32],
        across_xz: [l.across.x as f32, l.across.y as f32],
        back_xz: [l.back.x as f32, l.back.y as f32],
        extent_xz: [24.0, 24.0],
        y_range: [l.floor_y as f32, l.ceiling_y as f32],
    };
    let lights = lights
        .iter()
        .take(eo_render::rt_scene::MAX_INTERIOR_LIGHTS)
        .map(|g| eo_render::rt_scene::RtInteriorLight { pos_range: [g.pos[0], g.pos[1], g.pos[2], g.range], color_intensity: [g.colour[0], g.colour[1], g.colour[2], g.candela] })
        .collect();
    (enclosure, lights)
}

pub fn make_renderer(ctx: &GpuContext, world: &mut World, args: &Args, format: wgpu::TextureFormat, debug_ids: bool) -> Result<(Renderer, Bases)> {
    anyhow::ensure!(!world.scene_released, "the static scene's vertices were freed after this world's first renderer");
    let made = build_renderer(ctx, world, args, format, debug_ids)?;
    world.release_scene_geometry();
    Ok(made)
}

fn build_renderer(ctx: &GpuContext, world: &World, args: &Args, format: wgpu::TextureFormat, debug_ids: bool) -> Result<(Renderer, Bases)> {
    let set = &world.authored;
    let mut objects = world.scene.objects.clone();
    let models = ArenaBase {
        vertex: world.scene.vertices.len() as u32,
        index: world.scene.indices.len() as u32,
        object: objects.len() as u32,
    };
    // the arenas' sizes (full sizes with --no-view-detail).
    let sized = args.perf.view_detail.enabled;
    let model_arena = (sized && !set.buildings.is_empty()).then(|| model_arena_bound(set));
    let (model_v, model_i) = model_arena.unwrap_or((set.vertex_capacity, set.index_capacity));
    let kit_default = (args.kit_vertices, args.kit_indices, args.kit_objects) == KIT_ARENA_DEFAULT;
    let kit_near = (sized && kit_default).then_some(VD_KIT_NEAR);
    let (kit_v, kit_i, kit_o) = match kit_near {
        Some(n) => (VD_KIT_MID.0 + n.0, VD_KIT_MID.1 + n.1, VD_KIT_MID.2 + n.2),
        None => (args.kit_vertices, args.kit_indices, args.kit_objects),
    };
    let street_arena = if sized { VD_STREET_ARENA } else { STREET_ARENA };
    if sized {
        eprintln!(
            "viewdetail: arenas sized for view detail: models {model_v} vertices / {model_i} indices (every slot: {} / {}), kit {kit_v} / {kit_i} / {kit_o} (near part {:?}), street {:?}",
            set.vertex_capacity, set.index_capacity, kit_near, street_arena
        );
    }
    objects.extend(set.placeholder_objects());
    let mut groups: Vec<GpuLodGroup> = set.groups.clone();
    // the records kept resident far out: the LOD pass measures to a sphere
    // larger by the extra reach, so the model (not the footprint) draws that far.
    let far_models = eo_render::far_city::FarCity::current().landmark_models;
    for b in &set.buildings {
        let extra = far_model_extra(&b.id, far_models);
        if extra > 0.0 {
            groups[b.group as usize].radius += extra;
            eprintln!("models: {} kept resident to {:.0} m from its bounds (see FAR_MODELS)", b.id, MODEL_LOAD_M + extra);
        }
    }
    let mut kit = KitArena::default();
    if let Some(k) = &world.kit {
        assert_eq!(groups.len() as u32, k.group_base);
        groups.extend_from_slice(&k.groups);
        kit = KitArena {
            vertex_base: models.vertex + model_v,
            vertex_capacity: kit_v,
            index_base: models.index + model_i,
            index_capacity: kit_i,
            object_base: objects.len() as u32,
            object_capacity: kit_o,
        };
        objects.extend(std::iter::repeat_n(GpuObject::zeroed_kit(), kit_o as usize));
    }
    let mut street = eo_render::street::StreetArena::default();
    if let Some(s) = &world.street {
        assert_eq!(groups.len() as u32, s.group_base);
        groups.extend_from_slice(&s.groups);
        street = eo_render::street::StreetArena {
            vertex_base: models.vertex + model_v + kit.vertex_capacity,
            vertex_capacity: street_arena.0,
            index_base: models.index + model_i + kit.index_capacity,
            index_capacity: street_arena.1,
            object_base: objects.len() as u32,
            object_capacity: street_arena.2,
        };
        objects.extend(std::iter::repeat_n(GpuObject::zeroed_street(), street_arena.2 as usize));
    }
    // the grade-separated roads' arena after the street's: reserved only with
    // `--structures` and a non-empty world (else zero, and nothing above moves).
    let structures = crate::structures::arena(world, models.vertex + model_v + kit.vertex_capacity + street.vertex_capacity, models.index + model_i + kit.index_capacity + street.index_capacity, objects.len() as u32);
    objects.extend(std::iter::repeat_n(eo_render::structures::zeroed_object(), structures.object_capacity as usize));
    if let Some(l) = &world.landmarks {
        // one LOD group per landmark (the set's near/far switch), after the street's.
        assert_eq!(groups.len() as u32, l.group_base);
        groups.extend_from_slice(&l.groups);
    }
    if let Some(h) = &world.hlod {
        // the code-built authored buildings' groups (the far layer switches their box), last.
        assert_eq!(groups.len() as u32, h.extra_group_base);
        groups.extend_from_slice(&h.extra_groups);
    }
    // the grade-separated roads' groups after every other (no group above
    // moves), their concrete materials after the set's, their static objects
    // in the slots reserved above (only with `--structures` and a non-empty world).
    let materials_with_structures: Vec<eo_render::authored::GpuMaterial>;
    let mut materials: &[eo_render::authored::GpuMaterial] = &set.materials.gpu;
    let mut structures_placement = eo_render::structures::Placement::default();
    if let Some(p) = crate::structures::drawn(world) {
        structures_placement = crate::structures::placement(world, groups.len() as u32, set.materials.gpu.len() as u32);
        groups.extend(p.groups());
        materials_with_structures = set.materials.gpu.iter().copied().chain(p.materials()).collect();
        materials = &materials_with_structures;
        let first = structures.object_base as usize;
        objects.splice(first..first + structures.object_capacity as usize, p.objects(structures_placement, structures));
    }
    // the opt-in features' shader code: what is off at start is compiled out of every pipeline (stage P1).
    let features = eo_render::look::ShaderFeatures::of(&args.look, crate::structures::drawn(world).is_some(), args.structures.as_ref().is_some_and(|s| s.tunnels), args.facade_clutter > 0);
    // the playable house's materials, lights and optics: with the house loaded (`--beaver-house`, `--house-*`).
    let park_surface = (world.park.is_some() && args.park_materials && args.park_aerial_ground)
        .then(|| eo_landmarks::park_surface::SurfaceMap::load(&world.paths.repo_root)).transpose()?;
    let features = eo_render::look::ShaderFeatures {
        house: world.house.is_some(),
        park_aerial_ground: park_surface.is_some(),
        park_upper_track: world.park.as_ref().is_some_and(|p| p.upper_track.is_some()),
        park_turf_fibres: args.park_turf_fibres && world.park.as_ref().is_some_and(|p| p.upper_wear.is_some() || args.park_cycle_verge && args.park_polo_track && p.margins.is_some()),
        park_upper_wear: world.park.as_ref().is_some_and(|p| p.upper_wear.is_some()),
        park_materials: world.park.is_some() && args.park_materials,
        park_margins: world.park.as_ref().is_some_and(|p| p.margins.is_some()),
        ..features
    };
    // (`--supermarket`, `--interior-pbr`) the market's materials and lights, and its interior shading: with
    // the market loaded (its interior only with the option on); off, compiled out (the frame as before).
    // (`--park-aaa-assets`) Golden Gate Park UV0-mapped textured hero/CC0 GLB assets + alpha-cutout
    // foliage + true-4K photogrammetry park PBR arrays (`@binding(38..40)`).
    // (`--subway-art`) the station's baked light, with the station's art in the scene.
    let features = eo_render::look::ShaderFeatures {
        supermarket: world.supermarket.is_some(),
        station: world.station_objects.is_some(),
        park_aaa: world.park_aaa_layer_count > 0 || (world.park.is_some() && args.park_aaa_assets),
        interior_pbr: world.supermarket.is_some() && args.look.interior_pbr,
        ..features
    };
    // (`--supermarket`) its opaque models in the traced scene (`--rt-gi`, `--rt-reflect`); none without it.
    eo_render::rt_scene::set_traced_models(world.supermarket_handles.map_or(0..0, |h| h.objects.0..h.objects.1));
    // other players' ground contact: in an online session that draws it (net.rs, `--no-player-contact`).
    let features = eo_render::look::ShaderFeatures { player_contact: args.player_contact, ..features };
    // photo mode's term in a shared pass (the cinematic look's bloom), unless `--no-photo-mode`.
    let features = eo_render::look::ShaderFeatures { photo_mode: crate::photo::enabled(), ..features };
    // the landmark decks' rooms and the player on them: with the decks built (`--no-landmark-access` builds none).
    let features = eo_render::look::ShaderFeatures { landmark_access: world.landmarks.as_ref().is_some_and(|l| l.access), escalators: eo_render::escalators::any(), lift_car: world.lift_cars.is_some() && eo_landmarks::features::lift_interior(), ..features };
    // the sea bed's habitats (`--underwater-habitats`, `--cove-detail`, `--black-point-intertidal`): with a seabed object in the world.
    let mut features = eo_render::look::ShaderFeatures { seabed: objects.iter().any(|o| o.kind & 255 == eo_render::scene::ObjectKind::Seabed as u32), ..features };
    // the facades track's switches (`--facade-glass`, `--far-facades`, `--facade-weather`, `--canyon-glass`; off: compiled out, the frame as before).
    features.facade_glass |= eo_render::facade::glass_from_args();
    features.far_facades |= eo_render::facade::far_from_args();
    features.facade_weather |= eo_render::facade::weather_from_args();
    features.canyon_glass |= eo_render::facade::canyon_from_args();
    features.far_relief |= eo_render::facade::far_relief_from_args(); // (`--far-relief`: no runtime gate, so only with its switch)
    features.facade_patina |= eo_render::facade::patina_from_args(); // (`--facade-patina`: no runtime gate, so only with its switch)
    features.window_depth |= eo_render::facade::window_depth_from_args(); // (`--window-depth`: no runtime gate, so only with its switch)
    features.far_city |= eo_render::facade::far_city_from_args(); // (`--far-city`: no runtime gate, so only with its switch)
    // (`--rt-gi`) only on a device with ray queries; otherwise off, the frame as before, and one line saying so.
    features.rt_gi = args.look.lighting.rt_gi && ctx.ray_query;
    features.rt_reflect = args.look.lighting.rt_reflect && ctx.ray_query;
    if (args.look.lighting.rt_gi || args.look.lighting.rt_reflect) && !ctx.ray_query {
        eprintln!("rt-gi, rt-reflect: off: {} ({:?}) offers no inline ray queries here (Metal with EXPERIMENTAL_RAY_QUERY only); the rig's ambient light and reflections as before", ctx.info.name, ctx.info.backend);
    }
    // `--street-pbr` canonical group: enables the street PBR pass and all round-2 street surface features together.
    let street_pbr_on = opt_street_switch("street-pbr", args.look.street_pbr || PLAY_STREET_DEFAULTS.load(Ordering::Relaxed));
    features.street_pbr = street_pbr_on;
    if street_pbr_on {
        features.street |= eo_render::look::STREET_WEAR
            | eo_render::look::STREET_GLARE
            | eo_render::look::STREET_AGGREGATE
            | eo_render::look::PLAZA_SETTS
            | eo_render::look::WALK_RELIEF
            | eo_render::look::MATTE_WHEEL_PATHS
            | eo_render::look::AGED_AGGREGATE;
    }
    // (`--road-wear`, `--pavement-age`) opt-in in bench/fly-through/online, on by default in interactive `--play`, high/hyper, or `--street-pbr` (`--no-*` overrides)
    let road_wear = opt_street_switch("road-wear", PLAY_ROAD_WEAR.load(Ordering::Relaxed) || street_pbr_on || crate::street_pbr());
    let pavement_age = opt_street_switch("pavement-age", PLAY_PAVEMENT_AGE.load(Ordering::Relaxed) || street_pbr_on || crate::street_pbr());
    if road_wear {
        features.street |= eo_render::look::ROAD_WEAR;
    }
    if pavement_age {
        features.street |= eo_render::look::PAVEMENT_AGE;
    }
    let streetscape_look = opt_street_switch("streetscape-look", crate::streetscape_look());
    eo_render::street::set_streetscape_look(streetscape_look);
    if streetscape_look {
        features.street |= eo_render::look::STREETSCAPE_LOOK;
    }
    // (the CC0 set A uses, eo-render cc0.rs `SET_A_*`: `--roof-bitumen`, `--stucco-wear`,
    // `--asphalt-cracks`, `--leaf-litter`, `--trail-ground`) opt-in in every mode, in no tier and
    // not in the play look, the last of `--<name>` / `--no-<name>` winning; set before the shaders,
    // the CC0 arrays and the material table are made, which read them
    eo_render::cc0::set_set_a(eo_render::cc0::set_a_from_args(&std::env::args().collect::<Vec<_>>()));
    // (`--subway-art`) the station's textured materials: its own CC0 sets loaded after set A's, each
    // recipe on its set's layer (a set not loaded leaves its material flat); set before the shaders
    // and the CC0 arrays are made, which read them
    eo_render::cc0::set_station_sets(world.station_textures.is_some());
    if let Some(t) = &world.station_textures {
        let (axis, table) = t.resolve(|set| eo_render::cc0::layer_of(set));
        eprintln!("subway: {} of {} station materials textured from the CC0 sets", table.len(), t.sets().count());
        eo_render::station::set_textures(axis, table);
    }
    // (`--garage-lights`) the garages' luminaires' glow and light
    features.garage_lights = eo_kit::garages::lights();
    // (`--npc-hero`, `--player-dna`) the hero renderer's parts (its own pipelines, the hero probe) and
    // its blocks in the shared shaders (the crowd's cull, the portrait focus): all out without them.
    let hero = if args.agents { args.npc.hero_features() } else { eo_render::people_hero::HeroPeopleFeatures::NONE };
    eo_render::people_hero::set_hero_features(hero);
    features.npc_hero = hero.any_enabled();
    features.portrait_dof = hero.portrait_dof;
    eo_render::look::set_shader_features(features);
    let mut r = Renderer::from_init_with_park_surfaces(
        ctx,
        &RendererInit {
            vertices: &world.scene.vertices,
            indices: &world.scene.indices,
            objects: &objects,
            extra_vertices: model_v + kit.vertex_capacity + street.vertex_capacity + structures.vertex_capacity, // model_v / model_i
            extra_indices: model_i + kit.index_capacity + street.index_capacity + structures.index_capacity,
            materials,
            groups: &groups,
            hlod_enter_m: set.hlod_enter_m,
            hlod_exit_m: set.hlod_exit_m,
            // the kit's bake, the shore rock, (`--supermarket`) the market's UV0 maps,
            // (`--park-aaa-assets`) park hero/CC0 UV0 maps, then the house's maps (main.rs `load_world`)
            kit_layers: set.materials.layers.len() as u32
                + u32::from(set.materials.by_name(eo_render::seabed::rock_maps::NAME).is_some())
                + world.supermarket_layer_count
                + world.park_aaa_layer_count
                + world.house_layer_count,
            kit_res: eo_assets::kit::HIGH_RES as u32,
            color_format: format,
            sample_count: args.msaa,
            multiplier: args.multiply,
            debug_ids,
            // Hand-placed house panes and the landmark decks' glazing (eo-render landmarks.rs
            // `blend_first`) can precede the streamed model arena.
            blend_first_object: world.scene.objects.iter().position(|o| o.kind & eo_render::scene::BLEND_BIT != 0)
                .map_or(models.object, |index| index as u32)
                .min(world.landmarks.as_ref().and_then(|l| l.blend_first).unwrap_or(u32::MAX)),
        },
        world.park.as_ref().and_then(|p| p.margins.as_ref()),
        park_surface.as_ref(),
    )?;
    if streetscape_look && street.vertex_capacity > 0 {
        r.bytes.vertex += r.attach_street_semantics(ctx, street);
    }
    // the house's first layer in the texture array: after the kit's bake, shore rock, market, and park AAA maps (main.rs `load_world`).
    let house_first_layer = set.materials.layers.len()
        + usize::from(set.materials.by_name(eo_render::seabed::rock_maps::NAME).is_some())
        + world.supermarket_layer_count as usize
        + world.park_aaa_layer_count as usize;
    r.look.kitchen_frame = world.house.as_ref().map(|house| house.kitchen_frame()).unwrap_or_default();
    r.look.fitted_finish = world.house.as_ref().map(|house| house.fitted_finish()).unwrap_or_default();
    r.look.oak_finish = world.house.as_ref().map(|house| house.oak_finish()).unwrap_or_default();
    r.look.table_light = world.house.as_ref().map(|house| house.table_light()).unwrap_or_default();
    r.look.dining_lamp = world.house.as_ref().and_then(|house| house.dining_lamp()).unwrap_or_default();
    if let Some(house) = world.house.as_ref().filter(|house| house.front_daylight.is_some() || house.wall_daylight_layer.is_some()) {
        r.look.front_daylight = house.front_daylight.clone();
        r.look.wall_daylight_layer = house.wall_daylight_layer.map(|i| (house_first_layer + i) as u32);
        r.look.enclosure_frame = house.parcel_to_world().inverse();
    }
    if let Some(house) = world.house.as_ref() {
        if let Some(lamp) = house.porch_light(house_first_layer) {
            r.look.porch_light = lamp;
            r.look.enclosure_frame = house.parcel_to_world().inverse();
        }
        if let Some(optics) = &house.window_optics {
            let previous_bytes = r.look.bytes;
            r.look.install_window_optics(optics, args.house_window_optics && args.house_glazing)?;
            r.bytes.textures = r.bytes.textures - previous_bytes + r.look.bytes;
            r.look.enclosure_frame = house.parcel_to_world().inverse();
        }
    }
    if let Some(camera) = world.house.as_ref().and_then(|h| h.site_camera()) {
        r.look.sky.set_exterior_camera(camera);
    }
    if let Some(zone) = world.station_zone {
        r.look.sky.set_station(zone); // (`--subway-art`) the station's camera under the street
    }
    if let Some(meter) = world.house.as_ref().and_then(|h| h.interior_meter()) {
        r.look.enclosure_frame = meter.world_to_local();
        r.look.sky.set_interior_meter(meter);
    }
    r.kit_radii = eo_render::kit::DEFAULT_KIT_RADII;
    r.set_occlusion(args.perf.occlusion); // occlusion
    r.photo_mode.options.dof = crate::photo::dof_enabled(); // photo mode's depth of field (`--no-dof`)
    // the far layer's GPU side and every group's cell.
    let mut far_layer = false;
    if let Some(h) = &world.hlod {
        if r.attach_hlod(ctx, &eo_render::hlod::HlodOptions::from_env()) > 0 {
            far_layer = true;
            r.write_hlod_map(&ctx.queue, &h.group_cell);
            let b = r.hlod.get().map(|g| g.bytes).unwrap_or_default();
            r.bytes.vertex += b[0];
            r.bytes.index += b[1];
            r.bytes.textures += b[2];
            r.bytes.draws += b[3];
            eprintln!("far layer: attached, drawn on the {:?} path", eo_render::hlod::draw_path());
        }
    }
    r.set_view_detail(args.perf.view_detail); // the best-quality layer by view (`--no-view-detail`)
    eo_render::hitch::set_worker_priority_lowered(args.perf.thread_priority); // workers started after this
    // the clock and the shadow quality.
    r.look.set_time_of_day(args.time_of_day);
    if let Some(sm) = &world.supermarket {
        // (`--supermarket`) its practicals in the light gather (with or without `--shop-light`, whose
        // windows' lights join them once placed), and (`--interior-pbr`) its enclosure and traced interior.
        r.look.sky.set_shop_lights(&ctx.queue, &supermarket_shop_lights(sm));
        let l = &sm.layout;
        r.look.interior_enclosure = eo_render::look::InteriorEnclosure::from_basis([l.origin.x, l.origin.y], [l.across.x, l.across.y], [l.back.x, l.back.y], l.floor_y, l.ceiling_y);
        if args.look.interior_pbr {
            let (rt_box, rt_lights) = supermarket_rt_interior(sm, &supermarket_shop_lights(sm));
            r.set_rt_interior(Some(rt_box), &rt_lights);
        }
    }
    r.look.set_options(&ctx.device, args.look);
    // surface weathering (`--grime`): its street decals (kerb paint, building-line dirt) placed from the first tile on.
    eo_render::cc0_decals::set_weathering(args.look.grime > 0);
    // (`--road-wear`, `--pavement-age`) the lanes' wear and the pavement's age, placed from the first tile on.
    eo_render::cc0_decals::set_road_wear(road_wear);
    eo_render::cc0_decals::set_pavement_age(pavement_age);
    // street life (`--street-life`): its level, and the land-use survey its decals place by (read beside the load).
    crate::street_life::start(args.look.street_life, world.city.clone(), world.paths.repo_root.clone(), world.structures.clone());
    // the street's scanned sets (written once, before the first frame).
    if let Some((maps, _)) = &world.street_maps {
        r.bytes.textures += r.upload_street_maps(ctx, maps);
    }
    // the switches, the Blender buildings' weathering records, the detail sheet.
    r.set_facade_flags(args.look.facade);
    {
        let mut recs = vec![[[0f32; 4]; 13]; set.groups.len()];
        for b in &set.buildings {
            if let Some(slot) = recs.get_mut(b.group as usize) {
                *slot = b.weather;
            }
        }
        r.facade.write_weather(&ctx.queue, &recs);
    }
    if let Some(d) = &world.facade_detail {
        r.bytes.textures += r.upload_facade_detail(ctx, d);
    }
    // the CC0 sets' arrays, tables and decal buffers, when the downloads are there (else the renderer's own materials).
    r.cc0.set_options(args.look.cc0);
    if args.look.cc0 != 0 {
        let t = std::time::Instant::now();
        match crate::cc0_runtime::availability(ctx) {
            Ok(()) => {
                let checked = t.elapsed().as_secs_f64() * 1e3;
                let b = r.attach_cc0(ctx);
                r.bytes.textures += b;
                eprintln!("cc0: downloads present at {} ({checked:.0} ms to check), {:.1} MB of arrays, tables and decal buffers allocated in {:.0} ms", eo_assets::cc0::root().unwrap_or_default().display(), b as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3 - checked);
            }
            Err(e) => crate::cc0_runtime::say_unavailable(&e),
        }
    }
    // (`--park-aaa-assets`) True-4K CC0 photogrammetry PBR arrays for Golden Gate Park bridges,
    // rockery, stone walls, timber, concrete, paving, and woodland ground (`@binding(38..40)`).
    if features.park_aaa && ctx.bc {
        let t = std::time::Instant::now();
        match eo_assets::park_textures_4k::root() {
            Some(root) => {
                // `load_all_cached` calls `park_textures_4k::cache_root` internally, so pass
                // the top-level native cache dir directly (never pre-append `park-textures-4k/`).
                let cache = cache_dir(args);
                match eo_assets::park_textures_4k::load_all_cached(&root, cache.as_deref()) {
                    Ok(sets) => {
                        let cached = sets.iter().filter(|s| s.from_cache).count();
                        let layers: Vec<eo_render::park_pbr4k::ParkPbr4kLayer> =
                            sets.into_iter().map(Into::into).collect();
                        match r.attach_park_pbr4k(ctx, &layers) {
                            Ok(bytes) if bytes > 0 => {
                                eprintln!(
                                    "park-4k: uploaded {} layers ({cached} cached, {:.1} MB BC7/BC5) in {:.0} ms",
                                    layers.len(),
                                    bytes as f64 / 1e6,
                                    t.elapsed().as_secs_f64() * 1e3
                                );
                            }
                            Ok(_) => {}
                            Err(e) => eprintln!("park-4k: GPU upload failed ({e:#}); falling back to Phase 6 shaders"),
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "park-4k: 4K textures unavailable at {} ({e:#}); falling back to Phase 6 shaders",
                            root.display()
                        );
                    }
                }
            }
            None => {
                eprintln!(
                    "park-4k: 4K textures unavailable ({}); falling back to Phase 6 shaders",
                    eo_assets::park_textures_4k::EXTERNAL_SET.looked_in()
                );
            }
        }
    }
    if let Some(l) = &world.landmarks {
        // the wire members round and depth-true with the landmark decks (`--no-landmark-access`: as before).
        eo_render::landmarks::ROUND_WIRES.store(args.landmark_access, std::sync::atomic::Ordering::Relaxed);
        r.bytes.vertex += r.attach_landmark_wires(ctx, &l.wire_vertices, &l.wire_indices); // the wire members
    }
    // the sea over the terrain grid's extent (where the flat sea quad was).
    if let Some(data) = world.water.as_deref().filter(|_| args.look.water) {
        let g = &world.elevation;
        let extent = [g.meta.origin_x as f32, g.meta.origin_z as f32, g.max_x() as f32, g.max_z() as f32];
        r.attach_water(ctx, &eo_render::water::WaterInit { data, extent });
        if let Some(sampler) = world.marine_floor.clone() {
            let habitat = eo_render::ocean_life::OceanLife::new(ctx, &r.look, r.sample_count, &world.paths.repo_root, sampler, world.pier_piles.as_deref())?;
            if args.look.habitat_env & eo_render::ocean_life::ENV_PIER_PILES != 0 {
                eprintln!("pier piles: {} piles under {} decks in the Ferry Building corridor", habitat.pile_count(), world.pier_piles.as_ref().map_or(0, |p| p.decks.len()));
            }
            r.bytes.textures += habitat.texture_bytes();
            let _ = r.ocean_life.set(habitat);
        }
        if let Some(w) = r.water.get() {
            r.bytes.textures += w.bytes;
        }
        // the surf strip along the mapped beaches (eo-water surf_strip, eo-render surf.rs); drawn unless `EO_SURF=0`
        if eo_render::surf::enabled() {
            let beaches = eo_water::load_beaches(&world.paths.repo_root).unwrap_or_default();
            let strips = eo_water::surf_strip::build_strips(&data.field, &beaches);
            r.bytes.vertex += r.attach_surf(ctx, &strips);
        }
    }
    r.bytes.textures += crate::farshore::attach(ctx, &r, world); // the far terrain
    r.bytes.vertex += crate::structures::attach(ctx, &r, world, structures_placement, structures); // the grade-separated roads' static levels (built during the load; nothing without them)
    // the ambient volume (`--ambient-volume`): the sky's visibility baked round the camera and over the city (lighting).
    if args.look.lighting.ambient_volume > 0 {
        let lift = eo_assets::placement::PlacementConstants::load()?.construction_lift_m;
        let inputs = eo_render::ambient::AmbientInputs::city(world.city.clone(), lift, std::sync::Arc::new(world.elevation.clone()), world.structures.clone(), cache_dir(args), AMBIENT_THREADS);
        r.bytes.textures += r.ambient.attach(ctx, &r.look, inputs, [0.0, 0.0]);
    }
    // citywide 2.5D skyline heightfield + horizon sky-vis / bent normal (`--skyline-field` / `--unified-reflect`, group 1 binding 24).
    if (args.look.aaa_buildings & eo_render::look::AAA_SKYLINE_FIELD) != 0 || args.look.unified_reflect {
        let t_sf = std::time::Instant::now();
        let baked = eo_render::skyline_field::load_or_bake(&world.city, &world.elevation, &[], cache_dir(args).as_deref(), AMBIENT_THREADS);
        let b = r.attach_skyline_field(ctx, &baked);
        r.bytes.textures += b;
        eprintln!(
            "skyline field: {}x{} ({} mips, {:.1} MB, {:.0} ms)",
            baked.bounds.size,
            baked.bounds.size,
            baked.mips.len(),
            b as f64 / 1e6,
            t_sf.elapsed().as_secs_f64() * 1e3
        );
    }
    // the far sun shadow maps (`--far-shadows`): a ring (two at level 2) past the cascades (lighting).
    if args.look.lighting.far_shadows > 0 {
        let b = r.attach_far_shadows(ctx, args.look.lighting.far_shadows);
        r.bytes.textures += b;
        eprintln!("far shadows: {} ring(s) of {} px, {:.1} MB of maps, lists and uniforms", r.far_shadow.rings(), eo_render::far_shadow::FAR_MAP_SIZE, b as f64 / 1e6);
    }
    // the probe grid (`--probe-grid`): reflection probes on the streets round the camera, in the single probe's place (lighting).
    if args.look.lighting.probe_grid > 0 {
        match &world.street {
            Some(s) => {
                let t = std::time::Instant::now();
                let anchors = eo_render::probe_grid::Anchors::from_streets(&s.world);
                let n = anchors.len();
                let b = r.attach_probe_grid(ctx, args.look.lighting.probe_grid, anchors);
                r.bytes.textures += b;
                let lv = r.probe_grid.level();
                eprintln!(
                    "probe grid: {} probes of {} px in {} slots from {n} street anchors ({:.0} ms), {:.1} MB of cubes, face target and table",
                    lv.map(|l| l.probes).unwrap_or(0),
                    lv.map(|l| l.face).unwrap_or(0),
                    lv.map(|l| l.slots).unwrap_or(0),
                    t.elapsed().as_secs_f64() * 1e3,
                    b as f64 / 1e6
                );
            }
            None => eprintln!("probe grid: no streets to anchor it on; the single probe stays"),
        }
    }
    // the street lamps the city is lit by at night. Until the props slice
    // delivers its per-lamp records, the JS fallback placement (eo-sky lights)
    // on the street contract's segments, standing on the drawn surface.
    if let Some(s) = &world.street {
        let t = std::time::Instant::now();
        let segs: Vec<eo_sky::lights::SegmentIn> = s
            .world
            .city
            .segments
            .iter()
            .map(|g| eo_sky::lights::SegmentIn {
                highway: g.highway.as_str(),
                width: g.width,
                sidewalk_left: g.sidewalk_left.or(g.sidewalk_w).unwrap_or(0.0),
                sidewalk_right: g.sidewalk_right.or(g.sidewalk_w).unwrap_or(0.0),
                points: &g.points,
            })
            .collect();
        // The walk level from the elevation grid and the road surface lift (the
        // drawn surface's own query is ~6 ms a lamp; a head 5-9 m up does not
        // need the kerb's 0.15 m).
        let lift = world.city.meta.street_design.as_ref().and_then(|d| d.road_surface_lift).unwrap_or(0.0);
        let mut lamps = eo_sky::lights::place_street_lamps(&segs, |x, z| world.elevation.ground(x, z) + lift); // mut
        // the landmarks' lights in the same gather, first so the cap
        // keeps them (none: the JS bridges and pier carry no lights).
        if let Some(l) = &world.landmarks {
            lamps.splice(0..0, eo_render::landmarks::sky_lamps(&l.lights));
        }
        let n = r.look.sky.set_lamps(&ctx.queue, &lamps);
        // (`--look cinematic`, stage L2) the street lamp palette (eo-sky
        // `cine_lamps`): each lamp street's colour and axis on a grid from the
        // elevation grid's corner, for the gather (near lamps) and here for the
        // far lamps; made only with the look compiled in.
        let mut far_lamps = None;
        if eo_render::look::shader_features().cinematic {
            let g = &world.elevation;
            let corner = [g.meta.origin_x, g.meta.origin_z];
            let span = (g.max_x() - corner[0]).max(g.max_z() - corner[1]);
            let cell = PALETTE_CELL_M.max((span / eo_render::sky::PALETTE_CELLS_MAX as f64).ceil());
            let cols = (((g.max_x() - corner[0]) / cell).ceil() as usize).min(eo_render::sky::PALETTE_CELLS_MAX);
            let rows = (((g.max_z() - corner[1]) / cell).ceil() as usize).min(eo_render::sky::PALETTE_CELLS_MAX);
            let streets: Vec<eo_sky::cine_lamps::StreetIn> = s
                .world
                .city
                .segments
                .iter()
                .map(|g| eo_sky::cine_lamps::StreetIn { name: if g.street_name.is_empty() { g.id.as_str() } else { g.street_name.as_str() }, highway: g.highway.as_str(), width: g.width, points: &g.points })
                .collect();
            let grid = eo_sky::cine_lamps::PaletteGrid::build(corner, cell, cols, rows, &streets);
            r.look.sky.set_lamp_palette(&ctx.queue, &grid);
            if r.look.sky.options().cinematic {
                far_lamps = Some(eo_sky::cine_lamps::recolour(&lamps, &grid));
            }
        }
        if world.hlod.is_some() {
            r.bytes.draws += r.attach_far_lights(ctx, far_lamps.as_deref().unwrap_or(&lamps)); // stage 3, the same lamps far away
        }
        // By the water: the cells whose centre is within WATERSIDE_M of the
        // shore (eo-water's shore field, + over water); a lamp in one, the
        // fallback's or the props slice's, is drawn in the sea too.
        const WATERSIDE_M: f64 = 40.0;
        const CELL_M: f64 = 32.0;
        if let Some(w) = world.water.as_deref() {
            let g = &world.elevation;
            let corner = [g.meta.origin_x, g.meta.origin_z];
            // the cell grows when the grid is wider than 512 cells of
            // 32 m (the ground plan x1.25 made it so, and the east of the grid,
            // the Embarcadero, was cut off: its lamps drew no column in the bay)
            let span = (g.max_x() - corner[0]).max(g.max_z() - corner[1]);
            let cell_m = CELL_M.max((span / eo_render::sky::WATER_CELLS_MAX as f64).ceil());
            let cols = (((g.max_x() - corner[0]) / cell_m).ceil() as usize).min(eo_render::sky::WATER_CELLS_MAX);
            let rows = (((g.max_z() - corner[1]) / cell_m).ceil() as usize).min(eo_render::sky::WATER_CELLS_MAX);
            let cells: Vec<bool> = (0..rows * cols)
                .map(|i| {
                    let (c, r) = ((i % cols) as f64 + 0.5, (i / cols) as f64 + 0.5);
                    w.field.signed_at(corner[0] + c * cell_m, corner[1] + r * cell_m) > -WATERSIDE_M
                })
                .collect();
            r.look.sky.set_waterside(&ctx.queue, corner, cell_m, cols, rows, &cells);
        }
        eprintln!(
            "sky: {n} street lamps placed (JS fallback placement, standing down where the props slice's lamps are resident; {} cells by the water) in {:.0} ms",
            r.look.sky.waterside_count(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    // stage 4, the distant trees' pipeline and buffer; the list (gathered on
    // the load's own thread) is written in by `ModelRuntime::pump` when it is ready.
    let park_crowns = world.park.as_ref().filter(|p| args.park_crown_views && p.has_survey()).map_or(0, |p| p.survey_trees().count() as u32);
    if (world.hlod.is_some() || args.cove_detail || park_crowns > 0) && world.hlod_trees.is_some() {
        r.bytes.draws += r.attach_far_trees_for_park(ctx, park_crowns);
    }
    Ok((r, Bases { models, kit, street, model_arena, kit_near, far_layer, structures, structures_placement })) // + model_arena, kit_near, far_layer, structures
}

#[derive(Clone, Debug, Default)]
pub struct StreamStats {
    pub resident: usize,
    pub from_cache: usize,
    pub cooked: usize,
    pub failed: Vec<(String, String)>,
    pub triangles_resident: u64,
    pub bytes_uploaded: u64,
    /// Sum of per-model load time on the worker threads.
    pub worker_ms: f64,
    pub kit_bake_ms: Option<f64>,
    /// Process start -> kit maps on the GPU / every model resident.
    pub kit_ready_at_ms: Option<f64>,
    pub all_resident_at_ms: Option<f64>,
    /// Longest single `pump` call (CPU on the render thread).
    pub max_pump_ms: f64,
    /// Most bytes written in one `pump` (all streamed content).
    pub max_pump_bytes: u64,
}

/// What one `pump` did (per frame).
#[derive(Clone, Copy, Debug, Default)]
pub struct PumpFrame {
    pub bytes: u64,
}

/// where one Blender building's full model stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelState {
    Absent,
    /// Asked of the streamer (pending or loading on a worker).
    Requested,
    /// Its upload job is queued.
    Queued,
    Resident,
    /// Refused or failed to load (its footprint stays; never asked again).
    Failed,
}

/// a full model is requested while its bounds are within
/// `MODEL_LOAD_M` of the camera and it is in the widened view (or was, within
/// the hold), and dropped past `MODEL_DROP_M` or once out of view past the hold.
/// The GPU's HLOD rule (320 m in, 380 m out, to the bounds) still decides
/// which level draws; a model not resident draws its footprint.
pub const MODEL_LOAD_M: f32 = 360.0;
pub const MODEL_DROP_M: f32 = 420.0;

/// An authored landmark record kept resident, and drawn as its full model,
/// out to `reach_m` from its bounds instead of `MODEL_LOAD_M`.
pub struct FarModel {
    /// The Blender building's id (its `public/assets/buildings/<id>` folder).
    pub id: &'static str,
    pub reach_m: f32,
    pub why: &'static str,
}

/// The records kept resident far out (`--no-landmark-far-models`: none).
pub const FAR_MODELS: &[FarModel] = &[FarModel {
    id: "sf-building-ds856",
    reach_m: 3000.0,
    why: "Fort Point (DataSF footprint ds856, build_fort.py, about 10k triangles): it stands under the bridge's south arch and is in frame from the Fort Point shore (about 0.8 km), Crissy Field and the bluff east of the anchorage (1-2.5 km); past 360 m it was its white footprint box",
}];

/// Metres added to record `id`'s distance budget: the LOD pass and the
/// model gate both measure to its bounds less this (0 for every other record).
pub fn far_model_extra(id: &str, on: bool) -> f32 {
    if !on {
        return 0.0;
    }
    FAR_MODELS.iter().find(|f| f.id == id).map(|f| (f.reach_m - MODEL_LOAD_M).max(0.0)).unwrap_or(0.0)
}
/// every model whose bounds are within this of the camera is
/// wanted in every direction (no view test): a Blender building has no middle
/// level, so turning toward one this close must never show its footprint box.
pub const MODEL_RING_M: f32 = 150.0;
/// Resident models evicted per frame at most.
const MODEL_EVICTIONS_PER_FRAME: usize = 4;

/// per-model state and what it costs, with the view gate on or off.
#[derive(Clone, Debug, Default)]
pub struct ModelResidency {
    pub resident: usize,
    pub resident_vertex_bytes: u64,
    pub resident_index_bytes: u64,
    pub peak_bytes: u64,
    pub uploaded: usize,
    pub evicted: usize,
    pub cancelled: usize,
    pub dropped_unneeded: usize,
    pub out_of_view: usize,
    /// Vertices and indices resident, and the most at once.
    pub vertices: u64,
    pub indices: u64,
    pub peak_vertices: u64,
    pub peak_indices: u64,
    /// Models that arrived while the model arena was full (dropped; asked again once it frees).
    pub arena_full: usize,
}

pub struct ModelRuntime {
    /// every Blender building's model state (both modes), and
    /// whether the view gates them (else all load at start, as before).
    pub model_state: Vec<ModelState>,
    pub model_gated: bool,
    pub residency: ModelResidency,
    model_hold: eo_render::view_detail::ViewHold<usize>,
    model_radius: f32,
    /// with the model arena (view detail on), its vertex and index
    /// allocators, each model's ranges in it, and whether it filled (no new
    /// model is asked for until one is evicted).
    model_alloc: Option<(eo_render::kit::RangeAlloc, eo_render::kit::RangeAlloc)>,
    model_ranges: Vec<Option<(u32, u32)>>,
    model_wait_free: bool,
    /// resident models the last gate found no longer wanted (evicted
    /// MODEL_EVICTIONS_PER_FRAME a frame): what an earlier camera left behind.
    stale_models: usize,
    streamer: Option<Streamer>,
    kit_rx: Option<std::sync::mpsc::Receiver<Result<(eo_render::KitUpload, f64), String>>>,
    /// (`--shop-light`) the shop windows' lights, placed from the kit planner's
    /// shop bays on a thread of their own once the kit city is there (handed
    /// to the sky on arrival; None without the option or once handed over),
    /// and (stage N2) the shops' fronts table for the rooms (empty: none).
    shop_rx: Option<std::sync::mpsc::Receiver<(Vec<eo_render::shop_lights::GpuShopLight>, Vec<[u32; 4]>)>>,
    /// (`--garage-lights`) the garages' luminaires, planned on a thread of their own once the kit
    /// city is there (None without the switch or once handed over), and the lists the sky holds:
    /// the shops' (the market's practicals first) and the garages', handed over together.
    garage_rx: Option<std::sync::mpsc::Receiver<Vec<eo_render::shop_lights::GpuShopLight>>>,
    shop_list: Option<Vec<eo_render::shop_lights::GpuShopLight>>,
    garage_list: Vec<eo_render::shop_lights::GpuShopLight>,
    kit_ready: bool,
    kit_queued: bool,
    pub uploads: UploadQueue,
    pub kit: Option<KitRuntime>,
    pub street: Option<eo_render::street::StreetRuntime>,
    /// the grade-separated roads' near packs (`--structures`).
    pub structures: Option<eo_render::structures::StructuresRuntime>,
    /// the far layer's streamer (cells and districts).
    pub hlod: Option<eo_render::hlod::HlodRuntime>,
    /// the renderer has the far layer's GPU side (it needs multi-draw-indirect-count):
    /// without it nothing of the far layer is drawn or streamed, and a settle does not wait for it.
    hlod_drawn: bool,
    /// the distant trees' list is still to arrive or to be written (0 none, 1 waiting, 2 writing).
    hlod_trees: u8,
    bases: Bases,
    pub stats: StreamStats,
    started: Instant,
    models_in_queue: usize,
    /// the CC0 sets being cooked (or read from the cache) and uploaded.
    pub cc0: Option<crate::cc0_runtime::Cc0Runtime>,
    /// the kit map layers' mean colours (what the CC0 scans are scaled to).
    kit_means: Option<Vec<[f32; 3]>>,
    cc0_cache: Option<std::path::PathBuf>,
}

const TAG_TEXTURES: u64 = 1 << 60;
const TAG_MODEL: u64 = 1 << 61;
/// (`--shop-light`) The shop windows' lights are placed on this many worker
/// threads (the kit planner again for every retail ground floor, each on its
/// street-front floor: 16 s on 4 walking the city by place, eo-render
/// `shop_lights::by_place`; 220 s in index order).
const SHOP_LIGHT_THREADS: usize = 4;

/// The planner's city as the load hands it on (`World::kit_city_rx`).
pub type KitCityRx = std::sync::mpsc::Receiver<Result<(std::sync::Arc<eo_kit::city::KitCity>, String), String>>;
/// (`--shop-light`) The shop windows' lights and (stage N2) the rooms' fronts table.
pub type ShopLights = (Vec<eo_render::shop_lights::GpuShopLight>, Vec<[u32; 4]>);

/// (`--shop-light`, `--neon-lights`) Place the shop windows' & neon signs' lights at `(level, neon)`
/// on a thread of their own as soon as the planner's city arrives on `city`, which is handed
/// on unchanged (the first receiver); the lights arrive on the second. The
/// load starts it the moment the city is spawned (main.rs `load_world`), so
/// the placement runs beside the rest of the load, not after the renderer.
pub fn spawn_shop_lights(city: KitCityRx, set: std::sync::Arc<eo_render::kit::KitSet>, level: u8, neon: bool) -> (KitCityRx, std::sync::mpsc::Receiver<ShopLights>) {
    let (city_tx, city_out) = std::sync::mpsc::channel();
    let (tx, out) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        eo_render::hitch::worker_started();
        let Ok(r) = city.recv() else { return };
        let kc = r.as_ref().ok().map(|(kc, _)| kc.clone());
        let _ = city_tx.send(r);
        let Some(kc) = kc else { return };
        let (lights, fronts, st) = eo_render::shop_lights::build_with_fronts_and_neon(&kc, &set, level, neon, SHOP_LIGHT_THREADS);
        eprintln!(
            "shop lights: level {level} (neon={neon}), {} lights ({} neon signs) in {} shop windows of {} shops in {} buildings ({} with a retail ground planned) in {:.0} ms; by kind {:?}; vacant {} ({} boarded, {} with a work light)",
            st.lights, st.neon_lights, st.bays, st.shops, st.with_bays, st.planned, st.ms, st.by_kind, st.vacant, st.boarded, st.work_lit
        );
        let table = eo_render::shop_lights::fronts_table(&fronts);
        let _ = tx.send((lights, table));
    });
    (city_out, out)
}

impl ModelRuntime {
    pub fn start(world: &mut World, args: &Args, bases: Bases, camera: Vec3, process_start: Instant) -> Self {
        let gated = args.perf.view_detail.enabled;
        let streamer = (!world.authored.buildings.is_empty()).then(|| {
            Streamer::start_with(
                world.authored.clone(),
                world.paths.repo_root.clone(),
                cache_dir(args),
                bases.models,
                camera,
                args.stream_radius,
                args.stream_threads,
                gated,
            )
        });
        // the planner's city goes to the kit's streamer and the far layer's
        // (only when the renderer attached the far layer's GPU side).
        // (and, `--shop-light`, to the shop windows' lights' placement)
        let want_hlod = world.hlod.is_some() && bases.far_layer;
        // (`--shop-light`, `--neon-lights`) placed during the load (`World::shop_lights`) when `(level, neon)` matches this run's, else from here.
        let shop_key = (args.look.sky.shop_light, args.look.sky.neon_lights);
        let early_shops = world.shop_lights.take().filter(|(k, _)| *k == shop_key).map(|(_, rx)| rx);
        let want_shops = early_shops.is_none() && (shop_key.0 > 0 || shop_key.1) && world.kit.is_some();
        // (`--garage-lights`) the garages' luminaires, planned from the kit city
        let want_garages = eo_kit::garages::lights() && world.kit.is_some();
        let (kit_city_rx, hlod_city_rx, shop_city_rx, garage_city_rx) = match world.kit_city_rx.take() {
            Some(rx) if want_hlod || want_shops || want_garages => {
                let (a, ar) = std::sync::mpsc::channel();
                let (b, br) = std::sync::mpsc::channel();
                let (c, cr) = std::sync::mpsc::channel();
                let (g, gr) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    if let Ok(v) = rx.recv() {
                        let _ = a.send(v.clone());
                        if want_shops {
                            let _ = c.send(v.clone());
                        }
                        if want_garages {
                            let _ = g.send(v.clone());
                        }
                        if want_hlod {
                            let _ = b.send(v);
                        }
                    }
                });
                (Some(ar), want_hlod.then_some(br), want_shops.then_some(cr), want_garages.then_some(gr))
            }
            rx => (rx, None, None, None),
        };
        let garage_rx = garage_city_rx.zip(world.kit.clone()).map(|(rx, set)| {
            let (tx, out) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                eo_render::hitch::worker_started();
                let Ok(Ok((kc, _))) = rx.recv() else { return };
                let t = std::time::Instant::now();
                let lights = eo_render::garage_lights::shop_entries(&kc, &set);
                eprintln!("garage lights: {} luminaires in {:.1} s", lights.len(), t.elapsed().as_secs_f64());
                let _ = tx.send(lights);
            });
            out
        });
        let shop_rx = early_shops.or_else(|| shop_city_rx.zip(world.kit.clone()).map(|(rx, set)| spawn_shop_lights(rx, set, shop_key.0, shop_key.1).1));
        let hlod = match (&world.hlod, &world.kit, hlod_city_rx) {
            (Some(set), Some(kit), Some(rx)) => {
                let opts = eo_render::hlod::HlodOptions::from_env();
                opts.on.then(|| {
                    eo_render::hlod::HlodRuntime::start(
                        eo_render::hlod::HlodInputs {
                            set: set.clone(),
                            kit: kit.clone(),
                            authored: world.authored.clone(),
                            city: world.city.clone(),
                            repo_root: world.paths.repo_root.clone(),
                            cache_dir: cache_dir(args).map(|dir| if args.beaver_house { dir.join("beaver-house") } else { dir }),
                        },
                        rx,
                        opts,
                        camera,
                        process_start,
                    )
                })
            }
            _ => None,
        };
        let mut kit = match (&world.kit, kit_city_rx) {
            (Some(set), Some(rx)) => Some(KitRuntime::start(
                set.clone(),
                rx,
                cache_dir(args),
                bases.kit,
                args.kit_radii,
                args.kit_threads,
                camera,
                args.kit_split_materials,
                process_start,
            )),
            _ => None,
        };
        // the near packs' own part of the kit arena.
        if let (Some(k), Some(n)) = (kit.as_mut(), bases.kit_near) {
            k.split_near(n.0, n.1, n.2);
        }
        let street = world.street.as_ref().map(|s| eo_render::street::StreetRuntime::start(s.clone(), bases.street, Default::default(), 2, camera));
        // the grade-separated roads' arena (reserved only for a non-empty `--structures` world): the static levels, then the near packs.
        let sa = bases.structures;
        let structures = crate::structures::drawn(world).filter(|_| !sa.is_empty()).map(|p| {
            let near = p.near_arena(sa);
            eprintln!(
                "structures: arena of {} vertices, {} indices, {} objects reserved after the street's (vertex base {}, object base {}); near packs {} / {} / {} of it",
                sa.vertex_capacity, sa.index_capacity, sa.object_capacity, sa.vertex_base, sa.object_base, near.vertex_capacity, near.index_capacity, near.object_capacity
            );
            eo_render::structures::StructuresRuntime::start(p.set.clone(), bases.structures_placement, near, crate::structures::NEAR_THREADS, camera)
        });
        let model_gated = gated && streamer.is_some();
        Self {
            model_state: vec![ModelState::Absent; world.authored.buildings.len()],
            model_gated,
            residency: Default::default(),
            model_hold: Default::default(),
            model_radius: args.stream_radius,
            model_alloc: bases.model_arena.filter(|_| model_gated).map(|(v, i)| (eo_render::kit::RangeAlloc::new(v), eo_render::kit::RangeAlloc::new(i))),
            model_ranges: vec![None; world.authored.buildings.len()],
            model_wait_free: false,
            stale_models: 0,
            streamer,
            street,
            structures,
            hlod_trees: if world.hlod_trees.is_some() && (hlod.is_some() || args.cove_detail || (args.park_crown_views && world.park.as_ref().is_some_and(|p| p.has_survey()))) { 1 } else { 0 }, // hlod
            hlod, // hlod
            hlod_drawn: true, // until a pump sees the renderer
            kit_rx: world.kit_rx.take(),
            shop_rx,
            garage_rx,
            shop_list: None,
            garage_list: vec![],
            kit_ready: false,
            kit_queued: false,
            // The kit's group and eviction writes (bounded per frame) come out of the same budget.
            uploads: UploadQueue::new(args.upload_budget.saturating_sub(eo_render::kit::KIT_FRAME_RESERVE_BYTES)).with_ring(args.perf.upload_ring), // the staging ring switch
            kit,
            bases,
            stats: StreamStats::default(),
            started: process_start,
            models_in_queue: 0,
            cc0: None,
            kit_means: None,
            cc0_cache: cache_dir(args),
        }
    }

    pub fn set_camera(&self, eye: Vec3) {
        if let Some(s) = &self.streamer {
            s.set_camera(eye);
        }
    }

    /// One frame of streaming: queue what arrived (kit maps first; models and
    /// kit packs only once the maps are on the GPU, so nothing draws
    /// untextured), then write at most the budget.
    pub fn pump(&mut self, ctx: &GpuContext, renderer: &Renderer, world: &World, cam: Vec3) -> Result<PumpFrame> {
        let t = Instant::now();
        // (`--shop-light`) the shop windows' lights, once placed: to the sky's light gather.
        let mut lights_changed = false;
        if let Some(rx) = &self.shop_rx {
            if let Ok((mut lights, fronts)) = rx.try_recv() {
                if let Some(sm) = &world.supermarket {
                    lights.splice(0..0, supermarket_shop_lights(sm)); // (`--supermarket`) its practicals first
                }
                self.shop_list = Some(lights);
                lights_changed = true;
                renderer.look.set_shop_fronts(eo_render::shop_lights::fronts_buffer(&ctx.device, &ctx.queue, &fronts).as_ref()); // (stage N2) the shops' rooms
                self.shop_rx = None;
            }
        }
        // (`--garage-lights`) the garages' luminaires, once planned: after the shops' in the same list
        if let Some(rx) = &self.garage_rx {
            if let Ok(lights) = rx.try_recv() {
                self.garage_list = lights;
                lights_changed = true;
                self.garage_rx = None;
            }
        }
        if lights_changed {
            let mut all = match &self.shop_list {
                Some(l) => l.clone(),
                None => world.supermarket.as_ref().map(|sm| supermarket_shop_lights(sm)).unwrap_or_default(),
            };
            all.extend_from_slice(&self.garage_list);
            renderer.look.sky.set_shop_lights(&ctx.queue, &all);
        }
        if let Some(k) = &mut self.kit {
            k.begin_frame();
        }
        if let Some(s) = &mut self.street {
            s.begin_frame();
        }
        if let Some(s) = &mut self.structures {
            s.begin_frame();
        }
        if !self.kit_queued {
            match &self.kit_rx {
                None => {
                    self.kit_queued = true;
                    self.kit_ready = true;
                }
                Some(rx) => {
                    if let Ok(r) = rx.try_recv() {
                        let (maps, ms) = r.map_err(|e| anyhow::anyhow!("kit bake: {e}"))?;
                        self.stats.kit_bake_ms = Some(ms);
                        self.kit_means = Some(crate::cc0_runtime::kit_means(&maps)); // cc0
                        if let Some(h) = &mut self.hlod {
                            h.set_layer_means(eo_render::hlod_bake::layer_means(&maps)); // the far layer's material colours
                        }
                        if let Some(r) = renderer.rt_scene() {
                            // (`--rt-gi`) the traced hits' kit albedo: each layer's mean.
                            r.set_layer_means(0, &eo_render::hlod_bake::layer_means(&maps).iter().map(|m| [m[0], m[1], m[2], 1.0]).collect::<Vec<_>>());
                        }
                        let mut bulk = vec![];
                        for (layer, chain) in maps.layers.into_iter().enumerate() {
                            for (map, mips) in chain.into_iter().enumerate() {
                                for (mip, data) in mips.into_iter().enumerate() {
                                    bulk.push(Write { target: Target::Texture { map: map as u8, layer: layer as u32, mip: mip as u32 }, offset: 0, data: Data::Bytes(data) });
                                }
                            }
                        }
                        self.uploads.push(Job::new(TAG_TEXTURES, bulk, vec![]));
                        self.kit_queued = true;
                    }
                }
            }
        }
        let mut gate_bytes = 0;
        if self.kit_ready {
            let model_span = hitch::span(hitch::Phase::ModelPoll); // hitch
            if self.model_gated {
                gate_bytes = self.gate_models(ctx, renderer, world, cam);
            }
            if let Some(s) = &mut self.streamer {
                // Take models off the channel only as fast as the queue drains.
                if self.models_in_queue < 4 {
                    for mut up in s.poll_bytes(4 - self.models_in_queue, usize::MAX) {
                        // a model no longer wanted when it arrives is dropped.
                        if self.model_gated && self.model_state[up.building] != ModelState::Requested {
                            self.residency.dropped_unneeded += 1;
                            self.stats.worker_ms += up.load_ms;
                            eo_render::upload::bury(Box::new(up));
                            continue;
                        }
                        let b = &world.authored.buildings[up.building];
                        // with the model arena, ranges of it (else the model's own slot).
                        let (av, ai) = match self.model_alloc.as_mut() {
                            Some((va, ia)) => {
                                let got = va.alloc(b.slot.vertex_count).and_then(|v| match ia.alloc(b.slot.index_count) {
                                    Some(i) => Some((v, i)),
                                    None => {
                                        va.free(v, b.slot.vertex_count);
                                        None
                                    }
                                });
                                let Some(r) = got else {
                                    // Full: the footprint stays; asked for again once a model is evicted.
                                    self.residency.arena_full += 1;
                                    self.model_wait_free = true;
                                    self.model_state[up.building] = ModelState::Absent;
                                    eo_render::upload::bury(Box::new(up));
                                    continue;
                                };
                                self.model_ranges[up.building] = Some(r);
                                r
                            }
                            None => (b.slot.vertex_offset, b.slot.index_offset),
                        };
                        if (av, ai) != (b.slot.vertex_offset, b.slot.index_offset) {
                            let (m, from) = (self.bases.models, b.slot.index_offset);
                            for o in &mut up.objects {
                                o.base_vertex = (m.vertex + av) as i32;
                                o.first_index = o.first_index - (m.index + from) + m.index + ai;
                            }
                        }
                        self.model_state[up.building] = ModelState::Queued;
                        let base_v = self.bases.models.vertex + av;
                        let base_i = self.bases.models.index + ai;
                        let base_o = self.bases.models.object + b.slot.object_offset;
                        let vs = std::mem::size_of::<Vertex>() as u64;
                        let os = std::mem::size_of::<GpuObject>() as u64;
                        let job = Job::new(
                            TAG_MODEL | up.building as u64,
                            vec![
                                Write { target: Target::Vertex, offset: base_v as u64 * vs, data: Data::Vertices(std::mem::take(&mut up.vertices)) },
                                Write { target: Target::Index, offset: base_i as u64 * 4, data: Data::Words(std::mem::take(&mut up.indices)) },
                            ],
                            vec![
                                Write { target: Target::Object, offset: base_o as u64 * os, data: Data::Objects(up.objects.clone()) },
                                Write {
                                    target: Target::Group,
                                    offset: b.group as u64 * std::mem::size_of::<GpuLodGroup>() as u64 + 16,
                                    data: Data::Words(vec![1]),
                                },
                            ],
                        );
                        self.uploads.push(job);
                        self.models_in_queue += 1;
                        self.stats.triangles_resident += up.triangles;
                        self.stats.worker_ms += up.load_ms;
                        match up.source {
                            LoadSource::Cache => self.stats.from_cache += 1,
                            LoadSource::Cooked => self.stats.cooked += 1,
                        }
                    }
                }
                if self.stats.failed.len() != s.failed.len() {
                    let prev_n = self.stats.failed.len();
                    self.stats.failed = s
                        .failed
                        .iter()
                        .map(|(i, e)| (world.authored.buildings[i.parse::<usize>().unwrap_or(0)].id.clone(), e.clone()))
                        .collect();
                    for (id, err) in self.stats.failed.iter().skip(prev_n) {
                        eo_render::devlog_msg!(eo_render::devlog::Channel::Assets, eo_render::devlog::Level::Warn, "model load failed id={id}: {err}");
                    }
                    // a model that failed is never asked for again (its footprint stays).
                    for (i, _) in &s.failed {
                        if let Some(st) = i.parse::<usize>().ok().and_then(|i| self.model_state.get_mut(i)) {
                            *st = ModelState::Failed;
                        }
                    }
                }
            }
            drop(model_span); // hitch
            if let Some(k) = &mut self.kit {
                let _s = hitch::span(hitch::Phase::KitUpdate); // hitch
                k.update(renderer, &ctx.queue, &mut self.uploads, cam);
            }
        }
        if let Some(s) = &mut self.street {
            let _s = hitch::span(hitch::Phase::StreetUpdate); // hitch
            s.update(renderer, &ctx.queue, &mut self.uploads, cam);
        }
        if let Some(s) = &mut self.structures {
            let _s = hitch::span(hitch::Phase::StreetUpdate); // the grade-separated roads' near packs, in the street's span
            s.update(renderer, &ctx.queue, &mut self.uploads, cam);
        }
        if let Some(h) = &mut self.hlod {
            h.update(renderer, &ctx.queue, cam); // the far layer, its own upload budget
            if self.hlod_drawn && renderer.hlod.get().is_none() {
                self.hlod_drawn = false;
                eprintln!("far layer: not attached to the renderer (the adapter has no multi-draw-indirect-count, and --no-far-fallback or --no-gg2-far is given); nothing of it is drawn, so settles do not wait for it");
            }
        }
        // the distant trees' list, once gathered, written in a slice a frame.
        if self.hlod_trees > 0 {
            match (renderer.hlod_trees.get(), &world.hlod_trees) {
                (Some(t), Some(rx)) => {
                    if self.hlod_trees == 1 {
                        match rx.try_recv() {
                            Ok(trees) => {
                                t.supply(trees);
                                self.hlod_trees = 2;
                            }
                            // The gathering thread is gone without a list: no distant trees.
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.hlod_trees = 0,
                            Err(std::sync::mpsc::TryRecvError::Empty) => {}
                        }
                    }
                    if self.hlod_trees == 2 {
                        let before = t.block_count();
                        renderer.note_streamed_bytes(t.pump(&ctx.queue));
                        if t.block_count() != before {
                            renderer.note_vis_write();
                        }
                        if t.idle() {
                            self.hlod_trees = 0;
                        }
                    }
                }
                _ => self.hlod_trees = 0,
            }
        }
        // cooked sets into the queue (two at a time), the tables once every layer is on the GPU.
        if self.cc0.is_none() && renderer.cc0.attached() {
            self.cc0 = Some(crate::cc0_runtime::Cc0Runtime::start(self.cc0_cache.clone(), self.started));
        }
        if let Some(c) = &mut self.cc0 {
            // Without a kit bake there is no kit layer to match (an empty list).
            let km: Option<&[[f32; 3]]> = if self.kit_rx.is_none() { Some(&[]) } else { self.kit_means.as_deref() };
            c.pump(renderer, &ctx.queue, &mut self.uploads, &world.authored.materials, km);
        }
        let up_span = hitch::span(hitch::Phase::Uploads); // hitch
        let (st, done): (PumpStats, Vec<u64>) = self.uploads.pump(renderer, &ctx.queue);
        drop(up_span); // hitch
        let _after_span = hitch::span(hitch::Phase::AfterPump); // hitch
        if let Some(c) = &mut self.cc0 {
            c.after_pump(&done); // cc0
        }
        for &tag in &done {
            if tag == TAG_TEXTURES {
                self.kit_ready = true;
                self.stats.kit_ready_at_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
            } else if tag & TAG_MODEL != 0 && tag & eo_render::kit::TAG_KIT == 0 && tag & eo_render::street::TAG_STREET == 0 {
                self.models_in_queue -= 1;
                self.stats.resident += 1;
                // resident (the job wrote its objects and the ready word).
                let i = (tag & 0xffff_ffff) as usize;
                if let Some(b) = world.authored.buildings.get(i) {
                    self.model_state[i] = ModelState::Resident;
                    let r = &mut self.residency;
                    r.resident += 1;
                    r.uploaded += 1;
                    r.resident_vertex_bytes += b.slot.vertex_count as u64 * std::mem::size_of::<Vertex>() as u64;
                    r.resident_index_bytes += b.slot.index_count as u64 * 4;
                    r.peak_bytes = r.peak_bytes.max(r.resident_vertex_bytes + r.resident_index_bytes);
                    r.vertices += b.slot.vertex_count as u64;
                    r.indices += b.slot.index_count as u64;
                    r.peak_vertices = r.peak_vertices.max(r.vertices);
                    r.peak_indices = r.peak_indices.max(r.indices);
                }
            }
        }
        let mut bytes = st.bytes + gate_bytes; // + eviction writes
        if let Some(k) = &mut self.kit {
            k.after_pump(renderer, &ctx.queue, &done);
            bytes += k.last_group_bytes;
        }
        if let Some(s) = &mut self.street {
            s.after_pump(renderer, &ctx.queue, &done);
            bytes += s.last_group_bytes;
        }
        if let Some(s) = &mut self.structures {
            s.after_pump(renderer, &ctx.queue, &done);
            bytes += s.last_group_bytes;
        }
        self.stats.bytes_uploaded += bytes;
        if self.kit_ready && self.stats.all_resident_at_ms.is_none() {
            // gated, "every model" is every model the view wants.
            let models_done = if self.model_gated { self.models_wanted_resident() } else { self.streamer.as_ref().map(|s| s.received >= s.total && self.models_in_queue == 0).unwrap_or(true) };
            if models_done {
                let at = self.started.elapsed().as_secs_f64() * 1e3;
                self.stats.all_resident_at_ms = Some(at);
                eo_render::devlog_msg!(
                    eo_render::devlog::Channel::Stream,
                    eo_render::devlog::Level::Info,
                    "models resident at={at:.0}ms uploaded={:.1}MB cached={} cooked={} failed={}",
                    self.stats.bytes_uploaded as f64 / 1e6,
                    self.stats.from_cache,
                    self.stats.cooked,
                    self.stats.failed.len(),
                );
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if ms >= 4.0 {
            eo_render::devlog_msg!(
                eo_render::devlog::Channel::Stream,
                eo_render::devlog::Level::Warn,
                "slow pump={ms:.2}ms bytes={bytes} pending={} total_up={:.1}MB",
                self.uploads.pending(),
                self.stats.bytes_uploaded as f64 / 1e6,
            );
        }
        self.stats.max_pump_ms = self.stats.max_pump_ms.max(ms);
        self.stats.max_pump_bytes = self.stats.max_pump_bytes.max(bytes);
        Ok(PumpFrame { bytes })
    }

    /// Models and kit maps resident.
    pub fn done(&self) -> bool {
        if self.model_gated {
            return self.kit_ready && self.models_wanted_resident();
        }
        self.kit_ready && self.stats.all_resident_at_ms.is_some()
    }

    /// no model requested or queued, nothing with the streamer.
    fn models_wanted_resident(&self) -> bool {
        self.model_state.iter().all(|s| !matches!(s, ModelState::Requested | ModelState::Queued)) && self.streamer.as_ref().is_none_or(|s| !s.busy())
    }

    /// request, keep or drop each Blender building's full model:
    /// wanted within MODEL_LOAD_M (kept to MODEL_DROP_M) of its bounds while in
    /// the widened view or within the hold. A queued upload no longer wanted is
    /// cancelled; a resident model is evicted (its ready word cleared and its
    /// objects emptied, so the footprint draws). Returns the bytes written.
    fn gate_models(&mut self, ctx: &GpuContext, renderer: &Renderer, world: &World, cam: Vec3) -> u64 {
        let Some(s) = self.streamer.as_mut() else { return 0 };
        let cone = renderer.view_cone();
        s.set_view(cone);
        let set = &world.authored;
        let load = MODEL_LOAD_M.min(self.model_radius);
        let far_models = eo_render::far_city::FarCity::current().landmark_models;
        let (mut gone_queued, mut evict) = (std::collections::HashSet::new(), vec![]);
        let mut stale = 0;
        self.residency.out_of_view = 0;
        for (i, b) in set.buildings.iter().enumerate() {
            let st = self.model_state[i];
            if st == ModelState::Failed {
                continue;
            }
            let g = &set.groups[b.group as usize];
            let c = Vec3::from(g.center);
            let d = (c - cam).length() - g.radius - far_model_extra(&b.id, far_models);
            let mut want = d <= load || (st != ModelState::Absent && d <= MODEL_DROP_M.min(self.model_radius.max(load)));
            // Within the ring every direction is wanted; past it, the view decides.
            if want && d > MODEL_RING_M.min(load) {
                if let Some(cn) = cone.as_ref() {
                    if !self.model_hold.wanted(cn, i, c - g.radius, c + g.radius) {
                        want = false;
                        self.residency.out_of_view += 1;
                    }
                }
            }
            match (want, st) {
                // A full model arena asks for nothing new until a model is evicted.
                (true, ModelState::Absent) if !self.model_wait_free => {
                    s.request(i);
                    self.model_state[i] = ModelState::Requested;
                }
                (false, ModelState::Requested) => {
                    s.cancel(i);
                    self.model_state[i] = ModelState::Absent;
                }
                (false, ModelState::Queued) => {
                    gone_queued.insert(i);
                }
                (false, ModelState::Resident) => {
                    stale += 1;
                    if evict.len() < MODEL_EVICTIONS_PER_FRAME {
                        evict.push(i);
                    }
                }
                _ => {}
            }
        }
        self.stale_models = stale;
        s.flush();
        if let Some(cn) = cone.as_ref() {
            self.model_hold.prune(cn);
        }
        let is_model = |tag: u64| tag & TAG_MODEL != 0 && tag & (eo_render::kit::TAG_KIT | eo_render::street::TAG_STREET | TAG_TEXTURES) == 0;
        if !gone_queued.is_empty() {
            for tag in self.uploads.cancel(|tag| !(is_model(tag) && gone_queued.contains(&((tag & 0xffff_ffff) as usize)))) {
                let i = (tag & 0xffff_ffff) as usize;
                self.models_in_queue -= 1;
                self.model_state[i] = ModelState::Absent;
                self.residency.cancelled += 1;
                self.stats.triangles_resident -= set.buildings[i].counts.indices as u64 / 3;
                self.free_model_ranges(set, i);
            }
        }
        let mut bytes = 0;
        for i in evict {
            let b = &set.buildings[i];
            renderer.write(&ctx.queue, Target::Group, b.group as u64 * std::mem::size_of::<GpuLodGroup>() as u64 + 16, bytemuck::bytes_of(&0u32));
            let mut ph = GpuObject::new(eo_render::scene::ObjectKind::Model, [0.0; 3], [0.0; 3], 0, 0, 0);
            ph.lod_group = b.group;
            ph.lod_role = eo_render::scene::LOD_NEAR;
            let objs = vec![ph; b.slot.object_count as usize];
            renderer.write(&ctx.queue, Target::Object, (self.bases.models.object + b.slot.object_offset) as u64 * std::mem::size_of::<GpuObject>() as u64, bytemuck::cast_slice(&objs));
            bytes += 4 + (objs.len() * std::mem::size_of::<GpuObject>()) as u64;
            self.model_state[i] = ModelState::Absent;
            self.stats.resident -= 1;
            self.stats.triangles_resident -= b.counts.indices as u64 / 3;
            let r = &mut self.residency;
            r.resident -= 1;
            r.evicted += 1;
            r.resident_vertex_bytes -= b.slot.vertex_count as u64 * std::mem::size_of::<Vertex>() as u64;
            r.resident_index_bytes -= b.slot.index_count as u64 * 4;
            r.vertices -= b.slot.vertex_count as u64;
            r.indices -= b.slot.index_count as u64;
            self.free_model_ranges(set, i);
        }
        bytes
    }

    /// give a model's arena ranges back (the ranges are reused only
    /// by later uploads, which the queue orders after the writes that emptied
    /// its objects); a full arena may now take the next model.
    fn free_model_ranges(&mut self, set: &eo_render::authored::AuthoredSet, i: usize) {
        if let (Some((va, ia)), Some((v, ix))) = (self.model_alloc.as_mut(), self.model_ranges[i].take()) {
            let b = &set.buildings[i];
            va.free(v, b.slot.vertex_count);
            ia.free(ix, b.slot.index_count);
            self.model_wait_free = false;
        }
    }

    /// the model arena's capacity and peak use (vertices, indices), when it is one.
    pub fn model_arena_use(&self) -> Option<[(u32, u32); 2]> {
        self.model_alloc.as_ref().map(|(v, i)| [(v.capacity, v.peak), (i.capacity, i.peak)])
    }

    /// which part of `settled` is not true (for a settle that timed out).
    pub fn unsettled(&self) -> String {
        format!(
            "kit maps ready {}, models done {}, uploads pending {}, kit settled {}, street settled {}, structures settled {}, far settled {}, far trees state {} (0 done), cc0 settled {}, shop lights pending {}, {}",
            self.kit_ready,
            self.done(),
            self.uploads.pending(),
            self.kit.as_ref().map(|k| k.settled()).unwrap_or(true),
            self.street.as_ref().map(|s| s.settled()).unwrap_or(true),
            self.structures.as_ref().is_none_or(|s| s.settled()),
            !self.hlod_drawn || self.hlod.as_ref().is_none_or(|h| h.settled()),
            self.hlod_trees,
            self.cc0.as_ref().map(|c| c.settled()).unwrap_or(true),
            self.shop_rx.is_some(),
            self.hlod.as_ref().filter(|_| self.hlod_drawn).map(|h| h.unsettled()).unwrap_or_default() // hlod
        )
    }

    /// Resident kit packs and models no longer wanted at the camera (an
    /// earlier camera's, still being evicted a few a frame).
    pub fn stale(&self) -> usize {
        self.stale_models + self.kit.as_ref().map(|k| k.stale_resident).unwrap_or(0)
    }

    /// Work a pump does a slice at a time on the render thread is left: the
    /// upload queue, the far layer's writes, the distant trees' list, stale kit
    /// packs and models to evict (bench.rs `settle_p` pumps fast while it is,
    /// a pump a frame while only worker threads are busy).
    pub fn pump_bound(&self) -> bool {
        self.uploads.pending() > 0 || self.stale() > 0 || self.hlod_trees == 2 || self.hlod.as_ref().is_some_and(|h| h.uploading())
    }

    /// Models, maps and every kit pack wanted around the camera resident.
    pub fn settled(&self) -> bool {
        self.done() && self.uploads.pending() == 0 && self.kit.as_ref().map(|k| k.settled()).unwrap_or(true) && self.street.as_ref().map(|s| s.settled()).unwrap_or(true)
            && self.structures.as_ref().is_none_or(|s| s.settled()) // the grade-separated roads' near packs
            && (!self.hlod_drawn || self.hlod.as_ref().is_none_or(|h| h.settled())) // the far cells around the camera and every district (when drawn)
            && self.hlod_trees == 0 // and the distant trees
            && self.cc0.as_ref().map(|c| c.settled()).unwrap_or(true) // cc0
            && self.shop_rx.is_none() // (`--shop-light`) the shop windows' lights placed
            && self.garage_rx.is_none() // (`--garage-lights`) the garages' luminaires planned
    }
}

#[cfg(test)]
mod supermarket_light_tests {
    use super::supermarket_shop_lights_from;
    use crate::supermarket::PracticalLight;
    use eo_render::shop_lights::{INTERIOR_TUBE_X_KIND, INTERIOR_TUBE_Y_KIND, INTERIOR_TUBE_Z_KIND, is_interior};
    use glam::Vec3;

    /// (`--supermarket`) Each practical's kind takes its tube's axis and length, the colours are at
    /// unit luminance (the troffers neutral, the pendants warm, the coolers cool), every one a
    /// market practical to the gather.
    #[test]
    fn the_practicals_encode_their_tubes() {
        let light = |x: f32, color: [f32; 3], intensity: f32, radius_m: f32, kind: &str| PracticalLight { position: Vec3::new(x, 4.0, 2.0), color, intensity, radius_m, kind: kind.into() };
        let lights = [
            light(1.0, [1.0, 0.90, 0.76], 14.5, 6.5, "troffer_z"),
            light(3.0, [1.0, 0.80, 0.54], 15.5, 6.5, "gallery_warm"),
            light(5.0, [1.0, 0.92, 0.80], 14.0, 6.5, "troffer_x"),
            light(7.0, [0.72, 0.91, 1.0], 12.0, 5.5, "cooler_cool"),
            light(9.0, [1.0, 0.74, 0.44], 9.0, 5.0, "pendant_warm"),
            light(11.0, [1.0, 0.85, 0.64], 5.2, 4.5, "undershelf_led"),
        ];
        let gpu = supermarket_shop_lights_from(&lights);
        let kinds: Vec<(u32, f32)> = gpu.iter().map(|l| (l.kind, l.area)).collect();
        assert_eq!(kinds, [(INTERIOR_TUBE_Z_KIND, 1.2), (INTERIOR_TUBE_Z_KIND, 1.2), (INTERIOR_TUBE_X_KIND, 1.2), (INTERIOR_TUBE_Y_KIND, 0.8), (INTERIOR_TUBE_Z_KIND, 0.16), (INTERIOR_TUBE_Z_KIND, 1.2)]);
        assert!(gpu.iter().all(is_interior));
        for l in &gpu {
            let lum = 0.2126 * l.colour[0] + 0.7152 * l.colour[1] + 0.0722 * l.colour[2];
            assert!((lum - 1.0).abs() < 1e-4, "{lum}");
        }
        assert!(gpu[0].colour[2] >= 0.84 && gpu[1].colour[2] >= 0.80, "the ceiling lights neutral");
        assert!(gpu[4].colour[2] < 0.60, "the pendants warm");
        assert!(gpu[3].colour[2] > gpu[3].colour[0], "the coolers cool");
    }
}
