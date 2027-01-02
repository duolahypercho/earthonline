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
use eo_render::shop_lights::GpuShopLight;
use eo_render::upload::{Data, Job, PumpStats, Target, UploadQueue, Write};
use eo_render::{GpuContext, Renderer, RendererInit, hitch, wgpu};
use glam::Vec3;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

static PLAY_STREET_DEFAULTS: AtomicBool = AtomicBool::new(false);
static PLAY_ROAD_WEAR: AtomicBool = AtomicBool::new(false);
static PLAY_PAVEMENT_AGE: AtomicBool = AtomicBool::new(false);

/// Clean collector for Phase 3 `F_UV0_MAPS` hero GLB libraries (`station_modular`,
/// `ggb_heroes`, `city_heroes`) so each module registers into the shared kit texture array
/// and `World::hero_uv0_layer_count` without manually tracking layer offsets.
#[derive(Default)]
pub struct HeroUv0Registry {
    libs: Vec<(eo_render::authored::Uv0HeroLibrary, usize)>,
    total_layers: usize,
}

impl HeroUv0Registry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a loaded hero library; returns its index inside this registry.
    pub fn register(&mut self, lib: eo_render::authored::Uv0HeroLibrary) -> usize {
        let off = self.total_layers;
        self.total_layers += lib.texture_layer_count();
        let idx = self.libs.len();
        self.libs.push((lib, off));
        idx
    }

    pub fn layer_count(&self) -> u32 {
        self.total_layers as u32
    }

    pub fn get(&self, idx: usize) -> Option<&eo_render::authored::Uv0HeroLibrary> {
        self.libs.get(idx).map(|(lib, _)| lib)
    }

    /// Rebase every registered library's `F_UV0_MAPS` materials onto `first_layer`.
    pub fn bind_all(&self, materials: &mut eo_render::authored::MaterialTable, first_layer: usize) {
        for (lib, off) in &self.libs {
            lib.bind_texture_layers(materials, first_layer + *off);
        }
    }

    /// Take all deduplicated 512x512 texture maps in registration order for `KitUpload::build`.
    pub fn take_all_maps(&mut self) -> Vec<eo_assets::kit::BakedMaps> {
        let mut out = Vec::with_capacity(self.total_layers);
        for (lib, _) in &mut self.libs {
            out.extend(lib.take_texture_maps());
        }
        out
    }
}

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

pub(crate) fn opt_street_switch(name: &str, default: bool) -> bool {
    let (on, off) = (format!("--{name}"), format!("--no-{name}"));
    let last = std::env::args().rev().find(|a| *a == on || *a == off);
    match last.as_deref() {
        Some(s) => s == on,
        None => default,
    }
}

/// Individual inspection switches affect only their own surface detail.
/// The parent pass still controls whether the shared street material runs.
pub(crate) const STREET_DETAILS: [(&str, u32); 7] = [
    ("street-wear", eo_render::look::STREET_WEAR),
    ("street-glare", eo_render::look::STREET_GLARE),
    ("street-aggregate", eo_render::look::STREET_AGGREGATE),
    ("plaza-setts", eo_render::look::PLAZA_SETTS),
    ("walk-relief", eo_render::look::WALK_RELIEF),
    ("matte-wheel-paths", eo_render::look::MATTE_WHEEL_PATHS),
    ("aged-aggregate", eo_render::look::AGED_AGGREGATE),
];

pub(crate) fn street_detail_switch(flag: &str) -> bool {
    matches!(flag, "--street-wear" | "--no-street-wear" | "--street-glare" | "--no-street-glare"
        | "--street-aggregate" | "--no-street-aggregate" | "--plaza-setts" | "--no-plaza-setts"
        | "--walk-relief" | "--no-walk-relief" | "--matte-wheel-paths" | "--no-matte-wheel-paths"
        | "--aged-aggregate" | "--no-aged-aggregate")
}

pub(crate) fn street_detail_bits(raw: &[String], street_pbr: bool) -> u32 {
    if !street_pbr {
        return 0;
    }
    let mut bits = 0;
    for (name, mask) in STREET_DETAILS {
        if crate::last_switch_in(raw, name).unwrap_or(true) {
            bits |= mask;
        }
    }
    // Stone ageing runs inside the aggregate shader.
    if bits & eo_render::look::STREET_AGGREGATE == 0 {
        bits &= !eo_render::look::AGED_AGGREGATE;
    }
    bits
}

/// Used by both the compiled pipeline and the benchmark record.
pub(crate) fn street_material_enabled(args: &Args) -> bool {
    let layout = eo_street::options::streetscape()
        && opt_street_switch("streetscape-look", true);
    opt_street_switch("street-pbr", args.look.street_pbr
        || PLAY_STREET_DEFAULTS.load(Ordering::Relaxed)
        || layout || eo_street::options::pavement_distress())
}

pub struct Bases {
    pub models: ArenaBase,
    camera_model_pages: bool,
    pub kit: KitArena,
    pub street: eo_render::street::StreetArena,
    /// Some when the Blender models share an arena of these
    /// vertices and indices (view detail on), instead of a slot each.
    pub model_arena: Option<(u32, u32)>,
    /// The first house's item slot (None without items in play).
    pub items: Option<ArenaBase>,
    /// The interior volumes, to which the near planned houses' are added (None without a plan in play).
    pub house_volumes: Option<crate::house_light::HouseVolumes>,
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
    pub stucco_house_light_base: Option<u32>,
    shop_lights: ShopLightRegistration,
    coverage: Option<crate::cluster_scene::coverage::Coverage>,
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
    let farthest = if eo_render::lens_detail::on() { eo_render::lens_detail::MOST } else { 1.0 };
    let reach = MODEL_DROP_M + eo_render::lens_detail::farther(set.hlod_enter_m, farthest) + step * std::f32::consts::FRAC_1_SQRT_2;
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
// Apply the same power rule before either the clustered or traced lists are
// built. A finish-specific colour correction must never turn a black or
// disabled emitter back on. Preserve linear dimming below the old minimum.
fn practical_candela(cd: f32, colour: [f32; 3], range: f32, min: f32, max: f32) -> f32 {
    if !eo_render::look::shader_features().source_lighting {
        return cd.clamp(min, max);
    }
    if cd.is_finite() && range.is_finite() && range > 0.0 && colour.iter().all(|c| c.is_finite())
        && colour.iter().any(|&c| c > 0.0)
    {
        cd.clamp(0.0, max)
    } else {
        0.0
    }
}

/// (`--supermarket`) The market's practicals as shop lights for the sky's gather (sky_lights.wgsl
/// `lt_interior_shop`): open all day (`span` 24), aimed down, each tube's axis in its kind
/// (shop_lights.rs `INTERIOR_TUBE_*_KIND`), linear colour at unit luminance. The ceiling
/// troffers and the gallery lights shift toward a neutral 3600-3850 K, the pendants keep their
/// 2700 K and the coolers their 5500 K; the troffers reach 15 m (at 0.8 x their candela) so the
/// honed floor's reflections run the aisle's length.
fn supermarket_shop_lights(sm: &crate::supermarket::Supermarket) -> Vec<eo_render::shop_lights::GpuShopLight> {
    supermarket_shop_lights_from(&sm.lights)
}

/// (`--gas-station`) The station's canopy downlights (5000K daylight LED), shop troffers
/// (3800K warm retail interior), car-wash tunnel LEDs (5600K crisp cool wet-bay), and
/// subtle car-wash approach / pay-kiosk / pylon-apron night spill lights.
fn gas_station_shop_lights(gs: &crate::gas_station::GasStation) -> Vec<eo_render::shop_lights::GpuShopLight> {
    use eo_render::shop_lights::INTERIOR_TUBE_Z_KIND;
    let unit_col = |srgb: [f32; 3]| {
        let lin = srgb.map(|c| c.clamp(0.0, 1.0).powf(2.2));
        let lum = (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]).max(1e-4);
        lin.map(|c| c / lum)
    };
    let mut out: Vec<eo_render::shop_lights::GpuShopLight> = gs
        .lights
        .iter()
        .map(|l| {
            let (target_rgb, candela_scale, range_m, area_m) = match l.kind.as_str() {
                "troffer_z" => ([1.00_f32, 0.84, 0.64], 430.0_f32, 8.5_f32, 0.65_f32),
                "carwash_light" => ([0.88_f32, 0.96, 1.00], 1550.0_f32, 12.5_f32, 0.90_f32),
                _ => ([0.93_f32, 0.97, 1.00], 490.0_f32, 10.5_f32, 0.45_f32),
            };
            let mut srgb = [0.0_f32; 3];
            for i in 0..3 {
                srgb[i] = l.color[i].clamp(0.0, 1.0) * 0.35 + target_rgb[i] * 0.65;
            }
            let max_cd: f32 = if l.kind == "carwash_light" { 2200.0 } else { 960.0 };
            let min_cd = (0.2 * candela_scale).max(120.0);
            eo_render::shop_lights::GpuShopLight {
                pos: l.position.to_array(),
                range: range_m.clamp(4.0, 16.0),
                colour: unit_col(srgb),
                candela: practical_candela(l.intensity * candela_scale, l.color, l.radius_m, min_cd, max_cd.min(2.0 * candela_scale)),
                dir: [0.0, -1.0, 0.0],
                area: area_m,
                open: 0.0,
                span: 24.0,
                security: if l.kind == "canopy_downlight" { 0.0 } else { 1.0 },
                kind: INTERIOR_TUBE_Z_KIND,
            }
        })
        .collect();
    // (`--interior-light`) the shop's troffers by their lumens
    if eo_render::room_base::asked() {
        for (lamp, l) in out.iter_mut().zip(&gs.lights) {
            if l.kind == "troffer_z" {
                *lamp = eo_render::room_base::fitting(*lamp, eo_render::room_base::TROFFER_LM);
            }
        }
    }
    // Dusk-to-dawn exterior practical downlights (`security: 0.0` -> photocell-gated via
    // `lt.interior.z`, strictly 0 in full sun so sunlit walls stay clean, warmly lit at
    // dusk/night so wash approach, pay kiosk, retaining wall, EV stalls & pylon read crisply).
    let apron_lights: &[([f64; 3], [f32; 3], f32, f32, f32)] = &[
        ([13.2, 2.75, 32.35], [1.00, 0.95, 0.88], 780.0, 11.0, 0.60),  // menu-board hood LED
        ([15.2, 2.65, 32.45], [1.00, 0.94, 0.86], 760.0, 10.5, 0.55),  // pay-kiosk rain-canopy LED
        ([11.0, 4.45, 34.65], [1.00, 0.94, 0.85], 1180.0, 14.5, 0.95), // south wash approach & gantry floodlight
        ([5.5, 4.55, 34.65], [1.00, 0.93, 0.83], 560.0, 12.5, 0.85),   // south approach foreground lane & retaining wall
        ([41.2, 4.60, 2.60], [0.98, 0.95, 0.90], 340.0, 10.5, 0.75),   // corner pylon apron & Lincoln curb
        ([14.3, 3.25, 26.20], [0.92, 0.96, 1.00], 320.0, 9.5, 0.75),   // south EV charging stalls dusk-to-dawn spill
        ([5.40, 3.20, 2.15], [0.95, 0.96, 1.00], 320.0, 9.0, 0.60),    // SW Air/Water/Vac service bay pool
    ];
    for &(local, srgb, candela, range, area) in apron_lights {
        out.push(eo_render::shop_lights::GpuShopLight {
            pos: gs.point(local[0], local[1], local[2]).as_vec3().to_array(),
            range,
            colour: unit_col(srgb),
            candela,
            dir: [0.0, -1.0, 0.0],
            area,
            open: 0.0,
            span: 24.0,
            security: 0.0,
            kind: INTERIOR_TUBE_Z_KIND,
        });
    }
    // (`--interior-light`) the troffers are in the shop's room; the canopy and apron lamps are not
    if eo_render::room_base::asked()
        && let Some(room) = gs.shop_volume()
    {
        eo_render::room_base::relight(&mut out, &[room]);
    }
    out
}

fn supermarket_shop_lights_from(lights: &[crate::supermarket::PracticalLight]) -> Vec<eo_render::shop_lights::GpuShopLight> {
    use eo_render::shop_lights::{INTERIOR_TUBE_X_KIND, INTERIOR_TUBE_Y_KIND, INTERIOR_TUBE_Z_KIND};
    lights
        .iter()
        .map(|l| {
            let lumens = {
                use eo_render::room_base::{CASE_LM, HOME_LM, TROFFER_LM};
                match l.kind.as_str() {
                    "troffer_z" | "troffer_x" | "gallery_warm" => TROFFER_LM,
                    "cooler_cool" => CASE_LM,
                    _ => HOME_LM,
                }
            };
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
            let lamp = eo_render::shop_lights::GpuShopLight {
                pos: l.position.to_array(),
                range: if ceiling { l.radius_m.max(15.0) } else { l.radius_m }.clamp(4.0, 16.0),
                colour: lin.map(|c| c / lum),
                candela: practical_candela(l.intensity * 65.0 * if ceiling { 0.80 } else { 1.0 }, l.color, l.radius_m, 120.0, 1600.0),
                dir: [0.0, -1.0, 0.0],
                area: half_len_m,
                open: 0.0,
                span: 24.0,
                security: 1.0,
                kind,
            };
            // (`--interior-light`) by its kind, not the indoor scale's candela
            if eo_render::room_base::asked() { eo_render::room_base::fitting(lamp, lumens) } else { lamp }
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
    (enclosure, supermarket_rt_lights(lights))
}

fn supermarket_rt_lights(lights: &[eo_render::shop_lights::GpuShopLight]) -> Vec<eo_render::rt_scene::RtInteriorLight> {
    use eo_render::rt_scene::RtInteriorLight;
    let finite = eo_render::look::shader_features().rt_interior_emitters_active();
    lights
        .iter()
        .filter_map(|light| {
            if finite { RtInteriorLight::from_shop_light(light) } else { Some(RtInteriorLight::point(light)) }
        })
        .take(eo_render::rt_scene::MAX_INTERIOR_LIGHTS)
        .collect()
}

/// (`--interior-light`) One of the Ferry Building's three lengths of hall.
fn ferry_hall(spec: &eo_landmarks::lights::InteriorVolumeSpec) -> eo_render::room_base::RoomSpec {
    use eo_render::interior_volumes::{IV_PORTAL_BACK, IV_PORTAL_FRONT};
    let crossing = spec.id.ends_with("center");
    // the crossing's doors front and back; the half-round windows in the hall's two ends
    let [z0, z1, y0, y1] = eo_landmarks::ferry_interior::end_fanlight();
    let w = spec.width;
    let end: Option<usize> = if spec.id.ends_with("north") { Some(2) } else if crossing { None } else { Some(3) };
    let mut spans = [[0.0; 2]; 4];
    match end {
        Some(k) => spans[k] = [z0, z1],
        None => spans[..2].fill([0.0, w]),
    }
    let heights = if crossing { [spec.floor_y, spec.floor_y + 6.0] } else { [spec.floor_y + y0, spec.floor_y + y1] };
    eo_render::room_base::RoomSpec {
        spans,
        heights,
        origin: spec.origin,
        across: spec.axis_u,
        back: spec.axis_v,
        size: [spec.width, spec.depth],
        floor: spec.floor_y,
        top: spec.ceil_y,
        open: match end {
            Some(2) => eo_render::interior_volumes::IV_PORTAL_LEFT,
            Some(_) => eo_render::interior_volumes::IV_PORTAL_RIGHT,
            None => IV_PORTAL_FRONT | IV_PORTAL_BACK,
        },
        doorway: if crossing { [0.0, spec.width] } else { [0.0; 2] },
        reach: if crossing { 6.0 } else { y1 },
        glass_roof: eo_landmarks::ferry_interior::NAVE_GLASS_SHARE,
        ..Default::default()
    }
}

/// The hall's middle length: the crossing under its soffit, and what stands over the 2F deck.
fn ferry_crossing(spec: &eo_landmarks::lights::InteriorVolumeSpec, hall: eo_render::room_base::RoomSpec) -> [eo_render::room_base::RoomSpec; 2] {
    use eo_landmarks::ferry_interior::{Y_CEIL_1F, Y_FLOOR_2F};
    // the volumes' floor lies 5 cm under the hall's datum
    let datum = spec.floor_y + 0.05;
    eo_render::room_base::under_ceiling(hall, datum + Y_CEIL_1F, datum + Y_FLOOR_2F)
}

/// (`--interior-light`) The upper crossing's volume; `None` for every other volume.
fn ferry_over_crossing(spec: &eo_landmarks::lights::InteriorVolumeSpec) -> Option<eo_render::interior_volumes::InteriorVolume> {
    let crossing = eo_render::room_base::asked() && spec.id.starts_with("ferry_building_nave") && spec.id.ends_with("center");
    crossing.then(|| ferry_crossing(spec, ferry_hall(spec))[1].volume(None))?
}

/// Convert a renderer-agnostic `eo_landmarks::lights::InteriorVolumeSpec` (Golden Gate Toll Plaza,
/// Bay Bridge lower deck, Ferry Building arcades, Conservatory galleries, Dolores Park overhangs)
/// into a 128-byte GPU `InteriorVolume`.
fn landmark_volume_to_gpu(spec: &eo_landmarks::lights::InteriorVolumeSpec) -> Option<eo_render::interior_volumes::InteriorVolume> {
    use eo_render::interior_volumes::{IV_DEPTH_HAZE, IV_MICRO_AO, IV_PARALLAX_PROBE, IV_SEAL_SKY, IV_SEAL_SUN, InteriorVolume};
    let mut flags = IV_PARALLAX_PROBE;
    if spec.seal_sun > 0.0 {
        flags |= IV_SEAL_SUN;
    }
    if spec.seal_sky > 0.0 {
        flags |= IV_SEAL_SKY;
    }
    if spec.depth_haze_density > 0.0 {
        flags |= IV_DEPTH_HAZE;
    }
    if spec.micro_ao {
        flags |= IV_MICRO_AO;
    }
    // (`--interior-light`) the Conservatory is a glasshouse: no fixed light and no seal, clear air
    if eo_render::room_base::asked() && spec.id.starts_with("conservatory") {
        use eo_render::interior_volumes::{IV_PORTAL_BACK, IV_PORTAL_FRONT, IV_PORTAL_LEFT, IV_PORTAL_RIGHT};
        return eo_render::room_base::RoomSpec {
            origin: spec.origin,
            across: spec.axis_u,
            back: spec.axis_v,
            size: [spec.width, spec.depth],
            floor: spec.floor_y,
            top: spec.ceil_y,
            open: IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_LEFT | IV_PORTAL_RIGHT,
            doorway: [0.0, spec.width],
            reach: spec.ceil_y - spec.floor_y,
            glass_roof: 1.0,
            // glazed all round, floor to eave
            spans: [[0.0, spec.width], [0.0, spec.width], [0.0, spec.depth], [0.0, spec.depth]],
            heights: [spec.floor_y, spec.ceil_y],
            ..Default::default()
        }
        .volume(None);
    }
    // (`--interior-light`) the Ferry Building's hall is a room: brick ends, a glass roof, and the
    // crossing's doors to the city and the bay. Clear air: the authored haze is a radiance
    // on the indoor scale, which beside lamps in lux drew a blue veil
    if eo_render::room_base::asked() && spec.id.starts_with("ferry_building_nave") {
        let hall = ferry_hall(spec);
        // the crossing lies under its own soffit (`ferry_over_crossing` is what stands over that)
        let room = if spec.id.ends_with("center") { ferry_crossing(spec, hall)[0] } else { hall };
        return room.volume(None);
    }
    let mut vol = InteriorVolume::from_basis(spec.origin, spec.axis_u, spec.axis_v, [spec.width, spec.depth], spec.floor_y, spec.ceil_y, flags)?
        .with_portal_fade(spec.portal_fade_m)
        .with_ambient_floor(spec.ambient_bounce_rgb, spec.ambient_irrad)
        .with_probe_box(spec.probe_box_min.map(|v| v as f32), spec.probe_box_max.map(|v| v as f32), -1.0);
    if spec.seal_sun < 0.999 || spec.seal_sky < 0.999 {
        vol = vol.with_translucent_roof(spec.seal_sky, spec.seal_sun);
    }
    if spec.depth_haze_density > 0.0 {
        vol = vol.with_haze(spec.depth_haze_rgb, spec.depth_haze_density);
    }
    if spec.exposure_target > 0.0 {
        vol = vol.with_exposure_target(spec.exposure_target);
    }
    Some(vol)
}

/// Convert a renderer-agnostic `eo_landmarks::lights::InteriorProbeSpec` into a `probe_grid::InteriorProbe`.
fn landmark_probe_to_gpu(spec: &eo_landmarks::lights::InteriorProbeSpec) -> eo_render::probe_grid::InteriorProbe {
    eo_render::probe_grid::InteriorProbe {
        pos: spec.pos.map(|v| v as f32),
        box_min: spec.box_min.map(|v| v as f32),
        box_max: spec.box_max.map(|v| v as f32),
        radius_m: spec.radius_m,
    }
}

/// Convert a 24/7 covered landmark downlight (`LandmarkLight` with `covered_road == true`, e.g.
/// Golden Gate Toll Plaza canopy lane practicals) into a `GpuShopLight` for `lt_interior_shop`.
fn landmark_covered_shop_light(l: &eo_landmarks::LandmarkLight, shadowed: bool) -> eo_render::shop_lights::GpuShopLight {
    let cd = (l.intensity as f64 / eo_sky::night::lamp_units_per_lux()) as f32;
    let corridor_on = eo_landmarks::features::corridor_plaza_arch() || eo_landmarks::features::ferry_architecture();
    // (`--city-lights`) a plaza lamp, not a stadium flood: the corridor's 9,500 to
    // 13,500 cd pools at 8 m (up to 190 lux, ten lamps of 30 m reach) washed the
    // Embarcadero amber for 60 m
    let wide = corridor_on && !eo_render::far_wear::city_lights();
    let max_cd = if wide { 16_000.0 } else { 2_400.0 };
    let max_range = if wide { 32.0 } else { 20.0 };
    let candela = practical_candela(cd, l.colour_linear, l.range_m, 80.0, max_cd);
    let mut gpu = eo_render::shop_lights::interior_practical(
        [l.pos[0] as f32, (l.pos[1] + l.source_lift_m as f64) as f32, l.pos[2] as f32],
        [0.0, -1.0, 0.0],
        l.colour_linear,
        candela,
        l.range_m.clamp(4.0, max_range),
        0.35,
        eo_render::shop_lights::INTERIOR_TUBE_Z_KIND,
        shadowed,
    );
    // Exterior/upper dusk-to-dawn corridor pools (`> 2,400 cd`, e.g. Harry Bridges Plaza golden
    // pools & 2F pavilion night gallery practicals) use the engine's native photocell ramp
    // (`security = 0.0` -> `lt.interior.z = interior_night_k`: strictly 0 in daylight, full power at dusk/night).
    // (under `--night-balance` the candela are small: the plaza's lamps still wait for dusk)
    // (`--interior-light`) a lamp in a landmark's hall shines its candela on the daylight's lux
    // scale, as every other interior's does: on the indoor scale it gave the floor nothing by day
    if eo_render::room_base::asked()
        && eo_landmarks::lights::all_landmark_interior_volumes().iter().any(|v| v.seal_sky > 0.0 && v.contains_world(l.pos))
    {
        gpu = eo_render::shop_lights::in_true_lux(gpu);
    }
    if corridor_on && (cd > 2_400.0 || (eo_landmarks::night_balance::on() && l.covered_road)) {
        gpu.security = 0.0;
    }
    gpu
}

/// Parallax-corrected local cubemap probe centered inside the walkable Bay Market (`--supermarket`).
fn supermarket_interior_probe(sm: &crate::supermarket::Supermarket) -> Option<eo_render::probe_grid::InteriorProbe> {
    let l = &sm.layout;
    let enc = eo_render::look::InteriorEnclosure::from_basis([l.origin.x, l.origin.y], [l.across.x, l.across.y], [l.back.x, l.back.y], l.floor_y, l.ceiling_y)?;
    let vol = enc.to_interior_volume();
    let cx = l.origin.x + l.across.x * 12.0 + l.back.x * 12.0;
    let cz = l.origin.y + l.across.y * 12.0 + l.back.y * 12.0;
    let cy = (l.floor_y + 2.0).min(l.ceiling_y - 0.5);
    Some(eo_render::probe_grid::InteriorProbe {
        pos: [cx as f32, cy as f32, cz as f32],
        box_min: [vol.probe_box_min[0], vol.probe_box_min[1], vol.probe_box_min[2]],
        box_max: [vol.probe_box_max[0], vol.probe_box_max[1], vol.probe_box_max[2]],
        radius_m: 24.0,
    })
}

/// Keep legacy single-enclosure mode exclusive with the shop's explicit
/// volume. The supermarket's separate enclosure can coexist with the latter.
fn gas_shop_enclosure(
    gs: &crate::gas_station::GasStation,
    features: &eo_render::look::ShaderFeatures,
) -> (Option<eo_render::look::InteriorEnclosure>, Option<eo_render::interior_volumes::InteriorVolume>) {
    // (`--interior-light`) the base's shop is a room with or without `--enclosed-light`: left to
    // the legacy enclosure it was in no volume at all
    if (features.enclosed_light || eo_render::room_base::asked()) && features.interior_volumes
        && let Some(volume) = gs.shop_volume()
    {
        return (None, Some(volume));
    }
    (gs.shop_enclosure(), None)
}

/// Keep Bay Market at slot zero when present. The fuel shop also precedes
/// station levels and the capped list of landmark interiors.
fn collect_interior_volumes(
    market: Option<eo_render::look::InteriorEnclosure>,
    shop: Option<eo_render::interior_volumes::InteriorVolume>,
    station: Option<&crate::station::StationLights>,
    landmarks: bool,
) -> Vec<eo_render::interior_volumes::InteriorVolume> {
    // (`--interior-light`) all of them: `HouseVolumes` picks the table's
    let base = eo_render::room_base::asked();
    let most = if base { usize::MAX } else { eo_render::interior_volumes::MAX_INTERIOR_VOLUMES };
    let mut vols = Vec::new();
    if let Some(enc) = market {
        vols.push(if base { market_room(&enc) } else { None }.unwrap_or_else(|| enc.to_interior_volume()));
    }
    vols.extend(shop);
    if let Some(ls) = station {
        vols.extend(ls.interior_volumes());
    }
    if landmarks {
        for spec in eo_landmarks::lights::all_landmark_interior_volumes() {
            if vols.len() >= most {
                break;
            }
            if let Some(v) = landmark_volume_to_gpu(&spec) {
                vols.push(v);
                vols.extend(ferry_over_crossing(&spec));
            }
        }
    }
    vols.truncate(most);
    vols
}

/// (`--interior-light`) The Bay Market on the base: its doors to Howard Street and its glass to 2nd.
fn market_room(enc: &eo_render::look::InteriorEnclosure) -> Option<eo_render::interior_volumes::InteriorVolume> {
    use eo_render::interior_volumes::{IV_PORTAL_FRONT, IV_PORTAL_LEFT};
    let was = enc.to_interior_volume();
    let [ox, oz, w, d] = was.origin_extent.map(f64::from);
    let [a, b, c, e] = was.inv_basis.map(f64::from);
    let det = a * e - b * c;
    eo_render::room_base::RoomSpec {
        origin: [ox, oz],
        across: [e / det, -c / det],
        back: [-b / det, a / det],
        size: [w, d],
        floor: f64::from(was.y_bounds_flags[0]),
        top: f64::from(was.y_bounds_flags[1]),
        open: IV_PORTAL_FRONT | IV_PORTAL_LEFT,
        doorway: [10.6, 13.4],
        reach: 3.8,
        tubes: true,
        // the Howard Street doors and the whole of the 2nd Street glass
        spans: [[10.6, 13.4], [0.0; 2], [0.0, d], [0.0; 2]],
        heights: [f64::from(was.y_bounds_flags[0]), f64::from(was.y_bounds_flags[0]) + 3.8],
        ..Default::default()
    }
    .volume(None)
}

/// Collect all parallax-corrected local cubemap probe boxes across Bay Market, Embarcadero Station
/// (5 boxes), and upgraded landmarks (GGB Toll Plaza + South Tower Deck, Bay Bridge lower deck,
/// Ferry Building arcades, Conservatory lily basin, Dolores Park overhangs).
fn collect_interior_probes(world: &World) -> Vec<eo_render::probe_grid::InteriorProbe> {
    let mut probes = Vec::new();
    if let Some(sm) = &world.supermarket
        && let Some(p) = supermarket_interior_probe(sm)
    {
        probes.push(p);
    }
    if let Some(sh) = &world.stucco_house {
        probes.extend(sh.interior_probes.iter().copied());
    }
    if let Some(st) = &world.station
        && let Some(ls) = st.lights_spec()
    {
        probes.extend(ls.interior_probes());
    }
    if world.landmarks.is_some() {
        probes.extend(eo_landmarks::lights::all_landmark_interior_probes().iter().map(landmark_probe_to_gpu));
    }
    probes
}

/// (`--rail-lighting` / `--train-platform-light`, auto-enabled by `--unified-gi`)
/// Motivated warm-neutral cabin light spilling out of open BART train doorways onto both
/// yellow tactile warning strips and adjacent platform concrete along the Embarcadero BART
/// island platform (`level == -3`, 10.0 m wide centered in the 18.0 m volume).
/// Strictly gated behind `rail_lighting` so default `medium` and `--play-look` without
/// `--unified-gi` stay byte-for-byte identical.
fn bart_doorway_spill_lights(ls: &crate::station::StationLights) -> Vec<eo_render::shop_lights::GpuShopLight> {
    use eo_render::shop_lights::{INTERIOR_TUBE_Z_KIND, interior_practical};
    let Some(v) = ls.volumes.iter().find(|v| v.level == -3) else {
        return Vec::new();
    };
    let u_mid = 0.5 * v.extent_xz[0];
    // 10.0 m island platform => boarding edges at u_mid +/- 5.0 m; threshold sits 0.35 m
    // on the train side at doorway lintel height (floor_y + 1.85 m), aimed down and inward.
    let sides = [(u_mid - 5.35, 1.0_f64), (u_mid + 5.35, -1.0_f64)];
    let y = (v.floor_y + 1.85) as f32;
    let w_start = 24.0_f64;
    let w_end = (v.extent_xz[1] - 24.0).max(w_start);
    let door_step = 7.1_f64; // 3 doorways per 21.3 m BART Fleet of the Future car
    let mut out = Vec::new();
    for (u, inward) in sides {
        let dir = [
            (inward * v.across_xz[0] * 0.52) as f32,
            -0.85,
            (inward * v.across_xz[1] * 0.52) as f32,
        ];
        let mut w = w_start;
        let first = out.len();
        while w <= w_end + 1e-3 {
            let x = (v.origin_xz[0] + v.across_xz[0] * u + v.back_xz[0] * w) as f32;
            let z = (v.origin_xz[1] + v.across_xz[1] * u + v.back_xz[1] * w) as f32;
            out.push(interior_practical(
                [x, y, z],
                dir,
                [1.06, 0.99, 0.88],
                340.0,
                5.4,
                0.65,
                INTERIOR_TUBE_Z_KIND,
                false,
            ));
            w += door_step;
        }
        // (`--interior-light`) two home lamps' worth out of an open car door (estimate)
        if eo_render::room_base::asked() {
            for l in &mut out[first..] {
                *l = eo_render::room_base::fitting(*l, 2.0 * eo_render::room_base::HOME_LM);
            }
        }
    }
    out
}

/// Collect all 24/7 interior and covered-canopy practical lights (`GpuShopLight`) that ride
/// `sky-shop-lights` ahead of outdoor storefront windows and garage luminaires:
/// Bay Market practicals, Embarcadero Station curated ~6 m practical tubes (with 8 hero shadow
/// casters), motivated BART doorway spill lights when `rail_lighting` is enabled, and covered
/// landmark canopy downlights (Golden Gate Toll Plaza, 2 hero shadow tiles).
fn collect_interior_shop_lights(
    world: &World,
    interior_volumes: bool,
    rail_lighting: bool,
) -> Vec<eo_render::shop_lights::GpuShopLight> {
    let mut out = Vec::new();
    if let Some(sm) = &world.supermarket {
        out.extend(supermarket_shop_lights(sm));
    }
    if let Some(sh) = &world.stucco_house {
        out.extend(sh.lights.iter().copied());
    }
    if eo_render::rooms_traced_light::asked()
        && let Some(house) = &world.house
    {
        out.extend(house.lamps());
    }
    if let Some(lm) = &world.landmarks {
        out.extend(crate::fillmore_geary::architectural_shop_lights(&lm.lights));
    }
    if interior_volumes {
        if let Some(st) = &world.station
            && let Some(ls) = st.lights_spec()
        {
            out.extend(ls.shop_lights());
            if rail_lighting {
                // (`--true-sources`) the spill from train doors stood there with no train
                if !eo_render::true_sources::on() {
                    out.extend(bart_doorway_spill_lights(ls));
                }
            }
        }
        if world.landmarks.is_some() {
            let mut covered_idx = 0usize;
            let hall: Vec<_> = eo_landmarks::lights::all_landmark_interior_volumes()
                .iter()
                .filter(|v| v.id.starts_with("ferry_building_nave"))
                .flat_map(|v| [landmark_volume_to_gpu(v), ferry_over_crossing(v)])
                .flatten()
                .collect();
            for l in eo_landmarks::lights::all_landmark_interior_lights() {
                if l.covered_road {
                    let shadowed = covered_idx == 2 || covered_idx == 5;
                    let mut lamp = landmark_covered_shop_light(&l, shadowed);
                    // (`--interior-light`) a globe in the Ferry Building's hall
                    if eo_render::room_base::asked() && hall.iter().any(|v| v.contains(lamp.pos)) {
                        lamp = eo_render::room_base::fitting(lamp, eo_render::room_base::GLOBE_LM);
                    }
                    // (`--true-sources`) the hall's eight fills aimed up into the roof have no
                    // fitting: left out; its lamps are 3000 K
                    if eo_render::true_sources::on() && hall.iter().any(|v| v.contains(lamp.pos)) {
                        if l.base[1] > l.pos[1] + 1.0 {
                            covered_idx += 1;
                            continue;
                        }
                        lamp.colour = eo_render::room_base::lamp_colour(3000.0);
                    }
                    out.push(lamp);
                    covered_idx += 1;
                }
            }
        }
    }
    // (`--interior-light`) a lamp in a room shines its candela in lux; lamps out of doors as before
    if eo_render::room_base::asked() {
        eo_render::room_base::relight(&mut out, &static_rooms(world));
    }
    out
}

/// (`--interior-light`) The rooms that stand where they were loaded, whatever the table holds.
fn static_rooms(world: &World) -> Vec<eo_render::interior_volumes::InteriorVolume> {
    let market = world.supermarket.as_ref().and_then(|sm| {
        let l = &sm.layout;
        eo_render::look::InteriorEnclosure::from_basis([l.origin.x, l.origin.y], [l.across.x, l.across.y], [l.back.x, l.back.y], l.floor_y, l.ceiling_y)
    });
    let shop = world.gas_station.as_ref().and_then(|g| g.shop_volume());
    let mut rooms = collect_interior_volumes(market, shop, world.station.as_ref().and_then(|s| s.lights_spec()), world.landmarks.is_some());
    rooms.extend(world.stucco_house.as_ref().and_then(|h| h.volume));
    rooms.extend(world.house.as_ref().and_then(|h| h.interior_volume()));
    rooms
}

/// Ground transport inherits the visibility test when ground bounce is active.
pub(crate) fn visible_bounce(args: &Args, last: impl Fn(&str) -> Option<bool>) -> bool {
    last("visible-bounce").unwrap_or_else(|| {
        args.look.lighting.ground_bounce_on() && last("ground-transport") == Some(true)
    })
}

/// Path tracing requires the precise format. The compact probe variants
/// only apply without a traced gather or the full direct-light path.
pub(crate) fn cache_options(
    probes: bool, gather: bool, path_trace: bool, direct: bool,
    last_switch: impl Fn(&str) -> Option<bool>,
) -> (bool, bool) {
    let compact = probes && !gather && !path_trace && !direct;
    let precision = path_trace || compact && last_switch("cache-precision") == Some(true);
    let visibility = compact && last_switch("cache-visibility") == Some(true);
    (precision, visibility)
}

#[cfg(test)]
#[path = "lumen_adapter.rs"]
mod lumen_adapter;

/// A disabled device feature alone cannot tell a missing adapter feature
/// from a backend awaiting native pipeline and submission checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueryFallback {
    Unsupported,
    UnverifiedBackend,
    DeviceDisabled,
}

impl QueryFallback {
    fn reason(self) -> &'static str {
        match self {
            Self::Unsupported => "adapter lacks EXPERIMENTAL_RAY_QUERY",
            Self::UnverifiedBackend => "adapter advertises inline queries but only Metal is verified for production",
            Self::DeviceDisabled => "adapter supports inline queries but the device was opened without them",
        }
    }
}

fn query_fallback(backend: wgpu::Backend, adapter: wgpu::Features, enabled: bool) -> Option<QueryFallback> {
    if enabled {
        None
    } else if !adapter.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        Some(QueryFallback::Unsupported)
    } else if backend != wgpu::Backend::Metal {
        Some(QueryFallback::UnverifiedBackend)
    } else {
        Some(QueryFallback::DeviceDisabled)
    }
}

pub(crate) fn query_device(ctx: &GpuContext) -> serde_json::Value {
    let preview = eo_render::rt_scene::query_device::preview();
    let experimental = matches!(ctx.info.backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12);
    let software_only = eo_render::rt_scene::query_device::software_only();
    let reason = if software_only && !ctx.ray_query {
        Some("hardware ray queries disabled by --software-rays-only")
    } else if let Some(reason) = ctx.query_preview_fallback {
        Some(reason)
    } else if experimental && preview && !matches!(ctx.info.device_type, wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu) {
        Some("query preview requires a discrete or integrated GPU")
    } else if experimental && preview && !eo_render::rt_scene::wanted() {
        Some("no traced pass requested")
    } else {
        query_fallback(ctx.info.backend, ctx.adapter_features, ctx.ray_query).map(QueryFallback::reason)
    };
    serde_json::json!({
        "backend": format!("{:?}", ctx.info.backend),
        "requested": eo_render::rt_scene::wanted(),
        "software_only": software_only,
        "preview_requested": preview,
        "preview": preview && experimental,
        "preview_denied": preview && experimental && eo_render::rt_scene::wanted() && !ctx.ray_query,
        "name": ctx.info.name,
        "advertised": ctx.adapter_features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
        "enabled": ctx.ray_query,
        "fallback_reason": reason
    })
}

#[test]
fn lumen_backend_fallback_distinguishes_capability_from_verification() {
    use wgpu::Backend::{Dx12, Metal, Vulkan};
    let queries = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    for backend in [Metal, Vulkan, Dx12] {
        assert_eq!(query_fallback(backend, wgpu::Features::empty(), false), Some(QueryFallback::Unsupported));
    }
    for backend in [Vulkan, Dx12] {
        assert_eq!(query_fallback(backend, queries, false), Some(QueryFallback::UnverifiedBackend));
    }
    assert_eq!(query_fallback(Metal, queries, false), Some(QueryFallback::DeviceDisabled));
    assert_eq!(query_fallback(Metal, queries, true), None);
}

#[test]
fn lumen_backend_fallback_restores_raster_shading_on_denied_queries() {
    use eo_render::look::ShaderFeatures;
    let mut args = crate::parse_args_from(&["--play-look".into()]).unwrap();
    args.look.lighting.rt_gi = true;
    args.look.rt_shadows = true;
    args.look.rt_leaf_shadows = true;
    args.look.rt_wind_leaf_shadows = true;
    args.look.rt_refine = true;
    args.look.rt_contact = true;
    args.look.glass_rt = true;
    args.look.sky.screen_reflect = true;
    for explicit in [false, true] {
        args.look.unified_reflect = explicit;
        args.look.window_sunlight = explicit;
        args.look.hybrid_rooms = false;
        let mut f = ShaderFeatures::of(&args.look, false, false, false);
        assert!(f.rt_shadows && f.rt_leaf_shadows && f.rt_wind_leaf_shadows && f.glass_rt);
        assert!(f.unified_reflect && f.window_sunlight);
        f.car_rt = true;
        f.glass_detail = true;
        f.adaptive_glass = true;
        f.glass_reproject = true;
        f.traced_windows = true;
        resolve_ray_features(&args, &mut f, false);
        assert!(!f.rt_gi && !f.rt_reflect && !f.rt_shadows && !f.rt_map_hold);
        assert!(!f.rt_leaf_shadows && !f.rt_wind_leaf_shadows && !f.rt_refine && !f.rt_contact);
        assert!(!f.glass_rt && !f.glass_detail && !f.glass_reproject && !f.adaptive_glass);
        assert!(!f.traced_windows && !f.car_rt && !f.contact_visibility);
        assert_eq!((f.unified_reflect, f.window_sunlight), (explicit, explicit));
        assert!(f.screen_reflect && args.look.lighting.rt_gi && args.look.glass_rt);
    }
}

/// Resolve hardware-dependent passes before profiling uploaded materials.
fn resolve_ray_features(args: &Args, features: &mut eo_render::look::ShaderFeatures, ray_query: bool) {
    if !ray_query && eo_render::room_base::asked() {
        eprintln!("{}", eo_render::room_base::no_rays());
    }
    // ShaderFeatures::of starts from the requested look. An unbuilt
    // traced shadow pass must not suppress the cascades. Retain explicit
    // screen and room choices, and the original look for software GI.
    if !ray_query {
        features.rt_shadows = false;
        features.rt_leaf_shadows = false;
        features.rt_wind_leaf_shadows = false;
        features.rt_refine = false;
        features.rt_contact = false;
        features.rt_interior_emitters = false;
        features.glass_rt = false;
        features.glass_detail = false;
        features.adaptive_glass = false;
        features.glass_reproject = false;
        features.traced_windows = false;
        features.car_rt = false;
        features.unified_reflect = args.look.unified_reflect;
        features.window_sunlight = args.look.window_sunlight || args.look.hybrid_rooms;
    }
    features.rt_gi = args.look.lighting.rt_gi && ray_query;
    features.rt_reflect = args.look.lighting.rt_reflect && ray_query;
    features.path_trace = args.look.lighting.path_trace && ray_query;
    features.pt_restir_di = args.look.lighting.pt_restir_di && args.look.rt_local_lights && ray_query;
    features.sharc = args.look.lighting.sharc && ray_query;
    features.restir_gi = args.look.lighting.restir_gi && ray_query;
    features.pt_specular = args.look.lighting.pt_specular && ray_query;
    features.pt_reference = args.look.lighting.pt_reference && ray_query;
    // (`--radiance-cache`) 3-cascade toroidal world-space DDGI cache requires hardware ray queries;
    // gracefully falls back to screen-space GI + ambient volume / probe grid when unavailable.
    features.radiance_cache = args.look.radiance_cache && ray_query;
    // (`--restir-di` / `--megalights`) stochastic many-light ReSTIR DI shadowing requires hardware ray queries;
    // suppressed when `--pt-restir-di` runs full-BRDF direct local lighting so neither double-counts.
    features.restir_di = args.look.restir_di && ray_query && !features.pt_restir_di;
    (features.cache_precision, features.cache_visibility) = cache_options(
        features.radiance_cache, features.rt_gi, features.path_trace, features.pt_restir_di,
        crate::last_switch,
    );
    // (`--light-field`) the one indirect-light path stands on the traced gather and the world cache
    // (quality.rs `apply_light_field` asks for both); the path tracer, a reference, takes the
    // gather's place and keeps its own composite, so the light field is off beside it.
    features.light_field = args.look.light_field && features.rt_gi && features.radiance_cache && !features.path_trace;
    features.lf_phase_correct = crate::last_switch("lf-phase-correct").unwrap_or(false);
    features.rt_map_hold = features.rt_shadows && crate::last_switch("rt-map-hold").unwrap_or(false);
    // (`--contact-visibility`) live only where its traced pass can be made (eo-render
    // rt_contact.rs): over a traced scene on a device with ray queries (the play look's traced
    // reflections make one). Elsewhere off, the frame as before, so the sidecar reports what ran.
    features.contact_visibility = args.light.effective().has(eo_ui::light_switches::CONTACT_VISIBILITY)
        && ray_query
        && (features.rt_gi || features.rt_reflect || features.path_trace || features.radiance_cache || features.glass_rt || features.rt_shadows || features.pt_restir_di || features.restir_di);
}

pub fn make_renderer(ctx: &GpuContext, world: &mut World, args: &Args, format: wgpu::TextureFormat, debug_ids: bool) -> Result<(Renderer, Bases)> {
    make_renderer_at(ctx, world, args, format, debug_ids, None)
}

pub(crate) fn make_renderer_at(
    ctx: &GpuContext,
    world: &mut World,
    args: &Args,
    format: wgpu::TextureFormat,
    debug_ids: bool,
    city_start: Option<[f32; 2]>,
) -> Result<(Renderer, Bases)> {
    anyhow::ensure!(!world.scene_released, "the static scene's vertices were freed after this world's first renderer");
    // the pipelines this thread makes here built on worker threads; each first use waits
    // for its own (`--no-pipeline-threads`: one at a time, here, as before)
    let made = eo_render::pipeline_threads::defer(|| build_renderer(ctx, world, args, format, debug_ids, city_start))?;
    if args.split_finish {
        made.0.attach_split_finish(&ctx.device); // the frame loops that arm it finish their parts on workers
    }
    world.release_scene_geometry();
    Ok(made)
}

fn build_renderer(ctx: &GpuContext, world: &World, args: &Args, format: wgpu::TextureFormat, debug_ids: bool, city_start: Option<[f32; 2]>) -> Result<(Renderer, Bases)> {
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
    let glass_mul: u32 = if eo_render::city_glass_active() { 2 } else { 1 };
    let near_mul: u32 = if eo_render::city_glass_active() && eo_render::hybrid_rooms::enabled() { 3 } else { glass_mul };
    let (mut near_v, mut near_i) = if eo_kit::garages::enabled() {
        // (`--garage-structures`) Multi-storey open garages (e.g. 7-level 833 Mission St,
        // ~2.07 M vertices / 3.48 M indices at RUNG_NEAR) push dense downtown near-tile
        // peaks past the default 3.5 M / 5.4 M budget, which otherwise defers the garage
        // tile to RUNG_MID (dropping ceiling services, fire cabinets, corner guards & litter).
        (VD_KIT_NEAR.0 + 3_000_000, VD_KIT_NEAR.1 + 5_000_000)
    } else {
        (VD_KIT_NEAR.0, VD_KIT_NEAR.1)
    };
    let (mut mid_v, mut mid_i) = (VD_KIT_MID.0, VD_KIT_MID.1);
    if eo_render::pbr_pipeline::edge_bevel() {
        // (`--edge-bevel`) Architectural chamfer strips & corner tris add vertex/index headroom
        // so dense downtown & Chinatown near tiles never defer to RUNG_MID.
        near_v = near_v.saturating_mul(3) / 2;
        near_i = near_i.saturating_mul(3) / 2;
        mid_v = mid_v.saturating_mul(3) / 2;
        mid_i = mid_i.saturating_mul(3) / 2;
    }
    let mut near_o = VD_KIT_NEAR.2 * near_mul;
    let mut mid_o = VD_KIT_MID.2;
    if eo_render::lens_detail::on() {
        // (`--lens-detail`) the same bands farther out, in view
        use eo_render::lens_detail::radial_room as room;
        (near_v, near_i, near_o) = (room(near_v), room(near_i), room(near_o));
        (mid_v, mid_i, mid_o) = (room(mid_v), room(mid_i), room(mid_o));
    }
    if eo_render::fittings::set().is_some() {
        // (`--front-fittings`) the items in the near packs, up to 23 k vertices, 63 k indices and
        // 25 objects a front (their models' own counts): room for some 260 fronts
        near_v += 6_000_000;
        near_i += 16_000_000;
        near_o *= 10;
    }
    let kit_near = (sized && kit_default).then_some((near_v, near_i, near_o));
    let (kit_v, kit_i, kit_o) = match kit_near {
        Some(n) => (mid_v + n.0, mid_i + n.1, mid_o * glass_mul + n.2),
        None => (args.kit_vertices, args.kit_indices, args.kit_objects * glass_mul),
    };
    let street_arena = if sized { VD_STREET_ARENA } else { STREET_ARENA };
    if sized {
        eprintln!(
            "viewdetail: arenas sized for view detail: models {model_v} vertices / {model_i} indices (every slot: {} / {}), kit {kit_v} / {kit_i} / {kit_o} (near part {:?}), street {:?}",
            set.vertex_capacity, set.index_capacity, kit_near, street_arena
        );
    }
    objects.extend(set.placeholder_objects());
    // (`--house-plans`) the streamed houses' items: fixed slots after the models', in the same arenas
    // (nothing without items in play).
    let items = world.house_items.as_ref().map(|i| i.capacity);
    let item_base = items.map(|_| ArenaBase { vertex: models.vertex + model_v, index: models.index + model_i, object: objects.len() as u32 });
    let (model_v, model_i) = match items {
        Some(c) => {
            let n = crate::house_items::HOUSES as u32;
            objects.extend(std::iter::repeat_n(crate::house_items::placeholder(), (c.objects * n) as usize));
            (model_v + c.vertices * n, model_i + c.indices * n)
        }
        None => (model_v, model_i),
    };
    let models_end = objects.len();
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
    let kit_end = objects.len();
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
    let street_end = objects.len();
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
    // (`--uv0-maps` / `--no-uv0-maps`) Path B runtime auto-enable: whenever any `F_UV0_MAPS` material is
    // registered in `MaterialTable` (Embarcadero modular props, GGB & city heroes, Bay Market, park heroes),
    // enable `ShaderFeatures::uv0_maps = true` unless `--no-uv0-maps` is passed. An `F_ALPHA_MASK` material
    // turns on the alpha cutout (`park_aaa`) too; the park's 4K arrays load only with the park's own assets.
    // (`--subway-art`) the station's baked light, with the station's art in the scene.
    let allow_uv0 = crate::uv0_maps_enabled();
    let auto_uv0_maps = allow_uv0 && set.materials.has_uv0_maps();
    let auto_alpha_mask = allow_uv0 && set.materials.has_alpha_mask();
    // (`--park-aaa-assets`) the park's own AAA assets: their UV0 layers loaded, or the switch with the park.
    let park_aaa_assets = world.park_aaa_layer_count > 0 || (world.park.is_some() && args.park_aaa_assets);
    // (`--gas-station`) the station's shop borrows the market's interior shading (its enclosure and
    // the practicals' gather), so the variant is compiled in with either loaded; off, as before.
    let house_cycles_pbr = world.stucco_house.is_some() && eo_render::enterable::house_cycles_pbr();
    let features = eo_render::look::ShaderFeatures {
        supermarket: world.supermarket.is_some() || world.gas_station.is_some(),
        station: world.station_objects.is_some(),
        park_aaa: park_aaa_assets || auto_alpha_mask || world.gas_station.as_ref().is_some_and(|gs| gs.uses_alpha_mask()),
        uv0_maps: auto_uv0_maps,
        interior_pbr: world.supermarket.is_some() && args.look.interior_pbr,
        interior_volumes: args.look.interior_volumes,
        house_cycles_pbr,
        ..features
    };
    // The ray scene admits opaque static `ObjectKind::Model` objects in these ranges only.
    // static_cells_ranges subdivides them spatially and enforces its BLAS budgets.
    let mut traced_models = traced_static_model_ranges(
        world.supermarket_handles.map(|h| h.objects),
        world.gas_station_objects,
        world.station_objects,
        world.house_objects,
        house_cycles_pbr.then_some(world.stucco_house_objects).flatten(),
        args.look.dynamic_lighting,
        eo_render::rt_scene::rt_underground(),
    );
    // (`--rooms-by-traced-light`) the house's rooms need its walls in the ray scene
    if eo_render::rooms_traced_light::asked()
        && !eo_render::rt_scene::rt_underground()
        && let Some((a, b)) = world.house_objects
        && a < b
    {
        traced_models.push(a..b);
        traced_models = merge_non_empty_ranges(traced_models);
    }
    if features.trace_authored && world.window_screens.iter().any(|p| p.row.is_some()) {
        traced_models.extend(world.window_screens.iter().filter_map(|p| p.row).map(|i| i..i + 1));
        traced_models = merge_non_empty_ranges(traced_models);
    }
    if features.trace_authored && let Some(lm) = &world.landmarks {
        // Keep moving landmark parts out of the large, immutable city cells.
        let spans = lm.lift_parts.iter().map(|(_, first, count)| (*first, *count)).chain(lm.ferry_clock_hands);
        traced_models.extend(moving_landmark_objects(&world.scene.objects, spans));
        traced_models = merge_non_empty_ranges(traced_models);
    }
    // (`--interior-light`) window glass lets rays through: the sun and the sky come into a room by
    // them. Blended panes are not traced as it is; this takes out a model's solid-drawn ones.
    if eo_render::room_base::asked() {
        let table = &world.authored.materials;
        traced_models = eo_render::room_base::without_glass(traced_models, |i| {
            world.scene.objects.get(i).is_some_and(|o| {
                let m = o.material as usize;
                table.names.get(m).is_some_and(|n| n.contains("glass-door@")) || table.gpu.get(m).is_some_and(|g| g.flags & eo_render::authored::F_GLASS != 0)
            })
        });
    }
    eo_render::rt_scene::set_traced_model_ranges(traced_models);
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
    features.enclosed_light = eo_render::room_base::enclosed_light(crate::last_switch("enclosed-light"));
    features.pcg_opening_trim = eo_kit::pcg::pcg_opening_trim_enabled();
    // (eo-ui light_switches) the critic-gated lighting switches as chosen: the table's for the tier,
    // the play look or the Settings preset (all off today), the line's `--X` / `--no-X` over them.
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
    features.visible_bounce = visible_bounce(args, crate::last_switch);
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
    features.cladding_finish = crate::last_switch("cladding-finish").unwrap_or(false);
    features.skip_cladding_flood = !crate::last_switch("cladding-flood").unwrap_or(true);
    features.continuous_surfaces = crate::last_switch("continuous-surfaces").unwrap_or(false);
    features.far_city |= eo_render::facade::far_city_from_args(); // (`--far-city`: no runtime gate, so only with its switch)
    // (`--rt-gi`, `--rt-reflect`, `--path-trace`, `--realtime-pt`) only on a device with ray queries; otherwise off, the frame as before, and one line saying so.
    resolve_ray_features(args, &mut features, ctx.ray_query);
    if eo_render::rt_scene::query_device::preview() {
        eprintln!("inline query device: {}", query_device(ctx));
    }
    features.rt_interior_emitters = crate::last_switch("rt-interior-emitters").unwrap_or(false)
        && ctx.ray_query && args.look.rt_local_lights;
    let profiled = set.materials.profiles_for_upload(
        materials, features, ctx.ray_query, args.msaa, debug_ids,
    );
    let shared = crate::live_surfaces::start(&set.materials.names, &profiled);
    materials = &shared;
    if let Some(reason) = query_fallback(ctx.info.backend, ctx.adapter_features, ctx.ray_query)
        && (args.look.lighting.rt_gi
            || args.look.lighting.rt_reflect
            || args.look.lighting.path_trace
            || args.look.lighting.pt_restir_di
            || args.look.lighting.sharc
            || args.look.lighting.restir_gi
            || args.look.lighting.pt_specular
            || args.look.lighting.pt_reference
            || args.look.radiance_cache
            || args.look.rt_shadows
            || args.look.glass_rt
            || args.look.rt_contact
            || (eo_render::agents::car_rt() && args.look.car_materials > 0)
            || args.look.restir_di)
    {
        eprintln!(
            "inline ray passes off on {} ({:?}), {}. Using the configured ambient and raster lighting paths (ambient volume level {}, radiance cache requested {}, ReSTIR DI requested {}).",
            ctx.info.name, ctx.info.backend, ctx.query_preview_fallback.unwrap_or(reason.reason()), args.look.lighting.ambient_volume, args.look.radiance_cache, args.look.restir_di,
        );
    }
    if args.look.light_field && !features.light_field {
        eprintln!("light-field: off: needs inline ray queries, --rt-gi and --radiance-cache, and no --path-trace; the play look's indirect light as before");
    }
    // (`--night-sky`) the clear night sky from its sources: the natural sky, the moonlight, the
    // street lamps' glow (eo-sky night_sky.rs); set here, before the lamps are placed below, which
    // measure the glow (eo-render sky.rs `set_lamps_with_registered_prefix`).
    features.night_sky = light.has(light_sw::NIGHT_SKY);
    let streetscape_on = eo_street::options::streetscape();
    let streetscape_look = opt_street_switch(
        "streetscape-look",
        crate::streetscape_look() || streetscape_on,
    );
    let streetscape_auto = streetscape_on && streetscape_look;
    // `--street-pbr` canonical group: enables the street PBR pass and all round-2 street surface features together.
    // Also auto-enabled under `--streetscape` (unless `--no-streetscape-look` or `--no-street-pbr` is passed).
    let street_pbr_on = street_material_enabled(args);
    features.street_pbr = street_pbr_on;
    if street_pbr_on {
        let raw = std::env::args().skip(1).collect::<Vec<_>>();
        features.street |= street_detail_bits(&raw, street_pbr_on);
    }
    // (`--road-wear`, `--pavement-age`) opt-in in bench/fly-through/online, on by default in interactive `--play`, high/hyper, `--street-pbr`, or `--streetscape` (`--no-*` overrides)
    let road_wear = opt_street_switch("road-wear", PLAY_ROAD_WEAR.load(Ordering::Relaxed) || street_pbr_on || crate::street_pbr());
    let pavement_age = opt_street_switch("pavement-age", PLAY_PAVEMENT_AGE.load(Ordering::Relaxed) || street_pbr_on || crate::street_pbr());
    if road_wear {
        features.street |= eo_render::look::ROAD_WEAR;
    }
    if pavement_age {
        features.street |= eo_render::look::PAVEMENT_AGE;
    }
    let real_paving = opt_street_switch(
        "real-paving",
        crate::real_paving() || eo_street::options::real_paving() || streetscape_auto,
    );
    eo_render::street_pbr::set_real_paving(real_paving);
    // (`--slab-pours`, SU3; opt-in in every mode and the play look) the walk slabs' measured pours
    let slab_pours = opt_street_switch("slab-pours", false);
    eo_render::street_pbr::set_slab_pours(slab_pours);
    if slab_pours {
        eprintln!("slab-pours: on: walk slabs in {:.2} m runs, {:.3} poured apart, tones from {} measured quantiles (street_pbr.rs SLAB_POUR_*)", eo_render::street_pbr::SLAB_POUR_RUN_M, eo_render::street_pbr::SLAB_POUR_PATCH_SHARE, eo_render::street_pbr::SLAB_POUR_Q.len());
    }
    // (`--lane-wear`, SU4; opt-in in every mode and the play look) a green lane's measured tyre marks
    let lane_wear = opt_street_switch("lane-wear", false);
    eo_render::street_pbr::set_lane_wear(lane_wear);
    if lane_wear {
        eprintln!("lane-wear: on: green lanes take {:.1} tyre marks per metre across, {:.1} mm wide, tones {:.3}-{:.3} at {:.2} of their depth, in two bundles over {:.1} m runs, resin grain {:.2} (street_pbr.rs LANE_*, photo C)", eo_render::street_pbr::LANE_STREAK_PER_M, 2000.0 * eo_render::street_pbr::LANE_STREAK_HALF_M, eo_render::street_pbr::LANE_STREAK_TONE[1], eo_render::street_pbr::LANE_STREAK_TONE[0], eo_render::street_pbr::LANE_STREAK_DEPTH, eo_render::street_pbr::LANE_STREAK_RUN_M, eo_render::street_pbr::LANE_GRAIN);
    }
    // (`--walk-chroma`, SU1; opt-in in every mode and the play look) the walk's measured colour
    let walk_chroma = opt_street_switch("walk-chroma", false);
    eo_render::weathering::set_walk_chroma(walk_chroma);
    if walk_chroma {
        let t = eo_render::weathering::walk_chroma_tint();
        eprintln!("walk-chroma: on: walk tint {:.3} {:.3} {:.3} (B/R {:.3}, was {:.3}), from walk over white paint on SF photographs, B/R {:.3} real vs {:.3} ours (weathering.rs WALK_OVER_PAINT_*){}", t[0], t[1], t[2], t[2] / t[0], eo_render::weathering::WALK_TINT_CLEAR[2] / eo_render::weathering::WALK_TINT_CLEAR[0], eo_render::weathering::WALK_OVER_PAINT_REAL[2] / eo_render::weathering::WALK_OVER_PAINT_REAL[0], eo_render::weathering::WALK_OVER_PAINT_OURS[2] / eo_render::weathering::WALK_OVER_PAINT_OURS[0], if args.look.photo_tonemap { "" } else { "; inert: it needs --photo-tonemap, which is off" });
    }
    // (`--brick-tone`, SU1; opt-in in every mode and the play look) the brick pavers' measured colour
    let brick_tone = opt_street_switch("brick-tone", false);
    eo_render::street_pbr::set_brick_tone(brick_tone);
    let market_corridor_look = opt_street_switch("market-corridor-look", eo_landmarks::features::market_corridor_look());
    eo_landmarks::features::set_market_corridor_look(market_corridor_look);
    eo_render::street_pbr::set_market_corridor_look(market_corridor_look);
    if market_corridor_look {
        eprintln!("market-corridor-look: on: Market Street 1:1 vlog-referenced brick, granite plazas, kiosk, weed exclusion & tower frame alignment");
    }
    if brick_tone {
        let (t, x) = (eo_render::street_pbr::plaza_brick_linear(), eo_render::street_pbr::brick_tone_fix());
        let (r, o) = (eo_render::street_pbr::BRICK_OVER_CONCRETE_REAL, eo_render::street_pbr::BRICK_OVER_KERB_OURS);
        eprintln!("brick-tone: on: brick pavers at albedo {:.3} (was {:.3}), tone x {:.3} {:.3} {:.3} (B/R {:.3}, was {:.3}), from brick over concrete on Market St photographs, B/R {:.3} and lightness {:.3} real vs B/R {:.3} ours (street_pbr.rs BRICK_OVER_*)", eo_render::street_pbr::brick_tone_albedo(), eo_render::street_pbr::BRICK_PAVER_ALBEDO, x[0], x[1], x[2], t[2] * x[2] / (t[0] * x[0]), t[2] / t[0], r[2] / r[0], eo_render::street_pbr::BRICK_OVER_CONCRETE_Y_REAL, o[2] / o[0]);
    }
    if real_paving {
        features.street |= eo_render::look::REAL_PAVING;
    }
    // Re-evaluate streetscape_look if explicit `--real-paving` + `--streetscape` is given without `--no-streetscape-look`.
    let streetscape_look = opt_street_switch(
        "streetscape-look",
        streetscape_look || (real_paving && streetscape_on),
    );
    eo_render::street::set_streetscape_look(streetscape_look);
    if streetscape_look {
        features.street |= eo_render::look::STREETSCAPE_LOOK;
    }
    let real_switchbacks = opt_street_switch(
        "real-switchbacks",
        crate::real_switchbacks() || eo_street::options::real_switchbacks(),
    );
    eo_render::street::set_real_switchbacks(real_switchbacks);
    if real_switchbacks {
        features.street |= eo_render::look::REAL_SWITCHBACKS;
    }
    let aged_signs = opt_street_switch(
        "aged-signs",
        crate::aged_signs() || eo_render::props::aged_signs() || (streetscape_on && streetscape_look),
    );
    eo_render::props::set_aged_signs(aged_signs);
    eo_props::signs::set_aged_signs(aged_signs);
    if aged_signs {
        features.street |= eo_render::look::AGED_SIGNS;
    }
    if streetscape_auto {
        if opt_street_switch("matte-lane-paint", true) {
            eo_render::weathering::set_matte_lane_paint(true);
        }
        if opt_street_switch("wire-light", opt_street_switch("night-photometry", true)) {
            features.wire_light = true;
        }
        if opt_street_switch("lamp-streaks", opt_street_switch("wet-surfaces", true)) {
            features.lamp_streaks = true;
        }
    }
    // (the CC0 set A uses, eo-render cc0.rs `SET_A_*`: `--roof-bitumen`, `--stucco-wear`,
    // `--asphalt-cracks`, `--leaf-litter`, `--trail-ground`, `--room-plaster`, `--smooth-trim`) opt-in in every mode, in no tier and
    // not in the play look, the last of `--<name>` / `--no-<name>` winning; set before the shaders,
    // the CC0 arrays and the material table are made, which read them
    eo_render::cc0::set_set_a(eo_render::cc0::set_a_from_args(&std::env::args().collect::<Vec<_>>()));
    // (`--subway-art`) the station's textured materials: its own CC0 sets loaded after set A's, each
    // recipe on its set's layer (a set not loaded leaves its material flat); set before the shaders
    // and the CC0 arrays are made, which read them
    eo_render::cc0::set_station_sets(world.station_textures.is_some());
    eo_render::cc0::set_gas_station_sets(world.gas_station.is_some());
    eo_render::cc0::set_vehicle_scans(args.game.vehicle_materials);
    eo_render::cc0::set_kit_scan_gaps(args.look.kit_scan_gaps); // (`--kit-scan-gaps`) before the material table
    eo_render::cc0::set_cladding_grain(features.continuous_surfaces);
    eo_render::look::set_aged_signs(args.aged_signs && world.gas_station.is_some());
    let mut uv4k_keys: Vec<String> = world
        .gas_station
        .as_ref()
        .map(|g| g.uv4k_specs().iter().map(|s| s.material_key.clone()).collect())
        .unwrap_or_default();
    if args.look.clump_sward {
        uv4k_keys.extend(
            crate::cc0_runtime::clump_sward_uv4k_specs(&world.paths.repo_root)
                .into_iter()
                .map(|s| s.material_key),
        );
    }
    if house_cycles_pbr
        && let Some(sh) = &world.stucco_house
    {
        uv4k_keys.extend(sh.uv4k_specs().iter().map(|s| s.material_key.clone()));
    }
    if let Some(items) = &world.house_items {
        uv4k_keys.extend(items.uv4k_specs.iter().map(|s| s.material_key().to_owned()));
    }
    uv4k_keys.extend(world.fittings_uv4k.iter().map(|s| s.material_key().to_owned()));
    eo_render::cc0::set_uv4k_materials(uv4k_keys);
    if eo_landmarks::fillmore_geary_detail::enabled() {
        eo_render::cc0::append_uv4k_materials(
            eo_render::cc0::FILLMORE_GEARY_UV4K_KEYS.iter().map(|s| (*s).to_string()),
        );
    }
    // Freeze after every site and UV4K source has a stable identity, before
    // resolving any table rows or compiling receiver shaders.
    if eo_render::pbr_pipeline::vt_expanded_sources() {
        eo_render::virtual_texture::freeze_city_sources_with_shared(materials.len())?;
    }
    if let Some(t) = &world.station_textures {
        let (axis, table) = t.resolve(|set| eo_render::cc0::layer_of(set));
        eprintln!("subway: {} of {} station materials textured from the CC0 sets", table.len(), t.sets().count());
        eo_render::station::set_textures(axis, table);
    }
    // (`--garage-lights`) the garages' luminaires' glow and light
    features.garage_lights = eo_kit::garages::lights();
    features.planet_ground_albedo = crate::last_switch("planet-ground-albedo").unwrap_or(false);
    features.planet_trace_finishes = crate::last_switch("planet-trace-finishes").unwrap_or(false);
    features.planet_roof_laps = crate::last_switch("planet-roof-laps").unwrap_or(false);
    // (`--npc-hero`) the hero renderer's parts (its own pipelines, the hero probe) and
    // its blocks in the shared shaders (the crowd's cull, the portrait focus): all out without them.
    let hero = if args.agents { args.npc.hero_features() } else { eo_render::people_hero::HeroPeopleFeatures::NONE };
    eo_render::people_hero::set_hero_features(hero);
    eo_render::agents::set_npc_realism(args.agents && args.npc.realism);
    features.npc_hero = hero.any_enabled();
    features.portrait_dof = hero.portrait_dof;
    eo_render::cc0_decals::set_world_decals_enabled(crate::world_decals_enabled());
    eo_render::landmarks::set_palace_walk_width(|| {
        if !args.landmarks2 || world.landmarks.is_none() { return None; }
        world.street.as_ref().and_then(|s| crate::palace_walk_width(&s.world))
    });
    eo_render::facade::set_aniso_16x(args.look.aniso_16x);
    let metalfx_supported = eo_render::metalfx::supports_device(&ctx.device);
    let mut look_opts = args.look;
    if look_opts.sky.metalfx && !metalfx_supported {
        eprintln!(
            "metalfx: off: {} ({:?}) does not support MetalFX Temporal Scaler; falling back to TSR",
            ctx.info.name, ctx.info.backend
        );
        look_opts.sky.metalfx = false;
        look_opts.sky.tsr = true;
        look_opts.sky.taa = true;
        features.metalfx = false;
        features.tsr = true;
        features.taau = true;
        features.drs = true;
    }
    eo_render::look::set_shader_features(features);
    let extra_indices = model_i + kit.index_capacity + street.index_capacity + structures.index_capacity;
    let coverage_requested = Renderer::city_coverage_requested();
    let mut startup_coverage = None;
    // Camera clusters and ray refits must agree about which vertices the host rewrites.
    let moving = moving_vertex_ranges(world);
    let cluster_set = crate::cluster_scene::prepare(
        world, args, ctx, extra_indices,
        city_start, &moving,
        coverage_requested.then_some(&mut startup_coverage),
    )?;
    eo_render::rt_scene::set_moving_vertices(moving);
    let coverage = coverage_requested.then(|| crate::cluster_scene::coverage::Coverage::new(
        startup_coverage,
        [models.object as usize, models_end, kit_end, street_end, objects.len()],
        world,
    ));
    // (`--model-lods`) the houses' items take their levels as they are streamed in
    eo_render::model_lods::reserve(if items.is_some() { models_end as u32 } else { 0 });
    let cluster_view = crate::last_switch("cluster-view") == Some(true);
    let mut r = Renderer::from_init_with_clip_views(
        ctx,
        &RendererInit {
            vertices: &world.scene.vertices,
            indices: &world.scene.indices,
            objects: &objects,
            extra_vertices: model_v + kit.vertex_capacity + street.vertex_capacity + structures.vertex_capacity, // model_v / model_i
            extra_indices,
            materials,
            groups: &groups,
            hlod_enter_m: set.hlod_enter_m,
            hlod_exit_m: set.hlod_exit_m,
            kit_layers: world.house_first_layer() as u32 + world.house_layer_count,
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
        cluster_set,
        Some(&set.materials.gltf_maps),
        cluster_view && matches!(crate::bench::shots::requested(), Some(crate::bench::shots::Mode::Clip(_))),
    )?;
    if crate::last_switch("light-samples") == Some(true) {
        let points: Vec<[f32; 2]> = match std::env::var_os("EO_LIGHT_SAMPLES") {
            Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
            None => vec![[0.5, 0.5], [0.5, 0.75], [0.25, 0.75], [0.75, 0.75]],
        };
        let samples = eo_render::light_samples::Samples::new(&ctx.device, points)?;
        r.light_samples.set(samples).map_err(|_| anyhow::anyhow!("light sampler already set"))?;
    }
    if let Some(c) = &r.cluster_draw {
        c.set_diagnostics(cluster_view);
    }
    if (streetscape_look || real_switchbacks) && street.vertex_capacity > 0 {
        r.bytes.vertex += r.attach_street_semantics(ctx, street);
    }
    let house_first_layer = world.house_first_layer();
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
        if let Ok(dims) = eo_landmarks::subway::dimensions()
            && let Ok(st) = eo_landmarks::subway::station(crate::station::STATION)
            && let Ok(b) = eo_landmarks::subway_deck::build_on_terrain(st, dims, &|x, z| world.elevation.sample(x, z).unwrap_or(0.0))
        {
            let conc_y = b.level_y.get(&-1).copied().unwrap_or(b.datum_y - 5.8) as f32;
            let roof_y = b.ceiling_y.get(&-1).copied().unwrap_or(conc_y as f64 + 4.7) as f32;
            let dropped_ceil_y = roof_y.min(conc_y + crate::station::DROPPED_CONCOURSE_M as f32);
            let origin = [b.deck.view.feet[0] as f32, b.deck.view.feet[2] as f32];
            let dir = eo_landmarks::access::dir_of(b.deck.view.heading_deg);
            let u_axis = [dir[0] as f32, dir[1] as f32];
            let v_axis = [-u_axis[1], u_axis[0]];
            let portals = b
                .openings
                .iter()
                .filter_map(|o| {
                    let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
                    for p in &o.ring {
                        let dx = p[0] as f32 - origin[0];
                        let dz = p[1] as f32 - origin[1];
                        let u = dx * u_axis[0] + dz * u_axis[1];
                        let v = dx * v_axis[0] + dz * v_axis[1];
                        u0 = u0.min(u);
                        u1 = u1.max(u);
                        v0 = v0.min(v);
                        v1 = v1.max(v);
                    }
                    (u0 <= u1 && v0 <= v1).then_some(eo_render::sky::UndergroundPortal {
                        u_min: u0,
                        u_max: u1,
                        v_min: v0,
                        v_max: v1,
                        top_y: o.top_y as f32,
                        floor_y: o.floor_y as f32,
                    })
                })
                .collect();
            r.look.sky.set_enclosure(eo_render::sky::UndergroundEnclosure {
                min: zone.min,
                max: zone.max,
                origin,
                u_axis,
                v_axis,
                datum_y: zone.datum_y,
                roof_y,
                dropped_ceil_y,
                concourse_floor_y: conc_y,
                portals,
            });
        }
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
        // (`--supermarket`) its enclosure and traced interior (`--interior-pbr`).
        let l = &sm.layout;
        r.look.interior_enclosure = eo_render::look::InteriorEnclosure::from_basis([l.origin.x, l.origin.y], [l.across.x, l.across.y], [l.back.x, l.back.y], l.floor_y, l.ceiling_y);
        if args.look.interior_pbr {
            let (rt_box, rt_lights) = supermarket_rt_interior(sm, &supermarket_shop_lights(sm));
            r.set_rt_interior(Some(rt_box), &rt_lights);
        }
    }
    let market = world.supermarket.as_ref().and(r.look.interior_enclosure);
    let mut gas_shop = None;
    let mut initial_interior_lights = collect_interior_shop_lights(world, args.look.interior_volumes, args.look.rail_lighting);
    if let Some(gs) = &world.gas_station {
        // (`--gas-station`) its canopy downlights and shop troffers in the light gather, beside
        // the market's (and the other interiors') when those are on.
        initial_interior_lights.extend(gas_station_shop_lights(gs));
        let (legacy, volume) = gas_shop_enclosure(gs, &features);
        gas_shop = volume;
        if world.supermarket.is_none() {
            r.look.interior_enclosure = legacy;
        }
    }
    if !initial_interior_lights.is_empty() {
        r.look.sky.set_shop_lights(&ctx.queue, &initial_interior_lights);
    }
    look_opts.house_cycles_pbr = house_cycles_pbr;
    r.look.set_options(&ctx.device, look_opts);
    r.set_drs_config(eo_render::drs::DrsConfig {
        target_fps: args.look.sky.drs_target_fps,
        min_scale: args.look.sky.drs_min_scale,
        ..Default::default()
    });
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
        match crate::cc0_runtime::availability(ctx).and_then(|()| {
            eo_render::cc0::check_allocation(&ctx.device.limits(), r.material_count as usize)
        }) {
            Ok(()) => {
                let checked = t.elapsed().as_secs_f64() * 1e3;
                let b = r.attach_cc0(ctx);
                r.bytes.textures += b;
                eprintln!("cc0: downloads present at {} ({checked:.0} ms to check), {:.1} MB of arrays, tables and decal buffers allocated in {:.0} ms", eo_assets::cc0::root().unwrap_or_default().display(), b as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3 - checked);
            }
            Err(e) => crate::cc0_runtime::say_unavailable(&e),
        }
    }
    // Priority 6 (`--decals-by-cause`): populate reversed-Z depth-biased Mesh Decals
    // (SFPUC storm grates, street manholes, shopfront doorway thresholds) grounded on streets.
    if eo_render::pbr_pipeline::decals_by_cause() {
        let decals = build_cause_mesh_decals(world);
        if !decals.is_empty() {
            eprintln!("mesh-decals: uploaded {} cause-driven street/doorway mesh decals", decals.len());
            r.set_mesh_decals(ctx, &decals);
        }
    }
    // (`--park-aaa-assets`) True-4K CC0 photogrammetry PBR arrays for Golden Gate Park bridges,
    // rockery, stone walls, timber, concrete, paving, and woodland ground (`@binding(38..40)`).
    // Only with the park's own assets: a hero's alpha-cut material (`--uv0-maps`) turns on
    // `park_aaa` without them, and its bindings then keep their 1x1 placeholders.
    if park_aaa_assets && ctx.bc {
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
        r.attach_grove_sources(l, &objects, crate::last_switch("grove-ovate") == Some(true));
        r.bytes.vertex += r.attach_landmark_wires(ctx, &l.wire_vertices, &l.wire_indices); // the wire members
    }
    // the sea over the terrain grid's extent (where the flat sea quad was).
    if let Some(data) = world.water.as_deref().filter(|_| args.look.water) {
        let g = &world.elevation;
        let extent = [g.meta.origin_x as f32, g.meta.origin_z as f32, g.max_x() as f32, g.max_z() as f32];
        r.attach_water(ctx, &eo_render::water::WaterInit { data, extent });
        if args.look.wave_optics && eo_render::water::uw_fx_on(eo_render::water::UW_FX_INLAND_DIVE)
            && let (Some(w), Some(lakes), Some(grid)) = (r.water.get(), world.inland_water.clone(), world.terrain_grid.clone())
        {
            w.attach_inland_dive(lakes, move |x, z| Some((grid.height(x, z)? as f32, grid.colour(x, z)?.0)));
        }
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
        // the surf strip along the mapped beaches (eo-water surf_strip, eo-render surf.rs); drawn with `--surf-strip`
        if eo_render::surf::enabled() {
            let beaches = eo_water::load_beaches(&world.paths.repo_root).unwrap_or_default();
            let strips = eo_water::surf_strip::build_strips(&data.field, &beaches);
            r.bytes.vertex += r.attach_surf(ctx, &strips);
        }
    }
    // Unified camera-local 2D liquid solver bed source (works for ocean/beaches, wet sand,
    // inland park lakes/ponds, and street/sidewalk puddles even when `--no-water` is set).
    if args.look.liquid_physics {
        let extra_bank_sdf = world.park.clone().map(|park| {
            let f: eo_render::liquid::InlandBankSdfFn = std::sync::Arc::new(move |x, z, max_d| park.lake_bank_sdf_at(x, z, max_d));
            f
        });
        if eo_render::pbr_pipeline::wet_optics() && args.look.cc0 & eo_render::cc0::RUN_DECALS != 0
            && r.cc0.decals_buffer().is_some() && let Some(street) = &world.street
        {
            r.liquid.set_inlet_source(street.world.clone());
        }
        r.attach_liquid_bed(eo_render::liquid::LiquidBedSource {
            elevation: std::sync::Arc::new(world.elevation.clone()),
            shore: world.water.as_deref().map(|w| std::sync::Arc::new(w.field.clone())),
            sea_level_y: eo_water::shoreline::SEA_LEVEL_Y as f32,
            inland_water: world.inland_water.clone(),
            extra_bank_sdf,
        });
    }
    r.bytes.textures += crate::farshore::attach(ctx, &r, world); // the far terrain
    r.bytes.vertex += crate::structures::attach(ctx, &r, world, structures_placement, structures); // the grade-separated roads' static levels (built during the load; nothing without them)
    // (`--canopy-shade`, plan LI5.4) the buildings' skyline the crowns' map nests the crowns in (props canopy_feed.rs)
    if eo_look::light_truth::light_truth().canopy_shade {
        crate::props::canopy_feed::record_city(&world.city);
    }
    // the ambient volume (`--ambient-volume`): the sky's visibility baked round the camera and over the city (lighting).
    if args.look.lighting.ambient_volume > 0 {
        let lift = eo_assets::placement::PlacementConstants::load()?.construction_lift_m;
        let inputs = eo_render::ambient::AmbientInputs::city(world.city.clone(), lift, std::sync::Arc::new(world.elevation.clone()), world.structures.clone(), world.garage_cuts.clone(), cache_dir(args), AMBIENT_THREADS);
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
    // (`--far-sun-shade`) the city's top surface and the hills round it, for the shade a low sun casts past the cascades.
    if eo_render::far_sun_shade::on() {
        let t = std::time::Instant::now();
        let baked = eo_render::skyline_field::load_or_bake(&world.city, &world.elevation, &[], cache_dir(args).as_deref(), AMBIENT_THREADS);
        let (b, n) = (baked.bounds, eo_render::far_sun_shade::NEAR_N);
        let y = (0..n * n).map(|i| baked.texel(i % n, i / n)[0]).collect();
        let near = eo_render::far_sun_shade::Heights { origin: [b.origin_x, b.origin_z], cell: b.cell_m, n, y };
        let (n, cell) = (eo_render::far_sun_shade::OUTER_N, eo_render::far_sun_shade::OUTER_CELL_M);
        let mid = [b.origin_x + 0.5 * b.extent_m(), b.origin_z + 0.5 * b.extent_m()];
        let origin = [mid[0] - 0.5 * cell * n as f64, mid[1] - 0.5 * cell * n as f64];
        let (s, hs) = (eo_data::groundscale::scale(), eo_data::groundscale::height_scale());
        let y = (0..n * n)
            .map(|i| {
                let (x, z) = (origin[0] + (i % n) as f64 * cell + 0.5 * cell, origin[1] + (i / n) as f64 * cell + 0.5 * cell);
                world.farshore.as_deref().map_or_else(|| world.elevation.ground(x, z), |f| f.sample_game(x, z, s, hs)).max(eo_data::SEA_LEVEL_Y) as f32
            })
            .collect();
        eo_render::far_sun_shade::set_heights(near, eo_render::far_sun_shade::Heights { origin, cell, n, y });
        eprintln!("far sun shade: the height maps in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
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
    // (`--interior-volumes`) Register multi-volume interior lighting descriptors (`lx_interiors`)
    // and parallax-corrected local reflection cubemap probe boxes across Bay Market, Embarcadero
    // Station, and upgraded landmarks (zero outdoor `medium` cost when `interior_volumes` is off).
    let mut house_volumes = None;
    if args.look.interior_volumes {
        let mut vols = collect_interior_volumes(
            market, gas_shop, world.station.as_ref().and_then(|s| s.lights_spec()), world.landmarks.is_some(),
        );
        if let Some(v) = world.stucco_house.as_ref().and_then(|h| h.volume) {
            // (`--interior-light`) the whole list goes on: the table's choice is made by the eye
            if !eo_render::room_base::asked() && vols.len() >= eo_render::interior_volumes::MAX_INTERIOR_VOLUMES {
                vols.pop();
            }
            vols.push(v);
        }
        if eo_render::rooms_traced_light::asked()
            && let Some(v) = world.house.as_ref().and_then(|h| h.interior_volume())
        {
            // (`--interior-light`) the whole list goes on: the table's choice is made by the eye
            if !eo_render::room_base::asked() && vols.len() >= eo_render::interior_volumes::MAX_INTERIOR_VOLUMES {
                vols.pop();
            }
            vols.push(v);
        }
        let probes = collect_interior_probes(world);
        if !vols.is_empty() {
            r.set_interior_volumes(&ctx.queue, &vols);
        }
        if !probes.is_empty() {
            r.add_interior_probes(&probes);
        }
        let n_shadow = initial_interior_lights.iter().filter(|l| eo_render::shop_lights::is_shadowed_interior(l)).count();
        eprintln!(
            "interior volumes: {} volumes, {} local cubemap probes, {} practicals ({} shadow heroes)",
            vols.len(),
            probes.len(),
            initial_interior_lights.len(),
            n_shadow,
        );
        // (`--interior-light`) more rooms than the table holds are chosen as the eye moves
        let chosen = eo_render::room_base::asked() && vols.len() > eo_render::interior_volumes::MAX_INTERIOR_VOLUMES;
        house_volumes = (world.house_items.is_some() || chosen || eo_render::room_base::asked()).then(|| {
            let mut volumes = crate::house_light::HouseVolumes::new(vols);
            volumes.fixed = world.house.as_ref().map_or_else(Vec::new, |h| h.window_openings());
            volumes
        });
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
        let fallback_count = lamps.len();
        // (`--city-lights`) obstruction lamps on every building over 46 m
        if eo_render::far_wear::city_lights() {
            let mut beacons = Vec::new();
            for (i, b) in world.city.buildings.iter().enumerate() {
                let ring: Vec<[f64; 2]> = b.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
                if b.height <= 45.7 || ring.len() < 3 {
                    continue;
                }
                // only the outer and highest of a group carry lamps (FAA): none where a
                // taller building stands within 150 m, unless it is over 150 m itself
                let (x, z) = (ring[0][0], ring[0][1]);
                let shielded = b.height <= 150.0
                    && world.city.buildings.iter().any(|o| o.height > b.height && o.points.len() >= 2 && (o.points[0] - x).hypot(o.points[1] - z) < 150.0);
                if shielded {
                    continue;
                }
                let base = ring.iter().map(|p| world.elevation.ground(p[0], p[1])).fold(f64::MAX, f64::min);
                beacons.extend(eo_landmarks::lights::tower_beacons(&ring, base, f64::from(b.height), (i as f64 * 0.618).fract()));
            }
            lamps.splice(0..0, eo_render::landmarks::sky_lamps(&beacons));
        }
        // the landmarks' lights in the same gather, first so the cap
        // keeps them (none: the JS bridges and pier carry no lights).
        if let Some(l) = &world.landmarks {
            let sky_eligible: Vec<eo_landmarks::LandmarkLight> = l
                .lights
                .iter()
                .copied()
                .filter(|ll| !crate::fillmore_geary::is_recessed_bridge_downlight(ll))
                .collect();
            lamps.splice(0..0, eo_render::landmarks::sky_lamps(&sky_eligible));
            if args.look.interior_volumes {
                let dusk_interior: Vec<eo_landmarks::LandmarkLight> = eo_landmarks::lights::all_landmark_interior_lights()
                    .into_iter()
                    .filter(|ll| !ll.covered_road)
                    .collect();
                if !dusk_interior.is_empty() {
                    lamps.splice(0..0, eo_render::landmarks::sky_lamps(&dusk_interior));
                }
            }
        }
        if args.shader_lab {
            lamps.splice(0..0, crate::shader_lab::lamps(crate::shader_lab::center()));
        }
        let registered = lamps.len() - fallback_count;
        let n = r.look.sky.set_lamps_with_registered_prefix(&ctx.queue, &lamps, registered);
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
            // (`--lamp-white-balance`, natural_sky.rs) the far lamps' records take the balance
            // the near lamps' gather does (at launch: their colours are written once).
            let far = far_lamps.as_deref().unwrap_or(&lamps);
            let gains = eo_render::natural_sky::lamp_gains();
            let balanced: Option<Vec<_>> = (gains[3] > 0.0).then(|| far.iter().map(|l| eo_sky::lights::LampLight { color: eo_render::natural_sky::balanced(l.color, gains), ..*l }).collect());
            // (`--far-shore-lights`) the far land's lamps, into the same buffer
            eo_render::far_shore_lights::prepare(world.farshore.as_deref(), |c| if gains[3] > 0.0 { eo_render::natural_sky::balanced(c, gains) } else { c });
            r.bytes.draws += r.attach_far_lights(ctx, balanced.as_deref().unwrap_or(far)); // stage 3, the same lamps far away
            if eo_render::far_cars::on() {
                r.bytes.draws += r.attach_far_cars(ctx, &crate::far_traffic::lanes(world)); // (`--far-car-lights`)
            }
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
    } else if args.shader_lab {
        let lamps = crate::shader_lab::lamps(crate::shader_lab::center());
        r.look.sky.set_lamps_with_registered_prefix(&ctx.queue, &lamps, lamps.len());
    }
    // stage 4, the distant trees' pipeline and buffer; the list (gathered on
    // the load's own thread) is written in by `ModelRuntime::pump` when it is ready.
    let park_crowns = world.park.as_ref().filter(|p| args.park_crown_views && p.has_survey()).map_or(0, |p| p.survey_trees().count() as u32);
    if (world.hlod.is_some() || args.cove_detail || park_crowns > 0) && world.hlod_trees.is_some() {
        r.bytes.draws += r.attach_far_trees_for_park(ctx, park_crowns);
    }
    // Offscreen target. Windows replace the capture peak with their live reading before drawing.
    if args.hdr && format == crate::display::HDR_FORMAT {
        r.look.set_display_headroom(crate::display::CAPTURE_HEADROOM);
    }
    let stucco_house_light_base = world.stucco_house.as_ref().map(|_| {
        world.supermarket.as_ref().map_or(0u32, |sm| supermarket_shop_lights(sm).len() as u32)
    });
    let shop_lights = ShopLightRegistration::new(features.source_lighting, initial_interior_lights);
    let camera_model_pages = r.cluster_draw.as_ref().is_some_and(|d| d.model_pages_enabled());
    Ok((r, Bases { models, camera_model_pages, kit, street, model_arena, kit_near, far_layer, structures, structures_placement, stucco_house_light_base, shop_lights, coverage, items: item_base, house_volumes }))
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

// The initial upload owns the explicit emitters. Cached windows and
// streamed garage lists each replace only their own part of a snapshot.
struct ShopLightRegistration {
    explicit: Option<Vec<GpuShopLight>>,
    windows: Option<Vec<GpuShopLight>>,
    garages: Vec<GpuShopLight>,
    /// The streamed houses' lamps that are on.
    lamps: Vec<GpuShopLight>,
    /// (`--interior-light`) the ceiling lamps of the open houses with no fixed plan.
    open_lamps: Vec<GpuShopLight>,
    /// (`--interior-light`) the lamps of what moves: boats' cabins and rail cars.
    moving: Vec<GpuShopLight>,
    /// (`--front-fittings`) the resident near packs' porch lamps.
    porch: Vec<GpuShopLight>,
}

impl ShopLightRegistration {
    fn new(source_lighting: bool, initial: Vec<GpuShopLight>) -> Self {
        Self { explicit: source_lighting.then_some(initial), windows: None, garages: vec![], lamps: vec![], open_lamps: vec![], moving: vec![], porch: vec![] }
    }

    /// Compare the resolved plan emitters before concatenating windows,
    /// garages and moving lights. A switched-off lamp leaves this list.
    fn set_plan_lamps(&mut self, lamps: Vec<GpuShopLight>) -> bool {
        if self.lamps == lamps {
            return false;
        }
        self.lamps = lamps;
        true
    }

    fn set_windows(&mut self, mut windows: Vec<GpuShopLight>, legacy_prefix: impl FnOnce(&mut Vec<GpuShopLight>)) {
        if self.explicit.is_none() {
            legacy_prefix(&mut windows);
        }
        self.windows = Some(windows);
    }

    fn snapshot(&self, legacy_interior: impl FnOnce() -> Vec<GpuShopLight>) -> Vec<GpuShopLight> {
        let mut all = if let Some(explicit) = &self.explicit {
            let windows = self.windows.as_deref().unwrap_or_default();
            let mut out = Vec::with_capacity(explicit.len() + windows.len() + self.garages.len());
            out.extend_from_slice(explicit);
            out.extend_from_slice(windows);
            out
        } else {
            self.windows.clone().unwrap_or_else(legacy_interior)
        };
        all.extend_from_slice(&self.garages);
        all.extend_from_slice(&self.lamps);
        all.extend_from_slice(&self.open_lamps);
        all.extend_from_slice(&self.moving);
        all.extend_from_slice(&self.porch);
        all
    }
}

pub struct ModelRuntime {
    pub(crate) plant_motion: crate::park_aaa_assets::motion::Motion,
    pub(crate) window_screens: std::sync::Arc<[crate::window_screen::Pane]>,
    /// every Blender building's model state (both modes), and
    /// whether the view gates them (else all load at start, as before).
    pub model_state: Vec<ModelState>,
    /// Requested clip placements only. Empty for normal gameplay.
    pub(crate) tracked_uploads: std::collections::BTreeSet<String>,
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
    /// city is there (None without the switch or once handed over).
    garage_rx: Option<std::sync::mpsc::Receiver<Vec<GpuShopLight>>>,
    interior_volumes: bool,
    rail_lighting: bool,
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
    pub(crate) ground_priority: Option<[u32; 2]>,
    pub(crate) surveyed_turf: bool,
    /// Tiles covered by `StreetSet` (those tiles pack world decals inside `cc0_decals::place`);
    /// world-decal-only tiles (e.g. over-water bridge main spans) stream via `world_decal_slots`.
    street_tile_keys: std::collections::HashSet<(i32, i32)>,
    world_decal_slots: [Option<(i32, i32)>; eo_render::cc0::SLOTS as usize],
    /// Offset of `world.stucco_house.lights` inside `Sky`'s `shops` storage buffer.
    pub stucco_house_light_base: Option<u32>,
    /// The items of the walk-in houses near the player.
    pub items: Option<crate::house_items::ItemStream>,
    /// (`--front-fittings`) the kit's lamp count last handed to the sky.
    fit_light_generation: u64,
    /// (`--interior-light`) the open houses and the quarter hour their lamps were set for.
    open_lamps_for: (Vec<u32>, i64),
    /// Incremented whenever `Sky::set_shop_lights` replaces the buffer so interactive toggles re-apply.
    pub shop_lights_generation: u64,
}

/// (`--world-decals`) a world-decal-only tile's upload, on bit 63. The structures' near packs
/// (`--structures`) own bit 56 alone (eo-render structures.rs `is_structures_tag`): a world-decal
/// tag there was read as one of their tiles when it finished or was cancelled. The other
/// streams use bits 57-62.
const TAG_WORLD_DECALS: u64 = 1 << 63;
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

/// (`--shop-light`, `--neon-lights`) How this run uses the shop lights' cache:
/// `<cache>/shop-lights/` (none with `--no-cache`), read unless `--no-shop-light-cache`.
pub fn shop_light_cache(args: &Args) -> eo_render::shop_light_cache::CacheUse {
    eo_render::shop_light_cache::CacheUse { dir: cache_dir(args), read: args.shop_light_cache }
}

/// Clone a `KitSet` pointing its `streets` handle at `StreetWorld::far_surface_world()`
/// so city-wide far sweeps (HLOD far districts & cells, city-wide shop-light placement)
/// use the fast default street surface under `--streetscape` unless `--streetscape-far-lod`
/// is set. Returns `Arc::clone(kit)` unchanged when `--streetscape` is off or `--streetscape-far-lod` is on.
pub fn far_kit_set(kit: &std::sync::Arc<eo_render::kit::KitSet>) -> std::sync::Arc<eo_render::kit::KitSet> {
    let Some(sw) = &kit.streets else {
        return std::sync::Arc::clone(kit);
    };
    if !sw.o.streetscape || eo_street::options::streetscape_far_lod() {
        return std::sync::Arc::clone(kit);
    }
    let far_sw = sw.far_surface_world();
    std::sync::Arc::new(eo_render::kit::KitSet {
        tiles: kit
            .tiles
            .iter()
            .map(|t| eo_render::kit::KitTile {
                key: t.key,
                buildings: t.buildings.clone(),
                group_first: t.group_first,
                min: t.min,
                max: t.max,
            })
            .collect(),
        tile_of_key: kit.tile_of_key.clone(),
        building_group: kit.building_group.clone(),
        group_base: kit.group_base,
        groups: kit.groups.clone(),
        base_y: kit.base_y.clone(),
        palette_base: kit.palette_base,
        palette: kit.palette.clone(),
        palette_index: kit.palette_index.clone(),
        palette_glass: kit.palette_glass.clone(),
        buildings: kit.buildings,
        excluded: kit.excluded,
        streets: Some(far_sw),
    })
}

/// (`--shop-light`, `--neon-lights`) Place the shop windows' & neon signs' lights at `(level, neon)`
/// on a thread of their own as soon as the planner's city arrives on `city`, which is handed
/// on unchanged (the first receiver); the lights arrive on the second. The
/// load starts it the moment the city is spawned (main.rs `load_world`), so
/// the placement runs beside the rest of the load, not after the renderer.
/// A placement for the same inputs is read from `cache` instead
/// (eo-render shop_light_cache.rs), and one placed here is written to it.
pub fn spawn_shop_lights(city: KitCityRx, set: std::sync::Arc<eo_render::kit::KitSet>, level: u8, neon: bool, cache: eo_render::shop_light_cache::CacheUse) -> (KitCityRx, std::sync::mpsc::Receiver<ShopLights>) {
    let (city_tx, city_out) = std::sync::mpsc::channel();
    let (tx, out) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        eo_render::hitch::worker_started();
        let Ok(r) = city.recv() else { return };
        let kc = r.as_ref().ok().map(|(kc, key)| (kc.clone(), key.clone()));
        let _ = city_tx.send(r);
        let Some((kc, kit_key)) = kc else { return };
        let (placed, source) = eo_render::shop_light_cache::load_or_build(&kc, &set, &kit_key, level, neon, SHOP_LIGHT_THREADS, &cache);
        let st = &placed.stats;
        let from = match source {
            eo_render::shop_light_cache::Source::Built => "",
            eo_render::shop_light_cache::Source::Cache => "from the cache ",
        };
        eprintln!(
            "shop lights: level {level} (neon={neon}), {} lights ({} neon signs) in {} shop windows of {} shops in {} buildings ({} with a retail ground planned) {from}in {:.0} ms; by kind {:?}; vacant {} ({} boarded, {} with a work light)",
            st.lights, st.neon_lights, st.bays, st.shops, st.with_bays, st.planned, st.ms, st.by_kind, st.vacant, st.boarded, st.work_lit
        );
        let _ = tx.send((placed.lights, placed.table));
    });
    (city_out, out)
}

impl ModelRuntime {
    pub(crate) fn exchange_view_hold(&mut self, other: &mut eo_render::view_detail::ViewHold<usize>) {
        std::mem::swap(&mut self.model_hold, other);
    }

    pub(crate) fn tracked_upload(
        &self, renderer: &eo_render::Renderer, building: &eo_render::authored::AuthoredBuilding,
    ) -> Option<serde_json::Value> {
        self.tracked_uploads.contains(&building.id).then_some(())?;
        let object = self.bases.models.object.checked_add(building.slot.object_offset)?;
        renderer.tracked_model_upload(building, object)
    }

    pub fn start(world: &mut World, args: &Args, bases: Bases, camera: Vec3, process_start: Instant) -> Self {
        Self::start_with_prefetch(world, args, bases, camera, process_start, false)
    }

    fn authored_streamer(world: &World, args: &Args, bases: &Bases, camera: Vec3) -> Option<Streamer> {
        (!world.authored.buildings.is_empty()).then(|| {
            Streamer::start_with_camera(
                world.authored.clone(),
                world.paths.repo_root.clone(),
                cache_dir(args),
                bases.models,
                camera,
                args.stream_radius,
                args.stream_threads,
                args.perf.view_detail.enabled,
                bases.camera_model_pages,
            )
        })
    }

    /// The ungated streamer immediately cooks the entire authored set.
    /// Start it only once ordinary pumps can consume those results.
    pub(crate) fn resume_authored(&mut self, world: &World, args: &Args, camera: Vec3) {
        if self.streamer.is_none() {
            self.streamer = Self::authored_streamer(world, args, &self.bases, camera);
        }
    }

    pub(crate) fn start_with_prefetch(
        world: &mut World, args: &Args, bases: Bases, camera: Vec3, process_start: Instant, prefetch: bool,
    ) -> Self {
        let gated = args.perf.view_detail.enabled;
        let streamer = if prefetch && !gated {
            None
        } else {
            Self::authored_streamer(world, args, &bases, camera)
        };
        // the planner's city goes to the kit's streamer and the far layer's
        // (only when the renderer attached the far layer's GPU side).
        // (and, `--shop-light`, to the shop windows' lights' placement)
        let want_hlod = world.hlod.is_some() && bases.far_layer;
        // (`--shop-light`, `--neon-lights`) placed during the load (`World::shop_lights`) when `(level, neon)` matches this run's, else from here.
        let shop_key = (args.look.sky.shop_light, args.look.sky.neon_lights);
        let early_shops = world.shop_lights.take().filter(|(k, _)| *k == shop_key).map(|(_, rx)| rx);
        let want_shops = early_shops.is_none() && (shop_key.0 > 0 || shop_key.1) && world.kit.is_some();
        // (`--garage-lights`) the garages' luminaires, planned from the kit city
        // (`--interior-light`) and their decks are rooms, lamps or none
        let want_garages = (eo_kit::garages::lights() || eo_render::room_base::asked()) && world.kit.is_some();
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
                if eo_render::room_base::asked() {
                    let rooms = eo_render::garage_lights::rooms(&kc, &set);
                    eprintln!("garage rooms: {} decks", rooms.len());
                    eo_render::room_base::set_moving("garages", rooms);
                }
                let lights = eo_render::garage_lights::shop_entries(&kc, &set);
                eprintln!("garage lights: {} luminaires in {:.1} s", lights.len(), t.elapsed().as_secs_f64());
                let _ = tx.send(lights);
            });
            out
        });
        let shop_rx = early_shops.or_else(|| shop_city_rx.zip(world.kit.clone()).map(|(rx, set)| spawn_shop_lights(rx, far_kit_set(&set), shop_key.0, shop_key.1, shop_light_cache(args)).1));
        let hlod = match (&world.hlod, &world.kit, hlod_city_rx) {
            (Some(set), Some(kit), Some(rx)) => {
                let opts = eo_render::hlod::HlodOptions::from_env();
                opts.on.then(|| {
                    eo_render::hlod::HlodRuntime::start(
                        eo_render::hlod::HlodInputs {
                            set: set.clone(),
                            kit: far_kit_set(kit),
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
            // (`--shared-kit-room`) the same room, not cut in two
            if eo_render::kit::shared_room_asked() {
                k.share_room();
            } else {
                k.split_near(n.0, n.1, n.2);
            }
        }
        let street_tile_keys: std::collections::HashSet<(i32, i32)> = world
            .street
            .as_ref()
            .map(|s| s.tiles.iter().map(|t| t.key).collect())
            .unwrap_or_default();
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
        let stucco_house_light_base = bases.stucco_house_light_base;
        let model_gated = gated && streamer.is_some();
        let items = world.house_items.clone().filter(|_| kit.is_some()).zip(bases.items).map(|(i, base)| crate::house_items::ItemStream::new(i, base));
        Self {
            plant_motion: crate::park_aaa_assets::motion::Motion::new(world.imported_plants.clone()),
            window_screens: world.window_screens.clone(),
            items,
            fit_light_generation: 0,
            open_lamps_for: (vec![], 0),
            model_state: vec![ModelState::Absent; world.authored.buildings.len()],
            tracked_uploads: Default::default(),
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
            interior_volumes: args.look.interior_volumes,
            rail_lighting: args.look.rail_lighting,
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
            ground_priority: None,
            surveyed_turf: false,
            street_tile_keys,
            world_decal_slots: [None; eo_render::cc0::SLOTS as usize],
            stucco_house_light_base,
            shop_lights_generation: 0,
        }
    }

    pub(crate) fn report_city_coverage(&self, world: &World, renderer: &Renderer, eye: Vec3, frame_id: u64) {
        if let Some(coverage) = &self.bases.coverage {
            coverage.frame(world, renderer, eye, frame_id);
        }
    }

    /// The doors that stand open, which let daylight into their houses.
    pub fn set_open_doors(&mut self, hi: Option<&crate::house_interact::HouseInteraction>, doors: Option<&crate::kit_doors::KitDoors>) {
        if let Some(v) = &mut self.bases.house_volumes {
            v.set_open(hi.map_or_else(Vec::new, |h| h.open_exits()), doors.map_or_else(Vec::new, |d| d.open_fronts()));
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
    pub fn pump(&mut self, ctx: &GpuContext, renderer: &Renderer, world: &World, view: &eo_render::camera::Camera) -> Result<PumpFrame> {
        self.pump_frame(ctx, renderer, world, view.eye, Some(view))
    }

    /// Settle or flush packs at an auxiliary position without submitting
    /// visibility feedback from a different camera.
    pub fn pump_at(&mut self, ctx: &GpuContext, renderer: &Renderer, world: &World, eye: Vec3) -> Result<PumpFrame> {
        self.pump_frame(ctx, renderer, world, eye, None)
    }

    fn pump_frame(&mut self, ctx: &GpuContext, renderer: &Renderer, world: &World, cam: Vec3,
        view: Option<&eo_render::camera::Camera>,
    ) -> Result<PumpFrame> {
        let t = Instant::now();
        if view.is_some() {
            self.plant_motion.update(cam, renderer, &ctx.queue);
        }
        if let (Some(draw), Some(view)) = (&renderer.cluster_draw, view) {
            draw.discover_city(&world.scene.objects, world.landmarks.as_deref(), view);
        }
        // the load's street tiles held until streaming first settles (startup.rs `hold_street_tiles`).
        if crate::startup::street_tiles_held() {
            crate::startup::release_street_tiles(self.settled());
        }
        // (`--shop-light`) the shop windows' lights, once placed: to the sky's light gather.
        let mut lights_changed = false;
        if let Some(rx) = &self.shop_rx {
            if let Ok((lights, fronts)) = rx.try_recv() {
                self.bases.shop_lights.set_windows(lights, |windows| {
                    let interior = collect_interior_shop_lights(world, self.interior_volumes, self.rail_lighting);
                    if !interior.is_empty() {
                        windows.splice(0..0, interior);
                    }
                    if let Some(gs) = &world.gas_station {
                        windows.splice(0..0, gas_station_shop_lights(gs));
                    }
                });
                lights_changed = true;
                renderer.look.set_shop_fronts(eo_render::shop_lights::fronts_buffer(&ctx.device, &ctx.queue, &fronts).as_ref()); // (stage N2) the shops' rooms
                self.shop_rx = None;
            }
        }
        // (`--garage-lights`) the garages' luminaires, once planned: after the shops' in the same list
        if let Some(rx) = &self.garage_rx {
            if let Ok(lights) = rx.try_recv() {
                self.bases.shop_lights.garages = lights;
                lights_changed = true;
                self.garage_rx = None;
            }
        }
        let plan_lamps_changed = if self.kit_ready
            && let Some(items) = &mut self.items
            && let Some(kit) = &self.kit
        {
            let lamps = items.pump(renderer, &ctx.queue, &world.authored, &mut self.uploads, kit, cam, view.map_or(Vec3::ZERO, |v| v.forward()));
            self.bases.shop_lights.set_plan_lamps(lamps)
        } else {
            false
        };
        // (`--interior-light`) the ceiling lamps of the open houses follow the hour
        if let Some(items) = &self.items
            && eo_render::room_base::asked()
        {
            let hour = renderer.look.time_of_day();
            let mut houses: Vec<_> = items.open_houses().to_vec();
            houses.sort_by_key(|e| e.building);
            let now = (houses.iter().map(|e| e.building).collect::<Vec<_>>(), (hour * 4.0).floor() as i64);
            if now != self.open_lamps_for {
                self.open_lamps_for = now;
                self.bases.shop_lights.open_lamps = houses.iter().flat_map(|e| eo_render::room_base::house_lamps(e.building, &e.interior, hour)).collect();
                lights_changed = true;
            }
        }
        // (`--interior-light`) the cabins' and cars' lamps go where they go
        if eo_render::room_base::asked() {
            let now = eo_render::room_base::moving_lamps();
            if bytemuck::cast_slice::<_, u8>(&now) != bytemuck::cast_slice::<_, u8>(&self.bases.shop_lights.moving) {
                self.bases.shop_lights.moving = now;
                lights_changed = true;
            }
        }
        if let (Some(items), Some(kit)) = (&self.items, &mut self.kit) {
            kit.show_rooms(renderer, &ctx.queue, |building| items.shown(building));
        }
        if let Some(volumes) = &mut self.bases.house_volumes
            && let Some(table) = {
                let (houses, open) = self.items.as_ref().map_or((&[][..], &[][..]), |i| (i.houses(), i.open_houses()));
                volumes.update(houses, open, cam, |_, _| false)
            }
        {
            renderer.set_interior_volumes(&ctx.queue, &table);
        }
        if let Some(kit) = &self.kit
            && kit.fit_light_generation != self.fit_light_generation
        {
            self.fit_light_generation = kit.fit_light_generation;
            self.bases.shop_lights.porch = kit.fit_lights();
            lights_changed = true;
        }
        if lights_changed || plan_lamps_changed {
            let all = self.bases.shop_lights.snapshot(|| {
                let mut lights = collect_interior_shop_lights(world, self.interior_volumes, self.rail_lighting);
                if self.interior_volumes && (eo_render::look::shader_features().enclosed_light || eo_render::room_base::asked())
                    && let Some(gs) = &world.gas_station
                {
                    lights.extend(gas_station_shop_lights(gs));
                }
                lights
            });
            renderer.look.sky.set_streamed_shop_lights(&ctx.queue, &all, plan_lamps_changed);
            self.stucco_house_light_base = world.stucco_house.as_ref().map(|_| {
                let mut base = 0u32;
                if self.bases.shop_lights.explicit.is_none() && self.bases.shop_lights.windows.is_some()
                    && let Some(gs) = &world.gas_station
                {
                    base += gas_station_shop_lights(gs).len() as u32;
                }
                if let Some(sm) = &world.supermarket {
                    base += supermarket_shop_lights(sm).len() as u32;
                }
                base
            });
            self.shop_lights_generation = self.shop_lights_generation.wrapping_add(1);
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
        self.poll_kit_maps(renderer, false)?;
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
                        if let Some(draw) = &renderer.cluster_draw {
                            draw.queue_model_for_scene(base_o, &mut up, base_v, base_i, renderer.rt_scene());
                        }
                        renderer.queue_model_panes(
                            ArenaBase { object: base_o, vertex: base_v, index: base_i },
                            &up.objects, &up.vertices, &up.indices,
                        );
                        // The camera has already checked its worker signatures.
                        // Ordinary clips can still observe a requested placement.
                        let tracked = self.tracked_uploads.contains(&b.id);
                        if tracked || renderer.cluster_draw.is_some() {
                            renderer.queue_secondary_model(b, &up, base_o, base_v, base_i, tracked);
                        }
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
        if renderer.cc0.attached()
            && eo_render::cc0_decals::world_decals_enabled()
            && eo_render::cc0_decals::world_decal_count() > 0
        {
            self.update_world_decal_tiles(cam);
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
        self.poll_cc0(ctx, renderer, world);
        let up_span = hitch::span(hitch::Phase::Uploads); // hitch
        let (st, done): (PumpStats, Vec<u64>) = self.uploads.pump(renderer, &ctx.queue);
        drop(up_span); // hitch
        let _after_span = hitch::span(hitch::Phase::AfterPump); // hitch
        self.after_material_uploads(&done);
        if let Some(items) = &mut self.items {
            items.done(&done);
        }
        for &tag in &done {
            if tag & TAG_MODEL != 0 && tag & eo_render::kit::TAG_KIT == 0 && tag & eo_render::street::TAG_STREET == 0 {
                self.models_in_queue -= 1;
                self.stats.resident += 1;
                // resident (the job wrote its objects and the ready word).
                let i = (tag & 0xffff_ffff) as usize;
                if let Some(b) = world.authored.buildings.get(i) {
                    self.model_state[i] = ModelState::Resident;
                    let object = self.bases.models.object + b.slot.object_offset;
                    renderer.publish_secondary_model(object, self.tracked_uploads.contains(&b.id));
                    if let Some(draw) = &renderer.cluster_draw {
                        draw.model_resident_in_scene(object, renderer.rt_scene());
                    }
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

    fn poll_kit_maps(&mut self, renderer: &Renderer, strict: bool) -> Result<()> {
        if !self.kit_queued {
            match &self.kit_rx {
                None => {
                    self.kit_queued = true;
                    self.kit_ready = true;
                }
                Some(rx) => {
                    let received = match rx.try_recv() {
                        Ok(result) => Some(result),
                        Err(std::sync::mpsc::TryRecvError::Disconnected) if strict => {
                            anyhow::bail!("material prefetch: kit bake worker disconnected");
                        }
                        Err(_) => None,
                    };
                    if let Some(r) = received {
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
        Ok(())
    }

    fn poll_cc0(&mut self, ctx: &GpuContext, renderer: &Renderer, world: &World) {
        // cooked sets into the queue (two at a time), the tables once every layer is on the GPU.
        if self.cc0.is_none() && renderer.cc0.attached() {
            let mut uv4k: Vec<crate::cc0_runtime::Uv4kSpec> = world
                .gas_station
                .as_ref()
                .map(|g| {
                    g.uv4k_specs()
                        .iter()
                        .cloned()
                        .map(crate::cc0_runtime::Uv4kSpec::Asset)
                        .collect()
                })
                .unwrap_or_default();
            if eo_render::look::shader_features().clump_sward {
                uv4k.extend(crate::cc0_runtime::sward_inputs(
                    &world.paths.repo_root, self.surveyed_turf,
                ));
            }
            if eo_render::look::shader_features().house_cycles_pbr
                && let Some(sh) = &world.stucco_house
            {
                uv4k.extend(
                    sh.uv4k_specs()
                        .iter()
                        .cloned()
                        .map(crate::cc0_runtime::Uv4kSpec::Glb),
                );
            }
            if let Some(items) = &world.house_items {
                uv4k.extend(items.uv4k_specs.iter().cloned());
            }
            uv4k.extend(world.fittings_uv4k.iter().cloned());
            self.cc0 = Some(crate::cc0_runtime::Cc0Runtime::start(self.cc0_cache.clone(), self.started, uv4k,
                self.ground_priority.filter(|_| renderer.cc0.options() & eo_render::cc0::RUN_GROUND != 0),
            ));
        }
        if let Some(c) = &mut self.cc0 {
            // Without a kit bake there is no kit layer to match (an empty list).
            let km: Option<&[[f32; 3]]> = if self.kit_rx.is_none() { Some(&[]) } else { self.kit_means.as_deref() };
            c.pump(renderer, &ctx.queue, &mut self.uploads, &world.authored.materials, km);
        }
    }

    fn after_material_uploads(&mut self, done: &[u64]) {
        if let Some(c) = &mut self.cc0 {
            c.after_pump(done);
        }
        if done.contains(&TAG_TEXTURES) {
            self.kit_ready = true;
            self.stats.kit_ready_at_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// Before the initial play pose is installed, fill only the shared
    /// material sources. Use the same queue, upload budget, completion tags
    /// and kit/CC0 workers as the normal play pump.
    pub(crate) fn prefetch_materials_pump(
        &mut self, ctx: &GpuContext, renderer: &Renderer, world: &World,
    ) -> Result<PumpStats> {
        let material_tag = |tag: u64| tag == TAG_TEXTURES
            || (tag & crate::cc0_runtime::TAG_CC0 != 0 && tag >> 58 == 0);
        anyhow::ensure!(self.uploads.pending_tags().all(material_tag), "material prefetch found a non-material upload");
        self.poll_kit_maps(renderer, true)?;
        self.poll_cc0(ctx, renderer, world);
        // Prevent a large play budget from accumulating across a whole
        // startup fence interval. Keep the shared queue's VT arbitration.
        let play_budget = self.uploads.budget;
        self.uploads.budget = play_budget.min(4 << 20);
        let (stats, done) = self.uploads.pump(renderer, &ctx.queue);
        self.uploads.budget = play_budget;
        anyhow::ensure!(done.iter().copied().all(material_tag), "material prefetch received a non-material completion");
        self.after_material_uploads(&done);
        self.stats.bytes_uploaded += stats.bytes;
        Ok(stats)
    }

    pub(crate) fn kit_maps_ready(&self) -> bool {
        self.kit_ready
    }

    /// Stream world-decal-only tiles (e.g. Golden Gate Bridge & Bay Bridge main spans over water,
    /// where `StreetSet` has no street spans) into the shared `cc0_grid` / `cc0_decals` buffers.
    fn update_world_decal_tiles(&mut self, cam: Vec3) {
        let tile = eo_street::STREET_TILE_M as f32;
        let cx = (cam.x / tile).floor() as i32;
        let cz = (cam.z / tile).floor() as i32;
        // Release local slot tracking once a world-decal-only tile moves > 3 tiles away so
        // returning to it later cleanly re-uploads if a street tile reused that toroidal slot.
        for slot in &mut self.world_decal_slots {
            if let Some(k) = *slot
                && (k.0 - cx).abs().max((k.1 - cz).abs()) > 3
            {
                *slot = None;
            }
        }
        for dz in -2..=2 {
            for dx in -2..=2 {
                let key = (cx + dx, cz + dz);
                if self.street_tile_keys.contains(&key) || !eo_render::cc0_decals::has_world_decals_in_tile(key) {
                    continue;
                }
                let slot = eo_render::cc0::slot_of(key) as usize;
                if self.world_decal_slots[slot] == Some(key) {
                    continue;
                }
                let Some(d) = eo_render::cc0_decals::pack_world_only(key) else { continue };
                let s = slot as u32;
                let mut bulk = vec![
                    Write {
                        target: Target::Cc0Decals,
                        offset: eo_render::cc0::decals_offset(s),
                        data: Data::Bytes(bytemuck::cast_slice(&d.records).to_vec()),
                    },
                    Write {
                        target: Target::Cc0Grid,
                        offset: eo_render::cc0::cells_offset(s),
                        data: Data::Bytes(bytemuck::cast_slice(&d.cells).to_vec()),
                    },
                ];
                if eo_render::cc0::LIFE_CELLS.load(Ordering::Relaxed) {
                    let empty_life = vec![[0xffff_ffffu32; 4]; eo_render::cc0_decals::CELLS * eo_render::cc0_decals::CELLS];
                    bulk.push(Write {
                        target: Target::Cc0Grid,
                        offset: eo_render::cc0::life_cells_offset(s),
                        data: Data::Bytes(bytemuck::cast_slice(&empty_life).to_vec()),
                    });
                }
                let finish = vec![Write {
                    target: Target::Cc0Grid,
                    offset: eo_render::cc0::header_offset(s),
                    data: Data::Words(eo_render::cc0::header(key, d.count as u32).to_vec()),
                }];
                self.uploads.push(Job::new(TAG_WORLD_DECALS | slot as u64, bulk, finish));
                self.world_decal_slots[slot] = Some(key);
            }
        }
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
        !self.items.as_ref().is_some_and(|i| i.busy()) && self.model_state.iter().all(|s| !matches!(s, ModelState::Requested | ModelState::Queued)) && self.streamer.as_ref().is_none_or(|s| !s.busy())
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
        let farther = eo_render::lens_detail::farther(set.hlod_enter_m, renderer.reach.now());
        let load = MODEL_LOAD_M.min(self.model_radius) + farther;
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
            let mut want = d <= load || (st != ModelState::Absent && d <= MODEL_DROP_M.min(self.model_radius.max(MODEL_LOAD_M.min(self.model_radius))) + farther);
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
                let b = &set.buildings[i];
                let object = self.bases.models.object + b.slot.object_offset;
                renderer.cancel_model_panes(object);
                renderer.retire_secondary_model(object, self.tracked_uploads.contains(&b.id));
                if let Some(draw) = &renderer.cluster_draw {
                    draw.remove_model_from_scene(&ctx.queue, object, renderer.rt_scene());
                }
                self.stats.triangles_resident -= set.buildings[i].counts.indices as u64 / 3;
                self.free_model_ranges(set, i);
            }
        }
        let mut bytes = 0;
        for i in evict {
            let b = &set.buildings[i];
            let object = self.bases.models.object + b.slot.object_offset;
            renderer.retire_secondary_model(object, self.tracked_uploads.contains(&b.id));
            if let Some(draw) = &renderer.cluster_draw {
                draw.remove_model_from_scene(&ctx.queue, object, renderer.rt_scene());
            }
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

    /// The furniture of the houses round the eye is in. `None` once it is known that no house
    /// there has any.
    pub fn furniture_in(&self) -> Option<bool> {
        let items = self.items.as_ref()?;
        let near = items.houses().iter().any(|(_, metres)| *metres <= crate::kit_doors::OPEN_M);
        (items.busy() || near).then(|| !items.busy())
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

// The shop follows the market in the initial table. Never span an
// intervening unrelated model if the site insertion order changes.
fn traced_shop_models(market: Option<(usize, usize)>, station: Option<(usize, usize)>, dynamic: bool) -> std::ops::Range<usize> {
    match (market, station.filter(|_| dynamic)) {
        (Some((a, b)), Some((c, d))) if b == c => a..d,
        (Some((a, b)), _) | (None, Some((a, b))) => a..b,
        (None, None) => 0..0,
    }
}

/// Priority 6 (`--decals-by-cause`): build world-grounded Mesh Decals (SFPUC storm grates,
/// street utility manholes, and shopfront doorway threshold wear plates) snapped to street
/// geometry height so they render in the reversed-Z depth-biased Mesh Decal pass.
fn build_cause_mesh_decals(world: &World) -> Vec<eo_render::mesh_decals::MeshDecal> {
    use eo_render::mesh_decals::{
        DECAL_KIND_GRATE, DECAL_KIND_MANHOLE, DECAL_KIND_THRESHOLD, MAX_MESH_DECALS, MeshDecal,
    };
    let sample_y = |x: f64, z: f64| -> Option<f32> {
        if let Some(st) = world.street.as_ref()
            && let Some(y) = st.world.paved_at(x, z)
        {
            return Some(y as f32);
        }
        None
    };
    // Focus budget across Embarcadero/FiDi, Mission, Market, Stockton, and Civic Center corridors.
    let hubs = [[2135.0_f64, -2068.0_f64], [1530.0, -930.0], [1800.0, -1800.0], [1080.0, -1340.0], [140.0, -140.0]];
    let dist2_dt = |x: f64, z: f64| {
        hubs.iter()
            .map(|h| (x - h[0]).powi(2) + (z - h[1]).powi(2))
            .fold(f64::INFINITY, f64::min)
    };

    let mut items: Vec<(f64, MeshDecal)> = Vec::with_capacity(MAX_MESH_DECALS);

    // 1. Surveyed SFPUC storm-drain catch basins → cast-iron storm grates.
    let frame = eo_data::Frame::from_meta(&world.city.meta);
    // The pavement material draws the fitted grate and its water together.
    // A second axis-aligned quad at the raw survey point can land on the walk.
    if !eo_render::pbr_pipeline::wet_optics()
        && let Ok(paths) = eo_data::DataPaths::discover()
        && let Ok(bytes) = eo_data::read_maybe_gzip(&paths.sf("sf-storm-drains.json.gz"))
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && let Some(rows) = val["drains"].as_array()
    {
        for r in rows {
            let (Some(lat), Some(lon)) = (r.get(0).and_then(|v| v.as_f64()), r.get(1).and_then(|v| v.as_f64())) else {
                continue;
            };
            let p = eo_data::groundscale::plan([
                (lon - frame.center_lon) * frame.m_per_deg_lon,
                -(lat - frame.center_lat) * frame.m_per_deg_lat,
            ]);
            let d2 = dist2_dt(p[0], p[1]);
            if d2 > 2200.0 * 2200.0 {
                continue;
            }
            if let Some(y) = sample_y(p[0], p[1]) {
                items.push((
                    d2,
                    MeshDecal::new(
                        [p[0] as f32, y + 0.022, p[1] as f32],
                        [0.0, 1.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.72, 0.48],
                        DECAL_KIND_GRATE,
                        [0.34, 0.36, 0.40],
                        0.32,
                    ),
                ));
            }
        }
    }

    // 2. Urban street utility manholes spaced every ~16 m along road segments.
    for road in &world.city.roads {
        if road.bridge || road.tunnel || road.layer != 0 || road.points.len() < 2 {
            continue;
        }
        if matches!(road.highway.as_str(), "footway" | "path" | "steps" | "cycleway" | "service") {
            continue;
        }
        for w in road.points.windows(2) {
            let dx = w[1][0] - w[0][0];
            let dz = w[1][1] - w[0][1];
            let seg_len = dx.hypot(dz);
            if seg_len < 6.0 {
                continue;
            }
            let tx = dx / seg_len;
            let tz = dz / seg_len;
            let steps = ((seg_len / 16.0).floor() as usize).clamp(1, 12);
            for si in 0..steps {
                let t = (si as f64 + 0.5) / steps as f64;
                let mx = w[0][0] as f64 + dx as f64 * t;
                let mz = w[0][1] as f64 + dz as f64 * t;
                let d2 = dist2_dt(mx, mz);
                if d2 > 1800.0 * 1800.0 {
                    continue;
                }
                if let Some(y) = sample_y(mx, mz) {
                    items.push((
                        d2 + 1_500.0,
                        MeshDecal::new(
                            [mx as f32, y + 0.022, mz as f32],
                            [0.0, 1.0, 0.0],
                            [tx, 0.0, tz],
                            [0.62, 0.62],
                            DECAL_KIND_MANHOLE,
                            [0.32, 0.30, 0.28],
                            0.36,
                        ),
                    ));
                }
            }
        }
    }

    // 3. Shopfront doorway threshold wear aprons beside retail facades.
    for b in &world.city.buildings {
        let walk_in = !b.tags.amenity.is_empty()
            || matches!(b.tags.building.as_str(), "retail" | "commercial" | "supermarket");
        if !walk_in || b.ring.len() < 2 {
            continue;
        }
        let a = b.ring[0];
        let c = b.ring[1];
        let dx = c[0] - a[0];
        let dz = c[1] - a[1];
        let len = dx.hypot(dz);
        if len < 3.0 {
            continue;
        }
        let mx = 0.5 * (a[0] + c[0]) as f64;
        let mz = 0.5 * (a[1] + c[1]) as f64;
        let d2 = dist2_dt(mx, mz);
        if d2 > 1600.0 * 1600.0 {
            continue;
        }
        let tx = dx / len;
        let tz = dz / len;
        if let Some(y) = sample_y(mx, mz) {
            items.push((
                d2 + 4_000.0,
                MeshDecal::new(
                    [mx as f32, y + 0.018, mz as f32],
                    [0.0, 1.0, 0.0],
                    [tx, 0.0, tz],
                    [1.15, 0.56],
                    DECAL_KIND_THRESHOLD,
                    [0.18, 0.16, 0.14],
                    0.56,
                ),
            ));
        }
    }

    items.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    items.truncate(MAX_MESH_DECALS);
    items.into_iter().map(|(_, d)| d).collect()
}

fn merge_non_empty_ranges(mut raw: Vec<std::ops::Range<usize>>) -> Vec<std::ops::Range<usize>> {
    raw.retain(|r| !r.is_empty());
    raw.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<std::ops::Range<usize>> = Vec::with_capacity(raw.len());
    for r in raw {
        if let Some(last) = merged.last_mut() {
            if r.start <= last.end {
                last.end = last.end.max(r.end);
                continue;
            }
        }
        merged.push(r);
    }
    merged
}

/// The scene's vertices that are rewritten while the game runs: the lifts' cars and doors,
/// the Ferry Building's hands, the station's gate leaves and beacons and the market's doors.
fn moving_vertex_ranges(world: &crate::World) -> Vec<std::ops::Range<u32>> {
    let mut out: Vec<_> = world.imported_plants.iter().map(|p| p.range()).collect();
    if let Some(lm) = &world.landmarks {
        let spans = lm.lift_parts.iter().map(|(_, first, count)| (*first, *count)).chain(lm.ferry_clock_hands);
        out.extend(spans.map(|(first, count)| first..first + count));
    }
    let leaves = world.hero_faregate_leaves.iter().map(|l| &l.verts);
    for verts in leaves.chain(world.hero_faregate_beacons.iter().map(|b| &b.verts)) {
        let (mut first, mut last) = (u32::MAX, 0);
        for &(at, _) in verts {
            (first, last) = (first.min(at), last.max(at + 1));
        }
        out.push(first.min(last)..last);
    }
    if let Some(h) = &world.supermarket_handles {
        out.extend(h.door_vertex_ranges());
    }
    out
}

/// Landmark construction appends a contiguous vertex range per articulated
/// part. It may emit several draw chunks, each with a distinct base vertex.
fn moving_landmark_objects(
    objects: &[eo_render::scene::GpuObject],
    spans: impl Iterator<Item = (u32, u32)>,
) -> Vec<std::ops::Range<usize>> {
    use eo_render::scene::ObjectKind;
    let mut ranges: Vec<_> = spans.filter(|&(_, n)| n != 0).map(|(start, n)| start..start + n).collect();
    if ranges.is_empty() {
        return Vec::new();
    }
    ranges.sort_unstable_by_key(|r| r.start);
    let mut parts = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        if o.object_kind() != ObjectKind::Landmark as u32 && o.object_kind() != ObjectKind::LandmarkNoShadow as u32 {
            continue;
        }
        let Ok(v) = u32::try_from(o.base_vertex) else { continue };
        let at = ranges.partition_point(|r| r.end <= v);
        if ranges.get(at).is_some_and(|r| r.contains(&v)) {
            parts.push(i..i + 1);
        }
    }
    parts
}

/// Static `ObjectKind::Model` object ranges admitted into `RtScene::static_cells_ranges`.
/// When `rt_underground` is off, matches `traced_shop_models` byte-for-byte for market, gas station,
/// subway station, and `--beaver-house`, while always admitting `stucco_house` (`--enterable-houses`
/// + `--house-interior-detail`) when present; when `rt_underground` is on (`--radiance-cache` unless
/// `--no-rt-underground`, or explicit `--rt-underground`), also traces the underground subway station
/// GLB shell (`--subway-art`), fuel station (`--gas-station`), and playable house (`--beaver-house`)
/// as disjoint ranges without spanning unrelated models.
fn traced_static_model_ranges(
    market: Option<(usize, usize)>,
    gas_station: Option<(usize, usize)>,
    subway_station: Option<(usize, usize)>,
    house: Option<(usize, usize)>,
    stucco_house: Option<(usize, usize)>,
    dynamic: bool,
    rt_underground: bool,
) -> Vec<std::ops::Range<usize>> {
    if !rt_underground {
        let mut raw = Vec::new();
        let r = traced_shop_models(market, gas_station, dynamic);
        if !r.is_empty() {
            raw.push(r);
        }
        if let Some((a, b)) = stucco_house
            && a < b
        {
            raw.push(a..b);
        }
        return merge_non_empty_ranges(raw);
    }
    let raw: Vec<std::ops::Range<usize>> = [house, stucco_house, market, gas_station, subway_station]
        .into_iter()
        .flatten()
        .filter(|(a, b)| a < b)
        .map(|(a, b)| a..b)
        .collect();
    merge_non_empty_ranges(raw)
}

#[cfg(test)]
mod supermarket_light_tests {
    /// Out of every covered place of the landmarks and back in, by every side, and along its middle:
    /// what follows the camera indoors never steps. The arcades, the canopies and the bridge's lower
    /// deck declared no open side, so at their edges the exposure jumped in one picture.
    #[test]
    fn no_way_out_of_a_landmark_is_a_step_for_the_camera() {
        let specs = eo_landmarks::lights::all_landmark_interior_volumes();
        let rooms: Vec<_> = specs.iter().flat_map(|s| [super::landmark_volume_to_gpu(s), super::ferry_over_crossing(s)]).flatten().collect();
        assert!(specs.len() > 8, "{} places", specs.len());
        let mut steps = vec![];
        for s in &specs {
            let y = s.floor_y.max(s.ceil_y - 3.0) + 1.7;
            for (along, across, way) in [(s.width, s.depth, 0), (s.depth, s.width, 1)] {
                let (mut last, mut most, mut least) = (None, 0f32, 1f32);
                // 3 cm a picture is a fast walk
                for i in 0..=((along + 4.0) / 0.03) as usize {
                    let (a, b) = (i as f64 * 0.03 - 2.0, across / 2.0);
                    let (u, v) = if way == 0 { (a, b) } else { (b, a) };
                    let eye = [0, 1].map(|k| (s.origin[k] + s.axis_u[k] * u + s.axis_v[k] * v) as f32);
                    let now = eo_render::interior_volumes::eye_share(&rooms, [eye[0], y as f32, eye[1]], None);
                    if last.is_some_and(|l: f32| (now - l).abs() > 0.11) {
                        steps.push(format!("{} way {way} at {a:.2} m: {} to {now}", s.id, last.unwrap()));
                    }
                    last = Some(now);
                    most = most.max(now);
                    if a > 4.0 && a < along - 4.0 {
                        least = least.min(now);
                    }
                }
                assert!(most > 0.99, "{} way {way}: never inside", s.id);
                assert!(least > 0.99, "{} way {way}: {least} in its middle", s.id);
            }
        }
        assert!(steps.is_empty(), "{steps:#?}");
    }

    #[test]
    fn trace_authored_isolates_every_moving_landmark_chunk_without_spanning_other_draws() {
        use eo_render::scene::{GpuObject, ObjectKind};
        let draw = |kind, base| GpuObject::new(kind, [0.; 3], [1.; 3], 0, 3, base);
        let draws = [
            draw(ObjectKind::Landmark, 9),
            draw(ObjectKind::Landmark, 10),
            draw(ObjectKind::LandmarkNoShadow, 14),
            draw(ObjectKind::Landmark, 18),
            draw(ObjectKind::Model, 22),
            draw(ObjectKind::Landmark, 22),
        ];
        let moved = super::moving_landmark_objects(&draws, [(22, 3), (10, 8), (18, 0)].into_iter());
        assert_eq!(super::merge_non_empty_ranges(moved), [1..3, 5..6]);
    }

    #[test]
    fn dynamic_lighting_registers_only_the_adjacent_shop_models() {
        use super::traced_shop_models as range;
        let (shop, market) = (Some((20, 38)), Some((3, 20)));
        assert_eq!(range(None, shop, false), 0..0);
        assert_eq!(range(market, shop, false), 3..20);
        assert_eq!(range(None, shop, true), 20..38);
        assert_eq!(range(market, shop, true), 3..38);
        assert_eq!(range(Some((3, 14)), shop, true), 3..14);
    }

    #[test]
    fn rt_underground_registers_disjoint_station_house_and_shop_ranges_and_off_matches_baseline() {
        use super::traced_static_model_ranges as ranges;
        let house = Some((10, 25));
        let market = Some((30, 50));
        let gas = Some((50, 62));
        let subway = Some((62, 140));

        // Off (with no stucco_house): byte-for-byte identical to baseline `traced_shop_models`.
        assert_eq!(ranges(None, gas, subway, house, None, false, false), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(ranges(market, gas, subway, house, None, false, false), vec![30..50]);
        assert_eq!(ranges(market, gas, subway, house, None, true, false), vec![30..62]);

        // On: includes house, market, gas, and subway station, merging adjacent ranges without spanning gaps.
        assert_eq!(ranges(market, gas, subway, house, None, false, true), vec![10..25, 30..140]);
        assert_eq!(ranges(None, None, subway, None, None, false, true), vec![62..140]);
    }

    #[test]
    fn stucco_house_objects_join_traced_static_model_ranges_with_or_without_rt_underground() {
        use super::traced_static_model_ranges as ranges;
        let house = Some((10, 25));
        let stucco = Some((25, 56));
        let market = Some((60, 80));
        let gas = Some((80, 92));
        let subway = Some((92, 140));

        // Even when `rt_underground` is off, the Sunset stucco house objects are traced cleanly
        // without dragging in `--beaver-house`, gas station (when dynamic=false), or subway.
        assert_eq!(ranges(None, gas, subway, house, stucco, false, false), vec![25..56]);
        assert_eq!(ranges(market, gas, subway, house, stucco, false, false), vec![25..56, 60..80]);
        assert_eq!(ranges(market, gas, subway, house, stucco, true, false), vec![25..56, 60..92]);

        // When `rt_underground` is on, adjacent house + stucco_house ranges merge without spanning gaps.
        assert_eq!(ranges(market, gas, subway, house, stucco, false, true), vec![10..56, 60..140]);
    }

    use super::supermarket_shop_lights_from;
    use crate::supermarket::PracticalLight;
    use eo_render::shop_lights::{INTERIOR_TUBE_X_KIND, INTERIOR_TUBE_Y_KIND, INTERIOR_TUBE_Z_KIND, is_interior};
    use glam::Vec3;

    #[test]
    fn source_lighting_registration_retains_practicals_across_async_arrivals() {
        use super::{GpuShopLight, ShopLightRegistration, gas_station_shop_lights};
        use eo_render::look::{ShaderFeatures, with_shader_features};
        use eo_render::shop_light_cache::{Placement, decode, encode};
        use eo_render::shop_lights::interior_practical;

        // No enclosure or window feature is required to power a fixture.
        let f = ShaderFeatures { source_lighting: true, ..ShaderFeatures::NONE };
        with_shader_features(f, || {
            let gs = crate::gas_station::tests::lighting_fixture();
            let lamps = gas_station_shop_lights(&gs);
            assert!(lamps.iter().any(|l| l.security == 0. && l.candela > 0.));
            assert!(lamps.iter().any(|l| l.security == 1. && l.candela > 0.));
            let hero = interior_practical([0., 4., 0.], [0., -1., 0.], [1.; 3], 200., 4., 0.4, INTERIOR_TUBE_X_KIND, true);
            let mut explicit = vec![hero];
            explicit.extend(lamps);
            let garage = GpuShopLight { pos: [5., 5., 5.], kind: eo_render::garage_lights::ENTRY_KIND, ..hero };
            let window = GpuShopLight { pos: [10., 2., 0.], dir: [1., 0., 0.], kind: 0, span: 12., security: 0., ..hero };
            let placement = Placement {
                lights: vec![window], table: vec![],
                stats: eo_render::shop_lights::ShopStats { lights: 1, ..Default::default() },
            };
            let cached = decode(&encode("shops", &placement), "shops").unwrap();
            let snapshot = |s: &ShopLightRegistration| s.snapshot(|| panic!("recollected explicit lights"));
            for garages_first in [true, false] {
                let mut s = ShopLightRegistration::new(f.source_lighting, explicit.clone());
                assert_eq!(snapshot(&s), explicit);
                if garages_first {
                    // Also the permanent state with window and neon planning disabled.
                    s.garages = vec![garage];
                    assert_eq!(snapshot(&s), [&explicit[..], &[garage]].concat());
                }
                let raw = if garages_first { &cached } else { &placement };
                s.set_windows(raw.lights.clone(), |_| panic!("duplicated explicit lights"));
                if !garages_first {
                    assert_eq!(snapshot(&s), [&explicit[..], &[window]].concat());
                    s.garages = vec![garage];
                }
                let expected = [&explicit[..], &[window, garage]].concat();
                assert_eq!(snapshot(&s), expected);
                s.set_windows(cached.lights.clone(), |_| panic!("prepended twice on cache hit"));
                assert_eq!(snapshot(&s), expected);
                s.set_windows(vec![], |_| panic!("recollected after empty placement"));
                assert_eq!(snapshot(&s), [&explicit[..], &[garage]].concat());
            }
        });
    }

    #[test]
    fn room_switch_plan_registration_ignores_other_streams_and_detects_removal() {
        use super::{GpuShopLight, ShopLightRegistration};
        let lamp = GpuShopLight {
            pos: [0., 2., 0.], candela: 420., colour: [0., 1., 0.], range: 8., ..Default::default()
        };
        let window = GpuShopLight { pos: [20., 0., 0.], ..lamp };
        let car = GpuShopLight { pos: [10., 0., 0.], ..lamp };
        for source in [true, false] {
            let mut registration = ShopLightRegistration::new(source, vec![]);
            assert!(!registration.set_plan_lamps(vec![]));
            assert!(registration.set_plan_lamps(vec![lamp]));
            registration.set_windows(vec![window], |_| {});
            registration.moving = vec![car];
            assert!(!registration.set_plan_lamps(vec![lamp]));
            assert_eq!(registration.snapshot(Vec::new), [window, lamp, car]);
            let dimmed = GpuShopLight { candela: 40., ..lamp };
            assert!(registration.set_plan_lamps(vec![dimmed]));
            assert!(registration.set_plan_lamps(vec![]));
            assert_eq!(registration.snapshot(Vec::new), [window, car]);
            assert!(!registration.set_plan_lamps(vec![]));
            assert!(registration.set_plan_lamps(vec![lamp]));
        }
    }

    #[test]
    fn source_lighting_registration_off_keeps_legacy_prefix_and_fallback() {
        use super::{GpuShopLight, ShopLightRegistration};
        let at = |x| GpuShopLight { pos: [x, 0., 0.], ..Default::default() };
        let [market, station, window, garage] = [1., 2., 3., 4.].map(at);
        let mut s = ShopLightRegistration::new(false, vec![market, station]);
        s.garages = vec![garage];
        assert_eq!(s.snapshot(|| vec![market]), [market, garage]);
        assert_eq!(s.snapshot(|| vec![market, station]), [market, station, garage]);
        s.set_windows(vec![window], |w| { w.splice(0..0, [station, market]); });
        assert_eq!(s.snapshot(|| panic!("lost legacy shop list")), [station, market, window, garage]);
    }

    #[test]
    fn play_enclosed_light_registers_the_fogline_shop_and_all_practicals() {
        use super::{collect_interior_volumes, gas_shop_enclosure, gas_station_shop_lights};
        use eo_render::interior_volumes::{IV_PORTAL_FRONT, IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC};
        use eo_render::look::{InteriorEnclosure, ShaderFeatures};

        let gs = crate::gas_station::tests::lighting_fixture();
        let mut raw = ["--play-look", "--gas-station", "--enclosed-light"].map(str::to_string).to_vec();
        let args = crate::parse_args_from(&raw).unwrap();
        assert!(args.gas_station && args.look.interior_volumes && !args.look.interior_pbr);
        let features = ShaderFeatures {
            interior_volumes: args.look.interior_volumes,
            enclosed_light: eo_render::room_base::enclosed_light(crate::last_switch_in(&raw, "enclosed-light")),
            ..ShaderFeatures::NONE
        };
        let (legacy, shop) = gas_shop_enclosure(&gs, &features);
        assert!(legacy.is_none());
        let shop = shop.expect("shop must reach the volume kernel independently of interior PBR");
        let market = InteriorEnclosure::from_basis([100.0, 200.0], [1.0, 0.0], [0.0, 1.0], 0.0, 5.2).unwrap();
        for other in [None, Some(market)] {
            let vols = collect_interior_volumes(other, Some(shop), None, true);
            assert_eq!(vols[usize::from(other.is_some())], shop);
            assert_eq!(vols.iter().filter(|&&v| v == shop).count(), 1);
            if let Some(enc) = other {
                assert_eq!(vols[0], enc.to_interior_volume());
            }
        }

        // Model coordinates from gas-station/params.py, including both door jambs.
        assert_eq!(&shop.origin_extent[2..], &[23.53, 8.50]);
        assert_eq!(shop.portal_rect, [10.32, 12.22, IV_PORTAL_FRONT as f32, 2.15]);
        assert_eq!(shop.flags(), IV_SEAL_SKY | IV_SEAL_SUN | IV_TUBE_SPEC);
        let (cx, front) = gs.entrance();
        let at = |x, depth| gs.point(x, 1.4, front + depth).as_vec3().to_array();
        assert_eq!(shop.eval_seals(at(cx, -0.3)), (0.0, 0.0));
        let door = shop.eval_weight(at(cx, 1.0));
        let glass = shop.eval_weight(at(cx + 4.0, 1.0));
        assert!(door > 0.0 && door < glass && glass < 1.0);
        assert_eq!(shop.eval_seals(at(cx, 5.0)), (1.0, 1.0));
        assert_eq!(shop.eval_seals(at(16.23 + 0.5, 4.0)), (1.0, 1.0));

        let lights = gas_station_shop_lights(&gs);
        let inside: Vec<_> = lights.iter().filter(|l| shop.contains(l.pos)).collect();
        assert_eq!(inside.len(), 17);
        assert!(inside.iter().all(|l| l.candela > 0.0 && l.security == 1.0 && l.kind == INTERIOR_TUBE_Z_KIND));
        for fixture in gs.lights.iter().filter(|l| l.kind == "troffer_z") {
            assert_eq!(inside.iter().filter(|l| l.pos == fixture.position.to_array()).count(), 1);
        }

        raw.push("--no-enclosed-light".into());
        let off = ShaderFeatures { enclosed_light: crate::last_switch_in(&raw, "enclosed-light").unwrap(), ..features };
        for f in [off, ShaderFeatures { interior_volumes: false, ..features }] {
            assert_eq!(gas_shop_enclosure(&gs, &f), (gs.shop_enclosure(), None));
        }
    }

    /// (`--supermarket`) Each practical's kind takes its tube's axis and length, the colours are at
    /// unit luminance (the troffers neutral, the pendants warm, the coolers cool), every one a
    /// market practical to the gather.
    #[test]
    fn bay_market_manifest_cones_transfer_all_37_practicals() {
        // The checked-in source manifest contains no optical direction vector.
        // Its kind is converted by the real shop-light loader below.
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../public/assets/buildings/supermarket/bay-market.provenance.json"
        )).unwrap();
        let entries = manifest["practical_lights"].as_array().unwrap();
        assert_eq!(entries.len(), 37);
        let lights: Vec<PracticalLight> = entries.iter().map(|l| {
            let triplet = |key: &str| std::array::from_fn(|i| l[key][i].as_f64().unwrap() as f32);
            PracticalLight {
                position: Vec3::from_array(triplet("pos")),
                color: triplet("color"),
                intensity: l["intensity"].as_f64().unwrap() as f32,
                radius_m: l["radius_m"].as_f64().unwrap() as f32,
                kind: l["kind"].as_str().unwrap().to_owned(),
            }
        }).collect();
        use super::supermarket_rt_lights;
        use eo_render::look::{ShaderFeatures, with_shader_features};
        use eo_render::rt_scene::{MAX_INTERIOR_LIGHTS, RtInteriorLight};

        let active = ShaderFeatures {
            rt_interior_emitters: true, source_lighting: true, supermarket: true,
            interior_pbr: true, dynamic_lighting: true, radiance_cache: true,
            rt_reflect: true, hybrid_reflect: true, restir_di: true,
            ..ShaderFeatures::NONE
        };
        let (gpu, uploaded) = with_shader_features(active, || {
            let frame = supermarket_shop_lights_from(&lights);
            let traced = supermarket_rt_lights(&frame);
            (frame, traced)
        });
        assert_eq!(gpu.len(), entries.len());
        assert_eq!(uploaded.len(), gpu.len());
        let mut counts = [0, 0];
        for ((l, frame), record) in lights.iter().zip(&gpu).zip(&uploaded) {
            let (width, cone, family) = match l.kind.as_str() {
                "cooler_cool" => (0.8, [-1.10, -0.40], 1),
                "pendant_warm" => (0.16, [-0.30, 0.45], 0),
                "troffer_z" | "gallery_warm" | "undershelf_led" => (1.2, [-0.30, 0.45], 0),
                _ => panic!("unexpected fixture {}", l.kind),
            };
            let traced = eo_render::rt_scene::RtInteriorLight::from_shop_light(frame).unwrap();
            assert_eq!(*record, traced);
            assert_eq!(record.pos_range, [frame.pos[0], frame.pos[1], frame.pos[2], frame.range]);
            assert_eq!(traced.dir_pad[..3], [0.0, -1.0, 0.0]);
            assert_eq!(traced.size_cone_kind, [width, cone[0], cone[1], 4.0]);
            assert_eq!(traced.color_intensity, [frame.colour[0], frame.colour[1], frame.colour[2], frame.candela]);
            counts[family] += 1;
        }
        assert_eq!(counts, [33, 4]);
        let alternate = eo_render::shop_lights::GpuShopLight { dir: [0.0; 3], ..gpu[0] };
        let point = eo_render::rt_scene::RtInteriorLight::point(&alternate);
        assert_eq!(point, eo_render::rt_scene::RtInteriorLight::point(&gpu[0]));
        assert!(eo_render::rt_scene::RtInteriorLight::from_shop_light(&alternate).is_none());

        // A malformed direction must not consume a finite slot. Legacy uploads
        // ignore that field and retain the first physical records in order.
        let mut crowded = vec![alternate];
        crowded.extend(gpu.iter().copied().cycle().take(MAX_INTERIOR_LIGHTS + 1));
        let finite: Vec<_> = uploaded.iter().copied().cycle().take(MAX_INTERIOR_LIGHTS).collect();
        for features in [active, ShaderFeatures { restir_di: false, ..active }] {
            with_shader_features(features, || assert_eq!(supermarket_rt_lights(&crowded), finite));
        }
        for features in [
            ShaderFeatures { rt_interior_emitters: false, ..active },
            ShaderFeatures { source_lighting: false, ..active },
            ShaderFeatures { supermarket: false, ..active },
            ShaderFeatures { pt_restir_di: true, restir_di: false, ..active },
            ShaderFeatures { path_trace: true, restir_di: false, ..active },
        ] {
            with_shader_features(features, || {
                let legacy = supermarket_rt_lights(&crowded);
                assert_eq!(legacy.len(), MAX_INTERIOR_LIGHTS);
                for (record, frame) in legacy.iter().zip(&crowded) {
                    assert_eq!(*record, RtInteriorLight::point(frame));
                    assert_eq!(record.size_cone_kind, [0.; 4]);
                    assert_eq!(record.dir_pad, [0.; 4]);
                }
            });
        }
        // The low gallery light, cooler and shelf differ from the ceiling
        // fixtures. Pin their measured inputs and independently scaled powers.
        for (index, kind, cd) in [
            (18, "gallery_warm", 975.0),
            (19, "cooler_cool", 468.0),
            (29, "undershelf_led", 338.0),
        ] {
            assert_eq!(lights[index].kind, kind);
            let source = eo_render::rt_scene::RtInteriorLight::from_shop_light(&gpu[index]).unwrap();
            assert!((source.color_intensity[3] - cd).abs() < 1e-3, "{kind} candela");
        }
    }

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
        let cones = [
            [-0.30, 0.45], [-0.30, 0.45], [-0.33, 0.45],
            [-1.10, -0.40], [-0.30, 0.45], [-0.30, 0.45],
        ];
        for (l, cone) in gpu.iter().zip(cones) {
            let traced = eo_render::rt_scene::RtInteriorLight::from_shop_light(l).unwrap();
            assert_eq!(traced.dir_pad[..3], l.dir);
            assert_eq!(traced.size_cone_kind, [l.area, cone[0], cone[1], 4.0]);
        }
        for l in &gpu {
            let lum = 0.2126 * l.colour[0] + 0.7152 * l.colour[1] + 0.0722 * l.colour[2];
            assert!((lum - 1.0).abs() < 1e-4, "{lum}");
        }
        assert!(gpu[0].colour[2] >= 0.84 && gpu[1].colour[2] >= 0.80, "the ceiling lights neutral");
        assert!(gpu[4].colour[2] < 0.60, "the pendants warm");
        assert!(gpu[3].colour[2] > gpu[3].colour[0], "the coolers cool");
    }

    #[test]
    fn source_lighting_power_survives_registration_without_a_minimum() {
        use eo_render::look::{ShaderFeatures, with_shader_features};
        let tube = |intensity, color, radius_m| PracticalLight {
            position: Vec3::new(0., 4., 2.), color, intensity, radius_m, kind: "troffer_x".into(),
        };
        let fixtures = [
            tube(0., [1.; 3], 8.), tube(5., [0.; 3], 8.), tube(5., [1.; 3], 0.),
            tube(1., [1.; 3], 8.), tube(0.5, [1.; 3], 8.), tube(10., [1.; 3], 8.),
        ];
        for source_lighting in [false, true] {
            with_shader_features(ShaderFeatures { source_lighting, ..ShaderFeatures::NONE }, || {
                let lights = supermarket_shop_lights_from(&fixtures);
                let power = lights.iter().map(|l| l.candela).collect::<Vec<_>>();
                if source_lighting {
                    assert_eq!(power, [0., 0., 0., 65., 32.5, 650.]);
                    assert_eq!(super::practical_candela(f32::NAN, [1.; 3], 8., 80., 2400.), 0.);
                } else {
                    assert_eq!(power, [120., 325., 325., 120., 120., 650.]);
                }
            });
        }
    }

    /// Combined Bay Market + Embarcadero + ALL upgraded landmarks (`eo_landmarks::lights`) fit
    /// strictly inside the 32-volume SSBO cap (`MAX_INTERIOR_VOLUMES`), preserve Conservatory
    /// translucent-roof sealing & humid depth haze, and convert covered Toll Plaza downlights into
    /// shadow-capable `GpuShopLight` practicals.
    #[test]
    fn all_interiors_and_landmarks_fit_within_32_volume_budget() {
        use super::{landmark_covered_shop_light, landmark_probe_to_gpu, landmark_volume_to_gpu};
        use eo_render::interior_volumes::{IV_DEPTH_HAZE, MAX_INTERIOR_VOLUMES};
        use eo_render::shop_lights::{is_interior, is_shadowed_interior};
        use std::path::Path;

        // 1. Bay Market slot 0
        let market_enc = eo_render::look::InteriorEnclosure::from_basis([100.0, 200.0], [1.0, 0.0], [0.0, 1.0], 0.0, 5.2).expect("market enclosure");
        let mut vols = vec![market_enc.to_interior_volume()];

        // 2. Embarcadero 3 level volumes (from embarcadero-lights.json)
        let lights_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/assets/stations/embarcadero/embarcadero-lights.json");
        if lights_path.exists() {
            let ls: crate::station::StationLights = serde_json::from_slice(&std::fs::read(&lights_path).expect("read embarcadero-lights.json")).expect("parse embarcadero-lights.json");
            let st_vols = ls.interior_volumes();
            assert_eq!(st_vols.len(), 3, "Embarcadero exports 3 level volumes");
            vols.extend(st_vols);
        }

        // 3. All landmarks (GGB Toll Plaza, Bay Bridge lower deck, Ferry Building arcades, Conservatory, Dolores)
        let lm_specs = eo_landmarks::lights::all_landmark_interior_volumes();
        assert!(!lm_specs.is_empty());
        for spec in &lm_specs {
            let v = landmark_volume_to_gpu(spec).unwrap_or_else(|| panic!("invalid landmark volume {}", spec.id));
            if spec.depth_haze_density > 0.0 {
                assert_ne!(v.flags() & IV_DEPTH_HAZE, 0, "depth haze flag on {}", spec.id);
            }
            vols.push(v);
        }
        // Also verify Conservatory translucent-roof sealing explicitly (sun=0.0, sky=0.35, humid haze).
        let glass_spec = eo_landmarks::lights::InteriorVolumeSpec {
            id: "conservatory_test".into(),
            origin: [0.0, 0.0],
            axis_u: [1.0, 0.0],
            axis_v: [0.0, 1.0],
            width: 20.0,
            depth: 20.0,
            floor_y: 0.0,
            ceil_y: 12.0,
            portal_fade_m: 1.0,
            seal_sun: 0.0,
            seal_sky: 0.35,
            ambient_bounce_rgb: [0.85, 0.90, 0.80],
            ambient_irrad: 0.12,
            depth_haze_rgb: [0.75, 0.82, 0.78],
            depth_haze_density: 0.0045,
            micro_ao: true,
            probe_box_min: [0.0, 0.0, 0.0],
            probe_box_max: [20.0, 12.0, 20.0],
            probe_pos: [10.0, 3.0, 10.0],
            exposure_target: 0.0,
        };
        let glass_gpu = landmark_volume_to_gpu(&glass_spec).expect("glasshouse volume");
        let (sun_seal, sky_seal) = glass_gpu.eval_seals([10.0, 2.0, 10.0]);
        assert!(sun_seal.abs() < 1e-4, "glasshouse lets sun through: {sun_seal}");
        assert!((sky_seal - 0.35).abs() < 1e-4, "glasshouse filters sky by 0.35: {sky_seal}");

        // Conservatory (6) + Dolores (2) upper-bound headroom check too:
        assert!(
            vols.len() <= MAX_INTERIOR_VOLUMES,
            "total active interior volumes {} exceeded MAX_INTERIOR_VOLUMES ({MAX_INTERIOR_VOLUMES})",
            vols.len()
        );
        // Verify probes & covered Toll Plaza downlights convert cleanly
        let probes: Vec<_> = eo_landmarks::lights::all_landmark_interior_probes().iter().map(landmark_probe_to_gpu).collect();
        assert!(probes.len() >= 4, "expected GGB/Bay Bridge/Ferry probes, got {}", probes.len());
        let covered: Vec<_> = eo_landmarks::lights::all_landmark_interior_lights()
            .into_iter()
            .filter(|l| l.covered_road)
            .enumerate()
            .map(|(i, l)| landmark_covered_shop_light(&l, i == 2 || i == 5))
            .collect();
        assert!(covered.len() >= 8, "expected 8 Toll Plaza under-canopy downlights, got {}", covered.len());
        assert!(covered.iter().all(is_interior));
        assert_eq!(covered.iter().filter(|l| is_shadowed_interior(l)).count(), 2);
    }

    #[test]
    fn bart_doorway_spill_lights_sit_at_tactile_edges_and_gather_as_interior() {
        use super::bart_doorway_spill_lights;
        use eo_render::shop_lights::{is_interior, is_shadowed_interior};
        use std::path::Path;

        let lights_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/assets/stations/embarcadero/embarcadero-lights.json");
        if !lights_path.exists() {
            return;
        }
        let ls: crate::station::StationLights =
            serde_json::from_slice(&std::fs::read(&lights_path).expect("read embarcadero-lights.json"))
                .expect("parse embarcadero-lights.json");
        let bart_vol = ls.volumes.iter().find(|v| v.level == -3).expect("BART level -3 volume");
        let spills = bart_doorway_spill_lights(&ls);
        assert!(spills.len() >= 40 && spills.len() % 2 == 0, "expected paired boarding-edge doorway lights, got {}", spills.len());
        for l in &spills {
            assert!(is_interior(l), "doorway spill must gather as a 24h interior practical");
            assert!(!is_shadowed_interior(l), "doorway spills must not consume hero shadow tiles");
            assert!(l.dir[1] < -0.5, "doorway spill must aim downward enough for lt_interior_shop: {:?}", l.dir);
            assert!((l.pos[1] - (bart_vol.floor_y as f32 + 1.85)).abs() < 1e-3, "doorway height mismatch: {}", l.pos[1]);
        }
    }
}
