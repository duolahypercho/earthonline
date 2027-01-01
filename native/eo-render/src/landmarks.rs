//! the hand-built landmarks and the city's built edges and open
//! spaces (`eo-landmarks`) in the GPU-driven path.
//!
//! Every main draw, far item and skirt becomes static objects of the city
//! table (split into `CHUNK_M` plan cells, so the frustum, the Hi-Z test and
//! the cascade cull see them in pieces), drawn by the city pipelines with a
//! vertex-colour material of the registry's roughness and metalness and its
//! surface kind (`landmarks_surface.wgsl`: landmark-surface.js; the shore's
//! walls, wet ground and beach sand in `shore_surface.wgsl`), fogged with
//! the set's capped sight distance (`fogCapM`). One LOD group per landmark
//! (`GROUP_KIND`) holds the set's near/far switch on the GPU: the box
//! distance from the camera against `nearM` with `hysteresisM`
//! (landmark-set.js `update`). Near draws cast sun shadows; the far item and
//! the skirt do not (the JS far batch casts none).
//!
//! The wire members (main cables, suspender ropes) are their own small
//! pipeline (`landmarks_wire.wgsl`: landmark-surface.js `applyWireCoverage`):
//! prisms at the envelope radius, each pixel keeping the rope where its view
//! ray passes within max(true radius, `wireMinPixels` / 2 of a pixel) of the
//! axis, faded by the share of that width the rope covers. They are drawn
//! where the glass is drawn (after the water when the water pass is on) and
//! write no depth.

use crate::authored::{F_BLEND, F_GLASS, F_VERTEX_COLOUR, GpuLodGroup, GpuMaterial, MaterialTable};
use crate::scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex};
use bytemuck::{Pod, Zeroable};
use eo_landmarks::{LandmarkSet, Role};
use glam::Vec3;
use std::collections::HashMap;

/// Material flag: a landmark material, fogged with the set's cap (read in
/// look_light, which the props' and agents' shaders also call: bit 29 is free
/// in their tables, whose lens index uses bits 24-25); bits 25-27 and 31 the
/// surface kind (`surface_flags`; read only by draw.wgsl's `shade`).
pub const F_LANDMARK: u32 = 1 << 29;

// Vertex-colour landmarks have no kit texture. Keep the layer negative
// while telling secondary rays which openings have actual geometry.
// The primary path and the separate CC0 material table keep their flags.
pub(crate) const RT_LM_SOLID_LAYER: i32 = -2;
pub(crate) const RT_LM_PANE_LAYER: i32 = -3;

pub(crate) fn mark_modeled_facade(g: &mut GpuMaterial, id: &str, role: Role, key: &str, enabled: bool) {
    if enabled && id == "city-hall" && role == Role::Near && g.layer == -1 {
        g.layer = match key {
            "stone" | "dome" => RT_LM_SOLID_LAYER,
            "windows" => RT_LM_PANE_LAYER,
            _ => return,
        };
    }
}

pub const SURFACE_SHIFT: u32 = 25;
/// The surface kind's fourth bit (8) moves to flag bit 31 by this shift.
pub const SURFACE_HIGH_SHIFT: u32 = 28;
/// Material flag on the vertex-colour material: the terrain takes the wet margin at the waterline.
pub const F_WET_GROUND: u32 = 1 << 28;
pub const SURFACE_NONE: u32 = 0;
pub const SURFACE_PAINTED_STEEL: u32 = 1;
pub const SURFACE_CONCRETE: u32 = 2;
/// LOD group kind of a landmark (cull.wgsl `lod`).
pub const GROUP_KIND: u32 = 3;
/// LOD group kind for walkable landmark interiors with tight near-sphere distance culling (cull.wgsl `lod`).
pub const GROUP_KIND_INTERIOR: u32 = 6;
/// Plan cell the draws are split into for culling, metres.
pub const CHUNK_M: f64 = 128.0;

/// Landmark access (eo-landmarks access.rs, `--no-landmark-access` clears
/// it before the wire pipeline is built): the wire members write the depth
/// of the point on their axis the view ray passes nearest, so a railing in
/// front hides a rope behind it, and are shaded round across their width.
/// Off, a rope keeps its envelope prism's depth and faces the eye flat, as before.
pub static ROUND_WIRES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// A landmark structure drawn as a glazed pane (eo-landmarks access.rs: the
/// decks' glazing): `Material::draw` names it, `surface_options.opacity` its
/// normal-incidence opacity.
pub const DRAW_GLASS_PANE: &str = "glass-pane";

/// A surveyed slab plaza's footway paving (eo-landmarks `plaza::SLAB_PAVING`):
/// the normal's w carries its survey record, `PLAZA_SLAB_W0 + index`, in place
/// of the -127 (no kerb line) of the other paving. The street's own w is -127
/// or a kerb distance (0..127), so these codes are its own; draw.wgsl
/// `plaza_slab_record` reads them back and cc0.wgsl `cc0_plaza_slabs` lays
/// that record's slabs.
pub const PLAZA_SLAB_W0: i8 = -126;

/// The street class of a boarding island's kerb vertex (eo-landmarks
/// `transit_stops::KERBS`) by its packed normal: the band faces up (kerb top),
/// the face leans out on its 1:4 batter (normal y 0.24, kerb face).
pub fn island_kerb_class(packed_normal: u32) -> u8 {
    if eo_assets::glb::unpack_normal(packed_normal).y > 0.9 {
        crate::street::class::KERB_TOP
    } else {
        crate::street::class::KERB_FACE
    }
}

/// The normal w of the slab plaza of survey record `index` (fewer than 126 records).
pub fn plaza_slab_w(index: usize) -> i8 {
    assert!(index < 126, "plaza survey record {index}: past the normal w's codes");
    PLAZA_SLAB_W0 + index as i8
}

/// The quay wall's concrete (renderer.js's seawall colour node).
pub const SURFACE_SEAWALL: u32 = 3;

/// the landmark buildings' surfaces (landmark-surface.js `precast`,
/// `finCurtain`, `gildedCladding`).
pub const SURFACE_PRECAST: u32 = 4;
pub const SURFACE_FIN_CURTAIN: u32 = 5;
pub const SURFACE_GILDED_CLADDING: u32 = 6;
/// the authored facade of the second tower generators and the
/// skyline towers (eo-landmarks skyline.rs styles; landmarks_surface.wgsl
/// `lm_authored`): the style's index rides in `rough_flatten`, the storey
/// origin (world y) in `thin_absorption`.
pub const SURFACE_AUTHORED: u32 = 7;
/// the Golden Gate's far item: no surface of its own, only the towers'
/// floodlighting at night (`BridgeFeatures::night`). The first kind past
/// bits 25-27: its fourth bit is flag bit 31 (`surface_flags`).
pub const SURFACE_FLOODLIT_FAR: u32 = 8;
/// A lift car's finishes (eo-landmarks lift_car.rs; lift_car.rs here, `// sf:LIFT_CAR`): every surface kind is
/// taken, so they ride on the far item's (`LIFT_CARRIER`: the landmark class's pipeline, whose dispatch they
/// leave before the far item's branch) with the finish in the material's `thin_absorption`, which a vertex-colour
/// landmark material does not read otherwise (the house's -1 and the bridge net's -5 aside): `LIFT_FINISH_BASE`
/// less 0 brushed stainless, 1 the studded rubber floor, 2 a lit lens, 3 a plain matte finish.
pub const LIFT_CARRIER: u32 = SURFACE_FLOODLIT_FAR;
pub const LIFT_FINISH_BASE: f32 = -10.0;
/// Material flag: a floodlit landmark material (`base.rgb`: the floodlights'
/// illuminance in lux at the lit band's foot, its foot and head in world y;
/// a vertex-colour material does not read `base.rgb` otherwise).
pub const F_LM_FLOOD: u32 = 1 << 30;

/// The material flags of a surface kind: its low three bits at bits 25-27
/// (`SURFACE_SHIFT`), its fourth at bit 31 (landmarks_surface.wgsl `lm_kind`).
pub const fn surface_flags(kind: u32) -> u32 {
    ((kind & 7) << SURFACE_SHIFT) | ((kind & 8) << SURFACE_HIGH_SHIFT)
}

// These occupy the remaining landmark-kind bits, independently of building
// facades (7) and bridge floodlighting (8). No object or house bits are reused.
pub const SURFACE_LAKE: u32 = 9;
pub const SURFACE_PARK_PATH: u32 = 10;
pub const SURFACE_PARK_STONE: u32 = 11;
pub const SURFACE_LAKE_STONE: u32 = 12;
pub const SURFACE_PARK_TRAIL: u32 = 13;
pub const SURFACE_LITTORAL: u32 = 14;
pub const SURFACE_GARDEN_SOIL: u32 = 15;

/// A lift car's finish (0 steel, 1 floor, 2 lamp, 3 plain), if `kind` names one (`LIFT_CARRIER`).
pub fn lift_finish(kind: Option<&str>) -> Option<u32> {
    use eo_landmarks::lift_car as lc;
    [lc::STEEL, lc::FLOOR, lc::LAMP, lc::PLAIN].iter().position(|f| kind == Some(*f)).map(|i| i as u32)
}

/// The `detail_surface_tag` code of the Ferry Building's clock dials
/// (`landmarks_surface.wgsl` `LM_FERRY_CLOCK_DIAL`), past the park bridges' -19 to -22.
const FERRY_CLOCK_DIAL_TAG: f32 = -23.0;
/// The code of its nave clerestory and skylight (`LM_FERRY_CLERESTORY`).
const FERRY_CLERESTORY_TAG: f32 = -24.0;
/// (`--shop-depth`) An arcade storefront pane over its room (eo-landmarks shopfront.rs; `LM_SHOPFRONT`).
const SHOPFRONT_TAG: f32 = -25.0;
/// Ferry Building 1F dark honed charcoal-slate concrete floor with Ferry-aligned 3.0 m saw-cut
/// control joints and organic hairline shrinkage cracks (`landmarks_surface.wgsl` `LM_FERRY_CONCRETE_FLOOR`).
const FERRY_CONCRETE_FLOOR_TAG: f32 = -26.0;
/// Ferry Building 2F 1898 speckled Venetian marble tesserae mosaic floor with historic hairline
/// settlement cracks, plus honed veined marble below 2F (`landmarks_surface.wgsl` `LM_FERRY_MOSAIC_FLOOR`).
const FERRY_MOSAIC_FLOOR_TAG: f32 = -27.0;
/// Ferry Building frosted milk-glass opal pendants emitting warm ~2750K tungsten glow
/// (`landmarks_surface.wgsl` `LM_FERRY_PENDANT_OPAL`).
const FERRY_PENDANT_OPAL_TAG: f32 = -28.0;
/// Ferry Building 1F/2F buff Roman brick & vaulted plaster ceiling with warm ~2700K evening
/// indirect architectural bounce wash and warm daytime Central Crossing soffit lift
/// (`landmarks_surface.wgsl` `LM_FERRY_INTERIOR_WARM`).
const FERRY_INTERIOR_WARM_TAG: f32 = -29.0;

/// Map named high-detail landmark PBR surface tags (`"lm-*"`) to their negative
/// `SURFACE_PRECAST` (`kind == 4u`) sentinel IDs in `landmarks_surface.wgsl`.
/// Non-negative `bayM` stays reserved for tower precast & skyline masonry trim;
/// `-1.0..-7.0` remain backwards-compatible with Conservatory `precast` tags.
pub fn detail_surface_tag(kind: Option<&str>, options: Option<&serde_json::Value>) -> Option<f32> {
    let interior = options
        .and_then(|o| o.get("interior"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    match kind? {
        "lm-victorian-woodwork" => Some(if interior { -2.2 } else { -2.0 }),
        "lm-carved-limestone" => Some(-3.0),
        "lm-oak-vertical" => Some(-8.0),
        "lm-timber-plank" => Some(-9.0),
        "lm-lime-plaster" => Some(-10.0),
        "lm-cedar-shingle" => Some(-11.0),
        "lm-forged-iron" => Some(-12.0),
        "lm-basalt-rockery" => Some(-13.0),
        "lm-terracotta" => Some(-14.0),
        "lm-redwood-bench" => Some(-15.0),
        "lm-park-concrete" => Some(-16.0),
        "lm-aged-brick" => Some(-17.0),
        "lm-sail-canvas" => Some(-18.0),
        "park-bridge-rustic" => Some(-19.0),
        "park-bridge-roman" => Some(-20.0),
        "park-bridge-cobble" => Some(-21.0),
        "park-bridge-brick" => Some(-22.0),
        "lm-ferry-clock-dial" => Some(FERRY_CLOCK_DIAL_TAG),
        "lm-ferry-clerestory" => Some(FERRY_CLERESTORY_TAG),
        "lm-shopfront" => Some(SHOPFRONT_TAG),
        "lm-ferry-concrete-floor" => Some(FERRY_CONCRETE_FLOOR_TAG),
        "lm-ferry-mosaic-floor" => Some(FERRY_MOSAIC_FLOOR_TAG),
        "lm-ferry-pendant-opal" => Some(FERRY_PENDANT_OPAL_TAG),
        "lm-ferry-interior-warm" => Some(FERRY_INTERIOR_WARM_TAG),
        _ => None,
    }
}

pub fn surface_code(kind: Option<&str>) -> u32 {
    if detail_surface_tag(kind, None).is_some() {
        return SURFACE_PRECAST;
    }
    match kind {
        Some("painted-steel") => SURFACE_PAINTED_STEEL,
        Some("concrete") => SURFACE_CONCRETE,
        Some("seawall") => SURFACE_SEAWALL,
        Some("precast") => SURFACE_PRECAST,
        Some("fin-curtain") => SURFACE_FIN_CURTAIN,
        Some("gilded-cladding") => SURFACE_GILDED_CLADDING,
        Some("inland-water") => SURFACE_LAKE,
        Some("park-trail") => SURFACE_PARK_TRAIL,
        Some("garden-soil") => SURFACE_GARDEN_SOIL,
        Some("lake-littoral") => SURFACE_LITTORAL,
        Some("park-path" | "park-polo-track") => SURFACE_PARK_PATH,
        Some("lake-stone") => SURFACE_LAKE_STONE,
        Some("park-masonry") => SURFACE_PARK_STONE,
        Some("authored") => SURFACE_AUTHORED,
        k if lift_finish(k).is_some() => LIFT_CARRIER,
        _ => SURFACE_NONE,
    }
}

/// One vertex of a wire member (52 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct WireVertex {
    pub pos: [f32; 3],
    /// The member's true radius (0: not a wire).
    pub radius: f32,
    pub axis: [f32; 3],
    /// The landmark's LOD group.
    pub group: u32,
    pub dir: [f32; 3],
    /// sRGB bytes of the linear vertex colour.
    pub color: u32,
    /// Index into the city material table.
    pub material: u32,
}

/// What the scene build added, for the renderer.
#[derive(Default)]
pub struct LandmarkStatic {
    // Contiguous source ranges recorded by the native emitter. After upload the
    // CPU vertex and index arrays are released, leaving just these ranges.
    rigid_rows: Vec<std::ops::Range<usize>>,
    pub(crate) grove_sites: Vec<crate::rigid_vegetation::grove::Site>,
    pub group_base: u32,
    pub groups: Vec<GpuLodGroup>,
    pub wire_vertices: Vec<WireVertex>,
    pub wire_indices: Vec<u32>,
    pub objects: usize,
    pub near_triangles: usize,
    pub far_triangles: usize,
    pub wire_triangles: usize,
    pub always_triangles: usize,
    pub wall_near_triangles: usize,
    pub wall_far_triangles: usize,
    pub lights: Vec<eo_landmarks::LandmarkLight>,
    /// Landmark id -> (box min, box max), for the bench and captures.
    pub boxes: Vec<(String, [f32; 3], [f32; 3])>,
    /// (cutting the plan cells, growing the scene's arrays, pushing) in ms.
    pub append_ms: [f64; 3],
    /// The first object of the decks' glazing (blended; pushed after every
    /// other landmark object), so the renderer's transparent list reaches it.
    pub blend_first: Option<u32>,
    /// The set has walkable decks (eo-landmarks access.rs; none with
    /// `--no-landmark-access`): eo-app compiles their shader terms in with it
    /// (look.rs `ShaderFeatures::landmark_access`).
    pub access: bool,
    /// The lifts' cars, doors and landing doors (eo-landmarks `Lift::car_structures`: names with `:lift-`):
    /// each one's name and its vertices' first index and count in the scene, which the host rewrites on a
    /// ride (`Renderer::write_vertices`).
    pub lift_parts: Vec<(String, u32, u32)>,
    /// Live Ferry Building tower clock hands (`ferry-building:clock-hands`): `(v_start, v_count)` in
    /// `Scene::vertices` so the host can animate real-time SF clock hands via `Renderer::write_vertices`.
    pub ferry_clock_hands: Option<(u32, u32)>,
    /// Surveyed Ferry Building floor datum `base_y` (world Y, metres) paired with `ferry_clock_hands`
    /// so `eo_landmarks::ferry_building::clock_face_specs(ferry_base_y)` matches the emitted dial hubs.
    pub ferry_base_y: f64,
}

impl LandmarkStatic {
    /// Only the loader owns this list. Never infer rigidity from the material
    /// or a Landmark kind shared with lifts and articulated props.
    pub fn rigid_row(&self, id: usize) -> bool {
        let i = self.rigid_rows.partition_point(|range| range.end <= id);
        self.rigid_rows.get(i).is_some_and(|range| range.contains(&id))
    }

    /// A separate static asset loader can emit its immutable instances before
    /// the procedural landmarks. Refuse an overlap with any known rows.
    pub fn register_rigid_prefix(&mut self, rows: std::ops::Range<usize>) {
        if !rows.is_empty() && self.rigid_rows.first().is_none_or(|r| rows.end <= r.start) {
            self.rigid_rows.insert(0, rows);
        }
    }

    fn note_chunks(&mut self, start: usize, chunks: &[Chunk]) {
        for (offset, chunk) in chunks.iter().enumerate() {
            if chunk.shader_motion {
                continue;
            }
            self.note_rigid(start + offset);
        }
    }

    pub(crate) fn note_rigid(&mut self, id: usize) {
        if let Some(last) = self.rigid_rows.last_mut() {
            debug_assert!(last.end <= id);
            if last.end == id {
                last.end += 1;
                return;
            }
        }
        self.rigid_rows.push(id..id + 1);
    }
}

fn srgb_byte(c: f32) -> u32 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u32
}

fn srgb_to_linear_byte(b: u32) -> f32 {
    let s = (b & 255) as f32 / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

/// Starting indices and counts of the Ferry Building `LM_PROJ` slices appended when
/// `--ferry-architecture` is active: continuous full-facade body/columns/wings/gables/tower/cupola
/// uplights, two-zone backlit clock dials, 3-stage belfry/lantern/cupola interior backlight,
/// continuous pavilion cornice LED cove, and dual-sided rooftop crimson neon.
#[derive(Clone, Copy, Debug)]
struct FerryProjectorLayout {
    body_first: u32,
    body_count: u32,
    dial_first: u32,
    dial_count: u32,
    belfry_first: u32,
    belfry_count: u32,
    cove_first: u32,
    cove_count: u32,
    neon_first: u32,
    neon_count: u32,
}

/// Sheet A-01 surveyed Ferry Building West pavilion column-pair offsets along `u` (metres from
/// pavilion midpoint, matching all 6 full-height Corinthian pairs from the 1.85 m sidewalk plinths).
const FERRY_PAV_V2_COL_OFFSETS_M: [f64; 6] = [-20.66, -13.85, -4.62, 4.62, 13.85, 20.66];
/// Sheet A-01 continuous 5200K pavilion cornice horizontal LED cove elevation along crown ledge (m).
const FERRY_PAV_CORNICE_COVE_Y_M: f64 = 15.80;
/// Sheet A-02 calibrated rooftop `PORT OF SAN FRANCISCO` crimson neon depth setback (`-0.84 * depth`)
/// and vertical midpoint above sidewalk datum (m) for full East bayfront letter clearance (`hero1`).
const FERRY_NEON_DEPTH_FRAC: f64 = -0.84;
const FERRY_NEON_Y_MID_M: f64 = 22.625;

/// Per-projector `c.w` colour-temperature modes decoded in `landmarks_surface.wgsl::lm_flood3`.
const CCT_DEFAULT_WARM: f32 = 0.0; // `LM_TOWER_FLOOD_RGB` (existing skyline towers & warm bays)
const CCT_5000K_COOL: f32 = 1.0;   // 5000K cool-neutral architectural LED white `(0.96, 1.00, 1.08)`
const CCT_2800K_GOLD: f32 = 2.0;   // 2800K rich golden-amber clock sunburst `(1.28, 0.86, 0.34)`
const CCT_5200K_WHITE: f32 = 3.0;  // 5200K crisp pure architectural white `(1.02, 1.04, 1.15)`
const CCT_NEUTRAL_RGB: f32 = 4.0;  // pure neutral white `(1.0, 1.0, 1.0)` for unshifted crimson neon

/// (`--ferry-architecture`) Complete Sheet A-01 two-temperature 360-degree architectural night
/// floodlight, two-zone backlit Roman clock dial, 3-stage 5200K belfry/lantern/cupola interior glow,
/// continuous 5000K pavilion cornice LED cove, and dual-sided crimson rooftop neon projector rig for
/// the San Francisco Ferry Building (each projector stored as 3 `vec4<f32>` rows in `LM_PROJ`, `at.y`
/// relative to `base_y` so `m.base.y` grounds the rig to exact terrain height; strictly OFF in daytime).
fn ferry_building_projector_rows() -> (Vec<[f32; 12]>, u32, u32, u32, u32, u32) {
    let sp = eo_landmarks::ferry_building::spec();
    let inf = &sp.inferred;
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
    let r = &sp.record;
    let (nw, nb, sb, sw) = (sc(r.north_west), sc(r.north_bay), sc(r.south_bay), sc(r.south_west));
    let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
    let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
    let mut n = [-u[1], u[0]];
    if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
        n = [-n[0], -n[1]];
    }
    let at_frame = |lu: f64, lv: f64, y_rel: f64| -> [f64; 3] {
        [nw[0] + u[0] * lu + n[0] * lv, y_rel, nw[1] + u[1] * lu + n[1] * lv]
    };
    let local = |p: [f64; 2]| -> [f64; 2] {
        let d = [p[0] - nw[0], p[1] - nw[1]];
        [d[0] * u[0] + d[1] * u[1], d[0] * n[0] + d[1] * n[1]]
    };
    let depth = -local(nb)[1].min(local(sb)[1]);
    let length = local(sw)[0].max(local(sb)[0]);
    let pav: Vec<[f64; 2]> = r.pavilion.iter().map(|p| local(sc(*p))).collect();
    let (pu0, pu1, pd) = (pav[0][0].min(pav[1][0]), pav[2][0].max(pav[3][0]), pav[1][1].max(pav[2][1]));
    let mid_pav = 0.5 * (pu0 + pu1);
    let tc = local(sc(sp.tower.centre_surveyed));
    let h0 = sp.tower.stages[0].side_m * 0.5;
    let hs_belfry = sp.tower.stages[1].side_m * 0.5;
    let hs_lan = sp.tower.stages[3].side_m * 0.5;
    let drum_r = sp.tower.drum.diameter_m * 0.5;
    let shaft_top = sp.tower.stages[0].top_m;
    let dial_y_rel = shaft_top - inf.dial_centre_below_shaft_top_m;

    let mut rows: Vec<[f32; 12]> = Vec::with_capacity(81);
    // each row's aim point and face (`level_floods`)
    let faces = std::cell::RefCell::new(Vec::new());
    let make_proj = |at: [f64; 3], target: [f64; 3], surf_n: [f64; 3], lux: f64, inner_deg: f64, outer_deg: f64, spill: f64, two_sided: f32, cct_mode: f32| -> [f32; 12] {
        faces.borrow_mut().push((two_sided < 0.5).then_some((target, surf_n)));
        let dv = [target[0] - at[0], target[1] - at[1], target[2] - at[2]];
        let d2 = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).max(0.25);
        let d = d2.sqrt();
        let aim = [dv[0] / d, dv[1] / d, dv[2] / d];
        let nl = (-(aim[0] * surf_n[0] + aim[1] * surf_n[1] + aim[2] * surf_n[2])).max(0.18);
        let cd = lux * d2 / nl;
        [
            at[0] as f32,
            at[1] as f32,
            at[2] as f32,
            cd as f32,
            aim[0] as f32,
            aim[1] as f32,
            aim[2] as f32,
            outer_deg.to_radians().cos() as f32,
            inner_deg.to_radians().cos() as f32,
            spill as f32,
            two_sided,
            cct_mode,
        ]
    };

    let west_n = [n[0], 0.0, n[1]];
    let east_n = [-n[0], 0.0, -n[1]];
    let south_n = [u[0], 0.0, u[1]];
    let north_n = [-u[0], 0.0, -u[1]];

    // 1a. Six wide overlapping Central West Pavilion 5000K architectural wash floodlights across
    //     the 43.12 m pavilion (`cct = 1.0`, `lux = 5.4`, `y = 2.2 -> 9.8 m`).
    for off in [-17.5, -10.5, -3.5, 3.5, 10.5, 17.5] {
        let pu = mid_pav + off * s;
        rows.push(make_proj(at_frame(pu, pd + 14.0, 2.2), at_frame(pu, pd + 0.1, 9.8), west_n, 5.4, 28.0, 66.0, 0.05, 0.0, CCT_5000K_COOL));
    }
    // 1b. Six dedicated tight vertical Corinthian column-pair grazing uplights mounted at the
    //     1.85 m sidewalk pedestal tops of ALL 6 column pairs (`FERRY_PAV_V2_COL_OFFSETS_M`,
    //     `cct = 1.0`, `lux = 36.0`, `inner = 10 deg, outer = 24 deg`, `Y ~ 162, Y95 ~ 254`).
    for off in FERRY_PAV_V2_COL_OFFSETS_M {
        let cu = mid_pav + off * s;
        rows.push(make_proj(at_frame(cu, pd + 2.1, 2.0), at_frame(cu, pd + 0.45, 12.2), west_n, eo_landmarks::night_balance::stone_lux(36.0), 10.0, 24.0, 0.02, 0.0, CCT_5000K_COOL));
    }
    // 2. Ten continuous overlapping North & South West Wing 5000K subtle wall-wash uplights
    //    (`cct = 1.0`, `lux = 3.8`) restrained so the 6-column pavilion pops as the centerpiece.
    for wu in [8.0, 23.0, 38.0, 53.0, 68.0, 132.5, 147.5, 162.5, 177.5, 192.5] {
        rows.push(make_proj(at_frame(wu * s, 16.0, 2.4), at_frame(wu * s, 0.0, 9.5), west_n, 3.8, 30.0, 68.0, 0.05, 0.0, CCT_5000K_COOL));
    }
    // 3. Four North & South gable end-wall architectural uplights (`cct = 0.0`, `lux = 5.8`).
    for gv in [-12.0 * s, -34.0 * s] {
        rows.push(make_proj(at_frame(-14.0, gv, 2.4), at_frame(0.0, gv, 10.0), north_n, 5.8, 30.0, 68.0, 0.05, 0.0, CCT_DEFAULT_WARM));
        rows.push(make_proj(at_frame(length + 14.0, gv, 2.4), at_frame(length, gv, 10.0), south_n, 5.8, 30.0, 68.0, 0.05, 0.0, CCT_DEFAULT_WARM));
    }
    // 4. Eight continuous overlapping East Bayfront facade & mezzanine colonnade uplights
    //    (`cct = 0.0`, `lux = 11.5`, keeping `hero1` East facade & seafoam-sage bays warmly lit).
    for wu in [14.0, 40.0, 66.0, 92.0, 118.0, 144.0, 170.0, 192.0] {
        rows.push(make_proj(at_frame(wu * s, -depth - 14.0, 2.2), at_frame(wu * s, -depth, 9.0), east_n, 11.5, 34.0, 70.0, 0.05, 0.0, CCT_DEFAULT_WARM));
    }
    // 5. Four 245-ft Giralda clock tower shaft cool silver-grey floodlights (all 4 faces,
    //    `cct = 1.0`, `lux = 1.65`, `src y = 21.5 -> tgt y = 35.5`, authentic cool silver-grey
    //    `Y ~ 103`, `R/G ~ 1.05, B/G ~ 1.01` so the golden-center clock dial & bright belfry pop).
    let face_ns: [([f64; 2], [f64; 3]); 4] = [
        ([0.0, 1.0], west_n),
        ([1.0, 0.0], south_n),
        ([0.0, -1.0], east_n),
        ([-1.0, 0.0], north_n),
    ];
    for (nd, wn) in face_ns {
        let src = at_frame(tc[0] + nd[0] * (h0 + 14.0), tc[1] + nd[1] * (h0 + 14.0), 21.5);
        let tgt = at_frame(tc[0] + nd[0] * h0, tc[1] + nd[1] * h0, 35.5);
        rows.push(make_proj(src, tgt, wn, 0.95, 24.0, 56.0, 0.02, 0.0, CCT_5000K_COOL));
    }
    // 6a. Four 5200K belfry, square lantern & round cupola exterior sculpting floodlights
    //     (all 4 faces, `cct = 3.0`, `lux = 11.5`, `src y = 41.0 -> tgt y = 55.0`, also grazing
    //     the upper shaft cornice around the 5 recessed dark clerestory vents at `y = 41.2..42.2 m`).
    for (nd, wn) in face_ns {
        // (`--true-sources`) every exterior flood of the tower stands on the roof round its foot
        let foot = crate::true_sources::on();
        let src = at_frame(tc[0] + nd[0] * (h0 + 13.0), tc[1] + nd[1] * (h0 + 13.0), if foot { 21.5 } else { 41.0 });
        let tgt = at_frame(tc[0] + nd[0] * (h0 * 0.65), tc[1] + nd[1] * (h0 * 0.65), 55.0);
        rows.push(make_proj(src, tgt, wn, 11.5, 28.0, 58.0, 0.02, 0.0, CCT_5200K_WHITE));
    }
    // 6b. Four 5200K upper round tholos cupola & dome crown floodlights (all 4 faces,
    //     `cct = 3.0`, `lux = 14.5`, `src y = 58.5 -> tgt y = 67.5`, `Y95 ~ 254` pure white crown).
    for (nd, wn) in face_ns {
        let r = if crate::true_sources::on() { (h0 + 12.0, 21.5) } else { (drum_r + 10.5, 58.5) };
        let src = at_frame(tc[0] + nd[0] * r.0, tc[1] + nd[1] * r.0, r.1);
        let tgt = at_frame(tc[0] + nd[0] * drum_r, tc[1] + nd[1] * drum_r, 67.5);
        rows.push(make_proj(src, tgt, wn, 14.5, 24.0, 48.0, 0.01, 0.0, CCT_5200K_WHITE));
    }
    let body_count = rows.len() as u32;

    // 7. Eight balanced backlit Roman clock-dial projectors (2 per face × 4 faces):
    //    7a: 4x Inner warm-ivory center glow (`cct = 2.0`, `lux = 26.0`, broad `22..40 deg` cone
    //        avoiding an artificial orange bullseye while preserving subtle warm center richness).
    for (nd, wn) in face_ns {
        let src = at_frame(tc[0] + nd[0] * (h0 + 5.2), tc[1] + nd[1] * (h0 + 5.2), dial_y_rel);
        let tgt = at_frame(tc[0] + nd[0] * (h0 + 0.12), tc[1] + nd[1] * (h0 + 0.12), dial_y_rel);
        rows.push(make_proj(src, tgt, wn, 26.0, 22.0, 40.0, 0.0, 0.0, CCT_2800K_GOLD));
    }
    //    7b: 4x Outer full-face frosted white chapter-ring fills (`cct = 3.0`, `lux = 28.0`, wide
    //        `38..58 deg` cone so the entire 22-ft milk-glass dial reads evenly backlit at night).
    for (nd, wn) in face_ns {
        let src = at_frame(tc[0] + nd[0] * (h0 + 5.5), tc[1] + nd[1] * (h0 + 5.5), dial_y_rel);
        let tgt = at_frame(tc[0] + nd[0] * (h0 + 0.12), tc[1] + nd[1] * (h0 + 0.12), dial_y_rel);
        rows.push(make_proj(src, tgt, wn, 28.0, 38.0, 58.0, 0.02, 0.0, CCT_5000K_COOL));
    }
    let dial_count = rows.len() as u32 - body_count;

    // 8. Twelve crisp 5200K clock-tower belfry, square lantern & round tholos drum interior
    //    backlight projectors (3 stages × 4 faces, `cct = 3.0`, `two_sided = 1.0`, strictly
    //    night-only via `lm_flood3`, illuminating `ferry-building:belfry-void:dark` uniformly
    //    across all 5 belfry openings, 3 lantern openings & round cupola to `Y95 ~ 250` white).
    for (nd, wn) in face_ns {
        let src = at_frame(tc[0] + nd[0] * (hs_belfry + 4.5), tc[1] + nd[1] * (hs_belfry + 4.5), 47.0);
        let tgt = at_frame(tc[0] + nd[0] * (hs_belfry - 0.48), tc[1] + nd[1] * (hs_belfry - 0.48), 47.0);
        rows.push(make_proj(src, tgt, wn, 2_800.0, 56.0, 76.0, 0.05, 1.0, CCT_5200K_WHITE));
    }
    for (nd, wn) in face_ns {
        let src = at_frame(tc[0] + nd[0] * (hs_lan + 4.5), tc[1] + nd[1] * (hs_lan + 4.5), 57.2);
        let tgt = at_frame(tc[0] + nd[0] * (hs_lan - 0.40), tc[1] + nd[1] * (hs_lan - 0.40), 57.2);
        rows.push(make_proj(src, tgt, wn, 2_600.0, 52.0, 72.0, 0.05, 1.0, CCT_5200K_WHITE));
    }
    for (nd, wn) in face_ns {
        let src = at_frame(tc[0] + nd[0] * (drum_r + 4.0), tc[1] + nd[1] * (drum_r + 4.0), 66.2);
        let tgt = at_frame(tc[0] + nd[0] * (drum_r - 0.35), tc[1] + nd[1] * (drum_r - 0.35), 66.2);
        rows.push(make_proj(src, tgt, wn, 2_600.0, 52.0, 72.0, 0.05, 1.0, CCT_5200K_WHITE));
    }
    let belfry_count = rows.len() as u32 - body_count - dial_count;
    // (`--night-balance`) the front's floodlights, together; the tower, dials and signs keep theirs
    // the long west front's only (their beams run toward the wall from the city side): the bay
    // side's are softer as built
    for row in rows.iter_mut().take(body_count as usize) {
        if f64::from(row[4]) * n[0] + f64::from(row[6]) * n[1] < 0.0 {
            row[3] *= eo_landmarks::night_balance::facade_flood_scale() as f32;
        }
    }

    // 9. Five continuous 5200K pavilion cornice horizontal LED cove linear projectors
    //    (`cct = 3.0`, `two_sided = 1.0`, `lux = 1350.0`, `inner = 48 deg, outer = 74 deg`),
    //    illuminating ONLY `ferry-building:cornice-cove:emissive-glass` into a razor-sharp
    //    horizontal pure-white LED ribbon (`Y95 ~ 250`, strictly 0% daytime emission).
    for off in [-18.0, -9.0, 0.0, 9.0, 18.0] {
        let cu = mid_pav + off * s;
        rows.push(make_proj(
            at_frame(cu, pd + 4.2, FERRY_PAV_CORNICE_COVE_Y_M - 0.15),
            at_frame(cu, pd + 1.0, FERRY_PAV_CORNICE_COVE_Y_M),
            west_n,
            1_350.0,
            48.0,
            74.0,
            0.05,
            1.0,
            CCT_5200K_WHITE,
        ));
    }
    let cove_count = rows.len() as u32 - body_count - dial_count - belfry_count;

    // 10. Ten dedicated dual-sided `PORT OF SAN FRANCISCO` rooftop crimson neon projectors
    //     (5 East bay-facing + 5 West reverse-glowing parapet silhouette, strictly night-only via
    //     `lm_flood3`, aligned with calibrated rooftop neon `v = -0.84 * depth, y_mid = 22.625 m`,
    //     using `cct = 4.0` pure neutral white so ruby-crimson `[1.0, 0.04, 0.03]` never shifts orange).
    let sign_v = FERRY_NEON_DEPTH_FRAC * depth;
    let neon_y_mid = FERRY_NEON_Y_MID_M;
    let port_u0 = (pu1 + 13.5).min(length - 20.0);
    let port_u1 = (pu1 + 35.0).min(length - 6.0);
    let sf_u0 = (pu0 - 51.5).max(6.0);
    let sf_u1 = (pu0 - 22.5).max(sf_u0 + 22.0);
    let neon_stations: [(f64, f64, f64); 5] = [
        (port_u0 + (port_u1 - port_u0) * 0.28, 285.0, 190.0),
        (port_u0 + (port_u1 - port_u0) * 0.72, 285.0, 190.0),
        (sf_u0 + (sf_u1 - sf_u0) * 0.18, 245.0, 165.0),
        (sf_u0 + (sf_u1 - sf_u0) * 0.50, 245.0, 165.0),
        (sf_u0 + (sf_u1 - sf_u0) * 0.82, 245.0, 165.0),
    ];
    for (nu, lux_e, lux_w) in neon_stations {
        // East (Bay-facing) neon illumination (`hero1`, vivid ruby-crimson).
        rows.push(make_proj(at_frame(nu, sign_v - 18.0, neon_y_mid), at_frame(nu, sign_v - 0.18, neon_y_mid), east_n, lux_e, 38.0, 68.0, 0.03, 1.0, CCT_NEUTRAL_RGB));
        // West (reverse-glowing Harry Bridges Plaza parapet silhouette) neon illumination (`corridor1`/`corridor7`).
        rows.push(make_proj(at_frame(nu, sign_v + 18.0, neon_y_mid), at_frame(nu, sign_v + 0.22, neon_y_mid), west_n, lux_w, 38.0, 68.0, 0.03, 1.0, CCT_NEUTRAL_RGB));
    }
    let neon_count = rows.len() as u32 - body_count - dial_count - belfry_count - cove_count;
    // (`--true-floods`) the stone's floods by the one rule; clock dials, lit glass and lamps as built
    if true_floods() {
        let body = body_count as usize;
        level_floods(&mut rows[..body], &faces.borrow()[..body]);
    }
    (rows, body_count, dial_count, belfry_count, cove_count, neon_count)
}

/// Starting indices and counts of the Ferry Building floodlight rigs appended to `LM_PROJ`
/// when `--ferry-architecture` is active.
fn ferry_projector_layout() -> Option<FerryProjectorLayout> {
    if !eo_landmarks::features::ferry_architecture() || eo_landmarks::towers_level() < 3 {
        return None;
    }
    let base_count = eo_landmarks::towers3::projector_rows().0.len() as u32;
    let (_, body_count, dial_count, belfry_count, cove_count, neon_count) = ferry_building_projector_rows();
    let dial_first = base_count + body_count;
    let belfry_first = dial_first + dial_count;
    let cove_first = belfry_first + belfry_count;
    let neon_first = cove_first + cove_count;
    Some(FerryProjectorLayout {
        body_first: base_count,
        body_count,
        dial_first,
        dial_count,
        belfry_first,
        belfry_count,
        cove_first,
        cove_count,
        neon_first,
        neon_count,
    })
}

pub fn pack_colour(c: &[f32]) -> u32 {
    srgb_byte(c[0]) | (srgb_byte(c[1]) << 8) | (srgb_byte(c[2]) << 16) | (255 << 24)
}

/// The material of one landmark draw (`landmark`: the set's fog cap applies).
pub fn material(m: &eo_landmarks::data::Material, anchor: [f64; 2], landmark: bool) -> GpuMaterial {
    let mut g = GpuMaterial::vertex_colour();
    g.params = [m.roughness as f32, m.metalness as f32, anchor[0] as f32, anchor[1] as f32];
    g.flags = F_VERTEX_COLOUR | if landmark { F_LANDMARK } else { 0 } | surface_flags(surface_code(m.surface.as_deref()));
    if let Some(f) = lift_finish(m.surface.as_deref()) {
        g.thin_absorption = LIFT_FINISH_BASE - f as f32; // (`LIFT_CARRIER`) the lift finish's word
    }
    if surface_code(m.surface.as_deref()) == SURFACE_PRECAST {
        // the precast surface's panel bay and storey (its
        // `surfaceOptions`, else the JS defaults) ride in two words a
        // vertex-colour material does not read (they are the kit's roughness
        // flattening and the thin glazing's absorption). Named `"lm-*"` PBR
        // tags share the negative sentinel range (`-2.0..-24.0`) and carry an
        // optional `floorY` (falling back to `storeyM`, else `0.0`).
        let o = m.surface_options.as_ref();
        if let Some(tag) = detail_surface_tag(m.surface.as_deref(), o) {
            g.rough_flatten = tag;
            if tag == SHOPFRONT_TAG {
                // the room's ceiling (world y) and depth (m) ride in the base a vertex-colour material does not read
                let v = |k: &str| o.and_then(|o| o[k].as_f64()).unwrap_or(0.0) as f32;
                g.base[0] = v("ceilingY");
                g.base[1] = v("depthM");
                g.base[2] = v("shopShare");
                g.base[3] = v("segmentM");
            }
            g.thin_absorption = o
                .and_then(|o| o.get("floorY").or_else(|| o.get("storeyM")))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
        } else {
            g.rough_flatten = o.and_then(|o| o["bayM"].as_f64()).unwrap_or(2.0) as f32;
            g.thin_absorption = o
                .and_then(|o| o.get("storeyM").or_else(|| o.get("floorY")))
                .and_then(|v| v.as_f64())
                .unwrap_or(3.9) as f32;
        }
    }
    let kind = surface_code(m.surface.as_deref());
    if (kind == SURFACE_PAINTED_STEEL || kind == SURFACE_CONCRETE) && m.surface_options.as_ref().is_some_and(|o| o["bridge"] == serde_json::json!(true)) {
        // a bridge's own coat (eo-landmarks suspension.rs `finish_material`): the
        // word a vertex-colour material does not read marks it for lm_surface.
        g.rough_flatten = 1.0;
    }
    let o = m.surface_options.as_ref();
    if kind == SURFACE_PARK_PATH {
        // Finishes 0..5 are the trail inventory. The surveyed cycle track has
        // a different asphalt reflectance but uses the same shoulder and scan.
        g.rough_flatten = if m.surface.as_deref() == Some("park-polo-track") { 6.0 } else { 0.0 };
    }
    if kind == SURFACE_PARK_TRAIL {
        g.rough_flatten = o.and_then(|o| o["finish"].as_u64()).unwrap_or(0) as f32;
        if let Some(tint) = o.and_then(|o| o["verge_tint"].as_array()).filter(|v| v.len()==3) {
            g.base = std::array::from_fn(|i| tint.get(i).and_then(|c|c.as_f64()).unwrap_or(1.0) as f32);
            g.thin_absorption = 1.0;
        }
    }
    if kind == SURFACE_AUTHORED {
        g.rough_flatten = o.and_then(|o| o["facade"].as_f64()).unwrap_or(0.0) as f32;
        g.thin_absorption = o.and_then(|o| o["originY"].as_f64()).unwrap_or(0.0) as f32;
    }
    if let Some(f) = o.and_then(|o| o["flood"].as_array()).filter(|f| f.len() == 3) {
        let v = |i: usize| f[i].as_f64().unwrap_or(0.0) as f32;
        // (`--true-floods`) a lit band's lux at its foot, by the same level
        let lux = if true_floods() { flood_lux() as f32 } else { v(0) };
        g.base = [lux, v(1), v(2), 1.0];
        g.flags |= F_LM_FLOOD;
    }
    // the third pass's projector rig (eo-landmarks towers3.rs `with_rig`):
    // `base` = (first projector, the rig's origin y, count) in place of the lit band.
    if let Some(f) = o.and_then(|o| o["rig"].as_array()).filter(|f| f.len() == 3) {
        let v = |i: usize| f[i].as_f64().unwrap_or(0.0) as f32;
        g.base = [v(0), v(1), v(2), 1.0];
        g.flags |= F_LM_FLOOD;
    }
    if m.draw.as_deref() == Some(eo_landmarks::golden_gate::safety_net::DRAW) {
        let scale = eo_landmarks::golden_gate::structure_scale() as f32;
        g.flags = F_VERTEX_COLOUR | F_BLEND;
        g.params[2] = eo_landmarks::golden_gate::safety_net::WIRE_M as f32 * scale;
        g.params[3] = eo_landmarks::golden_gate::safety_net::OPENING_M as f32 * scale;
        g.thin_absorption = -5.0; // identifies the fabric in the blended pass
    }
    if m.draw.as_deref() == Some(DRAW_GLASS_PANE) {
        // a deck's glazing: blended glass (look_light's glass branch: the
        // glazing environment class, opacity rising to 1 with Schlick's
        // Fresnel), its vertex colour the pane's tint.
        g.flags = F_VERTEX_COLOUR | F_GLASS | F_BLEND;
        g.base[3] = o.and_then(|o| o["opacity"].as_f64()).unwrap_or(0.12) as f32;
        // The kit roughness word is unused on vertex-colour glass. A
        // registered pair of broad faces also carries +1 in normal.w.
        // No thickness is inferred from opacity, colour or bounds.
        g.rough_flatten = o
            .and_then(|o| o.get("slabThicknessM")?.as_f64())
            .map(|x| x as f32)
            .filter(|x| x.is_finite() && *x > 0. && m.metalness == 0.)
            .unwrap_or(0.);
    }
    g
}

#[test]
fn lumen_glass_history_slab_registration_requires_a_dimensioned_dielectric() {
    let mut m = eo_landmarks::set::plain_material(0.06, 0., "facade-glass");
    m.draw = Some(DRAW_GLASS_PANE.into());
    let gpu = |m: &eo_landmarks::data::Material| material(m, [0.; 2], false);
    let sheet = gpu(&m);
    assert_eq!(sheet.rough_flatten, 0.);
    for width in [serde_json::json!(0.), serde_json::json!(-0.01), serde_json::json!("unknown"), serde_json::json!(1e120)] {
        m.surface_options = Some(serde_json::json!({"slabThicknessM": width}));
        assert_eq!(gpu(&m).rough_flatten, 0.);
    }
    m.surface_options = Some(serde_json::json!({"slabThicknessM": 0.022}));
    let slab = gpu(&m);
    assert_eq!(slab.rough_flatten, 0.022);
    assert_eq!(slab.flags, sheet.flags);
    assert_eq!(slab.params, sheet.params);
    assert_eq!(slab.base, sheet.base);
    use crate::brdf::PbrFeatures as Pbr;
    let request = Pbr(Pbr::TRANSMISSION);
    assert!(request.for_table(&[slab]).has(Pbr::TRANSMISSION));
    assert!(!request.for_table(&[sheet]).has(Pbr::TRANSMISSION));
    assert!(!Pbr(Pbr::SPECULAR).for_table(&[slab]).has(Pbr::TRANSMISSION));
    m.metalness = 1.;
    assert_eq!(gpu(&m).rough_flatten, 0.);
    m.metalness = 0.;
    m.draw = None;
    assert_eq!(gpu(&m).rough_flatten, 0.);
}

/// WGSL of the authored facade styles (eo-landmarks skyline.rs
/// `facade_rows`, four rows a style), the floodlights' colour and, for the
/// third pass (`LM_V3`, off with `eo-app --no-towers3`), the projector
/// rigs (eo-landmarks towers3.rs `projector_rows`, three rows a projector)
/// and the crown sculpture's luminance. The tables are module constants
/// (a program-scope constant array in the backend), not `var<private>`
/// arrays, which every invocation of the city shader would copy and carry
/// in registers (the projector table alone doubled the city draw's GPU time).
pub fn authored_constants_wgsl() -> String {
    let level = eo_landmarks::towers_level();
    let (v3, v4) = (level >= 3, level >= 4);
    let rows = eo_landmarks::skyline::facade_rows_at(level);
    let nr = eo_landmarks::skyline::FACADE_ROWS;
    let mut s = format!("\n// generated by landmarks.rs authored_constants_wgsl (eo-landmarks data/skyline-buildings.json)\nconst LM_F_FLOOD: u32 = {}u;\nconst LM_FACADE_COUNT: u32 = {}u;\nconst LM_FACADE_ROWS: u32 = {nr}u;\nconst LM_V4: bool = {v4};\nconst LM_FACADES: array<vec4<f32>, {}> = array<vec4<f32>, {}>(\n", F_LM_FLOOD, rows.len(), rows.len().max(1) * nr, rows.len().max(1) * nr);
    let mut body: Vec<String> = Vec::new();
    for r in &rows {
        for k in 0..nr {
            body.push(format!("    vec4<f32>({:.6}, {:.6}, {:.6}, {:.6})", r[4 * k], r[4 * k + 1], r[4 * k + 2], r[4 * k + 3]));
        }
    }
    if body.is_empty() {
        body.push(["    vec4<f32>(1.0)".to_string()].into_iter().chain((1..nr).map(|_| "vec4<f32>(0.0)".to_string())).collect::<Vec<_>>().join(", "));
    }
    s.push_str(&body.join(",\n"));
    s.push_str("\n);\n");
    // Under `--ferry-architecture`, calibrate architectural floodlights to authentic neutral-warm
    // white (~3900K, sRGB `#fff1dc`, unit-luminance normalized `[1.123, 0.990, 0.803]`) so dressed
    // Colusa sandstone & painted clock-tower stucco stay crisp pale stone-ivory at night (matching
    // real vlog `35_night_pavilion_uplights_flare.jpg` instead of saturated orange `#d9b78b`),
    // while `--no-ferry-architecture` preserves the exact baseline `flood_colour_linear()`.
    let c = if v3 && eo_landmarks::features::ferry_architecture() {
        let raw = [1.00_f64, 0.882, 0.715];
        let l = 0.2126 * raw[0] + 0.7152 * raw[1] + 0.0722 * raw[2];
        [raw[0] / l, raw[1] / l, raw[2] / l]
    } else {
        eo_landmarks::skyline::flood_colour_linear()
    };
    s.push_str(&format!("const LM_TOWER_FLOOD_RGB: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n", c[0], c[1], c[2]));
    let (mut proj, _) = eo_landmarks::towers3::projector_rows();
    if true_floods() {
        level_floods(&mut proj, &eo_landmarks::towers3::faces());
    }
    if v3 && eo_landmarks::features::ferry_architecture() {
        let (fb_rows, _, _, _, _, _) = ferry_building_projector_rows();
        proj.extend(fb_rows);
    }
    s.push_str(&format!("const LM_V3: bool = {v3};\nconst LM_CUTOFF: bool = {};\nconst LM_PROJ_COUNT: u32 = {}u;\nconst LM_PROJ: array<vec4<f32>, {}> = array<vec4<f32>, {}>(\n", eo_landmarks::night_balance::on(), proj.len(), proj.len().max(1) * 3, proj.len().max(1) * 3));
    let mut body: Vec<String> = Vec::new();
    for r in &proj {
        for k in 0..3 {
            body.push(format!("    vec4<f32>({:.4}, {:.4}, {:.4}, {:.4})", r[4 * k], r[4 * k + 1], r[4 * k + 2], r[4 * k + 3]));
        }
    }
    if body.is_empty() {
        body.push("    vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)".into());
    }
    s.push_str(&body.join(",\n"));
    s.push_str("\n);\n");
    let led = eo_landmarks::skyline::led_luminance();
    s.push_str(&format!("const LM_LED_WASH_CD: f32 = {:.4};\nconst LM_LED_FIGURE_CD: f32 = {:.4};\n", led[0], led[1]));
    s.push_str(&eo_landmarks::shopfront::wgsl()); // (`--shop-depth`) the storefront rooms' photometry
    // radiance units per cd/m2 by day (eo-look phys, as garage_lights.rs `GL_DAY_UNITS`)
    s.push_str(&format!("const LM_SHOP_DAY_UNITS: f32 = {:.6e};\n", 1.0 / eo_look::phys::lux_per_unit()));
    s
}

/// INFERRED shelter from the diameter of a disc with the same wetted area.
/// Count the actual surface triangles so islands and peninsulas do not
/// contribute to fetch. The 150 m midpoint interpolates between a garden
/// pond and an exposed lake when no local wind or water samples are available.
fn inland_openness(mesh: &eo_landmarks::Frozen, scale: f64) -> f32 {
    let point = |i: u32| {
        let p = 3 * i as usize;
        [mesh.positions[p] as f64, mesh.positions[p + 2] as f64]
    };
    let area: f64 = mesh.indices.chunks_exact(3).map(|tri| {
        let [ax, az] = point(tri[0]);
        let [bx, bz] = point(tri[1]);
        let [cx, cz] = point(tri[2]);
        ((bx - ax) * (cz - az) - (bz - az) * (cx - ax)).abs() * 0.5
    }).sum();
    basin_openness(area, scale)
}

pub(crate) fn basin_openness(area: f64, scale: f64) -> f32 {
    let diameter = 2.0 * (area / std::f64::consts::PI).sqrt() / scale;
    (diameter / (diameter + 150.0)) as f32
}

/// Append the set's static draws to the scene's arrays and table; their
/// materials to `materials`; their LOD groups numbered from `group_base`.
pub fn append(scene: &mut Scene, set: &LandmarkSet, materials: &mut MaterialTable, group_base: u32) -> LandmarkStatic {
    append_with_water_profiles(scene, set, materials, group_base, false)
}

/// Pack a single per-basin fetch proxy for the opt-in freshwater shader.
pub fn append_with_water_profiles(
    scene: &mut Scene,
    set: &LandmarkSet,
    materials: &mut MaterialTable,
    group_base: u32,
    water_profiles: bool,
) -> LandmarkStatic {
    // the bridges' lights and the towers' (eo-landmarks set.rs `tower_lights`).
    let lights = set.lights.iter().chain(&set.tower_lights).copied().collect();
    let mut out = LandmarkStatic { group_base, lights, ..Default::default() };
    // the decks' rooms for the camera meter (none with `--no-landmark-access`).
    crate::deck_rooms::set_from(set.access.as_deref());
    out.access = set.access.as_ref().is_some_and(|a| !a.decks.is_empty());
    // The terrain (the vertex-colour material, kind 1) takes the wet margin.
    if let Some(m0) = materials.gpu.first_mut() {
        m0.flags |= F_WET_GROUND;
    }
    // Every static mesh's plan cells, cut over a few threads (most of the
    // work: the wall's relief), then pushed below in this same order.
    let mut meshes: Vec<&eo_landmarks::Frozen> = Vec::new();
    let mut plant_spans = HashMap::new();
    let mut groves = HashMap::new();
    for (li, l) in set.landmarks.iter().enumerate() {
        if let Some(site) = crate::rigid_vegetation::grove::Site::prepare(set, l, meshes.len(), &mut plant_spans) {
            groves.insert(li, site);
        }
        meshes.extend(l.draws.iter().filter(|d| !d.material.wire).map(|d| &d.mesh));
    }
    if set.wall_material.is_some() {
        for w in &set.walls {
            meshes.push(&w.near);
            meshes.push(&w.far);
        }
    }
    // Golden Gate Toll Plaza booth glazing (`F_GLASS | F_BLEND`): emitted alongside
    // blended landmark structures whenever the `"toll-plaza"` draw is present and not
    // already supplied in `set.structures`.
    let has_toll_plaza = set.landmarks.iter().any(|l| {
        l.id == "golden-gate-bridge"
            && l.draws.iter().any(|d| d.key == eo_landmarks::golden_gate::toll_plaza::DRAW)
    });
    let toll_glass = (has_toll_plaza
        && !set
            .structures
            .iter()
            .any(|s| s.name == eo_landmarks::golden_gate::toll_plaza::GLASS_STRUCTURE))
    .then(eo_landmarks::golden_gate::toll_plaza::booth_glass_structure);
    // the glazing last (access.rs, plaza_architecture glass windbreaks, ferry gate canopies,
    // and Sheet A-01 transparent central pavilion 2F arches): blended objects must stand at
    // the end of the static table.
    let ferry_arch = eo_landmarks::features::ferry_architecture();
    let is_blended = |s: &&eo_landmarks::set::Structure| {
        matches!(s.material.draw.as_deref(), Some(DRAW_GLASS_PANE | eo_landmarks::golden_gate::safety_net::DRAW))
            || s.name == eo_landmarks::plaza_architecture::GLASS
            || (ferry_arch && s.name == "ferry-building:pavilion-glass:clear-glass")
    };
    meshes.extend(set.structures.iter().filter(|s| !s.mesh.is_empty()).filter(|s| !is_blended(s)).map(|s| &s.mesh));
    meshes.extend(set.structures.iter().filter(|s| !s.mesh.is_empty()).filter(is_blended).map(|s| &s.mesh));
    if let Some(tg) = toll_glass.as_ref().filter(|s| !s.mesh.is_empty()) {
        meshes.push(&tg.mesh);
    }
    let t = std::time::Instant::now();
    let chunks = chunk_meshes_split(&meshes, &plant_spans);
    out.append_ms[0] = t.elapsed().as_secs_f64() * 1e3;
    // Grow the scene's arrays once (they hold the whole city: each doubling copies it).
    let t = std::time::Instant::now();
    let (nv, ni) = chunks.iter().flatten().fold((0, 0), |(v, i), c| (v + c.verts.len(), i + c.idx.len()));
    scene.vertices.reserve_exact(nv);
    scene.indices.reserve_exact(ni);
    scene.objects.reserve_exact(chunks.iter().map(|c| c.len()).sum());
    out.append_ms[1] = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    let mut chunks = chunks.into_iter();
    let mut next_chunks = move || chunks.next().expect("one chunk list per mesh");
    let scans = crate::cluster_geometry::submission::displacement::projected::Scans::default();
    // This table is built before the renderer selects its shader variants.
    let modeled_facades = eo_landmarks::towers::civic_entrance_enabled()
        || eo_landmarks::towers::dome_cladding_enabled()
        || crate::facade::last_switch(&std::env::args().collect::<Vec<_>>(), "--surface-lighting", "--no-surface-lighting");
    for (li, l) in set.landmarks.iter().enumerate() {
        let group = group_base + li as u32;
        let (mn, mx) = (Vec3::from(l.box_min), Vec3::from(l.box_max));
        let (c, h) = ((mn + mx) * 0.5, (mx - mn) * 0.5);
        // The box's half extents ride in the group's radius and two of its
        // words, bit cast (cull.wgsl `lod`, kind 3).
        out.groups.push(GpuLodGroup { center: c.to_array(), radius: h.x, ready: h.y.to_bits(), detailed: 0, kind: GROUP_KIND, level: h.z.to_bits() });
        out.boxes.push((l.id.clone(), l.box_min, l.box_max));
        let features = eo_landmarks::suspension::features();
        let mut grove = groves.remove(&li);
        for d in &l.draws {
            let mut gm = material(&d.material, l.anchor, true);
            mark_modeled_facade(&mut gm, &l.id, d.role, &d.key, modeled_facades);
            if features.night && d.key == "far" && l.id == "golden-gate-bridge" {
                gm.flags = (gm.flags & !surface_flags(15)) | surface_flags(SURFACE_FLOODLIT_FAR);
            }
            let mat = materials.named(&format!("landmark:{}:{}", l.id, d.key), gm);
            let m = &d.mesh;
            if d.material.wire {
                // the wire shader takes its material as never glass (landmarks_wire.wgsl `lm_wire2_fs`).
                assert!(gm.flags & (F_GLASS | crate::authored::F_THIN_GLASS) == 0, "landmark {}: a wire draw ({}) with a glass material", l.id, d.key);
                let (axes, dirs, radii) = (m.axes.as_ref().unwrap(), m.dirs.as_ref().unwrap(), m.radii.as_ref().unwrap());
                let base = out.wire_vertices.len() as u32;
                // the west span's suspender ropes carry its LEDs (alpha 0: lm_wire2_fs's mark).
                let leds = features.night && features.wires && l.id == "bay-bridge-west";
                for v in 0..m.vertices() {
                    let mut color = pack_colour(&m.colors[3 * v..3 * v + 3]);
                    if leds && radii[v] > 0.0 && radii[v] < LED_ROPE_MAX_RADIUS_M {
                        color &= 0x00ff_ffff;
                    }
                    out.wire_vertices.push(WireVertex {
                        pos: [m.positions[3 * v], m.positions[3 * v + 1], m.positions[3 * v + 2]],
                        radius: radii[v],
                        axis: [axes[3 * v], axes[3 * v + 1], axes[3 * v + 2]],
                        group,
                        dir: [dirs[3 * v], dirs[3 * v + 1], dirs[3 * v + 2]],
                        color,
                        material: mat,
                    });
                }
                out.wire_indices.extend(m.indices.iter().map(|i| i + base));
                out.wire_triangles += m.triangles();
                continue;
            }
            let (kind, role) = match d.role {
                // (`--thin-fade`) thin members: drawn while their width covers a pixel
                Role::Near if d.key.ends_with("-fine") => (ObjectKind::Landmark, crate::scene::LOD_LANDMARK_FINE),
                Role::Near if d.key != "skirt" => (ObjectKind::Landmark, crate::scene::LOD_LANDMARK_NEAR),
                Role::Near => (ObjectKind::LandmarkNoShadow, crate::scene::LOD_LANDMARK_NEAR),
                Role::Far => (ObjectKind::LandmarkNoShadow, crate::scene::LOD_LANDMARK_FAR),
                Role::Always => (ObjectKind::LandmarkNoShadow, crate::scene::LOD_ALWAYS),
            };
            // Under `--ferry-architecture`, `ferry_building.rs` renders the authoritative ridge-mounted
            // `PORT OF SAN FRANCISCO` crimson neon (`ferry-building:neon:emissive-glass`); suppress
            // `skyline.rs`'s legacy lower rooftop neon triangles (`y > 15 m`) inside `ferry-building-night`
            // while preserving its low pierhead maritime beacons (`y < 8 m`) and exact `--no-ferry-architecture` parity.
            let mut draw_chunks = next_chunks();
            let tris = if eo_landmarks::features::ferry_architecture()
                && (l.id == "waterfront-ferry-night" || l.id == "ferry-building-night")
                && (d.key == "beacon-red" || d.key == "far-beacon-red")
            {
                draw_chunks = filter_chunks_max_y(draw_chunks, 15.0);
                draw_chunks.iter().map(|c| c.idx.len() / 3).sum()
            } else {
                m.triangles()
            };
            match d.role {
                Role::Near => out.near_triangles += tris,
                Role::Far => out.far_triangles += tris,
                Role::Always => out.always_triangles += tris,
            }
            let start = scene.objects.len();
            if kind == ObjectKind::Landmark && grove.is_none() {
                out.note_chunks(start, &draw_chunks);
            }
            out.objects += push_chunks(scene, draw_chunks, kind, role, group, mat);
            if let Some(site) = &mut grove {
                site.record(&d.key, start, &mut scene.objects[start..]);
            }
        }
        if let Some(site) = grove {
            out.grove_sites.push(site);
        }
    }
    // The shore edge: one group per wall chunk (the set's near rule on its
    // box), the chunk's relief tier near and the base tier far; no shadow
    // (the JS wall receives only).
    if let Some(wm) = &set.wall_material {
        let mat = materials.named("seawall", material(wm, [0.0, 0.0], false));
        for w in &set.walls {
            let group = group_base + out.groups.len() as u32;
            let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
            for p in w.near.positions.chunks_exact(3) {
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            let (c, h) = ((Vec3::from(mn) + Vec3::from(mx)) * 0.5, (Vec3::from(mx) - Vec3::from(mn)) * 0.5);
            out.groups.push(GpuLodGroup { center: c.to_array(), radius: h.x, ready: h.y.to_bits(), detailed: 0, kind: GROUP_KIND, level: h.z.to_bits() });
            out.objects += push_chunks(scene, next_chunks(), ObjectKind::LandmarkNoShadow, crate::scene::LOD_LANDMARK_NEAR, group, mat);
            out.objects += push_chunks(scene, next_chunks(), ObjectKind::LandmarkNoShadow, crate::scene::LOD_LANDMARK_FAR, group, mat);
            out.wall_near_triangles += w.near.triangles();
            out.wall_far_triangles += w.far.triangles();
        }
    }
    // The first apron vertex is on the rotunda floor. Use the generated
    // elevation so mortar beds and runoff track the site on either terrain.
    let palace_floor = eo_landmarks::palace::cinematic().then(|| {
        set.structures.iter().find(|s| s.name == "palace-of-fine-arts:plaza")
            .and_then(|s| s.mesh.positions.get(1).copied())
    }).flatten();
    // (`--true-sources`) the Ferry's facade and tower floods get their fittings, on the
    // stone (whose material runs their rig and draws their lens)
    let fitted = (crate::true_sources::on() && ferry_projector_layout().is_some()).then(|| {
        let flag = eo_landmarks::ferry_building::spec().tower.flagstaff_top_m;
        let stone = set.structures.iter().find(|s| s.name == "ferry-building:stone")?;
        let top = set.structures.iter().filter(|s| s.name.starts_with("ferry-building:")).map(|s| s.mesh.max_y).fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
        let base = top - flag;
        let (rows, body, ..) = ferry_building_projector_rows();
        let mut m = eo_landmarks::MeshArrays::new("flood-fitting");
        for r in rows.iter().take(body as usize) {
            eo_landmarks::set::fitting(&mut m, [r[0] as f64, base + r[1] as f64, r[2] as f64], [r[4] as f64, r[5] as f64, r[6] as f64]);
        }
        let mut s = stone.clone();
        s.mesh = eo_landmarks::set::merge(&s.mesh.name.clone(), &[&s.mesh, &m.freeze()]);
        Some(s)
    }).flatten();
    let ordered: Vec<&eo_landmarks::set::Structure> = set
        .structures
        .iter()
        .filter(|s| !s.mesh.is_empty())
        .filter(|s| !is_blended(s))
        .chain(set.structures.iter().filter(|s| !s.mesh.is_empty()).filter(is_blended))
        .chain(toll_glass.as_ref().filter(|s| !s.mesh.is_empty()))
        .map(|s| match &fitted {
            Some(f) if f.name == s.name => f,
            _ => s,
        })
        .collect();
    let ferry_flood_rig = ferry_projector_layout();
    let ferry_base_y = ordered
        .iter()
        .find(|s| s.name == "ferry-building:dial")
        .map(|s| s.mesh.max_y - eo_landmarks::ferry_building::spec().tower.flagstaff_top_m)
        .unwrap_or(2.4);
    out.ferry_base_y = ferry_base_y;
    let ferry_nave_center = {
        let sp = eo_landmarks::ferry_building::spec();
        let sc = eo_data::groundscale::scale();
        let nw = [sp.record.north_west[0] * sc, sp.record.north_west[1] * sc];
        let nb = [sp.record.north_bay[0] * sc, sp.record.north_bay[1] * sc];
        let sw = [sp.record.south_west[0] * sc, sp.record.south_west[1] * sc];
        let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]).max(1e-6);
        let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
        let mut nv = [-u[1], u[0]];
        if (nw[0] - nb[0]) * nv[0] + (nw[1] - nb[1]) * nv[1] < 0.0 {
            nv = [-nv[0], -nv[1]];
        }
        // Central concourse axis (`V_CENTER = -21.5 m` in unscaled Frame metres) so shader `lv == 0`
        // tracks the exact high-traffic central aisle regardless of groundscale.
        let v_center = -21.5 * sc;
        [nw[0] + nv[0] * v_center, nw[1] + nv[1] * v_center]
    };
    // Distance-cull walkable Ferry Building interior geometry (opaque + transparent `clear-glass`
    // in `water_and_glass`) outside 240 m from the building envelope so distant city paths pay 0 draws.
    let ferry_interior_group: Option<u32> = {
        let (mut mn, mut mx, mut any) = ([f32::MAX; 3], [f32::MIN; 3], false);
        for s in ordered.iter().filter(|s| s.name.starts_with("ferry-interior:")) {
            for p in s.mesh.positions.chunks_exact(3) {
                any = true;
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
        }
        if any {
            let c = (Vec3::from(mn) + Vec3::from(mx)) * 0.5;
            let r = (Vec3::from(mx) - Vec3::from(mn)).length() * 0.5;
            let gid = group_base + out.groups.len() as u32;
            out.groups.push(GpuLodGroup {
                center: c.to_array(),
                radius: r,
                ready: 240.0_f32.to_bits(),
                detailed: 0,
                kind: GROUP_KIND_INTERIOR,
                level: 0,
            });
            Some(gid)
        } else {
            None
        }
    };
    for s in ordered {
        if is_blended(&s) {
            let mut gm = material(&s.material, [0.0, 0.0], false);
            if s.name == eo_landmarks::plaza_architecture::GLASS {
                // Transparent Fresnel architectural glass (`F_GLASS | F_BLEND`) for bayfront
                // windbreak screens, Ferry Boarding Gate translucent shelters, and plaza globes.
                gm.flags = F_VERTEX_COLOUR | F_GLASS | F_BLEND;
                gm.params[0] = 0.08;
                gm.params[1] = 0.0;
                gm.base[3] = 0.26;
            } else if s.name == "ferry-interior:clear-glass" {
                // Crystal-clear tempered 2F mezzanine balustrade & skylight glazing (`F_THIN_GLASS`
                // keeps `iv_clear_glass` active for zero milky diffuse wash / zero AO halo; `rough = 0.08`
                // samples full-resolution interior cubemap mip 0 with zero coarse blocky mip squares).
                gm.flags = F_VERTEX_COLOUR | F_GLASS | F_BLEND | crate::authored::F_THIN_GLASS;
                gm.thin_absorption = 0.08;
                gm.params[0] = 0.08;
                gm.params[1] = 0.0;
                gm.base[3] = 0.10;
            } else if ferry_arch && s.name == "ferry-building:pavilion-glass:clear-glass" {
                // Sheet A-01 crystal-clear transparent glazing for the 3 giant central West pavilion
                // 2F arches: crisp reflections (`rough = 0.08`) while revealing the real 3D lit 2F
                // interior rooms behind (`alpha = 0.14`, `thin_absorption = 0.12`).
                gm.flags = F_VERTEX_COLOUR | F_GLASS | F_BLEND | crate::authored::F_THIN_GLASS;
                gm.thin_absorption = 0.12;
                gm.params[0] = 0.08;
                gm.params[1] = 0.0;
                gm.base[3] = 0.14;
            }
            let mat = materials.named(&format!("structure:{}", s.name), gm);
            let first = scene.objects.len();
            out.blend_first.get_or_insert(first as u32);
            let (role, group) = match ferry_interior_group {
                Some(gid) if s.name.starts_with("ferry-interior:") => (crate::scene::LOD_LANDMARK_NEAR, gid),
                _ => (crate::scene::LOD_ALWAYS, crate::scene::NO_GROUP),
            };
            out.objects += push_chunks(scene, next_chunks(), ObjectKind::LandmarkNoShadow, role, group, mat);
            for o in &mut scene.objects[first..] {
                o.kind |= BLEND_BIT;
            }
            out.always_triangles += s.mesh.triangles();
            continue;
        }
        if s.name == eo_landmarks::transit_stops::KERBS {
            // (`--transit-stops`) a boarding island's kerb: the street surface's material,
            // the up-facing band in its kerb-top class and the battered face in its
            // kerb-face class, at the kerb line (normal w 0), as the kerb across the lane.
            let mat = materials.street();
            let first = scene.objects.len();
            out.objects += push_chunks(scene, next_chunks(), ObjectKind::Street, crate::scene::LOD_ALWAYS, crate::scene::NO_GROUP, mat);
            let vfirst = scene.objects[first].base_vertex as usize;
            for v in &mut scene.vertices[vfirst..] {
                v.color = (v.color & 0x00ff_ffff) | ((island_kerb_class(v.normal) as u32) << 24);
                v.normal &= 0x00ff_ffff;
            }
            out.always_triangles += s.mesh.triangles();
            continue;
        }
        if s.footway && s.name != eo_landmarks::plaza_architecture::BAY_FLOOR {
            // The plaza paving: the street surface's material (its concrete
            // scan) in the footway class, the JS palette tone as its tint.
            let mat = materials.street();
            let first = scene.objects.len();
            out.objects += push_chunks(scene, next_chunks(), ObjectKind::Street, crate::scene::LOD_ALWAYS, crate::scene::NO_GROUP, mat);
            let vfirst = scene.objects[first].base_vertex as usize;
            // Surveyed slab plazas carry their record code (plaza_slab_w); footways with
            // explicit per-vertex kerb-distance tags (`s.mesh.tags`, e.g. Ferry Building
            // forecourt and rail boarding island decks) preserve their packed `normal.w` so
            // `cc0_scoring`, `wx_walk` and `sp_slabs` draw true 3-ft SF scored concrete; the
            // Palace lagoon approach uses `ASPHALT` and keeps its interpolated edge distance;
            // all other footways take -127 (no kerb line).
            let slab_w = eo_landmarks::plaza::slab_paving_index(&s.name).map(plaza_slab_w);
            let class = if s.name == eo_landmarks::palace::APPROACH_NAME {
                crate::street::class::ASPHALT
            } else {
                crate::street::class::FOOTWAY
            };
            let keep_tags = (slab_w.is_none() || class == crate::street::class::ASPHALT) && s.mesh.tags.is_some();
            let fallback_w = slab_w.unwrap_or(-127i8);
            for v in &mut scene.vertices[vfirst..] {
                v.color = (v.color & 0x00ff_ffff) | ((class as u32) << 24);
                if !keep_tags || (class != crate::street::class::ASPHALT && (v.normal >> 24) == 0) {
                    v.normal = (v.normal & 0x00ff_ffff) | ((fallback_w as u8 as u32) << 24);
                }
            }
            out.always_triangles += s.mesh.triangles();
            continue;
        }
        // a structure drawn in a kit finish takes the kit palette's material (textured, aged).
        // (`<finish>*<k>`: the finish at k times its texture repeat, authored::kit_repeat.)
        // Under `--ferry-architecture`, the Ferry Building's masonry & painted-tower structures
        // (`stone`, `trim`, `tower`, `tower-trim`, `sash`) and clock dial bind `F_LM_FLOOD` so
        // `lm_flood3` sculpts the Corinthian columns, pavilion arches, wings, 4-sided clock tower
        // shaft, and warm ~2600K backlit dials with real 3D grazing projectors at night (0% daytime
        // change, full 4K CC0 PBR maps via `cc0.rs`, and exact daytime kit-bake vertex colour parity).
        let mut ferry_bake_rgb: Option<[f32; 3]> = None;
        let mat = if let (Some(floor), Some(part)) = (palace_floor, s.name.strip_prefix("palace-of-fine-arts:")) {
            let mut gm = material(&s.material, eo_data::groundscale::plan(eo_landmarks::palace::CENTRE), false);
            // Vertex-colour solids leave the kit and glazing words free.
            // The granite's damp line follows the actual lake elevation.
            gm.thin_absorption = floor;
            gm.rough_flatten = match part {
                "precast" => -61.0,
                "stucco" => -62.0,
                "metal" => -63.0,
                "granite" => {
                    if let Some(lake) = set.inland_water.as_ref().and_then(|w| w.by_id(eo_landmarks::palace::LAGOON_ID)) {
                        gm.thin_absorption = lake.level as f32;
                    }
                    -64.0
                }
                "wood" => -65.0,
                "grass" => -66.0,
                "litter:grass" => -67.0,
                _ => 0.0,
            };
            materials.named(&format!("structure:{}", s.name), gm)
        } else if s.name == "ferry-building:dial" {
            // Backlit 22-ft Ferry Building clock dials (subtle dusk/night HDR glow on vertical
            // dial faces below the shaft top, keeping the high flagstaff unlit matte white).
            let sp = eo_landmarks::ferry_building::spec();
            let base_y = s.mesh.max_y - sp.tower.flagstaff_top_m;
            let dial_ceil_y = eo_landmarks::ferry_building::dial_emissive_ceiling_y(base_y);
            let mut gm = material(&s.material, [0.0, 0.0], false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.params[0] = 0.68;
            gm.params[1] = 0.0;
            gm.rough_flatten = FERRY_CLOCK_DIAL_TAG;
            if let Some(rig) = ferry_flood_rig {
                // Neutral bright milk-glass linear tint `[0.96, 0.96, 0.96]` so the two-zone
                // 2800K golden sunburst inner spotlight & 4800K cool-grey outer chapter ring
                // fill tints stay clean and vivid.
                ferry_bake_rgb = Some([0.96_f32, 0.96, 0.96]);
                gm.flags |= F_LM_FLOOD;
                gm.thin_absorption = -1000.0;
                gm.params[2] = 0.0;
                gm.params[3] = 0.0;
                gm.base = [rig.dial_first as f32, base_y as f32, rig.dial_count as f32, 1.0];
            } else {
                gm.thin_absorption = dial_ceil_y as f32;
            }
            materials.named("structure:ferry-building:dial", gm)
        } else if let (Some(rig), true) = (ferry_flood_rig, s.name == "ferry-building:belfry-void:dark") {
            // Night-only crisp 5200K architectural white interior backlight for all 4 faces of
            // the 5-bay belfry arcade, 3-opening square lantern, and round tholos cupola drum
            // (`SURFACE_PRECAST` enables `lm_flood3` at night while `thin_absorption = -1000.0`
            // keeps matte dark charcoal in daytime).
            let mut gm = material(&s.material, [0.0, 0.0], false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST) | F_LM_FLOOD;
            gm.params = [0.95, 0.0, 0.0, 0.0];
            gm.rough_flatten = FERRY_CLOCK_DIAL_TAG;
            gm.thin_absorption = -1000.0;
            gm.base = [rig.belfry_first as f32, ferry_base_y as f32, rig.belfry_count as f32, 1.0];
            materials.named("structure:ferry-building:belfry-void:dark", gm)
        } else if let (Some(rig), true) = (ferry_flood_rig, s.name == "ferry-building:cornice-cove:emissive-glass") {
            // Sheet A-01 continuous 5000K pavilion cornice horizontal LED cove (`y = 15.10 m`):
            // strictly 0% daytime emission (`thin_absorption = -1000.0`), razor-sharp architectural
            // white horizontal line at night via the dedicated 5-projector `cove` slice.
            let mut gm = material(&s.material, [0.0, 0.0], false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST) | F_LM_FLOOD;
            gm.params = [0.22, 0.0, 0.0, 0.0];
            gm.rough_flatten = FERRY_CLOCK_DIAL_TAG;
            gm.thin_absorption = -1000.0;
            gm.base = [rig.cove_first as f32, ferry_base_y as f32, rig.cove_count as f32, 1.0];
            materials.named("structure:ferry-building:cornice-cove:emissive-glass", gm)
        } else if let (Some(rig), true) = (ferry_flood_rig, s.name == "ferry-building:neon:emissive-glass") {
            // Dual-sided open-backed `PORT OF SAN FRANCISCO` rooftop crimson neon tubing: dark
            // structural crimson enamel/glass by day (`dusk == 0`), AgX-safe vivid ruby-crimson
            // `[1.0, 0.04, 0.03]` (`#F0414B`) on both East & West faces at night via `LM_PROJ`.
            let mut gm = material(&s.material, [0.0, 0.0], false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST) | F_LM_FLOOD;
            gm.params = [0.22, 0.0, 0.0, 0.0];
            gm.rough_flatten = FERRY_CLOCK_DIAL_TAG;
            gm.thin_absorption = -1000.0;
            gm.base = [rig.neon_first as f32, ferry_base_y as f32, rig.neon_count as f32, 1.0];
            materials.named("structure:ferry-building:neon:emissive-glass", gm)
        } else if let (Some(rig), Some((flood_key, bake_rgb, rough, metal))) = (
            ferry_flood_rig,
            match s.name.as_str() {
                "ferry-building:stone" => Some(("structure:ferry-building:stone:flood", [0.6724_f32, 0.5972, 0.4678], 0.84_f32, 0.0_f32)),
                "ferry-building:trim" => Some(("structure:ferry-building:trim:flood", [0.5841_f32, 0.5210, 0.4233], 0.82_f32, 0.0_f32)),
                "ferry-building:tower" => Some(("structure:ferry-building:tower:flood", [0.7913_f32, 0.7682, 0.7157], 0.78_f32, 0.0_f32)),
                "ferry-building:tower-trim" => Some(("structure:ferry-building:tower-trim:flood", [0.5841_f32, 0.5210, 0.4233], 0.80_f32, 0.0_f32)),
                "ferry-building:sash" => Some(("structure:ferry-building:sash:flood", [0.7913_f32, 0.7682, 0.7157], 0.58_f32, 0.0_f32)),
                // East bayfront seafoam-sage steel spandrel, lunette framing & mezzanine fascia:
                // `:steel:` binds 4K CC0 `blue_metal_plate` (`cc0.rs:718`), `#9aa0a3` linear bake matches
                // `painted-steel-light` 1:1 by day, and `F_LM_FLOOD` warms the East facade at night!
                "ferry-building:bay-metal" => Some(("structure:ferry-building:bay-metal:steel:flood", [0.3231_f32, 0.3515, 0.3663], 0.52_f32, 0.08_f32)),
                _ => None,
            },
        ) {
            ferry_bake_rgb = Some(bake_rgb);
            let mut gm = material(&s.material, [0.0, 0.0], false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST) | F_LM_FLOOD;
            gm.params = [rough, metal, 0.0, 0.0];
            gm.rough_flatten = FERRY_CLOCK_DIAL_TAG;
            gm.thin_absorption = -1000.0;
            gm.base = [rig.body_first as f32, ferry_base_y as f32, rig.body_count as f32, 1.0];
            materials.named(flood_key, gm)
        } else if s.name == eo_landmarks::plaza_architecture::BAY_FLOOR {
            // Bayfront Ferry Plaza concrete pier deck: smooth 4K CC0 `concrete_wall_008` (`cc0.rs`
            // `ferry-pier-deck` match) with thin architectural score seams authored in `plaza_architecture.rs`,
            // bypassing `materials.street()`'s thick black joint lines while keeping `footway: true` for crowd grounding.
            materials.named("structure:ferry-pier-deck:bay-floor:concrete", material(&s.material, [0.0, 0.0], false))
        } else if s.name == eo_landmarks::plaza_architecture::STEEL || s.name == eo_landmarks::plaza_architecture::METAL {
            // Calibrated bayfront maritime pine-teal iron (`rough 0.40, metal 0.72`) & rubbed bronze /
            // brushed aluminum gate fascias (`rough 0.34, metal 0.78`) when `--corridor-plaza-arch` is ON.
            let mut gm = material(&s.material, [0.0, 0.0], false);
            if s.name == eo_landmarks::plaza_architecture::STEEL {
                gm.params[0] = 0.40;
                gm.params[1] = 0.72;
            } else {
                gm.params[0] = 0.34;
                gm.params[1] = 0.78;
            }
            materials.named(&format!("structure:{}", s.name), gm)
        } else if eo_landmarks::features::ferry_architecture() && s.name == "ferry-building:glass" {
            // Ferry Building 2F grand pavilion fanlights, wing arched windows & East mezzanine glass:
            // crisp smooth architectural float glass in daylight (0% daytime emission), warm golden
            // interior night glow (`FERRY_CLERESTORY_TAG`, matching real Ferry Building night photos).
            let mut gm = material(&s.material, [0.0, 0.0], false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.params[0] = 0.08;
            gm.params[1] = 0.0;
            gm.rough_flatten = FERRY_CLERESTORY_TAG;
            materials.named("structure:ferry-building:glass", gm)
        } else if s.name == "ferry-interior:floor-concrete" {
            // 1F dark honed charcoal-slate concrete concourse floor with Ferry-aligned 3.0 m
            // saw-cut control joints, organic meandering hairline shrinkage cracks & polished sheen.
            let mut gm = material(&s.material, ferry_nave_center, false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.rough_flatten = FERRY_CONCRETE_FLOOR_TAG;
            gm.base = [0.0, ferry_base_y as f32, 0.0, 1.0];
            materials.named("structure:ferry-interior:floor-concrete", gm)
        } else if s.name == "ferry-interior:floor-marble" {
            // 2F 1898 hand-laid speckled Venetian marble tesserae mosaic with historic settlement
            // cracks (`y > base_y + 4.8`), plus honed veined Carrara marble on 1F stairs/plinths/counters.
            let mut gm = material(&s.material, ferry_nave_center, false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.rough_flatten = FERRY_MOSAIC_FLOOR_TAG;
            gm.base = [0.0, ferry_base_y as f32, 0.0, 1.0];
            materials.named("structure:ferry-interior:floor-marble", gm)
        } else if s.name == "ferry-interior:pendant-opal" {
            // Warm frosted milk-glass opal pendant globes (`~2750K` soft glow in daytime indoor
            // shade, ramping smoothly with `skyu.night.x` into evening/night `interior3`).
            let mut gm = material(&s.material, ferry_nave_center, false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.params[0] = 0.28;
            gm.params[1] = 0.0;
            gm.rough_flatten = FERRY_PENDANT_OPAL_TAG;
            gm.base = [0.0, ferry_base_y as f32, 0.0, 1.0];
            materials.named("structure:ferry-interior:pendant-opal", gm)
        } else if s.name == "ferry-interior:brick" {
            // Authentic Ferry Building pale buff glazed pressed Roman brick (`rough = 0.56`,
            // gentle 4K CC0 `brick_wall_006` micro-relief via `cc0.rs`, plus `LM_FERRY_INTERIOR_WARM`
            // evening ~2700K indirect architectural bounce wash across 1F arches & piers).
            let mut gm = material(&s.material, ferry_nave_center, false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.params[0] = 0.56;
            gm.rough_flatten = FERRY_INTERIOR_WARM_TAG;
            gm.base = [0.0, ferry_base_y as f32, 0.0, 1.0];
            materials.named("structure:ferry-interior:brick", gm)
        } else if s.name == "ferry-interior:vault-plaster" {
            // Ferry Building interior vault coffers, 2F plaster wainscot & Central Crossing ceiling soffit
            // (4K `plastered_wall_02` via `cc0.rs` + `LM_FERRY_INTERIOR_WARM` warm crossing lift & evening bounce).
            let mut gm = material(&s.material, ferry_nave_center, false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.params[0] = 0.72;
            gm.rough_flatten = FERRY_INTERIOR_WARM_TAG;
            gm.base = [0.0, ferry_base_y as f32, 0.0, 1.0];
            materials.named("structure:ferry-interior:vault-plaster", gm)
        } else if s.name == "ferry-interior:tile-accent" {
            // Ferry Building 1F merchant subway/emerald/crimson glazed tiles: preserves 4K `rectangular_facade_tiles`
            // and adds warm ~2700K evening practical shop-interior glow inside 1F alcoves (zero daytime change!).
            let mut gm = material(&s.material, ferry_nave_center, false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.params[0] = 0.18;
            gm.rough_flatten = FERRY_INTERIOR_WARM_TAG;
            gm.base = [0.0, ferry_base_y as f32, 0.0, 1.0];
            materials.named("structure:ferry-interior:tile-accent", gm)
        } else if s.name == "ferry-interior:wood" {
            // Ferry Building honey-oak shop counters, walnut kiosks & 2F handrails: preserves 4K `WoodSiding009`
            // and adds warm ~2700K evening practical shop-interior spill inside 1F alcoves (zero daytime change!).
            let mut gm = material(&s.material, ferry_nave_center, false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.params[0] = 0.40;
            gm.rough_flatten = FERRY_INTERIOR_WARM_TAG;
            gm.base = [0.0, ferry_base_y as f32, 0.0, 1.0];
            materials.named("structure:ferry-interior:wood", gm)
        } else if s.name == "ferry-building:clock-hands" {
            // Live animated tower clock hands: crisp dark-bronze painted steel matching
            // `ferry-building:frame` (casting shadows cleanly when `s.cast` is true).
            let kit = s.kit.as_deref().and_then(|k| materials.kit_finish(k));
            match kit {
                Some(m) => m,
                None => {
                    let mut gm = material(&s.material, [0.0, 0.0], false);
                    gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PAINTED_STEEL);
                    gm.params[0] = 0.42;
                    gm.params[1] = 0.25;
                    materials.named("structure:ferry-building:clock-hands:steel", gm)
                }
            }
        } else if s.name == "ferry-building:skylight"
            || (eo_landmarks::features::ferry_architecture() && s.name == "ferry-building:skylight:glass")
        {
            // Ferry Building nave roof monitor clerestory & skylight (glossy glass by day,
            // subtle warm dusk/night interior lantern HDR glow).
            let mut gm = material(&s.material, [0.0, 0.0], false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST);
            gm.rough_flatten = FERRY_CLERESTORY_TAG;
            materials.named("structure:ferry-building:skylight", gm)
        } else {
            let kit = s.kit.as_deref().and_then(|k| materials.kit_finish(k));
            match kit {
                Some(m) => m,
                None => {
                    let mut gm = material(&s.material, [0.0, 0.0], false);
                    // Tag vertex-colored planter soil (`:planting`), brick borders (`:brick`), and
                    // Fillmore-Geary poured concrete walls (`bridge-concrete`) in unused negative
                    // `rough_flatten` slots (`-71..-73`) so `draw.wgsl` can apply crisp bark-mulch,
                    // weathered masonry brick, and calm board-formed concrete even when `external/cc0`
                    // is unavailable.
                    if gm.rough_flatten == 0.0 && (gm.flags & F_VERTEX_COLOUR) != 0 {
                        if s.name.contains(":planter-soil:") || s.name.ends_with(":planting") {
                            gm.rough_flatten = -71.0;
                        } else if s.name.contains(":courtyard-brick:") || s.name.ends_with(":brick") {
                            gm.rough_flatten = -72.0;
                        } else if s.name.starts_with("fillmore-geary:bridge-concrete:") {
                            gm.rough_flatten = -73.0;
                        } else if s.name.contains(":parking-asphalt:") || s.name.contains(":parking-lot:") {
                            gm.rough_flatten = -74.0;
                        } else if s.name.contains(":sf-sidewalk:") || s.name.contains(":park-path:") {
                            gm.rough_flatten = -75.0;
                        }
                    }
                    materials.named(&format!("structure:{}", s.name), gm)
                }
            }
        };
        let kind = if s.cast { ObjectKind::Landmark } else { ObjectKind::LandmarkNoShadow };
        let first = scene.objects.len();
        let vfirst = scene.vertices.len();
        let v_start = vfirst as u32;
        let (role, group) = match ferry_interior_group {
            Some(gid) if s.name.starts_with("ferry-interior:") => (crate::scene::LOD_LANDMARK_NEAR, gid),
            _ => (crate::scene::LOD_ALWAYS, crate::scene::NO_GROUP),
        };
        let mut chunks = next_chunks();
        let mut mat = mat;
        let mut drawn = s.mesh.triangles();
        if kind == ObjectKind::Landmark
            && !s.name.contains(":lift-")
            && !s.name.contains(":esc-steps")
            && s.name != "ferry-building:clock-hands"
        {
            if s.material.surface.as_deref() == Some("park-bridge-cobble")
                && let Some((row, cells)) = scans.project(materials, mat, &chunks)
            {
                mat = row;
                drawn = cells.iter().map(|c| c.idx.len() / 3).sum();
                chunks = cells;
            }
            out.note_chunks(first, &chunks);
        }
        out.objects += push_chunks(scene, chunks, kind, role, group, mat);
        if s.name == "ferry-building:clock-hands" {
            let v_count = scene.vertices.len() as u32 - v_start;
            if v_count > 0 {
                out.ferry_clock_hands = Some((v_start, v_count));
            }
        }
        if let Some(bake) = ferry_bake_rgb {
            if first < scene.objects.len() {
                let vfirst = scene.objects[first].base_vertex as usize;
                for v in &mut scene.vertices[vfirst..] {
                    let lin = [
                        srgb_to_linear_byte(v.color) * bake[0],
                        srgb_to_linear_byte(v.color >> 8) * bake[1],
                        srgb_to_linear_byte(v.color >> 16) * bake[2],
                    ];
                    v.color = pack_colour(&lin);
                }
            }
        }
        if s.name == "palace-of-fine-arts:litter:grass" {
            // Include the whole wind excursion in the visibility bounds.
            for o in &mut scene.objects[first..] {
                for axis in 0..3 {
                    o.min[axis] -= 2.0;
                    o.max[axis] += 2.0;
                }
            }
        }
        // Green is free on the littoral mesh. Use the full basin before
        // chunking so the same value reaches both sides of every cell edge.
        if water_profiles && s.material.surface.as_deref() == Some("lake-littoral") {
            let openness = srgb_byte(inland_openness(&s.mesh, eo_data::groundscale::scale()));
            for v in &mut scene.vertices[vfirst..] {
                v.color = (v.color & !0xff00) | (openness << 8);
            }
        }
        // Littoral vertices encode bank distance in red. Reserve blue for the
        // Palace lagoon alone, keeping the shared material and every shoreline.
        if s.mesh.name == eo_landmarks::palace::LAGOON_ID && s.material.surface.as_deref() == Some("lake-littoral")
            && eo_landmarks::palace::cinematic()
        {
            for v in &mut scene.vertices[vfirst..] {
                v.color |= 0x00ff_0000;
            }
        }
        if s.name.contains(":lift-") && first < scene.objects.len() {
            let vfirst = scene.objects[first].base_vertex as u32;
            out.lift_parts.push((s.name.clone(), vfirst, scene.vertices.len() as u32 - vfirst));
        }
        if s.name.contains(":esc-steps") && first < scene.objects.len() {
            // (`--subway`) a running escalator's steps: tagged for the vertex shader's belt (escalators.rs)
            let vfirst = scene.objects[first].base_vertex as usize;
            for v in &mut scene.vertices[vfirst..] {
                v.normal = (v.normal & 0x00ff_ffff) | ((crate::escalators::ESC_TAG_BYTE as u8 as u32) << 24);
            }
        }
        out.always_triangles += drawn;
    }
    out.append_ms[2] = t.elapsed().as_secs_f64() * 1e3;
    out
}

/// A wire member under this radius is a suspender rope (the ropes are
/// 0.035 m; the main cables 0.37 m and over, the cable bands and the ropes'
/// sockets 0.09 m and over), metres.
const LED_ROPE_MAX_RADIUS_M: f32 = 0.06;

/// One plan cell of a mesh as GPU vertices and indices, with its bounds.
pub struct Chunk {
    /// A vertex moves outside the visibility raster in the full draw shader.
    pub shader_motion: bool,
    pub verts: Vec<Vertex>,
    pub idx: Vec<u32>,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// `chunk_mesh` of every mesh, over a few threads; in the meshes' order.
pub fn chunk_meshes(meshes: &[&eo_landmarks::Frozen]) -> Vec<Vec<Chunk>> {
    chunk_meshes_split(meshes, &HashMap::new())
}

fn chunk_meshes_split(
    meshes: &[&eo_landmarks::Frozen],
    plant_spans: &HashMap<usize, Vec<std::ops::Range<usize>>>,
) -> Vec<Vec<Chunk>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
    let next = AtomicUsize::new(0);
    let done: Vec<(usize, Vec<Chunk>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= meshes.len() {
                            break;
                        }
                        let chunks = match plant_spans.get(&i) {
                            Some(spans) => chunk_plantings(meshes[i], spans),
                            None => chunk_mesh(meshes[i]),
                        };
                        mine.push((i, chunks));
                    }
                    mine
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("landmark chunk thread panicked")).collect()
    });
    let mut out: Vec<Vec<Chunk>> = (0..meshes.len()).map(|_| Vec::new()).collect();
    for (i, c) in done {
        out[i] = c;
    }
    out
}

/// Drop triangles from chunked meshes that have any vertex above `max_y`, keeping
/// chunks and bounds clean (used to suppress legacy `skyline.rs` rooftop neon when
/// `--ferry-architecture` supplies the ridge-mounted sign while keeping low pierhead beacons).
fn filter_chunks_max_y(chunks: Vec<Chunk>, max_y: f32) -> Vec<Chunk> {
    let mut out = Vec::with_capacity(chunks.len());
    for c in chunks {
        let mut idx = Vec::with_capacity(c.idx.len());
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for tri in c.idx.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if c.verts[i0].pos[1] > max_y || c.verts[i1].pos[1] > max_y || c.verts[i2].pos[1] > max_y {
                continue;
            }
            idx.extend_from_slice(tri);
            for i in [i0, i1, i2] {
                let p = c.verts[i].pos;
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
        }
        if !idx.is_empty() {
            out.push(Chunk { shader_motion: c.shader_motion, verts: c.verts, idx, min: mn, max: mx });
        }
    }
    out
}

/// Push chunks as objects of the static table. Returns the objects pushed.
pub fn push_chunks(scene: &mut Scene, chunks: Vec<Chunk>, kind: ObjectKind, role: u32, group: u32, material: u32) -> usize {
    let n = chunks.len();
    for Chunk { verts, idx, min: mn, max: mx, .. } in chunks {
        let base_vertex = scene.vertices.len() as i32;
        let first_index = scene.indices.len() as u32;
        scene.vertices.extend_from_slice(&verts);
        scene.indices.extend_from_slice(&idx);
        let mut o = GpuObject::new(kind, mn, mx, first_index, idx.len() as u32, base_vertex);
        o.material = material;
        o.lod_group = group;
        o.lod_role = role;
        scene.objects.push(o);
        for k in 0..3 {
            scene.world_min[k] = scene.world_min[k].min(mn[k]);
            scene.world_max[k] = scene.world_max[k].max(mx[k]);
        }
        scene.stats.objects += 1;
        scene.stats.triangles += (idx.len() / 3) as u64;
        scene.stats.vertices += verts.len();
        scene.stats.indices += idx.len();
    }
    n
}

/// A mesh's triangles split by the plan cell (`CHUNK_M`) of their centroid,
/// each cell's vertices packed once, in first-use order.
pub fn chunk_mesh(m: &eo_landmarks::Frozen) -> Vec<Chunk> {
    chunk_mesh_with_finishes(m, eo_landmarks::golden_gate::wheel_wear(), bridge_deck_markings(), bay_bridge_pavement())
}

fn bridge_deck_markings() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| road_finish_enabled("--bridge-deck-markings", "--no-bridge-deck-markings"))
}

fn bay_bridge_pavement() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| road_finish_enabled("--bay-bridge-pavement", "--no-bay-bridge-pavement"))
}

fn road_finish_enabled(on: &str, off: &str) -> bool {
    let mut enabled = false;
    for arg in std::env::args() {
        if arg == off { return false; }
        enabled |= arg == on;
    }
    enabled
}

fn chunk_mesh_with_finishes(m: &eo_landmarks::Frozen, wheel_wear: bool, markings: bool, bay_pavement: bool) -> Vec<Chunk> {
    // The marking's two edges are a street-paint coordinate in the spare
    // signed-normal byte. This survives chunk boundaries and the approach bend.
    let bay_panels = bay_pavement && m.name.starts_with("bay-bridge-west:") && !m.pavement_quads.is_empty();
    let finishes = (bay_panels || (markings && !m.marking_quads.is_empty())).then(|| {
        let mut tags = vec![0u8; m.vertices()];
        if bay_panels {
            for &first in &m.pavement_quads {
                let v = first as usize;
                tags[v..v + 4].fill((-64_i8) as u8);
            }
        }
        if markings {
            for &first in &m.marking_quads {
                let v = first as usize;
                tags[v..v + 4].copy_from_slice(&[32, 52, 52, 32]);
            }
        }
        tags
    });
    // Store signed cross-deck distance at the actual vertices of the surveyed
    // road. Interpolation then follows the bends and the drawn panel edges.
    // The draw registry merges the near deck into the concrete draw.
    let gate = (wheel_wear && matches!(m.name.as_str(), "golden-gate-bridge:concrete" | "golden-gate-bridge:deck" | "golden-gate-bridge:far")).then(|| {
        let data = eo_landmarks::golden_gate::data(eo_landmarks::LandmarksJs::get());
        let asphalt = eo_landmarks::geometry::srgb_hex(eo_landmarks::data::hex(&data.dimensions, "asphaltSrgb")).map(|v| v as f32);
        (eo_landmarks::golden_gate::Site::new(&data), eo_landmarks::data::num(&data.dimensions, "roadwayM") * 0.5, pack_colour(&asphalt) & 0x00ff_ffff)
    });
    // The thin planting around the lagoon almost encircles the player.
    // Cull it a few crowns at a time instead of drawing the whole bank
    // when one tuft comes into view. The masonry uses normal city cells.
    let cell_m = match m.name.as_str() {
        "palace-of-fine-arts:grass" | "palace-of-fine-arts:wood" | "palace-of-fine-arts:granite" => 16.0,
        _ => CHUNK_M,
    };
    let mut cells: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
    let mut order: Vec<(i64, i64)> = Vec::new();
    for t in m.indices.chunks_exact(3) {
        let (mut x, mut z) = (0.0f64, 0.0f64);
        for &i in t {
            x += m.positions[3 * i as usize] as f64;
            z += m.positions[3 * i as usize + 2] as f64;
        }
        let key = ((x / 3.0 / cell_m).floor() as i64, (z / 3.0 / cell_m).floor() as i64);
        let e = cells.entry(key).or_insert_with(|| {
            order.push(key);
            Vec::new()
        });
        e.extend_from_slice(t);
    }
    pack_chunks(m, order.iter().map(|key| cells[key].as_slice()), finishes, gate)
}

pub(crate) fn chunk_plantings(m: &eo_landmarks::Frozen, spans: &[std::ops::Range<usize>]) -> Vec<Chunk> {
    pack_chunks(m, spans.iter().map(|span| &m.indices[span.clone()]), None, None)
}

fn pack_chunks<'a>(
    m: &eo_landmarks::Frozen,
    groups: impl ExactSizeIterator<Item = &'a [u32]>,
    finishes: Option<Vec<u8>>,
    gate: Option<(eo_landmarks::golden_gate::Site, f64, u32)>,
) -> Vec<Chunk> {
    let mut out = Vec::with_capacity(groups.len());
    let mut remap = vec![u32::MAX; m.vertices()];
    // Most meshes carry a handful of colours: pack each once.
    let mut packed: Vec<([f32; 3], u32)> = Vec::new();
    let mut pack = |c: &[f32]| -> u32 {
        let key = [c[0], c[1], c[2]];
        if let Some((_, p)) = packed.iter().rev().take(8).find(|(k, _)| *k == key) {
            return *p;
        }
        let p = pack_colour(c);
        packed.push((key, p));
        p
    };
    for tris in groups {
        let mut verts: Vec<Vertex> = Vec::new();
        let mut used: Vec<u32> = Vec::new();
        let mut idx: Vec<u32> = Vec::with_capacity(tris.len());
        for &i in tris {
            if remap[i as usize] == u32::MAX {
                let v = i as usize;
                let mut color = pack(&m.colors[3 * v..3 * v + 3]);
                if let Some(sky) = &m.sky {
                    // a deck interior's baked sky visibility in the alpha byte (0..254; 255: none), draw.wgsl `shade`.
                    color = (color & 0x00ff_ffff) | (((sky[v].clamp(0.0, 1.0) * 254.0).round() as u32) << 24);
                }
                let pos = [m.positions[3 * v], m.positions[3 * v + 1], m.positions[3 * v + 2]];
                let mut normal = eo_assets::glb::pack_normal(Vec3::new(m.normals[3 * v], m.normals[3 * v + 1], m.normals[3 * v + 2]));
                if let Some(t) = &m.tags && t[v] != 0 {
                    // a part's own coordinate (a lift door leaf's across it, eo-landmarks lift_car.rs `door_tags`)
                    normal |= u32::from(t[v] as u8) << 24;
                } else if let Some(tags) = &finishes && tags[v] != 0 {
                    normal |= u32::from(tags[v]) << 24;
                } else if let Some((site, half, asphalt)) = &gate
                    && color & 0x00ff_ffff == *asphalt && m.normals[3 * v + 1] > 0.8 {
                    let (x, z) = (f64::from(pos[0]), f64::from(pos[2]));
                    let centre = site.deck_point(site.chainage(x, z), 0.0);
                    let across = (x - centre[0]) * site.across[0] + (z - centre[1]) * site.across[1];
                    normal |= (((across / half).clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32) << 24;
                }
                verts.push(Vertex {
                    pos,
                    normal,
                    color,
                });
                remap[v] = (verts.len() - 1) as u32;
                used.push(i);
            }
            idx.push(remap[i as usize]);
        }
        for i in used {
            remap[i as usize] = u32::MAX;
        }
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        let mut shader_motion = false;
        for v in &verts {
            shader_motion |= crate::cluster_geometry::submission::moves_in_shader(ObjectKind::Landmark as u32, v);
            for k in 0..3 {
                mn[k] = mn[k].min(v.pos[k]);
                mx[k] = mx[k].max(v.pos[k]);
            }
        }
        out.push(Chunk { shader_motion, verts, idx, min: mn, max: mx });
    }
    out
}

/// WGSL constants of the landmark surfaces (landmark-surface.js `LANDMARK_SURFACES`,
/// the set's fog cap, the wire rules), generated from the JS export.
pub fn landmarks_constants_wgsl() -> String {
    let js = eo_landmarks::LandmarksJs::get();
    let k = &js.surfaces.kinds;
    let f = |v: f64| format!("{v:.6}");
    let n = |kind: &str, key: &str| f(eo_landmarks::data::num(&k[kind], key));
    let ps = &k["painted-steel"];
    let plate = eo_landmarks::data::pair(ps, "plateM");
    let mut s = String::from("\n// generated by landmarks.rs landmarks_constants_wgsl (eo-landmarks data/landmarks-js.json, the JS tables)\n");
    for (i, [r,g,b]) in eo_landmarks::ground_cover::lawn_palette().into_iter().enumerate() {
        s.push_str(&format!("const LM_LAWN_{i}: vec3<f32> = vec3<f32>({r:.6}, {g:.6}, {b:.6});\n"));
    }
    for (name, v) in [
        ("LM_F_LANDMARK", format!("{}u", F_LANDMARK)),
        ("LM_F_WET_GROUND", format!("{}u", F_WET_GROUND)),
        ("LM_LAKE", format!("{}u", SURFACE_LAKE)),
        ("LM_GARDEN_SOIL", format!("{}u", SURFACE_GARDEN_SOIL)),
        ("LM_PARK_PATH", format!("{}u", SURFACE_PARK_PATH)),
        ("LM_LAKE_STONE", format!("{}u", SURFACE_LAKE_STONE)),
        ("LM_LITTORAL", format!("{}u", SURFACE_LITTORAL)),
        ("LM_PARK_TRAIL", format!("{}u", SURFACE_PARK_TRAIL)),
        ("LM_PARK_STONE", format!("{}u", SURFACE_PARK_STONE)),
        ("LM_PARK_BRIDGE_RUSTIC", f(-19.0)),
        ("LM_PARK_BRIDGE_ROMAN", f(-20.0)),
        ("LM_PARK_BRIDGE_COBBLE", f(-21.0)),
        ("LM_PARK_BRIDGE_BRICK", f(-22.0)),
        ("LM_FERRY_CLOCK_DIAL", f(FERRY_CLOCK_DIAL_TAG as f64)),
        ("LM_FERRY_CLERESTORY", f(FERRY_CLERESTORY_TAG as f64)),
        ("LM_SHOPFRONT", f(SHOPFRONT_TAG as f64)),
        ("LM_FERRY_CONCRETE_FLOOR", f(FERRY_CONCRETE_FLOOR_TAG as f64)),
        ("LM_FERRY_MOSAIC_FLOOR", f(FERRY_MOSAIC_FLOOR_TAG as f64)),
        ("LM_FERRY_PENDANT_OPAL", f(FERRY_PENDANT_OPAL_TAG as f64)),
        ("LM_FERRY_INTERIOR_WARM", f(FERRY_INTERIOR_WARM_TAG as f64)),
        ("LM_SURFACE_SHIFT", format!("{}u", SURFACE_SHIFT)),
        ("LM_SURFACE_HIGH_SHIFT", format!("{}u", SURFACE_HIGH_SHIFT)),
        ("LM_SEA_LEVEL_Y", f(js.sea_level_y)),
        ("LM_FOG_CAP_M", f(js.rules.fog_cap_m)),
        ("LM_WIRE_MIN_PIXELS", f(js.surfaces.wire_min_pixels)),
        ("LM_WIRE_ENVELOPE_M", f(js.wire_drawn_radius_m)),
        ("LM_PS_PATCH_M", n("painted-steel", "patchM")),
        ("LM_PS_PATCH_TONE", n("painted-steel", "patchTone")),
        ("LM_PS_FINE_PATCH_M", n("painted-steel", "finePatchM")),
        ("LM_PS_FINE_PATCH_TONE", n("painted-steel", "finePatchTone")),
        ("LM_PS_GRIME_HEIGHT_M", n("painted-steel", "grimeHeightM")),
        ("LM_PS_GRIME_TONE", n("painted-steel", "grimeTone")),
        ("LM_PS_STREAK_TONE", n("painted-steel", "streakTone")),
        ("LM_PS_CHALK_TONE", n("painted-steel", "chalkTone")),
        ("LM_PS_ROUGH_SPREAD", n("painted-steel", "roughnessSpread")),
        ("LM_PS_CHALK_ROUGH", n("painted-steel", "chalkRoughness")),
        ("LM_PS_PLATE_U", f(plate[0])),
        ("LM_PS_PLATE_V", f(plate[1])),
        ("LM_PS_SEAM_DEPTH", n("painted-steel", "seamDepthM")),
        ("LM_PS_RIVET_PITCH", n("painted-steel", "rivetPitchM")),
        ("LM_PS_RIVET_RADIUS", n("painted-steel", "rivetRadiusM")),
        ("LM_PS_RIVET_HEIGHT", n("painted-steel", "rivetHeightM")),
        ("LM_CO_PATCH_M", n("concrete", "patchM")),
        ("LM_CO_PATCH_TONE", n("concrete", "patchTone")),
        ("LM_CO_LIFT_M", n("concrete", "liftM")),
        ("LM_CO_FORM_M", n("concrete", "formM")),
        ("LM_CO_JOINT_DEPTH", n("concrete", "jointDepthM")),
        ("LM_CO_WET_BAND_M", n("concrete", "wetBandM")),
        ("LM_CO_WET_TONE", n("concrete", "wetTone")),
        ("LM_CO_STREAK_TONE", n("concrete", "streakTone")),
        ("LM_CO_ROUGH_SPREAD", n("concrete", "roughnessSpread")),
        // precast, fin-curtain, gilded-cladding.
        ("LM_PC_PATCH_M", n("precast", "patchM")),
        ("LM_PC_PATCH_TONE", n("precast", "patchTone")),
        ("LM_PC_JOINT_DEPTH", n("precast", "jointDepthM")),
        ("LM_PC_STREAK_TONE", n("precast", "streakTone")),
        ("LM_PC_ROUGH_SPREAD", n("precast", "roughnessSpread")),
        ("LM_FC_MODULE_M", n("fin-curtain", "moduleM")),
        ("LM_FC_FIN_SHARE", n("fin-curtain", "finShare")),
        ("LM_FC_FIN_ROUGH", n("fin-curtain", "finRoughness")),
        ("LM_FC_GLASS_ROUGH", n("fin-curtain", "glassRoughness")),
        ("LM_FC_GLASS_METAL", n("fin-curtain", "glassMetalness")),
        ("LM_FC_FIN_R", f(eo_landmarks::geometry::srgb_hex(eo_landmarks::data::hex(&k["fin-curtain"], "finSrgb"))[0])),
        ("LM_FC_FIN_G", f(eo_landmarks::geometry::srgb_hex(eo_landmarks::data::hex(&k["fin-curtain"], "finSrgb"))[1])),
        ("LM_FC_FIN_B", f(eo_landmarks::geometry::srgb_hex(eo_landmarks::data::hex(&k["fin-curtain"], "finSrgb"))[2])),
        ("LM_GC_GILT_ROUGH", n("gilded-cladding", "giltRoughness")),
        ("LM_GC_GILT_METAL", n("gilded-cladding", "giltMetalness")),
        ("LM_GC_WARM_FROM", n("gilded-cladding", "warmFrom")),
        ("LM_GC_WARM_TO", n("gilded-cladding", "warmTo")),
        ("LM_GC_PATCH_M", n("gilded-cladding", "patchM")),
        ("LM_GC_PATCH_TONE", n("gilded-cladding", "patchTone")),
    ] {
        let ty = if v.ends_with('u') { "u32" } else { "f32" };
        s.push_str(&format!("const {name}: {ty} = {v};\n"));
    }
    s.push_str(&bridges_wgsl(js));
    s
}

/// the bridges' night constants (eo-landmarks lights.rs): the Golden Gate
/// towers' floodlighting and the west span's suspender LEDs.
fn bridges_wgsl(js: &eo_landmarks::LandmarksJs) -> String {
    let feat = eo_landmarks::suspension::features();
    let fl = eo_landmarks::lights::gg_floodlit(js);
    let (bo, ba) = eo_landmarks::lights::bay_axis(js);
    let v2 = |p: [f64; 2]| format!("vec2<f32>({:.6}, {:.6})", p[0], p[1]);
    let mut s = String::new();
    s.push_str(&format!("const LM_FLOOD_ON: bool = {};\nconst LM_LED_ON: bool = {};\n", feat.night, feat.night && feat.wires));
    s.push_str(&format!("const LM_AIR_ON: bool = {};\nconst LM_FLOODS2_ON: bool = {};\n", feat.air && feat.wires, feat.floods && feat.night));
    s.push_str(&format!("const LM_FINISH_ON: bool = {};\nconst LM_CURTAIN_ON: bool = {};\n", feat.finish, feat.curtain && feat.wires));
    let pitch = |d: &serde_json::Value| d["suspenderSpacingM"].as_f64().unwrap_or(15.24);
    s.push_str(&format!(
        "const LM_GG_SUSP_PITCH: f32 = {:.4};\nconst LM_BAY_SUSP_PITCH: f32 = {:.4};\nconst LM_SEA_ALBEDO: f32 = {:.4};\n",
        pitch(&eo_landmarks::golden_gate::data(js).dimensions),
        pitch(&eo_landmarks::bay_bridge::data(js).dimensions),
        eo_landmarks::suspension::SEA_ALBEDO
    ));
    s.push_str(&format!("const LM_GG_ORIGIN: vec2<f32> = {};\nconst LM_GG_AXIS: vec2<f32> = {};\n", v2(fl.origin), v2(fl.axis)));
    for (name, v) in [
        ("LM_GG_SPAN", fl.span),
        ("LM_GG_HP", fl.half_plane),
        ("LM_GG_DECK_Y", fl.deck_y),
        ("LM_GG_TOP_Y", fl.top_y),
        ("LM_GG_HALF_ALONG", fl.half_along),
        ("LM_GG_HALF_ACROSS", fl.half_across),
        ("LM_FLOOD_LUX", fl.lux),
        ("LM_LED_CD", eo_landmarks::lights::LED_CD),
        ("LM_LED_PITCH_M", eo_landmarks::lights::LED_PITCH_M),
    ] {
        s.push_str(&format!("const {name}: f32 = {v:.6};\n"));
    }
    s.push_str(&format!("const LM_FLOOD_RGB: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\n", fl.colour[0], fl.colour[1], fl.colour[2]));
    s.push_str(&format!("const LM_BAY_ORIGIN: vec2<f32> = {};\nconst LM_BAY_AXIS: vec2<f32> = {};\n", v2(bo), v2(ba)));
    s.push_str(&gg_floods_wgsl(js));
    // the decks' lines for the analytic deck shadow (`finish`; eo-landmarks suspension.rs `deck_line`):
    // off when the bridges were not built before the shaders.
    let (gg, bay) = (eo_landmarks::suspension::deck_line("golden-gate-bridge"), eo_landmarks::suspension::deck_line("bay-bridge-west"));
    let arr = |v: Option<[f64; 8]>| format!("array<f32, 8>({})", v.unwrap_or([0.0; 8]).iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", "));
    s.push_str(&format!(
        "const LM_BRIDGE_SCALE_ON: bool = {};\nconst LM_DECKSHADE_ON: bool = {};\nconst LM_GG_DECK: array<f32, 8> = {};\nconst LM_BAY_DECK: array<f32, 8> = {};\nconst LM_BAY_ROUND_M: f32 = {:.3};\n",
        feat.scale,
        feat.finish && gg.is_some() && bay.is_some(),
        arr(gg),
        arr(bay),
        eo_landmarks::bay_bridge::CORNER_ROUNDING_M
    ));
    // the fourth pass's shading (`shade2`, `dielectric`): the Golden Gate's own sky
    // occlusion (its deck line and its legs' stages) and its sea light counted once.
    let g = eo_landmarks::golden_gate::data(js);
    let approach = eo_landmarks::golden_gate::approach_finish();
    let surfaces = eo_landmarks::golden_gate::surveyed_surfaces();
    let mesh = eo_landmarks::golden_gate::safety_net::enabled();
    s.push_str(&format!("const LM_GG_SURFACES: bool = {surfaces};\nconst LM_GG_NET: bool = {mesh};\n"));
    s.push_str(&crate::scene::terrain_detail::marin_ground::atlas_constants());
    let (unit_length, unit_height, median_edge) = if approach {
        let paths = eo_data::DataPaths::discover().expect("bridge standards data path");
        let standards = eo_data::CaStandards::load(&paths).expect("bridge standards");
        let unit = |key| standards.metric_key("golden-gate-moveable-median", key).expect("installed Golden Gate barrier dimensions");
        let ca = eo_landmarks::suspension::DeckStandards::load(&standards).expect("bridge deck standards");
        (unit("length"), unit("height"), ca.median_edge())
    } else { (1.0, 1.0, 0.0) };
    let half = eo_landmarks::data::num(&g.dimensions, "roadwayM") * 0.5;
    let lane = (half - median_edge) / eo_landmarks::data::num(&g.dimensions, "lanesPerDirection");
    s.push_str(&format!("const LM_BRIDGE_MARKINGS: bool = {};\nconst LM_BAY_PAVEMENT: bool = {};\n", bridge_deck_markings(), bay_bridge_pavement()));
    s.push_str(&format!("const LM_GG_WHEELS: bool = {};\nconst LM_GG_ROAD_HALF: f32 = {half:.6};\nconst LM_GG_MEDIAN_EDGE: f32 = {median_edge:.6};\nconst LM_GG_LANE: f32 = {lane:.6};\n", eo_landmarks::golden_gate::wheel_wear()));
    s.push_str(&format!("const LM_GG_APPROACH: bool = {approach};\nconst LM_GG_MEDIAN_PITCH: f32 = {unit_length:.6};\nconst LM_GG_MEDIAN_HEIGHT: f32 = {unit_height:.6};\n"));
    // Landmark object kinds 9 and 10 use exact sRGB decoding in the vertex stage.
    // (`--deck-wear`) the lanes the wear follows: the cited median and lane count.
    // (`--zip-barrier`) the movable median's units, their length from the standards table.
    let zip_pitch = if eo_landmarks::bridge_roads::zip_barrier() {
        let paths = eo_data::DataPaths::discover().expect("bridge standards data path");
        let standards = eo_data::CaStandards::load(&paths).expect("bridge standards");
        standards.metric_key("golden-gate-moveable-median", "length").expect("barrier unit length")
    } else { 0.0 };
    s.push_str(&format!("const LM_ZIP_PITCH: f32 = {zip_pitch:.6};\n"));
    let (dw_edge, dw_lane) = if crate::surface_wear::deck_wear() {
        let paths = eo_data::DataPaths::discover().expect("bridge standards data path");
        let standards = eo_data::CaStandards::load(&paths).expect("bridge standards");
        let ca = eo_landmarks::suspension::DeckStandards::load(&standards).expect("bridge deck standards");
        let edge = ca.median_edge();
        (edge, (half - edge) / eo_landmarks::data::num(&g.dimensions, "lanesPerDirection"))
    } else { (0.0, 1.0) };
    s.push_str(&format!("const LM_DECK_WEAR: bool = {};\nconst LM_DW_EDGE: f32 = {dw_edge:.6};\nconst LM_DW_LANE: f32 = {dw_lane:.6};\nconst LM_STEEL_PLATES: bool = {};\nconst LM_BEACH_MARKS: bool = {};\nconst LM_PAINT_WEATHER: bool = {};\n", crate::surface_wear::deck_wear(), crate::surface_wear::steel_plates(), crate::surface_wear::beach_marks(), crate::surface_wear::paint_weather()));
    for (name, key) in [("PAVEMENT", "asphaltSrgb"), ("MEDIAN", "barrierSrgb"), ("STRIPE", "yellowSrgb"), ("WHITE", "whiteSrgb"), ("WALK", "sidewalkSrgb")] {
        let [r,g,b] = eo_landmarks::geometry::srgb_hex(eo_landmarks::data::hex(&g.dimensions, key));
        s.push_str(&format!("const LM_GG_{name}: vec3<f32> = vec3<f32>({r:.8}, {g:.8}, {b:.8});\n"));
    }
    let w = js.sea_level_y;
    let stages = g.leg_stages.iter().map(|st| format!("vec4<f32>({:.4}, {:.4}, {:.4}, {:.4})", w + st[0], w + st[1], st[2] / 2.0, st[3] / 2.0)).collect::<Vec<_>>();
    // the chainages between which the Golden Gate stands over the strait (the
    // shore-end pylon S1 to the Marin anchorage): the sea's light replaces the
    // ground's there, the land's stays outside.
    let site = eo_landmarks::golden_gate::Site::new(&g);
    let ch = |k: &str| site.chainage(g.supports[k].centre[0], g.supports[k].centre[1]);
    let joints = eo_landmarks::golden_gate::expansion_joints(&g, &site);
    s.push_str(&format!("const LM_GG_COURSE: bool = {};\nconst LM_GG_JOINTS: vec2<f32> = {};\n",
        eo_landmarks::golden_gate::deck_pavement(), v2(joints)));
    // the rough-board-formed concrete (`pylons`; eo-landmarks golden_gate/pylons.rs): INFERRED a
    // nominal 1 x 6 board (5.5 in) 8 ft long, at the structure's scale, its tone within 6 %, the
    // joints' ridge 4 mm.
    let h = eo_landmarks::golden_gate::structure_scale();
    s.push_str(&format!(
        "const LM_BOARDFORM_ON: bool = {};\nconst LM_GG_BOARD_M: vec2<f32> = vec2<f32>({:.4}, {:.4});\nconst LM_GG_BOARD_TONE: f32 = 0.06;\nconst LM_GG_BOARD_RIDGE_M: f32 = 0.004;\n",
        feat.pylons && feat.finish,
        5.5 * 0.0254 * h,
        8.0 * 0.3048 * h
    ));
    s.push_str(&bridges5_wgsl(js));
    s.push_str(&bridges6_wgsl(js));
    let gg_lens_rgb = eo_landmarks::lights::golden_gate_lens();
    let gg_lens_cd = eo_landmarks::golden_gate::amber_lens_luminance();
    let bay_lens_rgb = eo_landmarks::bay_bridge::lower_lights::led_colour_linear();
    let bay_lens_cd = eo_landmarks::bay_bridge::lower_lights::hdr_lens_luminance(js);
    s.push_str(&format!(
        "const LM_GG_LENS_RGB: vec3<f32> = vec3<f32>({:.5}, {:.5}, {:.5});\nconst LM_GG_LENS_CD: vec2<f32> = vec2<f32>({:.2}, {:.2});\nconst LM_BAY_LOWER_LENS_RGB: vec3<f32> = vec3<f32>({:.5}, {:.5}, {:.5});\nconst LM_BAY_LOWER_LENS_CD: f32 = {:.2};\n",
        gg_lens_rgb[0], gg_lens_rgb[1], gg_lens_rgb[2],
        gg_lens_cd[0], gg_lens_cd[1],
        bay_lens_rgb[0], bay_lens_rgb[1], bay_lens_rgb[2],
        bay_lens_cd,
    ));
    s.push_str(&format!("const LM_GG_WATER_C: vec2<f32> = vec2<f32>({:.3}, {:.3});\n", ch("archNorth"), ch("northAnchor")));
    s.push_str(&format!(
        "const LM_SHADE2_ON: bool = {};\nconst LM_BAY_SHADE2_ON: bool = {};\nconst LM_DIELECTRIC_ON: bool = {};\nconst LM_GG_STAGE_N: u32 = {}u;\nconst LM_GG_STAGES: array<vec4<f32>, {}> = array<vec4<f32>, {}>({});\n",
        feat.shade2 && feat.finish && gg.is_some(),
        feat.shade2 && feat.finish && bay.is_some(),
        feat.dielectric && feat.finish,
        stages.len(),
        stages.len(),
        stages.len(),
        stages.join(", ")
    ));
    s
}

/// The fifth pass's constants (round 3's bridge finish; eo-landmarks
/// suspension.rs `BridgeFeatures::paint2` .. `cable_detail`): the paint's
/// weathering, the concrete's, the legs' cells and the casings as drawn (for
/// their own shadow and occlusion past the shadow maps), and the radiance
/// probe (`EO_BRIDGE_PROBE`, a debugging view, off unless set: a mask of the
/// terms a Golden Gate painted surface keeps, landmarks_surface.wgsl `lm_probe`).
fn bridges5_wgsl(js: &eo_landmarks::LandmarksJs) -> String {
    let f = eo_landmarks::suspension::features();
    let h = eo_landmarks::golden_gate::structure_scale();
    let cell = eo_landmarks::golden_gate::cell_m(h);
    let (casings, members) = eo_landmarks::golden_gate::drawn_casings(js);
    let probe: u32 = 0;
    let mut s = String::new();
    s.push_str(&format!(
        "const LM_WEATHER_ON: bool = {};\nconst LM_CONCRETE2_ON: bool = {};\nconst LM_LEGCELLS_ON: bool = {};\nconst LM_PROBE: u32 = {}u;\n",
        f.weathering && f.finish,
        f.concrete2 && f.finish,
        f.leg_cells && f.detail && f.finish,
        probe
    ));
    s.push_str(&format!(
        "const LM_GG_CELL_M: f32 = {:.5};\nconst LM_GG_RECESS_M: f32 = {:.5};\nconst LM_GG_NOTCH_M: f32 = {:.5};\nconst LM_GG_PANEL_MAX: f32 = {:.3};\n",
        cell,
        eo_landmarks::golden_gate::legs_recess_cells() * cell,
        eo_landmarks::golden_gate::legs_notch_cells() * cell,
        eo_landmarks::golden_gate::legs_panel_max_cells()
    ));
    let n = casings.len().max(1);
    let list = if casings.is_empty() { "vec4<f32>(0.0, -1.0, 0.0, 0.0)".to_string() } else { casings.iter().map(|c| format!("vec4<f32>({:.4}, {:.4}, {:.4}, {:.4})", c[0], c[1], c[2], c[3])).collect::<Vec<_>>().join(", ") };
    s.push_str(&format!("const LM_GG_CASING_N: u32 = {}u;\nconst LM_GG_CASINGS: array<vec4<f32>, {n}> = array<vec4<f32>, {n}>({list});\n", casings.len()));
    s.push_str(&format!(
        "const LM_GG_CASE_SET: f32 = {:.4};\nconst LM_GG_LIP: vec2<f32> = vec2<f32>({:.4}, {:.4});\nconst LM_GG_RIB: vec3<f32> = vec3<f32>({:.4}, {:.4}, {:.4});\n",
        members[0], members[1], members[2], members[3], members[4], members[5]
    ));
    s
}

/// The sixth pass's constants (the Golden Gate's aging; eo-landmarks
/// golden_gate/aging.rs, where each value's source is given, and suspension.rs
/// `BridgeFeatures::matte` .. `concrete_age`): every switch needs `finish`
/// (the bridges' own coat and concrete), the paint's need round 3's
/// weathering and the concrete's round 3's concrete.
fn bridges6_wgsl(js: &eo_landmarks::LandmarksJs) -> String {
    use eo_landmarks::golden_gate::aging as a;
    let f = eo_landmarks::suspension::features();
    let v3 = |c: [f64; 3]| format!("vec3<f32>({:.4}, {:.4}, {:.4})", c[0], c[1], c[2]);
    let v2 = |c: [f64; 2]| format!("vec2<f32>({:.4}, {:.4})", c[0], c[1]);
    let pylons = a::pylons().unwrap_or(&[]);
    let n = pylons.len().max(1);
    let list = if pylons.is_empty() { "vec4<f32>(0.0, -1e4, 0.0, -1e4)".to_string() } else { pylons.iter().map(|p| format!("vec4<f32>({:.3}, {:.3}, {:.3}, {:.3})", p[0], p[1], p[2], p[3])).collect::<Vec<_>>().join(", ") };
    let paint = f.finish && f.weathering;
    let mut s = String::new();
    s.push_str(&format!(
        "const LM_AGE_MATTE_ON: bool = {};\nconst LM_AGE_FADE_ON: bool = {};\nconst LM_AGE_GRIME_ON: bool = {};\nconst LM_AGE_UNDER_ON: bool = {};\nconst LM_AGE_CONCRETE_ON: bool = {};\n",
        f.matte && f.finish,
        f.fade && paint,
        f.grime && paint,
        f.underside && paint,
        f.concrete_age && f.concrete2 && f.finish
    ));
    s.push_str(&format!(
        "const LM_AGE_ROUGH: f32 = {:.3};\nconst LM_AGE_CHALK: f32 = {:.3};\nconst LM_AGE_CHALK_RGB: vec3<f32> = {};\nconst LM_AGE_CHALK_SHELTER: f32 = {:.3};\n",
        a::PAINT_AGED_ROUGHNESS,
        a::CHALK_SHARE,
        v3(a::CHALK_LINEAR),
        a::CHALK_SHELTERED
    ));
    s.push_str(&format!(
        "const LM_AGE_PATCH_M: vec2<f32> = {};\nconst LM_AGE_TONE: f32 = {:.3};\nconst LM_AGE_REPAINT_M: vec2<f32> = {};\nconst LM_AGE_REPAINT_SHARE: f32 = {:.3};\nconst LM_AGE_REPAINT_TONE: f32 = {:.3};\n",
        v2(a::AGE_PATCH_M),
        a::AGE_TONE,
        v2(a::REPAINT_M),
        a::REPAINT_SHARE,
        a::REPAINT_TONE
    ));
    s.push_str(&format!(
        "const LM_AGE_STREAK_M: vec2<f32> = vec2<f32>({:.3}, {:.3});\nconst LM_AGE_STREAK_TONE: f32 = {:.3};\nconst LM_AGE_STREAK_DECAY_M: f32 = {:.3};\nconst LM_AGE_STREAK_RUST: f32 = {:.3};\nconst LM_AGE_BASE_M: f32 = {:.3};\nconst LM_AGE_BASE_TONE: f32 = {:.3};\n",
        a::STREAK_PITCH_M,
        a::STREAK_RUN_M,
        a::STREAK_TONE,
        a::STREAK_DECAY_M,
        a::STREAK_RUST,
        a::BASE_M,
        a::BASE_TONE
    ));
    s.push_str(&format!(
        "const LM_AGE_LATTICE_T: f32 = {:.3};\nconst LM_AGE_UNDER_SKY: f32 = {:.3};\nconst LM_AGE_UNDER_DIRT: f32 = {:.3};\nconst LM_AGE_UNDER_OUTER: f32 = {:.3};\nconst LM_AGE_SEA_FOOT_M: f32 = {:.3};\nconst LM_AGE_SEA_FOOT_RGB: vec3<f32> = {};\n",
        a::LATTICE_TRANSMIT,
        a::UNDER_SKY,
        a::UNDER_DIRT,
        a::UNDER_OUTER,
        a::SEA_FOOT_M,
        v3(a::SEA_FOOT_LINEAR)
    ));
    s.push_str(&format!(
        "const LM_AGE_RUNOFF: vec3<f32> = vec3<f32>({:.3}, {:.3}, {:.3});\nconst LM_AGE_WALL: vec2<f32> = vec2<f32>({:.3}, {:.3});\nconst LM_AGE_EFFLOR: f32 = {:.3};\nconst LM_AGE_EFFLOR_RGB: vec3<f32> = {};\nconst LM_AGE_FOOT: vec2<f32> = vec2<f32>({:.3}, {:.3});\n",
        a::RUNOFF_PITCH_M,
        a::RUNOFF_TONE,
        a::RUNOFF_DECAY_M,
        a::WALL_PITCH_M,
        a::WALL_TONE,
        a::EFFLOR_SHARE,
        v3(a::EFFLOR_LINEAR),
        a::FOOT_M,
        a::FOOT_TONE
    ));
    // the deck's centre line off the straight frame (the approaches' curve, golden_gate.rs
    // `Site::centre_offset`), sampled over the deck's length: the truss planes stand either side of it.
    let site = eo_landmarks::golden_gate::Site::new(&eo_landmarks::golden_gate::data(js));
    let (c0, c1) = eo_landmarks::suspension::deck_line("golden-gate-bridge").map_or((0.0, 1.0), |d| (d[0], d[5]));
    const OFFSET_N: usize = 96;
    let offsets = (0..OFFSET_N).map(|i| format!("{:.3}", site.centre_offset(c0 + (c1 - c0) * i as f64 / (OFFSET_N - 1) as f64))).collect::<Vec<_>>().join(", ");
    s.push_str(&format!("const LM_GG_OFFSET_C: vec2<f32> = vec2<f32>({c0:.3}, {c1:.3});\nconst LM_GG_OFFSET: array<f32, {OFFSET_N}> = array<f32, {OFFSET_N}>({offsets});\n"));
    s.push_str(&format!("const LM_GG_PYLON_N: u32 = {}u;\nconst LM_GG_PYLONS: array<vec4<f32>, {n}> = array<vec4<f32>, {n}>({list});\n", pylons.len()));
    s
}

/// A Golden Gate tower's 12 placed floods and the members that shadow them
/// (`BridgeFeatures::floods`, eo-landmarks lights.rs `gg_tower_floods`), in
/// the tower's frame (c along the span, s across it, y up).
fn gg_floods_wgsl(js: &eo_landmarks::LandmarksJs) -> String {
    let (floods, fl) = eo_landmarks::lights::gg_tower_floods(js);
    let below = eo_landmarks::lights::gg_floodlit_below(js);
    let v3 = |p: [f64; 3]| format!("vec3<f32>({:.5}, {:.5}, {:.5})", p[0], p[1], p[2]);
    let list = |f: &dyn Fn(&eo_landmarks::lights::Flood) -> [f64; 3]| floods.iter().map(|x| v3(f(x))).collect::<Vec<_>>().join(", ");
    let n = floods.len();
    let n_above = floods.iter().filter(|x| !x.below).count();
    // the portal struts as drawn (golden_gate.rs `drawn_struts`: the casings and the laced
    // bracing with the fourth pass; with `floods`, the ones under the deck too: the
    // below-roadway lights'): (y0, y1, half along, half span between the legs' centre
    // planes, less half a leg).
    let all = eo_landmarks::suspension::features().floods;
    let drawn = eo_landmarks::golden_gate::drawn_struts(js);
    let struts: Vec<String> = drawn.iter().filter(|st| all || st[0] > fl.deck_y).map(|st| format!("vec4<f32>({:.4}, {:.4}, {:.4}, {:.4})", st[0], st[1], st[2] / 2.0, fl.half_plane - 0.5 * fl.half_across)).collect();
    let ns = struts.len().max(1);
    let struts = if struts.is_empty() { "vec4<f32>(0.0, 0.0, 0.0, 0.0)".to_string() } else { struts.join(", ") };
    let mut s = String::new();
    s.push_str(&format!("const LM_GG_FLOOD_NA: u32 = {n_above}u;\nconst LM_FLOOD_LUX_B: f32 = {:.5};\nconst LM_GG_UNDER_Y: f32 = {:.4};\nconst LM_GG_BASE_Y: f32 = {:.4};\n", below.lux, below.under_y, below.base_y));
    s.push_str(&format!("const LM_GG_FLOOD_N: u32 = {n}u;\nconst LM_GG_FLOOD_POS: array<vec3<f32>, {n}> = array<vec3<f32>, {n}>({});\n", list(&|x| x.pos)));
    s.push_str(&format!("const LM_GG_FLOOD_AIM: array<vec3<f32>, {n}> = array<vec3<f32>, {n}>({});\n", list(&|x| x.aim)));
    s.push_str(&format!("const LM_GG_STRUT_N: u32 = {ns}u;\nconst LM_GG_STRUTS: array<vec4<f32>, {ns}> = array<vec4<f32>, {ns}>({struts});\n"));
    let (inner, outer) = (eo_landmarks::lights::FLOOD_INNER_DEG.to_radians().cos(), eo_landmarks::lights::FLOOD_OUTER_DEG.to_radians().cos());
    let [p0, p1] = eo_landmarks::lights::FLOOD_PROFILE;
    s.push_str(&format!("const LM_FLOOD_COS_IN: f32 = {inner:.6};\nconst LM_FLOOD_COS_OUT: f32 = {outer:.6};\nconst LM_FLOOD_PROFILE: vec2<f32> = vec2<f32>({p0:.4}, {p1:.4});\n"));
    s
}

/// Marks a landmark light in `GpuLampLight::kind` (the props' lamps carry their `eo_props::Model`).
pub const LIGHT_KIND_LANDMARK: u32 = 0xffff_ff00;

/// The landmarks' lights as the street lamps' GPU records (props2
/// `GpuLampLight`, the layout the night lighting reads from `PropsGpu::lights_buffer`).
pub fn gpu_lights(lights: &[eo_landmarks::LandmarkLight]) -> Vec<crate::props::GpuLampLight> {
    lights
        .iter()
        .map(|l| crate::props::GpuLampLight {
            pos: [l.pos[0] as f32, l.pos[1] as f32, l.pos[2] as f32],
            range: l.range_m,
            colour: l.colour_linear,
            intensity: l.intensity,
            angle: l.angle,
            penumbra: l.penumbra,
            decay: l.decay,
            source_lift: l.source_lift_m,
            kind: LIGHT_KIND_LANDMARK,
            pad: [0; 3],
        })
        .collect()
}

/// The landmarks' lights as lamps of the sky slice's clustered gather (the
/// static list beside the fallback street lamps, `SkyGpu::set_lamps`: the
/// clusters, the luminaire sprites, the glitter in the bay). Each is the JS
/// lamp practical as the props lamps are read (sky_lights.wgsl
/// `lights_props`): the source `source_lift_m` over the light, aimed down, its
/// cone and penumbra; the intensity from the JS's light units to candela
/// (`props_k = lamp_k / lamp_units_per_lux` there, `lamp_k` here). An omni
/// light (cone >= 90 deg) is a point light; a spot is shaded through the
/// street luminaire's cone. The JS bridges carry none, so this is empty.
pub fn sky_lamps(lights: &[eo_landmarks::LandmarkLight]) -> Vec<eo_sky::lights::LampLight> {
    use eo_sky::lights::{LampKind, LampLight};
    lights
        .iter()
        .map(|l| {
            let angle = l.angle as f64;
            LampLight {
                pos: [l.pos[0], l.pos[1] + l.source_lift_m as f64, l.pos[2]],
                candela: l.intensity as f64 / eo_sky::night::lamp_units_per_lux(),
                color: l.colour_linear.map(|c| c as f64),
                range: l.range_m as f64,
                // a point light hung under its mount (`base` above it) is marked by an upward axis,
                // which a point light's cone never reads: sky_fx.wgsl draws no lens or halo for it.
                // (a flashing beacon's phase rides in `dir.x`: a negative penumbra, lights.rs)
                dir: [(-l.penumbra as f64).max(0.0), if angle >= std::f64::consts::PI - 1e-6 && l.base[1] > l.pos[1] { 1.0 } else { -1.0 }, 0.0],
                cos_outer: angle.cos(),
                cos_inner: (angle * (1.0 - l.penumbra as f64)).cos(),
                kind: if angle >= std::f64::consts::FRAC_PI_2 - 1e-6 { LampKind::Point } else { LampKind::Street },
            }
        })
        .collect()
}

/// The set's near rule for cull.wgsl's `lod` (landmark-registry.js `LANDMARK_SET_RULES`).
pub fn cull_constants_wgsl() -> String {
    let r = &eo_landmarks::LandmarksJs::get().rules;
    format!("\n// generated by landmarks.rs (LANDMARK_SET_RULES)\nconst LM_NEAR_M: f32 = {:.3};\nconst LM_HYSTERESIS_M: f32 = {:.3};\n", r.near_m, r.hysteresis_m)
}

pub const PALACE_LAWN_LAYERS: &str = "--palace-lawn-layers";
pub const NO_PALACE_LAWN_LAYERS: &str = "--no-palace-lawn-layers";
pub const PALACE_TURF_COVER: &str = "--palace-turf-cover";
pub const NO_PALACE_TURF_COVER: &str = "--no-palace-turf-cover";

pub fn lawn_options(args: &[String]) -> (bool, bool) {
    let has = |name| args.iter().any(|s| s == name);
    let layers = eo_landmarks::palace::garden_args(args) && has(PALACE_LAWN_LAYERS) && !has(NO_PALACE_LAWN_LAYERS);
    (layers, layers && has(PALACE_TURF_COVER) && !has(NO_PALACE_TURF_COVER))
}

fn palace_lawn_options() -> (bool, bool) {
    static ON: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lawn_options(&std::env::args().collect::<Vec<_>>()))
}

fn palace_lawn_layers() -> bool {
    palace_lawn_options().0
}

fn palace_turf_cover() -> bool {
    palace_lawn_options().1
}

// The map is available before the renderer fans out shader compilation.
// Shader inspection can happen earlier, so it must not cache a missing walk.
static PALACE_WALK_WIDTH: std::sync::RwLock<Option<f64>> = std::sync::RwLock::new(None);

/// Resolve the same two map ways as the paved mesh, only when its turf is active.
pub fn set_palace_walk_width(resolve: impl FnOnce() -> Option<f64>) {
    let width = if palace_turf_cover() && eo_landmarks::palace::verge() { resolve() } else { None };
    *PALACE_WALK_WIDTH.write().unwrap() = width;
}

// Evaluate the actual paving chords, including the bends at both ends.
// Each range shares a padded box so only short, nearby runs reach the
// distance calculation. Off builds have no segment table or walk query.
fn palace_edge_wgsl(enabled: bool) -> String {
    use std::fmt::Write;
    let mut src = String::from("fn palace_edge_distance(p: vec2<f32>) -> f32 {\n    var d2 = 1.0;\n");
    if enabled {
        let mut segments = eo_landmarks::palace::lawn_edge_segments();
        if let Some(width) = *PALACE_WALK_WIDTH.read().unwrap() {
            eo_landmarks::palace::verge_edges(width, |a, b| segments.push([a, b]));
        }
        for run in segments.chunks(4) {
            let mut lo = [f64::INFINITY; 2];
            let mut hi = [f64::NEG_INFINITY; 2];
            for point in run.iter().flatten() {
                for i in 0..2 {
                    lo[i] = lo[i].min(point[i] - 1.);
                    hi[i] = hi[i].max(point[i] + 1.);
                }
            }
            writeln!(src, "    if (all(p >= vec2<f32>({:.6}, {:.6})) && all(p <= vec2<f32>({:.6}, {:.6}))) {{",
                     lo[0], lo[1], hi[0], hi[1]).unwrap();
            for &[[x, z], [u, v]] in run {
                let (dx, dz) = (u - x, v - z);
                writeln!(src, "        d2 = min(d2, palace_chord_d2(p - vec2<f32>({x:.6}, {z:.6}), vec2<f32>({dx:.6}, {dz:.6})));").unwrap();
            }
            src.push_str("    }\n");
        }
    }
    src.push_str("    return sqrt(d2);\n}\n");
    src
}

/// The landmarks' WGSL appended to the city shader (look.rs `city_shader_source`):
/// the landmark surfaces, then the shore's ground and wall surfaces
/// (`shore_surface.wgsl`, which uses the former's helpers).
/// `--true-floods` (off; `--no-true-floods`; lab toggle `true_floods` at start-up): floodlit stone
/// powered for its measured level (`level_floods`).
pub const FLOOD_SWITCHES: [&str; 2] = ["--true-floods", "--no-true-floods"];

pub fn accepts_flood(arg: &str) -> bool {
    FLOOD_SWITCHES.contains(&arg)
}

pub fn true_floods() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let launched = *ON.get_or_init(|| std::env::args().filter(|a| accepts_flood(a)).last().is_some_and(|a| a == FLOOD_SWITCHES[0]));
    crate::lab::toggle_bool("true_floods", launched)
}

/// What floodlit pale stone is lit to (cd/m2; photographs and measurements put it at 5 to 12, and
/// ASCE J. Archit. Eng. 10.1061/(ASCE)AE.1943-5568.0000559 finds 4.4 enough against a sky of 0.5)
/// and the reflectance it is reckoned with. At 8 the Ferry's front was the one thing too bright on
/// the night film (`look-check.py night`).
const FLOOD_STONE_NITS: f64 = 6.0;
const FLOOD_STONE_RHO: f64 = 0.7;

/// The lux that puts the stone at its level (L = E rho / pi).
fn flood_lux() -> f64 {
    FLOOD_STONE_NITS * std::f64::consts::PI / FLOOD_STONE_RHO
}

/// `lm_flood3`'s light (lux) from a projector row on a face at `p` with normal `n`.
fn flood_row_lux(r: &[f32; 12], p: [f64; 3], n: [f64; 3]) -> f64 {
    let d: [f64; 3] = std::array::from_fn(|k| f64::from(r[k]) - p[k]);
    let d2 = d.iter().map(|v| v * v).sum::<f64>().max(0.25);
    let l = d.map(|v| v / d2.sqrt());
    let ct = -(0..3).map(|k| l[k] * f64::from(r[4 + k])).sum::<f64>();
    let (co, ci) = (f64::from(r[7]), f64::from(r[8]));
    let t = ((ct - co) / (ci - co).max(1e-6)).clamp(0.0, 1.0);
    let beam = t * t * (3.0 - 2.0 * t) + if ct >= 0.0 { f64::from(r[9]) } else { 0.0 };
    let nl = (0..3).map(|k| n[k] * l[k]).sum::<f64>().max(0.0);
    f64::from(r[3]) * beam * nl / d2.max(25.0)
}

/// (`--true-floods`) One rule for every floodlit landmark: each flood's candela (INFERRED, from
/// the level wanted, its distance and its beam) is such that the stone where it aims takes
/// `flood_lux` from all the floods of that face together. Off the aim the geometry says: the
/// inverse square makes the fall-off.
fn level_floods(rows: &mut [[f32; 12]], faces: &[Option<([f64; 3], [f64; 3])>]) {
    let want = flood_lux();
    for _ in 0..40 {
        let gain: Vec<f64> = faces
            .iter()
            .map(|f| {
                let Some((p, n)) = f else { return 1.0 };
                // the floods that light this face: those aimed at a face turned the same way
                let got: f64 = rows.iter().zip(faces).filter(|(_, o)| o.is_some_and(|o| (0..3).map(|k| o.1[k] * n[k]).sum::<f64>() > 0.5)).map(|(r, _)| flood_row_lux(r, *p, *n)).sum();
                if got > 1e-9 { (want / got).sqrt() } else { 1.0 }
            })
            .collect();
        rows.iter_mut().zip(gain).for_each(|(r, g)| r[3] = (f64::from(r[3]) * g) as f32);
    }
}

pub fn city_wgsl() -> String {
    let garden_scale = if eo_landmarks::palace::garden() { eo_data::groundscale::scale().recip() } else { 0.0 };
    landmarks_constants_wgsl() + &authored_constants_wgsl()
        // (`--interior-light`) no baked glow in the Ferry Building's hall
        + &crate::room_base::landmarks(crate::wgsl!("landmarks_surface.wgsl").to_string(), crate::room_base::asked())
        + crate::wgsl!("shore_surface.wgsl")
        + &format!("\nconst PALACE_GARDEN_INV: f32 = {garden_scale:.9};\n")
        + &format!("const PALACE_HALL_INV: f32 = {:.9};\n", if eo_landmarks::palace::event_hall() { eo_data::groundscale::scale().recip() } else { 0.0 })
        + &format!("const PALACE_LAWN_LAYERS: bool = {};\n", palace_lawn_layers())
        + &format!("const PALACE_TURF_COVER: bool = {};\n", palace_turf_cover())
        + &format!("const PALACE_VERGE: bool = {};\n", eo_landmarks::palace::verge())
        + &format!("const CINEMATIC_SURFACES: bool = {};\n", crate::cine_post::cinematic_surfaces())
        + crate::wgsl!("palace_turf.wgsl")
        + &palace_edge_wgsl(palace_lawn_layers())
        + crate::wgsl!("palace_surface.wgsl")
        + crate::wgsl!("palace_drift.wgsl")
}

/// Contiguous index slice of wire members belonging to one bridge/landmark group,
/// paired with a conservative world-space AABB for CPU frustum culling.
#[derive(Clone, Copy, Debug)]
struct WireRange {
    first_index: u32,
    index_count: u32,
    min: [f32; 3],
    max: [f32; 3],
}

fn wire_box_in_frustum(min: [f32; 3], max: [f32; 3], planes: &[[f32; 4]; 6]) -> bool {
    for pl in planes {
        let vx = if pl[0] >= 0.0 { max[0] } else { min[0] };
        let vy = if pl[1] >= 0.0 { max[1] } else { min[1] };
        let vz = if pl[2] >= 0.0 { max[2] } else { min[2] };
        if pl[0] * vx + pl[1] * vy + pl[2] * vz + pl[3] < 0.0 {
            return false;
        }
    }
    true
}

/// The members' draw and (`BridgeFeatures::wires`) overlay.
type WirePipes = (wgpu::RenderPipeline, Option<wgpu::RenderPipeline>);

/// The members' pipelines, from the WGSL in force (`LandmarksGpu::new`, and again in the
/// resident lab: `lab_pipes_build`).
fn wire_pipelines(d: &wgpu::Device, draw_bgl: &wgpu::BindGroupLayout, main_bgl: &wgpu::BindGroupLayout, bgl: &wgpu::BindGroupLayout, sample_count: u32) -> WirePipes {
    let round = ROUND_WIRES.load(std::sync::atomic::Ordering::Relaxed);
    // (`BridgeFeatures::wire_sky`) the overlay's aerial sky colours per vertex.
    let sky_vertex = eo_landmarks::suspension::features().wire_sky;
    let mut joints = false;
    for flag in std::env::args() {
        match flag.as_str() {
            "--bridge-wire-joints" => joints = true,
            "--no-bridge-wire-joints" => { joints = false; break; }
            _ => {}
        }
    }
    let src = format!("{}\nconst LM_WIRE_JOINTS: bool = {joints};\nconst LM_WIRE_ROUND: bool = {round};\nconst LM_WIRE_AERIAL_VERTEX: bool = {sky_vertex};\n{}", crate::look::city_shader_source_wire(), crate::fog_sea::patch_wire(crate::wgsl!("landmarks_wire.wgsl"), crate::fog_sea::compiled()));
    let module = crate::pipeline_threads::module(d, Some("landmarks_wire.wgsl"), &src);
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("landmark-wires-layout"), bind_group_layouts: &[Some(draw_bgl), Some(main_bgl), Some(bgl)], immediate_size: 0 });
    let attrs = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 12, shader_location: 1 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 16, shader_location: 2 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 28, shader_location: 3 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 32, shader_location: 4 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 44, shader_location: 5 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 48, shader_location: 6 },
    ];
    let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("landmark-wires"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("lm_wire_vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<WireVertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
        },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("lm_wire_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    });
    // the overlay: one sample (the resolved frame), the same groups and vertices.
    let overlay = eo_landmarks::suspension::features().wires.then(|| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("landmark-wires-overlay"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("lm_wire2_vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<WireVertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("lm_wire2_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::COLOR })],
            }),
            multiview_mask: None,
            cache: None,
        })
    });
    (pipeline, overlay)
}

/// The wire members on the GPU.
pub struct LandmarksGpu {
    /// (the resident lab) the pipelines' builder.
    lab: Option<Box<dyn Fn() -> WirePipes + Send + Sync>>,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
    ranges: Vec<WireRange>,
    pipeline: wgpu::RenderPipeline,
    /// `BridgeFeatures::wires`: the members over the resolved frame (single
    /// sample, depth read only), instead of `pipeline` in the glass pass.
    overlay: Option<wgpu::RenderPipeline>,
    bg: wgpu::BindGroup,
    pub bytes: u64,
}

pub struct WireInit<'a> {
    pub device: &'a wgpu::Device,
    pub draw_bgl: &'a wgpu::BindGroupLayout,
    pub main_bgl: &'a wgpu::BindGroupLayout,
    pub group_buf: &'a wgpu::Buffer,
    pub sample_count: u32,
    pub vertices: &'a [WireVertex],
    pub indices: &'a [u32],
    /// The atmosphere's sky-view table (`SkyGpu::atmo_tables`), for the members' aerial perspective.
    pub sky_view: &'a wgpu::TextureView,
}

impl LandmarksGpu {
    pub fn new(w: &WireInit) -> Option<Self> {
        use wgpu::util::DeviceExt;
        if w.indices.is_empty() {
            return None;
        }
        let d = w.device;
        let vbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("landmark-wires-v"), contents: bytemuck::cast_slice(w.vertices), usage: wgpu::BufferUsages::VERTEX });
        let ibuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("landmark-wires-i"), contents: bytemuck::cast_slice(w.indices), usage: wgpu::BufferUsages::INDEX });
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("landmark-wires-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                // the sky-view table and its sampler (the overlay's aerial perspective; its
                // zenith gain is read in the vertex stage, `lm_atmo_gain`).
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let lin = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("landmark-wires-sky"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("landmark-wires-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: w.group_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(w.sky_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&lin) },
            ],
        });
        let make = {
            let (d, draw_bgl, main_bgl, sample_count) = (d.clone(), w.draw_bgl.clone(), w.main_bgl.clone(), w.sample_count);
            move || wire_pipelines(&d, &draw_bgl, &main_bgl, &bgl, sample_count)
        };
        let (pipeline, overlay) = make();
        let lab: Option<Box<dyn Fn() -> WirePipes + Send + Sync>> = crate::lab::enabled().then(|| Box::new(make) as _);
        // Group contiguous index runs into spatial chunks (<= 512 triangles per chunk
        // within each bridge LOD group) with conservative world-space AABBs so off-screen
        // bridge spans are skipped on the CPU and the overlay pass is skipped altogether
        // when no bridge span intersects the camera frustum.
        const WIRE_CHUNK_INDICES: usize = 512 * 3;
        let mut ranges: Vec<WireRange> = Vec::new();
        let pad_margin = eo_landmarks::LandmarksJs::get().wire_drawn_radius_m.max(1.0) as f32 + 12.0;
        let mut idx_pos = 0usize;
        while idx_pos + 2 < w.indices.len() {
            let start = idx_pos;
            let grp = w.vertices[w.indices[idx_pos] as usize].group;
            let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
            let mut max_r = 0.0f32;
            while idx_pos + 2 < w.indices.len()
                && idx_pos - start < WIRE_CHUNK_INDICES
                && w.vertices[w.indices[idx_pos] as usize].group == grp
            {
                for k in 0..3 {
                    let v = &w.vertices[w.indices[idx_pos + k] as usize];
                    max_r = max_r.max(v.radius);
                    for a in 0..3 {
                        mn[a] = mn[a].min(v.pos[a]).min(v.axis[a]);
                        mx[a] = mx[a].max(v.pos[a]).max(v.axis[a]);
                    }
                }
                idx_pos += 3;
            }
            let pad = max_r.max(pad_margin);
            for a in 0..3 {
                mn[a] -= pad;
                mx[a] += pad;
            }
            ranges.push(WireRange { first_index: start as u32, index_count: (idx_pos - start) as u32, min: mn, max: mx });
        }
        let bytes = vbuf.size() + ibuf.size();
        Some(Self { lab, vbuf, ibuf, index_count: w.indices.len() as u32, ranges, pipeline, overlay, bg, bytes })
    }

    /// (the resident lab) The pipelines built again from the WGSL in force (None outside the lab).
    pub(crate) fn lab_pipes_build(&self) -> Option<WirePipes> {
        self.lab.as_ref().map(|b| b())
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines used until now.
    pub(crate) fn lab_pipes_swap(&mut self, (a, b): WirePipes) -> WirePipes {
        (std::mem::replace(&mut self.pipeline, a), std::mem::replace(&mut self.overlay, b))
    }

    /// The members are drawn after the atmosphere (`draw_overlay`) rather than in the glass pass.
    pub fn overlay(&self) -> bool {
        self.overlay.is_some()
    }

    /// Whether any bridge wire group intersects the given camera frustum planes.
    pub fn any_overlay_visible(&self, planes: Option<&[[f32; 4]; 6]>) -> bool {
        if self.overlay.is_none() {
            return false;
        }
        match planes {
            Some(pl) if !self.ranges.is_empty() => self.ranges.iter().any(|r| wire_box_in_frustum(r.min, r.max, pl)),
            _ => self.index_count > 0,
        }
    }

    /// In a single-sample pass over the resolved frame whose groups 0 and 1
    /// are the city's: only the wire groups whose AABB intersects `planes`.
    pub fn draw_overlay_visible(&self, pass: &mut wgpu::RenderPass<'_>, planes: Option<&[[f32; 4]; 6]>) {
        let Some(p) = &self.overlay else { return };
        pass.set_pipeline(p);
        pass.set_bind_group(2, &self.bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        match planes {
            Some(pl) if !self.ranges.is_empty() => {
                for r in &self.ranges {
                    if wire_box_in_frustum(r.min, r.max, pl) {
                        pass.draw_indexed(r.first_index..r.first_index + r.index_count, 0, 0..1);
                    }
                }
            }
            _ => pass.draw_indexed(0..self.index_count, 0, 0..1),
        }
    }

    /// In a single-sample pass over the resolved frame whose groups 0 and 1
    /// are the city's: the members at every distance (`lm_wire2_fs`).
    pub fn draw_overlay(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_overlay_visible(pass, None);
    }

    /// Inside a city or water pass whose groups 0 and 1 are the city's: the
    /// wires (the caller re-binds its own vertex and index buffers after).
    pub fn draw_wires(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(2, &self.bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

#[cfg(test)]
mod plaza_slab_tests {
    use super::*;

    #[test]
    fn slab_record_codes_round_trip_and_stay_clear_of_the_streets_codes() {
        for i in 0..eo_landmarks::plaza::surveys().len() {
            let name = eo_landmarks::plaza::slab_paving_name(i);
            assert_eq!(eo_landmarks::plaza::slab_paving_index(&name), Some(i), "{name}");
            let w = plaza_slab_w(i);
            // street.rs/structures.rs: -127 (no kerb line) or a kerb distance 0..=127
            assert!(w > -127 && w < 0, "record {i} -> {w}");
            assert_eq!(i32::from(w) - i32::from(PLAZA_SLAB_W0), i as i32);
        }
        assert_eq!(eo_landmarks::plaza::slab_paving_index("plaza-paving"), None);
        let draw = include_str!("draw.wgsl");
        assert!(draw.contains(&format!("const PLAZA_SLAB_W0: f32 = {:.1};", f32::from(PLAZA_SLAB_W0))), "draw.wgsl PLAZA_SLAB_W0");
    }

    #[test]
    fn island_kerbs_split_into_the_street_kerb_classes() {
        use eo_assets::glb::pack_normal;
        // the band faces up; the face leans out on the 1:4 batter (transit_stops::build).
        let tilt = 0.25f32.atan();
        assert_eq!(island_kerb_class(pack_normal(Vec3::Y)), crate::street::class::KERB_TOP);
        assert_eq!(island_kerb_class(pack_normal(Vec3::new(tilt.cos(), tilt.sin(), 0.0))), crate::street::class::KERB_FACE);
        assert_eq!(island_kerb_class(pack_normal(Vec3::new(0.0, tilt.sin(), -tilt.cos()))), crate::street::class::KERB_FACE);
    }

    /// cc0.wgsl's slab constants are the survey records' (plaza-surveys.json
    /// `slabs`; the courses' direction from what they run square to).
    #[test]
    fn plaza_slab_shader_constants_are_the_surveys() {
        let src = include_str!("cc0.wgsl");
        let surveys = eo_landmarks::plaza::surveys();
        assert!(src.contains(&format!("const PLAZA_SLAB_RECORDS: u32 = {}u;", surveys.len())), "PLAZA_SLAB_RECORDS");
        let floats = |name: &str| -> Vec<f64> {
            let line = src.lines().find(|l| l.starts_with(&format!("const {name}:"))).unwrap_or_else(|| panic!("cc0.wgsl {name}"));
            let inner = &line[line.rfind('(').unwrap() + 1..line.rfind(')').unwrap()];
            inner.split(',').map(|v| v.trim().parse::<f64>().unwrap()).collect()
        };
        for (i, r) in surveys.iter().enumerate() {
            let l = &r.slabs;
            let along = floats(&format!("PLAZA_SLAB_ALONG_{i}"));
            let want = l.along();
            assert!((along[0] - want[0]).abs() < 1e-5 && (along[1] - want[1]).abs() < 1e-5, "{}: along {along:?}, want {want:?}", r.id);
            let size = floats(&format!("PLAZA_SLAB_SIZE_{i}"));
            assert_eq!(size, vec![l.course_m, l.length_m, l.slabs_between_bands as f64, l.band_m], "{}: size", r.id);
            let tone = floats(&format!("PLAZA_SLAB_TONE_{i}"));
            assert_eq!(tone, vec![l.joint_m, l.slab_tone_spread, l.band_light, l.band_dark], "{}: tone", r.id);
            let [ra, rb] = l.band_run_half_courses;
            let [sa, sb] = l.band_split_half_courses;
            assert_eq!(floats(&format!("PLAZA_SLAB_BAND_{i}")), vec![ra as f64, rb as f64, sa as f64, sb as f64], "{}: band runs", r.id);
            assert_eq!(floats(&format!("PLAZA_SLAB_SHARE_{i}")), vec![l.band_dark_share, l.band_light_share], "{}: band shares", r.id);
            assert!(src.contains(&format!("const PLAZA_SLAB_HALF_BOND_{i}: bool = {};", l.half_bond)), "{}: half bond", r.id);
        }
    }
}

#[cfg(test)]
mod water_profiles {
    use super::*;
    use crate::look;
    use wgpu::naga;

    #[test]
    fn pond_and_lake_keep_one_exposure_across_chunks_and_preserve_the_bank() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let water = eo_landmarks::InlandWater::load_with(&paths.repo_root, &|_, _| Some(0.), false).unwrap();
        let mut set = LandmarkSet::default();
        // Garden pond and a large lake. Exercise the same shared material.
        set.structures = ["osm-water-w1191747040", "osm-water-r16308125"]
            .map(|id| water.by_id(id).unwrap().surface(true)).into();
        let build = |profiles| {
            let mut scene = Scene {
                vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(),
                world_min: [f32::MAX; 3], world_max: [f32::MIN; 3],
            };
            append_with_water_profiles(&mut scene, &set, &mut MaterialTable::new(), 0, profiles);
            scene
        };
        let old = build(false);
        let new = build(true);
        assert_eq!(old.vertices.len(), new.vertices.len());
        assert_eq!(old.indices, new.indices);
        let mut codes = std::collections::BTreeSet::new();
        for (a, b) in old.vertices.iter().zip(&new.vertices) {
            assert_eq!(a.color, b.color & !0xff00);
            codes.insert((b.color >> 8) & 255);
        }
        assert_eq!(codes.len(), 2);
        assert!(*codes.first().unwrap() < 100 && *codes.last().unwrap() > 220);
        let mut mesh = set.structures.pop().unwrap().mesh;
        let original = inland_openness(&mesh, 1.);
        mesh.positions.iter_mut().for_each(|x| *x *= 2.);
        assert_eq!(original, inland_openness(&mesh, 2.));
    }

    #[test]
    fn wave_optics_lake_slopes_keep_visible_rays_above_the_horizon() {
        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP wave_optics lake slopes: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let features = look::ShaderFeatures { wave_optics: true, water_waves: true, ..look::ShaderFeatures::NONE };
        let mut src = look::with_shader_features(features, || look::sf_select(crate::wgsl!("lake_waves.wgsl")));
        src += r#"
@group(0) @binding(0) var<storage, read_write> rays: array<vec4f, 256>;
@compute @workgroup_size(16, 16)
fn trace_slopes(@builtin(global_invocation_id) id: vec3u) {
    let v = normalize(vec3f(0.8, exp2(f32(id.y) - 12.0), -0.6));
    let along = vec2f(0.8, -0.6);
    let cross_axis = vec2f(0.6, 0.8);
    let s = (f32(id.x) - 8.0) * 0.04 * along + 0.12 * cross_axis;
    let slope = lake_visible_slope(s, v);
    let n = normalize(vec3f(-slope.x, 1.0, -slope.y));
    let calm = lake_waves(vec2f(7051, 534), vec2f(0.002, 0), vec2f(0, 0.004), f32(id.x), vec2f(0), 1.0, 12.0);
    rays[id.y * 16u + id.x] = vec4f(reflect(-v, n).y, dot(slope, cross_axis), length(slope - s), length(calm));
}
"#;
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("trace_slopes"), compilation_options: Default::default(), cache: None,
        });
        let size = 256 * 16;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        ctx.queue.submit([enc.finish()]);
        let rays: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        for (i, [height, cross, change, calm]) in rays.into_iter().enumerate() {
            assert!(height >= -1e-6 && height <= 1.000001, "ray {i}: y={height}");
            assert!((cross - 0.12).abs() < 1e-6, "lateral ripple must survive masking");
            if i % 16 <= 8 {
                assert!(change < 1e-6, "windward facets must keep their slopes");
            }
            assert_eq!(calm, 0.0, "still water must stay still");
        }
    }

    #[test]
    fn city_shader_profiles_compile_with_and_without_live_liquid() {
        for (water_profiles, liquid_physics, clear_water, water_waves, wave_optics) in [
            (false, true, false, false, false), (true, false, false, false, false), (true, true, false, false, false),
            (false, true, true, false, false), (true, false, true, false, false), (true, true, true, false, false),
            (false, false, false, true, false), (true, false, true, true, false), (true, true, true, true, false),
            (false, false, false, false, true), (true, false, false, false, true),
            (false, false, false, true, true), (true, true, true, true, true),
        ] {
            let opts = look::LookOptions { water_profiles, liquid_physics, clear_water, water_waves, wave_optics, ..Default::default() };
            let features = look::ShaderFeatures::of(&opts, false, false, false);
            assert_eq!(features.limit(&opts).water_profiles, water_profiles);
            assert_eq!(features.limit(&opts).clear_water, clear_water);
            assert_eq!(features.limit(&opts).water_waves, water_waves);
            look::with_shader_features(features, || {
                let src = look::city_shader_source_class(look::CITY_LANDMARK);
                assert_eq!(src.contains("fn wp_inland_albedo"), water_profiles || water_waves);
                assert_eq!(src.contains("fn lake_waves("), water_waves);
                assert_eq!(src.contains("fn lake_visible_slope("), wave_optics && water_waves);
                assert!(!look::city_shader_source_far().contains("fn wp_inland_albedo"));
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            });
        }
    }
}

#[cfg(test)]
mod palace_lagoon_tests {
    use super::*;
    use crate::look;
    use wgpu::naga;

    #[test]
    fn palace_verge_materials_validate_in_the_player_passes() {
        use eo_landmarks::palace::{EVENT_HALL, GARDEN, VERGE};
        let name = "landmarks::palace_lagoon_tests::palace_garden_materials_validate_in_the_player_passes";
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--", GARDEN, EVENT_HALL, VERGE])
            .status().unwrap();
        assert!(status.success());
    }

    #[test]
    fn cinematic_surfaces_reach_ground_and_blade_passes() {
        use crate::cine_post::{NO_SURFACES, SURFACES};
        use eo_landmarks::palace::{EVENT_HALL, GARDEN, VERGE};
        let name = "landmarks::palace_lagoon_tests::palace_garden_materials_validate_in_the_player_passes";
        for extra in [&[SURFACES][..], &[VERGE, SURFACES], &[VERGE, NO_SURFACES, SURFACES]] {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--", GARDEN, EVENT_HALL])
                .args(extra)
                .status().unwrap();
            assert!(result.success(), "{extra:?}");
        }
    }

    #[test]
    fn palace_lawn_layers_validate_ground_and_blades() {
        use eo_landmarks::palace::{GARDEN, NO_GARDEN, VERGE};
        let has = |s: &str| std::env::args().any(|arg| arg == s);
        // Each child selects a fresh process-wide garden and lawn configuration.
        if !has(PALACE_LAWN_LAYERS) && !has(PALACE_TURF_COVER) {
            assert!(!palace_lawn_layers());
            assert!(!palace_turf_cover());
            let name = "landmarks::palace_lagoon_tests::palace_lawn_layers_validate_ground_and_blades";
            for extra in [
                &[PALACE_LAWN_LAYERS][..],
                &[GARDEN, PALACE_LAWN_LAYERS],
                &[VERGE, crate::cine_post::SURFACES, PALACE_LAWN_LAYERS],
                &[GARDEN, NO_PALACE_LAWN_LAYERS, PALACE_LAWN_LAYERS],
                &[GARDEN, NO_GARDEN, PALACE_LAWN_LAYERS],
                &[GARDEN, PALACE_TURF_COVER],
                &[GARDEN, PALACE_LAWN_LAYERS, PALACE_TURF_COVER],
                &[VERGE, crate::cine_post::SURFACES, PALACE_LAWN_LAYERS, PALACE_TURF_COVER],
                &[GARDEN, PALACE_LAWN_LAYERS, PALACE_TURF_COVER, NO_PALACE_LAWN_LAYERS],
                &[GARDEN, PALACE_LAWN_LAYERS, PALACE_TURF_COVER, NO_PALACE_TURF_COVER],
                &[GARDEN, PALACE_LAWN_LAYERS, NO_PALACE_TURF_COVER, PALACE_TURF_COVER],
            ] {
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name, "--"])
                    .args(extra)
                    .status().unwrap();
                assert!(result.success(), "{extra:?}");
            }
            return;
        }
        let on = (has(GARDEN) || has(VERGE)) && !has(NO_GARDEN) && has(PALACE_LAWN_LAYERS) && !has(NO_PALACE_LAWN_LAYERS);
        let cover = on && has(PALACE_TURF_COVER) && !has(NO_PALACE_TURF_COVER);
        assert_eq!(palace_lawn_layers(), on);
        assert_eq!(palace_turf_cover(), cover);
        // Use a unit test span. The app supplies the two street records at runtime.
        let width = eo_data::groundscale::scale();
        let west_only = palace_edge_wgsl(on);
        set_palace_walk_width(|| Some(width));
        if cover && has(VERGE) {
            let mut east = 0;
            eo_landmarks::palace::verge_edges(width, |_, _| east += 1);
            assert!(east > 0);
            let chord = "d2 = min(d2, palace_chord_d2(";
            assert_eq!(palace_edge_wgsl(on).matches(chord).count(), west_only.matches(chord).count() + east);
            set_palace_walk_width(|| None);
            assert_eq!(palace_edge_wgsl(on), west_only);
            set_palace_walk_width(|| Some(width));
        } else {
            assert_eq!(palace_edge_wgsl(on), west_only);
        }
        let features = look::ShaderFeatures { park_aaa: true, ..look::ShaderFeatures::NONE };
        look::with_shader_features(features, || {
            let flag = format!("const PALACE_LAWN_LAYERS: bool = {on};");
            for src in [
                look::city_shader_source_class(look::CITY_GENERAL),
                look::city_shader_source_class(look::CITY_LANDMARK),
                crate::lawn_blades::draw_wgsl(),
            ] {
                assert!(src.contains(&flag));
                assert!(src.contains(&format!("const PALACE_TURF_COVER: bool = {cover};")));
                let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                assert!(m.functions.iter().any(|(_, f)| f.name.as_deref() == Some("palace_lawn_mix")));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            }
        });
    }

    #[test]
    fn palace_garden_materials_validate_in_the_player_passes() {
        // Run with real feature arguments so shader selection includes
        // the opt-in camera and the blade, ground and paving treatments.
        if !std::env::args().any(|arg| arg == eo_landmarks::palace::GARDEN) {
            let name = "landmarks::palace_lagoon_tests::palace_garden_materials_validate_in_the_player_passes";
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--", eo_landmarks::palace::GARDEN, eo_landmarks::palace::EVENT_HALL])
                .status().unwrap();
            assert!(status.success());
            return;
        }
        assert!(eo_landmarks::palace::garden() && eo_landmarks::palace::event_hall());
        let features = look::ShaderFeatures { cinematic: true, camera: true, ..look::ShaderFeatures::NONE };
        look::with_shader_features(features, || {
            let street = look::city_shader_source_class(look::CITY_STREET);
            let camera = crate::cine_post::shader_source();
            let blades = crate::lawn_blades::draw_wgsl();
            assert!(street.contains("palace_path_finish("));
            if std::env::args().any(|arg| arg == eo_landmarks::palace::VERGE) {
                assert!(street.contains("const PALACE_VERGE: bool = true;"));
                assert!(street.contains("return palace_walk_surface("));
                assert!(blades.contains("palace_east(root.xz)"));
            }
            let has = |s: &str| std::env::args().any(|arg| arg == s);
            let enabled = has(crate::cine_post::SURFACES) && !has(crate::cine_post::NO_SURFACES);
            let flag = format!("const CINEMATIC_SURFACES: bool = {enabled};");
            assert!(street.contains(&flag) && blades.contains(&flag));
            assert!(camera.contains(&flag));
            assert!(camera.contains("let cloud_fill ="));
            assert!(blades.contains("palace_sward("));
            for src in [&street, &camera, &blades] {
                let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            }
        });
    }

    #[test]
    fn palace_lagoon_optics() {
        // Exercise both sides of the process-wide switch with the real inland water mesh.
        let on = std::env::args().any(|arg| arg == eo_landmarks::palace::CINEMATIC);
        if !on {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "landmarks::palace_lagoon_tests::palace_lagoon_optics", "--", eo_landmarks::palace::CINEMATIC])
                .status().unwrap();
            assert!(child.success());
        }
        assert_eq!(eo_landmarks::palace::cinematic(), on);
        let paths = eo_data::DataPaths::discover().unwrap();
        let water = eo_landmarks::InlandWater::load_with(&paths.repo_root, &|_, _| Some(0.), true).unwrap();
        let lagoon = water.by_id(eo_landmarks::palace::LAGOON_ID).unwrap();
        let other = water.bodies().iter().find(|b| b.id != lagoon.id).unwrap();
        let mut set = LandmarkSet::default();
        set.structures = vec![lagoon.surface(true), other.surface(true)];
        let mut scene = Scene {
            vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(),
            world_min: [f32::MAX; 3], world_max: [f32::MIN; 3],
        };
        append(&mut scene, &set, &mut MaterialTable::new(), 0);
        let mut packed = scene.vertices.iter();
        for (i, s) in set.structures.iter().enumerate() {
            let marker = if on && i == 0 { 0x00ff_0000 } else { 0 };
            let chunks = chunk_mesh(&s.mesh);
            assert!(!chunks.is_empty());
            for v in chunks.iter().flat_map(|c| &c.verts) {
                assert_eq!(packed.next().unwrap().color, v.color | marker);
            }
        }
        assert!(packed.next().is_none());
        let features = look::ShaderFeatures {
            rt_reflect: true, liquid_physics: true, cinematic: true, camera: true, ..look::ShaderFeatures::NONE
        };
        look::with_shader_features(features, || {
            let city = look::city_shader_source_class(look::CITY_LANDMARK);
            let camera = crate::cine_post::shader_source();
            let reflections = crate::rt_reflect::shader_source();
            assert_eq!(city.contains("let palace_lagoon ="), on);
            assert_eq!(city.contains("fn palace_finish("), on);
            assert_eq!(camera.contains("fn palace_daylight("), on);
            assert_eq!(reflections.contains("!up_hit.palace_garden"), on);
            assert!(!look::city_shader_source_far().contains("let palace_lagoon ="));
            for src in [&city, &camera, &reflections] {
                let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            }
        });
    }
}

#[cfg(test)]
mod bridge_pavement_tests {
    use super::*;

    #[test]
    fn both_bridges_preserve_each_lane_marking_through_draw_merging_and_chunking() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let ca = eo_data::CaStandards::load(&paths).unwrap();
        let set = eo_landmarks::LandmarkSet::build(&paths.repo_root, &|_, _| Some(0.), &ca).unwrap();
        for id in ["golden-gate-bridge", "bay-bridge-west"] {
            let bridge = set.landmarks.iter().find(|b| b.id == id).unwrap();
            let mut expected = 0;
            let mut drawn = 0;
            for d in bridge.draws.iter().filter(|d| d.role == Role::Near && !d.mesh.marking_quads.is_empty()) {
                expected += d.mesh.marking_quads.len() * 2;
                for chunk in chunk_mesh_with_finishes(&d.mesh, false, true, false) {
                    for face in chunk.idx.chunks_exact(3) {
                        let tags = [face[0], face[1], face[2]].map(|i| chunk.verts[i as usize].normal >> 24);
                        if tags.iter().any(|&t| t != 0) {
                            assert!(tags.iter().all(|&t| t == 32 || t == 52), "{id} mixed materials");
                            assert!(tags.contains(&32) && tags.contains(&52), "{id} lost a stripe edge");
                            drawn += 1;
                        }
                    }
                }
                assert!(chunk_mesh_with_finishes(&d.mesh, false, false, false).iter()
                    .all(|c| c.verts.iter().all(|v| v.normal >> 24 == 0)));
            }
            assert!(expected > 0 && expected == drawn, "{id}: {drawn} of {expected} marking faces");
        }
    }

    #[test]
    fn western_bay_bridge_wearing_course_reaches_only_the_tagged_road_panels() {
        // The far traffic decks are a separate runtime switch. Exercise the
        // two real registries in fresh processes so their cached options agree.
        let distant = std::env::args().any(|arg| arg == "--distant-bridge-decks");
        if !distant {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "landmarks::bridge_pavement_tests::western_bay_bridge_wearing_course_reaches_only_the_tagged_road_panels", "--", "--distant-bridge-decks"])
                .status().unwrap();
            assert!(child.success());
        }
        let paths = eo_data::DataPaths::discover().unwrap();
        let ca = eo_data::CaStandards::load(&paths).unwrap();
        let set = eo_landmarks::LandmarkSet::build(&paths.repo_root, &|_, _| Some(0.), &ca).unwrap();
        let bridge = set.landmarks.iter().find(|b| b.id == "bay-bridge-west").unwrap();
        for role in [Role::Near, Role::Far] {
            let mut panels = 0;
            for draw in bridge.draws.iter().filter(|d| d.role == role) {
                let mesh = &draw.mesh;
                let expected = mesh.pavement_quads.len() * 2;
                let mut tagged = 0;
                for chunk in chunk_mesh_with_finishes(mesh, false, true, true) {
                    for face in chunk.idx.chunks_exact(3) {
                        let vertices = [face[0], face[1], face[2]].map(|i| chunk.verts[i as usize]);
                        if vertices[0].normal >> 24 == 192 {
                            assert!(vertices.iter().all(|v| v.normal >> 24 == 192));
                            let [a,b,c] = vertices.map(|v| Vec3::from_array(v.pos));
                            assert!((b-a).cross(c-a).normalize().y > 0.8);
                            tagged += 1;
                        }
                    }
                }
                assert_eq!(tagged, expected, "{}", mesh.name);
                panels += tagged;
            }
            assert_eq!(panels > 0, role == Role::Near || distant, "{role:?}");
        }
    }

    #[test]
    fn registered_near_road_carries_both_curbs_in_its_vertex_data() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let ca = eo_data::CaStandards::load(&paths).unwrap();
        let set = eo_landmarks::LandmarkSet::build(&paths.repo_root, &|_, _| Some(0.), &ca).unwrap();
        let bridge = set.landmarks.iter().find(|b| b.id == "golden-gate-bridge").unwrap();
        let mut left = 0;
        let mut right = 0;
        for d in bridge.draws.iter().filter(|d| d.role == Role::Near && d.mesh.radii.is_none()) {
            for chunk in chunk_mesh_with_finishes(&d.mesh, true, false, false) {
                for v in chunk.verts {
                    match (v.normal >> 24) as i8 {
                        -127 => left += 1,
                        127 => right += 1,
                        _ => {}
                    }
                }
            }
        }
        assert!(left > 0 && right > 0, "road coordinates at curb vertices: left {left}, right {right}");
    }

    #[test]
    fn detail_surface_tags_route_cleanly_without_colliding_with_precast_or_park_codes() {
        let cases = [
            ("lm-victorian-woodwork", None, -2.0_f32, 0.0_f32),
            ("lm-victorian-woodwork", Some(serde_json::json!({ "interior": true, "floorY": 72.4 })), -2.2, 72.4),
            ("lm-carved-limestone", Some(serde_json::json!({ "floorY": 19.2 })), -3.0, 19.2),
            ("lm-oak-vertical", Some(serde_json::json!({ "floorY": 18.5 })), -8.0, 18.5),
            ("lm-timber-plank", Some(serde_json::json!({ "floorY": 18.5 })), -9.0, 18.5),
            ("lm-lime-plaster", Some(serde_json::json!({ "floorY": 18.5 })), -10.0, 18.5),
            ("lm-cedar-shingle", Some(serde_json::json!({ "floorY": 18.5 })), -11.0, 18.5),
            ("lm-forged-iron", None, -12.0, 0.0),
            ("lm-basalt-rockery", None, -13.0, 0.0),
            ("lm-terracotta", None, -14.0, 0.0),
            ("lm-redwood-bench", None, -15.0, 0.0),
            ("lm-park-concrete", Some(serde_json::json!({ "floorY": 69.0 })), -16.0, 69.0),
            ("lm-aged-brick", Some(serde_json::json!({ "floorY": 18.5 })), -17.0, 18.5),
            ("lm-sail-canvas", None, -18.0, 0.0),
            ("park-bridge-rustic", Some(serde_json::json!({ "floorY": 81.2 })), -19.0, 81.2),
            ("park-bridge-roman", Some(serde_json::json!({ "floorY": 81.2 })), -20.0, 81.2),
            ("park-bridge-cobble", Some(serde_json::json!({ "floorY": 81.2 })), -21.0, 81.2),
            ("park-bridge-brick", Some(serde_json::json!({ "floorY": 81.2 })), -22.0, 81.2),
            ("lm-ferry-clock-dial", None, -23.0, 0.0),
            ("lm-ferry-clerestory", None, -24.0, 0.0),
            ("lm-shopfront", Some(serde_json::json!({ "floorY": 3.5, "ceilingY": 9.1, "depthM": 11.0, "shopShare": 0.75, "segmentM": 20.0 })), -25.0, 3.5),
        ];
        // no two tags share a code (`lm_conservatory_surface` dispatches on its whole number)
        for (i, a) in cases.iter().enumerate() {
            for b in &cases[i + 1..] {
                assert!(a.0 == b.0 || a.2.round() != b.2.round(), "{} and {} share the code {}", a.0, b.0, a.2);
            }
        }
        for (tag, opts, expected_id, expected_floor) in cases {
            assert_eq!(surface_code(Some(tag)), SURFACE_PRECAST, "{tag}");
            let m = eo_landmarks::data::Material {
                roughness: 0.62,
                metalness: 0.25,
                env_class: "facade-masonry".into(),
                surface: Some(tag.into()),
                draw: None,
                wire: false,
                surface_options: opts,
            };
            let g = material(&m, [10.0, 20.0], true);
            assert_eq!(g.flags & surface_flags(15), surface_flags(SURFACE_PRECAST), "{tag}");
            assert!((g.rough_flatten - expected_id).abs() < 1e-5, "{tag}: got {}", g.rough_flatten);
            assert!((g.thin_absorption - expected_floor).abs() < 1e-4, "{tag}: floor got {}", g.thin_absorption);
            assert!((g.params[0] - 0.62).abs() < 1e-5 && (g.params[1] - 0.25).abs() < 1e-5);
            if tag == "lm-shopfront" {
                assert!(g.base == [9.1, 11.0, 0.75, 20.0], "the room's ceiling, depth, shop share and tenancy ride in base");
            }
        }
        // Existing skyline masonry trim (bayM=0) and tower precast (bayM>0) remain untouched.
        let trim = eo_landmarks::data::Material {
            roughness: 0.8,
            metalness: 0.0,
            env_class: "facade-masonry".into(),
            surface: Some("precast".into()),
            draw: None,
            wire: false,
            surface_options: Some(serde_json::json!({ "bayM": 0.0, "storeyM": 0.0 })),
        };
        let gt = material(&trim, [0.0, 0.0], true);
        assert_eq!(gt.rough_flatten, 0.0);
        assert_eq!(gt.thin_absorption, 0.0);
    }

    #[test]
    fn palace_draws_keep_scans_tint_sky_and_open_shadow_gaps() {
        let mut set = LandmarkSet::default();
        set.structures = eo_landmarks::palace::build(&|_, _| 0.0, None).0;
        let mut scene = Scene {
            vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(),
            world_min: [f32::MAX; 3], world_max: [f32::MIN; 3],
        };
        let mut materials = MaterialTable::new();
        append(&mut scene, &set, &mut materials, 0);
        for (suffix, scan) in [("precast", "concrete_wall_008"), ("stucco", "white_stucco"), ("metal", "blue_metal_plate")] {
            let key = format!("structure:palace-of-fine-arts:{suffix}");
            let id = materials.names.iter().position(|k| *k == key).unwrap();
            let flags = materials.gpu[id].flags;
            assert_ne!(flags & F_VERTEX_COLOUR, 0);
            assert_eq!(crate::cc0::structure_class_for(&key, flags).unwrap().a, scan);
            let mut chunks = scene.objects.iter().filter(|o| o.material as usize == id).peekable();
            assert!(chunks.peek().is_some() && chunks.all(|o| o.kind == ObjectKind::Landmark as u32), "{key} must cast");
        }

        // The sky byte must leave the warm mineral pigment intact through the sRGB round trip.
        let trim = &set.structures.iter().find(|s| s.name.ends_with(":stucco")).unwrap().mesh;
        let sky = trim.sky.as_ref().unwrap();
        let i = (0..trim.vertices()).find(|&i| sky[i] < 0.95 && trim.colors[3 * i] > trim.colors[3 * i + 2] + 0.1).unwrap();
        let rgb = 3 * i..3 * i + 3;
        assert!(scene.vertices.iter().any(|v| {
            let [r, g, b, a] = v.color.to_le_bytes();
            v.pos == trim.positions[rgb.clone()] && (f32::from(a) / 254.0 - sky[i]).abs() < 0.002
                && [r, g, b].into_iter().zip(&trim.colors[rgb.clone()]).all(|(byte, c)| {
                    (eo_look::math::srgb_to_linear(f64::from(byte) / 255.0) - f64::from(*c)).abs() < 0.005
                })
        }), "lost the shaded trim colour or sky visibility");

        // Trace vertical rays from eye height against the uploaded caster triangles.
        let [x, z] = eo_data::groundscale::plan32([-2552.1, -2755.5]);
        let covered = |origin: Vec3| scene.objects.iter().filter(|o| o.kind == ObjectKind::Landmark as u32).any(|o| {
            let first = o.first_index as usize;
            scene.indices[first..first + o.index_count as usize].chunks_exact(3).any(|tri| {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| Vec3::from(scene.vertices[o.base_vertex as usize + i as usize].pos) - origin);
                let areas = Vec3::new(b.cross(c).y, c.cross(a).y, a.cross(b).y);
                let area = areas.element_sum();
                if area.abs() < 1e-6 { return false; }
                let weights = areas / area;
                weights.min_element() >= 0.0 && weights.dot(Vec3::new(a.y, b.y, c.y)) > 0.0
            })
        });
        assert!(covered(Vec3::new(x + 2.6, 1.7, z + 1.7)), "sunlight leaked through the dome");
        assert!(!covered(Vec3::new(x - 4.5, 1.7, z - 28.0)), "the north approach must remain open to the sky");
    }

    #[test]
    fn phase1_landmark_lighting_constants_and_glass_materials_validate() {
        let wgsl = city_wgsl();
        for sym in [
            "const LM_BAY_SHADE2_ON: bool",
            "const LM_GG_LENS_RGB: vec3<f32>",
            "const LM_GG_LENS_CD: vec2<f32>",
            "const LM_BAY_LOWER_LENS_RGB: vec3<f32>",
            "const LM_BAY_LOWER_LENS_CD: f32",
            "const LM_FERRY_CLOCK_DIAL: f32",
            "const LM_FERRY_CLERESTORY: f32",
        ] {
            assert!(wgsl.contains(sym), "missing generated WGSL symbol {sym}");
        }
        assert_eq!(detail_surface_tag(Some("lm-ferry-clock-dial"), None), Some(-23.0));
        assert_eq!(detail_surface_tag(Some("lm-ferry-clerestory"), None), Some(-24.0));
        let glass = eo_landmarks::golden_gate::toll_plaza::booth_glass_structure();
        let gm = material(&glass.material, [0.0, 0.0], false);
        assert_ne!(gm.flags & F_GLASS, 0, "toll booth glazing must set F_GLASS");
        assert_ne!(gm.flags & F_BLEND, 0, "toll booth glazing must set F_BLEND");
        assert!(gm.base[3] > 0.05 && gm.base[3] < 0.30, "unexpected booth glass opacity {}", gm.base[3]);
    }

    static FERRY_ARCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn tagged_footways_preserve_kerb_distance_and_skylight_glass_binds_clerestory_tag() {
        let _guard = FERRY_ARCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut tagged_mesh = eo_landmarks::MeshArrays::new("ferry-building:floor:concrete");
        tagged_mesh.quad([0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [1.0, 2.0, 1.0], [0.0, 2.0, 1.0], [0.84, 0.85, 0.86]);
        let mut tagged_frozen = tagged_mesh.freeze();
        tagged_frozen.tags = Some(vec![36, 36, 54, 54]);

        let mut plain_mesh = eo_landmarks::MeshArrays::new("plaza-paving");
        plain_mesh.quad([5.0, 2.0, 0.0], [6.0, 2.0, 0.0], [6.0, 2.0, 1.0], [5.0, 2.0, 1.0], [0.70, 0.70, 0.70]);
        let plain_frozen = plain_mesh.freeze();

        let mut sky_mesh = eo_landmarks::MeshArrays::new("ferry-building:skylight:glass");
        sky_mesh.quad([0.0, 20.0, 0.0], [1.0, 20.0, 0.0], [1.0, 20.0, 1.0], [0.0, 20.0, 1.0], [0.06, 0.07, 0.08]);
        let sky_frozen = sky_mesh.freeze();

        let mat = eo_landmarks::data::Material {
            roughness: 0.9,
            metalness: 0.0,
            env_class: "sidewalk".into(),
            surface: None,
            draw: None,
            wire: false,
            surface_options: None,
        };
        let mut set = LandmarkSet::default();
        set.structures = vec![
            eo_landmarks::set::Structure { name: "ferry-building:floor:concrete".into(), cast: false, footway: true, kit: None, material: mat.clone(), mesh: tagged_frozen },
            eo_landmarks::set::Structure { name: "plaza-paving".into(), cast: false, footway: true, kit: None, material: mat.clone(), mesh: plain_frozen },
            eo_landmarks::set::Structure { name: "ferry-building:skylight:glass".into(), cast: true, footway: false, kit: None, material: mat, mesh: sky_frozen },
        ];
        let prev_arch = eo_landmarks::features::ferry_architecture();
        eo_landmarks::features::set_ferry_architecture(true);
        let mut scene = Scene {
            vertices: vec![],
            indices: vec![],
            objects: vec![],
            stats: Default::default(),
            world_min: [0.0; 3],
            world_max: [0.0; 3],
        };
        let mut materials = MaterialTable::new();
        append(&mut scene, &set, &mut materials, 0);
        eo_landmarks::features::set_ferry_architecture(false);
        let mut scene_off = Scene {
            vertices: vec![],
            indices: vec![],
            objects: vec![],
            stats: Default::default(),
            world_min: [0.0; 3],
            world_max: [0.0; 3],
        };
        let mut materials_off = MaterialTable::new();
        append(&mut scene_off, &set, &mut materials_off, 0);
        eo_landmarks::features::set_ferry_architecture(prev_arch);

        // Tagged footway preserves non-zero kd bytes (36, 54); untagged footway gets -127.
        let mut saw_36 = 0;
        let mut saw_54 = 0;
        let mut saw_untagged = 0;
        for v in &scene.vertices {
            let w = (v.normal >> 24) as i8;
            match w {
                36 => saw_36 += 1,
                54 => saw_54 += 1,
                -127 => saw_untagged += 1,
                _ => {}
            }
        }
        assert_eq!((saw_36, saw_54, saw_untagged), (2, 2, 4), "expected tagged footway kd bytes preserved and untagged footway at -127");
        let sky_idx = materials.by_name("structure:ferry-building:skylight").expect("ferry-building:skylight:glass must register clerestory material when --ferry-architecture is ON") as usize;
        assert!((materials.gpu[sky_idx].rough_flatten - FERRY_CLERESTORY_TAG).abs() < 1e-5, "expected FERRY_CLERESTORY_TAG on skylight:glass when ON");
        assert!(materials_off.by_name("structure:ferry-building:skylight").is_none(), "skylight:glass must NOT register clerestory glow when --ferry-architecture is OFF (parity)");
    }

    #[test]
    fn ferry_architecture_registers_flood_rig_and_kills_cleanly() {
        let _guard = FERRY_ARCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _prev = eo_landmarks::features::ferry_architecture();
        eo_landmarks::features::set_ferry_architecture(false);
        let (base_rows, _) = eo_landmarks::towers3::projector_rows();
        let base_proj = base_rows.len();
        assert!(
            base_rows.iter().all(|r| r[11] == 0.0),
            "every existing skyline projector must keep c.w == 0.0 for 100% baseline parity"
        );
        let wgsl_off = authored_constants_wgsl();
        assert!(wgsl_off.contains(&format!("const LM_PROJ_COUNT: u32 = {base_proj}u;")));
        assert!(wgsl_off.contains("const LM_TOWER_FLOOD_RGB: vec3<f32> = vec3<f32>(1.598"), "OFF must keep baseline flood RGB");
        assert!(ferry_projector_layout().is_none());

        eo_landmarks::features::set_ferry_architecture(true);
        let (fb_rows, body_n, dial_n, belfry_n, cove_n, neon_n) = ferry_building_projector_rows();
        assert_eq!(body_n, 46, "body = 6 pav + 6 col pairs + 10 wings + 4 gables + 8 east + 4 shaft + 4 belfry/lantern + 4 cupola/dome");
        assert_eq!(dial_n, 8, "dial = 4 inner 2800K sunburst + 4 outer 5000K chapter ring");
        assert_eq!(belfry_n, 12, "belfry = 4 belfry + 4 lantern + 4 round tholos drum");
        assert_eq!(cove_n, 5, "cove = 5 continuous 5000K pavilion cornice LED projectors");
        assert_eq!(neon_n, 10, "neon = 5 east + 5 west rooftop crimson neon projectors");
        assert_eq!(fb_rows.len(), 81);
        assert!(fb_rows.iter().all(|r| r.iter().all(|v| v.is_finite())), "all projector floats must be finite");

        // Verify exact Sheet A-01 per-projector `c.z` (two_sided) and `c.w` (CCT mode) tags.
        let body_rows = &fb_rows[..body_n as usize];
        assert!(body_rows[0..6].iter().all(|r| r[10] == 0.0 && r[11] == CCT_5000K_COOL), "pavilion wash must be 5000K");
        assert!(body_rows[6..12].iter().all(|r| r[10] == 0.0 && r[11] == CCT_5000K_COOL), "6 column-pair uplights must be 5000K");
        assert!(body_rows[12..22].iter().all(|r| r[10] == 0.0 && r[11] == CCT_5000K_COOL), "10 west wing uplights must be 5000K");
        assert!(body_rows[22..26].iter().all(|r| r[10] == 0.0 && r[11] == CCT_DEFAULT_WARM), "4 gables must use default CCT 0.0");
        assert!(body_rows[26..34].iter().all(|r| r[10] == 0.0 && r[11] == CCT_DEFAULT_WARM), "8 east bayfront must use default CCT 0.0");
        assert!(body_rows[34..38].iter().all(|r| r[10] == 0.0 && r[11] == CCT_5000K_COOL), "4 tower shaft floodlights must be 5000K silver-grey");
        assert!(body_rows[38..46].iter().all(|r| r[10] == 0.0 && r[11] == CCT_5200K_WHITE), "8 upper belfry/lantern/cupola/dome floodlights must be 5200K");

        let dial_off = body_n as usize;
        assert!(fb_rows[dial_off..dial_off + 4].iter().all(|r| r[10] == 0.0 && r[11] == CCT_2800K_GOLD), "inner clock sunburst must be 2800K gold");
        assert!(fb_rows[dial_off + 4..dial_off + 8].iter().all(|r| r[10] == 0.0 && r[11] == CCT_5000K_COOL), "outer chapter ring fill must be 5000K cool");

        let belfry_off = dial_off + dial_n as usize;
        assert!(fb_rows[belfry_off..belfry_off + 12].iter().all(|r| r[10] == 1.0 && r[11] == CCT_5200K_WHITE), "all 12 belfry/lantern/cupola backlights must be two-sided 5200K");

        let cove_off = belfry_off + belfry_n as usize;
        assert!(fb_rows[cove_off..cove_off + 5].iter().all(|r| r[10] == 1.0 && r[11] == CCT_5200K_WHITE), "all 5 cornice cove projectors must be two-sided 5200K");

        let neon_off = cove_off + cove_n as usize;
        assert!(fb_rows[neon_off..neon_off + 10].iter().all(|r| r[10] == 1.0 && r[11] == CCT_NEUTRAL_RGB), "all 10 rooftop neon projectors must be two-sided pure neutral RGB");

        let wgsl_on = authored_constants_wgsl();
        assert!(wgsl_on.contains(&format!("const LM_PROJ_COUNT: u32 = {}u;", base_proj + 81)));
        assert!(wgsl_on.contains("const LM_TOWER_FLOOD_RGB: vec3<f32> = vec3<f32>(1.117"), "ON must emit neutral-warm ~3900K flood RGB");

        let mut stone_mesh = eo_landmarks::MeshArrays::new("ferry-building:stone");
        stone_mesh.quad([0.0, 5.0, 0.0], [1.0, 5.0, 0.0], [1.0, 6.0, 0.0], [0.0, 6.0, 0.0], [0.95, 0.94, 0.92]);
        let mut bay_metal_mesh = eo_landmarks::MeshArrays::new("ferry-building:bay-metal");
        bay_metal_mesh.quad([0.0, 10.0, 0.0], [1.0, 10.0, 0.0], [1.0, 11.0, 0.0], [0.0, 11.0, 0.0], [0.64, 0.78, 0.77]);
        let mut glass_mesh = eo_landmarks::MeshArrays::new("ferry-building:glass");
        glass_mesh.quad([0.0, 11.0, 0.0], [1.0, 11.0, 0.0], [1.0, 13.0, 0.0], [0.0, 13.0, 0.0], [0.12, 0.14, 0.16]);
        let mut dial_mesh = eo_landmarks::MeshArrays::new("ferry-building:dial");
        dial_mesh.quad([0.0, 75.0, 0.0], [1.0, 75.0, 0.0], [1.0, 76.0, 0.0], [0.0, 76.0, 0.0], [1.0, 1.0, 1.0]);
        let mut belfry_mesh = eo_landmarks::MeshArrays::new("ferry-building:belfry-void:dark");
        belfry_mesh.quad([0.0, 48.0, 0.0], [1.0, 48.0, 0.0], [1.0, 49.0, 0.0], [0.0, 49.0, 0.0], [0.03, 0.023, 0.017]);
        let mut cove_mesh = eo_landmarks::MeshArrays::new("ferry-building:cornice-cove:emissive-glass");
        cove_mesh.quad([0.0, 15.1, 0.0], [1.0, 15.1, 0.0], [1.0, 15.2, 0.0], [0.0, 15.2, 0.0], [0.95, 0.97, 1.0]);
        let mut neon_mesh = eo_landmarks::MeshArrays::new("ferry-building:neon:emissive-glass");
        neon_mesh.quad([0.0, 21.8, 0.0], [1.0, 21.8, 0.0], [1.0, 22.8, 0.0], [0.0, 22.8, 0.0], [0.18, 0.008, 0.0075]);
        let mut pav_glass_mesh = eo_landmarks::MeshArrays::new("ferry-building:pavilion-glass:clear-glass");
        pav_glass_mesh.quad([0.0, 9.0, 0.0], [1.0, 9.0, 0.0], [1.0, 12.0, 0.0], [0.0, 12.0, 0.0], [0.76, 0.82, 0.84]);
        let mut plaza_glass = eo_landmarks::MeshArrays::new(eo_landmarks::plaza_architecture::GLASS);
        plaza_glass.quad([0.0, 3.0, 0.0], [1.0, 3.0, 0.0], [1.0, 4.0, 0.0], [0.0, 4.0, 0.0], [0.42, 0.56, 0.54]);
        let mut plaza_steel = eo_landmarks::MeshArrays::new(eo_landmarks::plaza_architecture::STEEL);
        plaza_steel.quad([0.0, 3.0, 0.0], [1.0, 3.0, 0.0], [1.0, 4.0, 0.0], [0.0, 4.0, 0.0], [0.011, 0.036, 0.028]);
        let mut bay_floor_mesh = eo_landmarks::MeshArrays::new(eo_landmarks::plaza_architecture::BAY_FLOOR);
        bay_floor_mesh.quad([0.0, 2.5, 0.0], [4.0, 2.5, 0.0], [4.0, 2.5, 4.0], [0.0, 2.5, 4.0], [0.38, 0.37, 0.34]);
        let mut clear_glass_mesh = eo_landmarks::MeshArrays::new("ferry-interior:clear-glass");
        clear_glass_mesh.quad([0.0, 8.0, 0.0], [1.0, 8.0, 0.0], [1.0, 9.0, 0.0], [0.0, 9.0, 0.0], [0.70, 0.78, 0.78]);
        let mat = eo_landmarks::data::Material {
            roughness: 0.84,
            metalness: 0.0,
            env_class: "facade-masonry".into(),
            surface: None,
            draw: None,
            wire: false,
            surface_options: None,
        };
        let glass_pane_mat = eo_landmarks::data::Material {
            draw: Some(DRAW_GLASS_PANE.into()),
            ..mat.clone()
        };
        let mut set = LandmarkSet::default();
        set.structures = vec![
            eo_landmarks::set::Structure { name: "ferry-building:stone".into(), cast: true, footway: false, kit: Some("limestone-ashlar*3.3~0.16".into()), material: mat.clone(), mesh: stone_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:bay-metal".into(), cast: true, footway: false, kit: Some("painted-steel-light".into()), material: mat.clone(), mesh: bay_metal_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:glass".into(), cast: false, footway: false, kit: None, material: mat.clone(), mesh: glass_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:dial".into(), cast: true, footway: false, kit: None, material: mat.clone(), mesh: dial_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:belfry-void:dark".into(), cast: false, footway: false, kit: None, material: mat.clone(), mesh: belfry_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:cornice-cove:emissive-glass".into(), cast: false, footway: false, kit: None, material: mat.clone(), mesh: cove_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:neon:emissive-glass".into(), cast: false, footway: false, kit: None, material: mat.clone(), mesh: neon_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:pavilion-glass:clear-glass".into(), cast: false, footway: false, kit: None, material: mat.clone(), mesh: pav_glass_mesh.freeze() },
            eo_landmarks::set::Structure { name: eo_landmarks::plaza_architecture::GLASS.into(), cast: false, footway: false, kit: None, material: mat.clone(), mesh: plaza_glass.freeze() },
            eo_landmarks::set::Structure { name: eo_landmarks::plaza_architecture::STEEL.into(), cast: true, footway: false, kit: None, material: mat.clone(), mesh: plaza_steel.freeze() },
            eo_landmarks::set::Structure { name: eo_landmarks::plaza_architecture::BAY_FLOOR.into(), cast: false, footway: true, kit: None, material: mat, mesh: bay_floor_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-interior:clear-glass".into(), cast: false, footway: false, kit: None, material: glass_pane_mat, mesh: clear_glass_mesh.freeze() },
        ];
        let mut scene = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut materials = MaterialTable::new();
        let lm_out = append(&mut scene, &set, &mut materials, 0);

        eo_landmarks::features::set_ferry_architecture(false);
        let mut scene_off = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut materials_off = MaterialTable::new();
        let _ = append(&mut scene_off, &set, &mut materials_off, 0);
        eo_landmarks::features::set_ferry_architecture(_prev);

        let st_idx = materials.by_name("structure:ferry-building:stone:flood").expect("stone:flood material") as usize;
        let bm_idx = materials.by_name("structure:ferry-building:bay-metal:steel:flood").expect("bay-metal:steel:flood material") as usize;
        let fg_idx = materials.by_name("structure:ferry-building:glass").expect("ferry-building:glass material") as usize;
        let dl_idx = materials.by_name("structure:ferry-building:dial").expect("dial material") as usize;
        let bf_idx = materials.by_name("structure:ferry-building:belfry-void:dark").expect("belfry material") as usize;
        let cv_idx = materials.by_name("structure:ferry-building:cornice-cove:emissive-glass").expect("cornice-cove material") as usize;
        let nn_idx = materials.by_name("structure:ferry-building:neon:emissive-glass").expect("neon material") as usize;
        let pv_idx = materials.by_name("structure:ferry-building:pavilion-glass:clear-glass").expect("pavilion clear-glass material") as usize;
        let pg_idx = materials.by_name("structure:corridor-plaza:glass").expect("plaza glass material") as usize;
        let ps_idx = materials.by_name("structure:corridor-plaza:steel").expect("plaza steel material") as usize;
        let bp_idx = materials.by_name("structure:ferry-pier-deck:bay-floor:concrete").expect("bay-floor smooth concrete material") as usize;
        let cg_idx = materials.by_name("structure:ferry-interior:clear-glass").expect("clear-glass material") as usize;
        assert_ne!(materials.gpu[st_idx].flags & F_LM_FLOOD, 0, "stone:flood must set F_LM_FLOOD");
        assert_eq!(materials.gpu[st_idx].base[0] as u32, base_proj as u32);
        assert_eq!(materials.gpu[st_idx].base[2] as u32, body_n);
        assert_ne!(materials.gpu[bm_idx].flags & F_LM_FLOOD, 0, "bay-metal must set F_LM_FLOOD for East bayfront night uplighting");
        assert_eq!(materials.gpu[bm_idx].base[0] as u32, base_proj as u32);
        assert_eq!(materials.gpu[bm_idx].base[2] as u32, body_n);
        assert!((materials.gpu[fg_idx].rough_flatten - FERRY_CLERESTORY_TAG).abs() < 1e-5, "ferry-building:glass must bind FERRY_CLERESTORY_TAG for subtle night wing 2F glow");
        assert_ne!(materials.gpu[dl_idx].flags & F_LM_FLOOD, 0, "dial must set F_LM_FLOOD under --ferry-architecture");
        assert!(materials.gpu[dl_idx].thin_absorption < -500.0, "dial must suppress legacy white glow ceiling");
        assert_eq!(materials.gpu[dl_idx].base[0] as u32, base_proj as u32 + body_n);
        assert_eq!(materials.gpu[dl_idx].base[2] as u32, dial_n);
        // Verify neutral `[0.96, 0.96, 0.96]` dial bake preserves equal R==G==B channels so 2800K/5000K projectors stay clean.
        let dial_obj = scene.objects.iter().find(|o| o.material as usize == dl_idx).expect("dial object");
        let dial_col = scene.vertices[dial_obj.base_vertex as usize].color;
        let [dr, dg, db, _] = dial_col.to_le_bytes();
        assert_eq!(dr, dg, "dial neutral bake must keep R == G");
        assert_eq!(dg, db, "dial neutral bake must keep G == B");
        assert!((srgb_to_linear_byte(dr as u32) - 0.96).abs() < 0.015, "dial neutral bake must match 0.96 linear");

        assert_ne!(materials.gpu[bf_idx].flags & F_LM_FLOOD, 0, "belfry-void must bind F_LM_FLOOD for 5200K backlight");
        assert_eq!(materials.gpu[bf_idx].base[0] as u32, base_proj as u32 + body_n + dial_n);
        assert_eq!(materials.gpu[bf_idx].base[2] as u32, belfry_n);

        assert_ne!(materials.gpu[cv_idx].flags & F_LM_FLOOD, 0, "cornice-cove must bind F_LM_FLOOD for 5000K horizontal LED line");
        assert_eq!(materials.gpu[cv_idx].flags & surface_flags(15), surface_flags(SURFACE_PRECAST), "cornice-cove must set SURFACE_PRECAST");
        assert!((materials.gpu[cv_idx].rough_flatten - FERRY_CLOCK_DIAL_TAG).abs() < 1e-5, "cornice-cove must tag FERRY_CLOCK_DIAL_TAG");
        assert!(materials.gpu[cv_idx].thin_absorption < -500.0, "cornice-cove must keep 0% daytime emission");
        assert_eq!(materials.gpu[cv_idx].base[0] as u32, base_proj as u32 + body_n + dial_n + belfry_n);
        assert_eq!(materials.gpu[cv_idx].base[2] as u32, cove_n);
        assert!(
            crate::cc0::structure_class_for("structure:ferry-building:cornice-cove:emissive-glass", materials.gpu[cv_idx].flags).is_none(),
            "cornice-cove emissive glass must bypass CC0 masonry scans"
        );

        assert_ne!(materials.gpu[nn_idx].flags & F_LM_FLOOD, 0, "neon must bind F_LM_FLOOD for dual-sided night crimson glow");
        assert_eq!(materials.gpu[nn_idx].base[0] as u32, base_proj as u32 + body_n + dial_n + belfry_n + cove_n);
        assert_eq!(materials.gpu[nn_idx].base[2] as u32, neon_n);

        // Verify Sheet A-01 transparent 2F central pavilion glazing (`pavilion-glass:clear-glass`)
        assert_eq!(
            materials.gpu[pv_idx].flags,
            F_VERTEX_COLOUR | F_GLASS | F_BLEND | crate::authored::F_THIN_GLASS,
            "pavilion-glass:clear-glass must bind F_VERTEX_COLOUR | F_GLASS | F_BLEND | F_THIN_GLASS"
        );
        assert!((materials.gpu[pv_idx].params[0] - 0.08).abs() < 1e-5, "pavilion-glass rough must be 0.08");
        assert!((materials.gpu[pv_idx].params[1] - 0.0).abs() < 1e-5, "pavilion-glass metal must be 0.0");
        assert!((materials.gpu[pv_idx].base[3] - 0.14).abs() < 1e-5, "pavilion-glass alpha must be 0.14");
        assert!((materials.gpu[pv_idx].thin_absorption - 0.12).abs() < 1e-5, "pavilion-glass thin_absorption must be 0.12");
        let pv_obj = scene.objects.iter().find(|o| o.material as usize == pv_idx).expect("pavilion-glass object");
        assert_ne!(pv_obj.kind & BLEND_BIT, 0, "pavilion-glass:clear-glass must emit into blended transparent list");

        // Verify `--no-ferry-architecture` kill-switch parity on new materials
        let cv_off = materials_off.by_name("structure:ferry-building:cornice-cove:emissive-glass").expect("cornice-cove OFF fallback") as usize;
        assert_eq!(materials_off.gpu[cv_off].flags & F_LM_FLOOD, 0, "OFF must NOT bind F_LM_FLOOD on cornice-cove");
        let pv_off = materials_off.by_name("structure:ferry-building:pavilion-glass:clear-glass").expect("pavilion-glass OFF fallback") as usize;
        assert_eq!(materials_off.gpu[pv_off].flags & (F_GLASS | F_BLEND | crate::authored::F_THIN_GLASS), 0, "OFF must NOT promote pavilion-glass into blended thin-glass");

        assert_ne!(materials.gpu[pg_idx].flags & F_GLASS, 0, "corridor-plaza:glass must set F_GLASS");
        assert_ne!(materials.gpu[pg_idx].flags & F_BLEND, 0, "corridor-plaza:glass must set F_BLEND");
        assert!(lm_out.blend_first.is_some(), "corridor-plaza:glass must emit into blended static list");
        assert!((materials.gpu[ps_idx].params[0] - 0.40).abs() < 1e-4 && (materials.gpu[ps_idx].params[1] - 0.72).abs() < 1e-4, "corridor-plaza:steel must calibrate to pine-teal rough 0.40, metal 0.72");
        assert_eq!(materials.gpu[bp_idx].flags & F_VERTEX_COLOUR, F_VERTEX_COLOUR, "bay-floor must use smooth vertex-colour concrete (not materials.street wr_joints)");
        assert_ne!(materials.gpu[cg_idx].flags & crate::authored::F_THIN_GLASS, 0, "ferry-interior:clear-glass must enable F_THIN_GLASS");
        assert!((materials.gpu[cg_idx].params[0] - 0.08).abs() < 1e-4, "ferry-interior:clear-glass must sample full-res cubemap at rough 0.08");
        assert!((materials.gpu[cg_idx].thin_absorption - 0.08).abs() < 1e-4, "ferry-interior:clear-glass thin_absorption must be 0.08");
        assert!((materials.gpu[cg_idx].base[3] - 0.10).abs() < 1e-4, "ferry-interior:clear-glass alpha must be 0.10");
        assert_eq!(
            crate::cc0::structure_class_for("structure:ferry-building:bay-metal:steel:flood", materials.gpu[bm_idx].flags).map(|c| c.a),
            Some("blue_metal_plate"),
            "bay-metal:steel:flood must resolve to 4K CC0 blue_metal_plate"
        );
        assert_eq!(
            crate::cc0::structure_class_for("structure:ferry-pier-deck:bay-floor:concrete", materials.gpu[bp_idx].flags).map(|c| c.a),
            Some("concrete_wall_008"),
            "bay-floor must resolve to 4K CC0 concrete_wall_008"
        );

        // Verify `ferry-building-night:beacon-red` strips legacy rooftop neon (`y > 15 m`) when
        // `--ferry-architecture` is ON while preserving low pierhead beacons (`y = 5 m`) and restoring
        // 100% baseline triangles when OFF.
        let mut beacon_mesh = eo_landmarks::MeshArrays::new("ferry-night:beacon-red");
        beacon_mesh.quad([0.0, 5.0, 0.0], [1.0, 5.0, 0.0], [1.0, 5.5, 0.0], [0.0, 5.5, 0.0], [1.0, 0.1, 0.1]);
        beacon_mesh.quad([0.0, 22.0, 0.0], [1.0, 22.0, 0.0], [1.0, 23.0, 0.0], [0.0, 23.0, 0.0], [1.0, 0.1, 0.1]);
        let beacon_mat = eo_landmarks::data::Material {
            roughness: 0.35,
            metalness: 0.0,
            env_class: "facade-masonry".into(),
            surface: None,
            draw: None,
            wire: false,
            surface_options: None,
        };
        let mut night_set = LandmarkSet::default();
        night_set.landmarks.push(eo_landmarks::set::Landmark {
            id: "ferry-building-night".into(),
            name: "Ferry Building Night".into(),
            version: "1".into(),
            anchor: [0.0, 0.0],
            box_min: [0.0, 5.0, 0.0],
            box_max: [1.0, 23.0, 1.0],
            draws: vec![eo_landmarks::set::Draw {
                key: "beacon-red".into(),
                role: Role::Near,
                material: beacon_mat,
                mesh: beacon_mesh.freeze(),
            }],
            colliders: Vec::new(),
            stats: serde_json::Value::Null,
            build_ms: 0.0,
        });
        eo_landmarks::features::set_ferry_architecture(true);
        let mut s_on = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut m_on = MaterialTable::new();
        let out_on = append(&mut s_on, &night_set, &mut m_on, 0);
        eo_landmarks::features::set_ferry_architecture(false);
        let mut s_off = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut m_off = MaterialTable::new();
        let out_off = append(&mut s_off, &night_set, &mut m_off, 0);
        eo_landmarks::features::set_ferry_architecture(_prev);
        assert_eq!(out_on.near_triangles, 2, "ON must keep only low pierhead beacon (2 tris) and strip legacy rooftop neon");
        assert_eq!(out_off.near_triangles, 4, "OFF must restore all 4 beacon-red triangles (kill-switch parity)");
    }

    #[test]
    fn ferry_sheet_a01_night_photometry_shader_validates_wgsl_and_metal() {
        let _guard = FERRY_ARCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = eo_landmarks::features::ferry_architecture();
        let features = crate::look::ShaderFeatures::NONE;
        for on in [false, true] {
            eo_landmarks::features::set_ferry_architecture(on);
            crate::look::with_shader_features(features, || {
                let src = crate::look::city_shader_source_class(crate::look::CITY_LANDMARK);
                assert!(src.contains("vec3<f32>(0.96, 1.00, 1.14)"), "missing 5000K cool CCT in lm_flood3");
                assert!(src.contains("vec3<f32>(1.42, 0.80, 0.22)"), "missing 2800K gold CCT in lm_flood3");
                assert!(src.contains("vec3<f32>(1.00, 1.04, 1.22)"), "missing 5200K white CCT in lm_flood3");
                assert!(src.contains("vec3<f32>(0.34, 0.25, 0.14)"), "missing subtle wing 2F glow in LM_FERRY_CLERESTORY");
                assert!(src.contains("const LM_FERRY_CONCRETE_FLOOR: f32"), "missing LM_FERRY_CONCRETE_FLOOR");
                assert!(src.contains("const LM_FERRY_MOSAIC_FLOOR: f32"), "missing LM_FERRY_MOSAIC_FLOOR");
                assert!(src.contains("const LM_FERRY_PENDANT_OPAL: f32"), "missing LM_FERRY_PENDANT_OPAL");
                assert!(src.contains("fn lm_ferry_concrete_floor("), "missing lm_ferry_concrete_floor");
                assert!(src.contains("fn lm_ferry_mosaic_floor("), "missing lm_ferry_mosaic_floor");
                assert!(src.contains("fn lm_ferry_pendant_opal("), "missing lm_ferry_pendant_opal");
                crate::cache_visibility_test::validate(&src);
            });
        }
        eo_landmarks::features::set_ferry_architecture(prev);
    }

    #[test]
    fn ferry_interior_surface_tags_clock_hands_range_and_east_neon_calibration_hold() {
        let _guard = FERRY_ARCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = eo_landmarks::features::ferry_architecture();
        eo_landmarks::features::set_ferry_architecture(true);

        // Verify East bayfront rooftop neon alignment constants match Sheet A-02 spec.
        assert!((FERRY_NEON_DEPTH_FRAC - (-0.84)).abs() < 1e-9, "FERRY_NEON_DEPTH_FRAC must be -0.84");
        assert!((FERRY_NEON_Y_MID_M - 22.625).abs() < 1e-9, "FERRY_NEON_Y_MID_M must be 22.625");
        assert_eq!(detail_surface_tag(Some("lm-ferry-concrete-floor"), None), Some(-26.0));
        assert_eq!(detail_surface_tag(Some("lm-ferry-mosaic-floor"), None), Some(-27.0));
        assert_eq!(detail_surface_tag(Some("lm-ferry-pendant-opal"), None), Some(-28.0));

        let mut dial_mesh = eo_landmarks::MeshArrays::new("ferry-building:dial");
        let base_y_ref = 3.25_f64;
        let top_y = base_y_ref + eo_landmarks::ferry_building::spec().tower.flagstaff_top_m;
        dial_mesh.quad([0.0, top_y - 1.0, 0.0], [1.0, top_y - 1.0, 0.0], [1.0, top_y, 0.0], [0.0, top_y, 0.0], [1.0, 1.0, 1.0]);

        let mut conc_mesh = eo_landmarks::MeshArrays::new("ferry-interior:floor-concrete");
        conc_mesh.quad([0.0, base_y_ref + 0.02, 0.0], [4.0, base_y_ref + 0.02, 0.0], [4.0, base_y_ref + 0.02, 4.0], [0.0, base_y_ref + 0.02, 4.0], [0.10, 0.12, 0.14]);

        let mut mosaic_mesh = eo_landmarks::MeshArrays::new("ferry-interior:floor-marble");
        mosaic_mesh.quad([0.0, base_y_ref + 5.20, 0.0], [4.0, base_y_ref + 5.20, 0.0], [4.0, base_y_ref + 5.20, 4.0], [0.0, base_y_ref + 5.20, 4.0], [0.62, 0.55, 0.45]);

        let mut opal_mesh = eo_landmarks::MeshArrays::new("ferry-interior:pendant-opal");
        opal_mesh.quad([0.0, base_y_ref + 3.5, 0.0], [0.3, base_y_ref + 3.5, 0.0], [0.3, base_y_ref + 3.8, 0.0], [0.0, base_y_ref + 3.8, 0.0], [0.95, 0.90, 0.80]);

        let mut brick_mesh = eo_landmarks::MeshArrays::new("ferry-interior:brick");
        brick_mesh.quad([0.0, base_y_ref + 1.0, 0.0], [2.0, base_y_ref + 1.0, 0.0], [2.0, base_y_ref + 4.0, 0.0], [0.0, base_y_ref + 4.0, 0.0], [0.38, 0.30, 0.20]);

        let mut hands_mesh = eo_landmarks::MeshArrays::new("ferry-building:clock-hands");
        // Two quads (8 vertices) representing minute + hour hands on a tower face.
        hands_mesh.quad([0.0, base_y_ref + 38.0, 0.0], [0.2, base_y_ref + 38.0, 0.0], [0.2, base_y_ref + 41.0, 0.0], [0.0, base_y_ref + 41.0, 0.0], [0.05, 0.04, 0.03]);
        hands_mesh.quad([0.0, base_y_ref + 38.0, 0.1], [2.0, base_y_ref + 38.0, 0.1], [2.0, base_y_ref + 38.3, 0.1], [0.0, base_y_ref + 38.3, 0.1], [0.05, 0.04, 0.03]);

        let mat = eo_landmarks::data::Material {
            roughness: 0.34,
            metalness: 0.0,
            env_class: "facade-masonry".into(),
            surface: None,
            draw: None,
            wire: false,
            surface_options: None,
        };
        let mut set = LandmarkSet::default();
        set.structures = vec![
            eo_landmarks::set::Structure { name: "ferry-building:dial".into(), cast: true, footway: false, kit: None, material: mat.clone(), mesh: dial_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-interior:floor-concrete".into(), cast: false, footway: false, kit: None, material: mat.clone(), mesh: conc_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-interior:floor-marble".into(), cast: true, footway: false, kit: None, material: mat.clone(), mesh: mosaic_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-interior:pendant-opal".into(), cast: false, footway: false, kit: None, material: mat.clone(), mesh: opal_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-interior:brick".into(), cast: true, footway: false, kit: None, material: mat.clone(), mesh: brick_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:clock-hands".into(), cast: true, footway: false, kit: None, material: mat, mesh: hands_mesh.freeze() },
        ];
        let mut scene = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut materials = MaterialTable::new();
        let lm_out = append(&mut scene, &set, &mut materials, 0);
        eo_landmarks::features::set_ferry_architecture(prev);

        // Verify all 3 Ferry interior shader tags & base elevation grounding.
        let fc_idx = materials.by_name("structure:ferry-interior:floor-concrete").expect("floor-concrete mat") as usize;
        assert_eq!(materials.gpu[fc_idx].flags, F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST));
        assert!((materials.gpu[fc_idx].rough_flatten - FERRY_CONCRETE_FLOOR_TAG).abs() < 1e-5);
        assert!((materials.gpu[fc_idx].base[1] - base_y_ref as f32).abs() < 1e-3);

        let fm_idx = materials.by_name("structure:ferry-interior:floor-marble").expect("floor-marble mat") as usize;
        assert_eq!(materials.gpu[fm_idx].flags, F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST));
        assert!((materials.gpu[fm_idx].rough_flatten - FERRY_MOSAIC_FLOOR_TAG).abs() < 1e-5);
        assert!((materials.gpu[fm_idx].base[1] - base_y_ref as f32).abs() < 1e-3);

        let op_idx = materials.by_name("structure:ferry-interior:pendant-opal").expect("pendant-opal mat") as usize;
        assert_eq!(materials.gpu[op_idx].flags, F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST));
        assert!((materials.gpu[op_idx].rough_flatten - FERRY_PENDANT_OPAL_TAG).abs() < 1e-5);

        let br_idx = materials.by_name("structure:ferry-interior:brick").expect("brick mat") as usize;
        assert!((materials.gpu[br_idx].params[0] - 0.56).abs() < 1e-4, "ferry-interior:brick must calibrate to rough 0.56");

        // Verify live clock hands vertex range capture & shadow-casting painted-steel material.
        let (v_start, v_count) = lm_out.ferry_clock_hands.expect("ferry_clock_hands range captured");
        assert_eq!(v_count, 8, "clock-hands must capture all 8 vertices from 2 quads");
        assert!(v_start as usize + v_count as usize <= scene.vertices.len(), "clock-hands vertex slice must be in bounds");
        let ch_idx = materials.by_name("structure:ferry-building:clock-hands:steel").expect("clock-hands painted-steel mat") as usize;
        assert_eq!(materials.gpu[ch_idx].flags, F_VERTEX_COLOUR | surface_flags(SURFACE_PAINTED_STEEL));
        let ch_obj = scene.objects.iter().find(|o| o.material as usize == ch_idx).expect("clock-hands object");
        assert_eq!(ch_obj.kind & 255, ObjectKind::Landmark as u32, "clock-hands must cast sun shadows");
        assert_eq!(ch_obj.base_vertex as u32, v_start, "clock-hands object base_vertex must align with captured v_start");
        assert!(scene.objects.iter().enumerate().any(|(i, _)| lm_out.rigid_row(i)));
        for (i, o) in scene.objects.iter().enumerate() {
            if (v_start..v_start + v_count).contains(&(o.base_vertex as u32)) {
                assert!(!lm_out.rigid_row(i), "moving clock hand entered static camera replay");
            }
        }

        // Verify absent clock-hands leaves `ferry_clock_hands == None`.
        let mut empty_set = LandmarkSet::default();
        empty_set.structures = vec![];
        let mut s0 = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut m0 = MaterialTable::new();
        assert!(append(&mut s0, &empty_set, &mut m0, 0).ferry_clock_hands.is_none());

        // Verify explicit dispatch order (all 3 Ferry interior tags appear BEFORE `< LM_SHOPFRONT + 0.5`)
        // and validate Naga WGSL + Apple Metal MSL 2.4 under `ShaderFeatures::ALL`.
        crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, || {
            let src = crate::look::city_shader_source_class(crate::look::CITY_LANDMARK);
            let shop_pos = src.find("if (LM_SHOP_ON && tag < LM_SHOPFRONT + 0.5)").expect("shopfront branch");
            for pat in [
                "if (abs(tag - LM_FERRY_CONCRETE_FLOOR) < 0.45)",
                "if (abs(tag - LM_FERRY_MOSAIC_FLOOR) < 0.45)",
                "if (abs(tag - LM_FERRY_PENDANT_OPAL) < 0.45)",
                "if (abs(tag - LM_FERRY_INTERIOR_WARM) < 0.45)",
            ] {
                let p = src.find(pat).unwrap_or_else(|| panic!("missing dispatch branch {pat}"));
                assert!(p < shop_pos, "{pat} must dispatch BEFORE LM_SHOPFRONT catch-all");
            }
            crate::cache_visibility_test::validate(&src);
        });
    }
}

#[cfg(test)]
mod true_floods_tests {
    use super::*;

    /// Three floods on one face with powers 15 to 1 apart: after the rule every aim point takes
    /// the stone's level, so the brightest is within 1.5 of the dimmest; a face turned another
    /// way is levelled on its own, and a far flood gets the candela its distance needs.
    #[test]
    fn every_flood_aims_for_the_same_level_on_the_stone() {
        let row = |at: [f64; 3], to: [f64; 3], cd: f32| {
            let d: [f64; 3] = std::array::from_fn(|k| to[k] - at[k]);
            let l = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            let (ci, co) = (24f64.to_radians().cos() as f32, 48f64.to_radians().cos() as f32);
            [at[0] as f32, at[1] as f32, at[2] as f32, cd, (d[0] / l) as f32, (d[1] / l) as f32, (d[2] / l) as f32, co, ci, 0.02, 0.0, 0.0]
        };
        let n = [0.0, 0.0, 1.0];
        let aims = [([0.0, 10.0, 0.0], n), ([0.0, 35.0, 0.0], n), ([0.0, 55.0, 0.0], n), ([60.0, 10.0, -30.0], [1.0, 0.0, 0.0])];
        let mut rows = vec![row([0.0, 2.0, 14.0], aims[0].0, 1_000.0), row([0.0, 21.0, 14.0], aims[1].0, 500.0), row([0.0, 41.0, 13.0], aims[2].0, 15_000.0), row([100.0, 2.0, -30.0], aims[3].0, 10.0)];
        level_floods(&mut rows, &aims.map(Some));
        let nits: Vec<f64> = aims.iter().map(|&(p, n)| rows.iter().map(|r| flood_row_lux(r, p, n)).sum::<f64>() * FLOOD_STONE_RHO / std::f64::consts::PI).collect();
        assert!(nits.iter().all(|&l| (5.0..=12.0).contains(&l)), "{nits:?}");
        let (hi, lo) = nits.iter().fold((0.0f64, f64::MAX), |(h, l), &v| (h.max(v), l.min(v)));
        assert!(hi / lo <= 1.5, "{nits:?}");
        assert!(rows[3][3] > rows[0][3], "farther takes more candela");
    }
}

#[cfg(test)]
mod night_balance_front {
    /// (`--night-balance`) The body projectors together give the front some ten times the drawn road.
    #[test]
    fn the_ferry_fronts_floodlights_hold_stone_to_the_road() {
        eo_landmarks::features::set_ferry_building(true);
        eo_landmarks::features::set_ferry_architecture(true);
        eo_landmarks::night_balance::set(true);
        let (rows, body, ..) = super::ferry_building_projector_rows();
        eo_landmarks::night_balance::set(false);
        let sp = eo_landmarks::ferry_building::spec();
        let s = eo_data::groundscale::scale();
        let (nw, sw) = (sp.record.north_west.map(|v| v * s), sp.record.south_west.map(|v| v * s));
        let l = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
        let n = [-(sw[1] - nw[1]) / l, 0.0, (sw[0] - nw[0]) / l];
        let p = [2284.355_f64, 8.438, -1900.427];
        let side = if n[0] * (2295.0 - p[0]) + n[2] * (-1839.0 - p[2]) < 0.0 { -1.0 } else { 1.0 };
        // the front from foot to cornice, as `lm_flood3` adds it, with its near clamp
        let at_height = |y: f64| -> f64 { rows.iter().take(body as usize).map(|r| {
            let d = [f64::from(r[0]) - p[0], f64::from(r[1]) - y, f64::from(r[2]) - p[2]];
            let raw = d.iter().map(|v| v * v).sum::<f64>().max(0.25);
            let ln = d.map(|v| v / raw.sqrt());
            let ct = -(ln[0] * f64::from(r[4]) + ln[1] * f64::from(r[5]) + ln[2] * f64::from(r[6]));
            let t = ((ct - f64::from(r[7])) / f64::from(r[8] - r[7])).clamp(0.0, 1.0);
            let beam = t * t * (3.0 - 2.0 * t) + f64::from(r[9]) * f64::from(u8::from(ct >= 0.0));
            f64::from(r[3]) * beam / raw.max(25.0) * ((ln[0] * n[0] + ln[2] * n[2]) * side).max(0.0)
        }).sum() };
        for y in [1.0, 3.0, 5.0, 7.0, 9.0, 12.0] {
            println!("PROFILE {y} m {:.2} lux", at_height(y));
        }
        let profile = [1.0, 3.0, 5.0, 7.0, 9.0, 12.0].map(at_height);
        let (lo, hi) = profile.iter().fold((f64::MAX, 0.0_f64), |(l, h), &v| (l.min(v), h.max(v)));
        assert!(hi <= 3.0 * lo, "even from foot to cornice: {profile:?}");
        let lux = at_height(p[1] - 2.4);
        use eo_landmarks::night_balance::{DRAWN_ROAD_ALBEDO, FERRY_STONE_ALBEDO, ROAD_LUX};
        let ratio = lux * FERRY_STONE_ALBEDO / (ROAD_LUX * DRAWN_ROAD_ALBEDO);
        println!("FRONTRATIO {lux:.2} lux {ratio:.1}");
        assert!((7.5..=12.5).contains(&ratio), "{ratio}");
    }
}
