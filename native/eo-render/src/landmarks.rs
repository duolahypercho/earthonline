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

/// (`--ferry-architecture`) Architectural night floodlight projector rig for the San Francisco
/// Ferry Building west entrance pavilion, paired Corinthian columns, north/south wing arcades,
/// 4-sided 245-ft Giralda clock tower shaft & belfry, plus a separate 4-face warm `~2600K` backlit
/// clock dial rig (each projector stored as 3 `vec4<f32>` rows in `LM_PROJ`, `at.y` relative to
/// the Ferry Building's `base_y` so `m.base.y` grounds the rig to exact terrain height).
fn ferry_building_projector_rows() -> (Vec<[f32; 12]>, u32, u32) {
    let sp = eo_landmarks::ferry_building::spec();
    let inf = &sp.inferred;
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
    let r = &sp.record;
    let (nw, nb, sw) = (sc(r.north_west), sc(r.north_bay), sc(r.south_west));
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
    let pav: Vec<[f64; 2]> = r.pavilion.iter().map(|p| local(sc(*p))).collect();
    let (pu0, pu1, pd) = (pav[0][0].min(pav[1][0]), pav[2][0].max(pav[3][0]), pav[1][1].max(pav[2][1]));
    let mid_pav = 0.5 * (pu0 + pu1);
    let pp = inf.pavilion_arch_pitch_m;
    let tc = local(sc(sp.tower.centre_surveyed));
    let h0 = sp.tower.stages[0].side_m * 0.5;
    let shaft_top = sp.tower.stages[0].top_m;
    let dial_y_rel = shaft_top - inf.dial_centre_below_shaft_top_m;

    let mut rows: Vec<[f32; 12]> = Vec::with_capacity(20);
    let make_proj = |at: [f64; 3], target: [f64; 3], surf_n: [f64; 3], lux: f64, inner_deg: f64, outer_deg: f64, spill: f64| -> [f32; 12] {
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
            0.0,
            0.0,
        ]
    };

    let west_n = [n[0], 0.0, n[1]];
    let east_n = [-n[0], 0.0, -n[1]];
    // 1. Four west pavilion Corinthian column & giant arch grazing uplights (tightened upward
    //    `14..38 deg` cone & `y = 12.6` aim so columns sculpt smoothly without overshooting up onto
    //    the clock tower shaft, zero pedestal hotspots).
    for col_u in [mid_pav - 1.5 * pp, mid_pav - 0.5 * pp, mid_pav + 0.5 * pp, mid_pav + 1.5 * pp] {
        rows.push(make_proj(at_frame(col_u, pd + 9.8, 2.6), at_frame(col_u, pd + 0.1, 12.6), west_n, 8.4, 14.0, 38.0, 0.02));
    }
    // 2. Two lower west pavilion entrance pier & MARKETPLACE frieze grazing uplights.
    for off in [-7.5 * s, 7.5 * s] {
        rows.push(make_proj(at_frame(mid_pav + off, pd + 11.5, 2.0), at_frame(mid_pav + off, pd + 0.1, 6.8), west_n, 6.8, 20.0, 50.0, 0.02));
    }
    // 3. Four north & south wing arcade grazing uplights across the full 200 m west frontage.
    for wu in [22.0, 56.0, 144.0, 178.0] {
        rows.push(make_proj(at_frame(wu * s, 13.5, 2.5), at_frame(wu * s, 0.0, 10.2), west_n, 7.2, 24.0, 54.0, 0.02));
    }
    // 4. Four 245-ft Giralda clock tower shaft floodlights (all 4 faces: west, south, east, north),
    //    pulled to `h0 + 14.0 m` and restrained to `3.6 lux` (target `Y ~ 95..105` matching real
    //    vlog 35 `Y = 93.9`) so the warm backlit clock dial (`52 lux`, `Y ~ 158..166`) shines clearly
    //    brighter than the neutral-lit stone shaft around it.
    let face_ns: [([f64; 2], [f64; 3]); 4] = [
        ([0.0, 1.0], west_n),
        ([1.0, 0.0], [u[0], 0.0, u[1]]),
        ([0.0, -1.0], east_n),
        ([-1.0, 0.0], [-u[0], 0.0, -u[1]]),
    ];
    for (nd, wn) in face_ns {
        let src = at_frame(tc[0] + nd[0] * (h0 + 14.0), tc[1] + nd[1] * (h0 + 14.0), 24.5);
        let tgt = at_frame(tc[0] + nd[0] * h0, tc[1] + nd[1] * h0, 38.0);
        rows.push(make_proj(src, tgt, wn, 3.6, 20.0, 46.0, 0.02));
    }
    // 5. Two upper tower belfry & lantern dome accent projectors (west & east).
    for (sgn, wn) in [(1.0, west_n), (-1.0, east_n)] {
        let src = at_frame(tc[0], tc[1] + sgn * (h0 + 13.0), 42.0);
        let tgt = at_frame(tc[0], tc[1] + sgn * (h0 * 0.7), 53.5);
        rows.push(make_proj(src, tgt, wn, 3.2, 22.0, 48.0, 0.02));
    }
    let body_count = rows.len() as u32;

    // 6. Four dedicated warm ~2600K backlit clock-dial projectors (one per clock face, `52 lux`
    //    with warm antique ivory-gold vertex tint `[1.00, 0.88, 0.58]` so the dial shines clearly
    //    brighter at `Y ~ 158..168` than the `Y ~ 95..105` stone shaft, matching vlog 35 `162.4` vs `93.9`).
    for (nd, wn) in face_ns {
        let src = at_frame(tc[0] + nd[0] * (h0 + 5.5), tc[1] + nd[1] * (h0 + 5.5), dial_y_rel);
        let tgt = at_frame(tc[0] + nd[0] * (h0 + 0.12), tc[1] + nd[1] * (h0 + 0.12), dial_y_rel);
        rows.push(make_proj(src, tgt, wn, 52.0, 42.0, 58.0, 0.03));
    }
    let dial_count = rows.len() as u32 - body_count;
    (rows, body_count, dial_count)
}

/// Starting indices and counts `(body_first, body_count, dial_first, dial_count)` of the Ferry
/// Building floodlight rigs appended to `LM_PROJ` when `--ferry-architecture` is active.
fn ferry_projector_layout() -> Option<(u32, u32, u32, u32)> {
    if !eo_landmarks::features::ferry_architecture() || eo_landmarks::towers_level() < 3 {
        return None;
    }
    let base_count = eo_landmarks::towers3::projector_rows().0.len() as u32;
    let (_, body_count, dial_count) = ferry_building_projector_rows();
    Some((base_count, body_count, base_count + body_count, dial_count))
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
        g.base = [v(0), v(1), v(2), 1.0];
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
    }
    g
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
    if v3 && eo_landmarks::features::ferry_architecture() {
        let (fb_rows, _, _) = ferry_building_projector_rows();
        proj.extend(fb_rows);
    }
    s.push_str(&format!("const LM_V3: bool = {v3};\nconst LM_PROJ_COUNT: u32 = {}u;\nconst LM_PROJ: array<vec4<f32>, {}> = array<vec4<f32>, {}>(\n", proj.len(), proj.len().max(1) * 3, proj.len().max(1) * 3));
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

/// Append the set's static draws to the scene's arrays and table; their
/// materials to `materials`; their LOD groups numbered from `group_base`.
pub fn append(scene: &mut Scene, set: &LandmarkSet, materials: &mut MaterialTable, group_base: u32) -> LandmarkStatic {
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
    for l in &set.landmarks {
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
    // the glazing last (access.rs): blended objects must stand at the end of the static table.
    let is_blended = |s: &&eo_landmarks::set::Structure| matches!(s.material.draw.as_deref(), Some(DRAW_GLASS_PANE | eo_landmarks::golden_gate::safety_net::DRAW));
    meshes.extend(set.structures.iter().filter(|s| !s.mesh.is_empty()).filter(|s| !is_blended(s)).map(|s| &s.mesh));
    meshes.extend(set.structures.iter().filter(|s| !s.mesh.is_empty()).filter(is_blended).map(|s| &s.mesh));
    if let Some(tg) = toll_glass.as_ref().filter(|s| !s.mesh.is_empty()) {
        meshes.push(&tg.mesh);
    }
    let t = std::time::Instant::now();
    let chunks = chunk_meshes(&meshes);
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
    for (li, l) in set.landmarks.iter().enumerate() {
        let group = group_base + li as u32;
        let (mn, mx) = (Vec3::from(l.box_min), Vec3::from(l.box_max));
        let (c, h) = ((mn + mx) * 0.5, (mx - mn) * 0.5);
        // The box's half extents ride in the group's radius and two of its
        // words, bit cast (cull.wgsl `lod`, kind 3).
        out.groups.push(GpuLodGroup { center: c.to_array(), radius: h.x, ready: h.y.to_bits(), detailed: 0, kind: GROUP_KIND, level: h.z.to_bits() });
        out.boxes.push((l.id.clone(), l.box_min, l.box_max));
        let features = eo_landmarks::suspension::features();
        for d in &l.draws {
            let mut gm = material(&d.material, l.anchor, true);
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
                Role::Near if d.key != "skirt" => (ObjectKind::Landmark, crate::scene::LOD_LANDMARK_NEAR),
                Role::Near => (ObjectKind::LandmarkNoShadow, crate::scene::LOD_LANDMARK_NEAR),
                Role::Far => (ObjectKind::LandmarkNoShadow, crate::scene::LOD_LANDMARK_FAR),
                Role::Always => (ObjectKind::LandmarkNoShadow, crate::scene::LOD_ALWAYS),
            };
            match d.role {
                Role::Near => out.near_triangles += m.triangles(),
                Role::Far => out.far_triangles += m.triangles(),
                Role::Always => out.always_triangles += m.triangles(),
            }
            out.objects += push_chunks(scene, next_chunks(), kind, role, group, mat);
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
    let ordered: Vec<&eo_landmarks::set::Structure> = set
        .structures
        .iter()
        .filter(|s| !s.mesh.is_empty())
        .filter(|s| !is_blended(s))
        .chain(set.structures.iter().filter(|s| !s.mesh.is_empty()).filter(is_blended))
        .chain(toll_glass.as_ref().filter(|s| !s.mesh.is_empty()))
        .collect();
    let ferry_flood_rig = ferry_projector_layout();
    let ferry_base_y = ordered
        .iter()
        .find(|s| s.name == "ferry-building:dial")
        .map(|s| s.mesh.max_y - eo_landmarks::ferry_building::spec().tower.flagstaff_top_m)
        .unwrap_or(2.4);
    for s in ordered {
        if is_blended(&s) {
            let mat = materials.named(&format!("structure:{}", s.name), material(&s.material, [0.0, 0.0], false));
            let first = scene.objects.len();
            out.blend_first.get_or_insert(first as u32);
            out.objects += push_chunks(scene, next_chunks(), ObjectKind::LandmarkNoShadow, crate::scene::LOD_ALWAYS, crate::scene::NO_GROUP, mat);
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
        if s.footway {
            // The plaza paving: the street surface's material (its concrete
            // scan) in the footway class, the JS palette tone as its tint.
            let mat = materials.street();
            let first = scene.objects.len();
            out.objects += push_chunks(scene, next_chunks(), ObjectKind::Street, crate::scene::LOD_ALWAYS, crate::scene::NO_GROUP, mat);
            let vfirst = scene.objects[first].base_vertex as usize;
            // Surveyed slab plazas carry their record code (plaza_slab_w); footways with
            // explicit per-vertex kerb-distance tags (`s.mesh.tags`, e.g. Ferry Building
            // forecourt and rail boarding island decks) preserve their packed `normal.w` so
            // `cc0_scoring`, `wx_walk` and `sp_slabs` draw true 3-ft SF scored concrete; all
            // other footways take -127 (no kerb line).
            let slab_w = eo_landmarks::plaza::slab_paving_index(&s.name).map(plaza_slab_w);
            let keep_tags = slab_w.is_none() && s.mesh.tags.is_some();
            let fallback_w = slab_w.unwrap_or(-127i8);
            for v in &mut scene.vertices[vfirst..] {
                v.color = (v.color & 0x00ff_ffff) | ((crate::street::class::FOOTWAY as u32) << 24);
                if !keep_tags || (v.normal >> 24) == 0 {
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
        let mat = if s.name == "ferry-building:dial" {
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
            if let Some((_, _, dial_first, dial_count)) = ferry_flood_rig {
                // Warm antique ivory-gold milk-glass linear tint so the 52-lux backlit dial reads
                // rich ~2600K golden-ivory against the cooler ~3900K neutral-warm floodlit shaft (vlog 35 `#ada471`).
                ferry_bake_rgb = Some([1.00_f32, 0.88, 0.58]);
                gm.flags |= F_LM_FLOOD;
                gm.thin_absorption = -1000.0;
                gm.params[2] = 0.0;
                gm.params[3] = 0.0;
                gm.base = [dial_first as f32, base_y as f32, dial_count as f32, 1.0];
            } else {
                gm.thin_absorption = dial_ceil_y as f32;
            }
            materials.named("structure:ferry-building:dial", gm)
        } else if let (Some((body_first, body_count, _, _)), Some((flood_key, bake_rgb, rough))) = (
            ferry_flood_rig,
            match s.name.as_str() {
                "ferry-building:stone" => Some(("structure:ferry-building:stone:flood", [0.6724_f32, 0.5972, 0.4678], 0.84_f32)),
                "ferry-building:trim" => Some(("structure:ferry-building:trim:flood", [0.5841_f32, 0.5210, 0.4233], 0.82_f32)),
                "ferry-building:tower" => Some(("structure:ferry-building:tower:flood", [0.7913_f32, 0.7682, 0.7157], 0.78_f32)),
                "ferry-building:tower-trim" => Some(("structure:ferry-building:tower-trim:flood", [0.5841_f32, 0.5210, 0.4233], 0.80_f32)),
                "ferry-building:sash" => Some(("structure:ferry-building:sash:flood", [0.7913_f32, 0.7682, 0.7157], 0.58_f32)),
                _ => None,
            },
        ) {
            ferry_bake_rgb = Some(bake_rgb);
            let mut gm = material(&s.material, [0.0, 0.0], false);
            gm.flags = F_VERTEX_COLOUR | surface_flags(SURFACE_PRECAST) | F_LM_FLOOD;
            gm.params = [rough, 0.0, 0.0, 0.0];
            gm.rough_flatten = FERRY_CLOCK_DIAL_TAG;
            gm.thin_absorption = -1000.0;
            gm.base = [body_first as f32, ferry_base_y as f32, body_count as f32, 1.0];
            materials.named(flood_key, gm)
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
                None => materials.named(&format!("structure:{}", s.name), material(&s.material, [0.0, 0.0], false)),
            }
        };
        let kind = if s.cast { ObjectKind::Landmark } else { ObjectKind::LandmarkNoShadow };
        let first = scene.objects.len();
        out.objects += push_chunks(scene, next_chunks(), kind, crate::scene::LOD_ALWAYS, crate::scene::NO_GROUP, mat);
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
        out.always_triangles += s.mesh.triangles();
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
    pub verts: Vec<Vertex>,
    pub idx: Vec<u32>,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// `chunk_mesh` of every mesh, over a few threads; in the meshes' order.
pub fn chunk_meshes(meshes: &[&eo_landmarks::Frozen]) -> Vec<Vec<Chunk>> {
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
                        mine.push((i, chunk_mesh(meshes[i])));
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

/// Push chunks as objects of the static table. Returns the objects pushed.
pub fn push_chunks(scene: &mut Scene, chunks: Vec<Chunk>, kind: ObjectKind, role: u32, group: u32, material: u32) -> usize {
    let n = chunks.len();
    for Chunk { verts, idx, min: mn, max: mx } in chunks {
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
    let mut cells: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
    let mut order: Vec<(i64, i64)> = Vec::new();
    for t in m.indices.chunks_exact(3) {
        let (mut x, mut z) = (0.0f64, 0.0f64);
        for &i in t {
            x += m.positions[3 * i as usize] as f64;
            z += m.positions[3 * i as usize + 2] as f64;
        }
        let key = ((x / 3.0 / CHUNK_M).floor() as i64, (z / 3.0 / CHUNK_M).floor() as i64);
        let e = cells.entry(key).or_insert_with(|| {
            order.push(key);
            Vec::new()
        });
        e.extend_from_slice(t);
    }
    let mut out = Vec::with_capacity(order.len());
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
    for key in order {
        let tris = &cells[&key];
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
        for v in &verts {
            for k in 0..3 {
                mn[k] = mn[k].min(v.pos[k]);
                mx[k] = mx[k].max(v.pos[k]);
            }
        }
        out.push(Chunk { verts, idx, min: mn, max: mx });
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
    for (name, key) in [("PAVEMENT", "asphaltSrgb"), ("MEDIAN", "barrierSrgb"), ("STRIPE", "yellowSrgb")] {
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
                dir: [0.0, -1.0, 0.0],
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

/// The landmarks' WGSL appended to the city shader (look.rs `city_shader_source`):
/// the landmark surfaces, then the shore's ground and wall surfaces
/// (`shore_surface.wgsl`, which uses the former's helpers).
pub fn city_wgsl() -> String {
    landmarks_constants_wgsl() + &authored_constants_wgsl() + crate::wgsl!("landmarks_surface.wgsl") + crate::wgsl!("shore_surface.wgsl")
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

/// The wire members on the GPU.
pub struct LandmarksGpu {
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
        let src = format!("{}\nconst LM_WIRE_JOINTS: bool = {joints};\nconst LM_WIRE_ROUND: bool = {round};\nconst LM_WIRE_AERIAL_VERTEX: bool = {sky_vertex};\n{}", crate::look::city_shader_source_wire(), crate::wgsl!("landmarks_wire.wgsl"));
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("landmarks_wire.wgsl"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("landmark-wires-layout"), bind_group_layouts: &[Some(w.draw_bgl), Some(w.main_bgl), Some(&bgl)], immediate_size: 0 });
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
            multisample: wgpu::MultisampleState { count: w.sample_count, ..Default::default() },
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
        Some(Self { vbuf, ibuf, index_count: w.indices.len() as u32, ranges, pipeline, overlay, bg, bytes })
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

    #[test]
    fn tagged_footways_preserve_kerb_distance_and_skylight_glass_binds_clerestory_tag() {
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
        let _prev = eo_landmarks::features::ferry_architecture();
        eo_landmarks::features::set_ferry_architecture(false);
        let base_proj = eo_landmarks::towers3::projector_rows().0.len();
        let wgsl_off = authored_constants_wgsl();
        assert!(wgsl_off.contains(&format!("const LM_PROJ_COUNT: u32 = {base_proj}u;")));
        assert!(wgsl_off.contains("const LM_TOWER_FLOOD_RGB: vec3<f32> = vec3<f32>(1.598"), "OFF must keep baseline flood RGB");
        assert!(ferry_projector_layout().is_none());

        eo_landmarks::features::set_ferry_architecture(true);
        let (fb_rows, body_n, dial_n) = ferry_building_projector_rows();
        assert_eq!(body_n, 16);
        assert_eq!(dial_n, 4);
        assert_eq!(fb_rows.len(), 20);
        let wgsl_on = authored_constants_wgsl();
        assert!(wgsl_on.contains(&format!("const LM_PROJ_COUNT: u32 = {}u;", base_proj + 20)));
        assert!(wgsl_on.contains("const LM_TOWER_FLOOD_RGB: vec3<f32> = vec3<f32>(1.117"), "ON must emit neutral-warm ~3900K flood RGB");

        let mut stone_mesh = eo_landmarks::MeshArrays::new("ferry-building:stone");
        stone_mesh.quad([0.0, 5.0, 0.0], [1.0, 5.0, 0.0], [1.0, 6.0, 0.0], [0.0, 6.0, 0.0], [0.95, 0.94, 0.92]);
        let mut dial_mesh = eo_landmarks::MeshArrays::new("ferry-building:dial");
        dial_mesh.quad([0.0, 75.0, 0.0], [1.0, 75.0, 0.0], [1.0, 76.0, 0.0], [0.0, 76.0, 0.0], [0.92, 0.90, 0.86]);
        let mat = eo_landmarks::data::Material {
            roughness: 0.84,
            metalness: 0.0,
            env_class: "facade-masonry".into(),
            surface: None,
            draw: None,
            wire: false,
            surface_options: None,
        };
        let mut set = LandmarkSet::default();
        set.structures = vec![
            eo_landmarks::set::Structure { name: "ferry-building:stone".into(), cast: true, footway: false, kit: Some("limestone-ashlar*3.3~0.16".into()), material: mat.clone(), mesh: stone_mesh.freeze() },
            eo_landmarks::set::Structure { name: "ferry-building:dial".into(), cast: true, footway: false, kit: None, material: mat, mesh: dial_mesh.freeze() },
        ];
        let mut scene = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
        let mut materials = MaterialTable::new();
        append(&mut scene, &set, &mut materials, 0);
        eo_landmarks::features::set_ferry_architecture(_prev);

        let st_idx = materials.by_name("structure:ferry-building:stone:flood").expect("stone:flood material") as usize;
        let dl_idx = materials.by_name("structure:ferry-building:dial").expect("dial material") as usize;
        assert_ne!(materials.gpu[st_idx].flags & F_LM_FLOOD, 0, "stone:flood must set F_LM_FLOOD");
        assert_eq!(materials.gpu[st_idx].base[0] as u32, base_proj as u32);
        assert_eq!(materials.gpu[st_idx].base[2] as u32, body_n);
        assert_ne!(materials.gpu[dl_idx].flags & F_LM_FLOOD, 0, "dial must set F_LM_FLOOD under --ferry-architecture");
        assert!(materials.gpu[dl_idx].thin_absorption < -500.0, "dial must suppress legacy white glow ceiling");
        assert_eq!(materials.gpu[dl_idx].base[0] as u32, base_proj as u32 + body_n);
        assert_eq!(materials.gpu[dl_idx].base[2] as u32, dial_n);
    }
}
