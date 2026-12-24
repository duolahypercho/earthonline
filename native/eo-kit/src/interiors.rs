//! Pure Tier A 3D interior room-slot planner (`--hybrid-rooms`).
//!
//! From one planned kit building (`Plan`, `Frame`, `Classified`), selects
//! street-level and lower-storey openings that already have real 3D punched
//! wall cutouts in `elevation.rs`, computes containment-verified interior room
//! boxes inside the footprint polygon (`Frame::signed_distance` inset by
//! `wall_thickness + WALL_INSET_MARGIN_M`), rejects inter-room overlaps on the
//! same storey via 2D SAT, and emits deterministic `PlannedRoom` +
//! `TierAOpeningRect` records.
//!
//! Nothing here touches GPU code or alters `elevation.rs` wall geometry.
//! Projecting `"oriel"` solid bay prisms and narrow/shallow slots
//! (`d_safe < MIN_SAFE_DEPTH_M`) are cleanly excluded and fall back to Tier B.

use crate::classify::Classified;
use crate::elevation::{OpeningRecord, Plan};
use crate::frame::{Edge, Frame};
use crate::js::JExt;
use std::collections::BTreeMap;

/// Maximum storey index eligible for Tier A real 3D rooms (`0` = ground, `1` = second storey).
pub const MAX_TIER_A_STOREY: usize = 1;
/// Minimum opening dimensions for punched residential/office windows (metres).
pub const MIN_PUNCHED_W_M: f64 = 0.75;
pub const MIN_PUNCHED_H_M: f64 = 1.00;
/// Minimum interior room depth required behind the exterior wall (metres).
/// Shallower or acute-corner slots fall back to Tier B parallax interiors.
pub const MIN_SAFE_DEPTH_M: f64 = 1.60;
/// Safety clearance kept inside all non-front exterior walls in addition to `wall_thickness` (metres).
pub const WALL_INSET_MARGIN_M: f64 = 0.15;

/// 8 Tier A furniture kit archetypes (`0..8`, matching `public/assets/interiors/kits/*.glb`).
pub const ARCHETYPE_CAFE_DINING: u8 = 0;
pub const ARCHETYPE_RETAIL_BOUTIQUE: u8 = 1;
pub const ARCHETYPE_BAR_LOUNGE: u8 = 2;
pub const ARCHETYPE_TOWER_LOBBY: u8 = 3;
pub const ARCHETYPE_VICTORIAN_PARLOR: u8 = 4;
pub const ARCHETYPE_SF_APARTMENT: u8 = 5;
pub const ARCHETYPE_FIDI_OFFICE: u8 = 6;
pub const ARCHETYPE_MARKET_DELI: u8 = 7;
pub const ARCHETYPE_COUNT: usize = 8;

/// Room classification tags stored in `PlannedRoom::kind`.
pub const KIND_RESIDENTIAL: u8 = 0;
pub const KIND_SHOP: u8 = 1;
pub const KIND_OFFICE: u8 = 2;
pub const KIND_LOBBY: u8 = 3;

/// Canonical kit name for `archetype ∈ 0..8`.
pub fn archetype_name(archetype: u8) -> &'static str {
    match archetype {
        ARCHETYPE_CAFE_DINING => "cafe_dining",
        ARCHETYPE_RETAIL_BOUTIQUE => "retail_boutique",
        ARCHETYPE_BAR_LOUNGE => "bar_lounge",
        ARCHETYPE_TOWER_LOBBY => "tower_lobby",
        ARCHETYPE_VICTORIAN_PARLOR => "victorian_parlor",
        ARCHETYPE_SF_APARTMENT => "sf_apartment",
        ARCHETYPE_FIDI_OFFICE => "fidi_office",
        ARCHETYPE_MARKET_DELI => "market_deli",
        _ => "sf_apartment",
    }
}

/// Deterministic Tier B room index (`0..24`) matching `archetype` (exact `#60` table)
/// so the 44–56 m Tier A ↔ Tier B crossfade preserves theme, layout, and lighting.
pub fn tier_b_room_for_archetype(archetype: u8, seed: u32) -> u8 {
    let h = hash_u32(seed ^ 0x51a7_3c19);
    match archetype {
        ARCHETYPE_FIDI_OFFICE => (h % 8) as u8,                  // 0..8 FiDi offices -> kit 6
        ARCHETYPE_VICTORIAN_PARLOR => 8 + (h % 4) as u8,         // 8..12 Victorian/Edwardian parlors -> kit 4
        ARCHETYPE_SF_APARTMENT => 12 + (h % 4) as u8,            // 12..16 SF apartments -> kit 5
        ARCHETYPE_TOWER_LOBBY => 16 + (h % 2) as u8,             // 16..18 grand tower lobbies -> kit 3
        ARCHETYPE_CAFE_DINING => 18,                             // 18 artisan cafe -> kit 0
        ARCHETYPE_RETAIL_BOUTIQUE => if h % 2 == 0 { 19 } else { 22 }, // 19 boutique / 22 bookshop -> kit 1
        ARCHETYPE_BAR_LOUNGE => if h % 2 == 0 { 20 } else { 23 }, // 20 neighborhood bar / 23 wine bar -> kit 2
        ARCHETYPE_MARKET_DELI => 21,                             // 21 bakery / deli -> kit 7
        _ => 12 + (h % 4) as u8,
    }
}

/// Inverse of `#60`'s room-theme table: Tier B room index (`0..24`) -> Tier A kit archetype (`0..8`).
pub fn archetype_for_tier_b_room(room: u8) -> u8 {
    match room {
        0..=7 => ARCHETYPE_FIDI_OFFICE,
        8..=11 => ARCHETYPE_VICTORIAN_PARLOR,
        12..=15 => ARCHETYPE_SF_APARTMENT,
        16..=17 => ARCHETYPE_TOWER_LOBBY,
        18 => ARCHETYPE_CAFE_DINING,
        19 | 22 => ARCHETYPE_RETAIL_BOUTIQUE,
        20 | 23 => ARCHETYPE_BAR_LOUNGE,
        21 => ARCHETYPE_MARKET_DELI,
        _ => ARCHETYPE_SF_APARTMENT,
    }
}

/// Exact `rooms.wgsl::rm_h` hash so Tier A `tier_b_room` & `flip_x` match Tier B `rm_hybrid_room` 1-to-1.
fn wgsl_fract(x: f32) -> f32 {
    x - x.floor()
}

fn wgsl_rm_h(seed: f32, salt: f32) -> f32 {
    wgsl_fract((seed * 91.3458 + salt * 17.1373).sin() * 43758.5453)
}

/// Computes the exact `rm_kit_pane` window corner seed (`rooms.wgsl:1997-1999`) for a glass
/// opening at `(s1, y0, glass_w)` on `edge` (since `rooms.rs` tangent `(-nz, nx) == -edge.u`,
/// `local.x == 0` sits at `s1`).
fn wgsl_window_seed(edge: &Edge, u: [f64; 2], n: [f64; 2], s1: f64, y0: f64, glass_w: f64) -> f32 {
    let cx = (edge.basis.origin[0] + u[0] * s1 + n[0] * glass_w) as f32;
    let cy = y0 as f32;
    let cz = (edge.basis.origin[1] + u[1] * s1 + n[1] * glass_w) as f32;
    let qx = (cx * 2.0 + 0.5).floor();
    let qy = (cy * 2.0 + 0.5).floor();
    let qz = (cz * 2.0 + 0.5).floor();
    wgsl_fract((wgsl_fract(qx * 0.1031 + qy * 0.11369 + qz * 0.13787) * 311.7).sin() * 43758.5453)
}

/// Exact opening rectangle on a main wall edge whose glass quads belong to a
/// Tier A room. Used by `eo-render/src/kit.rs` during `RUNG_NEAR` cooking to
/// split Tier A glass into `tier_a_glass_obj` (`ObjectKind::Kit | BLEND_BIT`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierAOpeningRect {
    /// Edge index in `Frame::edges`.
    pub edge: usize,
    /// Edge basis origin `[x, z]`, unit tangent `u = [ux, uz]`, unit outward normal `n = [nx, nz]`.
    pub origin: [f64; 2],
    pub u: [f64; 2],
    pub n: [f64; 2],
    /// Span along the edge `[s0, s1]` (metres).
    pub s0: f64,
    pub s1: f64,
    /// World vertical span `[y0, y1]` (metres, already lifted by `plan.base_y`).
    pub y0: f64,
    pub y1: f64,
    /// Accepted signed normal offset `w ∈ [w_min, w_max]` relative to the wall face `w = 0`.
    /// Negative values are recessed into the wall; outward `"oriel"` glass (`w > 0.02`) is excluded.
    pub w_min: f64,
    pub w_max: f64,
    /// Index into `BuildingInteriorPlan::rooms` that owns this opening.
    pub room_index: u16,
    /// Matched Tier B room index (`0..24`) for seamless 44–56 m crossfade.
    pub tier_b_room: u8,
    /// Storefront / retail / lobby flag.
    pub is_shop: bool,
}

impl TierAOpeningRect {
    /// Whether a glass triangle centroid `pos` with face normal `normal` belongs to this Tier A opening.
    /// Rejects horizontal faces, outward projecting bay glass (`w > w_max`), and perpendicular walls.
    pub fn contains_point(&self, pos: [f64; 3], normal: [f32; 3]) -> bool {
        if normal[1].abs() > 0.45 {
            return false;
        }
        let nlen = (normal[0] as f64).hypot(normal[2] as f64);
        if nlen < 1e-5 {
            return false;
        }
        // Glass boxes emit both front (+n) and back (-n) quads; accept either facing along ±self.n.
        let align = ((normal[0] as f64 / nlen) * self.n[0] + (normal[2] as f64 / nlen) * self.n[1]).abs();
        if align < 0.92 {
            return false;
        }
        let dx = pos[0] - self.origin[0];
        let dz = pos[2] - self.origin[1];
        let s = dx * self.u[0] + dz * self.u[1];
        let w = dx * self.n[0] + dz * self.n[1];
        const PAD_SY: f64 = 0.04;
        s >= self.s0 - PAD_SY
            && s <= self.s1 + PAD_SY
            && pos[1] >= self.y0 - PAD_SY
            && pos[1] <= self.y1 + PAD_SY
            && w >= self.w_min
            && w <= self.w_max
    }

    /// True when a matched glass triangle faces outward along `+self.n` (false for the inward back-face).
    pub fn is_outward(&self, normal: [f32; 3]) -> bool {
        normal[0] as f64 * self.n[0] + normal[2] as f64 * self.n[1] > 0.0
    }
}

/// One qualified, containment-verified Tier A 3D interior room.
///
/// Right-handed glTF Y-up room frame:
/// - `origin`: world `[x, y, z]` at bottom-center of the room's front plane
///   (`y = floor_y`, placed flush on the interior wall face at `w = -wall_thickness`).
/// - `right`: unit `+X` along the facade (`+edge.u`, viewer-right when looking in).
/// - `up`: `[0.0, 1.0, 0.0]` (`+Y`).
/// - `into`: unit inward room depth axis (`-edge.n`, i.e., glTF `-Z`).
///   Outward facade normal is `-into = +edge.n` (`+Z`).
/// - Room box spans `lx ∈ [-rw/2, +rw/2]`, `ly ∈ [0, rh]`, depth `d ∈ [0, d_safe]`
///   (glTF `z = -d ∈ [-d_safe, 0]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedRoom {
    pub origin: [f32; 3],
    pub right: [f32; 3],
    pub into: [f32; 3],
    pub up: [f32; 3],
    pub rw: f32,
    pub rh: f32,
    pub d_safe: f32,
    pub archetype: u8,
    pub tier_b_room: u8,
    pub seed: u32,
    pub flip_x: bool,
    pub kelvin: f32,
    pub wall_rgb: [f32; 3],
    pub floor_rgb: [f32; 3],
    pub storey: u8,
    pub kind: u8,
}

/// Complete Tier A room-slot plan for one kit building.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BuildingInteriorPlan {
    pub rooms: Vec<PlannedRoom>,
    pub openings: Vec<TierAOpeningRect>,
}

/// Plan Tier A 3D interior rooms for a fully planned kit building.
pub fn plan_building_rooms(planned: &crate::pipeline::Planned) -> BuildingInteriorPlan {
    plan_rooms(&planned.plan, &planned.frame, &planned.classified)
}

/// Plan Tier A 3D interior rooms directly from `(Plan, Frame, Classified)`.
pub fn plan_rooms(plan: &Plan, frame: &Frame, classified: &Classified) -> BuildingInteriorPlan {
    let mut out = BuildingInteriorPlan::default();
    if plan.storeys.is_empty() || frame.polygon.len() < 3 || frame.edges.is_empty() {
        return out;
    }
    let base_y = if plan.base_y.is_finite() { plan.base_y } else { 0.0 };
    let wt = if plan.envelope.wall_thickness.is_finite() && plan.envelope.wall_thickness > 0.05 {
        plan.envelope.wall_thickness
    } else {
        0.30
    };
    let margin = wt + WALL_INSET_MARGIN_M;

    // Collect projecting solid bay prisms ("oriel" / "bay") so we never place a Tier A room behind one.
    let oriels = collect_oriel_spans(plan);

    // Track which (edge, opening_id) pairs are already claimed by a unified shop/lobby room.
    let mut claimed_openings: Vec<(usize, String)> = Vec::new();
    let mut candidates: Vec<Candidate> = Vec::new();

    // 1. Ground-floor unified shop tenancies from `plan.extra["shopBays"]`.
    collect_shop_tenancy_candidates(plan, frame, classified, base_y, &oriels, &mut claimed_openings, &mut candidates);

    // 2. Remaining ground-floor storefront / tower-lobby openings and lower punched residential/office openings.
    collect_edge_opening_candidates(plan, frame, classified, base_y, &oriels, &mut claimed_openings, &mut candidates);

    // Deterministic priority: street-facing edges first, shops/lobbies before punched residential,
    // ground storey before upper storey, then edge index & s0.
    candidates.sort_by(|a, b| {
        edge_priority(frame, a.edge)
            .cmp(&edge_priority(frame, b.edge))
            .then_with(|| a.storey.cmp(&b.storey))
            .then_with(|| kind_priority(a.kind).cmp(&kind_priority(b.kind)))
            .then_with(|| a.edge.cmp(&b.edge))
            .then_with(|| a.s0.total_cmp(&b.s0))
    });

    let mut placed_boxes: Vec<PlacedObb> = Vec::new();
    for (ci, cand) in candidates.into_iter().enumerate() {
        let Some(edge) = frame.edges.iter().find(|e| e.index == cand.edge) else {
            continue;
        };
        if edge.party {
            continue;
        }
        let front_w = wt.max(cand.front_inset);
        let Some((room_s0, room_s1, d_safe, obb)) = fit_room_in_footprint(frame, edge, &cand, front_w, margin, &placed_boxes) else {
            continue;
        };
        let rw = (room_s1 - room_s0) as f32;
        let rh = (cand.ceil_y - cand.floor_y).clamp(2.1, 5.4) as f32;
        let (u, n) = unit_edge_axes(edge);
        let s_mid = 0.5 * (room_s0 + room_s1);
        let front_x = edge.basis.origin[0] + u[0] * s_mid - n[0] * front_w;
        let front_z = edge.basis.origin[1] + u[1] * s_mid - n[1] * front_w;

        let seed = hash_u32(
            plan.seed_hash
                ^ ((cand.edge as u32).wrapping_mul(0x9e37_79b9))
                ^ ((cand.storey as u32).wrapping_mul(0x85eb_ca6b))
                ^ (((s_mid * 10.0).round() as i32 as u32).wrapping_mul(0xc2b2_ae35))
                ^ (ci as u32).wrapping_mul(0x27d4_eb2f),
        );
        // Align Tier B room index & horizontal flip with `rooms.wgsl::rm_kit_pane` on the primary
        // opening so the 44–56 m Tier A <-> Tier B crossfade matches theme and orientation cleanly.
        let primary = &cand.opening_rects[0];
        let w_seed = wgsl_window_seed(edge, u, n, primary.s1, primary.y0, -0.18);
        let flip_x = wgsl_rm_h(w_seed, 56.0) > 0.5;
        let (archetype, tier_b_room) = if cand.kind == KIND_SHOP && cand.explicit_shop_trade {
            // Respect explicit shop trade classification (cafe / bar / deli / boutique)
            (cand.archetype, tier_b_room_for_archetype(cand.archetype, seed))
        } else {
            let r52 = wgsl_rm_h(w_seed, 52.0);
            let tb = match cand.kind {
                KIND_LOBBY => 16 + ((r52 * 2.0).floor() as u8).min(1),
                KIND_SHOP => 18 + ((r52 * 6.0).floor() as u8).min(5),
                KIND_OFFICE => ((r52 * 8.0).floor() as u8).min(7),
                _ => {
                    // Residential: keep historic Victorians/Edwardians in 8..12 & modern flats in 12..16
                    // if classified explicitly, otherwise follow full 8..16 hash.
                    let sub = ((r52 * 4.0).floor() as u8).min(3);
                    if cand.archetype == ARCHETYPE_VICTORIAN_PARLOR {
                        8 + sub
                    } else {
                        12 + sub
                    }
                }
            };
            let arch = if cand.kind == KIND_RESIDENTIAL { cand.archetype } else { archetype_for_tier_b_room(tb) };
            (arch, tb)
        };
        let (kelvin, wall_rgb, floor_rgb) = palette_for_room(archetype, cand.kind, seed);

        let room_index = out.rooms.len();
        if room_index > u16::MAX as usize {
            break;
        }
        out.rooms.push(PlannedRoom {
            origin: [front_x as f32, cand.floor_y as f32, front_z as f32],
            right: [u[0] as f32, 0.0, u[1] as f32],
            into: [-n[0] as f32, 0.0, -n[1] as f32],
            up: [0.0, 1.0, 0.0],
            rw,
            rh,
            d_safe: d_safe as f32,
            archetype,
            tier_b_room,
            seed,
            flip_x,
            kelvin,
            wall_rgb,
            floor_rgb,
            storey: cand.storey,
            kind: cand.kind,
        });
        for rect in &cand.opening_rects {
            out.openings.push(TierAOpeningRect {
                edge: cand.edge,
                origin: edge.basis.origin,
                u,
                n,
                s0: rect.s0,
                s1: rect.s1,
                y0: rect.y0,
                y1: rect.y1,
                w_min: rect.w_min,
                w_max: 0.015,
                room_index: room_index as u16,
                tier_b_room,
                is_shop: cand.kind == KIND_SHOP || cand.kind == KIND_LOBBY,
            });
        }
        placed_boxes.push(obb);
    }

    out
}

// ---------------------------------------------------------------------------
// Candidate collection (unified shop tenancies + lower punched openings)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct OpeningSpan {
    s0: f64,
    s1: f64,
    y0: f64,
    y1: f64,
    w_min: f64,
}

#[derive(Clone, Debug)]
struct Candidate {
    edge: usize,
    storey: u8,
    kind: u8,
    archetype: u8,
    explicit_shop_trade: bool,
    s0: f64,
    s1: f64,
    floor_y: f64,
    ceil_y: f64,
    target_depth: f64,
    min_depth: f64,
    front_inset: f64,
    pad_target: f64,
    opening_rects: Vec<OpeningSpan>,
}

#[derive(Clone, Copy, Debug)]
struct OrielSpan {
    edge: usize,
    s0: f64,
    s1: f64,
    y0: f64,
    y1: f64,
}

fn collect_oriel_spans(plan: &Plan) -> Vec<OrielSpan> {
    let mut out = Vec::new();
    for p in &plan.parts {
        let is_oriel = p.kind == "oriel"
            || p.kind == "bay"
            || p.meta.s("face") == Some("bay-front")
            || p.meta.s("part").is_some_and(|s| s.contains("oriel") || s.contains("bay"));
        if !is_oriel {
            continue;
        }
        let edge = p.edge.or_else(|| p.meta.f("edge").map(|v| v as usize));
        let Some(edge) = edge else { continue };
        let (s0, s1) = if p.s1 > p.s0 {
            (p.s0, p.s1)
        } else if let crate::elevation::Shape::Prism(pts) = &p.shape {
            // Project prism vertices onto the part's edge later if needed; skip if zero span.
            let _ = pts;
            continue;
        } else {
            continue;
        };
        out.push(OrielSpan { edge, s0, s1, y0: p.y0, y1: p.y1 });
    }
    // Also check oriel prisms by projecting their world polygon onto their edge basis.
    for p in &plan.parts {
        if p.kind != "oriel" {
            continue;
        }
        let edge_idx = p.edge.or_else(|| p.meta.f("edge").map(|v| v as usize));
        let (Some(edge_idx), crate::elevation::Shape::Prism(pts)) = (edge_idx, &p.shape) else {
            continue;
        };
        if pts.is_empty() {
            continue;
        }
        let (mut min_s, mut max_s) = (f64::INFINITY, f64::NEG_INFINITY);
        // Find matching edge basis from any part on that edge or skip if unavailable.
        let basis = plan.parts.iter().find(|q| q.edge == Some(edge_idx) && q.is_box()).map(|q| q.basis);
        let Some(b) = basis else { continue };
        for pt in pts {
            let s = (pt.x - b.origin[0]) * b.u[0] + (pt.z - b.origin[1]) * b.u[1];
            min_s = min_s.min(s);
            max_s = max_s.max(s);
        }
        if max_s > min_s {
            out.push(OrielSpan { edge: edge_idx, s0: min_s, s1: max_s, y0: p.y0, y1: p.y1 });
        }
    }
    out
}

fn overlaps_oriel(oriels: &[OrielSpan], edge: usize, s0: f64, s1: f64, y0: f64, y1: f64) -> bool {
    oriels.iter().any(|o| {
        o.edge == edge
            && s0 < o.s1 - 0.05
            && s1 > o.s0 + 0.05
            && y0 < o.y1 - 0.05
            && y1 > o.y0 + 0.05
    })
}

fn collect_shop_tenancy_candidates(
    plan: &Plan,
    frame: &Frame,
    classified: &Classified,
    base_y: f64,
    oriels: &[OrielSpan],
    claimed: &mut Vec<(usize, String)>,
    out: &mut Vec<Candidate>,
) {
    let Some(bays) = plan.extra.get("shopBays").and_then(|v| v.as_array()) else {
        return;
    };
    let ground = &plan.storeys[0];
    let ground_y0 = base_y + ground.y0;
    let ground_y1 = base_y + ground.y1;

    struct BayInfo {
        opening_id: String,
        s0: f64,
        s1: f64,
        y0: f64,
        y1: f64,
        floor_y: f64,
        glass_w: f64,
        shop_type: String,
        text: String,
    }

    // Group shopBays by (edge, tenancy) so every bay of a shop forms ONE continuous 3D room.
    let mut by_tenancy: BTreeMap<(usize, u32), Vec<BayInfo>> = BTreeMap::new();
    for bay in bays {
        let (Some(edge_f), Some(s0), Some(s1), Some(y0), Some(y1)) = (bay.f("edge"), bay.f("s0"), bay.f("s1"), bay.f("y0"), bay.f("y1")) else {
            continue;
        };
        if s1 - s0 < 0.35 || y1 - y0 < 0.45 {
            continue;
        }
        let edge = edge_f.round().max(0.0) as usize;
        if overlaps_oriel(oriels, edge, s0, s1, y0, y1) {
            continue;
        }
        let tenancy = bay.f("tenancy").unwrap_or(0.0).round().max(0.0) as u32;
        let floor_y = bay.f("floorY").unwrap_or(ground_y0);
        let glass_w = bay.f("glassW").unwrap_or(-0.18);
        let opening_id = bay.s("openingId").unwrap_or("").to_string();
        let shop_type = bay.s("shopType").unwrap_or("").to_string();
        let text = bay.s("text").unwrap_or("").to_string();
        by_tenancy.entry((edge, tenancy)).or_default().push(BayInfo {
            opening_id,
            s0,
            s1,
            y0,
            y1,
            floor_y,
            glass_w,
            shop_type,
            text,
        });
    }

    for ((edge_idx, _tenancy), list) in by_tenancy {
        let Some(edge) = frame.edges.iter().find(|e| e.index == edge_idx) else {
            continue;
        };
        if edge.party || list.is_empty() {
            continue;
        }
        let mut s0 = f64::INFINITY;
        let mut s1 = f64::NEG_INFINITY;
        let mut floor_y = list[0].floor_y;
        let mut max_head = f64::NEG_INFINITY;
        let mut max_recess = 0.25f64;
        let mut rects = Vec::new();
        for b in &list {
            s0 = s0.min(b.s0);
            s1 = s1.max(b.s1);
            floor_y = floor_y.min(b.floor_y);
            max_head = max_head.max(b.y1);
            max_recess = max_recess.max((-b.glass_w).max(0.25));
            rects.push(OpeningSpan {
                s0: b.s0,
                s1: b.s1,
                y0: b.y0,
                y1: b.y1,
                w_min: (b.glass_w - 0.16).min(-0.45),
            });
            if !b.opening_id.is_empty() {
                claimed.push((edge_idx, b.opening_id.clone()));
            }
        }

        // Also pull in any adjacent glazed entrance opening on storey 0 of this edge so the
        // shop's glazed door and display windows share ONE unified interior room.
        if let Some(er) = plan.edges.iter().find(|e| e.index == edge_idx) {
            for op in &er.openings {
                if op.storey != 0 || op.type_ != "entrance" {
                    continue;
                }
                if claimed.iter().any(|(e, id)| *e == edge_idx && id == &op.id) {
                    continue;
                }
                if op.s1 >= s0 - 1.35 && op.s0 <= s1 + 1.35 && entrance_is_glazed(plan, edge_idx, op) {
                    let rec = entrance_recess(plan, edge_idx, op);
                    s0 = s0.min(op.s0);
                    s1 = s1.max(op.s1);
                    max_head = max_head.max(op.y1);
                    max_recess = max_recess.max(rec);
                    rects.push(OpeningSpan {
                        s0: op.s0,
                        s1: op.s1,
                        y0: op.y0,
                        y1: op.y1,
                        w_min: -(rec + 0.20).max(0.95),
                    });
                    claimed.push((edge_idx, op.id.clone()));
                }
            }
        }

        let ceil_y = (ground_y1 - 0.16).max(max_head + 0.08).min(ground_y1 + 0.02);
        let (archetype, explicit_shop_trade) = classify_shop_archetype(&list[0].shop_type, &list[0].text, classified);
        let is_lobby = archetype == ARCHETYPE_TOWER_LOBBY;
        let target_depth = if is_lobby { 5.8 } else { 4.8 };
        let min_depth = MIN_SAFE_DEPTH_M.max(max_recess + 1.10);
        out.push(Candidate {
            edge: edge_idx,
            storey: 0,
            kind: if is_lobby { KIND_LOBBY } else { KIND_SHOP },
            archetype,
            explicit_shop_trade,
            s0,
            s1,
            floor_y,
            ceil_y,
            target_depth,
            min_depth,
            front_inset: 0.0,
            pad_target: 0.35,
            opening_rects: rects,
        });
    }
}

fn collect_edge_opening_candidates(
    plan: &Plan,
    frame: &Frame,
    classified: &Classified,
    base_y: f64,
    oriels: &[OrielSpan],
    claimed: &mut Vec<(usize, String)>,
    out: &mut Vec<Candidate>,
) {
    let is_tower = matches!(classified.archetype, "downtown-tower" | "civic-concrete") || classified.height >= 18.0;
    let is_office_bldg = matches!(classified.archetype, "downtown-tower" | "civic-concrete" | "soma-warehouse" | "industrial-shed")
        || classified.tag.eq_ignore_ascii_case("office")
        || classified.tag.eq_ignore_ascii_case("commercial");

    for er in &plan.edges {
        if er.party {
            continue;
        }
        let Some(edge) = frame.edges.iter().find(|e| e.index == er.index) else {
            continue;
        };
        if edge.party {
            continue;
        }

        for storey_idx in 0..=MAX_TIER_A_STOREY {
            let Some(storey) = plan.storeys.get(storey_idx) else {
                continue;
            };
            let sy0 = base_y + storey.y0;
            let sy1 = base_y + storey.y1;

            // Gather unclaimed eligible openings on (edge, storey).
            let mut eligible: Vec<&OpeningRecord> = er
                .openings
                .iter()
                .filter(|op| {
                    if op.storey != storey_idx {
                        return false;
                    }
                    if claimed.iter().any(|(e, id)| *e == er.index && id == &op.id) {
                        return false;
                    }
                    if overlaps_oriel(oriels, er.index, op.s0, op.s1, op.y0, op.y1) {
                        return false;
                    }
                    let w = op.s1 - op.s0;
                    let h = op.y1 - op.y0;
                    match op.type_.as_str() {
                        "storefront" => storey_idx == 0 && w >= 0.75 && h >= 1.2,
                        "entrance" => storey_idx == 0 && w >= 0.85 && h >= 1.8 && entrance_is_glazed(plan, er.index, op),
                        "punched" => w >= MIN_PUNCHED_W_M && h >= MIN_PUNCHED_H_M,
                        "ribbon" => storey_idx == 0 && is_tower && w >= 1.2 && h >= 1.8,
                        _ => false,
                    }
                })
                .collect();
            eligible.sort_by(|a, b| a.s0.total_cmp(&b.s0));

            // Group contiguous ground-floor storefronts/lobbies (gap <= 1.25 m) or closely paired
            // residential windows (gap <= 0.65 m) into cohesive rooms.
            let mut i = 0usize;
            while i < eligible.len() {
                let first = eligible[i];
                let is_ground_frontage = storey_idx == 0
                    && (first.type_ == "storefront"
                        || first.type_ == "entrance"
                        || (is_tower && (first.type_ == "ribbon" || (first.y1 - first.y0) >= 2.2)));
                let merge_gap = if is_ground_frontage { 1.25 } else { 0.65 };
                let max_group_span = if is_ground_frontage { 11.5 } else { 4.4 };

                let mut group = vec![first];
                let g_s0 = first.s0;
                let mut g_s1 = first.s1;
                let mut j = i + 1;
                while j < eligible.len() {
                    let next = eligible[j];
                    let same_tier = if is_ground_frontage {
                        next.type_ == "storefront" || next.type_ == "entrance" || (is_tower && next.type_ == "ribbon")
                    } else {
                        next.type_ == "punched"
                    };
                    if same_tier && next.s0 - g_s1 <= merge_gap && next.s1 - g_s0 <= max_group_span {
                        g_s1 = g_s1.max(next.s1);
                        group.push(next);
                        j += 1;
                    } else {
                        break;
                    }
                }
                i = j;

                // Note: skip standalone non-retail residential ground entrances unless paired with windows;
                // a solo doorway is usually a tight stairwell vestibule rather than a furnished room.
                if group.len() == 1 && group[0].type_ == "entrance" && !is_tower && !classified.has_retail_ground {
                    continue;
                }

                let mut max_head = f64::NEG_INFINITY;
                let mut min_sill = f64::INFINITY;
                let mut max_recess = 0.24f64;
                let mut rects = Vec::with_capacity(group.len());
                for op in &group {
                    max_head = max_head.max(op.y1);
                    min_sill = min_sill.min(op.y0);
                    let w_min = if op.type_ == "entrance" {
                        let rec = entrance_recess(plan, er.index, op);
                        max_recess = max_recess.max(rec);
                        -(rec + 0.20).max(0.95)
                    } else {
                        -(plan.envelope.wall_thickness.max(0.30) + 0.15)
                    };
                    rects.push(OpeningSpan {
                        s0: op.s0,
                        s1: op.s1,
                        y0: op.y0,
                        y1: op.y1,
                        w_min,
                    });
                    claimed.push((er.index, op.id.clone()));
                }

                // Tall flats have a lobby behind their door, and homes behind the plain windows beside it.
                let lobby = is_office_bldg || group.iter().any(|op| op.type_ != "punched");
                let (kind, archetype, explicit_shop_trade, target_depth, pad_target) = if storey_idx == 0 && is_tower && !classified.has_retail_ground && lobby {
                    (KIND_LOBBY, ARCHETYPE_TOWER_LOBBY, false, 5.8, 0.55)
                } else if storey_idx == 0 && (first.type_ == "storefront" || classified.has_retail_ground) {
                    let (a, exp) = classify_shop_archetype(&classified.trade_tag, &classified.record_name, classified);
                    let k = if a == ARCHETYPE_TOWER_LOBBY { KIND_LOBBY } else { KIND_SHOP };
                    (k, a, exp, if k == KIND_LOBBY { 5.8 } else { 4.6 }, 0.35)
                } else if is_office_bldg {
                    (KIND_OFFICE, ARCHETYPE_FIDI_OFFICE, false, 4.4, 0.50)
                } else {
                    let a = classify_residential_archetype(classified);
                    (KIND_RESIDENTIAL, a, false, 3.6, 0.55)
                };

                let floor_y = sy0.min(min_sill - 0.02);
                let ceil_y = (sy1 - 0.16).max(max_head + 0.08).min(sy1 + 0.02);
                let all_entrances = group.iter().all(|op| op.type_ == "entrance");
                let front_inset = if all_entrances { max_recess + 0.04 } else { 0.0 };
                let min_depth = MIN_SAFE_DEPTH_M.max(if all_entrances { 1.6 } else { max_recess + 1.10 });
                out.push(Candidate {
                    edge: er.index,
                    storey: storey_idx as u8,
                    kind,
                    archetype,
                    explicit_shop_trade,
                    s0: g_s0,
                    s1: g_s1,
                    floor_y,
                    ceil_y,
                    target_depth,
                    min_depth,
                    front_inset,
                    pad_target,
                    opening_rects: rects,
                });
            }
        }
    }
}

fn entrance_is_glazed(plan: &Plan, edge_idx: usize, op: &OpeningRecord) -> bool {
    plan.parts.iter().any(|p| {
        p.edge == Some(edge_idx)
            && p.storey == Some(op.storey as i64)
            && (p.kind == "transom-glass"
                || (p.kind == "door-leaf"
                    && (p.slot == "doorGlass" || p.slot.starts_with("shopGlass") || p.meta.b("glazed") == Some(true))))
            && p.s1 > op.s0 - 0.05
            && p.s0 < op.s1 + 0.05
    })
}

fn entrance_recess(plan: &Plan, edge_idx: usize, op: &OpeningRecord) -> f64 {
    let mut rec = 0.36f64;
    for p in &plan.parts {
        if p.edge == Some(edge_idx)
            && p.storey == Some(op.storey as i64)
            && (p.kind == "door-leaf" || p.kind == "transom-glass")
            && p.s1 > op.s0 - 0.05
            && p.s0 < op.s1 + 0.05
        {
            rec = rec.max(-p.w0);
        }
    }
    rec.clamp(0.20, 1.10)
}

// ---------------------------------------------------------------------------
// Exact Footprint Containment + 2D SAT Overlap Rejection
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct PlacedObb {
    storey: u8,
    corners: [[f64; 2]; 4],
    axes: [[f64; 2]; 2],
}

impl PlacedObb {
    fn from_room(edge_origin: [f64; 2], u: [f64; 2], n: [f64; 2], s0: f64, s1: f64, w_front: f64, depth: f64, storey: u8) -> Self {
        // Inflate slightly for interior partition wall thickness (6 cm per side).
        const SEP: f64 = 0.06;
        let a0 = s0 - SEP;
        let a1 = s1 + SEP;
        let d0 = w_front + SEP * 0.5;
        let d1 = w_front - depth - SEP;
        let pt = |s: f64, w: f64| [edge_origin[0] + u[0] * s + n[0] * w, edge_origin[1] + u[1] * s + n[1] * w];
        Self {
            storey,
            corners: [pt(a0, d0), pt(a1, d0), pt(a1, d1), pt(a0, d1)],
            axes: [u, n],
        }
    }

    fn overlaps(&self, other: &Self) -> bool {
        if self.storey != other.storey {
            return false;
        }
        for axis in [self.axes[0], self.axes[1], other.axes[0], other.axes[1]] {
            let (mut a_min, mut a_max) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut b_min, mut b_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for c in self.corners {
                let p = c[0] * axis[0] + c[1] * axis[1];
                a_min = a_min.min(p);
                a_max = a_max.max(p);
            }
            for c in other.corners {
                let p = c[0] * axis[0] + c[1] * axis[1];
                b_min = b_min.min(p);
                b_max = b_max.max(p);
            }
            if a_max <= b_min + 1e-6 || b_max <= a_min + 1e-6 {
                return false;
            }
        }
        true
    }
}

fn unit_edge_axes(edge: &Edge) -> ([f64; 2], [f64; 2]) {
    let ul = edge.basis.u[0].hypot(edge.basis.u[1]).max(1e-9);
    let u = [edge.basis.u[0] / ul, edge.basis.u[1] / ul];
    let nl = edge.basis.n[0].hypot(edge.basis.n[1]).max(1e-9);
    let n = [edge.basis.n[0] / nl, edge.basis.n[1] / nl];
    (u, n)
}

fn dist_point_to_segment(px: f64, pz: f64, ax: f64, az: f64, bx: f64, bz: f64) -> f64 {
    let dx = bx - ax;
    let dz = bz - az;
    let len2 = dx * dx + dz * dz;
    let t = if len2 > 1e-12 {
        (((px - ax) * dx + (pz - az) * dz) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (px - (ax + dx * t)).hypot(pz - (az + dz * t))
}

/// Checks that world point `(wx, wz)` lies strictly inside `frame.polygon` AND
/// maintains at least `margin` clearance from every non-front exterior wall edge.
/// For points deeper than `margin - wt` from the front edge, also enforces
/// `frame.signed_distance(wx, wz) <= -margin`.
fn point_inside_safe(frame: &Frame, front_edge: &Edge, u_front: [f64; 2], n_front: [f64; 2], wx: f64, wz: f64, depth_from_inner_wall: f64, margin: f64) -> bool {
    let _ = u_front;
    if !frame.contains_point(wx, wz) {
        return false;
    }
    if depth_from_inner_wall >= WALL_INSET_MARGIN_M + 0.02 && frame.signed_distance(wx, wz) > -margin + 1e-4 {
        return false;
    }
    // Check clearance against every non-collinear-front edge of the footprint polygon.
    let poly = &frame.polygon;
    let n_pts = poly.len();
    for i in 0..n_pts {
        let a = poly[i];
        let b = poly[(i + 1) % n_pts];
        // Identify if this polygon segment lies on the front wall plane.
        let da = (a.x - front_edge.start.x) * n_front[0] + (a.z - front_edge.start.z) * n_front[1];
        let db = (b.x - front_edge.start.x) * n_front[0] + (b.z - front_edge.start.z) * n_front[1];
        if da.abs() < 0.06 && db.abs() < 0.06 {
            continue;
        }
        if dist_point_to_segment(wx, wz, a.x, a.z, b.x, b.z) < margin - 1e-4 {
            return false;
        }
    }
    true
}

/// Verifies the entire room box `[s0..s1] × [0..depth]` (behind `w = -wt`) stays strictly
/// inside the footprint with `margin` clearance from all non-front exterior walls.
fn box_contained_in_footprint(frame: &Frame, edge: &Edge, u: [f64; 2], n: [f64; 2], s0: f64, s1: f64, wt: f64, depth: f64, margin: f64) -> bool {
    if s1 - s0 < 0.5 || depth < 0.5 {
        return false;
    }
    let ns = (((s1 - s0) / 0.45).ceil() as usize).clamp(4, 16);
    let nd = ((depth / 0.45).ceil() as usize).clamp(4, 14);
    for id in 0..=nd {
        let d = depth * (id as f64 / nd as f64);
        let w = -wt - d;
        for is in 0..=ns {
            let s = s0 + (s1 - s0) * (is as f64 / ns as f64);
            let wx = edge.basis.origin[0] + u[0] * s + n[0] * w;
            let wz = edge.basis.origin[1] + u[1] * s + n[1] * w;
            if !point_inside_safe(frame, edge, u, n, wx, wz, d, margin) {
                return false;
            }
        }
    }
    true
}

fn fit_room_in_footprint(
    frame: &Frame,
    edge: &Edge,
    cand: &Candidate,
    wt: f64,
    margin: f64,
    placed: &[PlacedObb],
) -> Option<(f64, f64, f64, PlacedObb)> {
    let (u, n) = unit_edge_axes(edge);
    let min_pad_from_corner = margin.min(edge.length * 0.25);

    // Clamp room width along the edge: try comfortable side padding first, shrinking gracefully
    // near corners so windows close to side walls still fit without poking out.
    let desired_s0 = (cand.s0 - cand.pad_target).max(min_pad_from_corner);
    let desired_s1 = (cand.s1 + cand.pad_target).min(edge.length - min_pad_from_corner);
    let tight_s0 = (cand.s0 - 0.06).max(0.05);
    let tight_s1 = (cand.s1 + 0.06).min(edge.length - 0.05);

    let span_options = [
        (desired_s0.min(cand.s0), desired_s1.max(cand.s1)),
        ((cand.s0 - 0.20).max(min_pad_from_corner).min(cand.s0), (cand.s1 + 0.20).min(edge.length - min_pad_from_corner).max(cand.s1)),
        (tight_s0, tight_s1),
    ];

    let mut best: Option<(f64, f64, f64, PlacedObb)> = None;
    for (rs0, rs1) in span_options {
        if rs1 - rs0 < 0.70 {
            continue;
        }
        // Step depth down from target_depth to cand.min_depth in 0.20 m increments.
        let mut d = cand.target_depth;
        while d + 1e-6 >= cand.min_depth {
            let dc = d.max(cand.min_depth);
            if box_contained_in_footprint(frame, edge, u, n, rs0, rs1, wt, dc, margin) {
                let obb = PlacedObb::from_room(edge.basis.origin, u, n, rs0, rs1, -wt, dc, cand.storey);
                if !placed.iter().any(|p| p.overlaps(&obb)) {
                    let score = (rs1 - rs0) * dc;
                    let better = best.map_or(true, |(bs0, bs1, bd, _)| score > (bs1 - bs0) * bd + 0.15);
                    if better {
                        best = Some((rs0, rs1, dc, obb));
                    }
                    break;
                }
            }
            if d <= cand.min_depth + 1e-6 {
                break;
            }
            d = (d - 0.20).max(cand.min_depth);
        }
        // If full padded span already reached >= 75% of target depth, keep it.
        if best.is_some_and(|(_, _, bd, _)| bd >= cand.target_depth * 0.75) {
            break;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Archetype, priority, hashing, and palette helpers
// ---------------------------------------------------------------------------

fn edge_priority(frame: &Frame, edge_idx: usize) -> u8 {
    match frame.edges.iter().find(|e| e.index == edge_idx).map(|e| e.role) {
        Some("front") => 0,
        Some("front-secondary") => 1,
        Some("left") | Some("right") => 2,
        _ => 3,
    }
}

fn kind_priority(kind: u8) -> u8 {
    match kind {
        KIND_SHOP | KIND_LOBBY => 0,
        KIND_OFFICE => 1,
        _ => 2,
    }
}

fn classify_shop_archetype(shop_type: &str, text: &str, classified: &Classified) -> (u8, bool) {
    let hay = format!("{} {} {} {}", shop_type, text, classified.trade_tag, classified.amenity).to_ascii_lowercase();
    if contains_any(&hay, &["cafe", "coffee", "bakery", "restaurant", "diner", "bistro", "pizza", "noodle", "taco", "sushi", "burger", "food", "ice_cream"]) {
        return (ARCHETYPE_CAFE_DINING, true);
    }
    if contains_any(&hay, &["bar", "pub", "tavern", "lounge", "wine", "liquor", "nightclub", "cocktail", "biergarten"]) {
        return (ARCHETYPE_BAR_LOUNGE, true);
    }
    if contains_any(&hay, &["market", "grocery", "deli", "pharmacy", "hardware", "supply", "laundry", "cleaners"]) {
        return (ARCHETYPE_MARKET_DELI, true);
    }
    if contains_any(&hay, &["bank", "lobby", "hotel", "civic", "courthouse", "library"]) {
        return (ARCHETYPE_TOWER_LOBBY, true);
    }
    if contains_any(&hay, &["book", "record", "music", "gallery", "boutique", "cloth", "shoe", "salon", "barber", "flower", "florist", "antique", "furniture", "studio", "optical", "bike", "camera", "tailor", "rug"]) {
        return (ARCHETYPE_RETAIL_BOUTIQUE, true);
    }
    // Deterministic fallback across retail archetypes when tags are generic.
    let a = match hash_u32(classified.seed ^ 0x3b4d_19a5) % 4 {
        0 => ARCHETYPE_CAFE_DINING,
        1 => ARCHETYPE_RETAIL_BOUTIQUE,
        2 => ARCHETYPE_MARKET_DELI,
        _ => ARCHETYPE_BAR_LOUNGE,
    };
    (a, false)
}

fn classify_residential_archetype(classified: &Classified) -> u8 {
    let historic = matches!(classified.archetype, "victorian-row" | "edwardian-flats" | "bay-window-apartment")
        || (classified.year_built > 1850.0 && classified.year_built < 1940.0);
    if historic {
        ARCHETYPE_VICTORIAN_PARLOR
    } else {
        ARCHETYPE_SF_APARTMENT
    }
}

fn contains_any(hay: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| hay.contains(n))
}

fn hash_u32(mut x: u32) -> u32 {
    x = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

fn rand01(seed: u32, salt: u32) -> f32 {
    (hash_u32(seed ^ salt.wrapping_mul(0x9e37_79b9)) >> 8) as f32 / 16_777_216.0
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Linear interior wall & floor albedos + lamp color temperature (Kelvin) tuned per archetype.
fn palette_for_room(archetype: u8, kind: u8, seed: u32) -> (f32, [f32; 3], [f32; 3]) {
    let r1 = rand01(seed, 11);
    let r2 = rand01(seed, 23);
    let r3 = rand01(seed, 37);
    match archetype {
        ARCHETYPE_CAFE_DINING => {
            let wall = if r1 < 0.45 {
                lerp3([0.62, 0.52, 0.39], [0.74, 0.67, 0.56], r2) // warm plaster / cream
            } else if r1 < 0.75 {
                lerp3([0.36, 0.43, 0.33], [0.46, 0.50, 0.42], r2) // sage cafe wall
            } else {
                lerp3([0.48, 0.25, 0.16], [0.58, 0.34, 0.22], r2) // warm brick / terracotta
            };
            let floor = lerp3([0.24, 0.16, 0.10], [0.36, 0.26, 0.17], r3);
            (2600.0 + r3 * 600.0, wall, floor)
        }
        ARCHETYPE_BAR_LOUNGE => {
            let wall = if r1 < 0.5 {
                lerp3([0.16, 0.11, 0.08], [0.24, 0.16, 0.11], r2) // walnut paneling
            } else {
                lerp3([0.12, 0.22, 0.17], [0.28, 0.11, 0.10], r2) // deep green / oxblood
            };
            let floor = lerp3([0.14, 0.10, 0.07], [0.22, 0.16, 0.11], r3);
            (2300.0 + r3 * 550.0, wall, floor)
        }
        ARCHETYPE_TOWER_LOBBY => {
            let wall = if r1 < 0.55 {
                lerp3([0.66, 0.62, 0.56], [0.78, 0.75, 0.69], r2) // travertine / limestone
            } else {
                lerp3([0.34, 0.24, 0.16], [0.48, 0.46, 0.44], r2) // walnut slat / grey marble
            };
            let floor = lerp3([0.42, 0.40, 0.37], [0.24, 0.25, 0.27], r3);
            (3000.0 + r3 * 800.0, wall, floor)
        }
        ARCHETYPE_FIDI_OFFICE => {
            let wall = lerp3([0.66, 0.67, 0.68], [0.76, 0.75, 0.72], r1);
            let floor = lerp3([0.14, 0.15, 0.18], [0.22, 0.21, 0.20], r2);
            (3800.0 + r3 * 1600.0, wall, floor)
        }
        ARCHETYPE_MARKET_DELI => {
            let wall = lerp3([0.74, 0.74, 0.71], [0.64, 0.70, 0.66], r1);
            let floor = lerp3([0.34, 0.33, 0.31], [0.46, 0.44, 0.40], r2);
            (4400.0 + r3 * 1200.0, wall, floor)
        }
        ARCHETYPE_RETAIL_BOUTIQUE => {
            let wall = if r1 < 0.65 {
                lerp3([0.76, 0.74, 0.70], [0.68, 0.67, 0.66], r2)
            } else {
                lerp3([0.46, 0.54, 0.58], [0.66, 0.56, 0.48], r2)
            };
            let floor = lerp3([0.36, 0.26, 0.16], [0.42, 0.40, 0.38], r3);
            (3100.0 + r3 * 1100.0, wall, floor)
        }
        ARCHETYPE_VICTORIAN_PARLOR => {
            let wall = if r1 < 0.45 {
                lerp3([0.74, 0.69, 0.59], [0.66, 0.60, 0.49], r2) // warm cream / parchment
            } else if r1 < 0.75 {
                lerp3([0.46, 0.54, 0.48], [0.56, 0.60, 0.54], r2) // heritage sage
            } else {
                lerp3([0.48, 0.52, 0.60], [0.60, 0.48, 0.44], r2) // slate blue / muted rose
            };
            let floor = lerp3([0.28, 0.17, 0.09], [0.38, 0.25, 0.14], r3); // oak parquet
            let k = if r3 < 0.82 { 2450.0 + r2 * 750.0 } else { 3800.0 + r2 * 600.0 };
            (k, wall, floor)
        }
        _ => {
            // SF Apartment
            let wall = lerp3([0.75, 0.73, 0.69], [0.64, 0.66, 0.68], r1);
            let floor = lerp3([0.34, 0.24, 0.15], [0.44, 0.36, 0.26], r2);
            let k = if kind == KIND_OFFICE { 4000.0 + r3 * 1200.0 } else if r3 < 0.80 { 2600.0 + r2 * 750.0 } else { 4200.0 + r2 * 1000.0 };
            (k, wall, floor)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elevation::{EdgeRecord, Envelope, PartArgs, Storey};
    use crate::frame::{FrameOptions, P2, footprint_frame};
    use crate::js::json;

    fn test_classified(archetype: &'static str, retail: bool, height: f64, year: f64) -> Classified {
        Classified {
            archetype,
            template: String::new(),
            variant: String::new(),
            template_basis: String::new(),
            reason: String::new(),
            height,
            height_source: "test",
            storeys: (height / 3.4).round().max(1.0),
            seed: 42_137,
            area: 120.0,
            year_built: year,
            year_exact: Some(true),
            tag: String::new(),
            amenity: String::new(),
            frontage: 10.0,
            bbox_short_side_m: 10.0,
            bbox_long_side_m: 14.0,
            depth: 14.0,
            has_retail_ground: retail,
            sign_texts: vec![],
            sign_trade: None,
            trade_tag: String::new(),
            record_name: String::new(),
            shop_units: vec![],
            civic: None,
            record_id: "sf-building-test".into(),
            presidio: false,
        }
    }

    fn base_plan(frame: &Frame, base_y: f64, storeys: &[(f64, f64)]) -> Plan {
        let mut plan = Plan::empty();
        plan.base_y = base_y;
        plan.seed = "test-seed".into();
        plan.seed_hash = 0x1234_5678;
        plan.envelope = Envelope {
            wall_top: storeys.last().map(|s| s.1).unwrap_or(10.0),
            roof_top: storeys.last().map(|s| s.1).unwrap_or(10.0),
            height: storeys.last().map(|s| s.1).unwrap_or(10.0),
            wall_thickness: 0.30,
            ..Default::default()
        };
        for (idx, &(y0, y1)) in storeys.iter().enumerate() {
            plan.storeys.push(Storey {
                index: idx,
                height: y1 - y0,
                y0,
                y1,
                use_: "residential".into(),
                extra: json!({}),
            });
        }
        for e in &frame.edges {
            plan.edges.push(EdgeRecord {
                index: e.index,
                role: e.role,
                party: e.party,
                length: e.length,
                bays: vec![],
                openings: vec![],
            });
        }
        plan
    }

    fn assert_all_rooms_strictly_inside(frame: &Frame, plan: &Plan, res: &BuildingInteriorPlan) {
        let wt = plan.envelope.wall_thickness;
        let margin = wt + WALL_INSET_MARGIN_M;
        for (ri, r) in res.rooms.iter().enumerate() {
            assert!(r.d_safe >= MIN_SAFE_DEPTH_M as f32 - 1e-4, "room {ri} too shallow: {}", r.d_safe);
            assert!(r.archetype < ARCHETYPE_COUNT as u8, "room {ri} invalid archetype");
            assert!(r.tier_b_room < 24, "room {ri} invalid tier_b_room");
            // Verify orthonormal right-handed basis (right × up = -into = +out).
            let cross = [
                r.right[1] * r.up[2] - r.right[2] * r.up[1],
                r.right[2] * r.up[0] - r.right[0] * r.up[2],
                r.right[0] * r.up[1] - r.right[1] * r.up[0],
            ];
            let dot_out = cross[0] * (-r.into[0]) + cross[1] * (-r.into[1]) + cross[2] * (-r.into[2]);
            assert!((dot_out - 1.0).abs() < 1e-4, "room {ri} basis not right-handed: dot={dot_out}");
            // Check all 4 floor corners + back midpoint lie strictly inside footprint polygon.
            for &sx in &[-0.5f64, 0.0, 0.5] {
                for &sd in &[0.0f64, 0.5, 1.0] {
                    let wx = r.origin[0] as f64 + r.right[0] as f64 * (sx * r.rw as f64) + r.into[0] as f64 * (sd * r.d_safe as f64);
                    let wz = r.origin[2] as f64 + r.right[2] as f64 * (sx * r.rw as f64) + r.into[2] as f64 * (sd * r.d_safe as f64);
                    assert!(frame.contains_point(wx, wz), "room {ri} point ({wx:.2}, {wz:.2}) poked outside polygon!");
                    if sd >= 0.5 {
                        let sdf = frame.signed_distance(wx, wz);
                        assert!(sdf <= -margin + 1e-3, "room {ri} back point too close to wall: sdf={sdf:.3}, need <= -{margin:.3}");
                    }
                }
            }
        }
        // Verify zero inter-room overlap on the same storey.
        for i in 0..res.rooms.len() {
            for j in (i + 1)..res.rooms.len() {
                let a = &res.rooms[i];
                let b = &res.rooms[j];
                if a.storey != b.storey {
                    continue;
                }
                let mk = |r: &PlannedRoom| {
                    let u = [r.right[0] as f64, r.right[2] as f64];
                    let n = [-r.into[0] as f64, -r.into[2] as f64];
                    let pt = |sx: f64, sd: f64| [r.origin[0] as f64 + u[0] * sx - n[0] * sd, r.origin[2] as f64 + u[1] * sx - n[1] * sd];
                    let hw = r.rw as f64 * 0.5;
                    let d = r.d_safe as f64;
                    PlacedObb {
                        storey: r.storey,
                        corners: [pt(-hw, 0.0), pt(hw, 0.0), pt(hw, d), pt(-hw, d)],
                        axes: [u, n],
                    }
                };
                assert!(!mk(a).overlaps(&mk(b)), "rooms {i} and {j} on storey {} overlap!", a.storey);
            }
        }
    }

    #[test]
    fn rectangular_lot_unifies_shop_tenancy_and_excludes_oriel_bays() {
        // 12 m wide x 14 m deep rectangular lot.
        let poly = vec![P2::new(0.0, 0.0), P2::new(12.0, 0.0), P2::new(12.0, 14.0), P2::new(0.0, 14.0)];
        let frame = footprint_frame(&poly, 0, &FrameOptions::default()).unwrap();
        let base_y = 10.0;
        let mut plan = base_plan(&frame, base_y, &[(0.0, 4.2), (4.2, 7.6), (7.6, 11.0)]);
        let front = frame.edges[0].clone();

        // Ground-floor unified cafe tenancy with 2 storefront bays + 1 glazed entrance door between them.
        plan.edges[0].openings.push(OpeningRecord { id: "op:0".into(), type_: "storefront".into(), storey: 0, bay: 0, s0: 1.0, s1: 4.0, y0: base_y + 0.55, y1: base_y + 3.4 });
        plan.edges[0].openings.push(OpeningRecord { id: "op:door".into(), type_: "entrance".into(), storey: 0, bay: 1, s0: 4.4, s1: 5.8, y0: base_y, y1: base_y + 2.6 });
        plan.edges[0].openings.push(OpeningRecord { id: "op:1".into(), type_: "storefront".into(), storey: 0, bay: 2, s0: 6.2, s1: 9.6, y0: base_y + 0.55, y1: base_y + 3.4 });
        // Mark the entrance door as glazed with 0.65 m recess.
        plan.add_box(
            &front.basis,
            PartArgs::new("door-leaf", "shopGlassFood", 4.5, 5.7, base_y + 0.02, base_y + 2.4, -0.67, -0.63).edge(0).storey(0).meta(json!({ "glazed": true })),
        );
        plan.extra.insert(
            "shopBays".into(),
            json!([
                { "openingId": "op:0", "edge": 0, "tenancy": 0, "s0": 1.0, "s1": 4.0, "y0": base_y + 0.55, "y1": base_y + 3.4, "floorY": base_y, "shopType": "cafe", "glassW": -0.18, "text": "COFFEE" },
                { "openingId": "op:1", "edge": 0, "tenancy": 0, "s0": 6.2, "s1": 9.6, "y0": base_y + 0.55, "y1": base_y + 3.4, "floorY": base_y, "shopType": "cafe", "glassW": -0.18, "text": "COFFEE" }
            ]),
        );

        // Storey 1: one punched window (eligible) + one window covered by an "oriel" bay (must be excluded!).
        plan.edges[0].openings.push(OpeningRecord { id: "op:s1_ok".into(), type_: "punched".into(), storey: 1, bay: 0, s0: 1.5, s1: 3.1, y0: base_y + 5.1, y1: base_y + 6.9 });
        plan.edges[0].openings.push(OpeningRecord { id: "op:s1_oriel".into(), type_: "punched".into(), storey: 1, bay: 2, s0: 7.5, s1: 9.5, y0: base_y + 5.1, y1: base_y + 6.9 });
        plan.add_box(&front.basis, PartArgs::new("oriel", "wall", 7.2, 9.8, base_y + 4.2, base_y + 10.5, 0.0, 0.75).edge(0));

        // Storey 2: punched window (above MAX_TIER_A_STOREY, must be excluded!).
        plan.edges[0].openings.push(OpeningRecord { id: "op:s2".into(), type_: "punched".into(), storey: 2, bay: 0, s0: 1.5, s1: 3.1, y0: base_y + 8.5, y1: base_y + 10.2 });

        let c = test_classified("victorian-row", true, 11.0, 1905.0);
        let res = plan_rooms(&plan, &frame, &c);
        assert_all_rooms_strictly_inside(&frame, &plan, &res);

        // Expect exactly 2 Tier A rooms: 1 unified cafe spanning all 3 ground openings + 1 storey-1 Victorian parlor.
        assert_eq!(res.rooms.len(), 2, "expected 1 unified shop + 1 storey-1 parlor, got {:?}", res.rooms);
        let shop = &res.rooms[0];
        assert_eq!(shop.storey, 0);
        assert_eq!(shop.kind, KIND_SHOP);
        assert_eq!(shop.archetype, ARCHETYPE_CAFE_DINING);
        assert!(shop.rw >= 8.6, "unified shop should span both bays + entrance: rw={}", shop.rw);
        assert_eq!(res.openings.iter().filter(|o| o.room_index == 0).count(), 3, "shop room should own 2 bays + glazed entrance");

        let parlor = &res.rooms[1];
        assert_eq!(parlor.storey, 1);
        assert_eq!(parlor.archetype, ARCHETYPE_VICTORIAN_PARLOR);
        assert_eq!(res.openings.iter().filter(|o| o.room_index == 1).count(), 1, "oriel window and storey 2 must be excluded");

        // Verify TierAOpeningRect::contains_point accepts recessed shop glass & rejects outward oriel glass.
        let shop_rect = &res.openings[0];
        let (gx, gz) = front.basis.at(2.5, -0.18);
        assert!(shop_rect.contains_point([gx, base_y + 2.0, gz], [front.n.x as f32, 0.0, front.n.z as f32]));
        let (ox, oz) = front.basis.at(2.5, 0.45); // outward bay glass
        assert!(!shop_rect.contains_point([ox, base_y + 2.0, oz], [front.n.x as f32, 0.0, front.n.z as f32]));

        // Determinism check.
        assert_eq!(res, plan_rooms(&plan, &frame, &c));
    }

    #[test]
    fn l_shaped_lot_prevents_concave_poke_through_and_corner_overlap() {
        // Concave L-shaped lot: 12x12 with a 6x6 notch cut out of the back-right quadrant.
        let poly = vec![
            P2::new(0.0, 0.0),
            P2::new(12.0, 0.0),
            P2::new(12.0, 6.0),
            P2::new(6.0, 6.0),
            P2::new(6.0, 12.0),
            P2::new(0.0, 12.0),
        ];
        let frame = footprint_frame(&poly, 0, &FrameOptions::default()).unwrap();
        let mut plan = base_plan(&frame, 0.0, &[(0.0, 3.6)]);
        // Put openings on BOTH the long front edge (len 12) and the shallow right leg (len 6), plus left edge.
        for e in &frame.edges {
            if e.length >= 5.5 {
                let er = plan.edges.iter_mut().find(|r| r.index == e.index).unwrap();
                er.openings.push(OpeningRecord {
                    id: format!("op:{}:a", e.index),
                    type_: "punched".into(),
                    storey: 0,
                    bay: 0,
                    s0: 1.0,
                    s1: 2.6,
                    y0: 0.9,
                    y1: 2.6,
                });
                if e.length >= 10.0 {
                    er.openings.push(OpeningRecord {
                        id: format!("op:{}:b", e.index),
                        type_: "punched".into(),
                        storey: 0,
                        bay: 1,
                        s0: 8.2,
                        s1: 10.2,
                        y0: 0.9,
                        y1: 2.6,
                    });
                }
            }
        }
        let c = test_classified("stucco-row", false, 7.2, 1958.0);
        let res = plan_rooms(&plan, &frame, &c);
        assert!(!res.rooms.is_empty(), "L-shaped lot should still place valid rooms");
        assert_all_rooms_strictly_inside(&frame, &plan, &res);
    }

    #[test]
    fn tight_acute_corner_lot_rejects_shallow_sliver_without_poke_through() {
        // Sharp Market-Street triangular wedge lot: base 10 m, apex at (1.5, 4.0).
        let poly = vec![P2::new(0.0, 0.0), P2::new(10.0, 0.0), P2::new(1.5, 4.0)];
        let frame = footprint_frame(&poly, 0, &FrameOptions::default()).unwrap();
        let mut plan = base_plan(&frame, 0.0, &[(0.0, 3.6)]);
        // Window right inside the razor-thin acute tip at s ∈ [7.2, 8.8] (depth < 1.2 m!) -> MUST be rejected.
        plan.edges[0].openings.push(OpeningRecord {
            id: "op:tip".into(),
            type_: "punched".into(),
            storey: 0,
            bay: 2,
            s0: 7.2,
            s1: 8.8,
            y0: 0.9,
            y1: 2.5,
        });
        // Window near the wide end at s ∈ [1.2, 2.8] (depth ~3.2 m) -> may fit with trimmed depth, strictly inside.
        plan.edges[0].openings.push(OpeningRecord {
            id: "op:wide".into(),
            type_: "punched".into(),
            storey: 0,
            bay: 0,
            s0: 1.2,
            s1: 2.8,
            y0: 0.9,
            y1: 2.5,
        });
        let c = test_classified("edwardian-flats", false, 10.0, 1912.0);
        let res = plan_rooms(&plan, &frame, &c);
        assert_all_rooms_strictly_inside(&frame, &plan, &res);
        // The tip window must NEVER be placed because its safe depth is well under MIN_SAFE_DEPTH_M.
        assert!(
            !res.openings.iter().any(|o| o.s0 > 6.5),
            "acute corner sliver must fall back to Tier B, got {:?}",
            res.openings
        );
    }

    /// A lobby stands behind the door of tall flats, homes behind the plain windows beside it, and a
    /// tall office keeps its lobby behind every ground window.
    #[test]
    fn tall_flats_have_a_lobby_only_behind_their_door() {
        let polygon: Vec<P2> = [(0.0, 0.0), (0.0, 14.0), (24.0, 14.0), (24.0, 0.0)].iter().map(|&(x, z)| P2 { x, z }).collect();
        let frame = footprint_frame(&polygon, 0, &FrameOptions::default()).expect("frame");
        let front = frame.edges.iter().position(|e| e.length > 20.0).expect("a long side");
        let kinds = |archetype: &'static str| {
            let mut plan = base_plan(&frame, 0.0, &[(0.0, 3.6), (3.6, 6.8)]);
            for (id, type_, s0, s1, y0, y1) in [("w0", "punched", 2.0, 3.4, 0.9, 2.5), ("d", "ribbon", 9.0, 12.0, 0.1, 2.9), ("w1", "punched", 18.0, 19.4, 0.9, 2.5)] {
                plan.edges[front].openings.push(OpeningRecord { id: id.into(), type_: type_.into(), storey: 0, bay: 0, s0, s1, y0, y1 });
            }
            let mut got: Vec<(i64, u8)> = plan_edges(&plan, &frame, &test_classified(archetype, false, 24.0, 1928.0)).iter().map(|c| (c.s0 as i64, c.kind)).collect();
            got.sort();
            got
        };
        assert_eq!(kinds("bay-window-apartment"), [(2, KIND_RESIDENTIAL), (9, KIND_LOBBY), (18, KIND_RESIDENTIAL)]);
        assert_eq!(kinds("downtown-tower"), [(2, KIND_LOBBY), (9, KIND_LOBBY), (18, KIND_LOBBY)]);
    }

    fn plan_edges(plan: &Plan, frame: &Frame, classified: &Classified) -> Vec<Candidate> {
        let mut out = Vec::new();
        collect_edge_opening_candidates(plan, frame, classified, plan.base_y, &[], &mut Vec::new(), &mut out);
        out
    }

    #[test]
    fn real_sf_buildings_plan_without_poke_through_and_match_emitted_glass() {
        let Some(root) = crate::repo_root() else { return };
        let Ok((_, kc)) = crate::city::KitCity::load(&root) else { return };
        let mut tested = 0usize;
        let mut total_rooms = 0usize;
        let mut total_shop_rooms = 0usize;
        let mut total_openings = 0usize;
        let mut matched_openings = 0usize;
        let step = (kc.records.len() / 160).max(1);
        for i in (0..kc.records.len()).step_by(step) {
            if kc.excluded.contains(&i) {
                continue;
            }
            // Non-zero base_y exercises hillside elevation lifting on both storeys and shopBays.
            let Some(planned) = crate::pipeline::plan_building(&kc.records[i], &kc.world, i as u32, 14.5) else {
                continue;
            };
            tested += 1;
            let res = plan_building_rooms(&planned);
            if res.rooms.is_empty() {
                continue;
            }
            assert_all_rooms_strictly_inside(&planned.frame, &planned.plan, &res);
            total_rooms += res.rooms.len();
            total_shop_rooms += res.rooms.iter().filter(|r| r.kind == KIND_SHOP || r.kind == KIND_LOBBY).count();
            for rect in &res.openings {
                total_openings += 1;
                let hit = planned.plan.parts.iter().any(|p| {
                    let is_glass = p.kind == "glass"
                        || p.kind == "transom-glass"
                        || (p.kind == "door-leaf"
                            && (p.slot == "doorGlass" || p.slot.starts_with("shopGlass") || p.meta.b("glazed") == Some(true)));
                    if !is_glass {
                        return false;
                    }
                    let sm = 0.5 * (p.s0 + p.s1);
                    let ym = 0.5 * (p.y0 + p.y1);
                    let wm = p.w1;
                    let cx = p.basis.origin[0] + p.basis.u[0] * sm + p.basis.n[0] * wm;
                    let cz = p.basis.origin[1] + p.basis.u[1] * sm + p.basis.n[1] * wm;
                    let n = [p.basis.n[0] as f32, 0.0, p.basis.n[1] as f32];
                    rect.contains_point([cx, ym, cz], n) && rect.is_outward(n)
                });
                if hit {
                    matched_openings += 1;
                }
            }
        }
        assert!(tested > 20, "expected real SF records, tested={tested}");
        assert!(total_rooms > 0, "expected Tier A rooms across {tested} SF buildings");
        assert_eq!(
            matched_openings, total_openings,
            "every TierAOpeningRect should match a real emitted glass quad (rooms={total_rooms}, shops={total_shop_rooms})"
        );
    }
}
