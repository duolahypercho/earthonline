//! Asset-first botanical placement bridge for Filbert Street Steps (Telegraph Hill).
//!
//! Consumes surveyed placement descriptors exported by `eo_landmarks::filbert_steps`
//! and routes every tree, flowering shrub, NZ flax drift, climbing ivy vine, cottage-garden
//! perennial, leaf litter, and moss cushion directly into Earth Online's real foliage
//! pipelines (Arbor 2 hero trees, ez-tree garden/coastal species, curated `V_SPECIMEN`
//! alpha-cutout botanical models, and `eo-props::ground_plants`).
//!
//! Strictly O(1) no-op outside the Telegraph Hill corridor and 100% disabled when
//! `--no-filbert-steps` is set.

use std::collections::HashMap;

use eo_landmarks::filbert_steps::{self as fs, FilbertShrubKind, FilbertTreeKind};
use eo_landmarks::vegetation::{BankForm, Kind as VegKind, Plant, TIP_NONE};
use eo_props::{Live, Model, Prop, PropsWorld};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib2::vegetation_models as vm;

use crate::props::{ground_plants, vegetation};

#[inline]
fn in_tile(pos: [f64; 3], x0: f64, z0: f64, x1: f64, z1: f64) -> bool {
    pos[0] >= x0 && pos[0] < x1 && pos[2] >= z0 && pos[2] < z1
}

// ---------------------------------------------------------------------------
// (`--corridor-grass`) Surveyed Filbert Steps & Embarcadero garden understory
// ---------------------------------------------------------------------------
// Surveyed 1:1 stair, boardwalk, brick-path, and cottage clearances so lush
// shaded earth, moss, leaf litter, ivy, sword ferns, and cottage perennials
// envelop Telegraph Hill's stairs with ZERO clipping through treads or walls.

const FILBERT_STAIR_POLYLINES: &[&[[f64; 2]]] = &[
    // Lower Sansome switchback & cliff concrete steps
    &[[1414.12, -2662.85], [1413.72, -2665.31], [1413.06, -2665.81], [1412.21, -2665.65], [1411.88, -2665.02], [1412.82, -2661.07], [1412.45, -2659.78]],
    &[[1412.45, -2659.78], [1404.45, -2658.30], [1396.06, -2668.99], [1393.09, -2668.26], [1387.35, -2667.14], [1382.28, -2666.23], [1378.92, -2665.63]],
    // Wooden Filbert Steps main flight, dogleg, and upper wooden flight
    &[[1378.92, -2665.63], [1373.91, -2664.65], [1360.04, -2663.43], [1333.00, -2659.14]],
    &[[1333.00, -2659.14], [1334.33, -2650.56], [1322.53, -2648.46], [1316.86, -2647.42], [1312.60, -2646.70]],
    // Napier Lane & Darrell Place elevated boardwalks
    &[[1373.91, -2664.65], [1371.27, -2671.66], [1366.15, -2704.77]],
    &[[1333.00, -2659.14], [1332.15, -2663.85], [1329.81, -2666.57], [1319.86, -2726.33]],
    // Montgomery west twin stairs + upper 72-step concrete steps + upper Coit walk
    &[[1292.44, -2641.42], [1287.10, -2640.68], [1285.96, -2648.04]],
    &[[1290.36, -2658.11], [1284.57, -2657.17], [1285.96, -2648.04]],
    &[[1285.96, -2648.04], [1282.80, -2647.53], [1271.17, -2645.66], [1259.92, -2643.85], [1245.05, -2644.43]],
    &[[1245.05, -2644.43], [1232.42, -2634.47], [1227.47, -2634.47], [1224.28, -2636.00], [1210.88, -2628.45]],
];

/// Primary stair runs lined with shaded garden beds, ferns, moss, litter, and perennials.
const FILBERT_GARDEN_RUNS: &[&[[f64; 2]]] = &[
    // Wooden Filbert Steps (`flb_01`, `flb_02`)
    &[[1378.92, -2665.63], [1373.91, -2664.65], [1360.04, -2663.43], [1333.00, -2659.14]],
    // Grace Marchant Garden dogleg & upper wooden flight
    &[[1333.00, -2659.14], [1334.33, -2650.56], [1322.53, -2648.46]],
    // Napier Lane lower garden section
    &[[1373.91, -2664.65], [1371.27, -2671.66], [1368.50, -2688.00]],
    // Lower concrete cliff pier flanks (`flb_04`)
    &[[1404.45, -2658.30], [1396.06, -2668.99], [1387.35, -2667.14], [1378.92, -2665.63]],
    // Upper 72-step concrete stairs & upper garden walk (`flb_05`)
    &[[1285.96, -2648.04], [1282.80, -2647.53], [1271.17, -2645.66], [1259.92, -2643.85], [1245.05, -2644.43], [1232.42, -2634.47]],
];

const FILBERT_BRICK_PATH_RAW: &[[f64; 2]] = &[
    [1358.2, -2661.4],
    [1355.5, -2657.6],
    [1349.0, -2655.8],
    [1342.0, -2654.4],
    [1336.1, -2655.4],
];

/// Oriented Filbert cottage envelopes `(cx, cz, yaw, half_w, half_d)` (padded generously for porches/eaves).
const FILBERT_COTTAGES_RAW: &[([f64; 2], f64, f64, f64)] = &[
    ([1363.2, -2667.9], 0.14, 3.0, 1.85),
    ([1365.8, -2656.3], -3.00, 3.4, 2.35),
    ([1353.8, -2666.7], 0.14, 3.0, 1.75),
    ([1326.8, -2654.2], -2.98, 3.2, 2.25),
    ([1377.8, -2658.2], -2.98, 3.1, 2.25),
];

/// Retaining-wall & wooden-fence lines for creeping English ivy mats (`(a, b)` in raw 1:1 metres).
const FILBERT_IVY_WALLS_RAW: &[([f64; 2], [f64; 2])] = &[
    ([1377.2, -2662.2], [1361.0, -2660.2]),
    ([1354.5, -2659.8], [1338.2, -2657.2]),
    ([1370.4, -2667.2], [1366.5, -2666.7]),
    ([1360.0, -2666.0], [1357.0, -2665.6]),
    ([1350.6, -2664.9], [1346.5, -2664.2]),
    ([1342.5, -2663.6], [1335.2, -2661.8]),
    ([1280.5, -2643.8], [1252.0, -2640.5]),
    ([1280.5, -2650.8], [1250.0, -2647.8]),
];

#[inline]
fn hash_u(a: i64, b: i64, salt: u64) -> f64 {
    let mut h = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ salt.wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    (h >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn dist_to_segment(px: f64, pz: f64, a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 1e-9 { (((px - a[0]) * dx + (pz - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (px - (a[0] + dx * t)).hypot(pz - (a[1] + dz * t))
}

fn dist_to_polyline(px: f64, pz: f64, pts: &[[f64; 2]]) -> f64 {
    let mut best = f64::INFINITY;
    for w in pts.windows(2) {
        best = best.min(dist_to_segment(px, pz, w[0], w[1]));
    }
    best
}

fn filbert_clear_raw(rx: f64, rz: f64, stair_clear_m: f64, path_clear_m: f64, cottage_pad_m: f64) -> bool {
    for poly in FILBERT_STAIR_POLYLINES {
        if dist_to_polyline(rx, rz, poly) < stair_clear_m {
            return false;
        }
    }
    if dist_to_polyline(rx, rz, FILBERT_BRICK_PATH_RAW) < path_clear_m {
        return false;
    }
    for &(c, yaw, hw, hd) in FILBERT_COTTAGES_RAW {
        let (cy, sy) = (yaw.cos(), yaw.sin());
        let (dx, dz) = (rx - c[0], rz - c[1]);
        let lx = dx * cy + dz * sy;
        let lz = -dx * sy + dz * cy;
        if lx.abs() <= hw + cottage_pad_m && lz.abs() <= hd + cottage_pad_m {
            return false;
        }
    }
    true
}

fn ground_grad(world: &PropsWorld, x: f64, z: f64) -> [f32; 2] {
    let d = 0.35;
    let gx = ((world.ground(x + d, z) - world.ground(x - d, z)) / (2.0 * d)) as f32;
    let gz = ((world.ground(x, z + d) - world.ground(x, z - d)) / (2.0 * d)) as f32;
    let mag = gx.hypot(gz);
    if mag > 0.55 {
        let s = 0.55 / mag;
        [gx * s, gz * s]
    } else {
        [gx, gz]
    }
}

/// Surveyed Embarcadero vegetated park-bed envelope (Sue Bierman Park `r13790250`,
/// Embarcadero grass strips `w196670573..576`, Embarcadero Plaza lawn `w132238428`).
fn embarcadero_understory_intersects(x0: f64, z0: f64, x1: f64, z1: f64) -> bool {
    let s = eo_data::groundscale::scale();
    x1 >= 1985.0 * s && x0 <= 2248.0 * s && z1 >= -2042.0 * s && z0 <= -1780.0 * s
}

/// True only for unpaved, unbuilt mapped vegetated park margins along The Embarcadero,
/// strictly outside Ferry Plaza / Pier 7 paved promenade and buildings, within `1.0..4.5 m`
/// of a park-edge walkway/promenade curb so open center lawns stay crisp and unblocked.
fn embarcadero_garden_margin(world: &PropsWorld, x: f64, z: f64) -> bool {
    if eo_props::embarcadero_props::in_ferry_plaza_exclusion(x, z)
        || world.street.buildings.contains(x, z)
        || world.street.paved_at(x, z).is_some()
    {
        return false;
    }
    let Some(cover) = eo_landmarks::ground_cover::installed() else { return false };
    if !matches!(cover.tone_name_at(x, z), Some("grass" | "understory")) {
        return false;
    }
    // Keep 0.55 m clearance from paved curbs/sidewalks so foliage never clips hardscape.
    for (dx, dz) in [(0.55, 0.0), (-0.55, 0.0), (0.0, 0.55), (0.0, -0.55)] {
        if world.street.paved_at(x + dx, z + dz).is_some() || world.street.buildings.contains(x + dx, z + dz) {
            return false;
        }
    }
    // Only plant along vegetated park border beds (within ~4.2 m of an adjacent sidewalk/promenade).
    for r in [1.8, 3.6] {
        for (dx, dz) in [(r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r), (r * 0.7, r * 0.7), (-r * 0.7, r * 0.7), (r * 0.7, -r * 0.7), (-r * 0.7, -r * 0.7)] {
            if world.street.paved_at(x + dx, z + dz).is_some() {
                return true;
            }
        }
    }
    false
}

/// Emit surveyed Arbor 2 / ez-tree trees & curated `V_SPECIMEN` / `V_GARDEN` botanical
/// specimens for one 128 m street tile (`key`).
///
/// - Arbor 2 hero trees enter `out_props` (`Model::Tree`, tagged with `arbor::tag_variant`)
///   BEFORE `far_patches`, `canopy_feed`, and the prop-instancing loop so they automatically
///   render with Arbor 2 geometry, leaf PBR, wind sway, dappled canopy shade, and impostors.
/// - Curated `V_SPECIMEN` blossom trees / flowering shrubs / NZ flax and coastal cypresses
///   enter `out_plants` BEFORE `vegetation::instances(...)`.
/// - ez-tree `V_GARDEN` shrubs and `V_GARDEN_TREE` cottage trees are appended to `out_garden`
///   and spliced into `instances` right after `vegetation::instances(...)`.
#[allow(clippy::too_many_arguments)]
pub fn cook_tile(
    world: &PropsWorld,
    key: (i32, i32),
    eztree_on: bool,
    has_arbor: bool,
    tree_dims: &[[f32; 2]],
    out_props: &mut Vec<Prop>,
    out_plants: &mut Vec<Plant>,
    out_garden: &mut Vec<GpuPropInstance>,
    extra_counts: &mut HashMap<&'static str, usize>,
) {
    let tile_m = eo_street::STREET_TILE_M;
    let (x0, z0) = (key.0 as f64 * tile_m, key.1 as f64 * tile_m);
    let (x1, z1) = (x0 + tile_m, z0 + tile_m);
    let corridor_on = eo_landmarks::ground_cover::corridor_grass();
    let in_filbert = fs::tile_intersects(x0, z0, x1, z1);
    let in_emb = corridor_on && embarcadero_understory_intersects(x0, z0, x1, z1);
    if !in_filbert && !in_emb {
        return;
    }

    let ground = |x: f64, z: f64| world.ground(x, z);
    if !in_filbert {
        cook_embarcadero_tile_ferns(world, x0, z0, x1, z1, out_plants, extra_counts);
        return;
    }
    let street_species = eo_props::eztree::street_tree_species().ok();
    let street_idx = |name: &str| -> usize {
        street_species
            .and_then(|s| s.iter().position(|v| v == name))
            .unwrap_or(0)
    };
    let (idx_round, idx_oak, idx_ash) = (
        street_idx("street-round"),
        street_idx("street-oak"),
        street_idx("street-ash"),
    );

    // 1. Surveyed hillside trees -> Arbor 2 hero species, curated V_SPECIMEN blossom tree,
    //    ez-tree coastal Monterey cypress, and ez-tree cottage garden trees.
    for t in fs::tree_placements(&ground) {
        if !in_tile(t.pos, x0, z0, x1, z1) {
            continue;
        }
        match t.kind {
            FilbertTreeKind::SouthernMagnolia
            | FilbertTreeKind::NzChristmasTree
            | FilbertTreeKind::BrisbaneBox
            | FilbertTreeKind::IndianLaurelFig
            | FilbertTreeKind::WaterGum => {
                use eo_props::arbor::Taxon;
                let (taxon, base_idx) = match t.kind {
                    FilbertTreeKind::SouthernMagnolia => (Taxon::SouthernMagnolia, idx_round),
                    FilbertTreeKind::NzChristmasTree => (Taxon::NzChristmasTree, idx_oak),
                    FilbertTreeKind::BrisbaneBox => (Taxon::BrisbaneBox, idx_oak),
                    FilbertTreeKind::IndianLaurelFig => (Taxon::IndianLaurelFig, idx_oak),
                    FilbertTreeKind::WaterGum => (Taxon::WaterGum, idx_ash),
                    _ => unreachable!(),
                };
                let [sh, sr] = tree_dims
                    .get(base_idx)
                    .copied()
                    .filter(|d| d[0] > 0.5 && d[1] > 0.2)
                    .unwrap_or([8.5, 3.0]);
                let sy = (t.height_m as f32 / sh).clamp(0.45, 1.40);
                let sx = (t.crown_r_m as f32 / sr).clamp(0.68 * sy, 1.35 * sy);
                let variant = if has_arbor {
                    eo_props::arbor::tag_variant(
                        base_idx as u16,
                        taxon,
                        (t.seed as usize) % eo_props::arbor::VARIANTS,
                    )
                } else {
                    base_idx as u16
                };
                out_props.push(Prop {
                    model: Model::Tree,
                    pos: t.pos,
                    yaw: t.yaw,
                    scale: [sx, sy, sx],
                    variant,
                    live: Live::None,
                });
                *extra_counts.entry("filbert steps: arbor trees").or_insert(0) += 1;
            }
            FilbertTreeKind::BlossomPlum => {
                // Curated 512px alpha-cutout PBR ornamental cherry plum (native ~7.6 m tall, ~4.4 m radius).
                let sy = (t.height_m as f32 / 7.6).clamp(0.60, 1.15);
                let sx = (t.crown_r_m as f32 / 3.8).clamp(0.65 * sy, 1.20 * sy);
                out_plants.push(Plant {
                    kind: VegKind::ParkSpecimen(eo_landmarks::vegetation::PARK_BLOSSOM_TREE),
                    pos: t.pos,
                    yaw: t.yaw,
                    scale: [sx, sy, sx],
                    rank: 0.0,
                    tint: [1.0, 0.98, 1.0],
                    grad: [0.0, 0.0],
                    tip: TIP_NONE,
                });
                *extra_counts.entry("filbert steps: blossom trees").or_insert(0) += 1;
            }
            FilbertTreeKind::MontereyCypress => {
                if !eztree_on {
                    continue;
                }
                let (fh, fr) = eo_props::eztree::ez_species(eo_props::eztree::COASTAL_TREES[0])
                    .map(|s| (s.height_m as f32, s.max_half_crown_m as f32))
                    .unwrap_or((15.0, 4.5));
                let sy = (t.height_m as f32 / fh.max(1.0)).clamp(0.45, 1.20);
                let sx = (t.crown_r_m as f32 / fr.max(0.5)).clamp(0.45 * sy, 1.10 * sy);
                let base_tint = eo_landmarks::vegetation::TREE_LEAF_TINT[0];
                out_plants.push(Plant {
                    kind: VegKind::Tree(0),
                    pos: t.pos,
                    yaw: t.yaw,
                    scale: [sx, sy, sx],
                    rank: 0.0,
                    tint: base_tint,
                    grad: [0.0, 0.0],
                    tip: TIP_NONE,
                });
                *extra_counts.entry("filbert steps: coastal cypress").or_insert(0) += 1;
            }
            FilbertTreeKind::GardenBroadleaf | FilbertTreeKind::GardenEvergreen => {
                if !eztree_on {
                    continue;
                }
                let idx = usize::from(t.kind == FilbertTreeKind::GardenEvergreen);
                let Ok(sp) = eo_props::eztree::ez_species(eo_props::eztree::GARDEN_TREES[idx]) else {
                    continue;
                };
                let sy = (t.height_m as f32 / sp.height_m.max(1.0) as f32).clamp(0.50, 1.25);
                let sx = (t.crown_r_m as f32 / sp.max_half_crown_m.max(0.5) as f32)
                    .clamp(0.65 * sy, 1.30 * sy);
                let v = 0.90 + 0.18 * (((t.seed >> 8) & 255) as f32 / 255.0);
                let tint = [v * 0.98, v, v * 0.96];
                out_garden.push(GpuPropInstance {
                    pos: [t.pos[0] as f32, t.pos[1] as f32, t.pos[2] as f32],
                    yaw: t.yaw as f32,
                    scale: [sx, sy, sx],
                    model: vm::V_GARDEN_TREE + idx as u32,
                    variant: t.seed & 255,
                    lamp: (vegetation::pack_tint(tint) & 0x00ff_ffff) | ((TIP_NONE as u32) << 24),
                    slope: ((t.seed >> 16) & 255) as f32 / 255.0,
                    pad: vegetation::pack_grad([0.0, 0.0]),
                });
                *extra_counts.entry("filbert steps: garden trees").or_insert(0) += 1;
            }
        }
    }

    // 2. Surveyed hillside shrubs & architectural NZ flax/agave drifts
    for sh in fs::shrub_placements(&ground) {
        if !in_tile(sh.pos, x0, z0, x1, z1) {
            continue;
        }
        match sh.kind {
            FilbertShrubKind::ParkHedgeFlowering => {
                out_plants.push(Plant {
                    kind: VegKind::ParkSpecimen(eo_landmarks::vegetation::PARK_SHRUB_HEDGE),
                    pos: sh.pos,
                    yaw: sh.yaw,
                    scale: sh.scale,
                    rank: 0.0,
                    tint: sh.tint,
                    grad: sh.grad,
                    tip: TIP_NONE,
                });
                *extra_counts.entry("filbert steps: flowering shrubs").or_insert(0) += 1;
            }
            FilbertShrubKind::ParkFlaxAgave => {
                out_plants.push(Plant {
                    kind: VegKind::ParkSpecimen(eo_landmarks::vegetation::PARK_FLAX_AGAVE),
                    pos: sh.pos,
                    yaw: sh.yaw,
                    scale: sh.scale,
                    rank: 0.0,
                    tint: sh.tint,
                    grad: sh.grad,
                    tip: TIP_NONE,
                });
                *extra_counts.entry("filbert steps: flax/agave").or_insert(0) += 1;
            }
            FilbertShrubKind::GardenPittosporum
            | FilbertShrubKind::GardenBoxwood
            | FilbertShrubKind::GardenRosemary => {
                if !eztree_on {
                    continue;
                }
                let idx = match sh.kind {
                    FilbertShrubKind::GardenPittosporum => 0u32,
                    FilbertShrubKind::GardenBoxwood => 1u32,
                    FilbertShrubKind::GardenRosemary => 2u32,
                    _ => unreachable!(),
                };
                out_garden.push(GpuPropInstance {
                    pos: [sh.pos[0] as f32, sh.pos[1] as f32, sh.pos[2] as f32],
                    yaw: sh.yaw as f32,
                    scale: sh.scale,
                    model: vm::V_GARDEN + idx,
                    variant: sh.seed & 255,
                    lamp: (vegetation::pack_tint(sh.tint) & 0x00ff_ffff) | ((TIP_NONE as u32) << 24),
                    slope: ((sh.seed >> 8) & 255) as f32 / 255.0,
                    pad: vegetation::pack_grad(sh.grad),
                });
                *extra_counts.entry("filbert steps: garden shrubs").or_insert(0) += 1;
            }
        }
    }

    // 3. (`--corridor-grass`) Enriched GPU-instanced 3-crown sword ferns (`BankForm::Fern`) &
    //    lush mid-bank garden accents framing Filbert Steps (zero stair-tread clipping).
    if corridor_on {
        cook_filbert_tile_understory(world, x0, z0, x1, z1, out_plants, extra_counts);
    }
    if in_emb {
        cook_embarcadero_tile_ferns(world, x0, z0, x1, z1, out_plants, extra_counts);
    }
}

fn cook_filbert_tile_understory(
    world: &PropsWorld,
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    out_plants: &mut Vec<Plant>,
    extra_counts: &mut HashMap<&'static str, usize>,
) {
    let s = eo_data::groundscale::scale();
    for (run_i, poly) in FILBERT_GARDEN_RUNS.iter().enumerate() {
        for (seg_i, w) in poly.windows(2).enumerate() {
            let (ax, az) = (w[0][0], w[0][1]);
            let (bx, bz) = (w[1][0], w[1][1]);
            let len = (bx - ax).hypot(bz - az);
            if len < 0.8 {
                continue;
            }
            let (tx, tz) = ((bx - ax) / len, (bz - az) / len);
            let (nx, nz) = (-tz, tx);
            let steps = (len / 1.45).ceil() as i64;
            for si in 0..steps {
                let t = (si as f64 + 0.5) / steps as f64;
                let base_rx = ax + (bx - ax) * t;
                let base_rz = az + (bz - az) * t;
                for (side_i, side) in [-1.0_f64, 1.0_f64].into_iter().enumerate() {
                    let seed_a = (run_i as i64) * 1009 + (seg_i as i64) * 97 + si;
                    let seed_b = side_i as i64 * 37 + 11;
                    // Near-stringer lush sword fern cluster (`1.48..2.65 m` surveyed off centerline)
                    let lat = 1.48 + 1.15 * hash_u(seed_a, seed_b, 1);
                    let along = (hash_u(seed_a, seed_b, 2) - 0.5) * 0.85;
                    let rx = base_rx + nx * side * lat + tx * along;
                    let rz = base_rz + nz * side * lat + tz * along;
                    if filbert_clear_raw(rx, rz, 1.38, 1.02, 0.85) && hash_u(seed_a, seed_b, 3) < 0.72 {
                        let (wx, wz) = (rx * s, rz * s);
                        if in_tile([wx, 0.0, wz], x0, z0, x1, z1)
                            && !world.street.buildings.contains(wx, wz)
                            && world.street.paved_at(wx, wz).is_none()
                        {
                            let y = world.ground(wx, wz);
                            if y.is_finite() {
                                let sc_xz = 0.74 + 0.44 * hash_u(seed_a, seed_b, 4) as f32;
                                let sc_y = sc_xz * (0.86 + 0.28 * hash_u(seed_a, seed_b, 5) as f32);
                                let v = 0.84 + 0.22 * hash_u(seed_a, seed_b, 6) as f32;
                                out_plants.push(Plant {
                                    kind: VegKind::Bank(BankForm::Fern),
                                    pos: [wx, y - 0.05, wz],
                                    yaw: hash_u(seed_a, seed_b, 7) * std::f64::consts::TAU,
                                    scale: [sc_xz, sc_y, sc_xz],
                                    rank: hash_u(seed_a, seed_b, 8) as f32,
                                    tint: [v * 0.92, v * 1.04, v * 0.84],
                                    grad: ground_grad(world, wx, wz),
                                    tip: TIP_NONE,
                                });
                                *extra_counts.entry("filbert steps: understory ferns").or_insert(0) += 1;
                            }
                        }
                    }
                    // Deeper terrace slope sword ferns & occasional flowering garden flax (`2.70..5.10 m`)
                    if hash_u(seed_a, seed_b, 19) < 0.46 {
                        let lat2 = 2.70 + 2.35 * hash_u(seed_a, seed_b, 20);
                        let along2 = (hash_u(seed_a, seed_b, 21) - 0.5) * 1.15;
                        let rx2 = base_rx + nx * side * lat2 + tx * along2;
                        let rz2 = base_rz + nz * side * lat2 + tz * along2;
                        if filbert_clear_raw(rx2, rz2, 1.50, 1.10, 0.95) {
                            let (wx, wz) = (rx2 * s, rz2 * s);
                            if in_tile([wx, 0.0, wz], x0, z0, x1, z1)
                                && !world.street.buildings.contains(wx, wz)
                                && world.street.paved_at(wx, wz).is_none()
                            {
                                let y = world.ground(wx, wz);
                                if y.is_finite() {
                                    let pick = hash_u(seed_a, seed_b, 22);
                                    let (kind, sc_xz, sc_y, tint, label) = if pick < 0.72 {
                                        let sc = 0.82 + 0.46 * hash_u(seed_a, seed_b, 23) as f32;
                                        let v = 0.82 + 0.24 * hash_u(seed_a, seed_b, 24) as f32;
                                        (VegKind::Bank(BankForm::Fern), sc, sc * 0.95, [v * 0.90, v * 1.02, v * 0.82], "filbert steps: understory ferns")
                                    } else if pick < 0.88 {
                                        let sc = 0.64 + 0.28 * hash_u(seed_a, seed_b, 23) as f32;
                                        (VegKind::ParkSpecimen(eo_landmarks::vegetation::PARK_FLAX_AGAVE), sc, sc * 0.90, [0.96, 1.00, 0.92], "filbert steps: understory flax")
                                    } else {
                                        let sc = 0.62 + 0.26 * hash_u(seed_a, seed_b, 23) as f32;
                                        (VegKind::ParkSpecimen(eo_landmarks::vegetation::PARK_SHRUB_HEDGE), sc, sc * 0.85, [0.98, 0.96, 0.94], "filbert steps: understory shrubs")
                                    };
                                    out_plants.push(Plant {
                                        kind,
                                        pos: [wx, y - 0.05, wz],
                                        yaw: hash_u(seed_a, seed_b, 25) * std::f64::consts::TAU,
                                        scale: [sc_xz, sc_y, sc_xz],
                                        rank: hash_u(seed_a, seed_b, 26) as f32,
                                        tint,
                                        grad: ground_grad(world, wx, wz),
                                        tip: TIP_NONE,
                                    });
                                    *extra_counts.entry(label).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn cook_embarcadero_tile_ferns(
    world: &PropsWorld,
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    out_plants: &mut Vec<Plant>,
    extra_counts: &mut HashMap<&'static str, usize>,
) {
    let step = 3.2;
    let ix0 = (x0 / step).floor() as i64;
    let ix1 = (x1 / step).ceil() as i64;
    let iz0 = (z0 / step).floor() as i64;
    let iz1 = (z1 / step).ceil() as i64;
    for iz in iz0..iz1 {
        for ix in ix0..ix1 {
            let wx = (ix as f64 + 0.15 + 0.70 * hash_u(ix, iz, 401)) * step;
            let wz = (iz as f64 + 0.15 + 0.70 * hash_u(ix, iz, 402)) * step;
            if !in_tile([wx, 0.0, wz], x0, z0, x1, z1) || hash_u(ix, iz, 403) > 0.34 {
                continue;
            }
            if !embarcadero_garden_margin(world, wx, wz) {
                continue;
            }
            let y = world.ground(wx, wz);
            if !y.is_finite() || y <= eo_water::SEA_LEVEL_Y + 0.5 {
                continue;
            }
            let sc = 0.68 + 0.36 * hash_u(ix, iz, 404) as f32;
            let v = 0.86 + 0.20 * hash_u(ix, iz, 405) as f32;
            out_plants.push(Plant {
                kind: VegKind::Bank(BankForm::Fern),
                pos: [wx, y - 0.05, wz],
                yaw: hash_u(ix, iz, 406) * std::f64::consts::TAU,
                scale: [sc, sc * 0.90, sc],
                rank: hash_u(ix, iz, 407) as f32,
                tint: [v * 0.94, v * 1.03, v * 0.86],
                grad: ground_grad(world, wx, wz),
                tip: TIP_NONE,
            });
            *extra_counts.entry("embarcadero: park border ferns").or_insert(0) += 1;
        }
    }
}

/// Emit surveyed `eo-props::ground_plants` instances (climbing ivy, blooming perennials,
/// succulents, fallen leaf litter, and moss cushions) for one 32 m fine cell.
pub fn cook_fine_cell(
    world: &PropsWorld,
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    day: f64,
    out: &mut Vec<GpuPropInstance>,
    extra_counts: &mut HashMap<&'static str, usize>,
) {
    let corridor_on = eo_landmarks::ground_cover::corridor_grass();
    let in_filbert = fs::tile_intersects(x0, z0, x1, z1);
    let in_emb = corridor_on && embarcadero_understory_intersects(x0, z0, x1, z1);
    if !eo_props::ground_plants::any() || (!in_filbert && !in_emb) {
        return;
    }
    let cooked = eo_props::ground_plants::placement::species_used(eo_props::ground_plants::switches());
    if cooked.is_empty() {
        return;
    }

    if in_filbert {
        let ground = |x: f64, z: f64| world.ground(x, z);
        for gp in fs::ground_plant_placements(&ground) {
            if !in_tile(gp.pos, x0, z0, x1, z1) {
                continue;
            }
            let Some(sp_idx) = eo_props::ground_plants::species::index(gp.species_id) else {
                continue;
            };
            if !cooked.contains(&sp_idx) {
                continue;
            }
            let item = eo_props::ground_plants::GroundPlant {
                species: sp_idx as u16,
                site: if gp.is_ivy {
                    eo_props::ground_plants::Site::Ivy
                } else {
                    eo_props::ground_plants::Site::Kerb
                },
                pos: gp.pos,
                yaw: gp.yaw,
                scale: gp.scale,
                lean: 0.0,
                tint: gp.tint,
                grad: gp.grad,
                seed: gp.seed,
            };
            out.push(ground_plants::instance(&item, day));
            let label = if gp.is_ivy {
                "filbert steps: climbing ivy"
            } else {
                "filbert steps: garden ground plants"
            };
            *extra_counts.entry(label).or_insert(0) += 1;
        }
        if corridor_on {
            cook_filbert_fine_understory(world, x0, z0, x1, z1, day, &cooked, out, extra_counts);
        }
    }
    if in_emb {
        cook_embarcadero_fine_understory(world, x0, z0, x1, z1, day, &cooked, out, extra_counts);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_gp(
    cooked: &[usize],
    species_name: &str,
    site: eo_props::ground_plants::Site,
    pos: [f64; 3],
    yaw: f32,
    scale: [f32; 3],
    tint: [f32; 3],
    grad: [f32; 2],
    seed: u32,
    day: f64,
    out: &mut Vec<GpuPropInstance>,
    extra_counts: &mut HashMap<&'static str, usize>,
    label: &'static str,
) {
    let Some(sp_idx) = eo_props::ground_plants::species::index(species_name) else { return };
    if !cooked.contains(&sp_idx) {
        return;
    }
    let item = eo_props::ground_plants::GroundPlant {
        species: sp_idx as u16,
        site,
        pos,
        yaw,
        scale,
        lean: 0.0,
        tint,
        grad,
        seed,
    };
    out.push(ground_plants::instance(&item, day));
    *extra_counts.entry(label).or_insert(0) += 1;
}

/// (`--corridor-grass`) Enriched shaded stair-edge earth/mulch beds, damp moss cushions,
/// fallen leaf/pine-needle litter, creeping ivy mats, and cottage-garden perennials enveloping
/// Filbert Steps (`flb_01`, `flb_02`, `flb_04`, `flb_05`) with strict tread/cottage clearance.
#[allow(clippy::too_many_arguments)]
fn cook_filbert_fine_understory(
    world: &PropsWorld,
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    day: f64,
    cooked: &[usize],
    out: &mut Vec<GpuPropInstance>,
    extra_counts: &mut HashMap<&'static str, usize>,
) {
    let s = eo_data::groundscale::scale();
    const PERENNIALS: &[&str] = &["agapanthus", "valerian", "salvia", "lavender", "ceanothus", "aeonium", "alyssum", "oxalis", "rosemary"];

    // 1. Shaded stair-edge earth/mulch beds, fallen leaf/pine-needle litter, damp moss & cottage perennials
    for (run_i, poly) in FILBERT_GARDEN_RUNS.iter().enumerate() {
        for (seg_i, w) in poly.windows(2).enumerate() {
            let (ax, az) = (w[0][0], w[0][1]);
            let (bx, bz) = (w[1][0], w[1][1]);
            let len = (bx - ax).hypot(bz - az);
            if len < 0.6 {
                continue;
            }
            let (tx, tz) = ((bx - ax) / len, (bz - az) / len);
            let (nx, nz) = (-tz, tx);
            let run_yaw = tx.atan2(tz) as f32;
            let steps = (len / 0.95).ceil() as i64;
            for si in 0..steps {
                let t = (si as f64 + 0.5) / steps as f64;
                let base_rx = ax + (bx - ax) * t;
                let base_rz = az + (bz - az) * t;
                for (side_i, side) in [-1.0_f64, 1.0_f64].into_iter().enumerate() {
                    let sa = (run_i as i64) * 2027 + (seg_i as i64) * 131 + si;
                    let sb = side_i as i64 * 53 + 7;

                    // 1a. Shaded earth/mulch collar hugging outside the timber stringer/retaining wall (`1.24..1.72 m`)
                    if si % 2 == 0 {
                        let lat_b = 1.28 + 0.42 * hash_u(sa, sb, 101);
                        let rx = base_rx + nx * side * lat_b;
                        let rz = base_rz + nz * side * lat_b;
                        if filbert_clear_raw(rx, rz, 1.20, 0.92, 0.72) {
                            let (wx, wz) = (rx * s, rz * s);
                            if in_tile([wx, 0.0, wz], x0, z0, x1, z1) && !world.street.buildings.contains(wx, wz) && world.street.paved_at(wx, wz).is_none() {
                                let y = world.ground(wx, wz);
                                if y.is_finite() {
                                    let sx = 0.88 + 0.46 * hash_u(sa, sb, 102) as f32;
                                    let sz = 1.35 + 0.72 * hash_u(sa, sb, 103) as f32;
                                    let v = 0.82 + 0.16 * hash_u(sa, sb, 104) as f32;
                                    emit_gp(
                                        cooked,
                                        "bed",
                                        eo_props::ground_plants::Site::Kerb,
                                        [wx, y - 0.015, wz],
                                        run_yaw,
                                        [sx, 0.58, sz],
                                        [v * 0.92, v * 0.86, v * 0.78],
                                        ground_grad(world, wx, wz),
                                        (hash_u(sa, sb, 105) * 100_000.0) as u32,
                                        day,
                                        out,
                                        extra_counts,
                                        "filbert steps: understory earth beds",
                                    );
                                }
                            }
                        }
                    }

                    // 1b. Fallen leaf/pine-needle litter & damp moss cushions (`1.22..2.55 m`)
                    let lat_m = 1.24 + 1.30 * hash_u(sa, sb, 111);
                    let al_m = (hash_u(sa, sb, 112) - 0.5) * 0.72;
                    let rx_m = base_rx + nx * side * lat_m + tx * al_m;
                    let rz_m = base_rz + nz * side * lat_m + tz * al_m;
                    if filbert_clear_raw(rx_m, rz_m, 1.18, 0.88, 0.65) {
                        let (wx, wz) = (rx_m * s, rz_m * s);
                        if in_tile([wx, 0.0, wz], x0, z0, x1, z1) && !world.street.buildings.contains(wx, wz) && world.street.paved_at(wx, wz).is_none() {
                            let y = world.ground(wx, wz);
                            if y.is_finite() {
                                let is_moss = hash_u(sa, sb, 113) < 0.44;
                                let sp_name = if is_moss { "moss" } else { "litter" };
                                let sc = if is_moss { 1.35 + 0.85 * hash_u(sa, sb, 114) as f32 } else { 1.15 + 0.72 * hash_u(sa, sb, 114) as f32 };
                                let stretch = 1.25 + 0.65 * hash_u(sa, sb, 115) as f32;
                                let v = 0.84 + 0.22 * hash_u(sa, sb, 116) as f32;
                                let tint = if is_moss { [v * 0.86, v * 1.02, v * 0.82] } else { [v * 1.04, v * 0.94, v * 0.78] };
                                emit_gp(
                                    cooked,
                                    sp_name,
                                    eo_props::ground_plants::Site::Kerb,
                                    [wx, y + 0.004, wz],
                                    (hash_u(sa, sb, 117) * std::f64::consts::TAU) as f32,
                                    [sc, sc * 0.88, sc * stretch],
                                    tint,
                                    ground_grad(world, wx, wz),
                                    (hash_u(sa, sb, 118) * 100_000.0) as u32,
                                    day,
                                    out,
                                    extra_counts,
                                    if is_moss { "filbert steps: understory moss" } else { "filbert steps: understory leaf litter" },
                                );
                            }
                        }
                    }

                    // 1c. Layered cottage-garden perennials (`1.42..4.60 m` off stair centerline)
                    if hash_u(sa, sb, 121) < 0.76 {
                        let lat_p = 1.44 + 3.10 * hash_u(sa, sb, 122);
                        let al_p = (hash_u(sa, sb, 123) - 0.5) * 0.85;
                        let rx_p = base_rx + nx * side * lat_p + tx * al_p;
                        let rz_p = base_rz + nz * side * lat_p + tz * al_p;
                        if filbert_clear_raw(rx_p, rz_p, 1.36, 0.98, 0.80) {
                            let (wx, wz) = (rx_p * s, rz_p * s);
                            if in_tile([wx, 0.0, wz], x0, z0, x1, z1) && !world.street.buildings.contains(wx, wz) && world.street.paved_at(wx, wz).is_none() {
                                let y = world.ground(wx, wz);
                                if y.is_finite() {
                                    // Group cottage perennials in organic 4 m species drifts
                                    let drift_idx = ((hash_u((rx_p / 3.2).floor() as i64, (rz_p / 3.2).floor() as i64, 124) * PERENNIALS.len() as f64) as usize) % PERENNIALS.len();
                                    let sp_name = if hash_u(sa, sb, 125) < 0.72 {
                                        PERENNIALS[drift_idx]
                                    } else {
                                        PERENNIALS[(drift_idx + 1 + (hash_u(sa, sb, 126) * 3.0) as usize) % PERENNIALS.len()]
                                    };
                                    let sc = match sp_name {
                                        "oxalis" | "alyssum" => 0.95 + 0.52 * hash_u(sa, sb, 127) as f32,
                                        "aeonium" => 0.85 + 0.45 * hash_u(sa, sb, 127) as f32,
                                        "agapanthus" | "valerian" | "salvia" | "lavender" => 0.76 + 0.44 * hash_u(sa, sb, 127) as f32,
                                        _ => 0.70 + 0.40 * hash_u(sa, sb, 127) as f32,
                                    };
                                    let v = 0.88 + 0.22 * hash_u(sa, sb, 128) as f32;
                                    emit_gp(
                                        cooked,
                                        sp_name,
                                        eo_props::ground_plants::Site::Kerb,
                                        [wx, y - 0.01, wz],
                                        (hash_u(sa, sb, 129) * std::f64::consts::TAU) as f32,
                                        [sc, sc * (0.85 + 0.25 * hash_u(sa, sb, 130) as f32), sc],
                                        [v * 0.96, v * 1.02, v * 0.92],
                                        ground_grad(world, wx, wz),
                                        (hash_u(sa, sb, 131) * 100_000.0) as u32,
                                        day,
                                        out,
                                        extra_counts,
                                        "filbert steps: understory perennials",
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Brick path edge moss, oxalis, alyssum & leaf litter softening Grace Marchant Garden walk
    for (seg_i, w) in FILBERT_BRICK_PATH_RAW.windows(2).enumerate() {
        let (ax, az) = (w[0][0], w[0][1]);
        let (bx, bz) = (w[1][0], w[1][1]);
        let len = (bx - ax).hypot(bz - az);
        let (tx, tz) = ((bx - ax) / len.max(1e-6), (bz - az) / len.max(1e-6));
        let (nx, nz) = (-tz, tx);
        let steps = (len / 1.05).ceil() as i64;
        for si in 0..steps {
            let t = (si as f64 + 0.5) / steps as f64;
            for (side_i, side) in [-1.0_f64, 1.0_f64].into_iter().enumerate() {
                let sa = seg_i as i64 * 89 + si;
                let sb = side_i as i64 * 17 + 3;
                let lat = 1.02 + 0.58 * hash_u(sa, sb, 201);
                let rx = ax + (bx - ax) * t + nx * side * lat;
                let rz = az + (bz - az) * t + nz * side * lat;
                if !filbert_clear_raw(rx, rz, 1.35, 0.94, 0.75) {
                    continue;
                }
                let (wx, wz) = (rx * s, rz * s);
                if !in_tile([wx, 0.0, wz], x0, z0, x1, z1) || world.street.buildings.contains(wx, wz) || world.street.paved_at(wx, wz).is_some() {
                    continue;
                }
                let y = world.ground(wx, wz);
                if !y.is_finite() {
                    continue;
                }
                let pick = hash_u(sa, sb, 202);
                let sp_name = if pick < 0.30 {
                    "moss"
                } else if pick < 0.56 {
                    "litter"
                } else if pick < 0.78 {
                    "oxalis"
                } else {
                    "alyssum"
                };
                let sc = 0.95 + 0.55 * hash_u(sa, sb, 203) as f32;
                emit_gp(
                    cooked,
                    sp_name,
                    eo_props::ground_plants::Site::Kerb,
                    [wx, y + 0.002, wz],
                    (hash_u(sa, sb, 204) * std::f64::consts::TAU) as f32,
                    [sc, sc * 0.90, sc * 1.15],
                    [0.94, 1.00, 0.88],
                    ground_grad(world, wx, wz),
                    (hash_u(sa, sb, 205) * 100_000.0) as u32,
                    day,
                    out,
                    extra_counts,
                    "filbert steps: brick path understory",
                );
            }
        }
    }

    // 3. Creeping English ivy mats draping terraced stone retaining walls & fence bases
    for (wi, &(a, b)) in FILBERT_IVY_WALLS_RAW.iter().enumerate() {
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let (tx, tz) = ((b[0] - a[0]) / len.max(1e-6), (b[1] - a[1]) / len.max(1e-6));
        let (nx, nz) = (-tz, tx);
        let wall_yaw = nx.atan2(nz) as f32;
        let steps = (len / 1.40).ceil() as i64;
        for si in 0..steps {
            let t = (si as f64 + 0.5) / steps as f64;
            let sa = wi as i64 * 151 + si;
            if hash_u(sa, 301, 302) > 0.72 {
                continue;
            }
            let rx = a[0] + (b[0] - a[0]) * t + nx * 0.16;
            let rz = a[1] + (b[1] - a[1]) * t + nz * 0.16;
            if !filbert_clear_raw(rx, rz, 1.32, 0.92, 0.65) {
                continue;
            }
            let (wx, wz) = (rx * s, rz * s);
            if !in_tile([wx, 0.0, wz], x0, z0, x1, z1) || world.street.buildings.contains(wx, wz) || world.street.paved_at(wx, wz).is_some() {
                continue;
            }
            let y = world.ground(wx, wz);
            if !y.is_finite() {
                continue;
            }
            let sc = 0.78 + 0.48 * hash_u(sa, 303, 304) as f32;
            let sy = sc * (0.72 + 0.42 * hash_u(sa, 305, 306) as f32);
            let v = 0.84 + 0.20 * hash_u(sa, 307, 308) as f32;
            emit_gp(
                cooked,
                "ivy",
                eo_props::ground_plants::Site::Ivy,
                [wx, y - 0.04, wz],
                wall_yaw,
                [sc, sy, sc],
                [v * 0.88, v * 1.00, v * 0.84],
                [0.0, 0.0],
                (hash_u(sa, 309, 310) * 100_000.0) as u32,
                day,
                out,
                extra_counts,
                "filbert steps: understory ivy",
            );
        }
    }
}

/// (`--corridor-grass`) Embarcadero vegetated park-border understory (Sue Bierman Park &
/// Embarcadero park grass edges): bark-mulch collars, leaf litter, moss, and coastal border
/// perennials strictly off paved Ferry Plaza / Pier 7 / sidewalks / roadways.
#[allow(clippy::too_many_arguments)]
fn cook_embarcadero_fine_understory(
    world: &PropsWorld,
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    day: f64,
    cooked: &[usize],
    out: &mut Vec<GpuPropInstance>,
    extra_counts: &mut HashMap<&'static str, usize>,
) {
    const EMB_PLANTS: &[&str] = &["agapanthus", "rosemary", "lavender", "salvia", "alyssum", "oxalis", "litter", "moss"];
    let step = 1.65;
    let ix0 = (x0 / step).floor() as i64;
    let ix1 = (x1 / step).ceil() as i64;
    let iz0 = (z0 / step).floor() as i64;
    let iz1 = (z1 / step).ceil() as i64;
    for iz in iz0..iz1 {
        for ix in ix0..ix1 {
            let wx = (ix as f64 + 0.14 + 0.72 * hash_u(ix, iz, 501)) * step;
            let wz = (iz as f64 + 0.14 + 0.72 * hash_u(ix, iz, 502)) * step;
            if !in_tile([wx, 0.0, wz], x0, z0, x1, z1) || hash_u(ix, iz, 503) > 0.56 {
                continue;
            }
            if !embarcadero_garden_margin(world, wx, wz) {
                continue;
            }
            let y = world.ground(wx, wz);
            if !y.is_finite() || y <= eo_water::SEA_LEVEL_Y + 0.5 {
                continue;
            }
            let pick = (hash_u(ix, iz, 504) * EMB_PLANTS.len() as f64) as usize % EMB_PLANTS.len();
            let sp_name = EMB_PLANTS[pick];
            let flat = matches!(sp_name, "litter" | "moss");
            let sc = if flat {
                1.20 + 0.70 * hash_u(ix, iz, 505) as f32
            } else {
                0.70 + 0.42 * hash_u(ix, iz, 505) as f32
            };
            let v = 0.88 + 0.20 * hash_u(ix, iz, 506) as f32;
            emit_gp(
                cooked,
                sp_name,
                eo_props::ground_plants::Site::Kerb,
                [wx, y + if flat { 0.003 } else { -0.01 }, wz],
                (hash_u(ix, iz, 507) * std::f64::consts::TAU) as f32,
                [sc, sc * 0.88, sc * if flat { 1.35 } else { 1.0 }],
                [v * 0.96, v * 1.00, v * 0.90],
                ground_grad(world, wx, wz),
                (hash_u(ix, iz, 508) * 100_000.0) as u32,
                day,
                out,
                extra_counts,
                "embarcadero: park border understory",
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_tile_owns_half_open_bounds_without_border_duplicates() {
        assert!(in_tile([1280.0, 20.0, -2688.0], 1280.0, -2688.0, 1408.0, -2560.0));
        assert!(!in_tile([1408.0, 20.0, -2688.0], 1280.0, -2688.0, 1408.0, -2560.0));
        assert!(!in_tile([1280.0, 20.0, -2560.0], 1280.0, -2688.0, 1408.0, -2560.0));
    }

    #[test]
    fn filbert_understory_clearance_protects_all_stair_treads_brick_path_and_cottages() {
        // Stair centerlines (wooden climb, Napier boardwalk, upper concrete 72-step flight) must be blocked
        assert!(!filbert_clear_raw(1366.0, -2664.0, 1.18, 0.88, 0.65), "wooden stair tread center");
        assert!(!filbert_clear_raw(1355.0, -2662.6, 1.18, 0.88, 0.65), "mid-climb wooden tread");
        assert!(!filbert_clear_raw(1271.2, -2645.7, 1.18, 0.88, 0.65), "upper concrete stair tread");
        assert!(!filbert_clear_raw(1372.6, -2668.2, 1.18, 0.88, 0.65), "Napier Lane boardwalk");
        // Brick path & cottage footprints must be blocked
        assert!(!filbert_clear_raw(1349.0, -2655.8, 1.18, 0.88, 0.65), "Grace Marchant brick path");
        assert!(!filbert_clear_raw(1363.2, -2667.9, 1.18, 0.88, 0.65), "cottage #224 interior");
        // Shaded soil bank ~2.2 m south of wooden steps & away from cottages/brick path is clear
        assert!(filbert_clear_raw(1345.0, -2658.4, 1.38, 0.98, 0.80), "garden bank outside stair clear width");
    }

    #[test]
    fn embarcadero_understory_envelope_covers_sue_bierman_and_leaves_far_tiles_alone() {
        let s = eo_data::groundscale::scale();
        assert!(embarcadero_understory_intersects(2000.0 * s, -2030.0 * s, 2128.0 * s, -1902.0 * s));
        assert!(!embarcadero_understory_intersects(0.0, 0.0, 128.0 * s, 128.0 * s));
    }
}
