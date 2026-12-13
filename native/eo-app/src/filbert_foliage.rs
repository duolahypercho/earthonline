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
use eo_landmarks::vegetation::{Kind as VegKind, Plant, TIP_NONE};
use eo_props::{Live, Model, Prop, PropsWorld};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib2::vegetation_models as vm;

use crate::props::{ground_plants, vegetation};

#[inline]
fn in_tile(pos: [f64; 3], x0: f64, z0: f64, x1: f64, z1: f64) -> bool {
    pos[0] >= x0 && pos[0] < x1 && pos[2] >= z0 && pos[2] < z1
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
    if !fs::tile_intersects(x0, z0, x1, z1) {
        return;
    }

    let ground = |x: f64, z: f64| world.ground(x, z);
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
    if !eo_props::ground_plants::any() || !fs::tile_intersects(x0, z0, x1, z1) {
        return;
    }
    let cooked = eo_props::ground_plants::placement::species_used(eo_props::ground_plants::switches());
    if cooked.is_empty() {
        return;
    }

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
}
