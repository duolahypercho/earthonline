//! (measuring only) What one kind of plant costs, in the running game.
//!
//! Two lab toggles, each the sum of the bits below: `prop_hide` leaves those kinds out of
//! every view, `prop_uncast` keeps them in the picture and takes them out of the sun's
//! shadow maps. Both rewrite the culling's model table (a kind's draw range or its cascade
//! count becomes 0), so no shader and no pipeline differs between the sides of a comparison.
//! The picture is then wrong. With neither set the table is never written again.
//!
//! What each leaves alone: the ray structures, the distant trees' pictures
//! (`tree_impostors.rs`), the lawn's blades and the ground cover have passes of their own.

use crate::props_lib::GpuPropModel;
use crate::props_lib2::{self as lib, ground_plant_models as gp, switchback_plants, vegetation_models as veg};
use std::sync::Mutex;

/// Street trees: the ez-tree species and palms, the arbor and the survey models.
pub const STREET_TREES: u32 = 1;
/// The coastal and park woods, the park's specimens and the yards' trees.
pub const WOODS: u32 = 1 << 1;
/// Shrubs, hedges, garden plants and the street's ground plants.
pub const SHRUBS: u32 = 1 << 2;
/// Grass, tufts, flowers, meadow and lawn patches.
pub const GRASS: u32 = 1 << 3;
/// Everything else in the props' library: poles, signs, boats, rocks, yard things.
pub const OTHER: u32 = 1 << 4;

/// The one kind a render model id belongs to.
pub fn kind(model: u32) -> u32 {
    let within = |first: u32, n: u32| (first..first + n).contains(&model);
    if matches!(model, 6 | 7) || within(lib::TREE_BASE, lib::MAX_TREE_SPECIES) || model >= lib::arbor_models::ARBOR_BASE {
        STREET_TREES
    } else if within(veg::V_TREE, veg::V_TREES) || within(veg::V_GARDEN_TREE, veg::V_GARDEN_TREES)
        || within(veg::V_SPECIMEN, veg::V_SPECIMENS) || within(veg::V_FORK, veg::V_FORKS)
    {
        WOODS
    } else if within(veg::V_SHRUB, 2) || within(veg::V_GARDEN, veg::V_GARDEN_SHRUBS) || within(veg::V_BANK, 4)
        || within(gp::GROUND_PLANT_BASE, gp::COUNT) || within(lib::BEDDING_BASE, 3) || within(lib::MONKEYFLOWER_BASE, 3)
        || within(lib::TEA_TREE_BASE, 5) || within(lib::VERGE_LIFE_BASE, lib::CHAIN_LINK_BASE - lib::VERGE_LIFE_BASE)
        || within(lib::SWITCHBACK_PLANT_BASE, switchback_plants::COUNT)
    {
        SHRUBS
    } else if within(veg::V_GRASS, 4) || within(veg::V_MEADOW, veg::V_MEADOWS) || model == veg::V_LAWN
        || model == lib::CUT_TURF || within(lib::WORN_TURF_BASE, 5)
    {
        GRASS
    } else {
        OTHER
    }
}

/// `models` with the kinds of `hide` never drawn and those of `uncast` never in a sun cascade.
fn without(models: &[GpuPropModel], hide: u32, uncast: u32) -> Vec<GpuPropModel> {
    models.iter().enumerate().map(|(id, m)| {
        let (k, mut m) = (kind(id as u32), *m);
        if hide & k != 0 {
            m.lod[3] = 0.0; // props_cull.wgsl returns at once past `lod.w`
        }
        if uncast & k != 0 {
            m.cast[0] = 0;
            m.cast[1] &= !lib::CAST_PLANT; // else its height lets it into the near cascade
        }
        m
    }).collect()
}

/// The table as it was loaded, and what the buffer now leaves out.
pub(crate) struct Kinds {
    models: Vec<GpuPropModel>,
    now: Mutex<(u32, u32)>,
}

impl Kinds {
    pub(crate) fn new(models: &[GpuPropModel]) -> Self {
        Self { models: models.to_vec(), now: Mutex::new((0, 0)) }
    }

    /// Once a frame, before the culling: write the table again when a toggle changed.
    pub(crate) fn update(&self, queue: &wgpu::Queue, buffer: &wgpu::Buffer) {
        let ask = (crate::lab::toggle_u32("prop_hide", 0), crate::lab::toggle_u32("prop_uncast", 0));
        let mut now = self.now.lock().unwrap_or_else(|e| e.into_inner());
        if *now != ask {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&without(&self.models, ask.0, ask.1)));
            *now = ask;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kind_is_taken_out_and_the_others_stay_as_loaded() {
        let n = lib::SURVEY_BASE as usize + 4;
        let models: Vec<GpuPropModel> = (0..n).map(|i| GpuPropModel {
            meshes: [i as u32; 4], lod: [10.0, 20.0, 5.0, 300.0], center: [0.0; 3], radius: 1.0,
            cast: [3, lib::CAST_PLANT | 1 << 20, 0, 1],
        }).collect();
        let bytes = |m: &[GpuPropModel]| bytemuck::cast_slice::<_, u8>(m).to_vec();
        assert_eq!(bytes(&without(&models, 0, 0)), bytes(&models), "nothing asked, nothing changed");
        for bit in [STREET_TREES, WOODS, SHRUBS, GRASS, OTHER] {
            let (hidden, uncast) = (without(&models, bit, 0), without(&models, 0, bit));
            let mut seen = 0;
            for id in 0..n {
                let mine = kind(id as u32) == bit;
                seen += mine as usize;
                assert_eq!(hidden[id].lod[3] == 0.0, mine, "model {id}, hide {bit}");
                assert_eq!(uncast[id].cast[0] == 0 && uncast[id].cast[1] == 1 << 20, mine, "model {id}, uncast {bit}");
                if !mine {
                    assert_eq!(bytes(&hidden[id..id + 1]), bytes(&models[id..id + 1]));
                    assert_eq!(bytes(&uncast[id..id + 1]), bytes(&models[id..id + 1]));
                }
            }
            assert!(seen > 0, "no model of kind {bit}");
        }
        assert_eq!(kind(lib::SURVEY_BASE), STREET_TREES);
        assert_eq!(kind(gp::GROUND_PLANT_BASE), SHRUBS);
        assert_eq!(kind(lib::BOAT_BASE), OTHER);
        assert_eq!(kind(veg::V_ROCK), OTHER);
    }
}
