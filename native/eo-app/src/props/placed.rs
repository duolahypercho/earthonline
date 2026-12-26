//! Plants and planters placed by hand (the live editor's `plant/` and `planter/`
//! objects). They are prop instances in the same arena the city's tiles use, with
//! the same models, so they are drawn, cast, traced and lit by the same passes.
//! One block of the arena holds them all; it is taken when the first is placed
//! and given back when the last is removed.

use super::*;
use eo_render::props::{VARIANT_SHELTERED, VARIANT_WHOLE};
use eo_render::impostor_bake::Layout;
use eo_render::tree_impostors::{Pictured, plant_pictures};
use std::collections::BTreeMap;
use eo_render::veg_family::{VegFamily, catalog::PlantModel, family_of};

/// One placed object, resolved: where it stands and which model draws it.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    pub model: u32,
    /// Its foot (local metres).
    pub pos: [f32; 3],
    /// Radians about +y.
    pub yaw: f32,
    pub scale: f32,
    /// The instance scale of its scale 1 (`PlantModel::unit`).
    pub unit: [f32; 3],
    /// Its species' linear leaf tint (`PlantModel::tint`).
    pub tint: [f32; 3],
    /// Under a roof: the wind does not move it.
    pub sheltered: bool,
}

impl Placement {
    pub fn of(plant: &PlantModel, pos: [f32; 3], yaw: f32, scale: f32, sheltered: bool) -> Self {
        Self { model: plant.model, pos, yaw, scale, unit: plant.unit, tint: plant.tint, sheltered }
    }

    /// The instance, its words as the city's own planting writes them for this model.
    pub fn instance(&self) -> GpuPropInstance {
        use eo_render::props_lib2::{BEDDING_BASE, SURVEY_BASE, YARD_ITEM_BASE, ground_plant_models::GROUND_PLANT_BASE, yard_items};
        let tree = matches!(family_of(self.model), Some(VegFamily::StreetTree | VegFamily::StreetPalm)) || self.model >= SURVEY_BASE;
        let planter = (YARD_ITEM_BASE..YARD_ITEM_BASE + yard_items::COUNT).contains(&self.model);
        let lamp = if tree || planter {
            0
        } else if (GROUND_PLANT_BASE..BEDDING_BASE).contains(&self.model) {
            vegetation::pack_tint(self.tint) & 0x00ff_ffff // (the top byte is its lean: none)
        } else {
            vegetation::pack_tint(self.tint) // (the top byte 255: no grass tip)
        };
        GpuPropInstance {
            pos: self.pos,
            yaw: self.yaw,
            scale: self.unit.map(|u| u * self.scale),
            model: self.model,
            variant: VARIANT_WHOLE | if self.sheltered { VARIANT_SHELTERED } else { 0 },
            lamp,
            slope: 0.0,
            pad: 0,
        }
    }
}

/// What the arena holds of them.
pub(super) struct Placed {
    want: Vec<GpuPropInstance>,
    dirty: bool,
    /// The arena block (first slot, slots); no slots when nothing is placed.
    pub(super) block: (u32, u32),
    pub(super) bounds: Option<eo_render::props::PropRegion>,
    pub(super) rt: Vec<eo_render::rt_scene::RtPropInstance>,
    /// Per `rt` entry, the arena slot whose wind the traced leaves follow (u32::MAX: still).
    pub(super) rt_slots: Vec<u32>,
    /// (`--plant-pictures`) the far pictures the placed ones may take.
    pub(super) pictures: Option<Pictures>,
}

/// A plant's own picture: its layer, its form's top and reach (m), where its mesh ends (m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PlantForm {
    layer: u32,
    dims: [f32; 2],
    draw_m: f32,
}

/// (`--plant-pictures`) What a placed tree or plant can hand over to.
pub(super) struct Pictures {
    /// The plants' set from the library's build thread.
    set: Option<Receiver<plant_pictures::PlantSet>>,
    /// The trees' set: its layout and each form's top and reach.
    layout: Layout,
    dims: Vec<[f32; 2]>,
    plants: BTreeMap<u32, PlantForm>,
    /// The trees' and the plants' layers written, when the records were last made.
    up: [bool; 2],
}

impl Pictures {
    pub(super) fn new(set: Receiver<plant_pictures::PlantSet>, layout: Layout, dims: Vec<[f32; 2]>) -> Self {
        Self { set: Some(set), layout, dims, plants: BTreeMap::new(), up: [false; 2] }
    }
}

/// The pictures' records of `slots`, and the instances that have one let go of
/// their plants' "no camera end" (`VARIANT_WHOLE`), so the cull ends the mesh
/// where the picture takes over. `up`: the trees' and the plants' layers are
/// written; a set that is not leaves its instances as they were.
fn picture(slots: &mut [GpuPropInstance], layout: &Layout, dims: &[[f32; 2]], plants: &BTreeMap<u32, PlantForm>, up: [bool; 2]) -> Vec<Pictured> {
    let mut out = vec![];
    for i in slots.iter_mut().filter(|i| i.model != u32::MAX) {
        let tree = plant_pictures::tree_form(layout, i.model).filter(|_| up[0]).and_then(|l| Some((l, *dims.get(l as usize)?)));
        let (layer, dims, plant, band) = if let Some((layer, dims)) = tree {
            (layer, dims, false, None)
        } else if let Some(f) = plants.get(&i.model).filter(|_| up[1]) {
            (f.layer, f.dims, true, Some(plant_pictures::band(f.draw_m)))
        } else {
            continue;
        };
        i.variant &= !VARIANT_WHOLE;
        let tint = if plant { i.lamp } else { 0 };
        let tree = eo_render::hlod_trees::FarTree::impostor(i.pos, i.yaw, i.scale, layer, dims, 0.0, tint);
        out.push(Pictured { tree, plant, band });
    }
    out
}

/// Slots are taken in steps of this many, so adding one does not move the block.
const BLOCK_STEP: u32 = 32;

impl Default for Placed {
    fn default() -> Self {
        Self { want: vec![], dirty: false, block: (0, 0), bounds: None, rt: vec![], rt_slots: vec![], pictures: None }
    }
}

impl Placed {
    pub(super) fn set(&mut self, placements: &[Placement]) {
        let want: Vec<GpuPropInstance> = placements.iter().map(Placement::instance).collect();
        if want != self.want {
            self.want = want;
            self.dirty = true;
        }
    }

    /// (`--plant-pictures`) Take the plants' set when it comes and hand it to the far layer;
    /// once layers are newly written, the placed block is made again with its pictures.
    fn pump_pictures(&mut self, ctx: &GpuContext, renderer: &Renderer) {
        let Some(p) = &mut self.pictures else { return };
        let Some(far) = renderer.hlod_trees.get().and_then(|t| t.impostors()) else { return };
        if far.ready()
            && let Some(rx) = &p.set
        {
            match rx.try_recv() {
                Ok(set) => {
                    eprintln!("plant pictures: {} plants {} in {:.0} ms", set.forms.len(), if set.from_cache { "from cache" } else { "baked" }, set.millis);
                    p.plants = set.candidates.iter().zip(&set.forms).enumerate().map(|(k, (c, f))| (c.model, PlantForm { layer: k as u32, dims: [f.info.top, f.info.reach], draw_m: c.draw_m })).collect();
                    let bytes = far.supply_plants(&ctx.device, set);
                    eprintln!("plant pictures: {:.1} MB of layers", bytes as f64 / 1048576.0);
                    p.set = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => p.set = None,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        let up = [far.ready(), far.plants_ready()];
        if up != p.up {
            p.up = up;
            self.dirty = true;
        }
    }

    /// Bring the arena up to date: the block's bytes to write (at its first slot),
    /// the block to blank first (when it moved or was given back), or None when
    /// nothing changed.
    pub(super) fn update(&mut self, alloc: &mut eo_render::kit::RangeAlloc) -> Option<Result<Writes, &'static str>> {
        if !self.dirty {
            return None;
        }
        let n = self.want.len() as u32;
        let size = n.div_ceil(BLOCK_STEP) * BLOCK_STEP;
        let mut blank = None;
        if size != self.block.1 {
            let new = if size == 0 { Some(0) } else { alloc.alloc(size) };
            let Some(new) = new else {
                return Some(Err("props: instance arena full (placed plants)"));
            };
            if self.block.1 > 0 {
                alloc.free(self.block.0, self.block.1);
                blank = Some((self.block.0, vec![EMPTY; self.block.1 as usize]));
            }
            self.block = (new, size);
        }
        self.dirty = false;
        let mut slots = self.want.clone();
        let pictured = self.pictures.as_ref().map(|p| picture(&mut slots, &p.layout, &p.dims, &p.plants, p.up));
        slots.resize(size as usize, EMPTY);
        self.bounds = eo_render::props::PropRegion::from_instances(&self.want);
        let mut wind = vec![];
        (self.rt, _) = tile_rt_sources(&self.want, (0, 0), 0, self.block.0, None, Some(&mut wind));
        // (`wind` has one entry per traced instance, in `rt`'s order)
        let mut traced = self.want.iter().filter(|p| eo_render::rt_leaf::is_traced_instance(p.model));
        for slot in &mut wind {
            if traced.next().is_some_and(|p| p.variant & VARIANT_SHELTERED != 0) {
                *slot = u32::MAX;
            }
        }
        self.rt_slots = wind;
        Some(Ok(Writes { blank, block: (self.block.0, slots), pictured }))
    }
}

pub(super) struct Writes {
    pub(super) blank: Option<(u32, Vec<GpuPropInstance>)>,
    pub(super) block: (u32, Vec<GpuPropInstance>),
    /// (`--plant-pictures`) the whole set of pictured records; None without the switch.
    pub(super) pictured: Option<Vec<Pictured>>,
}

impl PropsRuntime {
    /// The plants and planters the loaded library holds; None until it is loaded
    /// (and with `--no-props`).
    pub fn plants(&self) -> Option<Arc<Vec<PlantModel>>> {
        self.plants.clone()
    }

    /// The placed plants as they stand now (the whole set each time; the next
    /// `pump` writes it if it changed).
    pub fn set_placed(&mut self, placements: &[Placement]) {
        self.placed.set(placements);
    }

    /// From `pump`: write the placed plants' block when the set changed.
    pub(super) fn pump_placed(&mut self, ctx: &GpuContext, renderer: &Renderer) {
        self.placed.pump_pictures(ctx, renderer);
        match self.placed.update(&mut self.alloc) {
            None => {}
            Some(Err(e)) => {
                if self.errors.last().is_none_or(|last| last != e) {
                    self.errors.push(e.into());
                }
            }
            Some(Ok(w)) => {
                let stride = size_of::<GpuPropInstance>() as u64;
                for (at, slots) in w.blank.iter().chain([&w.block]) {
                    if !slots.is_empty() {
                        renderer.write(&ctx.queue, Target::PropInstances, u64::from(*at) * stride, bytemuck::cast_slice(slots));
                    }
                }
                if let (Some(list), Some(far)) = (&w.pictured, renderer.hlod_trees.get().and_then(|t| t.impostors())) {
                    far.set_pictured(&ctx.device, &ctx.queue, list);
                }
                self.rt_props_dirty = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plant(model: u32) -> PlantModel {
        PlantModel { asset: "plant/x".into(), label: "x".into(), model, unit: [1.0; 3], height_m: 2.0, crown_m: [1.0, 1.0], far_picture: false, draw_distance_m: 300.0, soil_m: None, soil_shape: None, tint: [1.0; 3], species: None }
    }

    /// (`--tree-forms`) every shape is stored in one box, so a tree is drawn at its own width
    /// and height, whatever single scale it is given.
    #[test]
    fn a_placed_tree_keeps_its_shapes_own_proportions() {
        let tree = PlantModel { unit: [1.5, 0.8, 1.5], ..plant(eo_render::props_lib2::SURVEY_BASE) };
        assert_eq!(Placement::of(&tree, [0.0; 3], 0.0, 2.0, false).instance().scale, [3.0, 1.6, 3.0]);
    }

    /// (`--plant-pictures`) a tree of the trees' set and a plant of its own give up "whole"
    /// only once their layers are written; anything else stays as it was.
    #[test]
    fn a_pictured_plant_hands_over_and_the_rest_stay_whole() {
        let layout = Layout { street: 1, coastal: 0, arbor: 0, photoreal: false, geometry: 0 };
        let dims = [[10.0, 3.0]];
        let shrub = eo_render::props_lib2::vegetation_models::V_GARDEN;
        let plants = BTreeMap::from([(shrub, PlantForm { layer: 0, dims: [1.5, 0.8], draw_m: 100.0 })]);
        let of = |model, sheltered| Placement::of(&plant(model), [1.0, 0.0, 2.0], 0.5, 2.0, sheltered).instance();
        let all = [of(eo_render::props_lib2::TREE_BASE, false), of(shrub, true), of(shrub + 1, false)];
        let mut slots = all;
        assert!(picture(&mut slots, &layout, &dims, &plants, [false; 2]).is_empty());
        assert_eq!(slots, all);
        let got = picture(&mut slots, &layout, &dims, &plants, [true; 2]);
        assert_eq!((slots[0].variant, slots[1].variant, slots[2].variant), (0, VARIANT_SHELTERED, VARIANT_WHOLE));
        assert_eq!((got[0].plant, got[0].band, got[1].plant), (false, None, true));
        assert_eq!(got[1].band, Some(plant_pictures::band(100.0)));
        assert_eq!((got[0].tree.height, got[0].tree.crown, got[0].tree.tint), (20.0, 6.0, 0));
        assert_eq!((got[1].tree.height, got[1].tree.crown, got[1].tree.tint), (3.0, 1.6, all[1].lamp));
        assert_eq!(got.len(), 2);
    }

    #[test]
    fn a_placed_plant_is_one_instance_and_leaving_frees_its_slots() {
        let oak = plant(eo_render::props_lib2::TREE_BASE);
        let box_ = plant(eo_render::props_lib2::vegetation_models::V_GARDEN + 1);
        let mut alloc = eo_render::kit::RangeAlloc::new(128);
        let mut placed = Placed::default();
        placed.set(&[]);
        assert!(placed.update(&mut alloc).is_none(), "nothing placed takes nothing");

        placed.set(&[Placement::of(&oak, [1.0, 2.0, 3.0], 0.5, 1.25, false), Placement::of(&box_, [4.0, 0.0, 0.0], 0.0, 0.5, true)]);
        let w = placed.update(&mut alloc).unwrap().unwrap();
        assert_eq!(placed.block, (0, BLOCK_STEP));
        let live: Vec<_> = w.block.1.iter().filter(|i| i.model != u32::MAX).collect();
        assert_eq!(live.len(), 2);
        assert_eq!((live[0].model, live[0].pos, live[0].scale, live[0].yaw), (oak.model, [1.0, 2.0, 3.0], [1.25; 3], 0.5));
        assert_eq!((live[0].lamp, live[0].pad, live[0].variant), (0, 0, VARIANT_WHOLE));
        assert_eq!(live[1].variant, VARIANT_WHOLE | VARIANT_SHELTERED);
        assert_eq!(live[1].lamp >> 24, 255);
        // the sheltered one is traced still
        assert_eq!((placed.rt.len(), placed.rt_slots.clone()), (2, vec![0, u32::MAX]));
        placed.set(&[Placement::of(&oak, [1.0, 2.0, 3.0], 0.5, 1.25, false), Placement::of(&box_, [4.0, 0.0, 0.0], 0.0, 0.5, true)]);
        assert!(placed.update(&mut alloc).is_none(), "the same set is not written again");

        placed.set(&[]);
        let w = placed.update(&mut alloc).unwrap().unwrap();
        assert!(w.blank.is_some_and(|(at, s)| at == 0 && s.iter().all(|i| *i == EMPTY) && s.len() == BLOCK_STEP as usize));
        assert!(placed.block.1 == 0 && placed.rt.is_empty() && placed.bounds.is_none());
        assert_eq!(alloc.alloc(128), Some(0), "the whole arena is free again");
    }
}
