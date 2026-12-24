//! (`--planet-trees`) A regional cut's mapped trees, drawn by the props
//! system over the library the city uses: its levels, plant pages, wind and
//! shaders, and the frame's sun and sky. The instances are in the cut's own
//! tangent frame and are written when the cut is first drawn.
//!
//! The city's own instances stay in its `PropsGpu`; this is a second one with
//! its own instance buffer. It casts into no sun cascade (the regional view
//! has none) and has no traced or impostor form.

use super::{Draw, Scene};
use crate::props::{EMPTY, GpuPropInstance, PropsGpu, PropsInit};
use crate::props_lib::{NONE, PropLibrary};
use crate::{FrameCameras, Renderer};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static WANTED: AtomicBool = AtomicBool::new(false);

/// Set by the launch switch before the props library builds.
pub fn set_trees_wanted(on: bool) {
    WANTED.store(on, Ordering::Relaxed);
}

pub fn trees_wanted() -> bool {
    WANTED.load(Ordering::Relaxed)
}

/// One tree of a cut, in the cut's frame (x east, y up, z south).
#[derive(Clone, Debug, PartialEq)]
pub struct Plant {
    pub pos: [f32; 3],
    pub yaw: f32,
    pub height_m: f32,
    pub crown_m: f32,
    pub variant: u32,
    /// A species-table row with a survey model.
    pub survey_row: Option<usize>,
    /// The street form used without that model, or `palm`.
    pub street: String,
}

/// A model's id and its native height and crown radius (m).
type Form = (u32, [f32; 2]);

/// What the loaded library holds.
#[derive(Default)]
pub(crate) struct Forms {
    /// Species-table row to survey model, where the library cooked it.
    survey: BTreeMap<usize, u32>,
    street: BTreeMap<String, Form>,
    palm: Option<Form>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Used {
    Survey,
    Street,
    Palm,
}

/// The height and crown radius of a model's finest level.
fn extent(lib: &PropLibrary, model: u32) -> Option<[f32; 2]> {
    let mesh = *lib.meshes.get(lib.models.get(model as usize)?.meshes[0] as usize)?;
    let (mut top, mut reach) = (0.0f32, 0.0f32);
    for range in [mesh.first..mesh.first + mesh.count, mesh.cut_first..mesh.cut_first + mesh.cut_count] {
        for &i in lib.indices.get(range.start as usize..range.end as usize)? {
            // a mesh's indices count from its own first vertex.
            let [x, y, z] = lib.vertices.get(usize::try_from(i64::from(mesh.base_vertex) + i64::from(i)).ok()?)?.pos;
            top = top.max(y);
            reach = reach.max(x.hypot(z));
        }
    }
    (top > 0.0 && reach > 0.0).then_some([top, reach])
}

impl Forms {
    fn of(lib: &PropLibrary) -> Self {
        let held = |id: u32| lib.models.get(id as usize).is_some_and(|m| m.meshes[0] != NONE);
        let table = eo_props::arbor::species::SpeciesTable::get();
        let survey = table.map_or(0, |t| t.rows.len());
        let survey = (0..survey)
            .filter_map(|row| {
                let id = crate::props_lib2::SURVEY_BASE + eo_props::survey_models::index(row)? as u32;
                held(id).then_some((row, id))
            })
            .collect();
        let street = lib
            .tree_species
            .iter()
            .zip(&lib.tree_dims)
            .enumerate()
            .filter_map(|(i, (name, &dims))| {
                let id = crate::props_lib2::TREE_BASE + i as u32;
                held(id).then(|| (name.clone(), (id, dims)))
            })
            .collect();
        let palm = eo_props::Model::Palm as u32;
        let palm = extent(lib, palm).map(|d| (palm, d));
        Forms { survey, street, palm }
    }

    /// The instance that draws a plant at its own height and crown.
    pub(crate) fn instance(&self, p: &Plant) -> Option<(GpuPropInstance, Used)> {
        let sized = |height: f32, width: f32| [p.crown_m / width, p.height_m / height, p.crown_m / width];
        let (model, scale, used) = if let Some(&model) = p.survey_row.and_then(|r| self.survey.get(&r)) {
            use eo_props::survey_models::{HEIGHT, WIDTH};
            (model, sized(HEIGHT, WIDTH), Used::Survey)
        } else {
            let (form, used) = if p.street == "palm" {
                (self.palm, Used::Palm)
            } else {
                (self.street.get(&p.street).copied(), Used::Street)
            };
            let (model, [height, reach]) = form?;
            (model, sized(height, 2.0 * reach), used)
        };
        let ok = scale.iter().all(|s| s.is_finite() && *s > 0.0) && p.pos.iter().all(|v| v.is_finite());
        ok.then_some((GpuPropInstance { pos: p.pos, yaw: p.yaw, scale, model, variant: p.variant, ..Default::default() }, used))
    }
}

pub struct PlantLibrary {
    props: PropsGpu,
    forms: Forms,
    /// Instances written for the cut drawn now, by what drew them.
    used: [AtomicU32; 4],
}

impl PlantLibrary {
    pub fn new(init: &PropsInit, lib: &PropLibrary) -> anyhow::Result<Self> {
        Ok(Self { props: PropsGpu::new_regional(init, lib)?, forms: Forms::of(lib), used: Default::default() })
    }

    /// The city's feature bits (wind among them).
    pub fn set_features(&self, features: u32) {
        self.props.set_features(features);
    }

    fn write(&self, queue: &wgpu::Queue, plants: &[Plant], previous: u32) {
        let mut used = [0u32; 4];
        let mut rows = Vec::with_capacity(plants.len());
        for p in plants.iter().take(crate::props::INSTANCE_CAPACITY as usize) {
            match self.forms.instance(p) {
                Some((row, by)) => {
                    used[by as usize] += 1;
                    rows.push(row);
                }
                None => used[3] += 1,
            }
        }
        let count = rows.len() as u32;
        rows.resize(rows.len().max(previous as usize), EMPTY);
        if !rows.is_empty() {
            queue.write_buffer(self.props.instance_buffer(), 0, bytemuck::cast_slice(&rows));
        }
        self.props.set_high_water(count);
        for (slot, n) in self.used.iter().zip(used) {
            slot.store(n, Ordering::Relaxed);
        }
    }
}

impl Scene {
    /// The cut's trees, with the counts of what the map held and what was
    /// left out.
    pub fn with_plants(mut self, plants: Vec<Plant>, report: serde_json::Value) -> Self {
        self.plants = plants;
        self.plant_report = Some(report);
        self
    }

    pub fn plants(&self) -> &[Plant] {
        &self.plants
    }
}

impl Draw {
    fn plants<'a>(&self, r: &'a Renderer) -> Option<&'a PlantLibrary> {
        (!self.space && !self._scene.plants.is_empty()).then(|| r.planet_plants.get().map(|p| &**p))?
    }

    /// Before the cull, with this frame's camera.
    pub(crate) fn update_plants(&self, r: &Renderer, queue: &wgpu::Queue, cameras: &FrameCameras<'_>) {
        let Some(lib) = self.plants(r) else { return };
        if !self.plants_written.swap(true, Ordering::Relaxed) {
            lib.write(queue, &self._scene.plants, lib.props.high_water());
        }
        lib.props.set_enabled(crate::lab::toggle_bool("planet_trees_draw", true));
        if let Some(city) = r.props.get() {
            lib.props.restore_phase(city.phase()); // one wind clock
        }
        lib.props.update_with_cameras(queue, cameras, &r.look, false, false, None);
    }

    pub(super) fn encode_plants_pre(&self, r: &Renderer, enc: &mut wgpu::CommandEncoder) {
        if let Some(lib) = self.plants(r) {
            lib.props.encode_pre(enc, &r.look);
        }
    }

    /// In the pass the cut's ground and buildings draw in. With the traced
    /// receivers only what they receive; the rest follows (`draw_plants_rest`).
    pub(super) fn draw_plants(&self, r: &Renderer, pass: &mut wgpu::RenderPass<'_>, traced: bool) {
        if let Some(lib) = self.plants(r) {
            if traced {
                lib.props.draw_receivers(pass, &r.look);
            } else {
                lib.props.draw(pass, &r.look);
            }
        }
    }

    pub(crate) fn draw_plants_rest(&self, r: &Renderer, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(lib) = self.plants(r) {
            lib.props.draw_rest(pass, &r.look);
        }
    }

    /// After the draw: which plant pages the next frames need.
    pub(crate) fn plant_feedback(&self, r: &Renderer, enc: &mut wgpu::CommandEncoder) {
        if let Some(lib) = self.plants(r) {
            lib.props.foliage_feedback(enc);
        }
    }
}

impl Renderer {
    /// Once; later calls are ignored.
    pub fn attach_planet_plants(&self, lib: PlantLibrary) {
        let _ = self.planet_plants.set(Box::new(lib));
    }

    /// The displayed cut's trees: what the map held, what was left out, and
    /// what drew the rest.
    pub fn planet_plant_status(&self) -> Option<serde_json::Value> {
        let scene = self.planet_scene()?;
        let report = scene.plant_report.as_ref()?;
        let used = |i: usize| self.planet_plants.get().map(|p| p.used[i].load(Ordering::Relaxed));
        Some(serde_json::json!({
            "placed": scene.plants.len(),
            "survey": report,
            "library_ready": self.planet_plants.get().is_some(),
            "drawn_by_survey_model": used(0),
            "drawn_by_street_form": used(1),
            "drawn_by_palm": used(2),
            "without_a_loaded_model": used(3),
            "live_toggle": "planet_trees_draw (0 or 1, default 1)",
            "sun_shadows": false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plant(row: Option<usize>, street: &str) -> Plant {
        Plant { pos: [1.0, 2.0, 3.0], yaw: 0.5, height_m: 20.0, crown_m: 12.0, variant: 9, survey_row: row, street: street.into() }
    }

    #[test]
    fn planet_plants_take_the_survey_model_else_the_street_form_at_their_own_size() {
        let forms = Forms {
            survey: [(4, 900)].into(),
            street: [("street-full".to_string(), (40, [10.0, 3.0]))].into(),
            palm: Some((21, [8.0, 2.0])),
        };
        let (i, used) = forms.instance(&plant(Some(4), "street-full")).unwrap();
        assert_eq!((i.model, used, i.scale), (900, Used::Survey, [2.0, 2.0, 2.0]));
        assert_eq!((i.pos, i.yaw, i.variant), ([1.0, 2.0, 3.0], 0.5, 9));
        // no survey model in this library: the street form, sized the same.
        let (i, used) = forms.instance(&plant(Some(5), "street-full")).unwrap();
        assert_eq!((i.model, used, i.scale), (40, Used::Street, [2.0, 2.0, 2.0]));
        let (i, used) = forms.instance(&plant(None, "palm")).unwrap();
        assert_eq!((i.model, used, i.scale), (21, Used::Palm, [3.0, 2.5, 3.0]));
        assert!(forms.instance(&plant(None, "street-none")).is_none());
        assert!(Forms::default().instance(&plant(Some(4), "palm")).is_none());
    }

    #[test]
    fn planet_plants_match_a_cooked_library_and_keep_their_draw_distance() {
        let ez = eo_props::eztree::cook_all(None).unwrap();
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let js = eo_props::JsProps::load().unwrap();
        let extras = crate::props_lib2::LibExtras { ez: Some(&ez), tree_impostors: true, ..Default::default() };
        let lib = PropLibrary::cook_full(&repo, &js, 0.3, &extras, [0.0; 4]).unwrap();
        // the city ends these trees' camera draw for an impostor; the regional view must not.
        assert!(crate::props::camera_ends(&lib.models, false));
        assert!(!crate::props::camera_ends(&lib.models, true));

        let forms = Forms::of(&lib);
        assert!(forms.survey.is_empty(), "no survey model was cooked");
        assert!(!forms.street.is_empty());
        for (i, name) in lib.tree_species.iter().enumerate() {
            let (row, used) = forms.instance(&plant(None, name)).unwrap();
            assert_eq!((row.model, used), (crate::props_lib2::TREE_BASE + i as u32, Used::Street), "{name}");
            // the mesh at that scale stands the tree's own height; the crown scales by the
            // same half width the city draws these forms with.
            let [top, _] = extent(&lib, row.model).unwrap();
            assert!((top * row.scale[1] - 20.0).abs() < 0.1, "{name}: {top} m at {:?}", row.scale);
            assert!((2.0 * lib.tree_dims[i][1] * row.scale[0] - 12.0).abs() < 1e-3, "{name}: {:?}", row.scale);
        }
        let (row, used) = forms.instance(&plant(None, "palm")).unwrap();
        assert_eq!((row.model, used), (eo_props::Model::Palm as u32, Used::Palm));
        // the palm's size is measured from its own mesh.
        let mesh = lib.meshes[lib.models[row.model as usize].meshes[0] as usize];
        let top = (mesh.first..mesh.first + mesh.count)
            .chain(mesh.cut_first..mesh.cut_first + mesh.cut_count)
            .map(|k| lib.vertices[(mesh.base_vertex + lib.indices[k as usize] as i32) as usize].pos[1])
            .fold(0.0f32, f32::max);
        assert!((top * row.scale[1] - 20.0).abs() < 0.01, "{top} m at {:?}", row.scale);
    }

    /// The city pass for everything runs both the cut's encode and what follows it, so the
    /// follow-up draw belongs to the traced split's second pass alone. A source check: the
    /// pass itself needs a graphics card.
    #[test]
    fn planet_plants_are_not_drawn_twice_in_one_pass() {
        let frame = include_str!("../lib.rs");
        assert_eq!(frame.matches("draw_plants_rest").count(), 1);
        assert!(frame.contains("if part == CityPart::Rest { planet.draw_plants_rest(self, &mut pass); }"));
    }
}
