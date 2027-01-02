//! Alternative far-shore geometry for a non-city view. Same HDR target,
//! jitter, look, reverse Z and resolve as the city, no second render pass.
mod buildings;
mod clusters;
mod ground;
pub(crate) use ground::trace_query_shader as trace_finish_query_shader;
mod lighting;
mod plants;
pub use plants::{Plant, PlantLibrary, set_trees_wanted, trees_wanted};

pub(crate) const LIGHTING_REACH_M: f32 = 768.;
use crate::{GpuContext, Renderer};
pub use buildings::Buildings;
pub use ground::{PathFinish, SurveyedPath, SurveyedTurf};
use eo_assets::region::Exterior;
use eo_data::planet::*;
use glam::{DMat3, DVec3, Vec3};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    pos: [f32; 3],
    normal: [f32; 3],
    albedo: [f32; 3],
}

/// The worker builds a complete replacement cut. Keep identity, revision
/// and bounds with the draw range, including while a new cut is in flight.
pub struct Scene {
    pub frame: LocalFrame,
    pub previous: Option<LocalFrame>,
    /// Logical ranges in terrain then exterior order. Registered draws
    /// have their own building-local index buffer and signed base vertex.
    pub objects: Vec<(Placement, std::ops::Range<u32>)>,
    pub buildings: Buildings,
    lighting: Option<lighting::Lighting>,
    lighting_requested: bool,
    cluster_request: Option<Result<buildings::spans::Plan, &'static str>>,
    terrain_plan: Option<clusters::terrain::Terrain>,
    // Capture ownership at assembly. A later motion or debug suffix must not
    // inherit the immutable exterior ranges from the public placement list.
    terrain_indices: usize,
    fixed_previews: usize,
    surface: Option<ground::Surface>,
    /// (`--planet-trees`) empty without it.
    plants: Vec<Plant>,
    plant_report: Option<serde_json::Value>,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Scene {
    pub fn new(
        stream: &Stream,
        frame: LocalFrame,
        previous: Option<LocalFrame>,
        objects: &[Exterior],
        palette: Option<(&crate::kit::KitSet, &crate::authored::MaterialTable)>,
    ) -> anyhow::Result<Self> {
        const SIDE: usize = INTERVALS + 1;
        let count = stream.patches().len();
        let origin = DVec3::from_array(frame.world([0.; 3]).0);
        let mut scene = Self {
            frame,
            previous,
            objects: vec![],
            buildings: Buildings::default(),
            lighting: None,
            lighting_requested: false,
            cluster_request: None,
            terrain_plan: None,
            terrain_indices: 0,
            fixed_previews: 0,
            surface: None,
            plants: Vec::new(),
            plant_report: None,
            vertices: Vec::with_capacity(count * SIDE * SIDE),
            indices: Vec::with_capacity(count * INTERVALS * INTERVALS * 6),
        };
        for patch in stream.patches().values() {
            // A stitched point contributes to its own position and up to
            // four adjacent normals. Keep just this patch in f64, since the
            // same tile can have different stitched edges on the next cut.
            let points: [DVec3; SIDE * SIDE] =
                std::array::from_fn(|i| DVec3::from_array(patch.point(i % SIDE, i / SIDE).0));
            let p = |x: usize, y: usize| points[y * SIDE + x];
            let base = scene.vertices.len() as u32;
            for y in 0..=INTERVALS {
                for x in 0..=INTERVALS {
                    let pos = frame.local(Ecef(p(x, y).to_array())).map(|v| v as f32);
                    let h = patch.tile.height_msl(x, y);
                    let albedo = if h <= 0. {
                        Vec3::new(0.032, 0.075, 0.128)
                    } else {
                        Vec3::new(0.115, 0.151, 0.081)
                            .lerp(Vec3::new(0.41, 0.35, 0.26), (h / 4000.).min(1.))
                    };
                    let u = p((x + 1).min(INTERVALS), y) - p(x.saturating_sub(1), y);
                    let v = p(x, (y + 1).min(INTERVALS)) - p(x, y.saturating_sub(1));
                    let mut n = u.cross(v).normalize();
                    if n.dot(p(x, y)) < 0. {
                        n = -n;
                    }
                    let normal = frame.local(Ecef((origin + n).to_array())).map(|c| c as f32);
                    scene.vertices.push(Vertex {
                        pos,
                        normal,
                        albedo: albedo.to_array(),
                    });
                    if x < INTERVALS && y < INTERVALS {
                        let a = base + (y * (INTERVALS + 1) + x) as u32;
                        let b = a + 1;
                        let c = a + INTERVALS as u32 + 1;
                        scene.indices.extend([a, b, c, b, c + 1, c]);
                    }
                }
            }
        }
        scene.terrain_indices = scene.indices.len();
        if let Some((kit, materials)) = palette {
            let offset = scene.indices.len() as u32;
            for exterior in objects {
                let first = offset + scene.buildings.indices.len() as u32;
                scene.buildings.push(exterior, frame, kit, materials)?;
                scene.objects.push((
                    exterior.placement.clone(),
                    first..offset + scene.buildings.indices.len() as u32,
                ));
            }
            scene.buildings.validate(materials)?;
            return Ok(scene);
        }
        // Unregistered packages and hosts without the kit retain the
        // far-shore preview. Never draw a registered group twice.
        for exterior in objects {
            let first = scene.indices.len() as u32;
            let instance = exterior.placement.in_frame(frame);
            let transform = DMat3::from_cols_array_2d(&instance.basis);
            let origin = DVec3::from_array(instance.translation);
            let m = &exterior.model;
            // Exterior preview uses the registered part's linear base factor.
            // Resource identity is independent of this temporary draw range.
            for part in &m.parts {
                let color = m.materials[part.material as usize].base_color;
                let range =
                    part.first_index as usize..(part.first_index + part.index_count) as usize;
                for &idx in &m.indices[range] {
                    let i = idx as usize;
                    let pos = origin + transform * Vec3::from_array(exterior.positions()[i]).as_dvec3();
                    let normal = transform * eo_assets::glb::unpack_normal(exterior.normals()[i]).as_dvec3();
                    scene.indices.push(scene.vertices.len() as u32);
                    scene.vertices.push(Vertex {
                        pos: pos.as_vec3().to_array(),
                        normal: normal.as_vec3().to_array(),
                        albedo: [color[0], color[1], color[2]],
                    });
                }
            }
            scene.objects.push((
                exterior.placement.clone(),
                first..scene.indices.len() as u32,
            ));
        }
        scene.fixed_previews = scene.objects.len();
        Ok(scene)
    }
    pub fn bytes(&self) -> usize {
        self.vertices.len() * std::mem::size_of::<Vertex>()
            + self.indices.len() * 4
            + self.buildings.bytes()
            + std::mem::size_of_val(self.plants.as_slice())
            + self.cluster_bytes()
            + self.surface.as_ref().map_or(0, ground::Surface::bytes)
            + self.lighting.as_ref().map_or(0, lighting::Lighting::bytes)
    }
    pub fn triangles(&self) -> usize {
        (self.indices.len() + self.buildings.indices.len()) / 3
    }
}

/// Only glazing with baked pane dimensions draws rm_kit_pane's rooms: the city's, and a region's
/// with `--real-windows` (`Buildings::rooms`).
/// Filter one frame's switches without mutating the parked city settings.
pub(super) fn surface_flags(configured: u32, remote: bool, framed: bool) -> u32 {
    if remote && !framed {
        configured & !crate::facade::RUN_ROOMS
    } else {
        configured
    }
}

#[test]
fn planet_stitched_positions_and_normals_survive_cell_changes() -> anyhow::Result<()> {
    let relief = Relief::load(&eo_data::DataPaths::discover()?)?;
    let terrain = Terrain::new(relief, 0.)?.with_sea_surface();
    let mut stream = Stream::globe(TileStore::new(terrain, None))?;
    let mut stitched = 0;
    for (lat, lon) in [
        (-35.278, 149.1186),
        (-35.27795, 149.1196),
        (0., -179.9999),
        (89.9999, 0.),
    ] {
        let eye = GeoPos::new(lat, lon, 0.).unwrap();
        let focus = CellId::at(eye, DETAIL_LEVEL).unwrap();
        assert!(stream.pump(eye, focus, 1280)?.settled);
        let frame = LocalFrame::at(eye);
        let scene = Scene::new(&stream, frame, None, &[], None)?.with_regional_clusters(None);
        let plan = scene.terrain_plan.as_ref().expect("a settled terrain cut fits the leaf budget");
        assert_eq!(plan.count() as usize, scene.indices.len());
        for leaf in &plan.leaves {
            let first = leaf.coarse_first as usize;
            for &i in &scene.indices[first..first + leaf.coarse_count as usize] {
                let p = scene.vertices[i as usize].pos;
                assert!((0..3).all(|a| (leaf.min[a]..=leaf.max[a]).contains(&p[a])));
            }
        }
        let mut read = scene.vertices.iter();
        let origin = DVec3::from_array(frame.world([0.; 3]).0);
        for patch in stream.patches().values() {
            let point = |x, y| DVec3::from_array(patch.point(x, y).0);
            for y in 0..=INTERVALS {
                for x in 0..=INTERVALS {
                    let v = read.next().unwrap();
                    let xyz = patch.point(x, y);
                    stitched += usize::from(xyz != patch.tile.point(x, y));
                    assert_eq!(v.pos, patch.local_vertex(x, y, frame));
                    let dx = point((x + 1).min(INTERVALS), y) - point(x.saturating_sub(1), y);
                    let dy = point(x, (y + 1).min(INTERVALS)) - point(x, y.saturating_sub(1));
                    let n = dx.cross(dy).normalize();
                    let up = if n.dot(DVec3::from_array(xyz.0)) < 0. {
                        -n
                    } else {
                        n
                    };
                    let local = frame
                        .local(Ecef((origin + up).to_array()))
                        .map(|c| c as f32);
                    assert_eq!(v.normal, local);
                }
            }
        }
        assert!(read.next().is_none());
    }
    assert!(stitched > 0);
    Ok(())
}

#[test]
fn nanite_surveyed_bend_keeps_source_and_support_across_cell_changes() -> anyhow::Result<()> {
    let relief = Relief::load(&eo_data::DataPaths::discover()?)?;
    let terrain = Terrain::new(relief, 0.)?.with_sea_surface();
    let mut stream = Stream::globe(TileStore::new(terrain, None))?;
    let survey = LocalFrame::at(GeoPos::new(-35.278, 149.1186, 0.).unwrap());
    let points = [[-36.,0.],[0.,0.],[0.,38.],[27.,38.]];
    let mut previous = None;
    let mut cells = Vec::new();
    for lon in [149.1186, 149.1216, 149.1186] {
        let eye = GeoPos::new(-35.278, lon, 806.).unwrap();
        let focus = CellId::at(eye, DETAIL_LEVEL).unwrap();
        cells.push(focus);
        assert!(stream.pump(eye, focus, 1280)?.settled);
        let frame = LocalFrame::at(eye);
        let scene = Scene::new(&stream,frame,previous,&[],None)?.with_surface_detail(&stream);
        previous = Some(frame);
        let scene = scene.with_surveyed_paths(survey, vec![SurveyedPath {
            key:73, points:&points, width_m:1.5, finish:PathFinish::Concrete,
        }]);
        assert_eq!(scene.surveyed_paths(), &[73]);
        let triangles = scene.triangles();
        let scene = scene.with_regional_clusters(None);
        let plan = scene.terrain_plan.as_ref().expect("terrain budget");
        assert_eq!(plan.count() as usize, scene.terrain_indices);
        let mut first = 0;
        let mut commands = Vec::new();
        for leaf in &plan.leaves {
            assert_eq!(leaf.coarse_first,first);
            first += leaf.coarse_count;
            for &index in &scene.indices[leaf.coarse_first as usize..first as usize] {
                let p = scene.vertices[index as usize].pos;
                assert!((0..3).all(|k| (leaf.min[k]..=leaf.max[k]).contains(&p[k])));
            }
            commands.extend([leaf.coarse_count,1,leaf.coarse_first,0,0]);
        }
        assert_eq!(first,plan.count());
        let proof = scene.terrain_path_receipt(bytemuck::cast_slice(&commands))?;
        assert!(proof["selected_bend_leaves"].as_u64().unwrap() > 0, "{proof}");
        assert_eq!(proof["sample"]["way"],73);
        assert_eq!(proof["sample"]["width_m"],1.5);
        assert!(scene.surveyed_strips(0).is_none());
        let slot = proof["sample"]["slot"].as_u64().unwrap() as usize;
        commands[slot*5+2] += 3;
        assert!(scene.terrain_path_receipt(bytemuck::cast_slice(&commands)).is_err());
        commands.fill(0);
        let empty = scene.terrain_path_receipt(bytemuck::cast_slice(&commands))?;
        assert_eq!(empty["selected_bend_leaves"],0);
        assert!(empty["sample"].is_null());
        // A replacement without usable widths must retire every old tag.
        let scene = scene.with_surveyed_paths(survey,vec![SurveyedPath {
            key:73,points:&points,width_m:0.,finish:PathFinish::Concrete,
        }]);
        assert!(scene.surveyed_paths().is_empty());
        let fallback = scene.terrain_plan.as_ref().unwrap();
        assert_eq!(fallback.leaves.len(), scene.terrain_indices.div_ceil(3*crate::cluster_geometry::CLUSTER_TRIANGLES));
        let direct = scene.without_regional_clusters();
        assert!(direct.terrain_plan.is_none());
        assert_eq!(triangles,direct.triangles());
    }
    assert_ne!(cells[0],cells[1]);
    assert_eq!(cells[0],cells[2]);
    Ok(())
}

#[test]
fn nanite_surveyed_spline_matches_selected_chords_across_rebases_and_opt_out() -> anyhow::Result<()> {
    let relief = Relief::load(&eo_data::DataPaths::discover()?)?;
    let terrain = Terrain::new(relief, 0.)?.with_sea_surface();
    let mut stream = Stream::globe(TileStore::new(terrain, None))?;
    let survey = LocalFrame::at(GeoPos::new(-35.278, 149.1186, 0.).unwrap());
    let points = [[-30.,0.],[-10.,0.],[10.,3.],[30.,9.]];
    let mut previous = None;
    let mut cells = Vec::new();
    for lon in [149.1186, 149.1216, 149.1186] {
        let eye = GeoPos::new(-35.278, lon, 806.).unwrap();
        let focus = CellId::at(eye, DETAIL_LEVEL).unwrap();
        cells.push(focus);
        assert!(stream.pump(eye, focus, 1280)?.settled);
        let frame = LocalFrame::at(eye);
        let base = Scene::new(&stream, frame, previous, &[], None)?.with_surface_detail(&stream);
        previous = Some(frame);
        let mesh = base.indices.clone();
        let way = || vec![SurveyedPath {
            key: 17, points: &points, width_m: 2., finish: PathFinish::Gravel,
        }];
        let scene = base.with_surveyed_ground(survey, way(), vec![], vec![], vec![], None, Some(true))
            .with_regional_clusters(None);
        assert_eq!(scene.indices, mesh);
        let plan = scene.terrain_plan.as_ref().unwrap();
        assert_eq!(plan.count() as usize, scene.terrain_indices);
        let mut slots = Vec::new();
        for leaf in &plan.leaves {
            slots.extend([leaf.coarse_count, 1, leaf.coarse_first, 0, 0]);
        }
        let proof = scene.terrain_path_receipt(bytemuck::cast_slice(&slots))?;
        let sample = &proof["spline_sample"];
        assert!(proof["selected_spline_leaves"].as_u64().unwrap() > 0, "{proof}");
        assert_eq!(sample["way"], 17);
        assert_eq!(sample["width_m"], 2.);
        let segment = sample["segment"].as_u64().unwrap() as usize;
        let spline = &sample["spline"];
        let control: [[f64; 2]; 4] = serde_json::from_value(spline["control_xz_m"].clone())?;
        assert_eq!(control[0], points[segment]);
        assert_eq!(control[3], points[segment + 1]);
        let count = spline["chords"].as_u64().unwrap();
        let chord = spline["chord"].as_u64().unwrap();
        assert!(chord < count && count > 1);
        for (key, step) in [("from_xz_m", chord), ("to_xz_m", chord + 1)] {
            let t = step as f64 / count as f64;
            let u = 1. - t;
            for i in 0..2 {
                let expected = u.powi(3) * control[0][i] + 3.*u*u*t * control[1][i]
                    + 3.*u*t*t * control[2][i] + t.powi(3) * control[3][i];
                assert!((expected - sample[key][i].as_f64().unwrap()).abs() < 1e-5);
            }
        }
        let slot = sample["slot"].as_u64().unwrap() as usize;
        let mut one = vec![0u32; slots.len()];
        one[slot*5..slot*5+5].copy_from_slice(&slots[slot*5..slot*5+5]);
        let selected = scene.terrain_path_receipt(bytemuck::cast_slice(&one))?;
        assert_eq!(selected["selected_spline_leaves"], 1);
        assert_eq!(&selected["spline_sample"], sample);
        one.fill(0);
        assert!(scene.terrain_path_receipt(bytemuck::cast_slice(&one))?["spline_sample"].is_null());
        let direct = scene.with_surveyed_ground(survey, way(), vec![], vec![], vec![], None, Some(false));
        assert_eq!(direct.indices, mesh);
        let mut chords = Vec::new();
        for leaf in &direct.terrain_plan.as_ref().unwrap().leaves {
            chords.extend([leaf.coarse_count, 1, leaf.coarse_first, 0, 0]);
        }
        let original = direct.terrain_path_receipt(bytemuck::cast_slice(&chords))?;
        assert_eq!(original["selected_spline_leaves"], 0);
        assert!(original["spline_sample"].is_null());
    }
    assert_ne!(cells[0], cells[1]);
    assert_eq!(cells[0], cells[2]);
    Ok(())
}

#[test]
fn planet_glass_never_decodes_paint_as_room_dimensions() {
    use crate::facade::{RUN_AGE, RUN_FACADE_GLASS, RUN_ROOMS};
    let ordinary = RUN_AGE | RUN_FACADE_GLASS;
    for flags in [ordinary, ordinary | RUN_ROOMS] {
        assert_eq!(surface_flags(flags, true, false), ordinary);
        assert_eq!(surface_flags(flags, true, true), flags, "framed panes draw their rooms");
        assert_eq!(surface_flags(flags, false, false), flags);
    }
}

struct BuildingDraw {
    selection: Option<clusters::Selection>,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    objects: wgpu::Buffer,
    facade: crate::facade::FacadeGpu,
    owners: std::sync::Arc<[crate::glass_settings::Owner]>,
    bindings: std::sync::Mutex<[wgpu::BindGroup; 2]>,
}

pub(crate) struct Draw {
    trace: Option<Box<crate::rt_scene::RtScene>>,
    trace_pipeline: Option<wgpu::RenderPipeline>,
    trace_frames: std::sync::atomic::AtomicU64,
    trace_start: lighting::Submissions,
    card_cut: lighting::CardCut,
    surface: Option<ground::Draw>,
    buildings: Option<BuildingDraw>,
    terrain_selection: Option<clusters::Selection>,
    pipeline: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
    pub space: bool,
    plants_written: std::sync::atomic::AtomicBool,
    _scene: std::sync::Arc<Scene>,
}

impl Draw {
    pub(super) fn encode_blades(&self, r: &Renderer, enc: &mut wgpu::CommandEncoder, traced: bool) {
        if let Some(s) = &self.surface { s.encode_blades(&self._scene, r, enc, traced); }
        self.encode_plants_pre(r, enc);
    }

    pub(super) fn blades(&self) -> Option<&crate::lawn_blades::regional::Blades> {
        self.surface.as_ref()?.blades()
    }

    /// (`--real-windows`) The glass a live setting gave some of the region's buildings.
    pub(super) fn update_glass(&self, queue: &wgpu::Queue, eye: Vec3, sun: Vec3) {
        if let Some(draw) = &self.buildings {
            draw.facade.update_glass(queue, Some(&draw.owners), eye, sun);
        }
    }

    pub(super) fn refresh_bindings(&self, renderer: &Renderer, device: &wgpu::Device) {
        if let Some(draw) = &self.buildings {
            *draw.facade.detail.lock().unwrap() = renderer.facade.detail.lock().unwrap().clone();
            let bindings = renderer.city_draw_bindings(device, &draw.objects, &draw.facade);
            *draw.bindings.lock().unwrap() = bindings;
        }
    }

    /// The cut's ground, buildings and trees.
    pub(super) fn encode(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        renderer: &Renderer,
        opaque: &wgpu::RenderPipeline,
        ownership: Option<&wgpu::BindGroup>,
        traced: bool,
        clusters_encoded: bool,
    ) {
        self.encode_built(pass, renderer, opaque, ownership, traced, clusters_encoded);
        self.draw_plants(renderer, pass, traced);
    }

    fn encode_built(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        renderer: &Renderer,
        opaque: &wgpu::RenderPipeline,
        ownership: Option<&wgpu::BindGroup>,
        traced: bool,
        clusters_encoded: bool,
    ) {
        let pipeline = if traced {
            self.trace_frames.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.trace_pipeline.as_ref().expect("regional MRT pipeline with its TLAS")
        } else {
            &self.pipeline
        };
        pass.set_pipeline(pipeline);
        if let Some(surface) = &self.surface {
            surface.bind(pass, renderer);
        }
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        // Draw the selected terrain and complete fixed preview pieces once.
        // Any unregistered, moving or over-cap suffix stays direct.
        let mut first = 0;
        if clusters_encoded
            && let (Some(plan), Some(selection)) = (&self._scene.terrain_plan, &self.terrain_selection)
            && selection.draw(pass)
        {
            first = plan.count();
        }
        if first < self.count {
            pass.draw_indexed(first..self.count, 0, 0..1);
        }
        let Some(draw) = &self.buildings else { return };
        let bindings = draw.bindings.lock().unwrap();
        pass.set_bind_group(0, &bindings[renderer.probe.front().0], &[]);
        pass.set_vertex_buffer(0, draw.vertices.slice(..));
        pass.set_index_buffer(draw.indices.slice(..), wgpu::IndexFormat::Uint32);
        let classes = if traced { &renderer.class_rt_pipelines } else { &renderer.class_pipelines };
        let glass = classes.as_ref().and_then(|cp| cp.glass.as_ref());
        // General and unsplit pipelines still expect the ownership layout
        // when no faces are virtualized. submit_visible has selected the
        // unfiltered camera binding for this view. Split glass uses only 0/1.
        for (glazing, dedicated) in [(false, None), (true, glass)] {
            pass.set_pipeline(dedicated.unwrap_or(opaque));
            if dedicated.is_none()
                && let Some(group) = ownership
            {
                pass.set_bind_group(2, group, &[]);
            }
            if !glazing && clusters_encoded && draw.selection.as_ref().is_some_and(|s| s.draw(pass)) {
                continue;
            }
            for (id, object) in self._scene.buildings.objects.iter().enumerate() {
                if crate::kit::is_glass_part(object) == glazing {
                    let id = id as u32;
                    pass.draw_indexed(
                        object.first_index..object.first_index + object.index_count,
                        object.base_vertex,
                        id..id + 1,
                    );
                }
            }
        }
    }
}

impl Renderer {
    /// Cut-local commands only. The caller supplies the submission/cut identity.
    pub fn planet_blade_status(&self) -> Option<serde_json::Value> {
        Some(self.planet.as_ref()?.blades()?.status())
    }

    /// After encode_camera, on the same encoder and before another camera.
    pub fn copy_planet_blade_evidence(
        &self, enc: &mut wgpu::CommandEncoder, dst: &wgpu::Buffer, offset: u64,
    ) -> bool {
        self.planet.as_ref().and_then(Draw::blades)
            .is_some_and(|b| b.copy_draw_evidence(enc, dst, offset))
    }

    pub fn planet_scene(&self) -> Option<&Scene> {
        self.planet.as_ref().map(|draw| draw._scene.as_ref())
    }

    /// A discontinuous camera move can keep the same resident buffers.
    /// Invalidate history on the first draw in the new view either way.
    pub fn invalidate_planet_history(&self) {
        if let Some(draw) = &self.planet {
            draw.invalidate_clusters();
        }
        if let Some(probe) = self.agents.get().and_then(|agents| agents.player_observer()) {
            probe.cut();
            if let Some(scene) = self.rt_scene.as_ref() {
                scene.retire_player_observation();
            }
        }
        if let Some(maps) = &self.look.virtual_maps { maps.cut(); }
        self.cc0.retire_virtual_interest();
        self.look.invalidate_region();
        if let Some(contact) = &self.rt_contact { contact.restart(); }
        if let Some(shadow) = &self.rt_shadow { shadow.invalidate_region(); }
        self.invalidate_lumen_region();
    }

    /// Returns true when replacing the view already retired its history and VT reads.
    pub fn set_planet(
        &mut self,
        ctx: &GpuContext,
        scene: Option<&std::sync::Arc<Scene>>,
        space: bool,
    ) -> bool {
        if let Some(draw) = &self.planet {
            if scene.is_some_and(|s| std::sync::Arc::ptr_eq(&draw._scene, s)) && draw.space == space
            {
                return false;
            }
        } else if scene.is_none() {
            return false;
        }
        self.invalidate_planet_history();
        let Some(scene) = scene else {
            self.planet = None;
            return true;
        };
        // A regional view may be replaced before its first update or draw.
        // Retire SF demand at the boundary even in that case.
        if let Some(clusters) = &self.cluster_draw {
            clusters.park();
        }
        let d = &ctx.device;
        let mut surface = scene.surface.as_ref().filter(|_| !space).map(|s| s.upload(d));
        let detail = surface.is_some();
        let paths = surface.as_ref().and_then(|s| s.paths.as_ref());
        let sward = surface.as_ref().and_then(|s| s.sward_layers);
        let reusable = self.planet.as_ref().filter(|draw| {
            draw.surface.is_some() == detail
                && draw.surface.as_ref().and_then(|s| s.sward_layers) == sward
                && draw.surface.as_ref().is_some_and(|s| s.paths.is_some()) == paths.is_some()
        });
        let build_pipeline = |traced: bool| crate::look::with_shader_features(self.look.compiled_features(), || {
            let groups = [detail.then_some(&self.draw_bgl), Some(self.look.main_bind_group_layout()), paths.map(|p| &p.layout)];
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("farshore globe"), bind_group_layouts: &groups[..2 + usize::from(paths.is_some())], immediate_size: 0
            });
            let source = if detail {
                ground::shader_source(traced, paths.is_some(), sward)
            } else if traced {
                lighting::shader_source()
            } else {
                crate::farshore::shader_source()
            };
            let shader = crate::pipeline_threads::module(d,Some("farshore globe"),&source);
            let rt_targets = crate::rt_composite::receiver_targets();
            let targets = [
                Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                Some(wgpu::ColorTargetState { format: crate::IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty() }),
            ];
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x3],
                }),
                Some(ground::MASK_LAYOUT),
                Some(ground::CHART_LAYOUT),
            ];
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("farshore globe"), layout: Some(&layout),
                vertex: wgpu::VertexState { module: &shader,
                    entry_point: Some(if detail { "ground_vs" } else { "planet_vs" }),
                    buffers: if detail { &buffers } else { &buffers[..1] },
                    compilation_options: Default::default() },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState { format: crate::DEPTH_FORMAT,
                    depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(), bias: Default::default() }),
                multisample: wgpu::MultisampleState { count:self.sample_count, ..Default::default() },
                fragment: Some(wgpu::FragmentState { module:&shader,
                    entry_point: Some(match (traced, detail, self.debug_ids) {
                        (true, _, _) => "fs_rtg",
                        (_, true, true) => "ground_fs_ids",
                        (_, true, false) => "ground_fs",
                        (_, false, true) => "planet_fs_ids",
                        (_, false, false) => "planet_fs",
                    }),
                    compilation_options:Default::default(),
                    targets: if traced { &rt_targets } else if self.debug_ids { &targets } else { &targets[..1] },
                }), multiview_mask:None,cache:None
            })
        });
        let pipeline = reusable.map(|p| p.pipeline.clone())
            .unwrap_or_else(|| build_pipeline(false));
        // A regional TLAS has no parked city's light set, moving actors or
        // reservoirs. Use the live Lumen path only on compatible detail cuts.
        let trace = scene.lighting.as_ref().zip(self.rt_scene.as_ref())
            .filter(|_| !space && !self.debug_ids && self.sample_count == 1
                && self.rt_gi.as_ref().is_some_and(|g| g.lumen_screen_probes_active())
                && self.rt_composite.is_some() && self.rt_path_trace.is_none()
                && self.rt_restir_di.is_none() && self.rt_sharc.is_none())
            .map(|(light, city)| Box::new(light.upload(self, ctx, city, surface.as_ref(), &scene)));
        let trace_pipeline = trace.as_ref().map(|_| reusable
            .and_then(|p| p.trace_pipeline.clone()).unwrap_or_else(|| build_pipeline(true)));
        if trace.is_some()
            && let (Some(dst), Some(old)) = (surface.as_mut(), reusable.and_then(|p| p.surface.as_ref()))
        {
            dst.reuse_blade_pipelines(old);
        }
        let buffer = |contents, usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident globe"),
                contents,
                usage,
            })
        };
        let kit = &scene.buildings;
        let previous = self.planet.as_ref().and_then(Draw::selection).map(|s| &s.gpu);
        let buildings = (!kit.objects.is_empty()).then(|| {
            let objects = buffer(
                bytemuck::cast_slice(&kit.objects),
                wgpu::BufferUsages::STORAGE,
            );
            // Only Kit objects use this binding set. Binding 11 normally
            // holds Blender weather records. Here it carries two full-precision
            // metre UVs per vec4, padded at the end by the facade allocator.
            let uv_bytes = bytemuck::cast_slice(&kit.uv0);
            let records = uv_bytes
                .len()
                .div_ceil(crate::facade::WEATHER_RECORD_BYTES as usize);
            let facade = crate::facade::FacadeGpu::new(
                d,
                &ctx.queue,
                kit.appearances.len() as u32,
                records as u32,
            );
            ctx.queue.write_buffer(&facade.weather_buf, 0, uv_bytes);
            ctx.queue
                .write_buffer(&facade.age_buf, 0, bytemuck::cast_slice(&kit.appearances));
            *facade.detail.lock().unwrap() = self.facade.detail.lock().unwrap().clone();
            let bindings = std::sync::Mutex::new(self.city_draw_bindings(d, &objects, &facade));
            let selection = scene.cluster_plan().filter(|_| !space).and_then(|plan| {
                crate::cluster_draw::regional::Gpu::new(
                    ctx, &objects, &kit.objects, &plan.leaves, &plan.routes, previous,
                ).map(clusters::Selection::new)
            });
            BuildingDraw {
                selection,
                vertices: buffer(
                    bytemuck::cast_slice(&kit.vertices),
                    wgpu::BufferUsages::VERTEX,
                ),
                indices: buffer(
                    bytemuck::cast_slice(&kit.indices),
                    wgpu::BufferUsages::INDEX,
                ),
                objects,
                facade,
                owners: kit.owners.iter().cloned().collect(),
                bindings,
            }
        });
        let terrain_selection = scene.terrain_plan.as_ref().filter(|_| !space).and_then(|plan| {
            let reusable = buildings.as_ref().and_then(|draw| draw.selection.as_ref())
                .or_else(|| self.planet.as_ref()?.terrain_selection.as_ref());
            plan.attach(ctx, reusable.map(|s| &s.gpu))
        });
        self.planet = Some(Draw {
            terrain_selection,
            trace,
            trace_pipeline,
            trace_frames: std::sync::atomic::AtomicU64::new(0),
            trace_start: lighting::Submissions::snapshot(self),
            card_cut: lighting::CardCut::enter(self.planet.as_ref(), scene),
            surface,
            buildings,
            pipeline,
            space,
            plants_written: Default::default(),
            _scene: scene.clone(),
            vertices: buffer(
                bytemuck::cast_slice(&scene.vertices),
                wgpu::BufferUsages::VERTEX,
            ),
            indices: buffer(
                bytemuck::cast_slice(&scene.indices),
                wgpu::BufferUsages::INDEX,
            ),
            count: scene.indices.len() as u32,
        });
        true
    }
}
