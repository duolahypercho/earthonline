//! Individually authored, sheltered plants can opt into the prop wind.
//! One scene span holds both faces. No prop instance, extra vertex buffer
//! or second animation clock is created.

use crate::{house_furnishings::DynamicVertSpan, house_interact::rotate_span};
use eo_assets::{material_live::LiveRecords, material_record::Value};
use eo_data::scoped::Here;
use eo_render::{
    authored::MaterialTable,
    cluster_geometry::submission::{animated::Hinge, camera_cutout, exact_cutout_source},
    scene::{ObjectKind, Scene, Vertex},
    veg_family::catalog::plant_settings,
    wgpu,
};
use glam::{Quat, Vec3};
use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU8, AtomicU32, Ordering},
    },
};

pub(crate) const PREFIX: &str = "plant/imported/";

#[derive(Debug)]
pub(crate) struct Plant {
    pub asset: String,
    pub object: String,
    pub root: Vec3,
    pub rows: Range<usize>,
    span: DynamicVertSpan,
    min: Vec3,
    max: Vec3,
    reach: f32,
    writes: AtomicU32,
    selected: AtomicU32,
    state: AtomicU8,
}

impl Plant {
    pub fn hinge(&self) -> Hinge<'_> {
        Hinge {
            first: self.span.vertex_at,
            rest: &self.span.rest,
            pivot: self.root.to_array(),
        }
    }

    pub fn range(&self) -> Range<u32> {
        self.span.vertex_at..self.span.vertex_at + self.span.rest.len() as u32
    }

    pub fn status(&self) -> &'static str {
        match self.state.load(Ordering::Relaxed) {
            1 => "outside draw distance",
            2 => "prop wind unavailable",
            3 => "wind at rest",
            4 => "wind pose uploaded",
            _ => "sheltered",
        }
    }

    /// Initial exact-leaf selection, independent of per-frame visibility.
    pub fn selected(&self) -> u32 {
        self.selected.load(Ordering::Relaxed)
    }

    pub fn record_selection(&self, selected: impl Fn(u32) -> bool) {
        let count = self.rows.clone().filter(|&id| selected(id as u32)).count();
        self.selected.store(count as u32, Ordering::Relaxed);
    }

    pub fn writes(&self) -> u32 {
        self.writes.load(Ordering::Relaxed)
    }

    pub fn visible_from(&self, eye: Vec3) -> bool {
        eye.distance(eye.clamp(self.min, self.max)) <= self.reach
    }

    pub fn moves(&self, s: &LiveRecords) -> Option<(bool, String)> {
        let here = Here {
            object: Some(&self.object),
            asset: Some(&self.asset),
            ..plant_settings::ground(s, self.root.x.into(), self.root.z.into())
        };
        opt_in(s, here)
    }
}

/// Only an explicit placement or asset opt-in overrides shelter. In
/// particular a global edit for hand-placed props cannot move this geometry.
pub(crate) fn opt_in(s: &LiveRecords, here: Here<'_>) -> Option<(bool, String)> {
    let got = s
        .resolve(plant_settings::PLACED_MOVES, &here, &Value::Own)
        .ok()?;
    let from = got.from?;
    match got.value {
        Value::Flag(on) if from.starts_with("object/") || from.starts_with("asset/") => {
            Some((on, from))
        }
        _ => None,
    }
}

/// Only the importer knows whether a span belongs exclusively to the
/// foliage. Mixed pots, stems with another material and untextured fallbacks
/// never acquire a writer. Validate again after the importer assigns its LOD.
#[derive(Debug)]
pub(super) struct Candidate {
    pub asset: String,
    pub root: Vec3,
    pub rows: Range<usize>,
    pub vertices: Range<usize>,
}

pub(super) fn register(
    scene: &mut Scene,
    table: &MaterialTable,
    candidates: Vec<Candidate>,
) -> Arc<[Plant]> {
    let mut plants = vec![];
    for c in candidates {
        let Some(objects) = scene.objects.get(c.rows.clone()) else {
            continue;
        };
        let Some(first) = objects.first() else {
            continue;
        };
        let Some(rest) = scene.vertices.get(c.vertices.clone()) else {
            continue;
        };
        let Ok(base) = i32::try_from(c.vertices.start) else {
            continue;
        };
        if u32::try_from(c.vertices.end).is_err()
            || first.far_first_index == 0
            || !objects.iter().all(|o| {
                o.kind == ObjectKind::Landmark as u32
                    && o.base_vertex == base
                    && o.far_index_count == 0
                    && o.far_first_index == first.far_first_index
                    && camera_cutout(o, &table.gpu)
                    && exact_cutout_source(o, &scene.vertices, &scene.indices)
                    && scene.indices
                        [o.first_index as usize..(o.first_index + o.index_count) as usize]
                        .iter()
                        .all(|&i| (i as usize) < rest.len())
            })
        {
            continue;
        }
        let reach = first.far_first_index as f32;
        let hinge = Hinge {
            first: base as u32,
            rest,
            pivot: c.root.to_array(),
        };
        let Some((min, max)) = hinge.root_bounds() else {
            continue;
        };
        // Stable across scene reorder and optional pack changes.
        let [x, y, z] = c.root.to_array().map(f32::to_bits);
        let object = format!("{}/{x:08x}-{y:08x}-{z:08x}", c.asset);
        if plants.iter().any(|p: &Plant| p.object == object) {
            continue;
        }
        for o in &mut scene.objects[c.rows.clone()] {
            o.min = min;
            o.max = max;
        }
        plants.push(Plant {
            object,
            asset: c.asset,
            root: c.root,
            rows: c.rows,
            min: min.into(),
            max: max.into(),
            reach,
            span: DynamicVertSpan {
                vertex_at: hinge.first,
                rest: rest.to_vec(),
            },
            writes: AtomicU32::new(0),
            selected: AtomicU32::new(0),
            state: AtomicU8::new(0),
        });
    }
    plants.into()
}

#[derive(Default)]
pub(crate) struct Motion {
    pub plants: Arc<[Plant]>,
    revision: u64,
    poses: Vec<(usize, Quat)>,
}

impl Motion {
    pub fn new(plants: Arc<[Plant]>) -> Self {
        Self {
            plants,
            ..Default::default()
        }
    }

    pub fn update(&mut self, eye: Vec3, renderer: &eo_render::Renderer, queue: &wgpu::Queue) {
        if self.plants.is_empty() {
            return;
        }
        let revision = eo_assets::material_live::scoped_revision();
        let mut write =
            |first, vertices: &[Vertex]| renderer.write_vertices(queue, first, vertices);
        if self.revision != revision {
            let enabled = plant_settings::with_settings(|s| {
                self.plants
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| p.moves(s).is_some_and(|(on, _)| on).then_some(i))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
            self.select(&enabled, &mut write);
            self.revision = revision;
        }
        if self.poses.is_empty() {
            return;
        }
        let wind = renderer
            .props
            .get()
            .and_then(|p| p.placed_wind(&renderer.look));
        self.pose(eye, |root| wind.map(|w| w.tilt(root)), &mut write);
    }

    fn select(&mut self, enabled: &[usize], write: &mut impl FnMut(u32, &[Vertex])) {
        self.poses.retain(|&(i, last)| {
            if enabled.contains(&i) {
                return true;
            }
            let p = &self.plants[i];
            p.state.store(0, Ordering::Relaxed);
            if last != Quat::IDENTITY {
                write(p.span.vertex_at, &p.span.rest);
                p.writes.fetch_add(1, Ordering::Relaxed);
            }
            false
        });
        for &i in enabled {
            if !self.poses.iter().any(|&(id, _)| i == id) {
                self.poses.push((i, Quat::IDENTITY));
            }
        }
    }

    fn pose(
        &mut self,
        eye: Vec3,
        tilt: impl Fn(Vec3) -> Option<Quat>,
        write: &mut impl FnMut(u32, &[Vertex]),
    ) {
        for (i, last) in &mut self.poses {
            let p = &self.plants[*i];
            let (next, state) = if !p.visible_from(eye) {
                (Quat::IDENTITY, 1)
            } else if let Some(q) = tilt(p.root) {
                (q, if q == Quat::IDENTITY { 3 } else { 4 })
            } else {
                (Quat::IDENTITY, 2)
            };
            p.state.store(state, Ordering::Relaxed);
            if next == *last {
                continue;
            }
            if next == Quat::IDENTITY {
                write(p.span.vertex_at, &p.span.rest);
            } else {
                write(p.span.vertex_at, &rotate_span(&p.span, p.root, next));
            }
            *last = next;
            p.writes.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
pub(crate) fn test_plant() -> (Scene, MaterialTable, Arc<[Plant]>) {
    use eo_render::{
        authored::{F_ALPHA_MASK, F_UV0_MAPS, GpuMaterial, pack_uv0_f16},
        scene::{GpuObject, LOD_PARK_AAA},
    };
    let mut table = MaterialTable::new();
    let mut mask = GpuMaterial::vertex_colour();
    mask.flags = F_UV0_MAPS | F_ALPHA_MASK;
    mask.base[3] = 0.5;
    mask.layer = 0;
    let mut o = GpuObject::new(
        ObjectKind::Landmark,
        [9., 2., 10.],
        [11., 4., 10.],
        0,
        12,
        0,
    );
    o.material = table.named("leaf", mask);
    o.lod_role = LOD_PARK_AAA;
    o.far_first_index = 25;
    let mut scene = Scene {
        vertices: vec![],
        indices: vec![0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6],
        objects: vec![o],
        stats: Default::default(),
        world_min: [0.; 3],
        world_max: [100.; 3],
    };
    for normal in [Vec3::Z, -Vec3::Z] {
        for [u, v] in [[0., 0.], [1., 0.], [1., 1.], [0., 1.]] {
            scene.vertices.push(Vertex {
                pos: [9. + 2. * u, 2. + 2. * v, 10.],
                normal: eo_assets::glb::pack_normal(normal),
                color: pack_uv0_f16([u, v]),
            });
        }
    }
    let plants = register(
        &mut scene,
        &table,
        vec![Candidate {
            asset: format!("{PREFIX}sample/leaf"),
            root: Vec3::new(10., 2., 10.),
            rows: 0..1,
            vertices: 0..8,
        }],
    );
    assert_eq!(plants.len(), 1);
    (scene, table, plants)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_render::cluster_geometry::submission::animated::Cutouts;

    #[test]
    fn nanite_cutout_plant_requires_full_ownership_and_conservative_object_bounds() {
        let (mut scene, table, plants) = test_plant();
        let p = &plants[0];
        let admit = |scene: &Scene, writes: &[_]| {
            let mut owners = Cutouts::default();
            owners.hinges.push(p.hinge());
            owners.admit(0, scene, &table.gpu, writes)
        };
        assert!(admit(&scene, &[p.range()]));
        assert!(!admit(&scene, &[p.range(), 3..4]));
        assert!(!admit(&scene, &[0..4]));
        scene.objects[0].far_index_count = 1;
        assert!(!admit(&scene, &[p.range()]));
        scene.objects[0].far_index_count = 0;
        scene.objects[0].min[1] = 2.;
        assert!(!admit(&scene, &[p.range()]));
    }

    #[test]
    fn nanite_cutout_plant_moves_both_faces_once_and_restores_bind_bytes() {
        let (scene, _, plants) = test_plant();
        let p = &plants[0];
        let mut motion = Motion::new(plants.clone());
        let mut live = scene.vertices.clone();
        fn write(out: &mut Vec<Vertex>) -> impl FnMut(u32, &[Vertex]) + '_ {
            move |first: u32, v: &[Vertex]| {
                let start = first as usize;
                out[start..start + v.len()].copy_from_slice(v);
            }
        }
        let gust = |_| Some(Quat::from_rotation_x(-0.4));
        motion.pose(p.root, gust, &mut write(&mut live));
        assert_eq!(p.writes(), 0);
        motion.select(&[0], &mut write(&mut live));
        motion.pose(p.root, gust, &mut write(&mut live));
        motion.pose(p.root, gust, &mut write(&mut live));
        assert_eq!(p.writes(), 1);
        assert_ne!(scene.vertices, live);
        for i in 0..4 {
            assert_eq!(live[i].pos, live[i + 4].pos);
            assert_eq!(live[i].color, live[i + 4].color);
            assert_eq!(live[i].color, scene.vertices[i].color);
            assert_ne!(live[i].normal, scene.vertices[i].normal);
            assert!((0..3).all(|j| scene.objects[0].min[j] <= live[i].pos[j]
                && live[i].pos[j] <= scene.objects[0].max[j]));
        }
        motion.pose(p.root, |_| None, &mut write(&mut live));
        assert_eq!(live, scene.vertices);
        motion.pose(p.root, gust, &mut write(&mut live));
        motion.pose(p.root + Vec3::X * 100., gust, &mut write(&mut live));
        assert_eq!(live, scene.vertices);
        motion.pose(p.root, gust, &mut write(&mut live));
        motion.select(&[], &mut write(&mut live));
        assert_eq!(live, scene.vertices);
        assert_eq!(p.writes(), 6);
    }
}
