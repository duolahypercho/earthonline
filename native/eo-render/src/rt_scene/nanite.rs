//! An exact static ray cut uses the original triangle stream, including
//! faces in nonresident leaves. Keep its vertex bounds and object identity,
//! never GPU pool addresses. The ray scene remains the sole BLAS owner.
use super::{GpuObject, RtGeom, RtKey};
use crate::cluster_geometry::shared::views::{Faces, Leaf};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Entry {
    geometry: RtGeom,
    lowest: u32,
}

/// Computed once before camera packing. Changes to the resident page table
/// or a shadow/probe command cannot change this original source range.
#[derive(Default)]
pub(crate) struct Sources(HashMap<usize, Entry>);

pub(super) fn bounds(indices: &[u32]) -> Option<(u32, u32)> {
    let (&first, rest) = indices.split_first()?;
    let (low, high) = rest
        .iter()
        .fold((first, first), |(lo, hi), &i| (lo.min(i), hi.max(i)));
    Some((low, high.checked_add(1)?))
}

impl Sources {
    pub(crate) fn add(
        &mut self,
        id: usize,
        object: &GpuObject,
        leaves: &[Leaf<'_>],
        indices: &[u32],
        models: &[std::ops::Range<usize>],
        seen: &mut Vec<bool>,
    ) -> Option<()> {
        if object.copy != 0
            || object.base_vertex < 0
            || object.index_count < 3
            || !object.index_count.is_multiple_of(3)
            || !(super::static_object_traced(object)
                || models.iter().any(|range| range.contains(&id)))
        {
            return None;
        }
        let first = object.first_index as usize;
        let source = indices.get(first..first.checked_add(object.index_count as usize)?)?;
        let cached = matches!(leaves.first()?.1, Faces::Span(_));
        seen.clear();
        if !cached {
            seen.resize(source.len() / 3, false);
        }
        let mut low = u32::MAX;
        let mut count = 0;
        for &(_, faces) in leaves {
            // A stream directory carries immutable bounds derived from the
            // verified exact cut. Do not fetch nonresident camera payloads.
            let offsets = match faces {
                Faces::Span([_, _, a, b]) if cached => {
                    low = low.min(a);
                    count = count.max(b.checked_add(1)?);
                    continue;
                }
                Faces::Offsets(src) if !cached => src,
                _ => return None,
            };
            for &offset in offsets {
                let start = offset as usize;
                if !offset.is_multiple_of(3) || std::mem::replace(seen.get_mut(start / 3)?, true) {
                    return None;
                }
                let (a, b) = bounds(source.get(start..start + 3)?)?;
                low = low.min(a);
                count = count.max(b);
            }
        }
        if seen.contains(&false) {
            return None;
        }
        let geometry = RtGeom {
            base_vertex: object.base_vertex as u32,
            vertex_count: count,
            first_index: object.first_index,
            index_count: object.index_count,
            material: object.material,
            kind: object.kind & 255,
        };
        self.0.insert(
            id,
            Entry {
                geometry,
                lowest: low,
            },
        );
        Some(())
    }

    pub(super) fn range(&self, id: usize, object: &GpuObject) -> Option<(u32, u32)> {
        let entry = self.0.get(&id)?;
        let g = entry.geometry;
        (g.first_index == object.first_index
            && g.index_count == object.index_count
            && g.base_vertex == object.base_vertex as u32
            && g.material == object.material
            && g.kind == object.kind & 255)
            .then_some((entry.lowest, g.vertex_count))
    }
}

/// Stage just the original BLAS spans and optional card plan while the
/// upload still owns its CPU arrays. No scene entry exists until the queue
/// publishes the object and its ready word together.
pub(crate) struct Model {
    group: u32,
    pub(crate) geoms: Vec<RtGeom>,
    min: glam::Vec3,
    max: glam::Vec3,
    cards: Option<Box<crate::rt_gi::lumen::scene::source::Plan>>,
    pub(crate) views: Option<crate::rt_gi::lumen::scene::multiview::Source>,
}

impl Model {
    /// Original local vertex range for an opaque part without validated
    /// camera metadata. Never use a static BLAS for vertex-shader motion.
    pub(crate) fn static_vertex_count(
        kind: u32,
        vertices: &[crate::scene::Vertex],
        indices: &[u32],
    ) -> Option<u32> {
        let mut high = *indices.first()?;
        for &index in indices {
            let v = vertices.get(index as usize)?;
            if !glam::Vec3::from(v.pos).is_finite()
                || crate::cluster_geometry::submission::moves_in_shader(kind, v)
            {
                return None;
            }
            high = high.max(index);
        }
        high.checked_add(1)
    }

    /// The direct uploader has no worker-validated spans. Reconcile the
    /// complete ordered cook, including ordinary blended parts, before
    /// allowing its opaque geometry to replace an authored stand-in.
    pub(crate) fn direct(
        objects: &[GpuObject],
        group: u32,
        source: crate::rt_gi::lumen::scene::source::Source<'_>,
        materials: &[crate::authored::GpuMaterial],
    ) -> Option<Self> {
        use crate::cluster_geometry::submission::opaque_material;
        use crate::scene::BLEND_BIT;

        let mut next = source.index_at;
        for o in objects {
            let material = materials.get(o.material as usize)?;
            if o.lod_group != group
                || o.first_index != next
                || o.index_count == 0
                || !o.index_count.is_multiple_of(3)
                || material.is_blend() != (o.kind & BLEND_BIT != 0)
            {
                return None;
            }
            next = next.checked_add(o.index_count)?;
        }
        if (next - source.index_at) as usize != source.indices.len() {
            return None;
        }
        Self::checked(objects, source.vertex_at, source.index_at, |_, o| {
            if opaque_material(materials, o.material as usize) != Ok(true) {
                return None;
            }
            let first = (o.first_index - source.index_at) as usize;
            let faces = source.indices.get(first..first + o.index_count as usize)?;
            Self::static_vertex_count(o.kind, source.vertices, faces)
        })
    }

    pub(crate) fn checked(
        objects: &[GpuObject],
        vertex_at: u32,
        index_at: u32,
        mut vertex_count: impl FnMut(usize, &GpuObject) -> Option<u32>,
    ) -> Option<Self> {
        use crate::scene::{BLEND_BIT, LOD_NEAR, NO_GROUP, ObjectKind};
        use glam::Vec3;
        let group = objects.first()?.lod_group;
        let mut geoms = Vec::new();
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        let mut triangles = 0u64;
        for (part, object) in objects.iter().enumerate() {
            if object.kind & !BLEND_BIT != ObjectKind::Model as u32
                || object.copy != 0
                || object.lod_role != LOD_NEAR
                || group == NO_GROUP
                || object.lod_group != group
                || u32::try_from(object.base_vertex).ok()? != vertex_at
            {
                return None;
            }
            // As in static_cells, blended panes are transparent to rays.
            // A missing opaque part would incorrectly suppress the far box.
            if object.kind & BLEND_BIT != 0 {
                continue;
            }
            let low = Vec3::from(object.min);
            let high = Vec3::from(object.max);
            triangles += u64::from(object.index_count / 3);
            if !low.is_finite()
                || !high.is_finite()
                || low.cmpgt(high).any()
                || object.index_count < 3
                || !object.index_count.is_multiple_of(3)
                || object.first_index < index_at
                || triangles > super::STATIC_MODEL_MAX_TRIS
                || geoms.len() >= super::STATIC_MODEL_MAX_GEOMS
            {
                return None;
            }
            let end = object.first_index.checked_add(object.index_count)?;
            if geoms.iter().any(|g: &RtGeom| {
                g.first_index < end && object.first_index < g.first_index + g.index_count
            }) {
                return None;
            }
            let count = vertex_count(part, object)?;
            vertex_at.checked_add(count)?;
            if count == 0 {
                return None;
            }
            geoms.push(RtGeom {
                base_vertex: vertex_at,
                vertex_count: count,
                first_index: object.first_index,
                index_count: object.index_count,
                material: object.material,
                kind: object.kind,
            });
            min = min.min(low);
            max = max.max(high);
        }
        (!geoms.is_empty()).then_some(Self {
            group,
            geoms,
            min,
            max,
            cards: None,
            views: None,
        })
    }

    pub(crate) fn stage(
        mut self,
        scene: &super::RtScene,
        base: u32,
        source: crate::rt_gi::lumen::scene::source::Source<'_>,
    ) -> Option<Self> {
        if scene.regional {
            return None;
        }
        self.cards = scene.prepare_cards(
            super::RtKey::Model(base),
            &self.geoms,
            self.min,
            self.max,
            source,
        );
        Some(self)
    }

    pub(crate) fn publish(self, scene: &super::RtScene, base: u32) {
        scene.add_registered_with_views(
            super::RtKey::Model(base),
            self.geoms,
            self.min,
            self.max,
            self.cards,
            Some(super::Registration::Model(self.group)),
            self.views,
        );
    }
}

struct ModelOwner {
    key: RtKey,
    emitted: bool,
}

/// One complete near model per authored building. Resolve against this
/// frame's wanted entries and usable BLASes, never all cached allocations.
/// A house item can use a Model key but carries no building registration.
#[derive(Default)]
pub(super) struct ModelOwners(HashMap<u32, ModelOwner>);

impl ModelOwners {
    pub(super) fn select(
        &mut self,
        keys: impl Iterator<Item = RtKey>,
        entries: &HashMap<RtKey, super::Entry>,
        ready: impl Fn(RtKey, &super::Entry) -> bool,
    ) {
        self.0.clear();
        for k in keys {
            if let RtKey::Model(_) = k
                && let Some(entry) = entries.get(&k)
                && let Some(group) = entry.model_group
                && ready(k, entry)
            {
                // The caller orders candidates by distance and then key.
                self.0.entry(group).or_insert(ModelOwner {
                    key: k,
                    emitted: false,
                });
            }
        }
    }

    pub(super) fn covers(&self, key: RtKey) -> bool {
        matches!(key, RtKey::FarAuthored(group) if self.0.contains_key(&group))
    }

    /// A candidate beyond the static instance cap cannot cover a mirror ray.
    pub(super) fn admitted(&self, group: u32, instances: &[RtKey]) -> bool {
        self.0
            .get(&group)
            .is_some_and(|owner| instances.binary_search(&owner.key).is_ok())
    }

    /// Reserve the earlier priority of the two representations. Simply
    /// dropping the box could leave a hole at the static instance limit.
    pub(super) fn take(
        &mut self,
        key: RtKey,
        entries: &HashMap<RtKey, super::Entry>,
    ) -> Option<RtKey> {
        let group = match key {
            RtKey::Model(_) => entries.get(&key)?.model_group,
            RtKey::FarAuthored(group) => Some(group),
            _ => None,
        };
        match group.and_then(|g| self.0.get_mut(&g)) {
            Some(owner) => (!std::mem::replace(&mut owner.emitted, true)).then_some(owner.key),
            None => Some(key),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::{Cooked, shared::views};
    use crate::{
        cluster_geometry::{Cluster, MISSING, Residency},
        scene::ObjectKind,
    };
    use bytemuck::Zeroable;

    #[test]
    fn nanite_ray_direct_upload_requires_the_whole_static_model() {
        use crate::authored::{F_ALPHA_MASK, F_BLEND, GpuMaterial};
        use crate::rt_gi::lumen::scene::source::Source;
        use crate::scene::{BLEND_BIT, LOD_NEAR, Vertex};

        let vertices = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]].map(|pos| Vertex {
            pos,
            normal: 0,
            color: 0xffffff,
        });
        let src = Source {
            vertices: &vertices,
            indices: &[0, 1, 2, 0, 2, 3, 1, 2, 3],
            vertex_at: 35,
            index_at: 73,
        };
        let mut mats = [GpuMaterial::vertex_colour(); 4];
        mats[1].flags |= F_BLEND;
        mats[3].flags |= F_ALPHA_MASK;
        let parts = [0, 1, 2].map(|i| GpuObject {
            kind: ObjectKind::Model as u32 | if i == 1 { BLEND_BIT } else { 0 },
            lod_group: 7,
            lod_role: LOD_NEAR,
            material: i,
            ..GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 73 + 3 * i, 3, 35)
        });
        let complete = Model::direct(&parts, 7, src, &mats).unwrap();
        assert_eq!(complete.group, 7);
        let spans: Vec<_> = complete
            .geoms
            .iter()
            .map(|g| (g.material, g.first_index, g.base_vertex, g.vertex_count))
            .collect();
        assert_eq!(spans, [(0, 73, 35, 3), (2, 79, 35, 4)]);

        // Missing siblings, disjoint groups, broken spans, a masked finish
        // or a spurious blend bit must leave the footprint in charge.
        assert!(Model::direct(&parts[..2], 7, src, &mats).is_none());
        assert!(Model::direct(&parts, 8, src, &mats).is_none());
        for bad in [
            GpuObject {
                lod_group: 8,
                ..parts[2]
            },
            GpuObject {
                first_index: 76,
                ..parts[2]
            },
            GpuObject {
                material: 3,
                ..parts[2]
            },
            GpuObject {
                material: 4,
                ..parts[2]
            },
            GpuObject {
                kind: parts[1].kind,
                ..parts[2]
            },
        ] {
            assert!(Model::direct(&[parts[0], parts[1], bad], 7, src, &mats).is_none());
        }
        let mut changed = vertices;
        for (normal, x) in [(26 << 24, 0.), (0, f32::NAN)] {
            changed[3].normal = normal;
            changed[3].pos[0] = x;
            assert!(
                Model::direct(
                    &parts,
                    7,
                    Source {
                        vertices: &changed,
                        ..src
                    },
                    &mats
                )
                .is_none()
            );
        }
        assert!(
            Model::direct(
                &parts,
                7,
                Source {
                    vertices: &vertices[..3],
                    ..src
                },
                &mats
            )
            .is_none()
        );
    }

    #[test]
    fn nanite_ray_models_use_only_complete_current_building_groups() {
        use super::super::{Entry as SceneEntry, far_box_cells};
        use crate::scene::{LOD_FAR, LOD_NEAR, NO_GROUP};

        // The center of this building's footprint is far from its only
        // opaque wing. The adjacent box instead overlaps that wing.
        let building = |group, x| GpuObject {
            lod_role: LOD_FAR,
            lod_group: group,
            ..GpuObject::new(ObjectKind::Building, [x, 0., 0.], [x + 4., 3., 3.], 0, 3, 0)
        };
        let boxes = far_box_cells(&[building(0, 0.), building(7, 30.)], &[0, 1, 2], 3);
        assert_eq!(boxes.len(), 2);
        let (own, neighbor) = (boxes[0].0, boxes[1].0);
        let wall = GpuObject {
            lod_role: LOD_NEAR,
            lod_group: 0,
            ..GpuObject::new(ObjectKind::Model, [30., 0., 0.], [34., 3., 3.], 4, 3, 20)
        };
        let roof = GpuObject {
            first_index: 7,
            ..wall
        };
        let checked = |parts: &[GpuObject]| Model::checked(parts, 20, 4, |_, _| Some(3));
        assert!(
            checked(&[
                wall,
                GpuObject {
                    lod_group: 7,
                    ..roof
                }
            ])
            .is_none()
        );
        assert!(
            checked(&[GpuObject {
                lod_group: NO_GROUP,
                ..wall
            }])
            .is_none()
        );
        assert!(Model::checked(&[wall, roof], 20, 4, |i, _| (i == 0).then_some(3)).is_none());

        let entry = |group| {
            let parts = [wall, roof].map(|o| GpuObject {
                lod_group: group,
                ..o
            });
            let model = checked(&parts).unwrap();
            SceneEntry {
                model_group: Some(model.group),
                geoms: model.geoms,
                min: model.min,
                max: model.max,
                triangles: 2,
                built: None,
                card_eligible: false,
            }
        };
        let model = RtKey::Model(24);
        let item = RtKey::Model(76);
        let mut entries = HashMap::from([
            (model, entry(0)),
            (
                item,
                SceneEntry {
                    model_group: None,
                    ..entry(7)
                },
            ),
        ]);
        let mut owners = ModelOwners::default();
        let wanted = [own, neighbor, item, model];
        // A cached model outside this view, or a build awaiting its
        // geometry table, cannot displace either box. Nor can a house item.
        owners.select(wanted[..3].iter().copied(), &entries, |_, _| true);
        assert!(!owners.covers(own) && !owners.covers(neighbor));
        owners.select(wanted.into_iter(), &entries, |_, e| e.ready());
        assert_eq!(owners.take(own, &entries), Some(own));
        assert_eq!(owners.take(neighbor, &entries), Some(neighbor));

        // The camera alternates physical slots without changing the ray
        // entry, even when the original box ranks ahead of its replacement.
        let mut pages = Residency::new(2, 1);
        for page in [0, 1, 0] {
            assert_eq!(pages.update(&[page], 1).len(), 1);
            owners.select(wanted.into_iter(), &entries, |_, _| true);
            assert!(owners.covers(own) && !owners.covers(neighbor));
            let cut: Vec<_> = wanted
                .into_iter()
                .filter_map(|k| owners.take(k, &entries))
                .collect();
            assert_eq!(cut, [model, neighbor, item]);
            assert!(owners.admitted(0, &cut[..1]));
            assert!(!owners.admitted(7, &cut[..1]));
            assert!(!owners.admitted(0, &[]));
        }

        entries.remove(&model);
        owners.select(wanted.into_iter(), &entries, |_, _| true);
        assert_eq!(owners.take(own, &entries), Some(own));
        // A new upload reuses the object base and both arena offsets.
        entries.insert(model, entry(7));
        owners.select(wanted.into_iter(), &entries, |_, _| true);
        let cut: Vec<_> = wanted
            .into_iter()
            .filter_map(|k| owners.take(k, &entries))
            .collect();
        assert_eq!(cut, [own, model, item]);

        // A second complete candidate for one group must not emit a
        // second instance. Only usable candidates take part in selection.
        let other = RtKey::Model(95);
        entries.insert(other, entry(7));
        for ready in [true, false] {
            let order = [other, neighbor, model];
            owners.select(order.into_iter(), &entries, |k, _| k != other || ready);
            let cut: Vec<_> = order
                .into_iter()
                .filter_map(|k| owners.take(k, &entries))
                .collect();
            assert_eq!(cut, [if ready { other } else { model }]);
        }
    }

    #[test]
    fn nanite_ray_source_tracks_exact_hits_without_registering_camera_pages() {
        // The ray points down through the second triangle. It remains
        // addressable while either physical camera page occupies the slot.
        let vertices = [
            [0., 0., 0.],
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [4., 0., 0.],
            [5., 0., 0.],
            [4., 1., 0.],
        ];
        let indices = [u32::MAX; 3].into_iter().chain(0..6).collect::<Vec<_>>();
        let object = GpuObject {
            material: 17,
            ..GpuObject::new(ObjectKind::Model, [0., 0., 0.], [5., 1., 0.], 3, 6, 1)
        };
        let mut mesh = Cooked {
            shared: true,
            object_ids: vec![0],
            coarse_indices: vec![0, 1, 2, 3, 4, 5],
            pages: vec![vec![3], vec![0]],
            ..Cooked::default()
        };
        mesh.page_report.applied = true;
        mesh.page_report.nanite_lod = true;
        for page in 0..2 {
            mesh.clusters.push(Cluster {
                page,
                coarse_first: page * 3,
                coarse_count: 3,
                fine_count: 3,
                error_m: 1.,
                ..Cluster::zeroed()
            });
        }
        let models = &[0..1];
        let export_from = |mesh: &Cooked, want_views| {
            let mut sources = Sources::default();
            let mut scratch = Vec::new();
            let rows = views::collect(mesh, &[object], want_views, |id, o, leaves| {
                let _ = sources.add(id, o, leaves, &indices, models, &mut scratch);
            });
            (sources, rows)
        };
        let (export, rows) = export_from(&mesh, true);
        assert!(rows.is_some());
        let (ray_only, no_rows) = export_from(&mesh, false);
        assert!(no_rows.is_none());
        assert_eq!(ray_only.range(0, &object), Some((0, 6)));
        assert_eq!(export.range(0, &object), Some((0, 6)));
        let mut stale = object;
        stale.material += 1;
        assert!(export.range(0, &stale).is_none());
        let cells = super::super::static_cells_ranges_export(
            &[object],
            &indices,
            7,
            models,
            false,
            Some(&export),
        );
        assert_eq!(
            cells,
            super::super::static_cells_ranges(&[object], &indices, 7, models, false)
        );
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].1.len(), 1);
        let mut table = Residency::new(2, 1);
        let mut previous = MISSING;
        for page in [0, 1, 0, 1] {
            let installed = table.update(&[page], 1);
            assert_eq!(installed.len(), 1);
            if previous != MISSING {
                assert_eq!(table.slots()[previous as usize], MISSING);
            }
            previous = page;
            let g = cells[0].1[0];
            let raw = &indices[g.first_index as usize..][..g.index_count as usize];
            let hits: Vec<_> = raw
                .chunks_exact(3)
                .enumerate()
                .filter_map(|(i, tri)| {
                    let [a, b, c] = [0, 1, 2]
                        .map(|k| glam::Vec3::from(vertices[(g.base_vertex + tri[k]) as usize]));
                    let eye = glam::vec3(4.25, 0.25, 1.);
                    let direction = -glam::Vec3::Z;
                    let p = direction.cross(c - a);
                    let det = (b - a).dot(p);
                    let u = (eye - a).dot(p) / det;
                    let q = (eye - a).cross(b - a);
                    let v = direction.dot(q) / det;
                    let t = (c - a).dot(q) / det;
                    (u >= 0. && v >= 0. && u + v <= 1. && t > 0.).then_some((i, g.material, t))
                })
                .collect();
            assert_eq!(hits, [(1, 17, 1.)]);
        }
        mesh.pages[1][0] = 3;
        let (discarded, _) = export_from(&mesh, true);
        assert!(discarded.range(0, &object).is_none());

        assert!(bounds(&[0, u32::MAX]).is_none());
    }
}
