//! An exact static ray cut uses the original triangle stream, including
//! faces in nonresident leaves. Keep its vertex bounds and object identity,
//! never GPU pool addresses. The ray scene remains the sole BLAS owner.
use super::{GpuObject, RtGeom};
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
