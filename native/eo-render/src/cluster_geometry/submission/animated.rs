//! Live vertex writes are safe only for exact pinned masks. The regular city
//! cull owns the object. Each leaf must also enclose the entire hinge sweep
//! before constructing the camera hierarchy and secondary-view lists.

use super::{Cooked, GpuObject, ObjectKind, Vertex, camera_cutout, exact_cutout_source, scene};
use crate::{
    authored::GpuMaterial,
    cluster_geometry::{MISSING, rigid_cutout_quad},
};
use glam::Vec3;
use std::{collections::HashMap, ops::Range};

/// One contiguous upload rotating about a fixed world pivot. Doors swing
/// around Y, rooted plants can tilt in any direction. Indices, material,
/// vertex addresses and UVs stay fixed throughout playback.
pub struct Hinge<'a> {
    pub first: u32,
    pub rest: &'a [Vertex],
    pub pivot: [f32; 3],
}

impl Hinge<'_> {
    /// The full sphere encloses a rooted plant in any gust. The ordinary
    /// cull and exact leaves must use the same envelope, even on cache hits.
    pub fn root_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let pivot = Vec3::from(self.pivot);
        let mut radius = 0f32;
        for v in self.rest {
            let r = Vec3::from(v.pos).distance(pivot);
            if !r.is_finite() {
                return None;
            }
            radius = radius.max(r);
        }
        let pad = (pivot.abs() + Vec3::splat(radius + 1.)) * (32. * f32::EPSILON);
        let extent = Vec3::splat(radius) + pad;
        let lo = pivot - extent;
        let hi = pivot + extent;
        (radius > 0. && (hi - lo).length_squared().is_finite())
            .then_some((lo.to_array(), hi.to_array()))
    }
}

#[derive(Default)]
pub struct Cutouts<'a> {
    pub hinges: Vec<Hinge<'a>>,
    sweeps: HashMap<u32, ([f32; 3], [f32; 3])>,
}

impl Cutouts<'_> {
    /// Only recover a rejected moving source if one known writer owns every
    /// referenced vertex. A shared base alone says nothing about ownership.
    pub fn admit(
        &mut self,
        id: u32,
        s: &scene::Scene,
        rows: &[GpuMaterial],
        writes: &[Range<u32>],
    ) -> bool {
        if self.hinges.is_empty() {
            return false;
        }
        let Some(o) = s.objects.get(id as usize) else {
            return false;
        };
        let Some(bounds) = self.bounds(o, &s.vertices, &s.indices, rows, writes) else {
            return false;
        };
        self.sweeps.insert(id, bounds);
        true
    }

    fn bounds(
        &self,
        o: &GpuObject,
        vertices: &[Vertex],
        indices: &[u32],
        rows: &[GpuMaterial],
        writes: &[Range<u32>],
    ) -> Option<([f32; 3], [f32; 3])> {
        let rooted = o.kind == ObjectKind::Landmark as u32
            && o.lod_role == scene::LOD_PARK_AAA
            && o.far_index_count == 0;
        let door = o.kind == ObjectKind::Model as u32 && o.lod_role == scene::LOD_ALWAYS;
        if !(rooted || door) || !camera_cutout(o, rows) {
            return None;
        }
        let valid = if o.index_count == 6 {
            rigid_cutout_quad(vertices, indices, o, rows, &[])
        } else {
            o.index_count >= 12 && exact_cutout_source(o, vertices, indices)
        };
        if !valid {
            return None;
        }
        let source = indices
            .get(o.first_index as usize..o.first_index.checked_add(o.index_count)? as usize)?;
        let start = source.iter().min()?.checked_add_signed(o.base_vertex)?;
        let end = source
            .iter()
            .max()?
            .checked_add_signed(o.base_vertex)?
            .checked_add(1)?;
        let mut owners = writes
            .iter()
            .filter(|r| !r.is_empty() && r.start < end && start < r.end);
        let span = owners.next()?;
        if span.start > start || span.end < end || owners.next().is_some() {
            return None;
        }
        let mut matching = self
            .hinges
            .iter()
            .filter(|h| h.first == span.start && h.rest.len() == span.len());
        let hinge = matching.next()?;
        let pivot = Vec3::from(hinge.pivot);
        if matching.next().is_some() || !pivot.is_finite() {
            return None;
        }
        let mut lo = Vec3::from(o.min);
        let mut hi = Vec3::from(o.max);
        if !lo.is_finite() || !hi.is_finite() || !lo.cmple(hi).all() {
            return None;
        }
        let mut radius = 0f32;
        for &i in source {
            let at = i.checked_add_signed(o.base_vertex)?;
            let rest = &hinge.rest[(at - span.start) as usize];
            let v = &vertices[at as usize];
            if bytemuck::bytes_of(v) != bytemuck::bytes_of(rest) {
                return None;
            }
            let p = Vec3::from(v.pos);
            let d = p - pivot;
            radius = radius.max(d.x.hypot(d.z));
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if rooted {
            let (min, max) = hinge.root_bounds()?;
            return (Vec3::from(o.min).cmple(Vec3::from(min)).all()
                && Vec3::from(o.max).cmpge(Vec3::from(max)).all())
            .then_some((min, max));
        }
        // Do not sample just the two end poses. An interior angle can be the
        // extremum. Include rounding in pivot + quaternion * (point - pivot).
        let extent = Vec3::new(radius, 0., radius);
        let pad = (pivot.abs() + (hi - lo).abs() + Vec3::splat(radius + 1.)) * (32. * f32::EPSILON);
        lo = lo.min((pivot - extent).with_y(lo.y)) - pad;
        hi = hi.max((pivot + extent).with_y(hi.y)) + pad;
        (hi - lo)
            .length_squared()
            .is_finite()
            .then_some((lo.to_array(), hi.to_array()))
    }

    pub fn owns(&self, id: u32) -> bool {
        self.sweeps.contains_key(&id)
    }

    /// Reattach live bounds after a cold cook or a warm cache open. Rest
    /// geometry on disk must never imply that a particular hinge is present.
    /// Return false without modifying the mesh if any leaf is not exact.
    pub fn install(&self, mesh: &mut Cooked) -> bool {
        if self.sweeps.is_empty() {
            return true;
        }
        if mesh.clusters.iter().any(|c| {
            self.owns(c.object_id)
                && (!mesh.shared
                    || !mesh.page_report.nanite_lod
                    || c.page != MISSING
                    || c.parent != 0
                    || c.children != 0
                    || c.error_m != 0.
                    || c.source_or_cone != 0
                    || c.fine_count != 0)
        }) {
            return false;
        }
        for c in &mut mesh.clusters {
            if let Some(&(lo, hi)) = self.sweeps.get(&c.object_id) {
                c.min = lo;
                c.max = hi;
            }
        }
        true
    }
}
