//! Only the two verified near draws change hands. Each batch is split on
//! original index boundaries before the landmark packer remaps its vertices.
use super::{Demand, LowSource, ORIGINAL, REPLACED, is_source};
use crate::{
    camera::Camera,
    landmarks::LandmarkStatic,
    props::{prop_aabb_dist, prop_aabb_in_planes},
    scene::GpuObject,
};
use eo_landmarks::{Landmark, LandmarkSet};
use std::{collections::HashMap, ops::Range};

#[cfg(test)]
#[path = "owner_tests.rs"]
mod tests;

#[derive(Clone, Default)]
struct Rows {
    start: usize,
    original: Vec<GpuObject>,
}

#[derive(Clone)]
pub(crate) struct Site {
    pub(super) plants: Vec<LowSource>,
    draws: [Rows; 2],
    min: [f32; 3],
    max: [f32; 3],
}

impl Site {
    pub(crate) fn prepare(
        set: &LandmarkSet,
        landmark: &Landmark,
        mesh_base: usize,
        spans: &mut HashMap<usize, Vec<Range<usize>>>,
    ) -> Option<Self> {
        if !super::enabled() || landmark.version != "grove-v2" {
            return None;
        }
        let (site, trees) = set
            .grove_plantings
            .iter()
            .find(|(s, _)| s.id == landmark.id)?;
        let plants = eo_landmarks::grove::low_sources(site, trees, landmark)?;
        Self::split(landmark, plants, mesh_base, spans)
    }

    fn split(
        landmark: &Landmark,
        plants: Vec<LowSource>,
        mesh_base: usize,
        spans: &mut HashMap<usize, Vec<Range<usize>>>,
    ) -> Option<Self> {
        if plants.is_empty() || landmark.draws.iter().any(|d| d.material.wire) {
            return None;
        }
        let find = |name| landmark.draws.iter().position(|d| d.key == name);
        let (crowns, trunks) = (find("crowns")?, find("trunks")?);
        spans.insert(
            mesh_base + crowns,
            plants.iter().map(|p| p.crowns.clone()).collect(),
        );
        spans.insert(
            mesh_base + trunks,
            plants.iter().map(|p| p.trunks.clone()).collect(),
        );
        Some(Self {
            plants,
            draws: Default::default(),
            min: landmark.box_min,
            max: landmark.box_max,
        })
    }

    pub(crate) fn record(&mut self, key: &str, start: usize, objects: &mut [GpuObject]) {
        let part = match key {
            "crowns" => 0,
            "trunks" => 1,
            _ => return,
        };
        for o in objects.iter_mut() {
            o.far_first_index = ORIGINAL;
        }
        self.draws[part] = Rows {
            start,
            original: objects.to_vec(),
        };
    }

    // Check the final table, after scene assembly, before retaining any
    // destination in the props worker's renderer initialization.
    fn matches(&self, objects: &[GpuObject]) -> bool {
        let Some(first) = self.draws[0].original.first() else {
            return false;
        };
        self.draws.iter().enumerate().all(|(part, rows)| {
            rows.original.len() == self.plants.len()
                && objects.get(rows.start..rows.start + rows.original.len())
                    == Some(rows.original.as_slice())
                && rows.original.iter().zip(&self.plants).all(|(o, s)| {
                    let span = if part == 0 { &s.crowns } else { &s.trunks };
                    is_source(o)
                        && o.copy == 0
                        && o.lod_group == first.lod_group
                        && o.index_count as usize == span.len()
                        && !span.is_empty()
                })
        })
    }

    /// Both rows use the same source index. Only these dedicated static rows
    /// are written, and changes are coalesced into at most two writes per site.
    pub(super) fn publish(
        &mut self,
        selected: &[bool],
        mut write: impl FnMut(usize, &[GpuObject]),
    ) -> bool {
        let mut changed = false;
        for rows in &mut self.draws {
            let mut dirty = rows.original.len()..0;
            for (i, (&active, o)) in selected.iter().zip(&mut rows.original).enumerate() {
                let owner = if active { REPLACED } else { ORIGINAL };
                if o.far_first_index != owner {
                    o.far_first_index = owner;
                    dirty.start = dirty.start.min(i);
                    dirty.end = i + 1;
                }
            }
            if !dirty.is_empty() {
                write(rows.start + dirty.start, &rows.original[dirty]);
                changed = true;
            }
        }
        changed
    }

    pub(super) fn replaced(&self, index: usize) -> Option<[bool; 2]> {
        let [a, b] = self.draws.each_ref().map(|part| {
            match part.original.get(index)?.far_first_index {
                ORIGINAL => Some(false),
                REPLACED => Some(true),
                _ => None,
            }
        });
        Some([a?, b?])
    }

    pub(super) fn owner_rows(&self, index: usize) -> [u32; 2] {
        self.draws.each_ref().map(|part| (part.start + index) as u32)
    }

    pub(super) fn bounds(&self) -> Bounds { Bounds(self.min, self.max) }

    /// Accept only inside the near *enter* radius. This stays correct for
    /// either previous state of the GPU landmark's hysteresis bit.
    pub(super) fn demand(&self, view: &View, out: &mut [Demand]) {
        let at = view.camera.eye;
        if prop_aabb_dist(at, self.min, self.max) >= view.enter.min(MAX_REACH) {
            return;
        }
        for ((leaf, wood), d) in self.draws[0]
            .original
            .iter()
            .zip(&self.draws[1].original)
            .zip(out)
        {
            let lo = std::array::from_fn(|j| leaf.min[j].min(wood.min[j]));
            let hi = std::array::from_fn(|j| leaf.max[j].max(wood.max[j]));
            let distance = prop_aabb_dist(at, lo, hi);
            if distance >= MAX_REACH {
                continue;
            }
            // Same near edge as native coastal shrubs. Project the closest
            // surface toward the view plane for off-axis and zoomed cameras.
            let center = (glam::Vec3::from(lo) + glam::Vec3::from(hi)) * 0.5;
            let delta = center - at;
            let z = delta.dot(view.camera.forward());
            let radius = center.distance(hi.into());
            let factor = if z + radius > view.camera.near {
                (view.focal * delta.length() / (z - radius).max(view.camera.near)).clamp(1., 4.)
            } else {
                1.
            };
            if distance >= NEAR * factor {
                continue;
            }
            // pr_wind has unit attachment weights, up to 0.65 m amplitude,
            // <1.91 along and <0.81 across. Include droop and f32 rounding.
            let lo = lo.map(|v| v - 1.5);
            let hi = hi.map(|v| v + 1.5);
            let weight = 1 + ((MAX_REACH - distance) * 128.) as u16;
            if prop_aabb_in_planes(lo, hi, &view.planes) {
                d.camera = 16_384 + weight;
            }
            if view
                .c0
                .as_ref()
                .is_some_and(|sun| prop_aabb_in_planes(lo, hi, sun))
            {
                d.c0 = weight;
            }
        }
    }
}

/// Immutable site bounds for the same coarse rejection before taking
/// scene locks or snapshotting the actor list.
pub(super) struct Bounds([f32; 3], [f32; 3]);
impl Bounds {
    pub(super) fn contains(&self, eye: glam::Vec3) -> bool {
        prop_aabb_dist(eye, self.0, self.1) < MAX_REACH
    }
}

const NEAR: f32 = 16.;
const MAX_REACH: f32 = NEAR * 4.;
pub(super) struct View<'a> {
    pub camera: &'a Camera,
    pub enter: f32,
    pub planes: [[f32; 4]; 6],
    pub c0: Option<[[f32; 4]; 6]>,
    pub focal: f32,
}

#[derive(Clone)]
pub(crate) struct Sources {
    pub(super) sites: Vec<Site>,
    pub(super) ovate_blades: bool,
    pub(super) objects: wgpu::Buffer,
    pub(super) trace: Option<crate::rt_scene::grove::Bank>,
}

impl crate::Renderer {
    /// Only the exact owner table for this city may receive changing masks.
    pub fn attach_grove_sources(&mut self, landmarks: &LandmarkStatic, objects: &[GpuObject], ovate_blades: bool) {
        if !super::enabled()
            || self.debug_ids
            || self.multiplier > 1
            || landmarks.grove_sites.is_empty()
        {
            return;
        }
        if self.object_count as usize != objects.len()
            || !landmarks
                .grove_sites
                .iter()
                .all(|site| site.matches(objects))
        {
            eprintln!("startup: grove owner mismatch, retaining original near draws");
            return;
        }
        let trace = if let Some(scene) = &self.rt_scene {
            // Exact rows in the immutable initial object table. The traced
            // copy keeps this numbering, even for excluded geometry.
            let rows = landmarks.grove_sites.iter().flat_map(|site| {
                (0..site.plants.len()).map(move |i| {
                    site.owner_rows(i)
                })
            }).collect();
            let Some(bank) = scene.grove_bank(rows, objects) else {
                eprintln!("grove: missing paired RT bank or source, retaining original draws and rays");
                return;
            };
            Some(bank)
        } else {
            None
        };
        self.grove_sources = Some(Sources {
            trace,
            sites: landmarks.grove_sites.clone(),
            ovate_blades,
            objects: self.object_buf.clone(),
        });
    }
}
