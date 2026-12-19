//! Fit a placed ground floor to the current detail triangles. The source
//! model, its pins and its group-local topology stay in the resource cache.
//! All samples are in the building frame, independent of camera rebases.
use super::Exterior;
use crate::glb::{pack_normal, unpack_normal};
use eo_data::planet::{Bounds, LocalFrame, Stream};
use glam::{DMat3, DVec3, Quat, Vec3};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, sync::Arc};

pub(super) struct Foundation {
    positions: Vec<[f32; 3]>,
    normals: Vec<u32>,
    revision: [u8; 32],
}

// The package kit's threshold and door bottoms end at 20 mm. The first
// standard window sill starts at 800 mm. Move the entire threshold, then
// taper through the plinth without moving the upper facade or roof.
const THRESHOLD: f64 = 0.02;
const SILL: f64 = 0.8;

/// Preserve at least half the height of the plinth even on steep terrain.
/// Larger differences require a stepped foundation, not inverted triangles.
pub fn foundation_height(y: f64, grade: f64) -> f64 {
    let span = SILL - THRESHOLD;
    let weight = ((SILL - y) / span).clamp(0., 1.);
    y + weight * grade.clamp(-span / 2., span / 2.)
}

impl Exterior {
    pub fn positions(&self) -> &[[f32; 3]] {
        self.foundation
            .as_ref()
            .map_or(&self.model.positions, |f| &f.positions)
    }

    pub fn normals(&self) -> &[u32] {
        self.foundation
            .as_ref()
            .map_or(&self.model.normals, |f| &f.normals)
    }

    /// The placed mesh can change when relief changes, even when the
    /// package and its producer are byte-identical.
    pub fn geometry_revision(&self) -> [u8; 32] {
        self.foundation
            .as_ref()
            .map_or(self.placement.resource.revision, |f| f.revision)
    }

    pub fn fit_foundation(&mut self, stream: &Stream) {
        let m = &self.model;
        self.foundation = None;
        self.placement.local_bounds = Bounds {
            min: m.min.map(f64::from),
            max: m.max.map(f64::from),
        };
        if self.placement.survey.is_none() || m.min[1] > 0. || m.max[1] <= SILL as f32 {
            return;
        }
        let frame = LocalFrame::at(self.placement.anchor);
        let axes = DMat3::from_cols_array_2d(&self.placement.basis);
        let mut grades = HashMap::new();
        let mut positions = m.positions.clone();
        for [x, y, z] in &mut positions {
            if *y >= SILL as f32 {
                continue;
            }
            let grade = grades.entry([x.to_bits(), z.to_bits()]).or_insert_with(|| {
                let foot = axes * DVec3::new(*x as f64, 0., *z as f64);
                let site = frame.world(foot.to_array()).geodetic()?;
                let hit = DVec3::from_array(frame.local(stream.detail_surface(site)?));
                Some((hit - foot).dot(axes.y_axis))
            });
            // At a cut boundary never mix two resolutions within one wall.
            let Some(dy) = *grade else { return };
            *y = foundation_height(*y as f64, dy) as f32;
        }
        if positions == m.positions {
            return;
        }
        // Rotate authored vertex normals with each affected face. UV
        // splits keep hard corners separate. Weight by the original area.
        let mut sums = vec![Vec3::ZERO; positions.len()];
        for tri in m.indices.chunks_exact(3) {
            let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
            if ids.iter().all(|&i| m.positions[i][1] >= SILL as f32) {
                continue;
            }
            let face = |points: &[[f32; 3]]| {
                let [a, b, c] = ids.map(|i| Vec3::from(points[i]));
                (b - a).cross(c - a)
            };
            let before = face(&m.positions);
            let after = face(&positions);
            let (Some(a), Some(b)) = (before.try_normalize(), after.try_normalize()) else {
                continue;
            };
            let rotation = Quat::from_rotation_arc(a, b);
            for i in ids {
                sums[i] += rotation * unpack_normal(m.normals[i]) * before.length();
            }
        }
        let normals: Vec<_> = sums
            .into_iter()
            .zip(&m.normals)
            .map(|(n, &old)| n.try_normalize().map_or(old, pack_normal))
            .collect();
        self.placement.local_bounds.min[1] = positions
            .iter()
            .map(|p| f64::from(p[1]))
            .fold(f64::INFINITY, f64::min);
        let mut hash = Sha256::new();
        hash.update(self.placement.resource.revision);
        hash.update(bytemuck::cast_slice(&positions));
        hash.update(bytemuck::cast_slice(&normals));
        self.foundation = Some(Arc::new(Foundation {
            positions,
            normals,
            revision: hash.finalize().into(),
        }));
    }
}
