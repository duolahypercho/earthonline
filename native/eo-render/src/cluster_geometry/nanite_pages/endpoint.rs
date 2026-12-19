// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// The packet scale and the normal/UV weights below are adapted from
// https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Source/Developer/NaniteBuilder/Private/Cluster.cpp:956–1051,
//   1463–1481 FCluster::SimplifyTriangles and triangle surface area
//   SHA-256 4060bee34334e1fa29bb49aae147606f69f83748f22a407ae42977413e76695d
// Engine/Source/Runtime/Core/Public/Math/UnrealMathUtility.h:202,205
//   SHA-256 78cbc90888fe6d753ffd8ada4ec29d967aceaf020613e6124f31f8e7650a5a73
//
// The projection, accumulation and endpoint evaluation are independently
// written Earth code using Hugues Hoppe, "New quadric metric for simplifying
// meshes with appearance attributes", IEEE Visualization 1999, pp. 59–66.
// https://hhoppe.com/proj/newqem/

//! Rank already admissible contractions of an interior vertex to an existing
//! neighbor. Geometry, normals and UVs on every destination-only face stay
//! fixed, so those faces contribute zero. The caller enforces the link,
//! boundary, UV winding and shading constraints and measures displacement.

use glam::{DMat3, DVec3, Vec2, Vec3};

#[derive(Clone, Copy)]
pub(crate) struct Corner {
    pub(crate) position: [f32; 3],
    pub(crate) normal: [f32; 3],
    pub(crate) uv: [f32; 2],
}

pub(crate) struct Metric {
    corners: Vec<Corner>,
}

impl Metric {
    /// Match SimplifyTriangles with a single interpolated UV channel and
    /// unit normal weights. Like the position codec, use Earth metres as
    /// the native coordinate unit. Indirect UVs require the caller's fallback.
    pub(crate) fn new(corners: impl IntoIterator<Item = Corner>, ids: &[usize]) -> Option<Self> {
        if ids.is_empty() || !ids.len().is_multiple_of(3) {
            return None;
        }
        let mut corners: Vec<_> = corners.into_iter().collect();
        let mut area = 0.0f32;
        let mut uv_area = 0.0f32;
        for tri in ids.chunks_exact(3) {
            let a = corners.get(tri[0])?;
            let b = corners.get(tri[1])?;
            let c = corners.get(tri[2])?;
            let [p, q, r] = [a, b, c].map(|v| Vec3::from(v.position));
            area += 0.5 * (q - p).cross(p - r).length();
            let [s, t, u] = [a, b, c].map(|v| Vec2::from(v.uv));
            uv_area += (0.5 * (t - s).perp_dot(u - s)).abs();
        }
        if !area.is_finite() || !uv_area.is_finite() {
            return None;
        }
        let count = (ids.len() / 3) as f32;
        // Change only the exponent so scaling introduces no mantissa roundoff.
        let size = (area / count).sqrt().max(0.00002);
        let exponent = |v: f32| (v.to_bits() >> 23) as i32;
        let shift = (exponent(0.25) - exponent(size)).clamp(-126, 127);
        let scale = f32::from_bits(((shift + 127) as u32) << 23);
        let uv_weight = 1.0 / (128.0 * (uv_area / count).sqrt().max(1.0 / 1024.0));
        for v in &mut corners {
            v.position = v.position.map(|x| x * scale);
            v.uv = v.uv.map(|x| x * uv_weight);
            if !v
                .position
                .iter()
                .chain(&v.normal)
                .chain(&v.uv)
                .all(|x| x.is_finite())
            {
                return None;
            }
        }
        Some(Self { corners })
    }

    /// Accumulate one quadratic form per moving fan. Reuse it across all
    /// candidate endpoints, including both faces that disappear on collapse.
    pub(crate) fn fan(&self, center: usize, arcs: &[(usize, usize)]) -> Option<Fan<'_>> {
        let origin = self.corners.get(center)?;
        let mut result = Fan {
            metric: self,
            origin,
            area: 0.0,
            matrix: DMat3::ZERO,
            gradients: [DVec3::ZERO; 5],
        };
        for &(a, b) in arcs {
            let (u, du) = origin.delta(self.corners.get(a)?);
            let (v, dv) = origin.delta(self.corners.get(b)?);
            let n = u.cross(v);
            let length = n.length();
            if length == 0.0 {
                return None;
            }
            let area = 0.5 * length;
            let normal = n / length;
            // Dual edge vectors give the barycentric coordinates of the
            // orthogonal projection. Each attribute is affine on the face.
            let s = v.cross(normal) / length;
            let t = normal.cross(u) / length;
            result.area += area;
            result.matrix += outer(normal) * area;
            for k in 0..5 {
                let g = s * du[k] + t * dv[k];
                result.gradients[k] += g * area;
                result.matrix += outer(g) * area;
            }
        }
        (result.area > 0.0).then_some(result)
    }
}

impl Corner {
    fn delta(&self, other: &Self) -> (DVec3, [f64; 5]) {
        let point =
            DVec3::from(other.position.map(f64::from)) - DVec3::from(self.position.map(f64::from));
        let [x, y, z] = (Vec3::from(other.normal) - Vec3::from(self.normal)).to_array();
        let [u, v] = (Vec2::from(other.uv) - Vec2::from(self.uv)).to_array();
        (point, [x, y, z, u, v].map(f64::from))
    }
}

fn outer(v: DVec3) -> DMat3 {
    DMat3::from_cols(v * v.x, v * v.y, v * v.z)
}

pub(crate) struct Fan<'a> {
    metric: &'a Metric,
    origin: &'a Corner,
    area: f64,
    matrix: DMat3,
    gradients: [DVec3; 5],
}

impl Fan<'_> {
    /// Sum of face area times squared plane distance and squared attribute
    /// residuals, in scaled space. Use solely for ranking. The caller's
    /// geometric movement bound in metres remains the LOD error.
    pub(crate) fn score(&self, endpoint: usize) -> Option<f32> {
        let vertex = self.metric.corners.get(endpoint)?;
        // The candidate is an existing f32 position in the fan's local frame.
        // Subtract its stored attributes in f64 to avoid losing small residuals.
        let p = (Vec3::from(vertex.position) - Vec3::from(self.origin.position)).as_dvec3();
        let attributes = vertex
            .normal
            .iter()
            .chain(&vertex.uv)
            .zip(self.origin.normal.iter().chain(&self.origin.uv))
            .map(|(&to, &from)| f64::from(to) - f64::from(from));
        let plane_and_projection = p.dot(self.matrix * p);
        let mut endpoint_term = 0.0;
        let mut cross_term = 0.0;
        for (value, gradient) in attributes.zip(self.gradients) {
            endpoint_term += value * value;
            cross_term += value * p.dot(gradient);
        }
        let positive = plane_and_projection + self.area * endpoint_term;
        let error = positive - 2.0 * cross_term;
        // An affine chart on a planar surface can cancel exactly. Preserve
        // distance tie-breaking when the residual is only f64 roundoff.
        let score = if error <= 32.0 * f64::EPSILON * positive.abs() {
            0.0
        } else {
            error as f32
        };
        score.is_finite().then_some(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAN: [(usize, usize); 4] = [(1, 2), (2, 3), (3, 4), (4, 1)];
    const IDS: [usize; 12] = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1];

    fn patch() -> [Corner; 5] {
        [[0., 0.], [1., 0.], [0., 1.], [-1., 0.], [0., -1.]].map(|[x, y]| Corner {
            position: [x, y, 0.],
            normal: [0., 0., 1.],
            uv: [x, y],
        })
    }

    fn scores(corners: [Corner; 5]) -> [f32; 4] {
        let metric = Metric::new(corners, &IDS).unwrap();
        let fan = metric.fan(0, &FAN).unwrap();
        [1, 2, 3, 4].map(|v| fan.score(v).unwrap())
    }

    #[test]
    fn every_endpoint_on_an_affine_chart_has_zero_cost() {
        assert_eq!(scores(patch()), [0.0; 4]);
    }

    #[test]
    fn chart_distortion_changes_endpoint_ranking() {
        let mut p = patch();
        p[1].uv[0] = 0.5;
        let error = scores(p);
        // Four equal-area faces. X crosses two different U gradients.
        // Y stays on their common line. The geometric displacement is equal.
        assert_eq!(error, [1.01725254e-5, 0.0, 1.01725254e-5, 0.0]);
        // A common UV scale cancels against the packet's UV weighting.
        for v in &mut p {
            v.uv = v.uv.map(|x| x * 16.0);
        }
        assert_eq!(scores(p), error);
    }

    #[test]
    fn normals_penalize_the_shorter_edge_across_a_shading_change() {
        let mut p = patch();
        p[1].normal = [0.6, 0.0, 0.8];
        let error = scores(p);
        assert!((error[0] - 0.1).abs() < 1e-7);
        assert_eq!(error[1], 0.0);
        p[1].position[0] = 0.75;
        p[1].uv[0] = 0.75;
        let error = scores(p);
        assert!(error[0] > error[1]);
    }

    #[test]
    fn a_fold_uses_plane_distance_and_the_packet_exponent() {
        let mut p = patch();
        p[1].position[2] = 0.25;
        let error = scores(p);
        assert_eq!(error, [0.00390625, 0.0, 0.003789728, 0.0]);
        // The power-of-two scale cancels the change in coordinate units.
        for v in &mut p {
            v.position = v.position.map(|x| 8.0 * x + 32.0);
        }
        assert_eq!(scores(p), error);
    }

    #[test]
    fn unsupported_indirection_and_bad_indices_use_the_callers_fallback() {
        let mut p = patch();
        p[1].uv[1] = f32::NAN;
        assert!(Metric::new(p, &IDS).is_none());
        assert!(Metric::new(patch(), &[]).is_none());
        assert!(Metric::new(patch(), &IDS[..5]).is_none());
        assert!(Metric::new(patch(), &[0, 1, 5]).is_none());
        let metric = Metric::new(patch(), &IDS).unwrap();
        assert!(metric.fan(5, &FAN).is_none());
        assert!(metric.fan(0, &[(1, 1)]).is_none());
        assert!(metric.fan(0, &[(1, 5)]).is_none());
        assert!(metric.fan(0, &FAN).unwrap().score(5).is_none());
    }
}
