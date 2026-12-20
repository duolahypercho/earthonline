// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release):
// Engine/Shaders/Private/Nanite/NaniteCullingCommon.ush:113-160, GetProjectedEdgeScales
// Engine/Shaders/Private/Nanite/NaniteClusterCulling.usf:243-297,
// ShouldVisitChildInternal and SmallEnoughToDraw (LOD only).
// Rigid world-space metres, unit instance and deformation scales. The Earth
// camera is perspective. The caller has already tested the frustum.

// Bound the inverse projected scale using the two tangents from the eye
// to the LOD sphere. A tangent behind the near plane terminates on its
// intersection circle instead. Return early for a fully clipped sphere.
fn projected_edge_scales(center: vec3f, radius: f32, forward: vec3f, near_z: f32) -> vec2f {
    let z = dot(forward, center);
    if (z + radius <= near_z) { return vec2f(0.0); }

    let dist_sq = dot(center, center);
    let x_sq = dist_sq - z * z;
    let x = sqrt(max(x_sq, 0.0));
    let radius_sq = radius * radius;
    let tangent_sq = dist_sq - radius_sq;
    let tangent = sqrt(max(tangent_sq, 0.0));
    // At the eye both rays always take the near-plane branch.
    let inv_dist_sq = 1.0 / select(dist_sq, 1.0, dist_sq == 0.0);
    var bottom = (radius * x + tangent * z) * inv_dist_sq;
    var top = (-radius * x + tangent * z) * inv_dist_sq;
    let h = near_z - z;
    let cut = sqrt(max(radius_sq - h * h, 0.0));
    if (tangent_sq < 0.0 || bottom * tangent < near_z) {
        let bx = max(x - cut, 0.0);
        bottom = near_z * inverseSqrt(bx * bx + near_z * near_z);
    }
    if (tangent_sq < 0.0 || top * tangent < near_z) {
        let tx = x + cut;
        top = near_z * inverseSqrt(tx * tx + near_z * near_z);
    }
    let spans_axis = radius_sq - x_sq >= max(h, 0.0) * max(h, 0.0);
    return vec2f(max(z - radius, near_z) * top,
                 max(z + radius, near_z) * select(bottom, 1.0, spans_axis));
}

// A parent draws only for a strict greater-than. Equality refines.
// Exact source faces have zero minimum LOD error, so the upper bound
// cannot discard this leaf. The caller retains a parent on a page miss.
fn nanite_cut(scales: vec2f, lod_scale: f32, parent_error: f32, min_error: f32) -> bool {
    return scales.x <= lod_scale * parent_error && scales.y >= lod_scale * min_error;
}

fn evaluate_lod(id: u32, c: Cluster) -> LodDecision {
    if (id >= projection.sample_info.z && (projection.page_and_cull & 0x40000u) == 0u) {
        return earth_lod(c);
    }
    let center = (c.lo + c.hi) * 0.5 - clip.eye.xyz;
    let scales = projected_edge_scales(center, length(c.hi - c.lo) * 0.5,
                                       projection.forward, projection.near_m);
    let lod_scale = projection.focal_px / projection.tolerance_px;
    let refine = nanite_cut(scales, lod_scale, c.error_m, 0.0);
    // Report pixels for the shared diagnostics. Within one view this has
    // the same ordering as the upstream threshold / scale priority.
    var pixels = 3.402823466e+38;
    if (scales.x > 0.0) { pixels = projection.focal_px * c.error_m / scales.x; }
    return LodDecision(pixels, refine);
}
