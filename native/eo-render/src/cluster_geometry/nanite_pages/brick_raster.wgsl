// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Shaders/Private/Nanite/Voxel/Voxel.ush:38–143,179–192
//   FRay, FDDA, InitDDA, StartDDA, NextTime, StepDDA, Intersect(center, extent)
//   SHA-256 d4df50a43b11dcaf9b19546567072cc26b912bbcbe8c0dd2d8b09671a1cb7c6a
// Engine/Shaders/Private/Nanite/NaniteRasterizer.usf:1221–1304,1567–1570,
//   1600–1604,1638 ProcessBrickPixel and ClusterTraceBricks
//   SHA-256 48b30117b61050f9bfc9ef3cce53880f1a1b4d6198770aaacca2dce153b4f0a5
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush:819–837 FBrick fields
//   SHA-256 c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff

// One decoded brick, in voxel units. The caller subtracts Brick.StartPos
// from the ray origin and handles view clipping and depth projection.
// Guard voxel < 64u and BrickMax before indexing attributes. A grazing ray
// can advance beyond the brick before the upstream first mask test.
struct NaniteBrickHit {
    voxel: u32,  // x + 4*y + 16*z, 0xffffffffu on miss
    time: f32,   // unprojected midpoint on the input ray
}

// Use the nonzero base direction before per-pixel offsets and inverse skinning.
fn nanite_brick_bias(base_direction: vec3f) -> f32 {
    return 0.04 / length(base_direction);
}

fn nanite_trace_brick(
    origin: vec3f,
    direction: vec3f,
    brick_max: vec3u,
    reverse_bits: vec2u,
    bias: f32,
) -> NaniteBrickHit {
    let miss = NaniteBrickHit(0xffffffffu, 0.0);
    let dir = select(direction, vec3f(1e-8), abs(direction) < vec3f(1e-8));
    let inv = vec3f(1.0) / dir;
    let half_max = vec3f(brick_max) * 0.5;
    let center = (half_max - origin) * inv;
    let extent = abs(inv) * half_max;
    let lo = center - extent;
    let hi = center + extent;
    var enter = max(lo.x, max(lo.y, lo.z));
    var exit_time = min(hi.x, min(hi.y, hi.z));
    // Intersect(center, extent) replaces the ray interval. The upstream
    // visibility test precedes the inward bias at both ends.
    if (enter >= exit_time) {
        return miss;
    }
    enter += bias;
    exit_time -= bias;

    let positive = dir >= vec3f(0.0);
    let stride = vec3i(1, 4, 16);
    let delta = select(-stride, stride, positive);
    // Keep the same two f32 roundings as the source reference and CPU
    // walker. Without the intermediate bit pattern Metal can fuse the
    // multiply-add and move a boundary hit into the neighbouring cell.
    // Canonicalizing the sign of zero changes no integer cell or crossing.
    let travel = bitcast<vec3u>(dir * enter);
    let offset = bitcast<vec3f>(select(travel,vec3u(0u),travel == vec3u(0x80000000u)));
    let position = origin + offset;
    let cell = vec3i(floor(position));
    var voxel = u32(cell.x + cell.y * 4 + cell.z * 16);
    let to_plane = select(vec3f(0.0), vec3f(1.0), positive) - fract(position);
    var crossing = vec3f(enter) + to_plane * inv;

    for (var test = 0u; test < 10u; test++) {
        let next_time = min(crossing.x, min(crossing.y, crossing.z));
        let word = select(reverse_bits.x, reverse_bits.y, voxel < 32u);
        if (((word << (voxel & 31u)) & 0x80000000u) != 0u) {
            return NaniteBrickHit(voxel, 0.5 * (enter + next_time));
        }
        enter = next_time;
        if (enter >= exit_time) {
            break;
        }
        // StepDDA advances one axis per test, including at tied crossings.
        if (crossing.x == next_time) {
            crossing.x += abs(inv.x);
            voxel += u32(delta.x);
        } else if (crossing.y == next_time) {
            crossing.y += abs(inv.y);
            voxel += u32(delta.y);
        } else {
            crossing.z += abs(inv.z);
            voxel += u32(delta.z);
        }
    }
    return miss;
}
