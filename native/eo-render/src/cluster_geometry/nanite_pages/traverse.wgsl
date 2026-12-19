// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Shaders/Private/Nanite/NaniteHierarchyTraversalCommon.ush:15-68
// Engine/Shaders/Private/Nanite/NaniteHierarchyTraversal.ush:58-198,220-233
// Engine/Shaders/Private/Nanite/NaniteClusterCulling.usf:243-269,535-541.
// One rigid camera class, ping-pong node streams, one input cluster per
// leaf. Earth keeps the object cull's original occlusion/late-pass routes.
// Each output cluster has one 32-lane assembly group, not one lane.

struct TraversalInfo {
    roots: u32, root_word: u32, budget: u32, kit_count: u32,
}
@group(0) @binding(11) var<storage, read> draw_candidates: array<u32>;
@group(0) @binding(12) var<storage, read> current_nodes: array<u32>;
@group(0) @binding(13) var<storage, read_write> next_nodes: array<atomic<u32>>;
@group(0) @binding(14) var<storage, read_write> out_candidates: array<atomic<u32>>;
@group(0) @binding(16) var<uniform> traversal: TraversalInfo;

// The kit banks use the stock Earth path. Candidate arguments and indices
// share a buffer, read-only in both the indirect dispatch and the shader.
fn cluster_for_group(group: u32) -> u32 {
    let kit = draw_candidates[3];
    if (group < kit) { return projection.sample_info.z + group; }
    return draw_candidates[4u + group - kit];
}

fn node_group_count(count: u32) -> u32 {
    return clamp(traversal.budget, (count + 15u) >> 4u, count);
}

fn node_split(count: u32) -> vec2u {
    let budget = min(traversal.budget, count);
    if (count <= budget * 4u) {
        return vec2u(2u, (budget * 4u - count) / 3u);
    }
    let capacity = budget * 16u;
    return vec2u(1u, (capacity - min(capacity, count)) / 12u);
}

fn init_next(groups: u32, count: u32) {
    atomicStore(&next_nodes[0], groups);
    atomicStore(&next_nodes[1], 1u);
    atomicStore(&next_nodes[2], 1u);
    atomicStore(&next_nodes[3], count);
}

@compute @workgroup_size(1)
fn reset_frontier() { init_next(0u, 0u); }

@compute @workgroup_size(64)
fn seed_frontier(@builtin(global_invocation_id) thread: vec3u) {
    let i = thread.x;
    if (i == 0u) {
        init_next(node_group_count(traversal.roots), traversal.roots);
        atomicStore(&out_candidates[0], traversal.kit_count);
        atomicStore(&out_candidates[1], 1u);
        atomicStore(&out_candidates[2], 1u);
        atomicStore(&out_candidates[3], traversal.kit_count);
    }
    if (i >= traversal.roots) { return; }
    let at = traversal.root_word + i * 2u;
    let visible = routes[packets[at]] >= 2u;
    atomicStore(&next_nodes[8u + 2u*i], select(0xffffffffu, packets[at+1u], visible));
    atomicStore(&next_nodes[9u + 2u*i], 0u);
}

fn box_visible(slice: HierarchySlice) -> bool {
    // A center/extent conversion can round either end inward. The exact
    // cluster min/max test still runs on every surviving candidate.
    let margin = (abs(slice.center) + slice.extent) * 4.76837158e-7 + vec3f(1.e-6);
    for (var i = 0u; i < 6u; i++) {
        let p = clip.planes[i];
        let v = slice.center + select(-slice.extent-margin, slice.extent+margin, p.xyz>=vec3f(0.));
        if (dot(p.xyz, v) + p.w < 0.) { return false; }
    }
    return true;
}

fn visit_group(slice: HierarchySlice) -> bool {
    if (slice.range_key == 0u) { return true; } // pinned
    let scales = projected_edge_scales(slice.lod_bounds.xyz - clip.eye.xyz, slice.lod_bounds.w,
                                       projection.forward, projection.near_m);
    let lod_scale = projection.focal_px / projection.tolerance_px;
    let threshold = lod_scale * slice.max_parent_error;
    // Half precision and different CPU and GPU sphere rounding can only
    // widen this filter. Resolve near-equality on the same GPU as the parent.
    let padding = max(1.e-4, abs(threshold)*1.e-4);
    if (scales.x > threshold + padding || scales.y < lod_scale * slice.min_error) {
        return false;
    }
    var parent = clusters[slice.child_ref].parent;
    var priority = 0.;
    // The scene stores draw fallback links, separate from the spatial BVH.
    // An independently uploaded child cannot bypass an out-of-cut ancestor.
    for (var level = 0u; parent != 0u; level++) {
        let p = clusters[parent - 1u];
        let decision = evaluate_lod(parent - 1u, p);
        if (!decision.refine) { return false; }
        if (level == 0u) {
            priority = decision.pixels / projection.tolerance_px;
        } else if (resident[p.page] == 0xffffffffu) { return false; }
        parent = p.parent;
    }
    request_range(slice.range_key, priority);
    return resident[(slice.range_key >> 5u) & 0x1ffffffu] != 0xffffffffu;
}

@compute @workgroup_size(64)
fn walk_frontier(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let count = current_nodes[3];
    let split = node_split(count);
    let depth = split.x + u32(group.x < split.y);
    let base_nodes = 64u >> (2u * split.x);
    let start = group.x * base_nodes - min(group.x, split.y) * (base_nodes - (base_nodes >> 2u));
    let index = start + (lane >> (2u * depth));
    if (index >= count) { return; }
    let root = current_nodes[8u + 2u*index];
    if (root == 0xffffffffu) { return; }
    var parent = current_nodes[9u + 2u*index];
    var below = 2u * (depth - 1u);
    var data = unpack_hierarchy_slice(root, parent, (lane >> below) & 3u);
    // A shallow leaf owns only the lane with zero remaining child bits.
    // Descending a loaded internal node has no external side effects.
    for (var i = 0u; i < 2u && below > 0u; i++) {
        if (!data.loaded || data.leaf) {
            if ((lane & ((1u << below) - 1u)) != 0u) { return; }
            break;
        }
        parent = data.child_ref;
        below -= 2u;
        data = unpack_hierarchy_slice(root, parent, (lane >> below) & 3u);
    }
    if (!data.enabled) { return; }
    let counters = projection.sample_info.y - 4u;
    atomicAdd(&feedback[counters], 1u);
    if (!box_visible(data)) { return; }
    if (data.leaf) {
        if (!data.loaded || !visit_group(data)) { return; }
        let dest = atomicAdd(&out_candidates[0], 1u) - traversal.kit_count;
        if (dest >= arrayLength(&out_candidates) - 4u) {
            atomicAdd(&feedback[counters+3u], 1u);
            return;
        }
        atomicStore(&out_candidates[4u + dest], data.child_ref);
        atomicAdd(&feedback[counters+1u], 1u);
    } else if (data.loaded) {
        let dest = atomicAdd(&next_nodes[3], 1u);
        if (dest >= (arrayLength(&next_nodes) - 8u) / 2u) {
            atomicAdd(&feedback[counters+3u], 1u);
            return;
        }
        atomicStore(&next_nodes[8u + 2u*dest], root);
        atomicStore(&next_nodes[9u + 2u*dest], data.child_ref);
        atomicMax(&next_nodes[0], node_group_count(dest + 1u));
    }
}
