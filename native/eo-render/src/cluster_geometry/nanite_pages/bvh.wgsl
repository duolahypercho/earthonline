// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. This file contains Modified Code under that EULA.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush, FHierarchyNodeSlice,
// UnpackHierarchyNodeSlice, GetHierarchyNodeOffset, GetHierarchyNodeSlice.
// Engine/Shaders/Shared/NaniteDefinitions.h, hierarchy field widths.
// Earth stores rigid nodes in packets at a caller-supplied dword offset.
// Assembly, bones and the independent ray residency bit remain in the wire layout.

struct HierarchySlice {
    lod_bounds: vec4f,
    center: vec3f,
    extent: vec3f,
    min_error: f32,
    max_parent_error: f32,
    child_ref: u32,
    count: u32,
    range_key: u32,
    enabled: bool,
    loaded: bool,
    leaf: bool,
}

fn unpack_hierarchy_slice(root_word: u32, node: u32, child: u32) -> HierarchySlice {
    let base = root_word + 60u * node;
    let a = base + 4u * child;
    let b = a + 16u;
    let c = a + 32u;
    let d = base + 48u + 3u * child;
    let lod = vec4u(packets[a], packets[a+1u], packets[a+2u], packets[a+3u]);
    let center = vec3u(packets[b], packets[b+1u], packets[b+2u]);
    let extent = vec3u(packets[c], packets[c+1u], packets[c+2u]);
    let errors = unpack2x16float(packets[b+3u]);
    let ref_word = packets[c+3u];
    let key = packets[d];
    let count = (packets[d+1u] >> 16u) & 511u;
    let leaf = key != 0xffffffffu;
    // Empty slots are zero-filled. Loaded alone cannot establish visibility.
    return HierarchySlice(bitcast<vec4f>(lod), bitcast<vec3f>(center), bitcast<vec3f>(extent),
        errors.y, errors.x, ref_word, count, select(0u, key, leaf),
        key != 0u || count != 0u, ref_word != 0xffffffffu, leaf);
}
