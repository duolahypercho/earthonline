// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush:515,798–817
// SHA-256 c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff
// Engine/Shaders/Shared/NaniteDefinitions.h:20–29
// SHA-256 b091c91a2e0012d019e230b52b825ebe0dfca24c1cb07029c27246b53e1811df

// DecodeTriangleIndices for triangle clusters. The caller validates the
// dword range for all faces in the block. No speculative last word read.
fn nanite_local_indices(stream: u32, face: u32, bits: u32) -> vec3u {
    let width = bits + 10u;
    let bit = face * width;
    let word = stream + (bit >> 5u);
    let shift = bit & 31u;
    var code = packets[word] >> shift;
    if (shift + width > 32u) {
        code |= packets[word + 1u] << (32u - shift);
    }
    let base = code & ((1u << bits) - 1u);
    let delta0 = (code >> bits) & 31u;
    let delta1 = (code >> (bits + 5u)) & 31u;
    return vec3u(base) + vec3u(0u, delta0, delta1);
}

fn nanite_corner(remap: u32, id: u32, compact: bool) -> u32 {
    if (!compact) { return packets[remap + id]; }
    let pair = packets[remap + 1u + id / 2u];
    return packets[remap] + ((pair >> (16u * (id & 1u))) & 65535u);
}

// Earth packet wrapper. CPU validation covers the checksum and source
// vertices before upload. Bad packet ranges or local IDs emit no coverage.
fn nanite_triangle(first: u32, tri: u32, index_count: u32) -> vec3u {
    let limit = arrayLength(&packets);
    if (first >= limit || index_count > 65535u || index_count % 3u != 0u ||
        tri >= index_count / 3u) { return vec3u(0u); }
    let header = packets[first];
    let words = header & 65535u;
    let triangles = index_count / 3u;
    if (limit - first < 3u) { return vec3u(0u); }
    let compact = packets[first + 2u] >> 31u != 0u;
    let step = select(128u, 64u, compact);
    let blocks = (triangles + step - 1u) / step;
    if ((header >> 16u) != index_count || words >= index_count ||
        words > limit - first || words <= 2u + blocks) { return vec3u(0u); }

    let block_id = tri / step;
    let count = min(step, triangles - block_id * step);
    let entry = packets[first + 2u + block_id];
    let offset = (entry & 0x7fffffffu) >> 11u;
    let bits = ((entry >> 8u) & 7u) + 1u;
    let vertices = (entry & 255u) + 1u;
    let remap_words = select(vertices, 1u + (vertices + 1u) / 2u, compact);
    let order_words = (count + 2u) / 3u;
    let stream_words = (count * (bits + 10u) + 31u) / 32u;
    var end = words;
    if (block_id + 1u < blocks) {
        end = (packets[first + 3u + block_id] & 0x7fffffffu) >> 11u;
    }
    if (offset < 2u + blocks || end > words || vertices < 3u ||
        offset + remap_words + order_words + stream_words != end) { return vec3u(0u); }

    let remap = first + offset;
    let order = remap + remap_words;
    let local = tri % step;
    let inverse = packets[order + local / 3u] >> (9u * (local % 3u));
    let face = inverse & 127u;
    let rotation = (inverse >> 7u) & 3u;
    if (face >= count || rotation == 3u) { return vec3u(0u); }
    let ids = nanite_local_indices(order + order_words, face, bits);
    if (any(ids >= vec3u(vertices))) { return vec3u(0u); }
    let xyz = vec3u(nanite_corner(remap, ids.x, compact), nanite_corner(remap, ids.y, compact),
                    nanite_corner(remap, ids.z, compact));
    if (rotation == 1u) { return xyz.zxy; }
    if (rotation == 2u) { return xyz.yzx; }
    return xyz;
}
