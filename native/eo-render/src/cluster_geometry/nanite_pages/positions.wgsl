// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Original source paths and SHA-256:
// Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncode.cpp:234–387
// 26c81ef5dc84a38cf8122c7c149f64a8fbc8737f5580517e6bcf80b7dfe34c96
// Engine/Source/Runtime/Core/Public/GenericPlatform/GenericPlatformMath.h:333–336
// d14d2f9d5e89e34bc0db5d7aec925ae699547ef33bd2d4e20f7d3d367ce30bbb
// Engine/Shaders/Shared/NaniteDefinitions.h:25–26,167,176–180
// b091c91a2e0012d019e230b52b825ebe0dfca24c1cb07029c27246b53e1811df
// Engine/Shaders/Private/Nanite/NaniteTranscode.usf:482,533–537
// 80cac1abe0548c74b41276ba04c36477948e28d9954d2d670e8c83af78280610
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush:514–523,1045–1072
// c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff

// GetClusterPosition for one axis of the runtime stream. A zero-bit
// axis consumes no words. Avoid reading beyond the last dword, unlike a
// padded UE page on which Load3 can unconditionally fetch three words.
fn nanite_position_axis(start: u32, bit: u32, width: u32) -> u32 {
    if (width == 0u) { return 0u; }
    let word = start + (bit >> 5u);
    let shift = bit & 31u;
    var value = packets[word] >> shift;
    if (shift + width > 32u) {
        value |= packets[word + 1u] << (32u - shift);
    }
    return value & ((1u << width) - 1u);
}

// Rigid DecodePosition. Earth stores the vertex count minus one in
// the high byte of the position-only header. first is a word address.
fn nanite_position(first: u32, vertex: u32) -> vec3f {
    let limit = arrayLength(&packets);
    if (first >= limit || limit - first < 4u) { return vec3f(0.0); }
    let fields = packets[first + 3u];
    let count = (fields >> 24u) + 1u;
    let exponent = i32((fields >> 3u) & 63u) - 20;
    let widths = (vec3u(fields) >> vec3u(9u, 14u, 19u)) & vec3u(31u);
    let total = widths.x + widths.y + widths.z;
    let stream = first + 4u;
    if (vertex >= count || any(widths > vec3u(21u)) || (fields & 7u) != 0u ||
        (count * total + 31u) / 32u > limit - stream) {
        return vec3f(0.0);
    }
    let bit = vertex * total;
    let offset = vec3i(
        i32(nanite_position_axis(stream, bit, widths.x)),
        i32(nanite_position_axis(stream, bit + widths.x, widths.y)),
        i32(nanite_position_axis(stream, bit + widths.x + widths.y, widths.z))
    );
    let origin = bitcast<vec3i>(vec3u(packets[first], packets[first + 1u], packets[first + 2u]));
    if (any(origin > vec3i(2147483647) - offset)) { return vec3f(0.0); }
    let scale = bitcast<f32>(u32(127 - exponent) << 23u);
    return vec3f(origin + offset) * scale;
}
