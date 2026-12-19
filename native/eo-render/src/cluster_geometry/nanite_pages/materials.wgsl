// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Shaders/Shared/NaniteDefinitions.h:22–32
//   SHA-256 b091c91a2e0012d019e230b52b825ebe0dfca24c1cb07029c27246b53e1811df
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush:572–623 MaterialEncoding
//   SHA-256 c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff
// Engine/Shaders/Private/Nanite/NaniteAttributeDecode.ush:195–267
//   DecodeMaterialRange and GetRelativeMaterialIndex
//   SHA-256 c5685517b18528228b24f90d67cb1b8bedc54d474b023c093bdabff77d285da4

// Rigid triangles only. The caller binds material_words as a read-only
// storage array<u32>. table_base is the page start in that array, in words.
// The returned index addresses the object's material remap. Slot zero is valid.
fn nanite_material_slot(encoding: u32, count: u32, triangle: u32, table_base: u32) -> u32 {
    if (count > 128u || triangle >= count) {
        return 0xffffffffu;
    }
    if (encoding < 0xfe000000u) {
        let first = ((encoding >> 18u) & 127u) + 1u;
        let second = encoding >> 25u;
        if (second > first || first + second > count || count - first - second > second) {
            return 0xffffffffu;
        }
        let shift = select(0u, select(6u, 12u, triangle >= first + second), triangle >= first);
        return (encoding >> shift) & 63u;
    }

    let offset = encoding & 0x7ffffu;
    let entries = ((encoding >> 19u) & 63u) + 1u;
    let capacity = arrayLength(&material_words);
    if (entries < 4u || entries > count || table_base > capacity || offset + entries > capacity - table_base) {
        return 0xffffffffu;
    }
    for (var i = 0u; i < entries; i++) {
        let range_word = material_words[table_base + offset + i];
        let start = range_word & 255u;
        let length = (range_word >> 8u) & 255u;
        if (triangle >= start && triangle < start + length && start + length <= count) {
            return (range_word >> 16u) & 63u;
        }
    }
    return 0xffffffffu;
}
