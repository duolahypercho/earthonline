// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Shaders/Private/Nanite/NaniteStreaming.ush:20-49, RequestPageRange.
// Engine/Shaders/Shared/NaniteDefinitions.h:43,94-106,127-129.
// Engine/Source/Runtime/Renderer/Private/DeferredShadingRenderer.cpp:1477-1482.
// Engine/Source/Runtime/Engine/Public/Rendering/NaniteResources.h:263-289.
// Camera category 3, no debug magic or ray tracing. Earth has one local
// page table per dispatch. Fold the upstream per-page maximum into the
// atomic write instead of appending one GPU request per visible group.

fn request_range(key: u32, priority: f32) {
    let count = key & 31u;
    let start = (key >> 5u) & 0x01ffffffu;
    // Only direct ranges with streaming pages. Multi-range keys need a
    // separate dictionary. Roots here live outside the page table.
    if ((key & 0xc0000000u) != 0x40000000u || count == 0u ||
        start == 0x01ffffffu || start + count > arrayLength(&resident)) {
        return;
    }
    let packed = clamp((3u << 30u) | (bitcast<u32>(priority) >> 2u), 1u, 0xffffffe0u);
    for (var i = 0u; i < count; i++) {
        atomicMax(&feedback[28u + start + i], packed);
    }
}

fn request_page(page: u32, priority: f32) {
    if (page < 0x01ffffffu) {
        request_range(0x40000001u | (page << 5u), priority);
    }
}
