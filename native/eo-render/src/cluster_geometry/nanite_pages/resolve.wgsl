// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Original shader files (SHA-256) under Engine/Shaders/Private/Nanite/:
// NaniteDataDecode.ush:557–560,1010–1032
// c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff
// NaniteRasterizer.usf:1781,3271,3327–3394,3525–3529
// 48b30117b61050f9bfc9ef3cce53880f1a1b4d6198770aaacca2dce153b4f0a5
// NaniteRasterizationCommon.ush:65
// fa50e4719ffbb1ad35f5f50b8c725c9fd2552eabb908ad521339275b567aef5f
// NaniteWritePixel.ush:21–35,49–65,80–111
// d6480aa635de09aa33cf6ec97b46bdaccb03705848fa519bb1c30ce0522eb4a8
// NaniteExportGBuffer.usf:54–67
// 7d5b3ec8276dbf8d249739bb25a57515debc61d7ffc37b84df3be500fd6e544d
// Engine/Shaders/Public/Platform.ush:1447–1457
// bc858495ef1476ac3bf4798240a31c5aac708282d1b8d4159bd626f013e80d06
// Engine/Source/Runtime/Renderer/Private/Nanite/NaniteCullRaster.cpp:6643–6664
// dde44f52eb007c54151c82aa40f063582da24470c684a8829bd589f19989a5c0
// Engine/Shaders/Public/Platform/Metal/MetalCommon.ush:107–128
// 8824b3be1f9cd174e58fade86d2c50521e189dfa8ea55ccdad8cf6023ac7335f

// The pixel contains an index into this draw's visible slots. Resolve
// only a submitted triangle and preserve the original scene material ID.
@group(0) @binding(0) var<storage, read> pixels: array<vec2u>;
@group(0) @binding(1) var<uniform> limits: vec4u;
@group(0) @binding(2) var<storage, read> records: array<vec4u>;
@group(0) @binding(3) var<storage, read> draws: array<u32>;
@group(0) @binding(4) var<storage, read> material_words: array<u32>;

@vertex
fn resolve_vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    return vec4f(f32((vertex << 1u) & 2u) * 2.0 - 1.0, f32(vertex & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

struct Surface {
    @builtin(frag_depth) depth: f32,
    @location(0) ids: vec2u,
}

@fragment
fn resolve_ids(@builtin(position) p: vec4f) -> Surface {
    let hit = nanite_unpack_visibility(pixels[u32(p.y) * limits.x + u32(p.x)]);
    if (hit.x >= arrayLength(&records) || hit.y >= 128u) { discard; }
    let cmd = limits.z + 5u * hit.x;
    if (draws[cmd + 1u] != 1u || draws[cmd + 4u] != hit.x) { discard; }
    let material = draw_material(hit.x, hit.y, draws[cmd] / 3u);
    if (material == 0xffffffffu) { discard; }
    return Surface(bitcast<f32>(hit.z), vec2u(records[hit.x].x, material));
}
