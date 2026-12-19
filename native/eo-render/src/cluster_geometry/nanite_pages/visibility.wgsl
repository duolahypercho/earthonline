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

// Non-shadow, opaque HWRasterizePS. Pass @builtin(position).z
// from Earth's reversed-Z camera, without another divide or inversion.
// One-based visible slots occupy 24 bits (last index 0x00fffffe).
// All eight low bits are primitive ID. Triangle clusters use 0–127.
// Bricks reuse the same field. Voxel type is in the cluster and this
// revision reserves no separate imposter or voxel bit in the pixel.
fn nanite_visibility_pixel(visible: u32, primitive: u32, reversed_z: f32) -> vec2u {
    // Reject out-of-range Earth inputs before they alias another slot.
    if (visible > 0x00fffffeu || primitive > 255u) { return vec2u(0u); }
    let value = ((visible + 1u) << 8u) | primitive;
    // FVisBufferPixel::Write saturates before asuint. Canonicalize -0
    // to +0 so the sign bit can never turn far depth into a near hit.
    let depth = select(0u, bitcast<u32>(min(reversed_z, 1.0)), reversed_z > 0.0);
    return vec2u(value, depth);
}

// UnpackVisPixel. The cleared slot wraps to 0xffffffffu. Check .x before
// indexing the visible list. A real hit may have depth bits equal to zero.
fn nanite_unpack_visibility(pixel: vec2u) -> vec3u {
    return vec3u((pixel.x >> 8u) - 1u, pixel.x & 255u, pixel.y);
}

// Unsigned 64-bit ImageInterlockedMaxUInt64 order, depth in the high word.
// This comparison needs an atomic update or two ordered reductions.
// ENABLE_EARLY_Z_TEST is off for the fixed opaque rasterizer.
fn nanite_visibility_wins(candidate: vec2u, previous: vec2u) -> bool {
    return candidate.y > previous.y || (candidate.y == previous.y && candidate.x > previous.x);
}
