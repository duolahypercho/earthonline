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

struct RasterVertex {
    @builtin(position) clip: vec4f,
    @location(4) @interpolate(flat) object: u32,
}

// The source of nanite_visibility_pixel and the priority rule is listed
// in visibility.wgsl. A separate pair of render passes has the same
// unsigned 64-bit result on adapters without native buffer atomicMax.
@group(2) @binding(1) var<uniform> vis_size: vec4u;

fn nanite_pixel_address(p: vec4f) -> u32 {
    return u32(p.y) * vis_size.x + u32(p.x);
}

// BEGIN BUFFER64
@group(2) @binding(0) var<storage, read_write> vis_buffer64: array<atomic<u64>>;

@fragment
fn write_visibility(in: RasterVertex, @builtin(primitive_index) primitive: u32) {
    let pixel = nanite_visibility_pixel(in.object, primitive, in.clip.z);
    atomicMax(&vis_buffer64[nanite_pixel_address(in.clip)], (u64(pixel.y) << 32u) | u64(pixel.x));
}
// END BUFFER64
// BEGIN BUFFER32
@group(2) @binding(0) var<storage, read_write> vis_buffer32: array<atomic<u32>>;

@fragment
fn write_z(in: RasterVertex) {
    let pixel = nanite_visibility_pixel(in.object, 0u, in.clip.z);
    atomicMax(&vis_buffer32[nanite_pixel_address(in.clip) * 2u + 1u], pixel.y);
}

@fragment
fn write_id(in: RasterVertex, @builtin(primitive_index) primitive: u32) {
    let pixel = nanite_visibility_pixel(in.object, primitive, in.clip.z);
    let offset = nanite_pixel_address(in.clip) * 2u;
    if (atomicLoad(&vis_buffer32[offset + 1u]) == pixel.y) {
        atomicMax(&vis_buffer32[offset], pixel.x);
    }
}
// END BUFFER32
