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

//! Fixed opaque Nanite hardware raster visibility. The two words are
//! [visibility value, device depth bits] in the same order as the WGSL.
//! A visible index addresses the frame's visible list, independently of
//! the scene object, material and cluster resource IDs.

pub(crate) const CLEAR: [u32; 2] = [0, 0];
/// Slot zero is reserved in the one-based 24-bit field.
pub(crate) const MAX_VISIBLE_INDEX: u32 = 0x00ff_fffe;

/// PackVisPixelX and FVisBufferPixel::Write. The entire low byte is the
/// local primitive ID. Triangles use 0–127. Brick indices reuse this
/// field. Cluster data identifies voxels, and the pixel has no imposter
/// flag. The Earth adapter refuses inputs that would alias a valid ID.
pub(crate) fn pack(visible: u32, primitive: u32, reversed_z: f32) -> Option<[u32; 2]> {
    if visible > MAX_VISIBLE_INDEX || primitive > 255 {
        return None;
    }
    let value = ((visible + 1) << 8) | primitive;
    // Saturate SV_Position.z directly, canonicalizing -0 before bitcast.
    let depth = if reversed_z > 0.0 {
        reversed_z.min(1.0)
    } else {
        0.0
    };
    Some([value, depth.to_bits()])
}

/// UnpackVisPixel and the MarkStencilPS validity check. Test the decoded
/// visible slot alone. Depth zero can also be a valid far-plane hit.
pub(crate) fn unpack(pixel: [u32; 2]) -> Option<(u32, u32, f32)> {
    let visible = (pixel[0] >> 8).wrapping_sub(1);
    (visible != u32::MAX).then_some((visible, pixel[0] & 255, f32::from_bits(pixel[1])))
}

/// ImageInterlockedMaxUInt64 compares the depth word first. The opaque
/// path skips programmable early-Z, so equal depths reach this comparison.
pub(crate) fn wins(candidate: [u32; 2], previous: [u32; 2]) -> bool {
    (candidate[1], candidate[0]) > (previous[1], previous[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanite_visibility_matches_ue_hardware_writes() {
        // Pinned PackVisPixelX, FVisBufferPixel::Write and Metal's
        // PackUlongType run in a C++ texture shim. The last two rows use
        // the full primitive byte to catch a mistaken 7-bit triangle mask.
        for (slot, id, z, expected) in [
            (0, 0, -0.5, [0x0000_0100, 0]),
            (1, 127, 0.25, [0x0000_027f, 0x3e80_0000]),
            (0x0012_3456, 128, 0.75, [0x1234_5780, 0x3f40_0000]),
            (MAX_VISIBLE_INDEX, 255, 1.5, [u32::MAX, 0x3f80_0000]),
        ] {
            let pixel = pack(slot, id, z).unwrap();
            assert_eq!(pixel, expected);
            assert_eq!(unpack(pixel), Some((slot, id, z.clamp(0., 1.))));
        }
    }

    #[test]
    fn nanite_visibility_clear_and_far_hit_are_distinct() {
        assert_eq!(unpack(CLEAR), None);
        assert_eq!(unpack([255, 1.0f32.to_bits()]), None);
        let far = pack(0, 0, -0.0).unwrap();
        assert_eq!(far, [256, 0]);
        assert!(wins(far, CLEAR));
        assert_eq!(unpack(far), Some((0, 0, 0.0)));
        assert!(pack(MAX_VISIBLE_INDEX + 1, 0, 1.).is_none());
        assert!(pack(u32::MAX, 0, 1.).is_none());
        assert!(pack(0, 256, 1.).is_none());
    }

    #[test]
    fn nanite_visibility_nearest_then_largest_hit_id() {
        let far = pack(MAX_VISIBLE_INDEX, 255, 0.5).unwrap();
        let near = pack(0, 0, 0.5f32.next_up()).unwrap();
        let same_slot = pack(0, 127, 0.5f32.next_up()).unwrap();
        let next_slot = pack(1, 0, 0.5f32.next_up()).unwrap();
        let hits = [CLEAR, far, near, same_slot, next_slot];
        for (a, &candidate) in hits.iter().enumerate() {
            for (b, &previous) in hits.iter().enumerate() {
                assert_eq!(wins(candidate, previous), a > b);
            }
        }
        // The two-pass implementation compares IDs only at winning depth.
        let depth = hits.iter().map(|p| p[1]).max().unwrap();
        let id = hits
            .iter()
            .filter(|p| p[1] == depth)
            .map(|p| p[0])
            .max()
            .unwrap();
        assert_eq!([id, depth], next_slot);
    }
}
