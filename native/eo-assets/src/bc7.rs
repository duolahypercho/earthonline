//! The largest value a BC7 block's blue channel can decode to, without decoding it: every
//! decoded value lies between the two endpoints of its subset. The CC0 maps keep a scan's
//! height there (cc0.rs, RHM).

/// (subsets, partition bits, rotation bits, index selection bits, colour bits, alpha bits,
/// a bit an endpoint, a bit a subset), by mode.
const MODES: [(u32, u32, u32, u32, u32, u32, bool, bool); 8] = [
    (3, 4, 0, 0, 4, 0, true, false),
    (2, 6, 0, 0, 6, 0, false, true),
    (3, 6, 0, 0, 5, 0, false, false),
    (2, 6, 0, 0, 7, 0, true, false),
    (1, 0, 2, 1, 5, 6, false, false),
    (1, 0, 2, 0, 7, 8, false, false),
    (1, 0, 0, 0, 7, 7, true, false),
    (2, 6, 0, 0, 5, 5, true, false),
];

/// The largest blue of the block, 0 to 255.
pub fn blue_max(block: &[u8; 16]) -> u8 {
    let v = u128::from_le_bytes(*block);
    if block[0] == 0 {
        // (the reserved mode decodes to 0)
        return 0;
    }
    let mode = block[0].trailing_zeros();
    let (ns, pb, rb, isb, cb, ab, epb, spb) = MODES[mode as usize];
    let get = |at: u32, bits: u32| ((v >> at) & ((1u128 << bits) - 1)) as u32;
    let mut at = mode + 1 + pb;
    let rotation = get(at, rb);
    at += rb + isb;
    let n = 2 * ns;
    // (rotation 3 swaps alpha and blue)
    let (start, bits) = if rotation == 3 { (at + 3 * n * cb, ab) } else { (at + 2 * n * cb, cb) };
    let pbits = at + 3 * n * cb + n * ab;
    let mut most = 0;
    for k in 0..n {
        let mut e = get(start + k * bits, bits);
        if epb {
            e = e << 1 | get(pbits + k, 1);
        } else if spb {
            e = e << 1 | get(pbits + k / 2, 1);
        }
        let width = bits + u32::from(epb || spb);
        let full = if width < 8 { (e << (8 - width) | e >> (2 * width).saturating_sub(8)) & 255 } else { e };
        most = most.max(full);
    }
    most as u8
}

/// The largest blue of `blocks` (whole BC7 blocks).
pub fn blocks_blue_max(blocks: &[u8]) -> u8 {
    blocks.chunks_exact(16).map(|b| blue_max(b.try_into().unwrap())).max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(rgba: &[u8; 64], alpha: bool) -> [u8; 16] {
        let settings = if alpha { intel_tex_2::bc7::alpha_fast_settings() } else { intel_tex_2::bc7::opaque_fast_settings() };
        let surface = intel_tex_2::RgbaSurface { data: rgba, width: 4, height: 4, stride: 16 };
        intel_tex_2::bc7::compress_blocks(&settings, &surface).try_into().unwrap()
    }

    /// Blocks as the cook packs them: the bound is the block's height within what packing loses.
    #[test]
    fn a_blocks_largest_blue_is_bounded() {
        for height in [0u8, 3, 77, 128, 200, 255] {
            for (rough, metal) in [(10u8, 0u8), (240, 255)] {
                let block = packed(&std::array::from_fn(|i| [rough, 255, height, metal][i % 4]), true);
                let most = blue_max(&block);
                assert!(most.abs_diff(height) <= 4, "{height}: {most}, mode {}", block[0].trailing_zeros());
            }
        }
        let ramp: [u8; 64] = std::array::from_fn(|i| [50, 60, (i / 4 * 16) as u8, 0][i % 4]);
        let most = blue_max(&packed(&ramp, true));
        assert!(most >= 230 && blocks_blue_max(&[packed(&ramp, true), [0; 16]].concat()) == most, "{most}");
    }
}
