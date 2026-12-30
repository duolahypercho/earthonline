// SPDX-License-Identifier: Apache-2.0
//! Roughness of the temporary marker suit, independent of light and camera.
//! The fitted library packs roughness in the fourth BC3 channel for the
//! lower half of the body page. These tiles contain only the two garments.
use eo_render::hlod_bake::bc3_encode;
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Finish {
    #[default]
    Recorded,
    Knit,
    Matte,
}

impl Finish {
    fn yarn(self, value: u8) -> u8 {
        // Keep both sides of a mip transition in a single cloth response
        // range. Retain variation within the original weave and creases.
        let r = i32::from(value);
        match self {
            Self::Recorded => value,
            Self::Knit => (r - 11).clamp(154, 166) as u8,
            Self::Matte => (r + 27).clamp(191, 220) as u8,
        }
    }

    pub(crate) fn apply(self, data: &mut [u8], side: usize) -> usize {
        if self == Self::Recorded || side < 8 {
            return 0;
        }
        let mut row = vec![0u8; side * 16];
        let mut changed = 0;
        // At 4x4 and smaller the page is shared with the head. Those
        // levels stay intact. Preserve every RGB byte, even at seams.
        for stripe in data[side * side / 2..].chunks_exact_mut(side * 4) {
            eo_agents::skeleton::bc_format(0).decompress(stripe, side, 4, &mut row);
            for p in row.chunks_exact_mut(4) {
                p[3] = self.yarn(p[3]);
            }
            let repacked = bc3_encode(&row, side, 4);
            for (a, b) in stripe.chunks_exact_mut(16).zip(repacked.chunks_exact(16)) {
                if a[..8] != b[..8] {
                    a[..8].copy_from_slice(&b[..8]);
                    changed += 1;
                }
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_render::hlod_bake::bc3_texel;
    #[test]
    fn separates_the_two_garments_from_skin_eyes_and_oral_maps() {
        let pixels: Vec<u8> = (0..256)
            .flat_map(|x| [x as u8, 127, 68, 132 + (x % 92) as u8])
            .collect();
        let original = bc3_encode(&pixels, 16, 16);
        for finish in [Finish::Knit, Finish::Matte] {
            let mut page = original.clone();
            assert_eq!(finish.apply(&mut page, 16), 8);
            assert_eq!(page[..128], original[..128]);
            for i in (0..page.len()).step_by(16) {
                assert_eq!(page[i + 8..i + 16], original[i + 8..i + 16]);
            }
            for y in 8..16 {
                for x in 0..16 {
                    let r = bc3_texel(&page, 16, x, y)[3];
                    assert!(if finish == Finish::Knit {
                        (154..=166).contains(&r)
                    } else {
                        (191..=220).contains(&r)
                    });
                }
            }
            let mut tail = original[..16].to_vec();
            assert_eq!(finish.apply(&mut tail, 4), 0);
            assert_eq!(tail.as_slice(), &original[..16]);
        }
        let mut reference = original.clone();
        assert_eq!(Finish::Recorded.apply(&mut reference, 16), 0);
        assert_eq!(reference, original);
    }
}
