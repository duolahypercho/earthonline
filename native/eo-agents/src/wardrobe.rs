//! The same person keeps the same outfit across poses and changes of detail.
//! Each kind of actor has its own range of numbers. Permuting these numbers,
//! instead of hashing each one into a small palette, avoids birthday collisions.

/// Stable permutation shared by clothes, fitted profiles and attachment choices.
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

const MASK: u32 = 0x00ff_ffff;

/// A seed changes the cast without cooking another copy of any mesh or texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generator {
    seed: u64,
    multiplier: u32,
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            multiplier: splitmix64(seed) as u32 | 1,
        }
    }

    // Two invertible xor-shifts and odd multipliers modulo 2^24 permute
    // all nonzero codes. Zero means undyed and encodes as the old white.
    fn outfit(self, slot: u32) -> u32 {
        let mut x = slot.wrapping_mul(self.multiplier) & MASK;
        x ^= x >> 11;
        x = x.wrapping_mul(0x9e3779) & MASK;
        x ^= x >> 10;
        !x
    }

    // Eight regions of up to 262144 sequential IDs per population. Extended
    // IDs (e.g. network-assigned ranges) fold into the same finite space.
    fn regional(self, kind: u32, region: usize, id: u32) -> u32 {
        let slot = if region < 8 && id < 1 << 18 {
            ((region as u32) << 18) | id
        } else {
            splitmix64(((region as u64) << 32) | u64::from(id)) as u32 & 0x1f_ffff
        };
        self.outfit((kind << 21) | slot)
    }

    pub fn player(self) -> u32 {
        self.outfit(1)
    }

    pub fn citizen(self, region: usize, id: u32) -> u32 {
        self.regional(1, region, id)
    }

    pub fn walker(self, region: usize, id: u32) -> u32 {
        self.regional(2, region, id)
    }

    /// Every page has 65536 sequential ordinals. Spread the server's
    /// 255-column lattice over 8192 groups of 256 outfits. The stride
    /// separates nearby page starts even across the 65535-to-1 seam.
    /// Distant regions and high ordinals can share a finite 21-bit slot.
    pub fn network_walker(self, key: u32) -> u32 {
        let base = (key >> 16).wrapping_mul(2675 * 256);
        let slot = base.wrapping_add(key & 0xffff) & 0x1f_ffff;
        self.outfit((2 << 21) | slot)
    }

    pub fn driver(self, region: usize, id: u32) -> u32 {
        self.regional(3, region, id)
    }

    pub fn corridor(self, id: u32) -> u32 {
        self.regional(4, 0, id)
    }

    pub fn online(self, id: u32) -> u32 {
        self.regional(5, 0, id)
    }

    pub fn park(self, index: usize) -> u32 {
        self.regional(6, 0, index as u32)
    }

    pub fn subway(self, index: usize) -> u32 {
        self.regional(7, 0, index as u32)
    }

    /// Select a fitted combination independently of the dye and pattern bits.
    pub fn model(self, color: u32, pool_len: usize) -> usize {
        (splitmix64(self.seed ^ u64::from(color & MASK)) as usize) % pool_len.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn network_walker_ranges_stay_separate_across_nearby_birth_pages() {
        let g = Generator::new(42);
        let mut page = HashSet::new();
        for i in 0..=u32::from(u16::MAX) {
            assert!(page.insert(g.network_walker((513 << 16) | i)));
        }
        // Check the minimum circular gap for every cell offset, including
        // a wrap over the missing zero origin. The outfit permutation is
        // injective, so this tests the bounds without allocating a city.
        for dz in 0..32_i32 {
            for dx in -31_i32..32 {
                let delta = 255 * dz + dx;
                if delta <= 0 { continue; }
                for pair in [(1, 1 + delta), (65535, delta)] {
                    let count = if dz < 10 && dx.abs() < 10 { 10_000 } else { 1024 };
                    let a = g.network_walker((pair.0 as u32) << 16);
                    let b = g.network_walker((pair.1 as u32) << 16);
                    assert_ne!(a, b);
                    for (start, other) in [(pair.0, b), (pair.1, a)] {
                        let key = (start as u32) << 16;
                        assert!((1..count).all(|i| g.network_walker(key | i) != other));
                    }
                }
            }
        }
    }

    #[test]
    fn outfits_are_unique_across_populations_with_reused_ids() {
        for seed in [0, 42, u64::MAX] {
            let g = Generator::new(seed);
            let mut seen = HashSet::from([u32::MAX, g.player()]);
            for id in 0..10_000 {
                for c in [
                    g.citizen(0, id),
                    g.walker(0, id),
                    g.driver(0, id),
                    g.citizen(1, id),
                    g.walker(1, id),
                    g.corridor(id),
                    g.online(id),
                    g.subway(id as usize),
                    g.park(id as usize),
                ] {
                    assert_eq!(c >> 24, 255);
                    assert!(seen.insert(c), "reused outfit for {id}");
                    assert_eq!(g.model(c, 42), g.model(c & MASK, 42));
                }
            }
        }
    }

    #[test]
    fn seeds_reproduce_bodies_and_dyes_independent_of_population_order() {
        let cast = |seed| {
            let g = Generator::new(seed);
            (0..512)
                .map(|i| {
                    let c = g.walker(0, i);
                    (c, g.model(c, 42))
                })
                .collect::<Vec<_>>()
        };
        let a = cast(7);
        let g = Generator::new(7);
        for i in (0..512).rev() {
            assert_eq!(g.walker(0, i), a[i as usize].0);
        }
        assert_ne!(a, cast(8));
        assert_eq!(a.iter().map(|x| x.1).collect::<HashSet<_>>().len(), 42);
        for shift in [0, 8, 16] {
            assert!(
                a.iter()
                    .map(|x| (x.0 >> shift) & 255)
                    .collect::<HashSet<_>>()
                    .len()
                    > 190
            );
        }
    }
}
