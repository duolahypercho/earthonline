//! The same person keeps the same outfit across poses and changes of detail.
//! Each kind of actor has its own range of numbers. Permuting these numbers,
//! instead of hashing each one into a small palette, avoids birthday collisions.

use crate::human_dna::splitmix64;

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

    /// Each network page has up to 65536 sequential births. Hash the page
    /// once per new walker and keep the ordinal injective within that page.
    /// Distinct pages can still overlap in the finite 21-bit outfit range.
    pub fn network_walker(self, key: u32) -> u32 {
        let base = splitmix64(u64::from(key >> 16)) as u32;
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
