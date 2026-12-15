//! Tiled surface films for close whitecaps. Build once, with no per-frame particles.
use std::sync::OnceLock;

const SIDE: usize = 512;
type Mip = (u32, Vec<[u8; 4]>);

pub(super) fn mips() -> &'static [Mip] {
    static CACHE: OnceLock<Vec<Mip>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut pixels = vec![[128, 128, 0, 0]; SIDE * SIDE];
        let mut seed = 0xa019_75b8u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        // Pack largest caps first. Small caps fill the interstices. The tile
        // spans half a metre, so each texel covers about one millimetre.
        for (radius, attempts) in [
            (12, 70),
            (9, 180),
            (6, 600),
            (4, 1800),
            (3, 3200),
            (2, 9000),
            (1, 26000),
        ] {
            for _ in 0..attempts {
                let x = (random() as usize % SIDE) as i32;
                let y = (random() as usize % SIDE) as i32;
                let phase = 1 + (random() % 255) as u8;
                try_cap(&mut pixels, x, y, radius, phase);
            }
        }
        super::foam_mips(SIDE, pixels)
    })
}

fn try_cap(pixels: &mut [[u8; 4]], x: i32, y: i32, radius: i32, phase: u8) -> bool {
    let index = |x: i32, y: i32| (y as usize % SIDE) * SIDE + x as usize % SIDE;
    let r2 = radius * radius;
    let disk = (-radius..=radius).flat_map(|v| {
        (-radius..=radius).filter_map(move |u| {
            let d2 = u * u + v * v;
            (d2 <= r2).then(|| (index(x + u, y + v), u, v, d2))
        })
    });
    // Check across the wrap seam too. Phase zero means unoccupied.
    if pixels[index(x, y)][3] != 0 || disk.clone().any(|(i, ..)| pixels[i][3] != 0) {
        return false;
    }
    let r = radius as f32;
    for (i, u, v, d2) in disk {
        // RG encodes the horizontal normal of a spherical cap, B the
        // thicker, light-scattering rim. Tiny caps blend into milky froth.
        let slope = |a: i32| (128.0 + 127.0 * a as f32 / r).round() as u8;
        let rim = (1.0 - (r - (d2 as f32).sqrt()) / (1.2 + 0.21 * r)).max(0.0);
        let scatter = (0.08 + 0.52 / r + 0.9 * rim).min(1.0);
        pixels[i] = [slope(u), slope(v), (scatter * 255.0).round() as u8, phase];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_wrap_without_overlapping_and_have_open_centres() {
        let mut pixels = vec![[128, 128, 0, 0]; SIDE * SIDE];
        assert!(try_cap(&mut pixels, 0, 0, 8, 97));
        assert!(!try_cap(&mut pixels, SIDE as i32 - 9, 0, 2, 10));
        assert!(pixels[0][2] < 50);
        for (left, right, axis) in [(SIDE - 8, 8, 0), ((SIDE - 8) * SIDE, 8 * SIDE, 1)] {
            assert!(pixels[left][axis] < 128 && pixels[right][axis] > 128);
            assert!(pixels[left][2] > 220 && pixels[right][2] > 220);
            assert_eq!(pixels[left][3], 97);
        }
    }

    #[test]
    fn distant_caps_average_to_neutral_slopes_and_partial_coverage() {
        let mips = mips();
        let (side, last) = mips.last().unwrap();
        assert_eq!(*side, 1);
        let [x, y, scatter, _] = last[0];
        assert!(x.abs_diff(128) < 5 && y.abs_diff(128) < 5);
        assert!((55..165).contains(&scatter), "scatter {scatter}");
        assert!(mips[0].1.iter().any(|p| p[3] == 0));
    }
}
