//! Build-time port of Cloud Lab's cumulus recipe and quantised distance field.
//! Lovis Odin, MIT (LICENSE-cloud-lab). Revision in THIRD_PARTY_NOTICES.md.

use std::f64::consts::TAU;

struct Random(u32);

impl Random {
    // Match the JS generator's unsigned 32-bit operations and double precision.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b79f5);
        let mut v = (self.0 ^ (self.0 >> 15)).wrapping_mul(self.0 | 1);
        v ^= v.wrapping_add((v ^ (v >> 7)).wrapping_mul(v | 61));
        f64::from(v ^ (v >> 14)) / 4294967296.0
    }

    fn jitter(&mut self, amount: f64) -> f64 {
        (2.0 * self.next() - 1.0) * amount
    }
}

const GRID: [usize; 3] = [112, 80, 112];
const SPAN_KM: [f64; 3] = [11.6, 7.5, 11.6];

/// Add one ellipsoid to a smooth union. A byte spans -0.84..0.84 km.
/// Quantise after each lobe to match engine/forms.mjs.
fn puff(field: &mut [u8], [x, y, z]: [f64; 3], radii: [f64; 3], blend: f64) {
    let r = radii.into_iter().fold(f64::INFINITY, f64::min);
    let reach = 1.0 + (0.49 / r).min(0.86);
    let gain = 127.5 / 0.84;
    let width = blend * gain;
    let axis = |i: usize, pos: f64| {
        let n = GRID[i] as f64;
        let scale = n / SPAN_KM[i];
        let center = pos * scale + n * 0.5 - 0.5;
        let radius = radii[i] * scale;
        let start = (center - radius * reach).floor() as usize;
        let end = (center + radius * reach).ceil() as usize + 1;
        let dist = move |v: usize| ((v as f64 - center) / radius).powi(2);
        (start..end.min(GRID[i]), dist)
    };
    let (xs, dx) = axis(0, x);
    let (ys, dy) = axis(1, y - 2.0);
    let (zs, dz) = axis(2, z);
    for k in zs {
        for j in ys.clone() {
            let yz = dz(k) + dy(j);
            if yz > reach * reach {
                continue;
            }
            for i in xs.clone() {
                let d2 = yz + dx(i);
                if d2 <= reach * reach {
                    let at = (k * GRID[1] + j) * GRID[0] + i;
                    let a = 127.5 + gain * r * (1.0 - d2.sqrt());
                    let b = f64::from(field[at]);
                    let t = (width - (a - b).abs()).max(0.0);
                    field[at] = (a.max(b) + 0.25 * t * t / width + 0.5) as u8;
                }
            }
        }
    }
}

pub fn cumulus(seed: u32) -> Vec<u8> {
    let mut field = vec![0; GRID.iter().product()];
    let mut rng = Random(seed);
    // Cloud Lab draws a 3D noise offset first. Earth supplies its own noise.
    for _ in 0..3 {
        rng.next();
    }
    let tilt = rng.jitter(0.17);
    let crown = rng.jitter(0.42);
    puff(&mut field, [0.0, 0.48, 0.05], [2.9, 0.63, 1.63], 0.095);
    for _ in 0..23 {
        let x = rng.jitter(3.12);
        let r = 0.38 + rng.next() * 0.65;
        let z = rng.jitter(1.35) * (1.0 - (x / 3.5).powi(2)).sqrt();
        puff(
            &mut field,
            [x, 0.32 + rng.next() * 0.28, z],
            [1.33 * r, 0.36 + 0.25 * r, 0.96 * r],
            0.095,
        );
    }
    // Each updraft has a centre, three radii in km and a number of smaller lobes.
    for (x, y, z, r, h, d, count) in [
        (-2.47, 0.84, 0.07, 0.83, 0.68, 0.83, 13),
        (-1.84, 1.27, 0.35, 0.85, 0.84, 0.89, 12),
        (-1.25, 1.18, -0.61, 0.77, 0.90, 0.83, 13),
        (-0.72, 1.87, 0.11, 1.16, 1.46, 1.15, 19),
        (-0.58, 3.00, 0.22, 1.02, 1.12, 0.97, 18),
        (0.47, 1.85, 0.43, 1.27, 1.54, 1.34, 18),
        (0.75, 2.78, 0.53, 0.86, 0.91, 0.98, 15),
        (0.17, 1.21, -1.03, 1.03, 1.14, 0.89, 17),
        (1.51, 1.50, -0.44, 1.06, 1.11, 0.96, 17),
        (2.30, 1.00, 0.30, 0.88, 0.89, 0.72, 14),
        (3.10, 0.60, 0.25, 0.62, 0.48, 0.57, 8),
    ] {
        let s = 1.0 + rng.jitter(0.135);
        let x = x + rng.jitter(0.23) + tilt * y;
        let y = y + rng.jitter(0.15) + crown * (y - 1.0).max(0.0) * 0.5;
        let z = z + rng.jitter(0.26);
        let (r, h, d) = (r * s, h * s, d * s);
        puff(&mut field, [x, y, z], [r, h, d], 0.095);
        for _ in 0..count {
            let a = rng.next() * TAU;
            let v = rng.next() * 1.44 - 0.52;
            let u = (1.0 - v * v).sqrt();
            let size = 0.19 + rng.next() * 0.34;
            let spread = 1.0 - size * 0.67 + rng.next() * 0.23;
            let b = r * size;
            let center = [
                x + r * spread * u * a.cos(),
                y + h * v * spread,
                z + d * u * a.sin() * spread,
            ];
            let radii = [
                b,
                b * (0.78 + rng.next() * 0.51),
                b * (0.84 + rng.next() * 0.30),
            ];
            puff(&mut field, center, radii, 0.063);
        }
    }
    for _ in 0..26 {
        let a = rng.next() * TAU;
        let b = 0.16 + 0.43 * rng.next();
        let center = [
            3.57 * a.cos() + rng.jitter(0.46),
            rng.next() * 0.76,
            1.92 * a.sin() + rng.jitter(0.32),
        ];
        puff(&mut field, center, [b, 0.47 * b, 0.7 * b], 0.095);
    }
    field
}
