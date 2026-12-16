//! Repeating 256 mm enamel patch, shared by all calipers. RG hold the
//! tangent normal slopes, B the paint roughness, A the neutral pigment
//! and cavity modulation. The material instance supplies the paint colour.
use super::rotor::SIZE;

fn noise(x: usize, y: usize) -> f32 {
    let key = ((y << 12) | x) as u32;
    let v = (key ^ 0xa341316c).wrapping_mul(0x7feb352d);
    let v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
    (v >> 16) as f32 / 32768. - 1.
}

// Periodic value noise with analytic slopes in lattice coordinates. Every
// octave describes one height field, so dimples agree with their normals.
fn grain(x: usize, y: usize, step: usize) -> [f32; 3] {
    let axis = |p: usize| {
        let mask = SIZE / step - 1;
        let i = (p / step) & mask;
        let t = (p % step) as f32 / step as f32;
        (i, (i + 1) & mask, t * t * (3. - 2. * t), 6. * t * (1. - t))
    };
    let (x0, x1, u, du) = axis(x);
    let (y0, y1, v, dv) = axis(y);
    let (a, b) = (noise(x0, y0), noise(x1, y0));
    let (c, d) = (noise(x0, y1), noise(x1, y1));
    let lo = a + (b - a) * u;
    let hi = c + (d - c) * u;
    [lo + (hi - lo) * v, ((b - a) * (1. - v) + (d - c) * v) * du, (hi - lo) * dv]
}

fn enamel(x: usize, y: usize) -> [u8; 4] {
    let cast = grain(x, y, 256);
    let ripple = grain(x + 13, y + 93, 64);
    let peel = grain(x + 51, y + 47, 16);
    let tooth = grain(x, y, 4);
    let pit = (-0.65 - tooth[0]).max(0.);
    let slope = |i| {
        0.5 - (0.10 * cast[i] + 0.12 * ripple[i] + 0.16 * peel[i] + (0.09 + pit) * tooth[i])
    };
    let rough = 0.40 + 0.036 * cast[0] + 0.030 * ripple[0] + 0.040 * peel[0] + 0.18 * pit;
    let tone = 0.80 + 0.045 * cast[0] + 0.024 * ripple[0] + 0.025 * tooth[0] - 0.32 * pit;
    [slope(1), slope(2), rough.clamp(0.35, 0.55), tone].map(|v| (v * 255. + 0.5) as u8)
}

pub(super) fn bake() -> Vec<u8> {
    let mut data = vec![0; SIZE * SIZE * 4];
    for (y, row) in data.chunks_exact_mut(SIZE * 4).enumerate() {
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            p.copy_from_slice(&enamel(x, y));
        }
    }
    data
}

#[test]
fn caliper_4k_wraps_and_preserves_enamel_response() {
    assert_eq!(SIZE, 4096);
    let data = bake();
    assert_eq!(data.len(), 4096 * 4096 * 4);
    let mut lo = [255; 4];
    let mut hi = [0; 4];
    for i in 0..SIZE {
        assert_eq!(enamel(i, 0), enamel(i, SIZE));
        assert_eq!(enamel(0, i), enamel(SIZE, i));
        let start = (i * SIZE + (i * 79 % SIZE)) * 4;
        for c in 0..4 {
            lo[c] = lo[c].min(data[start + c]);
            hi[c] = hi[c].max(data[start + c]);
        }
    }
    assert!(lo[0] < 110 && hi[0] > 145 && lo[1] < 110 && hi[1] > 145);
    assert!(lo[2] >= 89 && hi[2] <= 141 && hi[2] - lo[2] > 18);
    assert!(hi[3] - lo[3] > 20);
}
