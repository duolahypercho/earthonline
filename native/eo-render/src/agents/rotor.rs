//! One angle-by-radius texture for all brake discs. Linear RGBA encodes
//! radial normal slope, roughness, oxidation coverage and steel reflectance.
//! A radial slope needs only one component since the shader knows the axle.
pub(super) const SIZE: usize = 4096;

fn noise(x: usize, y: usize) -> f32 {
    let mut v = (x as u32).wrapping_mul(0x9e3779b9) ^ (y as u32).wrapping_mul(0x85ebca6b);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
    ((v ^ (v >> 16)) >> 16) as f32 / 32768. - 1.
}

fn ramp(v: f32) -> f32 {
    let t = v.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// The first and last angle share a noise lattice point at every scale.
fn field(x: usize, y: usize, w: usize, h: usize) -> f32 {
    let i = x / w;
    let j = y / h;
    let k = (i + 1) % (SIZE / w);
    let tx = ramp((x % w) as f32 / w as f32);
    let ty = ramp((y % h) as f32 / h as f32);
    mix(
        mix(noise(i, j), noise(k, j), tx),
        mix(noise(i, j + 1), noise(k, j + 1), tx),
        ty,
    )
}

pub(super) fn bake() -> Vec<u8> {
    let mut data = vec![0u8; SIZE * SIZE * 4];
    for (y, row) in data.chunks_exact_mut(SIZE * 4).enumerate() {
        let radius = y as f32 / SIZE as f32;
        let track = ramp((radius - 0.514) * 85.) * ramp((0.984 - radius) * 100.);
        let groove = |h| field(0, y, 256, h);
        let cut = 0.43 * groove(69) + 0.37 * groove(23) + 0.27 * groove(7) + 0.18 * groove(2);
        let slope = (groove(6) - field(0, y + 2, 256, 6)) * 0.54 + groove(32) * 0.17;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let stain = field(x, y, 128, 256) * 0.66 + field(x, y, 32, 64) * 0.34;
            let grit = noise(x, y) * 0.08;
            let oxide = ramp((stain + grit + 0.18) * 1.65) * (1. - 0.93 * track);
            let v = [
                0.5 + slope + grit,
                0.5 + 0.38 * cut + 0.21 * stain + grit,
                oxide,
                0.5 + 0.45 * cut - 0.15 * stain + grit,
            ];
            p.copy_from_slice(&v.map(|a| (255. * a + 0.5) as u8));
        }
    }
    data
}

#[test]
fn rotor_4k_steel_track_resists_oxide_and_wraps() {
    let map = bake();
    assert_eq!(map.len(), 4096 * 4096 * 4);
    let mut oxide = [0usize; 2];
    for (y, row) in map.chunks_exact(SIZE * 4).enumerate() {
        assert!(row[3].abs_diff(row[row.len() - 1]) < 50);
        oxide[usize::from(y >= SIZE / 2)] +=
            row.chunks_exact(4).map(|p| p[2] as usize).sum::<usize>();
    }
    assert!(oxide[0] > 3 * oxide[1] && oxide[1] > 0);
}
