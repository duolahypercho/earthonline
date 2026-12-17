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

#[cfg(test)]
pub(super) fn bake() -> Vec<u8> {
    bake_with(false)
}

/// (`--car-wheel-master`, CM7) `raw_oxide`: B holds the disc's oxide everywhere, the swept
/// track not cleared, so the shader clears its own track per axle (car-wheels.json
/// car/brake/rotor-texture `track_inner`, 0.57 front and 0.653 rear against this bake's
/// 0.514) and rusts it on a car parked wet (`parked_wet_oxide`). R, G and A are `bake`'s;
/// the shader reads them inside its track only. False: `bake`, byte for byte.
pub(super) fn bake_with(raw_oxide: bool) -> Vec<u8> {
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
            let oxide = ramp((stain + grit + 0.18) * 1.65) * if raw_oxide { 1. } else { 1. - 0.93 * track };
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

/// (`--car-wheel-master`) The raw bake keeps R, G and A and the oxide off the track, and
/// leaves the track's oxide uncleared (more of it, never less).
#[test]
fn rotor_raw_oxide_bake_clears_no_track() {
    let (cleared, raw) = (bake(), bake_with(true));
    let mut more = 0usize;
    for (y, (a, b)) in cleared.chunks_exact(SIZE * 4).zip(raw.chunks_exact(SIZE * 4)).enumerate() {
        let radius = y as f32 / SIZE as f32;
        for (p, q) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            assert_eq!([p[0], p[1], p[3]], [q[0], q[1], q[3]], "row {y}: R, G and A as the bake's");
            assert!(q[2] >= p[2], "row {y}: the raw oxide is never less");
            if radius < 0.45 {
                assert_eq!(p[2], q[2], "row {y}: off the track the same oxide");
            }
            more += usize::from(q[2] > p[2]);
        }
    }
    assert!(more > SIZE * SIZE / 8, "the track keeps its oxide: {more} texels");
}
