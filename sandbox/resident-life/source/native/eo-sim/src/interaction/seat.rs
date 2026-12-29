use std::collections::BTreeMap;

/// Find a horizontal ring in the lower part of an upright seat. A pair
/// of legs or the seat's bounding box is not evidence of a foot support.
/// Look for a top edge spanning all around the centre in 5 mm bands.
pub fn ring_support(vertices: &[[f32; 3]], height: f32) -> Option<(f32, f32)> {
    let mut bands = BTreeMap::<(i32, i32), (u32, f32, f32, u32)>::new();
    for &[x, y, z] in vertices {
        if !(0.10 * height..0.60 * height).contains(&y) {
            continue;
        }
        let r = x.hypot(z);
        if !r.is_finite() || r <= 0.10 * height {
            continue;
        }
        let sector = (x.atan2(z).rem_euclid(std::f32::consts::TAU) * (24. / std::f32::consts::TAU))
            as u32
            % 24;
        let key = ((y * 200.).round() as i32, (r * 200.).round() as i32);
        let b = bands.entry(key).or_default();
        b.0 |= 1 << sector;
        b.1 += y;
        b.2 += r;
        b.3 += 1;
    }
    bands.into_iter().rev().find_map(|(_, (sectors, y, r, n))| {
        (sectors.count_ones() >= 21).then(|| (y / n as f32, r / n as f32))
    })
}
