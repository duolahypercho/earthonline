//! Fallen blades and pale seed fluff in the garden and between the pillars.
//! Each folded diamond stays inside one quarter-metre cell. The vertex
//! shader recovers the centre of that cell to move both faces together.

use super::{CENTRE, Frame};
use crate::geometry::{MeshArrays, shade, srgb_hex};
use crate::vegetation::hash;
use std::f64::consts::TAU;

pub(super) fn build(leaves: &crate::Frozen, ground: &dyn Fn(f64, f64) -> f64) -> crate::Frozen {
    let mut m = MeshArrays::new("palace-of-fine-arts:litter:grass");
    let [x, z] = eo_data::groundscale::plan(CENTRE);
    let site = Frame { base: [x, 0., z], yaw: (-7.0_f64).atan2(43.7) };
    let snap = |x: f64| (4. * x).round() * 0.25;
    for i in 0..340 {
        let draw = |salt| hash(7471537, i, salt);
        let under_tree = i < 180;
        let [x, ceiling, z] = if under_tree {
            // Stratify over the actual crowns. Reject low plants on the bank.
            let j = ((i as f64 + draw(0)) * leaves.vertices() as f64 / 180.) as usize;
            let Some(p) = leaves.positions.get(j * 3..j * 3 + 3) else { continue };
            [p[0] as f64 + 2.4 * draw(1) - 1.2, p[1] as f64, p[2] as f64 + 2.4 * draw(2) - 1.2]
        } else if i < 300 {
            // The inner sweep of the two colonnades, alongside the same
            // 60 m promenade arc as colonnades::promenade.
            let (s, c) = (0.42 + 0.65 * draw(1)).sin_cos();
            let r = 58.2 + 2.2 * draw(2);
            let side = if i % 2 == 0 { 1. } else { -1. };
            site.at(35.3 - r * c, 0., side * (17.1 + r * s))
        } else {
            // Across the open threshold of the rotunda facing the lagoon.
            site.at(12. + 15. * draw(1), 0., 6. * draw(2) - 3.)
        };
        let (x, z) = (snap(x), snap(z));
        let floor = ground(x, z);
        if under_tree && ceiling - floor < 3.2 {
            continue;
        }
        let leaf = under_tree && i % 3 == 0;
        let rise = if leaf { 1.65 + 2.3 * draw(3) } else { 0.95 + 2.8 * draw(3) };
        let y = if under_tree { (floor + rise).min(ceiling - 1.3) } else { floor + rise };
        let f = Frame { base: [x, snap(y), z], yaw: draw(4) * TAU };
        // A vertex radius above 8 mm identifies a falling leaf in palace_drift.
        let (length, width, tint) = if leaf {
            let palette = [0xa56530, 0xcf9b50, 0x928041, 0x87502a];
            (0.027 + 0.023 * draw(5), 0.011 + 0.005 * draw(6), palette[i as usize % 4])
        } else {
            (0.003 + 0.002 * draw(5), 0.002 + 0.002 * draw(6), 0xffedc4)
        };
        let color = shade(srgb_hex(tint), 0.75 + 0.25 * draw(7));
        let ridge = width * 0.21;
        let tilt = (draw(8) - 0.5) * length;
        let a = f.at(-length, ridge - tilt, 0.);
        let b = f.at(length, ridge + tilt, 0.);
        m.tri(a, f.at(0., -ridge, width), b, color);
        m.tri(a, b, f.at(0., -ridge, -width), shade(color, 0.84));
    }
    m.freeze()
}

#[cfg(test)]
mod tests {
    #[test]
    fn palace_drift_decodes_one_anchor_and_type_per_particle() {
        let crown = crate::Frozen { positions: vec![-2531., 7., -2827.], ..Default::default() };
        let mesh = super::build(&crown, &|_, _| 0.);
        assert!(mesh.triangles() < 1_000);
        let mut kinds = [0; 2];
        for pair in mesh.positions.chunks_exact(18) {
            let anchor = std::array::from_fn::<_, 3, _>(|k| (pair[k] * 4.).round() * 0.25);
            let mut kind = None;
            for p in pair.chunks_exact(3) {
                let delta = [0, 1, 2].map(|k| p[k] - anchor[k]);
                let r2 = delta.iter().map(|d| d * d).sum::<f32>();
                assert!(r2 < 0.06 * 0.06);
                let leaf = r2 > 0.008 * 0.008;
                assert_eq!(*kind.get_or_insert(leaf), leaf);
            }
            kinds[kind.unwrap() as usize] += 1;
        }
        assert!(kinds.iter().all(|&n| n > 0));
    }
}
