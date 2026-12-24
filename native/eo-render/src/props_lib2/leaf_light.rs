//! (`--leaf-light`) The sky and ground a survey tree's vertex sees from its place in the crown
//! (eo-props crown_light.rs), in the two vertex bytes the survey trees leave free: the normal's w
//! (sky) and the colour's alpha (ground), each 1 to 127, a value over 126 less one. Wood carries it
//! too: a limb inside a crown stands in the same shade as the leaves round it.
use crate::props_lib::PropVertex;
use eo_props::{crown_light::CrownLight, eztree::EzMesh};

pub(crate) fn pack(out: &mut [PropVertex], mesh: &EzMesh, light: &CrownLight) {
    for (v, p) in out.iter_mut().zip(&mesh.positions) {
        let [sky, ground] = light.packed(*p);
        v.normal[3] = sky as i8;
        v.color[3] = ground;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_vertex_carries_its_place_and_nothing_else_changes() {
        // a crown of level leaves 4 m across, 80 m^2 of them, with a stem's vertex in its middle
        // and one above it
        let mut m = EzMesh::default();
        for i in 0..4000u32 {
            let r = |k: u32| {
                let mut h = i * 3 + k;
                for f in [0x85eb_ca6bu32, 0xc2b2_ae35] {
                    h = (h ^ (h >> 15)).wrapping_mul(f);
                }
                ((h ^ (h >> 16)) >> 8) as f32 / (1u32 << 24) as f32 * 4.0
            };
            let (p, k) = ([r(0), r(1) + 2.0, r(2)], m.positions.len() as u32);
            m.positions.extend([p, [p[0] + 0.2, p[1], p[2]], [p[0], p[1], p[2] + 0.2]]);
            m.part.extend([1; 3]);
            m.indices.extend([k, k + 1, k + 2]);
        }
        m.positions.extend([[2.0, 4.0, 2.0], [2.0, 9.0, 2.0]]);
        m.part.extend([0; 2]);
        let light = CrownLight::new(&m, 1.0).unwrap();
        let before = PropVertex { normal: [1, 2, 3, 0], color: [4, 5, 6, 255], material: 7, pad: 8, ..Default::default() };
        let mut v = vec![before; m.positions.len()];
        pack(&mut v, &m, &light);
        assert!(v.iter().all(|v| (1..=127).contains(&v.normal[3]) && (1..=127).contains(&v.color[3])));
        assert!(v.iter().all(|v| v.normal[..3] == [1, 2, 3] && v.color[..3] == [4, 5, 6] && (v.material, v.pad) == (7, 8)));
        let (inside, above) = (v[v.len() - 2], v[v.len() - 1]);
        // from the middle every ray up meets 2 m (straight up) to 3.5 m (to a corner) of leaves
        let sky = |m: f32| 1.0 + 126.0 * (-eo_props::crown_light::G * 80.0 / 64.0 * m).exp();
        let (least, most) = (sky(12f32.sqrt()), sky(2.0));
        assert!((least - 3.0..most + 3.0).contains(&f32::from(inside.normal[3])), "{} not in {least}..{most}", inside.normal[3]);
        assert!(inside.normal[3] < 60 && above.normal[3] == 127 && above.color[3] < 90, "{} {} {}", inside.normal[3], above.normal[3], above.color[3]);
    }
}
