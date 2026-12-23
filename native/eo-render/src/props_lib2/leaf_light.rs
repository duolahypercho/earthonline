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
        // a crown of level leaves 4 m across, with a stem's vertex in its middle and one above it
        let mut m = EzMesh::default();
        for i in 0..4000u32 {
            let r = |k: u32| (i.wrapping_mul(2_654_435_761).wrapping_add(k.wrapping_mul(40_503)).wrapping_mul(2_246_822_519) >> 8) as f32 / (1u32 << 24) as f32 * 4.0;
            let (p, k) = ([r(1), r(2) + 2.0, r(3)], m.positions.len() as u32);
            m.positions.extend([p, [p[0] + 0.12, p[1], p[2]], [p[0], p[1], p[2] + 0.12]]);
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
        assert!(inside.normal[3] < 60 && above.normal[3] == 127 && above.color[3] < 90, "{} {} {}", inside.normal[3], above.normal[3], above.color[3]);
    }
}
