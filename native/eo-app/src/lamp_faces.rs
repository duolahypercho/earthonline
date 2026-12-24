//! (`--house-plans`) The glowing face of a lamp goes out with its light. A lamp's bulb or diffuser is a
//! material in true luminance (`eo_render::authored::F_TRUE_NITS`); while none of its item's lamps
//! is on, its object takes that material's unlit copy instead: the same glass, giving off nothing.

use std::collections::BTreeMap;

use eo_render::authored::{F_TRUE_NITS, GpuMaterial, MaterialTable};
use eo_render::scene::GpuObject;

/// The unlit copy of each lamp face's material, by the lit one's index.
#[derive(Default)]
pub struct Unlit(BTreeMap<u32, u32>);

impl Unlit {
    /// Adds the copies to the table. A face with maps of its own stays lit: its texture layers are
    /// not placed yet when the table is built.
    pub fn of(materials: &mut MaterialTable) -> Self {
        let faces: Vec<usize> = (0..materials.gpu.len()).filter(|&i| materials.gpu[i].flags & F_TRUE_NITS != 0 && materials.gpu[i].layer < 0).collect();
        Self(
            faces
                .into_iter()
                .map(|i| {
                    let unlit = GpuMaterial { emissive: [0.0; 4], flags: materials.gpu[i].flags & !F_TRUE_NITS, ..materials.gpu[i] };
                    (i as u32, materials.named(&format!("{}|unlit", materials.names[i]), unlit))
                })
                .collect(),
        )
    }

    /// Whether this material is a lamp face's.
    pub fn has(&self, material: u32) -> bool {
        self.0.contains_key(&material)
    }
}

/// One lamp face: its place among its house's objects, the item whose lamps light it, the
/// object lit and unlit, and which is drawn.
struct Face {
    at: usize,
    of: Option<String>,
    both: [GpuObject; 2],
    lit: bool,
}

/// One house's lamp faces.
#[derive(Default)]
pub struct LampFaces(Vec<Face>);

impl LampFaces {
    /// Among the `objects` just built, which are drawn lit; `of` names each one's item.
    pub fn of(objects: &[GpuObject], of: &[Option<String>], unlit: &Unlit) -> Self {
        let faces = objects.iter().zip(of).enumerate().filter_map(|(at, (o, of))| {
            let mut dark = *o;
            dark.material = *unlit.0.get(&o.material)?;
            Some(Face { at, of: of.clone(), both: [*o, dark], lit: true })
        });
        Self(faces.collect())
    }

    /// Writes again each face that is to go on or out; `lit` says whether an item's are on.
    pub fn light(&mut self, lit: impl Fn(Option<&str>) -> bool, mut write: impl FnMut(usize, &GpuObject)) {
        for f in &mut self.0 {
            let on = lit(f.of.as_deref());
            if on != f.lit {
                f.lit = on;
                write(f.at, &f.both[usize::from(!on)]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_render::scene::ObjectKind;

    #[test]
    fn a_lamps_face_goes_out_and_comes_back_and_nothing_else_changes() {
        let mut table = MaterialTable::new();
        let face = GpuMaterial { base: [1.0, 0.9, 0.8, 1.0], emissive: [3.0, 2.0, 1.0, 0.0], flags: F_TRUE_NITS, layer: -1, ..table.gpu[0] };
        let wood = GpuMaterial { base: [0.4, 0.3, 0.2, 1.0], ..table.gpu[0] };
        let (face, wood) = (table.named("lamp:nits", face), table.named("wood", wood));
        let unlit = Unlit::of(&mut table);
        let object = |material: u32| {
            let mut o = GpuObject::new(ObjectKind::Model, [0.0; 3], [1.0; 3], 0, 3, 0);
            o.material = material;
            o
        };
        assert!(unlit.has(face) && !unlit.has(wood));
        let mut faces = LampFaces::of(&[object(wood), object(face), object(wood)], &[None, None, None], &unlit);
        let turn = |faces: &mut LampFaces, lit: bool| {
            let mut out = vec![];
            faces.light(|_| lit, |at, o| out.push((at, table.gpu[o.material as usize])));
            out
        };
        assert!(turn(&mut faces, true).is_empty(), "it is drawn lit to begin with");
        let off = turn(&mut faces, false);
        assert_eq!((off.len(), off[0].0, off[0].1.base, off[0].1.emissive, off[0].1.flags), (1, 1, [1.0, 0.9, 0.8, 1.0], [0.0; 4], 0));
        assert!(turn(&mut faces, false).is_empty());
        assert_eq!(turn(&mut faces, true)[0].1.emissive, [3.0, 2.0, 1.0, 0.0]);

        // two items' faces: each goes with its own lamps, and all of them with the last
        let of = [Some("globe".to_string()), None, Some("fridge".to_string())];
        let mut faces = LampFaces::of(&[object(face), object(wood), object(face)], &of, &unlit);
        let mut lamps = |on: &[&str]| {
            let mut out = vec![];
            faces.light(|of| of.is_some_and(|of| on.contains(&of)), |at, o| out.push((at, o.material == face)));
            out
        };
        assert_eq!(lamps(&["fridge"]), [(0, false)], "the globe goes out, the fridge stays as it was");
        assert_eq!(lamps(&["globe"]), [(0, true), (2, false)]);
        assert_eq!(lamps(&[]), [(0, false)]);
        assert!(lamps(&[]).is_empty());
    }
}
