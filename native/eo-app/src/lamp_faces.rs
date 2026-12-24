//! (`--house-plans`) The glowing face of a lamp goes out with its light. A lamp's bulb or diffuser is a
//! material in true luminance (`eo_render::authored::F_TRUE_NITS`); while none of a house's lamps
//! is on, its objects take that material's unlit copy instead: the same glass, giving off nothing.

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
}

/// One house's lamp faces: their places among its objects, each lit and unlit, and which is drawn.
#[derive(Default)]
pub struct LampFaces {
    faces: Vec<(usize, [GpuObject; 2])>,
    unlit: bool,
}

impl LampFaces {
    /// Among the `objects` just built, which are drawn lit.
    pub fn of(objects: &[GpuObject], unlit: &Unlit) -> Self {
        let faces = objects.iter().enumerate().filter_map(|(i, o)| {
            let mut dark = *o;
            dark.material = *unlit.0.get(&o.material)?;
            Some((i, [*o, dark]))
        });
        Self { faces: faces.collect(), unlit: false }
    }

    /// Writes the faces again if they are to change to `lit` or from it.
    pub fn light(&mut self, lit: bool, mut write: impl FnMut(usize, &GpuObject)) {
        if self.unlit != lit {
            return;
        }
        self.unlit = !lit;
        for (at, o) in &self.faces {
            write(*at, &o[usize::from(!lit)]);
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
        let mut faces = LampFaces::of(&[object(wood), object(face), object(wood)], &unlit);
        let turn = |faces: &mut LampFaces, lit: bool| {
            let mut out = vec![];
            faces.light(lit, |at, o| out.push((at, table.gpu[o.material as usize])));
            out
        };
        assert!(turn(&mut faces, true).is_empty(), "it is drawn lit to begin with");
        let off = turn(&mut faces, false);
        assert_eq!((off.len(), off[0].0, off[0].1.base, off[0].1.emissive, off[0].1.flags), (1, 1, [1.0, 0.9, 0.8, 1.0], [0.0; 4], 0));
        assert!(turn(&mut faces, false).is_empty());
        assert_eq!(turn(&mut faces, true)[0].1.emissive, [3.0, 2.0, 1.0, 0.0]);
    }
}
