//! Ordinary globe coordinates and material IDs paired with the fitted optical page.
//! The UVs describe two charts. HD UVs may repeat on opposite sides of the face.

use super::{AgentMaterial, AgentVertex, Atlas, HeroVertexExtra, valid_chart};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};

const EYE_VERTICES: usize = 802;
const EYE_TRIANGLES: usize = 1536;
type Key = (u8, [u16; 2]);

pub(super) struct EyeChart {
    uv: HashMap<Key, [u16; 2]>,
    materials: [u32; 2],
    faces: HashSet<[Key; 3]>,
}

fn key(vertex: &AgentVertex, extra: &HeroVertexExtra) -> Result<Key> {
    let joint = vertex.joints[0];
    ensure!(
        matches!(joint, 7 | 8) && vertex.weights == [255, 0, 0, 0],
        "expected a rigid left or right globe"
    );
    Ok((joint, extra.hd_uv))
}

// The iris boundary varies by fit. A triangle may span both optical
// roles, but it may never mix hemispheres, other charts or shell vertices.
fn check_faces(
    indices: &[u32],
    samples: &HashMap<usize, (Key, [u16; 2])>,
) -> Result<HashSet<[Key; 3]>> {
    let mut faces = HashSet::new();
    let mut used = HashSet::new();
    let mut counts = [0; 2];
    ensure!(indices.len() % 3 == 0, "invalid optic index count");
    for tri in indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        let corners = ids.map(|i| samples.get(&i));
        if corners.iter().all(Option::is_none) {
            continue;
        }
        let [Some(a), Some(b), Some(c)] = corners else {
            anyhow::bail!("globe triangle crosses a material boundary");
        };
        let (joint, _) = a.0;
        let keys = [a.0, b.0, c.0];
        ensure!(keys.iter().all(|k| k.0 == joint), "mixed eye joints");
        let face = keys.min([b.0, c.0, a.0]).min([c.0, a.0, b.0]);
        ensure!(faces.insert(face), "duplicate eye triangle");
        ensure!(valid_chart([a.1, b.1, c.1]), "collapsed ordinary eye chart");
        counts[(joint - 7) as usize] += 1;
        used.extend(ids);
    }
    ensure!(
        counts == [EYE_TRIANGLES; 2] && used.len() == samples.len(),
        "incomplete eye topology"
    );
    Ok(faces)
}

impl EyeChart {
    // Capture the matched source material IDs, rather than assuming the
    // ordinary atlas and HD body page have the same layer number.
    pub(super) fn capture(
        vertices: &[AgentVertex],
        extra: &[HeroVertexExtra],
        indices: &[u32],
        materials: &[AgentMaterial],
        atlases: &[Atlas],
    ) -> Result<Self> {
        ensure!(vertices.len() == extra.len(), "invalid optical source length");
        let mut uv = HashMap::new();
        let mut samples = HashMap::new();
        let mut material_ids = [None; 2];
        let mut layer = None;
        let mut counts = [0; 2];
        for (i, (v, ex)) in vertices.iter().zip(extra).enumerate() {
            let role = crate::vertex_role(v.tag);
            if !matches!(role, 4 | 5) && !matches!(ex.attrs[3] & 15, 4 | 5) {
                continue;
            }
            if matches!(ex.attrs, [153 | 155, _, _, 0x75]) && role == 5 {
                continue;
            }
            ensure!(
                matches!(role, 4 | 5) && ex.attrs[0] == 156 && ex.attrs[3] == (0x50 | role as u8),
                "unsupported source globe"
            );
            let id = v.tag & 0xffff;
            let mat = materials.get(id as usize).context("missing source eye material")?;
            ensure!(
                mat.flags & (crate::M_ATLAS | crate::M_HERO_HEAD)
                    == (crate::M_ATLAS | crate::M_HERO_HEAD)
                    && (mat.flags & crate::M_PERSON_ROLE_MASK) >> crate::M_PERSON_ROLE_SHIFT == role,
                "invalid source eye material"
            );
            let previous = material_ids[(role - 4) as usize].get_or_insert(id);
            ensure!(*previous == id, "ambiguous eye material");
            ensure!(*layer.get_or_insert(mat.layer) == mat.layer, "split source atlas");
            let atlas = atlases.get(mat.layer as usize).context("missing source atlas")?;
            ensure!(
                atlas.res == 256 && atlas.maps.iter().all(|m| m.len() == 256 * 256 * 4),
                "incomplete ordinary eye atlas"
            );
            let [x, y] = v.uv.map(|u| usize::from(u >> 8));
            ensure!(
                (128..224).contains(&x) && (128..224).contains(&y)
                    && atlas.maps[0][(y * 256 + x) * 4 + 3] == 255,
                "source eye sample outside the opaque chart"
            );
            let k = key(v, ex)?;
            ensure!(uv.insert(k, v.uv).is_none(), "ambiguous source eye coordinate");
            samples.insert(i, (k, v.uv));
            counts[(k.0 - 7) as usize] += 1;
        }
        ensure!(counts == [EYE_VERTICES; 2], "incomplete source globes");
        let faces = check_faces(indices, &samples)?;
        let [Some(sclera), Some(iris)] = material_ids else {
            anyhow::bail!("missing source globe role");
        };
        Ok(Self { uv, materials: [sclera, iris], faces })
    }

    // Validate the entire pair before editing a vertex or material. All
    // simplifications subsequently select from these same packed samples.
    pub(super) fn bind(
        &self,
        vertices: &mut [AgentVertex],
        extra: &[HeroVertexExtra],
        indices: &[u32],
        materials: &mut [u32; 9],
    ) -> Result<()> {
        ensure!(vertices.len() == extra.len(), "invalid resident optical length");
        let mut samples = HashMap::new();
        let mut seen = HashSet::new();
        for (i, (v, ex)) in vertices.iter().zip(extra).enumerate() {
            let role = crate::vertex_role(v.tag);
            if !matches!(role, 4 | 5) && !matches!(ex.attrs[3] & 15, 4 | 5) {
                continue;
            }
            ensure!(
                matches!(role, 4 | 5) && ex.attrs[0] == 150 && ex.attrs[3] == role as u8,
                "unsupported resident globe"
            );
            let k = key(v, ex)?;
            let uv = *self.uv.get(&k).context("unmatched resident eye coordinate")?;
            ensure!(seen.insert(k), "duplicate resident eye coordinate");
            samples.insert(i, (k, uv));
        }
        ensure!(seen.len() == self.uv.len(), "incomplete resident globes");
        ensure!(check_faces(indices, &samples)? == self.faces, "incompatible eye topology");
        for (i, (_, uv)) in samples {
            vertices[i].uv = uv;
        }
        materials[3..5].copy_from_slice(&self.materials);
        Ok(())
    }
}
