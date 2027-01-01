//! Native low shrub packing. Blade shape comes from triangles. Neither
//! family uses the card discard path or an independent leaf-base wiggle.
use super::*;
use crate::props_lib::{
    Builder, P_BIG, P_TEX, PropMaterial, PropVertex, SURFACE_TAG_FOLIAGE, push_mat,
    surface_tag_flags,
};
use eo_props::survey_models::{GroveFit, GroveKind};

#[derive(Clone, Copy)]
pub struct Materials {
    generic: [u32; 2],
    tea: Option<[u32; 2]>,
}

impl Materials {
    pub(super) fn rows(self, source: &LowSource) -> Option<[u32; 2]> {
        use eo_landmarks::grove::{TEA_TREE, UNDERSTORY};
        let species = source.tree.species.name;
        if species == TEA_TREE.name {
            self.tea
        } else {
            (species == UNDERSTORY.name).then_some(self.generic)
        }
    }

    /// No P_LEAF flag here. Independent card sway would detach the root.
    pub(crate) fn blade_rows(self) -> [u32; 2] {
        [self.generic[1], self.tea.map_or(u32::MAX, |pair| pair[1])]
    }

    /// Call once before material upload. Only the successful native atlas
    /// path can supply the species texture. A white fallback is not an atlas.
    pub fn register(materials: &mut Vec<PropMaterial>, atlas_ready: bool) -> Self {
        let tag = surface_tag_flags(SURFACE_TAG_FOLIAGE);
        let mut pair = |rough: [f32; 2], flags, layer| {
            rough.map(|r| push_mat(materials, [255; 3], r, 0., tag | flags, layer))
        };
        let generic = pair([0.95, 0.85], 0, -1);
        let tea = atlas_ready.then(|| pair([0.9, 0.7], P_TEX | P_BIG, 0));
        Self { generic, tea }
    }
}

pub(super) struct Packed {
    pub wood_vertices: u32,
    pub vertices: Vec<PropVertex>,
    pub indices: Vec<u32>,
    pub assembly: Option<Result<assembly::Source, String>>,
}
impl Packed {
    pub(super) fn new(fit: GroveFit, mats: Materials) -> Option<Self> {
        let (ids, stride) = match (fit.kind, fit.ovate_blades) {
            (GroveKind::Tea, false) => (mats.tea?, 7),
            (GroveKind::Tea, true) => return None,
            (GroveKind::Understory, false) => (mats.generic, 4),
            (GroveKind::Understory, true) => (mats.generic, 6),
        };
        let mesh = fit.mesh;
        if mesh.positions.len() > VERTICES || mesh.indices.len() > INDICES {
            return None;
        }
        let mut b = Builder::default();
        crate::props_lib2::tree_mesh_bark(&mut b, &mesh, ids[0], ids[1], f32::INFINITY);
        let wood = mesh.user.wood_vertex_count as usize;
        if wood + stride * fit.joints.len() != b.v.len() {
            return None;
        }
        for (j, joint) in fit.joints.into_iter().enumerate() {
            let support = joint.support as usize;
            let root = joint.root as usize;
            if root != wood + j * stride || support >= wood || b.v[support].pos != b.v[root].pos {
                return None;
            }
            let bits = b.v[support].pad;
            let w = f32::from_bits(bits);
            // This fraction is measured before atlas placement and V flip.
            // Understory UVs use the entire unit square. Their longitudinal
            // coordinate follows the actual bud and shoulder of this shoot.
            for (k, v) in b.v[root..root + stride].iter_mut().enumerate() {
                let u = match fit.kind {
                    GroveKind::Tea => [0., 0.25, 0.625, 1., 0.625, 0.25, 0.5][k],
                    GroveKind::Understory => mesh.uvs[root + k][1],
                };
                if !(0.0..=1.0).contains(&u) || (k == 0 && u != 0.) {
                    return None;
                }
                v.pad = if u == 0. {
                    bits
                } else {
                    (w + (1. - w) * 0.4 * u).to_bits()
                };
            }
        }
        // Ray hits use the vertex tag, since these are the actual open
        // blades, not a closed canopy proxy. Never let a triangle straddle
        // the two tags, or reference a vertex outside its slot.
        if wood == 0
            || wood >= b.v.len()
            || b.opaque.is_empty()
            || b.cut.is_empty()
            || !b.opaque.len().is_multiple_of(3)
            || !b.cut.len().is_multiple_of(3)
            || b.opaque.iter().any(|&i| i as usize >= wood)
            || b.cut
                .iter()
                .any(|&i| !(wood..b.v.len()).contains(&(i as usize)))
        {
            return None;
        }
        b.opaque.append(&mut b.cut);
        if b.opaque != mesh.indices {
            return None;
        }
        Some(Self {
            wood_vertices: wood as u32,
            vertices: b.v,
            indices: b.opaque,
            assembly: None,
        })
    }
}
