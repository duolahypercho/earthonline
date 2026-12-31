//! Restore the known flat resident face island from a verified portrait.
//! The donor and receiver retain their own geometry, colour and identity.

use super::{AgentVertex, Atlas, HeroVertexExtra, Library, Mesh};
use std::collections::BTreeMap;

const SIDE: usize = 256;
const WIDTH: usize = 128;
const HEIGHT: usize = 192;
const FACE: u8 = 0x11;
pub(super) const SOURCE_DNA: &str = "9c4f1ded0eeb836e10d4735cab106a4be78117c408e0905de132a633d4d8d773";
// Row-major XY and ORM.g only. This is shared by Reference02 and r05,
// even when a variant uses a different verified complexion.
const DETAIL_SHA: &str = "5805354b08aba41c57bdf81c5322c4e3490a0017aa0d9e0fc9f003b977ad7739";

type Uv = [u16; 2];

pub(super) struct Donor {
    layer: usize,
    chart: BTreeMap<Uv, Uv>,
}

fn offset(x: usize, y: usize) -> usize {
    (y * SIDE + x) * 4
}

fn face_pixels() -> impl Iterator<Item = usize> {
    (0..HEIGHT).flat_map(|y| (0..WIDTH).map(move |x| offset(x, y)))
}

fn plain(atlas: &Atlas) -> bool {
    atlas.res == SIDE as u32
        && atlas.bc_levels == 0
        && atlas.bc.iter().all(Vec::is_empty)
        && atlas.maps.iter().all(|m| m.len() == SIDE * SIDE * 4)
}

fn detail_digest(atlas: &Atlas) -> String {
    let mut bytes = Vec::with_capacity(WIDTH * HEIGHT * 3);
    for i in face_pixels() {
        bytes.extend_from_slice(&atlas.maps[1][i..i + 2]);
        bytes.push(atlas.maps[2][i + 1]);
    }
    super::hex_digest(&bytes)
}

fn texel(uv: Uv) -> [f32; 2] {
    uv.map(|p| f32::from(p) * (SIDE as f32 / 65535.0))
}

// These charts have a 123 by 187 span and half-texel centres. Account
// for independent UNORM16 rounding of the two representations.
fn registered(hd: Uv, uv: Uv) -> bool {
    let [x, y] = texel(uv);
    let [u, v] = hd.map(|p| f32::from(p) / 65535.0);
    (x - (2.5 + 123.0 * u)).abs() <= 0.006 && (y - (2.5 + 187.0 * v)).abs() <= 0.006
}

// A single rectangle per triangle covers subpixel UV slivers. Include
// every contributing 8x8 tile through mip 3 of the 256 atlas. Reserve
// neighbouring material islands even when a coarse tap could reach them.
fn footprint(
    vertices: &[AgentVertex],
    extra: &[HeroVertexExtra],
    indices: &[u32],
) -> Option<Vec<bool>> {
    let mut mask = vec![false; WIDTH * HEIGHT];
    let mut tris = indices.chunks_exact(3);
    for tri in &mut tris {
        let mut min = [SIDE as f32; 2];
        let mut max = [0.0f32; 2];
        let skin = extra.get(tri[0] as usize)?.attrs[3] == FACE;
        for &index in tri {
            let index = index as usize;
            let v = vertices.get(index)?;
            if (extra.get(index)?.attrs[3] == FACE) != skin {
                return None;
            }
            let uv = texel(v.uv);
            for axis in 0..2 {
                min[axis] = min[axis].min(uv[axis]);
                max[axis] = max[axis].max(uv[axis]);
            }
        }
        if !skin {
            if min[0] < (WIDTH + 1) as f32 && min[1] < (HEIGHT + 1) as f32 {
                return None;
            }
            continue;
        }
        if min[0] < 2.0 || min[1] < 2.0 || max[0] > 126.0 || max[1] > 190.0 {
            return None;
        }
        let start = min.map(|v| ((v - 4.0) / 8.0).floor().max(0.0) as usize * 8);
        let stop = max.map(|v| ((v - 4.0) / 8.0).floor().max(0.0) as usize * 8 + 16);
        let stop = [stop[0].min(WIDTH), stop[1].min(HEIGHT)];
        for y in start[1]..stop[1] {
            mask[y * WIDTH + start[0]..y * WIDTH + stop[0]].fill(true);
        }
    }
    (!mask.iter().all(|&b| !b) && tris.remainder().is_empty()).then_some(mask)
}

impl Donor {
    pub(super) fn read(lib: &Library) -> Option<Self> {
        let cast = lib.meta.metahuman_actor.as_ref()?;
        if cast.source_head(0)? != SOURCE_DNA {
            return None;
        }
        let model = *cast.models.first()?;
        let head = lib.meta.hero_models.iter().find(|h| h.model == model)?;
        let start = head.base_vertex as usize;
        let end = start.checked_add(head.vertex_count as usize)?;
        let vertices = lib.vertices.get(start..end)?;
        let extra = lib.hero_extra.get(start..end)?;
        let mut chart = BTreeMap::new();
        let mut layer = None;
        for (v, e) in vertices.iter().zip(extra) {
            if e.attrs[3] != FACE {
                continue;
            }
            let mat = lib.materials.get((v.tag & 0xffff) as usize)?;
            // The registered lips have a separate anatomical role on the
            // ordinary mesh but share the measured face chart.
            let role = crate::vertex_role(v.tag);
            if e.attrs[0] != 158
                || !matches!(role, crate::M_ROLE_FACE_SKIN | crate::M_ROLE_LIPS)
                || mat.flags & crate::M_ATLAS == 0
                || (mat.flags & crate::M_PERSON_ROLE_MASK) >> crate::M_PERSON_ROLE_SHIFT != role
                || !registered(e.hd_uv, v.uv)
                || chart.insert(e.hd_uv, v.uv).is_some()
            {
                return None;
            }
            let current = usize::try_from(mat.layer).ok()?;
            if layer
                .replace(current)
                .is_some_and(|previous| previous != current)
            {
                return None;
            }
        }
        let layer = layer?;
        let atlas = lib.atlases.get(layer)?;
        (plain(atlas) && detail_digest(atlas) == DETAIL_SHA).then_some(Self { layer, chart })
    }

    pub(super) fn restore(
        &self,
        lib: &mut Library,
        dna: &str,
        layer: usize,
        mesh: &Mesh,
    ) -> Option<usize> {
        if dna != SOURCE_DNA || layer <= self.layer || layer >= lib.atlases.len() {
            return None;
        }
        let (prior, added) = lib.atlases.split_at_mut(layer);
        let donor = prior.get(self.layer)?;
        let target = added.first_mut()?;
        let vertices = &mesh.tier.vertices;
        let extra = &mesh.extra;
        if !plain(target) || vertices.len() != extra.len() {
            return None;
        }
        for (v, e) in vertices.iter().zip(extra) {
            if crate::vertex_role(v.tag) != u32::from(e.attrs[3] & 15) {
                return None;
            }
            if e.attrs[3] == FACE && (e.attrs[0] != 150 || self.chart.get(&e.hd_uv) != Some(&v.uv))
            {
                return None;
            }
        }
        if !face_pixels()
            .all(|i| target.maps[1][i..i + 2] == [128, 128] && target.maps[2][i + 1] == 123)
        {
            return None;
        }
        let mask = footprint(vertices, extra, &mesh.tier.indices)?;
        let mut pixels = 0;
        for (i, active) in face_pixels().zip(mask) {
            if active {
                target.maps[1][i..i + 2].copy_from_slice(&donor.maps[1][i..i + 2]);
                target.maps[2][i + 1] = donor.maps[2][i + 1];
                pixels += 1;
            }
        }
        Some(pixels)
    }
}
