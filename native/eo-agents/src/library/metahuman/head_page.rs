//! Keep the 1K faces at their native texel density alongside 4K portraits.
//! BC3 and BC5 each use 16 bytes per 4x4 block. Copy compressed block rows
//! into a single array slice, preserving every authored mip and tangent UV.

use super::{HdHeadLayer, eye_chart::EyeChart};
use anyhow::{Context, Result, ensure};

const HEAD: usize = 1024;
const GRID: usize = 4;
const PAGE: usize = HEAD * GRID;

pub(super) fn insert(page: &mut HdHeadLayer, head: &HdHeadLayer, tile: usize) -> Result<()> {
    ensure!(tile < GRID * GRID && head.res == HEAD as u32, "invalid resident head tile");
    ensure!(
        head.hair_albedo_bc3.is_empty() && head.body_albedo_bc3.is_empty() && head.wrinkle_normal_bc5.is_empty(),
        "the compact resident page supports only albedo, normal and skin maps"
    );
    page.res = PAGE as u32;
    page.bc_levels = PAGE.trailing_zeros() - 1;
    copy_tiles(&mut page.head_albedo_bc3, &head.head_albedo_bc3, tile, HEAD)?;
    copy_tiles(&mut page.head_normal_bc5, &head.head_normal_bc5, tile, HEAD)?;
    copy_tiles(&mut page.skin_aux_bc3, &head.skin_aux_bc3, tile, HEAD)
}

fn copy_tiles(dst: &mut Vec<u8>, src: &[u8], tile: usize, head: usize) -> Result<()> {
    let page = head * GRID;
    let bytes = |n: usize| (n * n - 4) * 4 / 3;
    ensure!(src.len() == bytes(head), "resident mip chain length mismatch");
    if dst.is_empty() {
        dst.resize(bytes(page), 0);
    }
    let (mut from, mut to) = (0, 0);
    let mut edge = head;
    while edge >= 4 {
        let row = edge / 4 * 16;
        let stride = row * GRID;
        let start = to + (tile / GRID * (edge / 4) * stride) + tile % GRID * row;
        for y in 0..edge / 4 {
            let at = start + y * stride;
            dst[at..at + row].copy_from_slice(&src[from..from + row]);
            from += row;
        }
        to += edge * edge * GRID * GRID;
        edge /= 2;
    }
    // The last two page mips are smaller than a grid of BC blocks. No
    // individual face is resolved there. Use a valid authored block.
    if tile == 0 {
        for block in dst[to..].chunks_exact_mut(16) {
            block.copy_from_slice(&src[src.len() - 16..]);
        }
    }
    Ok(())
}

/// A compatible face can reuse the measured skin detail and optical charts
/// without replacing its fit, complexion, expression weights or iris axes.
/// Require full chart correspondence before binding any source material.
pub(super) struct DetailSource {
    layer: u32,
    pub(super) model: u32,
    visibility: std::collections::HashMap<[u16; 2], u8>,
    eyes: EyeChart,
    teeth: std::collections::HashSet<[u16; 2]>,
}

impl DetailSource {
    pub(super) fn read(lib: &super::Library) -> Result<Self> {
        let cast = lib.meta.metahuman_actor.as_ref().context("missing optical source cast")?;
        let model = *cast.models.first().context("missing optical source actor")?;
        ensure!(cast.optical_source(model) == Some(model), "unverified optical source record");
        let source = lib.meta.hero_models.iter().find(|h| h.model == model)
            .context("missing source hero metadata")?;
        let layer = source.hd_head_layer;
        let maps = lib.hd_heads.get(layer as usize).context("missing source HD layer")?;
        let bytes = (2048usize * 2048 - 4) * 4 / 3;
        ensure!(
            maps.res == 4096 && maps.body_res == 2048
                && maps.body_albedo_bc3.len() == bytes && maps.body_normal_bc5.len() == bytes,
            "incomplete source optical maps"
        );
        let start = source.base_vertex as usize;
        let end = start + source.vertex_count as usize;
        let samples = lib.hero_extra.get(start..end).context("missing source hero attributes")?;
        let vertices = lib.vertices.get(start..end).context("missing source vertices")?;
        let mesh = lib.meshes.get(source.lod0_mesh as usize).context("missing source LOD0")?;
        ensure!(mesh.base_vertex as usize == start, "inconsistent source LOD0");
        let first = mesh.first_index as usize;
        let indices = lib.indices.get(first..first + mesh.index_count as usize)
            .context("missing source LOD0 indices")?;
        let eyes = EyeChart::capture(vertices, samples, indices, &lib.materials, &lib.atlases)?;
        let mut visibility = std::collections::HashMap::new();
        let mut teeth = std::collections::HashSet::new();
        for v in samples {
            match v.attrs {
                [158, _, ao, 0x11] => {
                    visibility.insert(v.hd_uv, ao);
                }
                [_, _, _, 0x58] => {
                    teeth.insert(v.hd_uv);
                }
                _ => {}
            }
        }
        ensure!(!visibility.is_empty() && !teeth.is_empty(), "incomplete source detail");
        Ok(Self { model, layer, visibility, eyes, teeth })
    }

    pub(super) fn apply(
        &self,
        mesh: &mut super::Mesh,
        materials: &mut [u32; 9],
        skin_layer: u32,
    ) -> Result<u32> {
        ensure!(skin_layer < 0xffff && self.layer < 0xffff && self.layer != skin_layer,
            "invalid resident layer pairing");
        let mut roles = 0u32;
        for v in &mesh.extra {
            let role = v.attrs[3];
            match role {
                0x11 => ensure!(self.visibility.contains_key(&v.hd_uv), "unmatched face sample"),
                8 => ensure!(self.teeth.contains(&v.hd_uv), "unmatched tooth sample"),
                4 | 5 => (),
                _ => continue,
            }
            roles |= 1 << role;
        }
        ensure!(roles == ((1 << 0x11) | (1 << 4) | (1 << 5) | (1 << 8)),
            "missing resident detail role");
        self.eyes.bind(&mut mesh.tier.vertices, &mesh.extra, &mesh.tier.indices, materials)?;
        for v in &mut mesh.extra {
            match v.attrs[3] {
                0x11 => {
                    v.attrs[0] = 158;
                    v.attrs[2] = self.visibility[&v.hd_uv];
                }
                4 | 5 => {
                    v.attrs[0] = 156;
                    v.attrs[3] |= 0x50;
                }
                8 => v.attrs[3] = 0x58,
                0x87 if matches!(v.attrs[0], 2 | 3) => v.attrs[0] |= 0x40,
                _ => {}
            }
        }
        Ok(crate::people::pack_hd_layer(skin_layer, self.layer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_mip_rows_keep_each_identity_and_normal_block() {
        let mut page = Vec::new();
        for tile in (0..8).rev() {
            let data = (0..5).flat_map(|b| [tile as u8 * 10 + b; 16]).collect::<Vec<_>>();
            copy_tiles(&mut page, &data, tile, 8).unwrap();
        }
        assert_eq!(page.len(), 32 * 32 + 16 * 16 + 8 * 8 + 4 * 4);
        for tile in 0..8 {
            for b in 0..4 {
                let x = (tile % 4) * 2 + b % 2;
                let y = (tile / 4) * 2 + b / 2;
                let offset = (y * 8 + x) * 16;
                assert_eq!(&page[offset..offset + 16], &[tile as u8 * 10 + b as u8; 16]);
            }
            let next = 32 * 32 + tile * 16;
            assert_eq!(&page[next..next + 16], &[tile as u8 * 10 + 4; 16]);
        }
        assert!(page[32 * 32 + 16 * 16..].iter().all(|&b| b == 4));
        assert!(copy_tiles(&mut page, &[0; 79], 0, 8).is_err());
    }
}
