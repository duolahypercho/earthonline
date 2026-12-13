//! Optional game mip of the authored head. Each record indexes one triangle
//! of the close-up mesh and carries the three bind positions plus chart UVs.
//! A second outfit has a different triangle order, even with identical skin.
use super::{Atlas, BodyStyle, CookedTier};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::PathBuf};

const ASSET: eo_data::external::Set = eo_data::external::Set {
    env: "EO_ROWAN_ROOT",
    dir: "rowan",
};
const CHANNEL: usize = 256 * 256 * 4;
const TILE: usize = 3 * CHANNEL;
const COUNT: usize = 64;
const RECORD: usize = 4 + 3 * 3 * 4 + 3 * 2 * 2;

fn path(style: BodyStyle, index: usize) -> Option<PathBuf> {
    if !style.closeup() {
        return None;
    }
    let folder = if style.training() {
        "training"
    } else {
        "street"
    };
    let root = ASSET.root()?.join(folder);
    if index != 0 {
        // Each fitted face has its own UV seams and vertex positions.
        // Missing optional portraits use the shared skin relief instead.
        let file = root.join(format!("{index:02}")).join("Rowan.eoskin");
        return file.is_file().then_some(file);
    }
    let file = root.join("Rowan.eoskin");
    (ASSET.from_env() || file.is_file()).then_some(file)
}

pub(crate) fn fingerprint(h: &mut Sha256, style: BodyStyle) {
    for index in 0..super::CAST_SIZE {
        let Some(file) = path(style, index) else {
            continue;
        };
        h.update(b"portrait-tiles");
        h.update([index as u8]);
        if let Ok(bytes) = std::fs::read(file) {
            h.update(Sha256::digest(bytes));
        }
    }
}

fn sections(data: &[u8], triangles: usize) -> Result<(&[u8], &[u8])> {
    ensure!(
        data.len() >= 44 && &data[..8] == b"EOSKIN01",
        "invalid skin tile header"
    );
    let n = u32::from_le_bytes(data[8..12].try_into()?) as usize;
    ensure!(
        n > 0 && n <= triangles && data.len() == 44 + n * RECORD + COUNT * TILE,
        "invalid skin tile length"
    );
    let (payload, digest) = data.split_at(data.len() - 32);
    ensure!(
        Sha256::digest(payload).as_slice() == digest,
        "skin tile SHA-256 mismatch"
    );
    Ok(payload[12..].split_at(n * RECORD))
}

fn bind(tier: &mut CookedTier, records: &[u8]) -> Result<()> {
    // Share vertices *within* a chart. Only the packed coordinates differ
    // across seams, so both copies have identical normals, tags and weights.
    let mut copies = HashMap::new();
    let mut prev = None;
    for bytes in records.chunks_exact(RECORD) {
        let id = u32::from_le_bytes(bytes[0..4].try_into()?) as usize;
        ensure!(
            id < tier.indices.len() / 3 && prev.is_none_or(|p| id > p),
            "skin triangles not in mesh order"
        );
        prev = Some(id);
        let tri = &mut tier.indices[id * 3..id * 3 + 3];
        for (corner, index) in tri.iter_mut().enumerate() {
            let mut v = tier.vertices[*index as usize];
            for axis in 0..3 {
                let k = 4 + 12 * corner + axis * 4;
                let p = f32::from_le_bytes(bytes[k..k + 4].try_into()?);
                ensure!(
                    (p - v.pos[axis]).abs() < 0.000002,
                    "skin does not match triangle {id}, corner {corner}. Rebuild this outfit"
                );
            }
            // The last quadrant is free in the colour-swatch atlas. Keep
            // both edges one quantisation step inside the reserved region.
            v.uv = [0, 1].map(|i| {
                let k = 40 + corner * 4 + i * 2;
                let val = u16::from_le_bytes([bytes[k], bytes[k + 1]]);
                49153 + ((u32::from(val) * 16381 + 32767) / 65535) as u16
            });
            *index = *copies.entry((*index, v.uv)).or_insert_with(|| {
                let next = tier.vertices.len() as u32;
                tier.vertices.push(v);
                next
            });
        }
    }
    // Drop the replaced swatch vertices, retaining unmodified index order.
    let mut map = vec![u32::MAX; tier.vertices.len()];
    for &i in &tier.indices {
        map[i as usize] = 0;
    }
    let mut live = 0;
    for (from, to) in map.iter_mut().enumerate() {
        if *to == 0 {
            tier.vertices[live] = tier.vertices[from];
            *to = live as u32;
            live += 1;
        }
    }
    tier.vertices.truncate(live);
    for index in &mut tier.indices {
        *index = map[*index as usize];
    }
    Ok(())
}

pub(crate) fn attach(tier: &mut CookedTier, style: BodyStyle, index: usize) -> Result<Vec<Atlas>> {
    let Some(file) = path(style, index) else {
        return Ok(Vec::new());
    };
    let data = std::fs::read(&file).with_context(|| format!("read {}", file.display()))?;
    let (records, pixels) = sections(&data, tier.indices.len() / 3)?;
    bind(tier, records)?;
    eprintln!(
        "startup: portrait skin {} triangles, {} tiles",
        records.len() / RECORD,
        COUNT
    );
    Ok(pixels
        .chunks_exact(TILE)
        .map(|tile| Atlas {
            res: 256,
            maps: std::array::from_fn(|i| tile[i * CHANNEL..(i + 1) * CHANNEL].to_vec()),
            ..Atlas::default()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AgentVertex;

    #[test]
    fn authored_tiles_preserve_each_drawn_corner() {
        for style in [BodyStyle::CloseupTraining, BodyStyle::Closeup] {
            for index in 0..super::super::CAST_SIZE {
                let Some(asset) = path(style, index).filter(|p| p.is_file()) else {
                    eprintln!("No optional {style:?} portrait tile set");
                    continue;
                };
                let (_, mut tiers) = crate::humans::build(index, style);
                let tier = &mut tiers[0];
                let corners: Vec<_> = tier
                    .indices
                    .iter()
                    .map(|&i| tier.vertices[i as usize])
                    .collect();
                let tiles = attach(tier, style, index).unwrap();
                assert_eq!(tiles.len(), COUNT);
                assert_eq!(tier.indices.len(), corners.len());
                let mut chart = 0;
                for (&i, old) in tier.indices.iter().zip(corners) {
                    let new = tier.vertices[i as usize];
                    assert_eq!(new.pos, old.pos);
                    assert_eq!(new.tag, old.tag);
                    assert_eq!(new.joints, old.joints);
                    assert_eq!(new.weights, old.weights);
                    if new.uv != old.uv {
                        assert!(new.uv.iter().all(|v| (49153..65535).contains(v)));
                        chart += 1;
                    }
                }
                let count = (asset.metadata().unwrap().len() as usize - 44 - COUNT * TILE) / RECORD;
                assert_eq!(chart, count * 3);
            }
        }
    }

    #[test]
    fn only_chart_seams_split_with_weights_intact() {
        let mut tier = CookedTier {
            vertices: (0..4)
                .map(|i| AgentVertex {
                    pos: [i as f32, 0., 1.],
                    joints: [5, 4, 0, 0],
                    weights: [220, 35, 0, 0],
                    ..AgentVertex::default()
                })
                .collect(),
            indices: vec![0, 1, 2, 2, 1, 3],
            min: [0.; 3],
            max: [3.; 3],
        };
        let mut bytes = Vec::new();
        for (id, t) in tier.indices.chunks_exact(3).enumerate() {
            bytes.extend((id as u32).to_le_bytes());
            for &i in t {
                for k in tier.vertices[i as usize].pos {
                    bytes.extend(k.to_le_bytes());
                }
            }
            for &i in t {
                bytes.extend(((if i == 1 { id as u16 } else { 0 }) * 65535).to_le_bytes());
                bytes.extend(500u16.to_le_bytes());
            }
        }
        bind(&mut tier, &bytes).unwrap();
        assert_eq!(tier.vertices.len(), 5);
        assert_eq!(tier.indices[2], tier.indices[3]);
        assert_ne!(tier.indices[1], tier.indices[4]);
        assert!(
            tier.vertices
                .iter()
                .all(|v| v.weights == [220, 35, 0, 0] && v.joints == [5, 4, 0, 0])
        );
        bytes[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(bind(&mut tier, &bytes).is_err());
        assert!(sections(&bytes, 2).is_err());
    }
}
