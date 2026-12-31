//! Sandbox-only native road cache. The checked packet and terrain are still
//! read on every launch. Cache only resident road tiles before terrain fitting,
//! and replay the same preview callback and validation on both paths.
use super::Ground;
use crate::Layer;
use crate::TileMesh;
use crate::world_cache::{Codec, Reader, STREET_WORLD_SOURCE_HASH};
use anyhow::{Context, Result, ensure};
use eo_data::tables::{sha256, sha256_hex};
use eo_streetscape::VertexSemantics;
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"EOROAD01";
const MAX_PLAIN: usize = 96 * 1024 * 1024;
const MAX_FILE: usize = 64 * 1024 * 1024;
const MAX_TILES: usize = 256;
type Key = (i32, i32);

fn bounded(file: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(file)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= limit, "oversized road input");
    Ok(bytes)
}

fn fingerprint(packet: &Path, ground: &Ground) -> Result<[u8; 32]> {
    let mut bytes = MAGIC.to_vec();
    bytes.extend_from_slice(STREET_WORLD_SOURCE_HASH.as_bytes());
    bytes.extend_from_slice(&sha256(&bounded(packet, MAX_FILE)?));
    // The source digest covers street and streetscape code and compiled data.
    // Include the executable as well, for compiler and host configuration changes.
    let exe = std::env::current_exe()?;
    bytes.extend_from_slice(&sha256(&bounded(&exe, 256 * 1024 * 1024)?));
    let mut switches = std::env::vars_os()
        .filter(|(k, _)| k.as_encoded_bytes().starts_with(b"EO_"))
        .filter(|(k, _)| k != "EO_STREET_PROFILE")
        .collect::<Vec<_>>();
    switches.sort();
    for (name, value) in switches {
        for part in [name, value] {
            part.len().put(&mut bytes);
            bytes.extend_from_slice(part.as_encoded_bytes());
        }
    }
    for row in eo_data::tables::report() {
        bytes.extend_from_slice(row.path.as_bytes());
        bytes.extend_from_slice(row.sha256.as_bytes());
    }
    // The host's verified terrain loader has already run. Bind the exact
    // geometry it produced, including a plain-vs-gzip source switch.
    let mut terrain = Vec::new();
    ground.positions.put(&mut terrain);
    ground.indices.put(&mut terrain);
    ground.uv.put(&mut terrain);
    bytes.extend_from_slice(&sha256(&terrain));
    Ok(sha256(&bytes))
}

pub(super) struct Cache {
    path: PathBuf,
    key: [u8; 32],
    _lock: File,
}

impl Cache {
    pub fn open(output: &Path, packet: &Path, ground: &Ground) -> Result<Self> {
        ensure!(
            std::env::var_os("EO_SURVEYED_JUNCTION").is_none(),
            "external survey override"
        );
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()?;
        let output = output.canonicalize()?;
        ensure!(output.starts_with(&root), "outside the sandbox");
        let dir = output.join("road-tiles");
        if !dir.exists() {
            fs::DirBuilder::new().mode(0o700).create(&dir)?;
        }
        let meta = dir.symlink_metadata()?;
        let uid = std::env::current_exe()?.metadata()?.uid();
        ensure!(
            meta.is_dir() && meta.mode() & 0o077 == 0 && meta.uid() == uid,
            "untrusted road cache"
        );
        let lock = File::open(&dir)?;
        lock.try_lock()?;
        let key = fingerprint(packet, ground)?;
        let path = dir.join(format!("{}.gz", sha256_hex(&key)));
        Ok(Self {
            path,
            key,
            _lock: lock,
        })
    }

    pub fn load(&self) -> Result<Vec<(Key, TileMesh)>> {
        let meta = self.path.symlink_metadata()?;
        ensure!(
            meta.is_file()
                && meta.mode() & 0o077 == 0
                && meta.nlink() == 1
                && meta.uid() == self._lock.metadata()?.uid(),
            "unsafe road cache file"
        );
        let bytes = bounded(&self.path, MAX_FILE)?;
        ensure!(
            bytes.len() > 72
                && &bytes[..8] == MAGIC
                && bytes[8..40] == self.key
                && bytes[40..72] == sha256(&bytes[72..]),
            "road digest mismatch"
        );
        let mut raw = Vec::new();
        GzDecoder::new(&bytes[72..])
            .take(MAX_PLAIN as u64 + 1)
            .read_to_end(&mut raw)?;
        ensure!(raw.len() <= MAX_PLAIN, "oversized road tiles");
        decode(&raw)
    }

    pub fn store(&self, raw: &[u8]) -> Result<()> {
        ensure!(raw.len() <= MAX_PLAIN, "oversized road tiles");
        let mut gzip = GzEncoder::new(Vec::new(), Compression::fast());
        gzip.write_all(raw)?;
        let compressed = gzip.finish()?;
        ensure!(
            compressed.len() + 72 <= MAX_FILE,
            "oversized compressed road tiles"
        );
        let tmp = self
            .path
            .with_extension(format!("{}.partial", std::process::id()));
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp)?;
        let write = (|| -> Result<()> {
            file.write_all(MAGIC)?;
            file.write_all(&self.key)?;
            file.write_all(&sha256(&compressed))?;
            file.write_all(&compressed)?;
            file.sync_all()?;
            fs::rename(&tmp, &self.path)?;
            Ok(())
        })();
        if write.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        write
    }
}

pub(super) fn append(bytes: &mut Vec<u8>, key: Key, tile: &TileMesh) -> Result<()> {
    let n = tile.positions.len();
    let faces = tile.layers.len();
    ensure!(
        tile.reports.is_empty() && tile.edge_paving.is_empty(),
        "unhandled road metadata"
    );
    ensure!(
        n > 0
            && faces > 0
            && tile.indices.len() == faces * 3
            && tile.normals.len() == n
            && tile.colors.len() == n
            && tile.kerb.len() == n
            && tile.semantics.len() == n,
        "invalid cached tile dimensions"
    );
    let size = 16 + 64 * n + 13 * faces;
    ensure!(bytes.len() + size <= MAX_PLAIN, "oversized road cache");
    key.0.put(bytes);
    key.1.put(bytes);
    u32::try_from(n)?.put(bytes);
    u32::try_from(faces)?.put(bytes);
    for i in 0..n {
        tile.positions[i].put(bytes);
        tile.normals[i].put(bytes);
        tile.colors[i].put(bytes);
        tile.kerb[i].put(bytes);
        let s = tile.semantics[i];
        s.surface_kind.put(bytes);
        s.material_id.put(bytes);
        s.lane_id.put(bytes);
        s.uv.put(bytes);
        s.wheel_path_coord.put(bytes);
        s.stop_line_dist_m.put(bytes);
        s.gutter_dist_m.put(bytes);
        s.wear_seed.put(bytes);
        s.flags.put(bytes);
    }
    for &ix in &tile.indices {
        ix.put(bytes);
    }
    for &layer in &tile.layers {
        (layer as u8).put(bytes);
    }
    Ok(())
}

fn field<T: Codec>(input: &mut Reader<'_>) -> Result<T> {
    T::get(input).context("truncated road cache")
}

fn decode(raw: &[u8]) -> Result<Vec<(Key, TileMesh)>> {
    let mut input = Reader::new(raw);
    let mut tiles = Vec::new();
    let mut keys = BTreeSet::new();
    let mut remaining = raw.len();
    while !input.at_end() {
        let key = (field::<i32>(&mut input)?, field::<i32>(&mut input)?);
        let n = field::<u32>(&mut input)? as usize;
        let faces = field::<u32>(&mut input)? as usize;
        ensure!(
            keys.insert(key) && keys.len() <= MAX_TILES && n > 0 && faces > 0,
            "invalid tile count"
        );
        let size = 16 + n * 64 + faces * 13;
        ensure!(size <= remaining, "invalid tile length");
        remaining -= size;
        let mut tile = TileMesh {
            positions: Vec::with_capacity(n),
            normals: Vec::with_capacity(n),
            colors: Vec::with_capacity(n),
            kerb: Vec::with_capacity(n),
            semantics: Vec::with_capacity(n),
            indices: Vec::with_capacity(faces * 3),
            layers: Vec::with_capacity(faces),
            ..Default::default()
        };
        for _ in 0..n {
            tile.positions.push(field(&mut input)?);
            tile.normals.push(field(&mut input)?);
            tile.colors.push(field(&mut input)?);
            tile.kerb.push(field(&mut input)?);
            tile.semantics.push(VertexSemantics {
                surface_kind: field(&mut input)?,
                material_id: field(&mut input)?,
                lane_id: field(&mut input)?,
                uv: field(&mut input)?,
                wheel_path_coord: field(&mut input)?,
                stop_line_dist_m: field(&mut input)?,
                gutter_dist_m: field(&mut input)?,
                wear_seed: field(&mut input)?,
                flags: field(&mut input)?,
            });
        }
        for _ in 0..faces * 3 {
            let index = field::<u32>(&mut input)?;
            ensure!((index as usize) < n, "invalid road index");
            tile.indices.push(index);
        }
        for _ in 0..faces {
            tile.layers.push(match field::<u8>(&mut input)? {
                0 => Layer::Carriageway,
                1 => Layer::CurbFace,
                2 => Layer::CurbTop,
                3 => Layer::Sidewalk,
                4 => Layer::Ramp,
                5 => Layer::Verge,
                6 => Layer::Marking,
                7 => Layer::Ground,
                _ => anyhow::bail!("invalid road layer"),
            });
        }
        ensure!(
            tile.positions
                .iter()
                .flatten()
                .chain(tile.normals.iter().flatten())
                .chain(&tile.kerb)
                .all(|v| v.is_finite()),
            "non-finite road vertex"
        );
        ensure!(
            tile.semantics
                .iter()
                .all(|v| v.uv.iter().all(|x| x.is_finite())
                    && v.wheel_path_coord.is_finite()
                    && v.gutter_dist_m.is_finite()
                    && v.stop_line_dist_m.is_finite()),
            "non-finite road semantics"
        );
        tiles.push((key, tile));
    }
    ensure!(
        remaining == 0 && !tiles.is_empty(),
        "empty or incomplete road cache"
    );
    Ok(tiles)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> TileMesh {
        TileMesh {
            positions: vec![[1., 2., 3.], [4., 2., 3.], [1., 2., 6.]],
            normals: vec![[0., 1., 0.]; 3],
            colors: vec![0xffff_ccdd; 3],
            kerb: vec![1., 2., 3.],
            semantics: vec![
                VertexSemantics {
                    uv: [4., 5.],
                    wear_seed: 123,
                    flags: 178,
                    ..Default::default()
                };
                3
            ],
            indices: vec![0, 1, 2],
            layers: vec![Layer::Sidewalk],
            ..Default::default()
        }
    }

    #[test]
    fn road_roundtrip_and_invalid_lengths() -> Result<()> {
        let mut bytes = Vec::new();
        append(&mut bytes, (-1, 1), &sample())?;
        let mut decoded = decode(&bytes)?;
        let (key, tile) = decoded.pop().unwrap();
        let mut again = Vec::new();
        append(&mut again, key, &tile)?;
        assert_eq!(bytes, again);
        for i in 0..bytes.len() {
            assert!(decode(&bytes[..i]).is_err());
        }
        let mut oversized = bytes.clone();
        oversized[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode(&oversized).is_err());
        let mut invalid = bytes.clone();
        *invalid.last_mut().unwrap() = 99;
        assert!(decode(&invalid).is_err());
        append(&mut bytes, key, &tile)?;
        assert!(decode(&bytes).is_err());
        Ok(())
    }
}
