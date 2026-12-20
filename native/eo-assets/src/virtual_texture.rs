//! Random-access repeatable PBR packs. The index authenticates each triplet,
//! so warm opens need only the index and the pinned mips. The original BC
//! blocks (including +Y normals and height) never pass through a second codec.
use crate::cc0::{self, CookedSet, SetDef, SetKind};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};

pub const SIDE: usize = 4096;
pub const TILE: usize = 128;
pub const BORDER: usize = 16;
pub const PITCH: usize = TILE + 2 * BORDER;
pub const PAGE_BYTES: usize = 3 * PITCH * PITCH;
pub const TAIL: usize = (SIDE / TILE).ilog2() as usize;
pub const LEVELS: usize = SIDE.ilog2() as usize - 1;
pub const PINNED: usize = LEVELS - TAIL;
pub const FINE: usize = ((SIDE / TILE).pow(2) - 1) / 3 * 4;
pub const PAGES: usize = FINE + PINNED;
const MAGIC: &[u8; 8] = b"EOVT0001";
const INDEX: usize = 8 + 32 + 8 * 4 + PAGES * 32;
const HEADER: usize = INDEX + 32;
pub type Key = [u8; 32];

/// Bake recipe + ordered verified source identities. Roles are explicit:
/// exchanging a normal and a colour map must change the key. Neither paths,
/// region IDs nor the renderer's choice of layer enter the identity.
pub fn content_key(recipe: &[u8], sources: &[(&str, Key)]) -> Key {
    let mut h = Sha256::new();
    h.update(MAGIC);
    h.update(b"repeat/bc7-srgb/bc5-xy+Y/bc7-rough-ao-height-metal");
    for n in [SIDE, TILE, BORDER, recipe.len()] {
        h.update((n as u64).to_le_bytes());
    }
    h.update(recipe);
    for (role, digest) in sources {
        h.update((role.len() as u64).to_le_bytes());
        h.update(role.as_bytes());
        h.update(digest);
    }
    h.finalize().into()
}

fn scan_key(def: &SetDef) -> Result<Key> {
    let asset = cc0::Cc0Manifest::get()
        .asset(def.id)
        .context("missing scan")?;
    let mut sources = vec![];
    for f in &asset.files {
        let mut hash = [0u8; 32];
        ensure!(
            f.sha256.is_ascii() && f.sha256.len() == 64,
            "bad scan digest"
        );
        for (i, b) in hash.iter_mut().enumerate() {
            *b = u8::from_str_radix(&f.sha256[i * 2..i * 2 + 2], 16)?;
        }
        sources.push((f.role.as_str(), hash));
    }
    sources.sort_unstable();
    let recipe = format!(
        "{} {} {:?} {:?} {} {}",
        env!("EO_TEXTURE_COOK_HASH"),
        cc0::COOK_VERSION,
        def.scale,
        asset.size_m,
        def.rough_default,
        cc0::rough_mips()
    );
    Ok(content_key(recipe.as_bytes(), &sources))
}

pub fn page_id(mip: usize, x: usize, y: usize) -> Option<usize> {
    if mip >= LEVELS {
        return None;
    }
    let grid = ((SIDE >> mip) / TILE).max(1);
    if x >= grid || y >= grid {
        return None;
    }
    Some(if mip >= TAIL {
        FINE + mip - TAIL
    } else {
        FINE - (grid * grid - 1) / 3 * 4 + y * grid + x
    })
}

// All origins, borders and extents are multiples of one 4x4 BC block.
// Small tail levels repeat inside the same footprint, including 4x4.
fn tile(set: &CookedSet, mip: usize, x: usize, y: usize) -> Vec<u8> {
    let n = (SIDE >> mip) / 4;
    let mut out = Vec::with_capacity(PAGE_BYTES);
    for map in &set.maps {
        for row in 0..PITCH / 4 {
            let sy = (y * TILE / 4 + row + n * BORDER - BORDER / 4) % n;
            let mut sx = (x * TILE / 4 + n * BORDER - BORDER / 4) % n;
            let mut left = PITCH / 4;
            while left > 0 {
                let blocks = left.min(n - sx);
                let start = (sy * n + sx) * 16;
                out.extend_from_slice(&map[mip][start..start + blocks * 16]);
                left -= blocks;
                sx = 0;
            }
        }
    }
    out
}

/// Emit into a caller-owned staging file. A portable manifest pins the
/// returned index digest alongside its content key and source provenance.
pub fn cook(file: &mut File, key: Key, set: &CookedSet) -> Result<Key> {
    ensure!(
        set.kind == SetKind::Material && set.res as usize == SIDE,
        "expected 4K PBR material"
    );
    for map in &set.maps {
        ensure!(
            map.len() == LEVELS
                && map
                    .iter()
                    .enumerate()
                    .all(|(m, p)| p.len() == (SIDE >> m).pow(2)),
            "invalid BC mip chain"
        );
    }
    let mut index = Vec::with_capacity(HEADER);
    index.extend_from_slice(MAGIC);
    index.extend_from_slice(&key);
    for v in [
        set.mean_rgb[0],
        set.mean_rgb[1],
        set.mean_rgb[2],
        set.mean_rough,
        set.mean_ao,
        set.mean_height,
        set.size_m[0],
        set.size_m[1],
    ] {
        index.extend_from_slice(&v.to_le_bytes());
    }
    file.set_len(0)?;
    file.seek(SeekFrom::Start(HEADER as u64))?;
    for mip in 0..LEVELS {
        let grid = ((SIDE >> mip) / TILE).max(1);
        for y in 0..grid {
            for x in 0..grid {
                let page = tile(set, mip, x, y);
                index.extend_from_slice(&Sha256::digest(&page));
                file.write_all(&page)?;
            }
        }
    }
    ensure!(index.len() == INDEX, "invalid page directory");
    let digest: Key = Sha256::digest(&index).into();
    index.extend_from_slice(&digest);
    file.rewind()?;
    file.write_all(&index)?;
    Ok(digest)
}

pub struct Pack {
    pub key: Key,
    pub means: [f32; 8],
    pub tail: Vec<Vec<u8>>,
    pub cached: bool,
    pub ms: f64,
    data: Option<(PathBuf, Vec<u8>)>,
}

impl Pack {
    pub fn open_verified(path: &Path, key: Key, manifest_index: Key) -> Result<Self> {
        Self::open(path, key, Some(manifest_index))
    }

    fn open(path: &Path, key: Key, pin: Option<Key>) -> Result<Self> {
        let mut file = File::open(path)?;
        ensure!(
            file.metadata()?.len() == (HEADER + PAGE_BYTES * PAGES) as u64,
            "wrong pack size"
        );
        let mut index = vec![0; HEADER];
        file.read_exact(&mut index)?;
        let digest: Key = Sha256::digest(&index[..INDEX]).into();
        ensure!(
            &index[..8] == MAGIC
                && index[8..40] == key
                && index[INDEX..] == digest
                && pin.is_none_or(|p| p == digest),
            "wrong pack identity"
        );
        let means = std::array::from_fn(|i| {
            f32::from_le_bytes(index[40 + i * 4..44 + i * 4].try_into().unwrap())
        });
        ensure!(
            means.iter().all(|v| v.is_finite()) && means[6] > 0. && means[7] > 0.,
            "invalid material metadata"
        );
        let mut pack = Self {
            key,
            means,
            tail: vec![],
            cached: true,
            ms: 0.,
            data: Some((path.to_owned(), index)),
        };
        for page in FINE..PAGES {
            pack.tail.push(pack.read(page)?);
        }
        Ok(pack)
    }

    pub fn pageable(&self) -> bool {
        self.data.is_some()
    }

    pub fn read(&self, id: usize) -> Result<Vec<u8>> {
        ensure!(id < PAGES, "invalid page");
        let (path, index) = self.data.as_ref().context("coarse only")?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start((HEADER + id * PAGE_BYTES) as u64))?;
        let mut page = vec![0; PAGE_BYTES];
        f.read_exact(&mut page)?;
        let start = 72 + id * 32;
        ensure!(
            Sha256::digest(&page)[..] == index[start..start + 32],
            "bad texture page {id}"
        );
        Ok(page)
    }
}

/// The ordinary CC0 availability gate still applies. A read-only or full
/// cache keeps the complete coarse chain without holding a full set in RAM.
pub fn load_scan(root: &Path, def: &SetDef, cache: Option<&Path>, rebuild: bool) -> Result<Pack> {
    let start = Instant::now();
    ensure!(
        cc0::material_res() as usize == SIDE && def.kind == SetKind::Material,
        "unsupported scan"
    );
    let asset = cc0::Cc0Manifest::get()
        .asset(def.id)
        .context("missing scan")?;
    for f in asset.files.iter().filter(|f| f.role != "archive") {
        ensure!(
            fs::metadata(root.join(&f.path))?.len() == f.bytes,
            "incomplete source {}",
            f.path
        );
    }
    let key = scan_key(def)?;
    let dir = cache
        .map(|p| p.join("cc0/vt"))
        .unwrap_or_else(|| std::env::temp_dir().join("eo-cc0/vt"));
    let name: String = key.iter().map(|b| format!("{b:02x}")).collect();
    let path = dir.join(format!("{name}.eovt"));
    if cache.is_some()
        && !rebuild
        && let Ok(mut pack) = Pack::open(&path, key, None)
    {
        pack.ms = start.elapsed().as_secs_f64() * 1e3;
        return Ok(pack);
    }
    let set = cc0::load_cached(root, def, cache)?;
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let write = || -> Result<Pack> {
        fs::create_dir_all(&dir)?;
        let digest = cook(&mut File::create(&tmp)?, key, &set)?;
        fs::rename(&tmp, &path)?;
        Pack::open_verified(&path, key, digest)
    };
    let mut pack = write().unwrap_or_else(|err| {
        let _ = fs::remove_file(&tmp);
        eprintln!("vt: {} using pinned levels only: {err}", def.id);
        Pack {
            key,
            means: [
                set.mean_rgb[0],
                set.mean_rgb[1],
                set.mean_rgb[2],
                set.mean_rough,
                set.mean_ao,
                set.mean_height,
                set.size_m[0],
                set.size_m[1],
            ],
            tail: (TAIL..LEVELS).map(|m| tile(&set, m, 0, 0)).collect(),
            cached: false,
            ms: 0.,
            data: None,
        }
    });
    pack.cached = false;
    pack.ms = start.elapsed().as_secs_f64() * 1e3;
    Ok(pack)
}

#[cfg(test)]
mod tests;
