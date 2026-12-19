use super::{CellId, Ecef, GeoPos, LocalFrame, terrain::Terrain};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// A tile consists of a closed, regular height grid. Use the same layout
/// for collision queries and scene uploads. Shared edges are sampled twice
/// at identical geodetic points, independent of request order.
pub const INTERVALS: usize = 16;
const SIDE: usize = INTERVALS + 1;
const COUNT: usize = SIDE * SIDE;
pub(super) const BYTES: usize = 32 + COUNT * (8 * 3 + 4) + 32;
const SLOTS: u64 = 8192;
const STRIDE: u64 = BYTES.next_power_of_two() as u64;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Bounds {
    pub fn from_points(points: impl IntoIterator<Item = [f64; 3]>) -> Option<Self> {
        let mut iter = points.into_iter();
        let min = iter.next()?;
        let mut out = Self { min, max: min };
        for point in iter {
            for (i, v) in point.into_iter().enumerate() {
                out.min[i] = out.min[i].min(v);
                out.max[i] = out.max[i].max(v);
            }
        }
        Some(out)
    }
}

#[derive(Clone, Copy)]
struct Sample {
    local: [f64; 3],
    msl: f32,
}

pub struct Tile {
    pub id: CellId,
    pub frame: LocalFrame,
    pub revision: [u8; 32],
    pub bounds: Bounds,
    samples: Box<[Sample]>,
}

impl Tile {
    pub fn height_msl(&self, x: usize, y: usize) -> f32 {
        self.samples[y * SIDE + x].msl
    }
    pub fn point(&self, x: usize, y: usize) -> Ecef {
        self.frame.world(self.samples[y * SIDE + x].local)
    }
}

/// Consumer-owned snapshots survive eviction, e.g. through the retirement
/// of a ray query. A change of coarser neighbours also changes the edge
/// geometry. Rebuild only these edges in the consuming mesh.
#[derive(Clone)]
pub struct Patch {
    pub tile: Arc<Tile>,
    pub coarse_edges: [bool; 4],
}

impl Patch {
    /// Odd boundary samples on a fine side lie on the corresponding coarse
    /// chord. Interpolate in 3D, not in latitude/longitude or height.
    pub fn point(&self, x: usize, y: usize) -> Ecef {
        assert!(x <= INTERVALS && y <= INTERVALS);
        let [left, right, bottom, top] = self.coarse_edges;
        let pair = if y % 2 == 1 && (x == 0 && left || x == INTERVALS && right) {
            Some(((x, y - 1), (x, y + 1)))
        } else if x % 2 == 1 && (y == 0 && bottom || y == INTERVALS && top) {
            Some(((x - 1, y), (x + 1, y)))
        } else {
            None
        };
        if let Some(((a, b), (c, d))) = pair {
            let p = self.tile.point(a, b);
            let q = self.tile.point(c, d);
            Ecef([0, 1, 2].map(|i| (p.0[i] + q.0[i]) * 0.5))
        } else {
            self.tile.point(x, y)
        }
    }

    pub fn local_vertex(&self, x: usize, y: usize, view: LocalFrame) -> [f32; 3] {
        view.local(self.point(x, y)).map(|v| v as f32)
    }
}

fn key(terrain: &Terrain, id: CellId) -> [u8; 32] {
    static COOK: OnceLock<[u8; 32]> = OnceLock::new();
    let cook = COOK.get_or_init(|| {
        let mut h = Sha256::new();
        for source in [
            include_str!("cell.rs"),
            include_str!("terrain.rs"),
            include_str!("mod.rs"),
            include_str!("tile.rs"),
            include_str!("relief.rs"),
            include_str!("../geo.rs"),
            include_str!("../lib.rs"),
        ] {
            h.update(source.as_bytes());
        }
        h.finalize().into()
    });
    let mut hash = Sha256::new();
    hash.update(cook);
    hash.update(id.raw().to_le_bytes());
    hash.update(terrain.revision(id));
    hash.finalize().into()
}

fn cook(terrain: &Terrain, id: CellId, frame: LocalFrame) -> Result<Vec<Sample>> {
    let mut samples = Vec::with_capacity(COUNT);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let p = id.point([x, y].map(|i| i as f64 / INTERVALS as f64));
            let msl = terrain.sample_msl(p) as f32;
            let geo = GeoPos::new(
                p.lat(),
                p.lon(),
                if terrain.sea_surface {
                    msl.max(0.)
                } else {
                    msl
                } as f64
                    + terrain.geoid_m(),
            )
            .ok_or_else(|| anyhow::anyhow!("non-finite terrain for {id:?}"))?;
            samples.push(Sample {
                local: frame.local(geo.ecef()),
                msl,
            });
        }
    }
    Ok(samples)
}

fn encode(key: [u8; 32], samples: &[Sample]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(BYTES);
    bytes.extend(key);
    for sample in samples {
        for v in sample.local {
            bytes.extend(v.to_le_bytes());
        }
        bytes.extend(sample.msl.to_le_bytes());
    }
    bytes.extend(Sha256::digest(&bytes));
    bytes
}

fn read(f: &mut File, offset: u64, key: [u8; 32]) -> Result<Option<Vec<Sample>>> {
    let mut bytes = [0u8; BYTES];
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(&mut bytes)?;
    let (data, checksum) = bytes.split_at(BYTES - 32);
    ensure!(
        &Sha256::digest(data)[..] == checksum,
        "tile cache miss or damage"
    );
    if data[..32] != key {
        return Ok(None);
    }
    let mut samples = Vec::with_capacity(COUNT);
    for chunk in data[32..].chunks_exact(28) {
        let local = [0, 8, 16].map(|i| f64::from_le_bytes(chunk[i..i + 8].try_into().unwrap()));
        let msl = f32::from_le_bytes(chunk[24..].try_into()?);
        ensure!(
            local.iter().all(|v| v.is_finite()) && msl.is_finite(),
            "non-finite terrain"
        );
        samples.push(Sample { local, msl });
    }
    Ok(Some(samples))
}

/// Fixed disk slots with up to four probes per request. Collisions evict a single entry.
/// No directory walk, index replay or growth with kilometres travelled.
/// Writes are best effort. A missing, stale or torn slot is a cold miss.
pub struct TileStore {
    terrain: Arc<Terrain>,
    file: Option<File>,
    pub hits: usize,
    pub cooks: usize,
    pub write_errors: usize,
}

impl TileStore {
    pub const DISK_LIMIT: u64 = SLOTS * STRIDE;
    pub const TILE_BYTES: usize =
        std::mem::size_of::<Tile>() + COUNT * std::mem::size_of::<Sample>();

    pub fn new(terrain: impl Into<Arc<Terrain>>, cache: Option<&Path>) -> Self {
        let terrain = terrain.into();
        let file = cache.and_then(|root| {
            let dir = root.join("planet-v1");
            std::fs::create_dir_all(&dir).ok()?;
            File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(dir.join("terrain.bin"))
                .ok()
        });
        let write_errors = usize::from(cache.is_some() && file.is_none());
        Self {
            terrain,
            file,
            hits: 0,
            cooks: 0,
            write_errors,
        }
    }

    pub fn geoid_m(&self) -> f64 {
        self.terrain.geoid_m()
    }

    pub fn load(&mut self, id: CellId) -> Result<Arc<Tile>> {
        let revision = key(&self.terrain, id);
        let frame = id.frame();
        let first = u64::from_le_bytes(revision[..8].try_into().unwrap());
        let mut victim = first % SLOTS * STRIDE;
        let mut cached = None;
        if let Some(file) = &mut self.file {
            for probe in 0..4 {
                let offset = first.wrapping_add(probe) % SLOTS * STRIDE;
                match read(file, offset, revision) {
                    Ok(Some(samples)) => {
                        cached = Some(samples);
                        break;
                    }
                    Ok(None) => continue,
                    Err(_) => {
                        victim = offset;
                        break;
                    }
                }
            }
        }
        let samples = if let Some(samples) = cached {
            self.hits += 1;
            samples
        } else {
            let samples = cook(&self.terrain, id, frame)?;
            self.cooks += 1;
            // A concurrent reader can reject a partial slot by checksum.
            if let Some(file) = &mut self.file {
                if file
                    .seek(SeekFrom::Start(victim))
                    .and_then(|_| file.write_all(&encode(revision, &samples)))
                    .is_err()
                {
                    self.write_errors += 1;
                }
            }
            samples
        };
        let bounds = Bounds::from_points(samples.iter().map(|s| s.local)).unwrap();
        Ok(Arc::new(Tile {
            id,
            frame,
            revision,
            bounds,
            samples: samples.into_boxed_slice(),
        }))
    }
}
