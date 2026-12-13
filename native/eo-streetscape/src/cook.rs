//! S0/M9 Planetary Cook: deterministic tile-local `f64` halo cooking and compact
//! versioned binary tile serialization (`EOST` v1).
//!
//! Each 128 m tile `(tx, tz)` is extracted with a configurable halo (`128..384 m`)
//! in tile-local `f64` coordinates (`origin = [tx * tile_m, tz * tile_m]`), solved
//! deterministically through S1–S9 without region-specific branches, clipped strictly
//! to tile `(0, 0)` at Near/Far/Coarse LODs, and serialized into a checksum-verified
//! zlib-compressed binary blob (`EOST` v1).

use crate::contract::StreetContract;
use crate::geom2d::P2;
use crate::heights::ElevationSampler;
use crate::ingest::{
    SourceBarrier, SourceBusStop, SourceDriveway, SourceLot, SourceNetwork, SourceTree, SourceWay,
};
use crate::mesh::{StreetscapeLod, StreetscapeTileMesh, TILE_M};
use crate::report::CoverageSummary;
use crate::structures_handoff::StructuresHandoff;
use crate::validate::validate_world;
use crate::{StreetscapeWorld, SurfaceKind, VertexSemantics};
use anyhow::{Context, Result, bail};
use eo_data::standards::Rulebook;
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::Path;

/// Binary magic header for cooked streetscape tiles (`Earth Online Street Tile`).
pub const TILE_BIN_MAGIC: [u8; 4] = *b"EOST";
/// Current binary wire format version.
pub const TILE_BIN_VERSION: u32 = 1;
/// Compression flag bit (zlib-compressed payload).
const FLAG_ZLIB: u32 = 1 << 0;

/// Configuration for deterministic tile-local halo cooking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CookConfig {
    /// Tile edge length in metres (default `128.0`).
    pub tile_m: f64,
    /// Neighbor halo distance in metres (`128.0..=384.0`, default `192.0`) so multi-node
    /// clusters, tapers, and junctions straddling a tile border solve identically on both sides.
    pub halo_m: f64,
    pub build_far_lod: bool,
    pub build_coarse_lod: bool,
    /// Match the dimensions and paving used by the interactive builder.
    pub surveyed_frontages: bool,
    pub real_paving: bool,
}

impl Default for CookConfig {
    fn default() -> Self {
        Self {
            tile_m: TILE_M,
            halo_m: 192.0,
            build_far_lod: true,
            build_coarse_lod: true,
            surveyed_frontages: false,
            real_paving: false,
        }
    }
}

/// One self-contained, streaming-ready cooked 128 m tile in tile-local coordinates
/// (`[0..tile_m] x [0..tile_m]` relative to `origin_xz`).
#[derive(Clone, Debug)]
pub struct CookedTile {
    pub key: (i32, i32),
    pub tile_m: f64,
    pub halo_m: f64,
    pub origin_xz: [f64; 2],
    pub rulebook_id: String,
    pub near: StreetscapeTileMesh,
    pub far: Option<StreetscapeTileMesh>,
    pub coarse: Option<StreetscapeTileMesh>,
    pub contract: StreetContract,
    pub handoff: StructuresHandoff,
    pub coverage: CoverageSummary,
    pub validation_errors: usize,
}

#[derive(Serialize, Deserialize)]
struct CookedTileMetadata {
    contract: StreetContract,
    handoff: StructuresHandoff,
    coverage: CoverageSummary,
    validation_errors: u32,
}

struct ShiftedElevation<'a> {
    inner: &'a dyn ElevationSampler,
    origin_xz: [f64; 2],
}

impl<'a> ElevationSampler for ShiftedElevation<'a> {
    fn sample_ground(&self, x: f64, z: f64) -> f64 {
        self.inner.sample_ground(x + self.origin_xz[0], z + self.origin_xz[1])
    }
}

fn poly_hits_aabb(pts: &[P2], min_x: f64, max_x: f64, min_z: f64, max_z: f64) -> bool {
    if pts.is_empty() {
        return false;
    }
    let (mut ax0, mut ax1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut az0, mut az1) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in pts {
        ax0 = ax0.min(p[0]);
        ax1 = ax1.max(p[0]);
        az0 = az0.min(p[1]);
        az1 = az1.max(p[1]);
    }
    ax1 >= min_x && ax0 <= max_x && az1 >= min_z && az0 <= max_z
}

fn pt_in_aabb(p: P2, min_x: f64, max_x: f64, min_z: f64, max_z: f64) -> bool {
    p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z
}

fn shift_p2(p: P2, origin: [f64; 2]) -> P2 {
    [p[0] - origin[0], p[1] - origin[1]]
}

fn shift_pts(pts: &[P2], origin: [f64; 2]) -> Vec<P2> {
    pts.iter().map(|&p| shift_p2(p, origin)).collect()
}

/// Extract a deterministic, tile-local `f64` sub-network for tile `key` plus `cfg.halo_m`.
/// All inputs are sorted deterministically by stable key so output is invariant to source ordering.
pub fn extract_tile_halo_network(
    source: &SourceNetwork,
    key: (i32, i32),
    cfg: &CookConfig,
) -> (SourceNetwork, [f64; 2]) {
    let origin = [key.0 as f64 * cfg.tile_m, key.1 as f64 * cfg.tile_m];
    let min_x = origin[0] - cfg.halo_m;
    let max_x = origin[0] + cfg.tile_m + cfg.halo_m;
    let min_z = origin[1] - cfg.halo_m;
    let max_z = origin[1] + cfg.tile_m + cfg.halo_m;

    let mut frame = source.frame;
    let (lat, lon) = source.frame.unproject(origin);
    frame.center_lat = lat;
    frame.center_lon = lon;

    let mut ways: Vec<SourceWay> = source
        .ways
        .iter()
        .filter(|w| poly_hits_aabb(&w.points, min_x, max_x, min_z, max_z))
        .map(|w| {
            let mut c = w.clone();
            c.points = shift_pts(&w.points, origin);
            c
        })
        .collect();
    ways.sort_by(|a, b| a.id.cmp(&b.id));

    let mut lots: Vec<SourceLot> = source
        .lots
        .iter()
        .filter(|l| poly_hits_aabb(&l.polygon, min_x, max_x, min_z, max_z))
        .map(|l| SourceLot {
            id: l.id.clone(),
            polygon: shift_pts(&l.polygon, origin),
            stall_angle: l.stall_angle,
            entry_point: shift_p2(l.entry_point, origin),
            aisles: l.aisles.iter().map(|a| shift_pts(a, origin)).collect(),
        })
        .collect();
    lots.sort_by(|a, b| a.id.cmp(&b.id));

    let mut driveways: Vec<SourceDriveway> = source
        .driveways
        .iter()
        .filter(|d| {
            pt_in_aabb(d.curb_point, min_x, max_x, min_z, max_z)
                || pt_in_aabb(d.inner_point, min_x, max_x, min_z, max_z)
        })
        .map(|d| SourceDriveway {
            id: d.id.clone(),
            curb_point: shift_p2(d.curb_point, origin),
            inner_point: shift_p2(d.inner_point, origin),
            width_m: d.width_m,
        })
        .collect();
    driveways.sort_by(|a, b| a.id.cmp(&b.id));

    let mut buildings: Vec<Vec<P2>> = source
        .buildings
        .iter()
        .filter(|b| poly_hits_aabb(b, min_x, max_x, min_z, max_z))
        .map(|b| shift_pts(b, origin))
        .collect();
    buildings.sort_by(|a, b| {
        let ka = a.first().copied().unwrap_or([0.0, 0.0]);
        let kb = b.first().copied().unwrap_or([0.0, 0.0]);
        ka[0].total_cmp(&kb[0]).then_with(|| ka[1].total_cmp(&kb[1]))
    });

    let mut barriers: Vec<SourceBarrier> = source
        .barriers
        .iter()
        .filter(|b| poly_hits_aabb(&b.points, min_x, max_x, min_z, max_z))
        .map(|b| SourceBarrier {
            id: b.id.clone(),
            kind: b.kind,
            points: shift_pts(&b.points, origin),
            height_m: b.height_m,
        })
        .collect();
    barriers.sort_by(|a, b| a.id.cmp(&b.id));

    let mut trees: Vec<SourceTree> = source
        .trees
        .iter()
        .filter(|t| pt_in_aabb(t.pos, min_x, max_x, min_z, max_z))
        .map(|t| SourceTree {
            id: t.id.clone(),
            pos: shift_p2(t.pos, origin),
            provenance: t.provenance,
        })
        .collect();
    trees.sort_by(|a, b| a.id.cmp(&b.id));

    let sort_p2 = |v: &mut Vec<P2>| {
        v.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    };
    let mut hydrants: Vec<P2> = source
        .hydrants
        .iter()
        .copied()
        .filter(|&p| pt_in_aabb(p, min_x, max_x, min_z, max_z))
        .map(|p| shift_p2(p, origin))
        .collect();
    sort_p2(&mut hydrants);

    let mut signals: Vec<P2> = source
        .signals
        .iter()
        .copied()
        .filter(|&p| pt_in_aabb(p, min_x, max_x, min_z, max_z))
        .map(|p| shift_p2(p, origin))
        .collect();
    sort_p2(&mut signals);

    let mut crossings: Vec<P2> = source
        .crossings
        .iter()
        .copied()
        .filter(|&p| pt_in_aabb(p, min_x, max_x, min_z, max_z))
        .map(|p| shift_p2(p, origin))
        .collect();
    sort_p2(&mut crossings);

    let mut bus_stops: Vec<SourceBusStop> = source
        .bus_stops
        .iter()
        .filter(|s| pt_in_aabb(s.pos, min_x, max_x, min_z, max_z))
        .map(|s| SourceBusStop {
            id: s.id.clone(),
            pos: shift_p2(s.pos, origin),
            length_m: s.length_m,
        })
        .collect();
    bus_stops.sort_by(|a, b| a.id.cmp(&b.id));

    let overrides = source.overrides.clone();

    let local = SourceNetwork {
        name: format!("{}:tile_{}_{}", source.name, key.0, key.1),
        rulebook_id: source.rulebook_id.clone(),
        frame,
        ways,
        lots,
        driveways,
        buildings,
        barriers,
        trees,
        hydrants,
        signals,
        crossings,
        bus_stops,
        overrides,
    };
    (local, origin)
}

/// Cook one 128 m tile using the bundled rulebook matching `source.rulebook_id`.
pub fn cook_tile(
    source: &SourceNetwork,
    key: (i32, i32),
    terrain: &dyn ElevationSampler,
    cfg: &CookConfig,
) -> Result<CookedTile> {
    let rb = Rulebook::bundled(&source.rulebook_id)?;
    cook_tile_with_rulebook(source, &rb, key, terrain, cfg)
}

/// Cook one 128 m tile deterministically in tile-local `f64` coordinates with an explicit `Rulebook`.
pub fn cook_tile_with_rulebook(
    source: &SourceNetwork,
    rb: &Rulebook,
    key: (i32, i32),
    terrain: &dyn ElevationSampler,
    cfg: &CookConfig,
) -> Result<CookedTile> {
    if !(cfg.tile_m > 0.0 && cfg.halo_m >= 0.0) {
        bail!("invalid CookConfig: tile_m={} halo_m={}", cfg.tile_m, cfg.halo_m);
    }
    let (local_net, origin_xz) = extract_tile_halo_network(source, key, cfg);
    let shifted_terrain = ShiftedElevation { inner: terrain, origin_xz };
    let world = StreetscapeWorld::build_with_build_options(
        &local_net, rb, &shifted_terrain,
        crate::StreetscapeBuildOptions {
            surveyed_frontages: cfg.surveyed_frontages,
            real_paving: cfg.real_paving,
            ..Default::default()
        },
    )?;
    let val = validate_world(&world);

    let mut near = world
        .meshes
        .tiles
        .get(&(0, 0))
        .cloned()
        .unwrap_or_else(|| StreetscapeTileMesh { key, ..Default::default() });
    near.key = key;

    let far = if cfg.build_far_lod {
        let mut m = world
            .build_lod_meshes(&shifted_terrain, StreetscapeLod::Far)
            .tiles
            .remove(&(0, 0))
            .unwrap_or_else(|| StreetscapeTileMesh { key, ..Default::default() });
        m.key = key;
        Some(m)
    } else {
        None
    };

    let coarse = if cfg.build_coarse_lod {
        let mut m = world
            .build_lod_meshes(&shifted_terrain, StreetscapeLod::Coarse)
            .tiles
            .remove(&(0, 0))
            .unwrap_or_else(|| StreetscapeTileMesh { key, ..Default::default() });
        m.key = key;
        Some(m)
    } else {
        None
    };

    Ok(CookedTile {
        key,
        tile_m: cfg.tile_m,
        halo_m: cfg.halo_m,
        origin_xz,
        rulebook_id: rb.id().to_string(),
        near,
        far,
        coarse,
        contract: world.contract,
        handoff: world.handoff,
        coverage: world.coverage,
        validation_errors: val.total_errors(),
    })
}

/// Discover every tile `(tx, tz)` covered by `source` and cook them in deterministic order.
pub fn cook_region_tiles(
    source: &SourceNetwork,
    rb: &Rulebook,
    terrain: &dyn ElevationSampler,
    cfg: &CookConfig,
) -> Result<Vec<CookedTile>> {
    let mut keys: BTreeSet<(i32, i32)> = BTreeSet::new();
    for w in &source.ways {
        for p in &w.points {
            let tx = (p[0] / cfg.tile_m).floor() as i32;
            let tz = (p[1] / cfg.tile_m).floor() as i32;
            keys.insert((tx, tz));
        }
    }
    let mut out = Vec::with_capacity(keys.len());
    for key in keys {
        out.push(cook_tile_with_rulebook(source, rb, key, terrain, cfg)?);
    }
    Ok(out)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn surface_kind_from_u8(v: u8) -> Result<SurfaceKind> {
    Ok(match v {
        0 => SurfaceKind::Asphalt,
        1 => SurfaceKind::Gutter,
        2 => SurfaceKind::JunctionPad,
        3 => SurfaceKind::CurbFace,
        4 => SurfaceKind::CurbTop,
        5 => SurfaceKind::Sidewalk,
        6 => SurfaceKind::CurbRamp,
        7 => SurfaceKind::Marking,
        8 => SurfaceKind::Verge,
        9 => SurfaceKind::Grass,
        10 => SurfaceKind::DrivewayApron,
        11 => SurfaceKind::ParkingLot,
        12 => SurfaceKind::RetainingWall,
        13 => SurfaceKind::Plaza,
        14 => SurfaceKind::BikeLane,
        15 => SurfaceKind::Median,
        16 => SurfaceKind::Handrail,
        other => bail!("invalid SurfaceKind discriminant {other}"),
    })
}

fn write_mesh(buf: &mut Vec<u8>, mesh: Option<&StreetscapeTileMesh>) {
    let Some(m) = mesh else {
        buf.push(0);
        return;
    };
    buf.push(1);
    buf.extend_from_slice(&m.key.0.to_le_bytes());
    buf.extend_from_slice(&m.key.1.to_le_bytes());
    buf.extend_from_slice(&(m.positions.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(m.indices.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(m.surface_kinds.len() as u32).to_le_bytes());
    for p in &m.positions {
        for c in p {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    for n in &m.normals {
        for c in n {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    for &col in &m.colors {
        buf.extend_from_slice(&col.to_le_bytes());
    }
    for s in &m.semantics {
        buf.extend_from_slice(bytemuck::bytes_of(s));
    }
    for &idx in &m.indices {
        buf.extend_from_slice(&idx.to_le_bytes());
    }
    for &k in &m.surface_kinds {
        buf.push(k as u8);
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!("unexpected EOF reading cooked tile binary at offset {}", self.pos);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

fn read_mesh(cur: &mut Cursor<'_>) -> Result<Option<StreetscapeTileMesh>> {
    let present = cur.u8()?;
    if present == 0 {
        return Ok(None);
    }
    let kx = cur.i32()?;
    let kz = cur.i32()?;
    let v_len = cur.u32()? as usize;
    let i_len = cur.u32()? as usize;
    let k_len = cur.u32()? as usize;
    let mut positions = Vec::with_capacity(v_len);
    for _ in 0..v_len {
        positions.push([cur.f32()?, cur.f32()?, cur.f32()?]);
    }
    let mut normals = Vec::with_capacity(v_len);
    for _ in 0..v_len {
        normals.push([cur.f32()?, cur.f32()?, cur.f32()?]);
    }
    let mut colors = Vec::with_capacity(v_len);
    for _ in 0..v_len {
        colors.push(cur.u32()?);
    }
    let mut semantics = Vec::with_capacity(v_len);
    for _ in 0..v_len {
        let raw = cur.take(std::mem::size_of::<VertexSemantics>())?;
        let s: VertexSemantics = bytemuck::pod_read_unaligned(raw);
        semantics.push(s);
    }
    let mut indices = Vec::with_capacity(i_len);
    for _ in 0..i_len {
        indices.push(cur.u32()?);
    }
    let mut surface_kinds = Vec::with_capacity(k_len);
    for _ in 0..k_len {
        surface_kinds.push(surface_kind_from_u8(cur.u8()?)?);
    }
    Ok(Some(StreetscapeTileMesh {
        key: (kx, kz),
        positions,
        normals,
        colors,
        indices,
        surface_kinds,
        semantics,
    }))
}

/// Encode a `CookedTile` into a deterministic, checksum-verified `EOST` v1 binary stream.
pub fn encode_tile_bin(tile: &CookedTile) -> Result<Vec<u8>> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&tile.key.0.to_le_bytes());
    raw.extend_from_slice(&tile.key.1.to_le_bytes());
    raw.extend_from_slice(&tile.tile_m.to_le_bytes());
    raw.extend_from_slice(&tile.halo_m.to_le_bytes());
    raw.extend_from_slice(&tile.origin_xz[0].to_le_bytes());
    raw.extend_from_slice(&tile.origin_xz[1].to_le_bytes());
    let rb_bytes = tile.rulebook_id.as_bytes();
    raw.extend_from_slice(&(rb_bytes.len() as u32).to_le_bytes());
    raw.extend_from_slice(rb_bytes);

    write_mesh(&mut raw, Some(&tile.near));
    write_mesh(&mut raw, tile.far.as_ref());
    write_mesh(&mut raw, tile.coarse.as_ref());

    let meta = CookedTileMetadata {
        contract: tile.contract.clone(),
        handoff: tile.handoff.clone(),
        coverage: tile.coverage.clone(),
        validation_errors: tile.validation_errors as u32,
    };
    let meta_json = serde_json::to_vec(&meta)?;
    raw.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
    raw.extend_from_slice(&meta_json);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw)?;
    let compressed = enc.finish()?;
    let checksum = fnv1a_64(&compressed);

    let mut out = Vec::with_capacity(20 + compressed.len());
    out.extend_from_slice(&TILE_BIN_MAGIC);
    out.extend_from_slice(&TILE_BIN_VERSION.to_le_bytes());
    out.extend_from_slice(&FLAG_ZLIB.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// Decode and checksum-verify an `EOST` v1 binary tile stream.
pub fn decode_tile_bin(bytes: &[u8]) -> Result<CookedTile> {
    if bytes.len() < 20 {
        bail!("cooked tile binary too short ({} bytes)", bytes.len());
    }
    let mut hdr = Cursor { data: bytes, pos: 0 };
    let magic = hdr.take(4)?;
    if magic != TILE_BIN_MAGIC {
        bail!("invalid cooked tile magic {:?}", magic);
    }
    let version = hdr.u32()?;
    if version != TILE_BIN_VERSION {
        bail!("unsupported cooked tile version {version} (expected {TILE_BIN_VERSION})");
    }
    let flags = hdr.u32()?;
    let expected_checksum = hdr.u64()?;
    let payload = &bytes[hdr.pos..];
    let actual_checksum = fnv1a_64(payload);
    if actual_checksum != expected_checksum {
        bail!(
            "cooked tile checksum mismatch (expected {expected_checksum:#018x}, got {actual_checksum:#018x})"
        );
    }

    let raw = if (flags & FLAG_ZLIB) != 0 {
        let mut dec = ZlibDecoder::new(payload);
        let mut buf = Vec::new();
        dec.read_to_end(&mut buf)?;
        buf
    } else {
        payload.to_vec()
    };

    let mut cur = Cursor { data: &raw, pos: 0 };
    let key = (cur.i32()?, cur.i32()?);
    let tile_m = cur.f64()?;
    let halo_m = cur.f64()?;
    let origin_xz = [cur.f64()?, cur.f64()?];
    let rb_len = cur.u32()? as usize;
    let rulebook_id = std::str::from_utf8(cur.take(rb_len)?)?.to_string();

    let near = read_mesh(&mut cur)?.ok_or_else(|| anyhow::anyhow!("cooked tile missing Near LOD mesh"))?;
    let far = read_mesh(&mut cur)?;
    let coarse = read_mesh(&mut cur)?;

    let meta_len = cur.u32()? as usize;
    let meta: CookedTileMetadata = serde_json::from_slice(cur.take(meta_len)?)?;

    Ok(CookedTile {
        key,
        tile_m,
        halo_m,
        origin_xz,
        rulebook_id,
        near,
        far,
        coarse,
        contract: meta.contract,
        handoff: meta.handoff,
        coverage: meta.coverage,
        validation_errors: meta.validation_errors as usize,
    })
}

/// Write a `CookedTile` to disk as an `EOST` v1 binary file, returning bytes written.
pub fn write_tile_bin(path: &Path, tile: &CookedTile) -> Result<usize> {
    let bytes = encode_tile_bin(tile)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, &bytes).with_context(|| format!("writing cooked tile {}", path.display()))?;
    Ok(bytes.len())
}

/// Read and verify a `CookedTile` from an `EOST` v1 binary file on disk.
pub fn read_tile_bin(path: &Path) -> Result<CookedTile> {
    let bytes = std::fs::read(path).with_context(|| format!("reading cooked tile {}", path.display()))?;
    decode_tile_bin(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heights::FlatElevation;
    use crate::ingest::GlobalFrame;
    use eo_data::standards::{CenterLineColor, CrosswalkStyle, DrivingSide};

    fn cross_network(name: &str, rulebook_id: &str, cx: f64, cz: f64) -> SourceNetwork {
        let mut net = SourceNetwork::empty(name, rulebook_id, GlobalFrame::at_lat_lon(37.78, -122.42, 1.0));
        let mut w_ew = SourceWay::simple(
            "way-ew",
            "Main Ave",
            "secondary",
            vec![[cx - 80.0, cz], [cx, cz], [cx + 80.0, cz]],
        );
        w_ew.lanes = Some(2);
        w_ew.bike_right = true;
        let mut w_ns = SourceWay::simple(
            "way-ns",
            "Cross St",
            "residential",
            vec![[cx, cz - 80.0], [cx, cz], [cx, cz + 80.0]],
        );
        w_ns.lanes = Some(2);
        net.ways.push(w_ew);
        net.ways.push(w_ns);
        net.signals.push([cx, cz]);
        net
    }

    #[test]
    fn surveyed_frontages_survive_tile_cooking_and_binary_round_trip() {
        use crate::paving_material::unpack_material_id;
        for id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam", "un-vienna-baseline"] {
            let mut net = cross_network("frontage", id, 64.0, 64.0);
            let rb = Rulebook::bundled(id).unwrap();
            net.ways[0].sidewalk_left_m = Some(rb.sidewalk_width_commercial().unwrap());
            net.ways[0].sidewalk_right_m = Some(rb.sidewalk_width_residential().unwrap());
            let cfg = CookConfig { surveyed_frontages: true, real_paving: true, ..Default::default() };
            let tile = cook_tile(&net, (0, 0), &FlatElevation(0.0), &cfg).unwrap();
            let bytes = encode_tile_bin(&tile).unwrap();
            let decoded = decode_tile_bin(&bytes).unwrap();
            assert_eq!(tile.validation_errors, 0, "{id}");
            assert_eq!(decoded.near.positions, tile.near.positions);
            assert_eq!(decoded.near.semantics, tile.near.semantics);
            assert!(decoded.near.semantics.iter().any(|s| {
                s.surface_kind == SurfaceKind::Sidewalk as u8 && unpack_material_id(s.material_id).is_some()
            }), "{id}");
            let other = CookConfig { surveyed_frontages: false, ..cfg };
            let legacy = cook_tile(&net, (0, 0), &FlatElevation(0.0), &other).unwrap();
            assert_ne!(tile.near.positions, legacy.near.positions, "{id}");
        }
    }

    #[test]
    fn cook_tile_is_byte_exact_deterministic_and_round_trips_binary() {
        let net_a = cross_network("det-test", "us-ca-sf", 64.0, 64.0);
        let mut net_b = net_a.clone();
        net_b.ways.reverse();

        let cfg = CookConfig::default();
        let tile_a = cook_tile(&net_a, (0, 0), &FlatElevation(10.0), &cfg).unwrap();
        let tile_b = cook_tile(&net_b, (0, 0), &FlatElevation(10.0), &cfg).unwrap();

        assert_eq!(tile_a.validation_errors, 0);
        assert!(tile_a.near.triangles() > 50);
        assert!(tile_a.far.as_ref().unwrap().triangles() > 0);
        assert!(tile_a.coarse.as_ref().unwrap().triangles() > 0);
        assert!(
            tile_a.coarse.as_ref().unwrap().triangles() <= tile_a.near.triangles(),
            "Coarse LOD must not exceed Near LOD triangle count"
        );

        let bin_a = encode_tile_bin(&tile_a).unwrap();
        let bin_b = encode_tile_bin(&tile_b).unwrap();
        assert_eq!(bin_a, bin_b, "independent cooks with shuffled input must be byte-for-byte identical");

        let decoded = decode_tile_bin(&bin_a).unwrap();
        assert_eq!(decoded.key, tile_a.key);
        assert_eq!(decoded.origin_xz, tile_a.origin_xz);
        assert_eq!(decoded.rulebook_id, tile_a.rulebook_id);
        assert_eq!(decoded.near.positions, tile_a.near.positions);
        assert_eq!(decoded.near.normals, tile_a.near.normals);
        assert_eq!(decoded.near.colors, tile_a.near.colors);
        assert_eq!(decoded.near.indices, tile_a.near.indices);
        assert_eq!(decoded.near.surface_kinds, tile_a.near.surface_kinds);
        assert_eq!(decoded.near.semantics, tile_a.near.semantics);
        assert_eq!(decoded.contract.traffic_graph.lanes.len(), tile_a.contract.traffic_graph.lanes.len());
        assert_eq!(decoded.contract.signal_plans.len(), tile_a.contract.signal_plans.len());

        // Corrupted payload byte must fail checksum verification.
        let mut corrupted = bin_a.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        assert!(decode_tile_bin(&corrupted).is_err(), "corrupted tile binary must fail checksum");
    }

    #[test]
    fn cook_tile_local_f64_frame_holds_precision_at_planetary_offset() {
        // 12,800 km East, 6,400 km North — planetary scale coordinate stress test!
        let key = (100_000, -50_000);
        let cx = key.0 as f64 * TILE_M + 64.0;
        let cz = key.1 as f64 * TILE_M + 64.0;
        let net = cross_network("planetary-offset", "un-vienna-baseline", cx, cz);

        let cfg = CookConfig::default();
        let cooked = cook_tile(&net, key, &FlatElevation(42.5), &cfg).unwrap();
        assert_eq!(cooked.validation_errors, 0, "planetary-offset tile must validate with 0 errors");
        assert_eq!(cooked.origin_xz, [12_800_000.0, -6_400_000.0]);
        assert!(cooked.near.triangles() > 50);
        for p in &cooked.near.positions {
            assert!(
                p[0] >= -0.05 && p[0] <= (TILE_M as f32) + 0.05 && p[2] >= -0.05 && p[2] <= (TILE_M as f32) + 0.05,
                "tile-local position out of [0..128] range: {p:?}"
            );
            assert!((p[1] - 42.5).abs() < 2.0, "elevation drift at planetary offset: {p:?}");
        }
        let bin = encode_tile_bin(&cooked).unwrap();
        let back = decode_tile_bin(&bin).unwrap();
        assert_eq!(back.origin_xz, cooked.origin_xz);
        assert_eq!(back.near.positions, cooked.near.positions);
    }

    #[test]
    fn multi_region_worldwide_proof_sf_tokyo_amsterdam_and_synthetic_un_vienna_city() {
        let cfg = CookConfig::default();

        // 1. All 4 bundled worldwide rulebooks (RHT US, LHT Japan, RHT Netherlands, UN Vienna baseline).
        for (id, want_side, want_color, want_xw) in [
            ("us-ca-sf", DrivingSide::Right, CenterLineColor::Yellow, CrosswalkStyle::Continental),
            ("jp-tokyo", DrivingSide::Left, CenterLineColor::White, CrosswalkStyle::Zebra),
            ("nl-amsterdam", DrivingSide::Right, CenterLineColor::White, CrosswalkStyle::Zebra),
            ("un-vienna-baseline", DrivingSide::Right, CenterLineColor::White, CrosswalkStyle::Zebra),
        ] {
            let rb = Rulebook::bundled(id).unwrap();
            assert_eq!(rb.driving_side(), want_side, "{id}");
            assert_eq!(rb.center_line_color(), want_color, "{id}");
            assert_eq!(rb.crosswalk_style(), want_xw, "{id}");
            let net = cross_network(&format!("world-proof-{id}"), id, 64.0, 64.0);
            let cooked = cook_tile_with_rulebook(&net, &rb, (0, 0), &FlatElevation(0.0), &cfg).unwrap();
            assert_eq!(cooked.validation_errors, 0, "{id} produced validation errors");
            assert_eq!(cooked.contract.driving_side, want_side, "{id}");
            assert!(!cooked.contract.traffic_graph.lanes.is_empty(), "{id}");
            assert!(!cooked.contract.signal_plans.is_empty(), "{id}");
            assert!(cooked.near.triangles() > 50, "{id}");
            let bin = encode_tile_bin(&cooked).unwrap();
            let rt = decode_tile_bin(&bin).unwrap();
            assert_eq!(rt.near.indices.len(), cooked.near.indices.len(), "{id}");
        }

        // 2. Synthetic city overriding only 2 metrics and inheriting the other 77 from un-vienna-baseline!
        let synthetic_rb = Rulebook::from_override_bytes(
            "de-by-munich",
            br#"{
                "jurisdiction": {
                    "id": "de-by-munich", "name": "Munich (Synthetic Override)", "parent": "un-vienna-baseline",
                    "drivingSide": "Right", "emergencyCorridorRule": "CenterRettungsgasse",
                    "centerLineColor": "White", "crosswalkStyle": "Zebra",
                    "signalPlacement": "NearSidePole", "turnOnRedAllowed": false
                },
                "entries": [
                    { "id": "travel-lane-clearance-at-bulbout-auto-sf", "metricValue": 3.15 },
                    { "id": "curb-height-sf-standard", "metricValue": 0.14 }
                ]
            }"#,
        )
        .unwrap();
        let net = cross_network("world-proof-munich", "de-by-munich", 64.0, 64.0);
        let cooked = cook_tile_with_rulebook(&net, &synthetic_rb, (0, 0), &FlatElevation(0.0), &cfg).unwrap();
        assert_eq!(cooked.validation_errors, 0, "synthetic UN-Vienna city must pass with 0 validation errors");
        assert_eq!(cooked.rulebook_id, "de-by-munich");
        assert!(cooked.near.triangles() > 50);
    }
}
