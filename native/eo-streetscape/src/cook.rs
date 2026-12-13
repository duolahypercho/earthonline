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
    ParkingSideHint, ProvenanceKind, SourceBarrier, SourceBusStop, SourceDriveway, SourceLot,
    SourceNetwork, SourceTree, SourceWay,
};
use crate::mesh::{StreetscapeLod, StreetscapeTileMesh, TILE_M};
use crate::network::Corridor;
use crate::report::CoverageSummary;
use crate::section::{CorridorSection, StripKind, StripSpec};
use crate::structures_handoff::StructuresHandoff;
use crate::validate::validate_world;
use crate::{
    CityStreetTopology, StreetscapeBuildOptions, StreetscapeWorld, SurfaceKind, VertexSemantics,
};
use anyhow::{Context, Result, bail};
use eo_data::standards::Rulebook;
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

/// Binary magic header for cooked streetscape tiles (`Earth Online Street Tile`).
pub const TILE_BIN_MAGIC: [u8; 4] = *b"EOST";
/// Current binary wire format version for `EOST` legacy tile blobs.
pub const TILE_BIN_VERSION: u32 = 1;
/// Binary magic header for M9 versioned offline tile-cook bundles (`Earth Online Tile Bundle`).
pub const TILE_BUNDLE_MAGIC: [u8; 4] = *b"EOTB";
/// Current wire format version for M9 `EOTB` offline tile-cook bundles.
pub const TILE_BUNDLE_VERSION: u32 = 1;
/// Compression flag bit (zlib-compressed payload).
const FLAG_ZLIB: u32 = 1 << 0;

/// Fixed binary preamble length in bytes for an `EOTB` bundle:
/// `magic(4) + version(4) + flags(4) + sha256(32) + header_json_len(4) = 48`.
const BUNDLE_PREAMBLE_LEN: usize = 48;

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
    fn sample_street_datum(&self, x: f64, z: f64) -> f64 {
        self.inner.sample_street_datum(x + self.origin_xz[0], z + self.origin_xz[1])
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
        stops: Vec::new(),
        turn_restrictions: Vec::new(),
        garages: Vec::new(),
        drive_throughs: Vec::new(),
        rail_crossings: Vec::new(),
        curb_zones: Vec::new(),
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

// =============================================================================
// M9 Offline Tile-Cook Bundle (`EOTB` v1, SHA-256 verified) & Coverage Report
// =============================================================================

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero external crate dependencies).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let pad_len = (data.len() + 9).div_ceil(64) * 64;
    let mut padded = Vec::with_capacity(pad_len);
    padded.extend_from_slice(data);
    padded.push(0x80);
    padded.resize(pad_len - 8, 0);
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Lowercase hexadecimal FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Five canonical M9 provenance buckets for corridors and strips.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoverageSource {
    Override,
    MunicipalSurvey,
    OsmTags,
    TopologyInference,
    RulebookFallback,
}

/// Exact integer tallies across all five provenance buckets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageCounts {
    pub override_count: usize,
    pub municipal_survey: usize,
    pub osm_tags: usize,
    pub topology_inference: usize,
    pub rulebook_fallback: usize,
    pub total: usize,
}

impl CoverageCounts {
    pub fn record(&mut self, src: CoverageSource) {
        match src {
            CoverageSource::Override => self.override_count += 1,
            CoverageSource::MunicipalSurvey => self.municipal_survey += 1,
            CoverageSource::OsmTags => self.osm_tags += 1,
            CoverageSource::TopologyInference => self.topology_inference += 1,
            CoverageSource::RulebookFallback => self.rulebook_fallback += 1,
        }
        self.total += 1;
    }

    pub fn shares(&self) -> CoverageShares {
        if self.total == 0 {
            return CoverageShares::default();
        }
        let denom = self.total as f64;
        CoverageShares {
            override_share: self.override_count as f64 / denom,
            municipal_survey_share: self.municipal_survey as f64 / denom,
            osm_tags_share: self.osm_tags as f64 / denom,
            topology_inference_share: self.topology_inference as f64 / denom,
            rulebook_fallback_share: self.rulebook_fallback as f64 / denom,
        }
    }
}

/// Normalized fractional shares (`0.0..=1.0`, summing to `1.0` when `total > 0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CoverageShares {
    pub override_share: f64,
    pub municipal_survey_share: f64,
    pub osm_tags_share: f64,
    pub topology_inference_share: f64,
    pub rulebook_fallback_share: f64,
}

/// Per-region or per-tile M9 provenance coverage report (`Docs/STREET-CREATOR-PLAN.md` M9).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoverageReport {
    pub rulebook_id: String,
    pub tile_key: Option<(i32, i32)>,
    pub corridors: CoverageCounts,
    pub corridor_shares: CoverageShares,
    pub strips: CoverageCounts,
    pub strip_shares: CoverageShares,
}

impl CoverageReport {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }
}

fn classify_corridor_source(c: &Corridor) -> CoverageSource {
    if c.has_override || c.provenance == ProvenanceKind::Override {
        CoverageSource::Override
    } else if c.provenance == ProvenanceKind::Survey {
        CoverageSource::MunicipalSurvey
    } else if c.topology_inferred {
        CoverageSource::TopologyInference
    } else if c.provenance == ProvenanceKind::OsmTag && c.has_explicit_osm_tags {
        CoverageSource::OsmTags
    } else {
        CoverageSource::RulebookFallback
    }
}

fn classify_strip_source(c: &Corridor, s: &StripSpec) -> CoverageSource {
    if c.has_override || c.provenance == ProvenanceKind::Override {
        return CoverageSource::Override;
    }
    let is_left = s.center_u() < 0.0;
    let has_side_sw = if is_left {
        c.sidewalk_left_m.is_some()
    } else {
        c.sidewalk_right_m.is_some()
    };
    let folded_side = !c.sidewalk_evidence.folded_footway_ids.is_empty()
        && if is_left {
            c.sidewalk_evidence.left_present
        } else {
            c.sidewalk_evidence.right_present
        };

    // Municipal survey provenance takes priority for surveyed sidewalks, bikeways, parking, and transit.
    if c.provenance == ProvenanceKind::Survey {
        if (s.kind.is_sidewalk_zone() && has_side_sw)
            || matches!(
                s.kind,
                StripKind::BikeOnly
                    | StripKind::BikeBuffer
                    | StripKind::Parking
                    | StripKind::BusOnly
                    | StripKind::TransitPlatform
            )
            || (s.kind.is_drivable_motor_lane() && c.width_override_m.is_some())
        {
            return CoverageSource::MunicipalSurvey;
        }
    }

    // Topology-inferred strips (merge-gore accel lanes, divided-merge medians, folded footway walks).
    if s.kind == StripKind::AccelerationLane
        || (s.kind == StripKind::Median && c.topology_inferred && c.divided_median_m > 0.05)
        || (s.kind.is_sidewalk_zone() && folded_side && !has_side_sw)
        || (s.kind.is_drivable_motor_lane() && c.topology_inferred && c.provenance != ProvenanceKind::Survey)
    {
        return CoverageSource::TopologyInference;
    }

    // Explicit OSM-tag-driven strips.
    let osm_driven = match s.kind {
        StripKind::Travel
        | StripKind::TurnOnly
        | StripKind::Alley
        | StripKind::Ramp
        | StripKind::BridgeDeck
        | StripKind::TunnelBore => {
            c.lanes.is_some()
                || c.lanes_forward.is_some()
                || c.lanes_backward.is_some()
                || !c.turn_lanes_forward.is_empty()
                || !c.turn_lanes_backward.is_empty()
                || c.width_override_m.is_some()
        }
        StripKind::TwoWayLeftTurn => c.lanes_both_ways.is_some(),
        StripKind::Tramway | StripKind::TransitPlatform => c.railway.is_some(),
        StripKind::BikeOnly | StripKind::BikeBuffer => {
            if is_left { c.bike_left } else { c.bike_right }
        }
        StripKind::Parking => {
            let ph = if is_left { c.parking_left } else { c.parking_right };
            ph != ParkingSideHint::None
        }
        StripKind::BusOnly => c.bus_lane || c.bus_bay_left || c.bus_bay_right,
        StripKind::SharedStreet => c.shared_plaza,
        StripKind::Stairway => c.stairway,
        StripKind::Median | StripKind::RefugeIsland => c.divided_median_m > 0.05 || c.refuge_island,
        k if k.is_sidewalk_zone() => has_side_sw,
        _ => false,
    };
    if osm_driven {
        CoverageSource::OsmTags
    } else {
        CoverageSource::RulebookFallback
    }
}

fn build_coverage_report_from_indices(
    rulebook_id: &str,
    tile_key: Option<(i32, i32)>,
    corridors_all: &[Corridor],
    sections_all: &[CorridorSection],
    indices: impl Iterator<Item = usize>,
) -> CoverageReport {
    let mut corridors = CoverageCounts::default();
    let mut strips = CoverageCounts::default();
    for ci in indices {
        let Some(c) = corridors_all.get(ci) else {
            continue;
        };
        corridors.record(classify_corridor_source(c));
        if let Some(sec) = sections_all.get(ci) {
            for s in &sec.strips {
                strips.record(classify_strip_source(c, s));
            }
        }
    }
    let corridor_shares = corridors.shares();
    let strip_shares = strips.shares();
    CoverageReport {
        rulebook_id: rulebook_id.to_string(),
        tile_key,
        corridors,
        corridor_shares,
        strips,
        strip_shares,
    }
}

/// Build an exact whole-region `CoverageReport` from a Phase I [`CityStreetTopology`].
pub fn coverage_report(topo: &CityStreetTopology) -> CoverageReport {
    build_coverage_report_from_indices(
        &topo.rulebook_id,
        None,
        &topo.network.corridors,
        &topo.sections,
        0..topo.network.corridors.len(),
    )
}

/// Build an exact per-tile `CoverageReport` for 128 m tile `key` from a Phase I [`CityStreetTopology`].
pub fn coverage_report_for_tile(topo: &CityStreetTopology, key: (i32, i32)) -> CoverageReport {
    let list = topo.tile_corridors.get(&key).map(|v| v.as_slice()).unwrap_or(&[]);
    build_coverage_report_from_indices(
        &topo.rulebook_id,
        Some(key),
        &topo.network.corridors,
        &topo.sections,
        list.iter().copied(),
    )
}

/// Build an exact `CoverageReport` from a solved [`StreetscapeWorld`].
pub fn coverage_report_for_world(
    world: &StreetscapeWorld,
    tile_key: Option<(i32, i32)>,
) -> CoverageReport {
    build_coverage_report_from_indices(
        &world.rulebook_id,
        tile_key,
        &world.network.corridors,
        &world.sections,
        0..world.network.corridors.len(),
    )
}

/// Versioned header for an M9 offline cooked tile bundle (`EOTB` v1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedTileHeader {
    pub format_version: u32,
    pub tile_key: (i32, i32),
    pub tile_m: f64,
    pub halo_m: f64,
    pub origin_xz: [f64; 2],
    pub rulebook_id: String,
    /// Lowercase hex SHA-256 over the canonical uncompressed content payload (independent of
    /// `cook_duration_ms`, so independent cooks on any machine share the exact same digest).
    pub content_sha256: String,
    /// Wall-clock cook duration in milliseconds recorded at cook time.
    pub cook_duration_ms: f64,
    /// Exact total encoded `EOTB` bundle byte size.
    pub encoded_bytes: u64,
    /// Compressed zlib payload byte size.
    pub compressed_payload_bytes: u64,
    /// Uncompressed canonical payload byte size.
    pub raw_payload_bytes: u64,
    pub near_triangles: u32,
    pub far_triangles: u32,
    pub coarse_triangles: u32,
    pub contract_lanes: u32,
    pub validation_errors: u32,
}

/// Self-contained M9 cooked tile bundle combining versioned header, meshes, `StreetContract`,
/// `StructuresHandoff`, and per-tile `CoverageReport`.
#[derive(Clone, Debug)]
pub struct CookedTileBundle {
    pub header: CookedTileHeader,
    pub tile: CookedTile,
    pub coverage_report: CoverageReport,
}

/// Per-tile M9 cook duration and byte-size budget checker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileCookBudget {
    pub max_cook_ms: f64,
    pub max_encoded_bytes: usize,
}

impl Default for TileCookBudget {
    fn default() -> Self {
        Self {
            max_cook_ms: 500.0,
            max_encoded_bytes: 2 * 1024 * 1024,
        }
    }
}

impl TileCookBudget {
    pub fn check(&self, header: &CookedTileHeader) -> Result<()> {
        if header.cook_duration_ms > self.max_cook_ms {
            bail!(
                "tile {:?} cook duration {:.2} ms exceeds budget {:.2} ms",
                header.tile_key,
                header.cook_duration_ms,
                self.max_cook_ms
            );
        }
        if (header.encoded_bytes as usize) > self.max_encoded_bytes {
            bail!(
                "tile {:?} encoded size {} bytes exceeds budget {} bytes",
                header.tile_key,
                header.encoded_bytes,
                self.max_encoded_bytes
            );
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct BundlePayloadMetadata {
    contract: StreetContract,
    handoff: StructuresHandoff,
    coverage: CoverageSummary,
    coverage_report: CoverageReport,
    validation_errors: u32,
}

fn encode_bundle_canonical_payload(
    tile: &CookedTile,
    coverage_report: &CoverageReport,
) -> Result<Vec<u8>> {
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

    let meta = BundlePayloadMetadata {
        contract: tile.contract.clone(),
        handoff: tile.handoff.clone(),
        coverage: tile.coverage.clone(),
        coverage_report: coverage_report.clone(),
        validation_errors: tile.validation_errors as u32,
    };
    let meta_json = serde_json::to_vec(&meta)?;
    raw.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
    raw.extend_from_slice(&meta_json);
    Ok(raw)
}

fn shift_mesh_to_tile_local(mesh: &mut StreetscapeTileMesh, origin_xz: [f64; 2]) {
    let ox = origin_xz[0] as f32;
    let oz = origin_xz[1] as f32;
    for p in &mut mesh.positions {
        p[0] -= ox;
        p[2] -= oz;
    }
}

fn finalize_cooked_bundle(
    tile: CookedTile,
    coverage_report: CoverageReport,
    cook_duration_ms: f64,
) -> Result<CookedTileBundle> {
    let raw = encode_bundle_canonical_payload(&tile, &coverage_report)?;
    let content_sha256 = sha256_hex(&raw);
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw)?;
    let compressed = enc.finish()?;

    let mut header = CookedTileHeader {
        format_version: TILE_BUNDLE_VERSION,
        tile_key: tile.key,
        tile_m: tile.tile_m,
        halo_m: tile.halo_m,
        origin_xz: tile.origin_xz,
        rulebook_id: tile.rulebook_id.clone(),
        content_sha256,
        cook_duration_ms,
        encoded_bytes: 0,
        compressed_payload_bytes: compressed.len() as u64,
        raw_payload_bytes: raw.len() as u64,
        near_triangles: tile.near.triangles() as u32,
        far_triangles: tile.far.as_ref().map_or(0, |m| m.triangles() as u32),
        coarse_triangles: tile.coarse.as_ref().map_or(0, |m| m.triangles() as u32),
        contract_lanes: tile.contract.traffic_graph.lanes.len() as u32,
        validation_errors: tile.validation_errors as u32,
    };
    for _ in 0..3 {
        let hdr_json = serde_json::to_vec(&header)?;
        let total = (BUNDLE_PREAMBLE_LEN + hdr_json.len() + compressed.len()) as u64;
        if header.encoded_bytes == total {
            break;
        }
        header.encoded_bytes = total;
    }

    Ok(CookedTileBundle {
        header,
        tile,
        coverage_report,
    })
}

/// Cook one self-contained, SHA-256-verified M9 tile bundle directly from a `SourceNetwork` halo.
pub fn cook_tile_bundle(
    source: &SourceNetwork,
    rb: &Rulebook,
    key: (i32, i32),
    terrain: &dyn ElevationSampler,
    cfg: &CookConfig,
) -> Result<CookedTileBundle> {
    if !(cfg.tile_m > 0.0 && cfg.halo_m >= 0.0) {
        bail!("invalid CookConfig: tile_m={} halo_m={}", cfg.tile_m, cfg.halo_m);
    }
    let t0 = Instant::now();
    let (local_net, origin_xz) = extract_tile_halo_network(source, key, cfg);
    let shifted_terrain = ShiftedElevation { inner: terrain, origin_xz };
    let world = StreetscapeWorld::build_with_rulebook(&local_net, rb, &shifted_terrain)?;
    let val = validate_world(&world);
    let cov_rep = coverage_report_for_world(&world, Some(key));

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

    let tile = CookedTile {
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
    };
    let cook_ms = t0.elapsed().as_secs_f64() * 1e3;
    finalize_cooked_bundle(tile, cov_rep, cook_ms)
}

/// Cook one self-contained, SHA-256-verified M9 tile bundle directly from an immutable Phase I
/// [`CityStreetTopology`] (fast per-tile Phase II cook with frozen global IDs & coverage report).
pub fn cook_tile_bundle_from_topology(
    topo: &CityStreetTopology,
    source: &SourceNetwork,
    rb: &Rulebook,
    key: (i32, i32),
    terrain: &dyn ElevationSampler,
    cfg: &CookConfig,
    opts: StreetscapeBuildOptions<'_>,
) -> Result<CookedTileBundle> {
    if !(cfg.tile_m > 0.0 && cfg.halo_m >= 0.0) {
        bail!("invalid CookConfig: tile_m={} halo_m={}", cfg.tile_m, cfg.halo_m);
    }
    let t0 = Instant::now();
    let origin_xz = [key.0 as f64 * cfg.tile_m, key.1 as f64 * cfg.tile_m];
    let world = StreetscapeWorld::build_tile_from_topology(topo, source, key, rb, terrain, opts)?;
    let val = validate_world(&world);
    let cov_rep = coverage_report_for_tile(topo, key);

    let mut near = world
        .meshes
        .tiles
        .get(&key)
        .cloned()
        .unwrap_or_else(|| StreetscapeTileMesh { key, ..Default::default() });
    near.key = key;
    shift_mesh_to_tile_local(&mut near, origin_xz);

    let far = if cfg.build_far_lod {
        let mut m = world
            .build_lod_meshes(terrain, StreetscapeLod::Far)
            .tiles
            .remove(&key)
            .unwrap_or_else(|| StreetscapeTileMesh { key, ..Default::default() });
        m.key = key;
        shift_mesh_to_tile_local(&mut m, origin_xz);
        Some(m)
    } else {
        None
    };

    let coarse = if cfg.build_coarse_lod {
        let mut m = world
            .build_lod_meshes(terrain, StreetscapeLod::Coarse)
            .tiles
            .remove(&key)
            .unwrap_or_else(|| StreetscapeTileMesh { key, ..Default::default() });
        m.key = key;
        shift_mesh_to_tile_local(&mut m, origin_xz);
        Some(m)
    } else {
        None
    };

    let tile = CookedTile {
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
    };
    let cook_ms = t0.elapsed().as_secs_f64() * 1e3;
    finalize_cooked_bundle(tile, cov_rep, cook_ms)
}

/// Encode a [`CookedTileBundle`] into a deterministic, SHA-256-verified `EOTB` v1 byte stream.
pub fn encode_tile_bundle(bundle: &CookedTileBundle) -> Result<Vec<u8>> {
    let raw = encode_bundle_canonical_payload(&bundle.tile, &bundle.coverage_report)?;
    let sha_bytes = sha256_bytes(&raw);
    let sha_hex = sha256_hex(&raw);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw)?;
    let compressed = enc.finish()?;

    let mut hdr = bundle.header.clone();
    hdr.format_version = TILE_BUNDLE_VERSION;
    hdr.tile_key = bundle.tile.key;
    hdr.tile_m = bundle.tile.tile_m;
    hdr.halo_m = bundle.tile.halo_m;
    hdr.origin_xz = bundle.tile.origin_xz;
    hdr.rulebook_id = bundle.tile.rulebook_id.clone();
    hdr.content_sha256 = sha_hex;
    hdr.compressed_payload_bytes = compressed.len() as u64;
    hdr.raw_payload_bytes = raw.len() as u64;
    hdr.near_triangles = bundle.tile.near.triangles() as u32;
    hdr.far_triangles = bundle.tile.far.as_ref().map_or(0, |m| m.triangles() as u32);
    hdr.coarse_triangles = bundle.tile.coarse.as_ref().map_or(0, |m| m.triangles() as u32);
    hdr.contract_lanes = bundle.tile.contract.traffic_graph.lanes.len() as u32;
    hdr.validation_errors = bundle.tile.validation_errors as u32;

    let mut hdr_json = Vec::new();
    for _ in 0..3 {
        hdr_json = serde_json::to_vec(&hdr)?;
        let total = (BUNDLE_PREAMBLE_LEN + hdr_json.len() + compressed.len()) as u64;
        if hdr.encoded_bytes == total {
            break;
        }
        hdr.encoded_bytes = total;
    }

    let mut out = Vec::with_capacity(BUNDLE_PREAMBLE_LEN + hdr_json.len() + compressed.len());
    out.extend_from_slice(&TILE_BUNDLE_MAGIC);
    out.extend_from_slice(&TILE_BUNDLE_VERSION.to_le_bytes());
    out.extend_from_slice(&FLAG_ZLIB.to_le_bytes());
    out.extend_from_slice(&sha_bytes);
    out.extend_from_slice(&(hdr_json.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdr_json);
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// Fast header-only inspection of an `EOTB` v1 bundle without decompressing meshes.
pub fn read_tile_bundle_header(bytes: &[u8]) -> Result<CookedTileHeader> {
    if bytes.len() < BUNDLE_PREAMBLE_LEN {
        bail!("cooked tile bundle too short ({} bytes)", bytes.len());
    }
    let mut cur = Cursor { data: bytes, pos: 0 };
    let magic = cur.take(4)?;
    if magic != TILE_BUNDLE_MAGIC {
        bail!("invalid cooked tile bundle magic {:?}", magic);
    }
    let version = cur.u32()?;
    if version != TILE_BUNDLE_VERSION {
        bail!("unsupported cooked tile bundle version {version} (expected {TILE_BUNDLE_VERSION})");
    }
    let _flags = cur.u32()?;
    let preamble_sha = cur.take(32)?;
    let hdr_len = cur.u32()? as usize;
    let hdr_bytes = cur.take(hdr_len)?;
    let header: CookedTileHeader = serde_json::from_slice(hdr_bytes)?;
    if header.format_version != version {
        bail!(
            "header format_version {} does not match bundle preamble version {}",
            header.format_version,
            version
        );
    }
    if header.encoded_bytes as usize != bytes.len() {
        bail!(
            "bundle byte size mismatch (header claims {} bytes, buffer has {} bytes)",
            header.encoded_bytes,
            bytes.len()
        );
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut pre_hex = String::with_capacity(64);
    for &b in preamble_sha {
        pre_hex.push(HEX[(b >> 4) as usize] as char);
        pre_hex.push(HEX[(b & 0x0f) as usize] as char);
    }
    if header.content_sha256 != pre_hex {
        bail!(
            "bundle header SHA-256 mismatch (preamble {pre_hex}, header {})",
            header.content_sha256
        );
    }
    Ok(header)
}

/// Decode and SHA-256-verify an `EOTB` v1 cooked tile bundle stream.
pub fn decode_tile_bundle(bytes: &[u8]) -> Result<CookedTileBundle> {
    let header = read_tile_bundle_header(bytes)?;
    let mut cur = Cursor { data: bytes, pos: 8 };
    let flags = cur.u32()?;
    let preamble_sha: [u8; 32] = cur.take(32)?.try_into().unwrap();
    let hdr_len = cur.u32()? as usize;
    let _ = cur.take(hdr_len)?;
    let payload = &bytes[cur.pos..];
    if payload.len() as u64 != header.compressed_payload_bytes {
        bail!(
            "compressed payload size mismatch (header claims {}, actual {})",
            header.compressed_payload_bytes,
            payload.len()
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

    if raw.len() as u64 != header.raw_payload_bytes {
        bail!(
            "raw payload size mismatch (header claims {}, actual {})",
            header.raw_payload_bytes,
            raw.len()
        );
    }
    let actual_sha = sha256_bytes(&raw);
    if actual_sha != preamble_sha {
        bail!(
            "cooked tile bundle SHA-256 verification failed (expected {}, got {})",
            header.content_sha256,
            sha256_hex(&raw)
        );
    }

    let mut pcur = Cursor { data: &raw, pos: 0 };
    let key = (pcur.i32()?, pcur.i32()?);
    let tile_m = pcur.f64()?;
    let halo_m = pcur.f64()?;
    let origin_xz = [pcur.f64()?, pcur.f64()?];
    let rb_len = pcur.u32()? as usize;
    let rulebook_id = std::str::from_utf8(pcur.take(rb_len)?)?.to_string();

    let near = read_mesh(&mut pcur)?
        .ok_or_else(|| anyhow::anyhow!("cooked tile bundle missing Near LOD mesh"))?;
    let far = read_mesh(&mut pcur)?;
    let coarse = read_mesh(&mut pcur)?;

    let meta_len = pcur.u32()? as usize;
    let meta: BundlePayloadMetadata = serde_json::from_slice(pcur.take(meta_len)?)?;

    if key != header.tile_key || rulebook_id != header.rulebook_id {
        bail!(
            "bundle header/payload mismatch (header {:?}/{}, payload {:?}/{})",
            header.tile_key,
            header.rulebook_id,
            key,
            rulebook_id
        );
    }

    Ok(CookedTileBundle {
        header,
        tile: CookedTile {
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
        },
        coverage_report: meta.coverage_report,
    })
}

/// Write an M9 `EOTB` v1 cooked tile bundle to disk, returning exact bytes written.
pub fn write_tile_bundle(path: &Path, bundle: &CookedTileBundle) -> Result<usize> {
    let bytes = encode_tile_bundle(bundle)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, &bytes)
        .with_context(|| format!("writing cooked tile bundle {}", path.display()))?;
    Ok(bytes.len())
}

/// Read and SHA-256-verify an M9 `EOTB` v1 cooked tile bundle from disk.
pub fn read_tile_bundle(path: &Path) -> Result<CookedTileBundle> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("reading cooked tile bundle {}", path.display()))?;
    decode_tile_bundle(&bytes)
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

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn m9_tile_bundle_deterministic_roundtrip_sha256_integrity_and_budgets() {
        let net_a = cross_network("m9-bundle", "us-ca-sf", 64.0, 64.0);
        let mut net_b = net_a.clone();
        net_b.ways.reverse();

        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let cfg = CookConfig::default();
        let bundle_a = cook_tile_bundle(&net_a, &rb, (0, 0), &FlatElevation(10.0), &cfg).unwrap();
        let bundle_b = cook_tile_bundle(&net_b, &rb, (0, 0), &FlatElevation(10.0), &cfg).unwrap();

        assert_eq!(bundle_a.header.format_version, TILE_BUNDLE_VERSION);
        assert_eq!(bundle_a.header.tile_key, (0, 0));
        assert_eq!(bundle_a.header.validation_errors, 0);
        assert_eq!(bundle_a.header.content_sha256.len(), 64);
        assert_eq!(
            bundle_a.header.content_sha256, bundle_b.header.content_sha256,
            "independent cooks with shuffled source ways must share bit-exact content SHA-256"
        );
        assert!(bundle_a.header.cook_duration_ms >= 0.0);
        assert!(bundle_a.header.encoded_bytes > 0);
        TileCookBudget::default().check(&bundle_a.header).unwrap();

        let encoded = encode_tile_bundle(&bundle_a).unwrap();
        assert_eq!(encoded.len() as u64, bundle_a.header.encoded_bytes);

        let hdr_only = read_tile_bundle_header(&encoded).unwrap();
        assert_eq!(hdr_only.format_version, bundle_a.header.format_version);
        assert_eq!(hdr_only.tile_key, bundle_a.header.tile_key);
        assert_eq!(hdr_only.content_sha256, bundle_a.header.content_sha256);
        assert_eq!(hdr_only.encoded_bytes, bundle_a.header.encoded_bytes);
        assert!((hdr_only.cook_duration_ms - bundle_a.header.cook_duration_ms).abs() < 1e-6);

        let decoded = decode_tile_bundle(&encoded).unwrap();
        assert_eq!(decoded.header.format_version, bundle_a.header.format_version);
        assert_eq!(decoded.header.tile_key, bundle_a.header.tile_key);
        assert_eq!(decoded.header.content_sha256, bundle_a.header.content_sha256);
        assert_eq!(decoded.header.encoded_bytes, bundle_a.header.encoded_bytes);
        assert_eq!(decoded.tile.near.positions, bundle_a.tile.near.positions);
        assert_eq!(decoded.tile.near.indices, bundle_a.tile.near.indices);
        assert_eq!(decoded.tile.near.semantics, bundle_a.tile.near.semantics);
        assert_eq!(
            decoded.tile.contract.traffic_graph.lanes.len(),
            bundle_a.tile.contract.traffic_graph.lanes.len()
        );
        assert_eq!(decoded.coverage_report.corridors, bundle_a.coverage_report.corridors);
        assert_eq!(decoded.coverage_report.strips, bundle_a.coverage_report.strips);

        // Tampering with payload byte MUST fail SHA-256 verification.
        let mut tampered_payload = encoded.clone();
        let last = tampered_payload.len() - 1;
        tampered_payload[last] ^= 0x55;
        assert!(decode_tile_bundle(&tampered_payload).is_err());

        // Tampering with header byte MUST fail verification.
        let mut tampered_hdr = encoded.clone();
        tampered_hdr[52] ^= 0x01;
        assert!(decode_tile_bundle(&tampered_hdr).is_err());
    }

    #[test]
    fn m9_coverage_report_multi_region_sf_tokyo_amsterdam_vienna_and_json_roundtrip() {
        let cfg = CookConfig::default();
        for id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam", "un-vienna-baseline"] {
            let rb = Rulebook::bundled(id).unwrap();
            let mut net = cross_network(&format!("cov-{id}"), id, 64.0, 64.0);
            // Add an override way, a municipal survey way, a pure rulebook fallback way, and a
            // divided opposite pair so all 5 provenance buckets are exercised across every region!
            let mut w_ovr = SourceWay::simple("way-ovr", "Override Way", "residential", vec![[20.0, 20.0], [100.0, 20.0]]);
            w_ovr.provenance = ProvenanceKind::Override;
            net.ways.push(w_ovr);

            let mut w_surv = SourceWay::simple("way-surv", "Survey Ave", "tertiary", vec![[20.0, 100.0], [100.0, 100.0]]);
            w_surv.provenance = ProvenanceKind::Survey;
            w_surv.sidewalk_left_m = Some(3.0);
            w_surv.sidewalk_right_m = Some(3.0);
            w_surv.parking_right = ParkingSideHint::Parallel;
            net.ways.push(w_surv);

            let mut w_rb = SourceWay::simple("way-rb", "Fallback Ln", "residential", vec![[100.0, 20.0], [100.0, 100.0]]);
            w_rb.provenance = ProvenanceKind::Rulebook;
            net.ways.push(w_rb);

            let mut div_a = SourceWay::simple("way-div-a", "Grand Blvd", "primary", vec![[20.0, 42.0], [100.0, 42.0]]);
            div_a.oneway = crate::ingest::SourceOneway::Forward;
            div_a.lanes = Some(2);
            let mut div_b = SourceWay::simple("way-div-b", "Grand Blvd", "primary", vec![[100.0, 50.0], [20.0, 50.0]]);
            div_b.oneway = crate::ingest::SourceOneway::Forward;
            div_b.lanes = Some(2);
            net.ways.push(div_a);
            net.ways.push(div_b);

            let topo = StreetscapeWorld::build_topology(&net, &rb, &FlatElevation(0.0), true).unwrap();
            let reg_rep = coverage_report(&topo);
            assert_eq!(reg_rep.rulebook_id, id);
            assert_eq!(reg_rep.tile_key, None);
            assert!(reg_rep.corridors.total > 0, "{id}");
            assert!(reg_rep.strips.total > 0, "{id}");
            assert_eq!(
                reg_rep.corridors.override_count
                    + reg_rep.corridors.municipal_survey
                    + reg_rep.corridors.osm_tags
                    + reg_rep.corridors.topology_inference
                    + reg_rep.corridors.rulebook_fallback,
                reg_rep.corridors.total,
                "{id}: corridor bucket sum must equal total"
            );
            assert_eq!(
                reg_rep.strips.override_count
                    + reg_rep.strips.municipal_survey
                    + reg_rep.strips.osm_tags
                    + reg_rep.strips.topology_inference
                    + reg_rep.strips.rulebook_fallback,
                reg_rep.strips.total,
                "{id}: strip bucket sum must equal total"
            );
            let c_sum = reg_rep.corridor_shares.override_share
                + reg_rep.corridor_shares.municipal_survey_share
                + reg_rep.corridor_shares.osm_tags_share
                + reg_rep.corridor_shares.topology_inference_share
                + reg_rep.corridor_shares.rulebook_fallback_share;
            assert!((c_sum - 1.0).abs() < 1e-9, "{id}: corridor shares must sum to 1.0, got {c_sum}");
            let s_sum = reg_rep.strip_shares.override_share
                + reg_rep.strip_shares.municipal_survey_share
                + reg_rep.strip_shares.osm_tags_share
                + reg_rep.strip_shares.topology_inference_share
                + reg_rep.strip_shares.rulebook_fallback_share;
            assert!((s_sum - 1.0).abs() < 1e-9, "{id}: strip shares must sum to 1.0, got {s_sum}");
            assert!(reg_rep.corridors.override_count >= 1, "{id}: expected Override bucket");
            assert!(reg_rep.corridors.municipal_survey >= 1, "{id}: expected MunicipalSurvey bucket");
            assert!(reg_rep.corridors.osm_tags >= 1, "{id}: expected OsmTags bucket");
            assert!(reg_rep.corridors.topology_inference >= 1, "{id}: expected TopologyInference bucket");
            assert!(reg_rep.corridors.rulebook_fallback >= 1, "{id}: expected RulebookFallback bucket");

            // JSON serialization round-trip!
            let json = reg_rep.to_json_pretty().unwrap();
            let parsed = CoverageReport::from_json(&json).unwrap();
            assert_eq!(parsed.rulebook_id, reg_rep.rulebook_id, "{id}");
            assert_eq!(parsed.tile_key, reg_rep.tile_key, "{id}");
            assert_eq!(parsed.corridors, reg_rep.corridors, "{id}");
            assert_eq!(parsed.strips, reg_rep.strips, "{id}");
            assert!((parsed.corridor_shares.override_share - reg_rep.corridor_shares.override_share).abs() < 1e-12, "{id}");
            assert!((parsed.corridor_shares.municipal_survey_share - reg_rep.corridor_shares.municipal_survey_share).abs() < 1e-12, "{id}");
            assert!((parsed.corridor_shares.osm_tags_share - reg_rep.corridor_shares.osm_tags_share).abs() < 1e-12, "{id}");
            assert!((parsed.corridor_shares.topology_inference_share - reg_rep.corridor_shares.topology_inference_share).abs() < 1e-12, "{id}");
            assert!((parsed.corridor_shares.rulebook_fallback_share - reg_rep.corridor_shares.rulebook_fallback_share).abs() < 1e-12, "{id}");

            // Per-tile bundle cooked directly from Phase I `CityStreetTopology`!
            let tile_rep = coverage_report_for_tile(&topo, (0, 0));
            assert_eq!(tile_rep.tile_key, Some((0, 0)));
            assert!(tile_rep.corridors.total > 0, "{id}: per-tile coverage must be non-empty");
            let bundle = cook_tile_bundle_from_topology(
                &topo,
                &net,
                &rb,
                (0, 0),
                &FlatElevation(0.0),
                &cfg,
                StreetscapeBuildOptions::default(),
            )
            .unwrap();
            assert_eq!(bundle.header.validation_errors, 0, "{id}");
            assert_eq!(bundle.coverage_report.corridors, tile_rep.corridors, "{id}");
            let bin = encode_tile_bundle(&bundle).unwrap();
            let rt = decode_tile_bundle(&bin).unwrap();
            assert_eq!(rt.header.content_sha256, bundle.header.content_sha256, "{id}");
            assert_eq!(rt.coverage_report.corridors, tile_rep.corridors, "{id}");
            assert_eq!(rt.coverage_report.strips, tile_rep.strips, "{id}");
        }
    }
}
