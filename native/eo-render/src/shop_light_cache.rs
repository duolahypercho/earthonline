//! The shop lights' placement on disk (`--shop-light`, `--neon-lights`):
//! `<cache>/shop-lights/<key>.eosl`, so a warm launch reads the lights, the
//! rooms' fronts table and the census instead of planning every retail
//! ground floor of the city again (shop_lights.rs
//! `build_with_fronts_and_neon`: 61 s on 4 threads in the play look,
//! 2026-12-08). `--no-shop-light-cache` (eo-app) places them afresh and still
//! writes the entry; `--no-cache` neither reads nor writes one.
//!
//! The key (`key`) is a digest of what the placement reads:
//! - the kit planner's inputs key (kit.rs `inputs_key_with`, handed on with
//!   the planner's city): the planner's sources and data
//!   (`eo_kit::KIT_SOURCE_HASH`) and rule switches, the city, footprint,
//!   elevation and building-metadata files its records come from, and with
//!   the street world its sources and data (`eo_street::STREET_SOURCE_HASH`),
//!   the switches that move the surface the floors stand on and the
//!   front-walk rule: the inputs the kit's own tiles are keyed by, whose
//!   floors are the ones the shops stand on;
//! - the facade clutter's level and its plan's version and limits (the
//!   boarded fronts, the neon signs) and the kit detail rule (the trades'
//!   spill colours), as the placement reads them;
//! - the kit set's LOD group and base per building (the fronts' groups, the
//!   floors without a street world) and whether the street world is there;
//! - the level and the neon switch;
//! - `SOURCE_HASH`, this stage's own sources (build.rs: shop_lights.rs, this
//!   file, eo-sky shops.rs).
//!
//! No build or commit id: a change to another feature leaves the entry
//! valid. One file a key, written whole beside it and renamed into place. An
//! entry that is missing, short, of another format or key, or whose payload
//! digest fails is placed again exactly as without the cache, and written.
//!
//! One file for the city, not one a tile: the sky takes the whole list (sky.rs
//! `set_shop_lights`), every neon light follows every window light in it, and
//! the fronts table is one table over all the groups.

use crate::kit::KitSet;
use crate::shop_lights::{self, GpuShopLight, ShopStats};
use eo_kit::city::KitCity;
use eo_sky::shops::ShopKind;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The cache folder's stage directory (`<cache>/shop-lights/<key>.eosl`).
pub const FOLDER: &str = "shop-lights";
const MAGIC: &[u8; 4] = b"EOSL";
/// The file's layout: bump with any change to `encode` (an entry of another version is placed again).
pub const VERSION: u32 = 1;
/// Digest of the placement's own sources (build.rs).
pub const SOURCE_HASH: &str = env!("SHOP_LIGHTS_SOURCE_HASH");

/// What a placement hands on: the lights (the windows' in building order,
/// then the neon signs'), the rooms' fronts table (`shop_lights::fronts_table`)
/// and the census.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    pub lights: Vec<GpuShopLight>,
    pub table: Vec<[u32; 4]>,
    pub stats: ShopStats,
}

/// Where a placement came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Cache,
    Built,
}

/// How the cache is used: its folder (None with `--no-cache`: nothing read
/// or written) and whether an entry is read (false with
/// `--no-shop-light-cache`: placed afresh, the entry still written).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheUse {
    pub dir: Option<PathBuf>,
    pub read: bool,
}

/// The entry's key for a placement at `(level, neon)` over the planner's city
/// whose inputs key is `kit_inputs_key` and the kit set `set`, under the
/// facade clutter level and kit detail rule set now (module doc).
pub fn key(kit_inputs_key: &str, set: &KitSet, level: u8, neon: bool) -> String {
    let clutter = eo_kit::clutter::level();
    let mut h = Sha256::new();
    h.update(MAGIC);
    h.update(VERSION.to_le_bytes());
    if eo_sky::shops::signs_lit() {
        h.update(b"shop-signs-lit");
    }
    if eo_sky::shops::evening() {
        h.update(b"evening-shops"); // (`--evening-shops`: the placed lights carry other hours)
    }
    if crate::far_wear::city_lights() {
        h.update(b"city-lights-window-cap"); // (`--city-lights`: the placed lights carry other colours)
    }
    h.update(SOURCE_HASH.as_bytes());
    h.update([0u8]);
    h.update(kit_inputs_key.as_bytes());
    h.update([0u8]);
    h.update([level, neon as u8, clutter, eo_kit::typology::detail_enabled() as u8, set.streets.is_some() as u8]);
    // (`--streetscape-far-lod`) the floors read from the streetscape world itself, not from the
    // far-surface view eo-app hands the placement under `--streetscape` (eo-street
    // `StreetWorld::far_surface_world`, whose switches have the streetscape off): its own key
    // (without the streetscape, or with the far view: the key as before)
    if set.streets.as_deref().is_some_and(|sw| sw.o.streetscape) {
        h.update(b"streetscape-full-surface-v1");
    }
    // the clutter plan the boards and signs are read from (planned at level 1 at least for the neon lights)
    h.update(eo_kit::clutter::tag_for(if neon { clutter.max(1) } else { clutter }).as_bytes());
    h.update([0u8]);
    h.update((set.building_group.len() as u64).to_le_bytes());
    h.update(bytemuck::cast_slice::<u32, u8>(&set.building_group));
    h.update((set.base_y.len() as u64).to_le_bytes());
    h.update(bytemuck::cast_slice::<f32, u8>(&set.base_y));
    h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// The entry's file for `key` under the cache folder.
pub fn path(cache_dir: &Path, key: &str) -> PathBuf {
    cache_dir.join(FOLDER).join(format!("{key}.eosl"))
}

/// The entry's bytes: magic, version, the key, the payload's length and
/// SHA-256, then the payload: the census (its counts as u64, its time as f64,
/// its kinds by name), the lights and the table as the GPU reads them.
pub fn encode(key: &str, p: &Placement) -> Vec<u8> {
    let st = &p.stats;
    let lights: &[u8] = bytemuck::cast_slice(&p.lights);
    let table: &[u8] = bytemuck::cast_slice(&p.table);
    let mut pay = Vec::with_capacity(256 + lights.len() + table.len());
    for n in [st.planned, st.with_bays, st.bays, st.shops, st.lights, st.neon_lights, st.vacant, st.boarded, st.work_lit] {
        pay.extend_from_slice(&(n as u64).to_le_bytes());
    }
    pay.extend_from_slice(&st.ms.to_le_bytes());
    pay.extend_from_slice(&(st.by_kind.len() as u32).to_le_bytes());
    for (name, n) in &st.by_kind {
        pay.push(name.len() as u8);
        pay.extend_from_slice(name.as_bytes());
        pay.extend_from_slice(&(*n as u64).to_le_bytes());
    }
    pay.extend_from_slice(&(p.lights.len() as u64).to_le_bytes());
    pay.extend_from_slice(lights);
    pay.extend_from_slice(&(p.table.len() as u64).to_le_bytes());
    pay.extend_from_slice(table);
    let mut out = Vec::with_capacity(pay.len() + 56 + key.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(key.len() as u32).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&(pay.len() as u64).to_le_bytes());
    out.extend_from_slice(&Sha256::digest(&pay));
    out.extend_from_slice(&pay);
    out
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let s = self.b.get(self.at..end)?;
        self.at = end;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn count(&mut self) -> Option<usize> {
        usize::try_from(self.u64()?).ok()
    }
}

/// The placement in an entry's bytes, or None unless its magic, version,
/// key, length and payload digest all check.
pub fn decode(b: &[u8], key: &str) -> Option<Placement> {
    let mut r = Reader { b, at: 0 };
    if r.take(4)? != MAGIC || r.u32()? != VERSION {
        return None;
    }
    let key_len = r.u32()? as usize;
    if r.take(key_len)? != key.as_bytes() {
        return None;
    }
    let len = r.count()?;
    let digest = r.take(32)?;
    let pay = r.take(len)?;
    if r.at != b.len() || Sha256::digest(pay).as_slice() != digest {
        return None;
    }
    let mut r = Reader { b: pay, at: 0 };
    let mut n = [0usize; 9];
    for v in &mut n {
        *v = r.count()?;
    }
    let ms = f64::from_le_bytes(r.take(8)?.try_into().ok()?);
    let kinds = r.u32()? as usize;
    let mut by_kind = Vec::with_capacity(kinds.min(ShopKind::ALL.len()));
    for _ in 0..kinds {
        let name_len = r.take(1)?[0] as usize;
        let name = r.take(name_len)?;
        let kind = ShopKind::ALL.into_iter().find(|k| k.name().as_bytes() == name)?;
        by_kind.push((kind.name(), r.count()?));
    }
    let n_lights = r.count()?;
    let bytes = r.take(n_lights.checked_mul(std::mem::size_of::<GpuShopLight>())?)?;
    let mut lights = vec![GpuShopLight::default(); n_lights];
    bytemuck::cast_slice_mut::<GpuShopLight, u8>(&mut lights).copy_from_slice(bytes);
    let n_rows = r.count()?;
    let bytes = r.take(n_rows.checked_mul(16)?)?;
    let mut table = vec![[0u32; 4]; n_rows];
    bytemuck::cast_slice_mut::<[u32; 4], u8>(&mut table).copy_from_slice(bytes);
    if r.at != pay.len() || n[4] != lights.len() {
        return None;
    }
    let [planned, with_bays, bays, shops, lights_n, neon_lights, vacant, boarded, work_lit] = n;
    let stats = ShopStats { planned, with_bays, bays, shops, lights: lights_n, neon_lights, by_kind, vacant, boarded, work_lit, ms };
    Some(Placement { lights, table, stats })
}

/// The entry at `path` for `key`, or None (missing, unreadable or refused by `decode`).
pub fn read(path: &Path, key: &str) -> Option<Placement> {
    decode(&std::fs::read(path).ok()?, key)
}

/// Write the entry for `key` at `path`: whole into a file of this process
/// beside it, then renamed into place (a reader never sees part of one; of
/// two processes writing the same key, the same bytes win).
pub fn write(path: &Path, key: &str, p: &Placement) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let tmp = path.with_extension(format!("tmp{}-{nanos}", std::process::id()));
    std::fs::write(&tmp, encode(key, p))?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// The placement at `(level, neon)` over the planner's city `kc` (whose
/// inputs key is `kit_inputs_key`) and the kit set: read from the cache when
/// `cache` reads and holds an entry for its key, else placed on `threads`
/// threads (`shop_lights::build_with_fronts_and_neon`, the fronts as their
/// table) and written to the cache's folder. Read, its census `ms` is the
/// read's time (key and file) and the census is set as a placement sets it.
pub fn load_or_build(kc: &KitCity, set: &KitSet, kit_inputs_key: &str, level: u8, neon: bool, threads: usize, cache: &CacheUse) -> (Placement, Source) {
    let t = std::time::Instant::now();
    let entry = cache.dir.as_deref().map(|d| {
        let k = key(kit_inputs_key, set, level, neon);
        (path(d, &k), k)
    });
    if cache.read
        && let Some((p, k)) = &entry
        && let Some(mut hit) = read(p, k)
    {
        hit.stats.ms = t.elapsed().as_secs_f64() * 1e3;
        shop_lights::set_census(hit.stats.clone());
        return (hit, Source::Cache);
    }
    let (lights, fronts, stats) = shop_lights::build_with_fronts_and_neon(kc, set, level, neon, threads);
    let placed = Placement { lights, table: shop_lights::fronts_table(&fronts), stats };
    if let Some((p, k)) = &entry
        && let Err(e) = write(p, k, &placed)
    {
        eprintln!("shop lights: not cached at {}: {e}", p.display());
    }
    (placed, Source::Built)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::NO_GROUP;

    fn placement() -> Placement {
        let light = |i: u32| GpuShopLight {
            pos: [i as f32 * 1.5, 2.25, -(i as f32)],
            range: 7.0 + i as f32,
            colour: [1.2, 0.9, 0.6],
            candela: 310.5,
            dir: [0.0, -0.18, 0.98],
            area: 3.25,
            open: 7.5,
            span: 12.0,
            security: 0.1,
            kind: if i % 3 == 0 { shop_lights::SIGN_NEON_GPU_KIND } else { i % 10 },
        };
        let lights: Vec<GpuShopLight> = (0..37).map(light).collect();
        let stats = ShopStats {
            planned: 12,
            with_bays: 9,
            bays: 25,
            shops: 14,
            lights: lights.len(),
            neon_lights: 12,
            by_kind: vec![(ShopKind::Cafe.name(), 5), (ShopKind::Retail.name(), 9)],
            vacant: 2,
            boarded: 1,
            work_lit: 1,
            ms: 1234.5,
        };
        Placement { lights, table: (0..11u32).map(|i| [i, i * 7, u32::MAX - i, 0x8000_0001]).collect(), stats }
    }

    fn set(n: usize) -> KitSet {
        let mut s = KitSet {
            tiles: vec![],
            tile_of_key: Default::default(),
            building_group: vec![NO_GROUP; n],
            group_base: 3,
            groups: vec![],
            base_y: (0..n).map(|i| i as f32 * 0.25).collect(),
            palette_base: 0,
            palette: vec![],
            palette_index: Default::default(),
            palette_glass: vec![],
            buildings: 0,
            excluded: 0,
            streets: None,
        };
        s.building_group[1] = 3;
        s
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("eo-shop-light-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn an_entry_reads_back_as_written() {
        let p = placement();
        assert_eq!(decode(&encode("0123456789abcdef", &p), "0123456789abcdef"), Some(p.clone()));
        let dir = scratch("roundtrip");
        let file = path(&dir, "0123456789abcdef");
        assert_eq!(file, dir.join("shop-lights").join("0123456789abcdef.eosl"));
        write(&file, "0123456789abcdef", &p).unwrap();
        assert_eq!(read(&file, "0123456789abcdef"), Some(p));
        // nothing but the entry is left in the folder (the file it was written to was renamed)
        assert_eq!(std::fs::read_dir(dir.join("shop-lights")).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_damaged_or_foreign_entry_is_refused() {
        let p = placement();
        let good = encode("k1", &p);
        assert!(decode(&good, "k2").is_none(), "another key");
        assert!(decode(&good[..good.len() - 1], "k1").is_none(), "short");
        let mut long = good.clone();
        long.push(0);
        assert!(decode(&long, "k1").is_none(), "long");
        let mut flipped = good.clone();
        let last = flipped.len() - 5;
        flipped[last] ^= 0x10;
        assert!(decode(&flipped, "k1").is_none(), "payload changed");
        let mut old = good.clone();
        old[4..8].copy_from_slice(&(VERSION + 1).to_le_bytes());
        assert!(decode(&old, "k1").is_none(), "another version");
        assert!(decode(b"", "k1").is_none(), "empty");
        assert!(read(&scratch("missing").join("none.eosl"), "k1").is_none(), "missing");
    }

    #[test]
    fn the_key_follows_every_input() {
        let s = set(4);
        let k = key("kit-a", &s, 1, true);
        assert_eq!(k.len(), 16);
        assert_eq!(k, key("kit-a", &s, 1, true), "the same inputs, the same key");
        assert_ne!(k, key("kit-b", &s, 1, true), "the kit's inputs");
        assert_ne!(k, key("kit-a", &s, 2, true), "the level");
        assert_ne!(k, key("kit-a", &s, 1, false), "the neon lights");
        let mut moved = set(4);
        moved.base_y[2] += 0.5;
        assert_ne!(k, key("kit-a", &moved, 1, true), "a building's base");
        let mut regrouped = set(4);
        regrouped.building_group[2] = 4;
        assert_ne!(k, key("kit-a", &regrouped, 1, true), "a building's group");
        assert_ne!(k, key("kit-a", &set(5), 1, true), "the buildings");
    }
}
