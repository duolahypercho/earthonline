//! The joined structures on disk (stage A6, `build_joined`): a warm launch
//! reads the solved structures and the street built again with their joins
//! instead of solving them again (about 70 s on the whole city in the play
//! look, 2026-12-08: up to ten street rebuilds and regrades, eleven solves).
//! `--no-structures-cache` (eo-app) builds them afresh and still writes the
//! entry; `--no-cache` neither reads nor writes one.
//!
//! An entry is two files under `<cache>/structures/`:
//! - `<key>.bin`: the joins and landings the street was built again with
//!   (or none, when the structures asked for no joins and the first street
//!   stands), then the solved structures (`codec.rs`: chains, sweeps, tiles,
//!   indexes; the meshes are built again from them on asking), then a SHA-256
//!   of what came before it;
//! - `street-world/<key>.bin`: the joined street world, in eo-street's own
//!   street world cache encoding (`eo_street::world_cache`), read back on the
//!   first street world's inputs and these options.
//!
//! The key (`key`) is a digest of what the build reads:
//! - the first street world (`eo_street::world_cache::key` over its options,
//!   street city, plan, terrain and buildings, the street's switches, the
//!   standards tables and the street data it reads at run time, and the code
//!   the street build runs, `STREET_WORLD_SOURCE_HASH`);
//! - the city's roads (their ids, tags and points);
//! - the options (`--tunnels`), the ground and height scales and the eo-data
//!   switches the solve reads (the toll plaza, the Golden Gate's south landing);
//! - every command-line switch and environment variable named in this crate,
//!   eo-landmarks or eo-data that the run was given (build.rs scans their
//!   sources: a switch added later is in the key without being listed), but
//!   the start-up ones that change no output (`NOT_IN_KEY`);
//! - `SOURCE_HASH` (build.rs): this crate's and eo-landmarks' sources and
//!   compiled-in tables.
//!
//! No build or commit id: a change to another feature leaves the entry valid.
//! Each file is written whole beside its name and renamed into place. An entry
//! that is missing, short, of another format or key, or whose digest fails is
//! built again exactly as without the cache, and written.
//!
//! Per tile: the solved structures are city-wide indexes (chains, the deck
//! and clearance grids, bores) and per-chain sweeps, which every tile's mesh
//! reads; the per-tile part, the meshes, is not stored but built on asking,
//! tile by tile (about 0.3 s for all 620 tiles).

use crate::joins::{Joined, hand_over_loading, join_warm};
use crate::{StructureOptions, StructureWorld, codec};
use eo_data::City;
use eo_data::standards::CaStandards;
use eo_landmarks::LandmarksJs;
use eo_street::joins::{Rise, StructureJoins};
use eo_street::{BuildingIndex, StreetCity, StreetWorld};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

mod named {
    include!(concat!(env!("OUT_DIR"), "/switches.rs"));
}
pub use named::{NAMED_ARGS, NAMED_ENV};

/// The cache folder's stage directory.
pub const FOLDER: &str = "structures";
const MAGIC: &[u8; 8] = b"EOSTJN01";
/// The entry's layout: bump with any change to what `encode_entry` writes
/// (`codec.rs` changes reach the key through `SOURCE_HASH`).
pub const FORMAT: &str = "eo-structures-joined-v1";
/// Digest of this crate's and eo-landmarks' sources and tables (build.rs).
pub const SOURCE_HASH: &str = env!("STRUCTURES_SOURCE_HASH");

/// Named switches that change nothing the build makes: the start-up ones
/// (they change how fast, not what) and the caches' own.
pub const NOT_IN_KEY: &[&str] = &[
    "--cache",
    "--no-cache",
    "--no-structures-cache",
    "--no-first-solve-warm",
    "--first-solve-warm",
    "--no-join-warm",
    "--join-warm",
    "EO_NATIVE_CACHE",
];

/// Where the cache is and whether it is read.
#[derive(Clone, Debug, Default)]
pub struct CacheUse {
    /// The cache folder (None, `--no-cache`: nothing read or written).
    pub dir: Option<PathBuf>,
    /// Read an entry when there is one (false, `--no-structures-cache`:
    /// built afresh, and the entry written again).
    pub read: bool,
}

/// What `build_joined_cached` did.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// Read from the cache: the key, the read and the bytes.
    Hit { key_ms: f64, read_ms: f64, bytes: u64 },
    /// Built; the entry written (its bytes) or why not.
    Built { miss: Miss, key_ms: f64, build_ms: f64, write_ms: f64, wrote: Result<u64, String> },
    /// No cache folder: built as without the cache.
    Uncached,
}

/// Why an entry was not read.
#[derive(Clone, Debug, PartialEq)]
pub enum Miss {
    /// `--no-structures-cache`.
    Forced,
    /// No entry for the key.
    Absent,
    /// An entry that is not this format and key, or does not read whole.
    Unreadable(String),
}

/// The named switches (`NAMED_ARGS`, `NAMED_ENV`) this run was given, as the
/// key takes them: each switch (`--x` or `--x=v`) with the value after it
/// when that is not itself a switch, then each variable that is set.
pub fn switch_values(args: &[String]) -> Vec<String> {
    let mut out = vec![];
    let named = |a: &str| {
        let name = a.split('=').next().unwrap_or(a);
        NAMED_ARGS.contains(&name) && !NOT_IN_KEY.contains(&name)
    };
    for (i, a) in args.iter().enumerate() {
        if !named(a) {
            continue;
        }
        out.push(a.clone());
        if !a.contains('=') && let Some(v) = args.get(i + 1).filter(|v| !v.starts_with("--")) {
            out.push(v.clone());
        }
    }
    for name in NAMED_ENV.iter().filter(|n| !NOT_IN_KEY.contains(n)) {
        if let Ok(v) = std::env::var(name) {
            out.push(format!("{name}={v}"));
        }
    }
    out
}

fn put(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// The cache key of `build_joined(streets, city, _, _, options)` (the
/// standards reach it through the street's key and `SOURCE_HASH`; the
/// landmark tables through `SOURCE_HASH` as built and `eo_data::tables::digest`
/// as this run reads them, since an edited table is read live without a
/// build): 64 hex digits.
pub fn key(streets: &StreetWorld, city: &City, options: StructureOptions) -> String {
    key_with_sections(streets, city, options, false)
}

/// `key`, and whether the build is handed the Phase I topology's sections
/// (`build_joined_with_sections`, `--streetscape`): with them, a key of its own
/// (without them, `key`'s).
pub fn key_with_sections(streets: &StreetWorld, city: &City, options: StructureOptions, sections: bool) -> String {
    let mut h = Sha256::new();
    if sections {
        put(&mut h, b"streetscape-section-source-v1");
    }
    put(&mut h, FORMAT.as_bytes());
    put(&mut h, SOURCE_HASH.as_bytes());
    put(&mut h, eo_data::tables::digest().as_bytes());
    put(&mut h, eo_street::world_cache::STREET_WORLD_SOURCE_HASH.as_bytes());
    let street = eo_street::world_cache::key(&streets.o, &streets.city, &streets.plan, &streets.terrain, &streets.buildings);
    put(&mut h, street.as_bytes());
    h.update((city.roads.len() as u64).to_le_bytes());
    for r in &city.roads {
        let eo_data::Road { id, name, highway, lanes, maxspeed, bridge, tunnel, layer, points, points64 } = r;
        for s in [id, name, highway, maxspeed] {
            put(&mut h, s.as_bytes());
        }
        h.update(lanes.to_le_bytes());
        h.update([u8::from(*bridge), u8::from(*tunnel)]);
        h.update(layer.to_le_bytes());
        h.update((points.len() as u64).to_le_bytes());
        for p in points {
            h.update(p[0].to_le_bytes());
            h.update(p[1].to_le_bytes());
        }
        h.update((points64.len() as u64).to_le_bytes());
        for p in points64 {
            h.update(p[0].to_le_bytes());
            h.update(p[1].to_le_bytes());
        }
    }
    let StructureOptions { tunnels } = options;
    h.update([u8::from(tunnels)]);
    for v in [eo_data::groundscale::scale(), eo_data::groundscale::height_scale()] {
        h.update(v.to_le_bytes());
    }
    h.update([u8::from(eo_data::toll_plaza::enabled()), u8::from(eo_data::bridge_survey::gate_south_landing_enabled())]);
    let args: Vec<String> = std::env::args().skip(1).collect();
    for v in switch_values(&args) {
        put(&mut h, v.as_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn entry_path(dir: &Path, key: &str) -> PathBuf {
    dir.join(FOLDER).join(format!("{key}.bin"))
}

/// Where the joined street world's half of the entry goes (eo-street's
/// `world_cache::entry_path` under this stage's folder).
fn street_dir(dir: &Path) -> PathBuf {
    dir.join(FOLDER)
}

/// The joins and landings the street was built again with: None when the
/// first street world stands.
type StreetJoins = Option<(Option<Arc<StructureJoins>>, Vec<([f64; 2], Rise)>)>;

fn encode_entry(key: &str, joins: &StreetJoins, w: &StructureWorld) -> Vec<u8> {
    use codec::Codec;
    let mut b = Vec::with_capacity(64 << 20);
    b.extend_from_slice(MAGIC);
    FORMAT.to_string().enc(&mut b);
    key.to_string().enc(&mut b);
    let start = b.len();
    joins.enc(&mut b);
    w.enc(&mut b);
    let digest = Sha256::digest(&b[start..]);
    b.extend_from_slice(&digest);
    b
}

fn decode_entry(key: &str, b: &[u8]) -> Result<(StreetJoins, StructureWorld), String> {
    use codec::{Codec, Dec};
    let d = &mut Dec::new(b);
    let head = (|| -> Result<bool, codec::Bad> { Ok(d.take(8)? == MAGIC && String::dec(d)? == FORMAT && String::dec(d)? == key) })();
    if !head.map_err(|e| e.to_string())? {
        return Err("another format or key".into());
    }
    let start = d.pos();
    let body = b.get(start..b.len().checked_sub(32).ok_or("short")?).ok_or("short")?;
    if Sha256::digest(body)[..] != b[b.len() - 32..] {
        return Err("digest".into());
    }
    let d = &mut Dec::new(body);
    let joins = StreetJoins::dec(d).map_err(|e| e.to_string())?;
    let w = StructureWorld::dec(d).map_err(|e| e.to_string())?;
    if !d.at_end() {
        return Err("bytes left over".into());
    }
    Ok((joins, w))
}

fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp{}-{:?}", std::process::id(), std::thread::current().id()).replace(['(', ')'], ""));
    std::fs::write(&tmp, bytes).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// The options the joined street world was built with: the first street
/// world's, with the joins and landings, the streetscape as given.
fn joined_options(first: &StreetWorld, joins: Option<Arc<StructureJoins>>, landings: Vec<([f64; 2], Rise)>, streetscape: bool) -> eo_street::StreetOptions {
    let mut o = first.o.clone().with_structures(joins);
    o.landings = landings;
    o.streetscape = streetscape;
    o
}

fn street_inputs(first: &StreetWorld, o: eo_street::StreetOptions) -> eo_street::world_cache::Inputs {
    let c = &first.city;
    let city = StreetCity { segments: c.segments.clone(), intersections: c.intersections.clone(), crossings: c.crossings.clone(), crossing_nodes: c.crossing_nodes.clone(), continental: c.continental.clone() };
    (o, city, first.terrain.clone(), BuildingIndex::new(first.buildings.rings.clone()))
}

/// Read the entry for `key` over the first street world `first`: the joined
/// structures as `build_joined` left them, and the entry's size in bytes.
pub fn read(dir: &Path, key: &str, first: &StreetWorld) -> Result<(Joined, u64), Miss> {
    let path = entry_path(dir, key);
    let Ok(bytes) = std::fs::read(&path) else { return Err(Miss::Absent) };
    let (joins, w) = decode_entry(key, &bytes).map_err(Miss::Unreadable)?;
    let mut total = bytes.len() as u64;
    let streets = match joins {
        None => None,
        Some((joins, landings)) => {
            let want_streetscape = first.o.streetscape;
            let mut inputs = Some(street_inputs(first, joined_options(first, joins, landings, false)));
            let mut s = eo_street::world_cache::load(&street_dir(dir), key, &mut inputs).map_err(|m| match m {
                eo_street::world_cache::Miss::Absent => Miss::Absent,
                m => Miss::Unreadable(format!("joined street: {m:?}")),
            })?;
            total += std::fs::metadata(eo_street::world_cache::entry_path(&street_dir(dir), key)).map_or(0, |m| m.len());
            // as `build_joined` leaves it: the structures' openings, the streetscape, the tile caches' budgets.
            if !w.tiles.openings.is_empty() {
                s.set_road_openings(w.tiles.openings.clone());
            }
            if let Some(profile) = w.fillmore_bridge_deck_profile() {
                s.set_fillmore_bridge_deck(Some(Arc::new(profile)));
            }
            if want_streetscape {
                // the Phase I topology the first street world holds, carried over, not built again
                s.copy_streetscape_topology_from(first);
                s.set_streetscape(true);
            }
            if hand_over_loading() && join_warm() {
                s.set_tile_caches_loading(true);
            }
            Some(s)
        }
    };
    Ok((Joined { streets, structures: w, phases: vec![] }, total))
}

/// Write the entry for `key`: the joined street world first, then the
/// structures (whose file a read looks for first).
fn store(dir: &Path, key: &str, first: &StreetWorld, j: &Joined) -> Result<u64, String> {
    let joins: StreetJoins = j.streets.as_ref().map(|s| (s.o.structures.clone(), s.o.landings.clone()));
    let mut total = 0;
    if let Some(s) = &j.streets {
        // the options a read rebuilds must be the ones the world has, or the entry is not written.
        let o = joined_options(first, s.o.structures.clone(), s.o.landings.clone(), s.o.streetscape);
        if format!("{o:?}") != format!("{:?}", s.o) {
            return Err("the joined street's options are not the first's with the joins and landings".into());
        }
        total += eo_street::world_cache::store(&street_dir(dir), key, s).map_err(|e| e.to_string())?;
    }
    let bytes = encode_entry(key, &joins, &j.structures);
    write_whole(&entry_path(dir, key), &bytes).map_err(|e| e.to_string())?;
    Ok(total + bytes.len() as u64)
}

impl Outcome {
    /// The `startup:` line of a hit and the `structures cache:` line of either.
    pub fn log(&self) {
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        match self {
            Outcome::Hit { key_ms, read_ms, bytes } => {
                eprintln!("startup: structures and their street joins from the cache in {:.0} ms", key_ms + read_ms);
                eprintln!("structures cache: hit (key {key_ms:.0} ms, read {read_ms:.0} ms, {:.0} MiB)", mib(*bytes));
            }
            Outcome::Built { miss, key_ms, build_ms, write_ms, wrote } => {
                let why = match miss {
                    Miss::Forced => "rebuilt (--no-structures-cache)".to_string(),
                    Miss::Absent => "no entry".to_string(),
                    Miss::Unreadable(e) => format!("unreadable entry ({e})"),
                };
                let wrote = match wrote {
                    Ok(b) => format!("wrote {:.0} MiB", mib(*b)),
                    Err(e) => format!("not written ({e})"),
                };
                eprintln!("structures cache: {why}; built in {build_ms:.0} ms (key {key_ms:.0} ms), {wrote} in {write_ms:.0} ms");
            }
            Outcome::Uncached => {}
        }
    }
}

/// `build_joined`, read from the cache folder when it holds the joined
/// structures for these inputs, else built and written there (`cache`).
pub fn build_joined_cached(
    streets: &StreetWorld,
    city: &City,
    standards: &CaStandards,
    landmarks: &LandmarksJs,
    options: StructureOptions,
    cache: &CacheUse,
) -> anyhow::Result<(Joined, Outcome)> {
    build_joined_cached_with_sections(streets, city, standards, landmarks, options, None, cache)
}

/// `build_joined_with_sections` (`--streetscape`: the Phase I topology's sections handed to the
/// solve), read from the cache folder when it holds the joined structures for these inputs,
/// else built and written there (`cache`). An entry built with a section source has its own key
/// (`key_with_sections`); without one, the key is `build_joined_cached`'s.
pub fn build_joined_cached_with_sections(
    streets: &StreetWorld,
    city: &City,
    standards: &CaStandards,
    landmarks: &LandmarksJs,
    options: StructureOptions,
    section_source: Option<&dyn crate::streetscape_input::StructureSectionSource>,
    cache: &CacheUse,
) -> anyhow::Result<(Joined, Outcome)> {
    let Some(dir) = cache.dir.as_deref() else {
        return Ok((crate::build_joined_with_sections(streets, city, standards, landmarks, options, section_source)?, Outcome::Uncached));
    };
    let t = Instant::now();
    let key = key_with_sections(streets, city, options, section_source.is_some());
    let key_ms = t.elapsed().as_secs_f64() * 1e3;
    let miss = if cache.read {
        let t = Instant::now();
        match read(dir, &key, streets) {
            Ok((mut j, bytes)) => {
                let read_ms = t.elapsed().as_secs_f64() * 1e3;
                j.phases = vec![("cache key", key_ms, 1), ("cache read", read_ms, 1)];
                return Ok((j, Outcome::Hit { key_ms, read_ms, bytes }));
            }
            Err(m) => m,
        }
    } else {
        Miss::Forced
    };
    let t = Instant::now();
    let mut j = crate::build_joined_with_sections(streets, city, standards, landmarks, options, section_source)?;
    let build_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let wrote = store(dir, &key, streets, &j);
    let write_ms = t.elapsed().as_secs_f64() * 1e3;
    j.phases.push(("cache write", write_ms, 1));
    Ok((j, Outcome::Built { miss, key_ms, build_ms, write_ms, wrote }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        switch_values(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>()).into_iter().filter(|s| !s.starts_with("EO_")).collect()
    }

    /// The key takes the named switches the run was given, with their values,
    /// and not the start-up ones or other programs' arguments.
    #[test]
    fn the_key_takes_the_named_switches_and_their_values() {
        for s in ["--highway-rock-clearance", "--joined-road-decks", "--east-span-shoulders", "--ground-scale", "--no-distant-road-surfaces"] {
            assert!(NAMED_ARGS.contains(&s), "{s} is read by the build and named in its sources");
        }
        assert_eq!(v(&["--joined-road-decks", "--bench", "--ground-scale", "1.25", "--play-look"]), ["--joined-road-decks", "--ground-scale", "1.25"]);
        assert_eq!(v(&["--ground-scale=1.25"]), ["--ground-scale=1.25"]);
        assert_eq!(v(&["--joined-road-decks", "--highway-rock-clearance"]), ["--joined-road-decks", "--highway-rock-clearance"]);
        for s in NOT_IN_KEY.iter().filter(|s| s.starts_with("--")) {
            assert!(v(&[s, "x"]).is_empty(), "{s} changes no output");
        }
        assert!(NAMED_ENV.contains(&"EO_GOLDEN_GATE_SURFACES"));
    }

    /// An entry written for a deck over a street reads back as the joined
    /// street and structures written: the structures' bytes, the street's
    /// options and every tile's meshes; a flipped byte, a cut file or another
    /// key is a miss, never a different world.
    #[test]
    fn a_joined_deck_reads_back_from_the_cache_as_written() {
        use crate::synthetic::{deck_over_street, solve, standards};
        let c = deck_over_street();
        let options = StructureOptions::default();
        let probe = solve(&c, vec![], options);
        let joined = crate::rebuild_streets(&c.streets, probe.street_joins(&c.streets));
        let case2 = crate::synthetic::Case { streets: joined, roads: c.roads.clone() };
        let mut w = solve(&case2, vec![], options);
        let ca = standards();
        let lane = ca.metric("travel-lane-width-state-highway-min").unwrap();
        w.attach_meshes(&case2.streets, &ca, &|_| lane).unwrap();
        let j = Joined { streets: Some(case2.streets), structures: w, phases: vec![] };

        let dir = std::env::temp_dir().join(format!("eo-structures-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let wrote = store(&dir, "k", &c.streets, &j).expect("written");
        let (back, bytes_read) = read(&dir, "k", &c.streets).ok().expect("read back");
        assert_eq!(wrote, bytes_read);
        assert!(crate::codec::encode(&back.structures) == crate::codec::encode(&j.structures), "the structures' bytes");
        let (a, b) = (j.streets.as_ref().unwrap(), back.streets.as_ref().unwrap());
        assert_eq!(format!("{:?}", a.o), format!("{:?}", b.o));
        let keys = a.tile_keys();
        assert!(!keys.is_empty() && keys == b.tile_keys());
        for k in keys {
            assert_eq!(format!("{:?}", a.tile_mesh(k)), format!("{:?}", b.tile_mesh(k)), "tile {k:?}");
            assert_eq!(format!("{:?}", a.far_tile_mesh(k)), format!("{:?}", b.far_tile_mesh(k)), "far tile {k:?}");
        }
        assert!(matches!(read(&dir, "other", &c.streets), Err(Miss::Absent)));
        let path = entry_path(&dir, "k");
        let bytes = std::fs::read(&path).unwrap();
        let mut flipped = bytes.clone();
        flipped[bytes.len() / 2] ^= 1;
        std::fs::write(&path, &flipped).unwrap();
        assert!(matches!(read(&dir, "k", &c.streets), Err(Miss::Unreadable(_))));
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(matches!(read(&dir, "k", &c.streets), Err(Miss::Unreadable(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
