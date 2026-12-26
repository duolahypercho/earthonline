//! (`--furnished-rooms`) The lived-in rooms behind windows: eight homes, eight offices, two lobbies
//! and six shops, each drawn from scanned furniture under its own lamps and baked to the walls and
//! cards of the room atlas (interiors.rs), at twice its detail.
//!
//! `scripts/assets/build-furnished-rooms.py` bakes them and `scripts/assets/pack-furnished-rooms.py`
//! puts them in `external/furnished-rooms/` (git-ignored, not filled by `scripts/setup-assets.py`)
//! and writes the manifest. They are checked against it, packed for the GPU once, and kept in
//! `native/cache/rooms/furnished-v1.bin`. Without the folder the rooms stay as they were.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::LazyLock;

use crate::interiors::{HYBRID_ATLAS_ROOMS, HybridRoomAtlas, HybridRoomsManifest, hex_lower, load_atlas_set};

/// Written by the packing script: the rooms, their sizes and every picture's SHA-256.
pub const MANIFEST_JSON: &str = include_str!("../../assets/furnished-rooms-manifest.json");
/// The folder the pictures are read from.
pub const SET: eo_data::external::Set = eo_data::external::Set { env: "EO_FURNISHED_ROOMS_ROOT", dir: "furnished-rooms" };
pub const SCHEMA: &str = "earthonline-furnished-rooms-v1";
/// A layer's side in pixels: 512 to a wall.
pub const RES: u32 = 1024;

/// One room as it was built.
#[derive(Clone, Debug, Deserialize)]
pub struct Room {
    /// Its place in the atlas: 0..8 offices, 8..16 homes, 16..18 lobbies, 18..24 shops.
    pub room: u32,
    pub name: String,
    /// Metres across the window wall, up, and into the building.
    pub size: [f32; 3],
    /// Its lamps' mean light on the back, left and right wall, the ceiling and the floor, over the
    /// whole room's mean, and that mean in the bake's own units.
    pub light: [f32; 5],
    pub mean: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub rooms: Vec<Room>,
    #[serde(flatten)]
    pub set: HybridRoomsManifest,
}

impl Manifest {
    pub fn parse(json: &str) -> Result<Manifest> {
        let m: Manifest = serde_json::from_str(json).context("furnished rooms: manifest")?;
        if m.schema != SCHEMA {
            bail!("furnished rooms: schema {:?}, not {SCHEMA:?}", m.schema);
        }
        if m.rooms.is_empty() && m.set.atlas_files.is_empty() {
            return Ok(m); // (not baked yet)
        }
        if m.rooms.len() != HYBRID_ATLAS_ROOMS as usize || m.rooms.iter().enumerate().any(|(i, r)| r.room as usize != i) {
            bail!("furnished rooms: the manifest does not list rooms 0..{HYBRID_ATLAS_ROOMS} in order");
        }
        if let Some(r) = m.rooms.iter().find(|r| !(r.size.iter().all(|x| (2.0..=20.0).contains(x)))) {
            bail!("furnished rooms: {} is {:?} m", r.name, r.size);
        }
        if let Some(r) = m.rooms.iter().find(|r| !(r.mean > 0.0 && r.light.iter().all(|x| (0.01..=20.0).contains(x)))) {
            bail!("furnished rooms: {} has no light, {:?} of {}", r.name, r.light, r.mean);
        }
        Ok(m)
    }
}

/// The checked-in manifest (no rooms until the script has packed them).
pub fn manifest() -> &'static Manifest {
    static MAN: LazyLock<Manifest> = LazyLock::new(|| Manifest::parse(MANIFEST_JSON).expect("native/assets/furnished-rooms-manifest.json"));
    &MAN
}

/// The folder with the pictures, where they are baked and every one is there at its size.
pub fn folder() -> Option<std::path::PathBuf> {
    let root = SET.root()?;
    let files = &manifest().set.atlas_files;
    let there = |f: &crate::interiors::HybridAtlasFileEntry| std::fs::metadata(root.join(&f.path)).is_ok_and(|m| m.len() == f.bytes);
    (!files.is_empty() && files.iter().all(there)).then_some(root)
}

/// The rooms packed as the atlas's layers. None without a baked set in its folder; an error where a
/// picture is not the one the manifest names.
pub fn load_cached(cache_dir: Option<&Path>, bc7: bool) -> Result<Option<HybridRoomAtlas>> {
    let Some(root) = folder() else { return Ok(None) };
    let digest: [u8; 32] = Sha256::digest(MANIFEST_JSON.as_bytes()).into();
    let cache = cache_dir.map(|d| d.join("rooms").join(if bc7 { "furnished-v1.bin" } else { "furnished-v1-rgba8.bin" }));
    load_atlas_set(&root, &manifest().set, (digest, hex_lower(&digest)), RES, cache, bc7).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_lists_every_room_with_its_size_or_none() {
        let with = |rooms: Vec<serde_json::Value>| {
            Manifest::parse(&serde_json::json!({"schema": SCHEMA, "version": 1, "rooms": rooms, "atlas": {"rooms": 24, "layer_size": RES, "quadrant_size": RES / 2}, "atlas_files": []}).to_string())
        };
        let room = |i: u32, w: f64| serde_json::json!({"room": i, "name": "a room", "size": [w, 2.85, 4.1], "light": [1.0, 0.9, 0.9, 1.4, 0.7], "mean": 0.4});
        assert!(with(vec![]).is_ok());
        assert!(with((0..24).map(|i| room(i, 3.4)).collect()).is_ok());
        assert!(with((0..23).map(|i| room(i, 3.4)).collect()).is_err(), "a room is missing");
        assert!(with((0..24).map(|i| room(i, if i == 9 { 340.0 } else { 3.4 })).collect()).is_err(), "centimetres");
    }

    /// The pictures on this machine are the manifest's, and pack to layers of the size named.
    #[test]
    fn the_baked_rooms_load_if_present() {
        let Some(a) = load_cached(Some(&crate::default_cache_dir()), true).expect("the furnished rooms") else { return };
        assert_eq!([a.rooms, a.layers, a.res, a.mips], [24, 48, RES, 8]);
        println!("{:.1} MB, {:.0} ms, from the cache: {}", a.total_bytes() as f64 / 1048576.0, a.ms, a.from_cache);
    }
}
