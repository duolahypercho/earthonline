//! The lawn blades' chunks on disk (`LawnBladesData`): a warm launch reads the
//! park lawn chunks, their hardscape masks and the park tree rings instead of
//! extracting them from the static scene again (3.2 to 4.6 s on the render
//! thread in the play look, 2026-12-08, inside `Renderer::new`).
//! `--no-lawn-blades-cache` (eo-app) builds them afresh and still writes the
//! entry; `--no-cache` neither reads nor writes one.
//!
//! `<cache>/lawn-blades/<key>.bin`: the data field by field (the arrays as
//! their bytes), then a SHA-256 of what came before it.
//!
//! The key (`key`) is a digest of what the build reads:
//! - what it reads of the static scene it is handed (`scene_digest`, on every
//!   core): the terrain chunks the lawn is cut from, and the hardscape objects
//!   that mask it with the corners of their triangles, whatever built them;
//!   not the objects it skips (the sea, blended and far landmark pieces, and
//!   under the photoreal masks the far street strips), nor where anything
//!   sits in the buffers, so other geometry added or packed differently keeps
//!   the key;
//! - the ground cover (eo-landmarks `GroundCover::digest`, the greens as
//!   loaded) and whether the lawn is the tended one (`--turf-sward`), with the
//!   park's open-lawn map when the park build installed one (eo-landmarks
//!   `park_verge_life::SwardMap::digest`), and for the tufts beside the sward
//!   (`tufts_beside_sward`) the same map (`--no-sward-park-map`: neither, the key as before);
//! - the switches the build reads: the photoreal lawn's masks
//!   (`--lawn-photoreal`), the vegetation switches, Dolores' foliage and its
//!   palm records (`--no-dolores-palm-records`; the park tree rings), the
//!   ground scale;
//! - `SOURCE_HASH` (build.rs): lawn_blades.rs, this file, the sward's, the
//!   scene's layout (scene.rs), eo-landmarks' sources and tables, eo-data's
//!   ground scale.
//!
//! No build or commit id. An entry that is missing, short, of another format
//! or key, or whose digest fails is built again exactly as without the cache,
//! and written.
//!
//! One file, not one a chunk: the renderer uploads every chunk at once
//! (`LawnBladesGpu::from_data`), and the grid of chunk slots spans the scene.

use super::{LawnBladesData, LbVert};
use crate::scene::{GpuObject, Vertex};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

/// The cache folder's stage directory.
pub const FOLDER: &str = "lawn-blades";
const MAGIC: &[u8; 8] = b"EOLAWN01";
/// The entry's layout: bump with any change to `encode`.
pub const FORMAT: &str = "eo-lawn-blades-v1";
/// Digest of the build's sources (build.rs).
pub const SOURCE_HASH: &str = env!("LAWN_BLADES_SOURCE_HASH");

/// Where the cache is and whether it is read.
#[derive(Clone, Debug, Default)]
pub struct CacheUse {
    /// The cache folder (None: nothing read or written).
    pub dir: Option<PathBuf>,
    /// Read an entry when there is one (false: built afresh, and written again).
    pub read: bool,
}

static USE: Mutex<Option<CacheUse>> = Mutex::new(None);

/// Set where the lawn's chunks are cached (eo-app, at start-up); unset, the
/// build reads and writes nothing (tests, other hosts).
pub fn set_cache(c: CacheUse) {
    *USE.lock().unwrap() = Some(c);
}

fn cache_use() -> Option<CacheUse> {
    USE.lock().unwrap().clone().filter(|c| c.dir.is_some())
}

/// Keep terrain in submission order: later patches can replace earlier chunks.
/// Pass C only ORs mask bits, so the ordering of its objects and triangles
/// cannot change the result. Hash their inputs independently of draw order,
/// vertex packing, material slots and LOD group allocation.
fn scene_digest(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], photoreal: bool) -> [u8; 32] {
    #[derive(Clone, Copy)]
    enum Input {
        Terrain([u8; 32]),
        Hardscape([u8; 32]),
    }
    let one = |o: &GpuObject| -> Option<Input> {
        if super::reads_as_terrain(o, vertices.len()) {
            let bv = o.base_vertex as usize;
            let bytes = bytemuck::cast_slice::<_, u8>(&vertices[bv..bv + super::CHUNK_VERTS]);
            return Some(Input::Terrain(Sha256::digest(bytes).into()));
        }
        if !super::reads_as_hardscape(o, photoreal) {
            return None;
        }
        let first = (o.first_index as usize).min(indices.len());
        let end = first.saturating_add(o.index_count as usize).min(indices.len());
        let corner = |ix: u32| {
            let v = usize::try_from(o.base_vertex as i64 + ix as i64).ok()?;
            Some(vertices.get(v)?.pos.map(f32::to_bits))
        };
        let mut triangles = Vec::with_capacity((end - first) / 3);
        for t in indices[first..end].chunks_exact(3) {
            // Pass C skips incomplete or invalid triangles. Preserve corner order
            // within each triangle for the floating-point height and edge tests.
            if let (Some(a), Some(b), Some(c)) = (corner(t[0]), corner(t[1]), corner(t[2])) {
                triangles.push([a, b, c]);
            }
        }
        if triangles.is_empty() {
            return None;
        }
        triangles.sort_unstable();
        let mut h = Sha256::new();
        h.update(o.object_kind().to_le_bytes());
        for v in [o.min[0], o.min[2], o.max[0], o.max[2]] {
            h.update(v.to_le_bytes());
        }
        h.update(bytemuck::cast_slice::<_, u8>(&triangles));
        Some(Input::Hardscape(h.finalize().into()))
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
    let per = objects.len().div_ceil(threads).max(1);
    let mut sums = vec![None; objects.len()];
    std::thread::scope(|s| {
        for (part, out) in objects.chunks(per).zip(sums.chunks_mut(per)) {
            let one = &one;
            s.spawn(move || {
                for (o, sum) in part.iter().zip(out) {
                    *sum = one(o);
                }
            });
        }
    });
    let mut h = Sha256::new();
    let mut masks = Vec::new();
    for sum in sums.into_iter().flatten() {
        match sum {
            Input::Terrain(t) => h.update(t),
            Input::Hardscape(m) => masks.push(m),
        }
    }
    masks.sort_unstable();
    h.update(bytemuck::cast_slice::<_, u8>(&masks));
    h.update((masks.len() as u64).to_le_bytes());
    h.finalize().into()
}

/// The cache key of the lawn built from this scene (`LawnBladesData::build_with`): 64 hex digits.
pub fn key(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], tended: bool, cover: Option<&eo_landmarks::ground_cover::GroundCover>) -> String {
    let mut h = Sha256::new();
    for s in [FORMAT, SOURCE_HASH] {
        h.update((s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    h.update(scene_digest(objects, vertices, indices, super::photoreal_masks(tended)));
    h.update(cover.map_or([0xff; 9], |c| {
        let mut b = [1u8; 9];
        b[1..].copy_from_slice(&c.digest().to_le_bytes());
        b
    }));
    let veg = format!("{:?}", eo_landmarks::vegetation::switches());
    h.update((veg.len() as u64).to_le_bytes());
    h.update(veg.as_bytes());
    h.update([
        u8::from(tended),
        u8::from(super::sward::lawn_photoreal_enabled()),
        u8::from(eo_landmarks::vegetation::dolores_foliage()),
    ]);
    // (the Dolores palm rows' kinds and sizes set their ground rings, lawn_blades.rs pass D;
    // off: the key as before)
    if eo_landmarks::vegetation::dolores_palm_records() {
        h.update(b"dolores-palm-records-v1");
    }
    // (the sward's lawn map with the park's surveyed open lawn, `GroundCover::sward_lawn_at`;
    // `--no-sward-park-map`, no park or not the sward: the key as before)
    if tended
        && cover.is_some()
        && let Some(m) = eo_landmarks::park_verge_life::sward_map()
    {
        h.update(b"sward-park-map-v1");
        h.update(m.digest().to_le_bytes());
    }
    // (the tufts beside the sward: the grass it leaves, `lawn_blades.rs` `tufts_beside_sward`)
    if !tended && cover.is_some() && super::tufts_beside_sward() {
        h.update(b"tufts-beside-sward-v1");
        h.update(eo_landmarks::park_verge_life::sward_map().map_or(0, |m| m.digest()).to_le_bytes());
    }
    // (`--corridor-grass`: citywide hillside verges, steep banks & subway pit masks)
    if eo_landmarks::ground_cover::corridor_grass() {
        h.update(b"corridor-grass-v4");
        // Pass C also masks station openings when the subway is enabled.
        h.update([u8::from(eo_landmarks::features::subway())]);
    }
    // (`--clump-sward`, unless `--no-sward-park-map`: Golden Gate Park's surveyed open lawn joins the 3D clump sward)
    if !tended && cover.is_some() && super::clump_sward_enabled() && eo_landmarks::park_verge_life::sward_park_map() {
        h.update(b"clump-sward-park-map-v1");
        h.update(eo_landmarks::park_verge_life::sward_map().map_or(0, |m| m.digest()).to_le_bytes());
    }
    h.update(eo_data::groundscale::scale().to_le_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn entry_path(dir: &Path, key: &str) -> PathBuf {
    dir.join(FOLDER).join(format!("{key}.bin"))
}

fn put_bytes(b: &mut Vec<u8>, bytes: &[u8]) {
    b.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    b.extend_from_slice(bytes);
}

/// The entry's bytes: the header, the data (or none: the scene has no lawn), its digest.
fn encode(key: &str, d: Option<&LawnBladesData>) -> Vec<u8> {
    let mut b = Vec::with_capacity(d.map_or(0, |d| d.verts.len() * std::mem::size_of::<LbVert>() + (d.mask.len() + d.grid.len() + d.wall_mask.len() + d.ov_data.len()) * 4) + 4096);
    b.extend_from_slice(MAGIC);
    put_bytes(&mut b, FORMAT.as_bytes());
    put_bytes(&mut b, key.as_bytes());
    let start = b.len();
    match d {
        None => b.push(0),
        Some(d) => {
            b.push(1);
            let LawnBladesData { origin_x, origin_z, chunk_m, step_m, grid_w, grid_h, grid, verts, mask, mask_side, wall_mask, ov_slots, ov_data, trees, chunk_count } = d;
            for v in [origin_x, origin_z, chunk_m, step_m] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            for v in [grid_w, grid_h, chunk_count] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&(*mask_side as u64).to_le_bytes());
            put_bytes(&mut b, bytemuck::cast_slice(grid));
            put_bytes(&mut b, bytemuck::cast_slice(verts));
            put_bytes(&mut b, bytemuck::cast_slice(mask));
            put_bytes(&mut b, bytemuck::cast_slice(wall_mask));
            put_bytes(&mut b, bytemuck::cast_slice(ov_slots));
            put_bytes(&mut b, bytemuck::cast_slice(ov_data));
            put_bytes(&mut b, bytemuck::cast_slice(trees));
        }
    }
    let sum = Sha256::digest(&b[start..]);
    b.extend_from_slice(&sum);
    b
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len())?;
        let s = &self.b[self.at..end];
        self.at = end;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = usize::try_from(self.u64()?).ok()?;
        self.take(n)
    }
    /// An array of `T` from its bytes (copied: the entry's bytes need not be aligned).
    fn vec<T: bytemuck::Pod>(&mut self) -> Option<Vec<T>> {
        let b = self.bytes()?;
        let size = std::mem::size_of::<T>();
        if b.len() % size != 0 {
            return None;
        }
        let mut v = vec![T::zeroed(); b.len() / size];
        bytemuck::cast_slice_mut::<T, u8>(&mut v).copy_from_slice(b);
        Some(v)
    }
}

/// The data an entry holds (None inside: the scene has no lawn).
fn decode(key: &str, b: &[u8]) -> Result<Option<LawnBladesData>, &'static str> {
    let r = &mut Reader { b, at: 0 };
    if r.take(8) != Some(MAGIC) || r.bytes() != Some(FORMAT.as_bytes()) || r.bytes() != Some(key.as_bytes()) {
        return Err("another format or key");
    }
    let body = b.get(r.at..b.len().checked_sub(32).ok_or("short")?).ok_or("short")?;
    if Sha256::digest(body)[..] != b[b.len() - 32..] {
        return Err("digest");
    }
    let r = &mut Reader { b: body, at: 0 };
    let d = (|| -> Option<Option<LawnBladesData>> {
        match r.take(1)?[0] {
            0 => Some(None),
            1 => {
                let (origin_x, origin_z, chunk_m, step_m) = (r.f32()?, r.f32()?, r.f32()?, r.f32()?);
                let (grid_w, grid_h, chunk_count) = (r.u32()?, r.u32()?, r.u32()?);
                let mask_side = usize::try_from(r.u64()?).ok()?;
                let (grid, verts, mask, wall_mask, ov_slots, ov_data, trees) = (r.vec()?, r.vec()?, r.vec()?, r.vec()?, r.vec()?, r.vec()?, r.vec()?);
                Some(Some(LawnBladesData { origin_x, origin_z, chunk_m, step_m, grid_w, grid_h, grid, verts, mask, mask_side, wall_mask, ov_slots, ov_data, trees, chunk_count }))
            }
            _ => None,
        }
    })()
    .ok_or("does not read whole")?;
    if r.at != body.len() {
        return Err("bytes left over");
    }
    Ok(d)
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

/// `build`'s lawn, read from the cache when one is set (`set_cache`) and
/// holds it for this scene, else built (`build`) and written there.
pub(super) fn load_or_build(
    objects: &[GpuObject],
    vertices: &[Vertex],
    indices: &[u32],
    tended: bool,
    cover: Option<&eo_landmarks::ground_cover::GroundCover>,
    build: impl FnOnce() -> Option<LawnBladesData>,
) -> Option<LawnBladesData> {
    let Some(cache) = cache_use() else { return build() };

    let dir = cache.dir.as_deref().expect("a cache with a folder");
    let t = Instant::now();
    let key = key(objects, vertices, indices, tended, cover);
    let key_ms = t.elapsed().as_secs_f64() * 1e3;
    let path = entry_path(dir, &key);
    let why = if cache.read {
        let t = Instant::now();
        match std::fs::read(&path) {
            Ok(b) => match decode(&key, &b) {
                Ok(d) => {
                    let read_ms = t.elapsed().as_secs_f64() * 1e3;

                    eprintln!("startup: lawn blades from the cache in {:.0} ms", key_ms + read_ms);
                    eprintln!("lawn blades cache: hit (key {key_ms:.0} ms, read {read_ms:.0} ms, {:.0} MiB)", b.len() as f64 / (1 << 20) as f64);
                    return d;
                }
                Err(e) => format!("unreadable entry ({e})"),
            },
            Err(_) => "no entry".to_string(),
        }
    } else {
        "rebuilt (--no-lawn-blades-cache)".to_string()
    };
    let t = Instant::now();
    let d = build();
    let build_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let bytes = encode(&key, d.as_ref());
    let wrote = match write_whole(&path, &bytes) {
        Ok(()) => format!("wrote {:.0} MiB", bytes.len() as f64 / (1 << 20) as f64),
        Err(e) => format!("not written ({e})"),
    };
    eprintln!("lawn blades cache: {why}; built in {build_ms:.0} ms (key {key_ms:.0} ms), {wrote} in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene's part of the key follows what the build reads: a terrain
    /// vertex or a hardscape corner moves it; an object the build skips, an
    /// unread vertex field of the hardscape, or where the objects sit in the
    /// buffers does not.
    #[test]
    fn the_key_follows_what_the_lawn_reads() {
        use crate::scene::{ObjectKind, LOD_STREET_FAR};
        let v = |x: f32| Vertex { pos: [x, 1.0, 2.0], normal: 7, color: 9 };
        let chunk: Vec<Vertex> = (0..super::super::CHUNK_VERTS).map(|i| v(i as f32)).collect();
        let tri = [v(0.5), v(1.5), v(2.5)];
        let mut far = GpuObject::new(ObjectKind::Street, [0.0; 3], [1.0; 3], 3, 3, 0);
        far.lod_role = LOD_STREET_FAR;
        // terrain at 0, a pad (hardscape) after it, a far street strip last
        let scene = |chunk: &[Vertex], tri: &[Vertex], strip: &[Vertex]| {
            let n = chunk.len() as i32;
            let mut vertices = chunk.to_vec();
            vertices.extend_from_slice(tri);
            vertices.extend_from_slice(strip);
            let objects = vec![
                GpuObject::new(ObjectKind::Terrain, [0.0; 3], [1.0; 3], 0, 0, 0),
                GpuObject::new(ObjectKind::Model, [0.0; 3], [1.0; 3], 0, 3, n),
                GpuObject { base_vertex: n + 3, ..far },
            ];
            (objects, vertices, vec![0u32, 1, 2, 0, 1, 2])
        };
        let d = |(o, v, i): (Vec<GpuObject>, Vec<Vertex>, Vec<u32>), photoreal| scene_digest(&o, &v, &i, photoreal);
        let base = d(scene(&chunk, &tri, &tri), true);
        assert_eq!(base, d(scene(&chunk, &tri, &tri), true), "the same scene");
        let mut moved = chunk.clone();
        moved[5].normal ^= 1;
        assert_ne!(base, d(scene(&moved, &tri, &tri), true), "a terrain vertex is read whole");
        let mut corner = tri;
        corner[1].pos[1] += 0.25;
        assert_ne!(base, d(scene(&chunk, &corner, &tri), true), "a hardscape corner is read");
        let mut tint = tri;
        tint[1].color ^= 1;
        assert_eq!(base, d(scene(&chunk, &tint, &tri), true), "a hardscape vertex's colour is not read");
        let mut strip = tri;
        strip[0].pos[0] += 3.0;
        assert_eq!(base, d(scene(&chunk, &tri, &strip), true), "a far street strip is skipped under the photoreal masks");
        assert_ne!(d(scene(&chunk, &tri, &tri), false), d(scene(&chunk, &tri, &strip), false), "and read without them");
        // the same objects packed in another order of the buffers
        let (mut o, v0, i) = scene(&chunk, &tri, &tri);
        let mut v = tri.to_vec();
        v.extend_from_slice(&chunk);
        v.extend_from_slice(&tri);
        o[0].base_vertex = 3;
        o[1].base_vertex = 0;
        assert_eq!(v.len(), v0.len());
        assert_eq!(base, scene_digest(&o, &v, &i, true), "where the objects sit in the buffers");
    }

    #[test]
    fn reordered_hardscape_reuses_only_equivalent_lawns() {
        use crate::lawn_blades::{CHUNK_SIDE, sward};
        use crate::scene::ObjectKind;
        let mut verts = Vec::new();
        let green = u32::from_le_bytes([90, 145, 58, 255]);
        for z in 0..CHUNK_SIDE {
            for x in 0..CHUNK_SIDE {
                verts.push(Vertex { pos: [x as f32 * 2.0, 20.0, z as f32 * 2.0], normal: 0, color: green });
            }
        }
        let terrain = GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [64.0, 20.0, 64.0], 0, 0, 0);
        let mut pad = |kind, x: f32| {
            let first = verts.len() as i32;
            for (dx, z) in [(0.0, 10.0), (8.0, 10.0), (8.0, 18.0), (0.0, 18.0)] {
                verts.push(Vertex { pos: [x + dx, 20.0, z], normal: 0, color: 0 });
            }
            GpuObject::new(kind, [x, 20.0, 10.0], [x + 8.0, 20.0, 18.0], 0, 6, first)
        };
        let walk = pad(ObjectKind::Street, 10.0);
        let wall = pad(ObjectKind::Building, 14.0);
        let shuffled = [
            GpuObject { material: 35, lod_group: 12, ..wall },
            terrain,
            GpuObject { material: 14, ..walk },
        ];
        let original = [terrain, walk, wall];
        let indices = [0, 1, 2, 0, 2, 3];
        let reversed = [0, 2, 3, 0, 1, 2];
        for photo in [false, true] {
            sward::with_lawn_photoreal(photo, || {
                let build = |objects: &[GpuObject], idx: &[u32]| {
                    let k = key(objects, &verts, idx, false, None);
                    let d = LawnBladesData::build_with(objects, &verts, idx, false, None).expect("green terrain");
                    (k, d)
                };
                let (k, first) = build(&original, &indices);
                let (next, other) = build(&shuffled, &reversed);
                assert!(first.mask.iter().any(|&word| word != 0));
                assert_eq!(first.wall_mask.iter().any(|&word| word != 0), photo);
                assert_eq!(k, next);
                let cached = encode(&k, Some(&first));
                assert!(cached == encode(&next, Some(&other)), "all cached fields must match a fresh build");

                let mut changed = original;
                changed[2].kind |= crate::scene::BLEND_BIT;
                let (different, unmasked) = build(&changed, &indices);
                assert!(first.mask != unmasked.mask);
                assert_ne!(k, different);
                assert!(decode(&different, &cached).is_err());
                if photo {
                    changed[2].kind = ObjectKind::Street as u32;
                    let (different, flat) = build(&changed, &indices);
                    assert!(first.wall_mask != flat.wall_mask);
                    assert_ne!(k, different);
                }
            });
        }
    }

    #[test]
    fn terrain_overlays_keep_their_order_in_the_key() {
        use crate::scene::ObjectKind;
        let n = super::super::CHUNK_VERTS;
        let mut vertices = vec![Vertex { pos: [0.0; 3], normal: 0, color: 0 }; n * 2];
        vertices[n].pos[1] = 1.0;
        let a = GpuObject::new(ObjectKind::Terrain, [0.0; 3], [1.0; 3], 0, 0, 0);
        let b = GpuObject { base_vertex: n as i32, ..a };
        assert_ne!(scene_digest(&[a, b], &vertices, &[], true), scene_digest(&[b, a], &vertices, &[], true));
    }

    /// Data read back from an entry is the data written, field for field and
    /// bit for bit; a cut, a flipped byte or another key is refused.
    #[test]
    fn the_lawn_reads_back_as_written() {
        let d = LawnBladesData {
            origin_x: -1.5,
            origin_z: 2.25,
            chunk_m: 64.0,
            step_m: 2.0,
            grid_w: 3,
            grid_h: 2,
            grid: vec![0, u32::MAX, 1, u32::MAX, u32::MAX, u32::MAX],
            verts: (0..10).map(|i| LbVert { y: i as f32 * 0.5 - 1.0, packed: 0x8040_c0ff ^ i }).collect(),
            mask: vec![1, 2, 3, u32::MAX],
            mask_side: 256,
            wall_mask: vec![7; 5],
            ov_slots: vec![0, u32::MAX],
            ov_data: vec![9, 8, 7],
            trees: vec![[1.0, 2.0, 0.5, 4.0], [f32::NAN, -0.0, 3.0, 1.0]],
            chunk_count: 2,
        };
        let b = encode("k", Some(&d));
        let back = decode("k", &b).unwrap().unwrap();
        assert!(encode("k", Some(&back)) == b, "the data read back writes the same bytes");
        assert_eq!((back.origin_x, back.origin_z, back.chunk_m, back.step_m), (d.origin_x, d.origin_z, d.chunk_m, d.step_m));
        assert_eq!((back.grid_w, back.grid_h, back.chunk_count, back.mask_side), (d.grid_w, d.grid_h, d.chunk_count, d.mask_side));
        assert_eq!((&back.grid, &back.mask, &back.wall_mask, &back.ov_slots, &back.ov_data), (&d.grid, &d.mask, &d.wall_mask, &d.ov_slots, &d.ov_data));
        assert!(back.verts.iter().zip(&d.verts).all(|(a, b)| a.y.to_bits() == b.y.to_bits() && a.packed == b.packed) && back.verts.len() == d.verts.len());
        assert!(bytemuck::cast_slice::<_, u32>(&back.trees) == bytemuck::cast_slice::<_, u32>(&d.trees));
        assert!(decode("k", &encode("k", None)).unwrap().is_none());
        assert!(decode("other", &b).is_err());
        for cut in [0, 9, b.len() / 2, b.len() - 1] {
            assert!(decode("k", &b[..cut]).is_err());
        }
        let mut flipped = b.clone();
        flipped[b.len() / 2] ^= 1;
        assert!(decode("k", &flipped).is_err());
    }
}
