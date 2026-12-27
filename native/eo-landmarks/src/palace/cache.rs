//! A single site's meshes and collision faces. The generator and plan scale key the
//! file. Replay its ground samples before accepting it, including any samples whose
//! positions depended on an earlier height.

use super::{CACHE_SWITCH, Site};
use crate::Frozen;
use sha2::{Digest, Sha256};
use std::{cell::RefCell, fs, io, path::Path, time::Instant};

fn key(lake: Option<&super::WaterBody>, detail: bool) -> String {
    let mut h = Sha256::new();
    let sources: &[&[u8]] = &[
        include_bytes!("../palace.rs"),
        include_bytes!("../geometry.rs"),
        include_bytes!("../access_sky.rs"),
        include_bytes!("colonnades.rs"),
        include_bytes!("hall.rs"),
        include_bytes!("sculpture.rs"),
        include_bytes!("rotunda.rs"),
        include_bytes!("cache.rs"),
    ];
    for source in sources {
        h.update((source.len() as u64).to_le_bytes());
        h.update(source);
    }
    h.update([detail as u8, lake.is_some() as u8, super::garden() as u8, super::event_hall() as u8, super::verge() as u8, super::rotunda::tones() as u8]);
    if detail {
        // The shared hash and spatial noise determine planting and drift.
        h.update(include_bytes!("../vegetation.rs"));
        h.update(include_bytes!("bank.rs"));
        h.update(include_bytes!("drift.rs"));
        h.update(include_bytes!("east_garden.rs"));
        h.update(include_bytes!("trees.rs"));
    }
    if let Some(w) = lake {
        h.update(w.level.to_le_bytes());
        for ring in std::iter::once(w.polygon()).chain(w.holes().iter().map(Vec::as_slice)) {
            h.update(ring.len().to_le_bytes());
            for v in ring.iter().flatten() {
                h.update(v.to_le_bytes());
            }
        }
    }
    h.update(eo_data::groundscale::scale().to_le_bytes());
    h.finalize()[..16].iter().map(|b| format!("{b:02x}")).collect()
}

pub(super) fn load_or_build(
    ground: &dyn Fn(f64, f64) -> f64,
    lake: Option<&super::WaterBody>,
    detail: bool,
    generate: impl FnOnce(&dyn Fn(f64, f64) -> f64) -> Site,
) -> Site {
    let start = Instant::now();
    let report = |mode: &str| eprintln!("startup: palace {mode} {:.2} ms", start.elapsed().as_secs_f64() * 1000.0);
    let Some(root) = crate::features::cache_dir() else {
        let site = generate(ground);
        report("uncached");
        return site;
    };
    let path = root.join("palace").join(format!("{}.bin", key(lake, detail)));
    if !std::env::args().any(|a| a == CACHE_SWITCH)
        && let Ok(bytes) = fs::read(&path)
        && let Some(site) = decode(&bytes, ground)
    {
        report("warm");
        return site;
    }
    let samples = RefCell::new(Vec::new());
    let site = generate(&|x, z| {
        let y = ground(x, z);
        samples.borrow_mut().push([x, z, y]);
        y
    });
    if let Err(e) = save(&path, &encode(&site, &samples.into_inner())) {
        eprintln!("warning: could not cache the Palace at {} ({e})", path.display());
    }
    report("cold");
    site
}

fn save(path: &Path, bytes: &[u8]) -> io::Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension(format!("{}.{:?}.tmp", std::process::id(), std::thread::current().id()));
    fs::write(&tmp, bytes).and_then(|_| fs::rename(&tmp, path)).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

fn encode(site: &Site, samples: &[[f64; 3]]) -> Vec<u8> {
    let meshes =
        [&site.stone, &site.trim, &site.dome, &site.floor, &site.garden[0], &site.garden[1], &site.garden[2], &site.garden[3]];
    let words = meshes.iter().map(|m| 3 * m.positions.len() + m.indices.len() + m.sky.as_ref().map_or(0, Vec::len)).sum::<usize>();
    let mut out = Vec::with_capacity(512 + 4 * words + 24 * samples.len() + 36 * (site.walk.len() + site.barrier.len()));
    out.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for v in samples.iter().flatten() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for m in meshes {
        out.extend_from_slice(&(m.name.len() as u32).to_le_bytes());
        out.extend_from_slice(m.name.as_bytes());
        out.extend_from_slice(&m.min_y.to_le_bytes());
        out.extend_from_slice(&m.max_y.to_le_bytes());
        out.extend_from_slice(&(m.vertices() as u32).to_le_bytes());
        out.extend_from_slice(&(m.indices.len() as u32).to_le_bytes());
        out.push(u8::from(m.sky.is_some()));
        out.push(u8::from(m.tags.is_some()));
        if let Some(tags) = &m.tags {
            debug_assert_eq!(tags.len(), m.vertices());
            out.extend(tags.iter().map(|&tag| tag as u8));
        }
        for v in m.positions.iter().chain(&m.normals).chain(&m.colors).chain(m.sky.iter().flatten()) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for i in &m.indices {
            out.extend_from_slice(&i.to_le_bytes());
        }
    }
    for triangles in [&site.walk, &site.barrier] {
        out.extend_from_slice(&(triangles.len() as u32).to_le_bytes());
        for v in triangles.iter().flatten().flatten() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    let checksum = Sha256::digest(&out);
    out.extend_from_slice(&checksum);
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn count(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
    }
    fn double(&mut self) -> Option<f64> {
        Some(f64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn words<T>(&mut self, n: usize, read: fn([u8; 4]) -> T) -> Option<Vec<T>> {
        let data = self.take(n.checked_mul(4)?)?;
        Some(data.chunks_exact(4).map(|b| read(b.try_into().unwrap())).collect())
    }
    fn triangles(&mut self) -> Option<Vec<[[f32; 3]; 3]>> {
        let count = self.count()?;
        if count.checked_mul(36)? > self.0.len() {
            return None;
        }
        let mut faces = vec![[[0.0; 3]; 3]; count];
        for v in faces.iter_mut().flatten().flatten() {
            *v = f32::from_le_bytes(self.take(4)?.try_into().ok()?);
        }
        Some(faces)
    }
    fn mesh(&mut self) -> Option<Frozen> {
        let len = self.count()?;
        let name = std::str::from_utf8(self.take(len)?).ok()?.to_owned();
        let (min_y, max_y) = (self.double()?, self.double()?);
        let (vertices, count) = (self.count()?, self.count()?);
        let sky_flag = self.take(1)?[0];
        let tags = match self.take(1)?[0] {
            0 => None,
            1 => Some(self.take(vertices)?.iter().map(|&v| v as i8).collect()),
            _ => return None,
        };
        let components = vertices.checked_mul(3)?;
        let positions = self.words(components, f32::from_le_bytes)?;
        let normals = self.words(components, f32::from_le_bytes)?;
        let colors = self.words(components, f32::from_le_bytes)?;
        let sky = match sky_flag {
            0 => None,
            1 => Some(self.words(vertices, f32::from_le_bytes)?),
            _ => return None,
        };
        let indices = self.words(count, u32::from_le_bytes)?;
        if count % 3 != 0 || indices.iter().any(|&i| i as usize >= vertices) {
            return None;
        }
        Some(Frozen { name, positions, normals, colors, indices, min_y, max_y, sky, tags, ..Default::default() })
    }
}

fn decode(bytes: &[u8], ground: &dyn Fn(f64, f64) -> f64) -> Option<Site> {
    let (body, checksum) = bytes.split_at(bytes.len().checked_sub(32)?);
    if Sha256::digest(body).as_slice() != checksum {
        return None;
    }
    let mut r = Reader(body);
    for _ in 0..r.count()? {
        let (x, z, y) = (r.double()?, r.double()?, r.double()?);
        if ground(x, z).to_bits() != y.to_bits() {
            return None;
        }
    }
    let (stone, trim, dome, floor) = (r.mesh()?, r.mesh()?, r.mesh()?, r.mesh()?);
    let garden = [r.mesh()?, r.mesh()?, r.mesh()?, r.mesh()?];
    let (walk, barrier) = (r.triangles()?, r.triangles()?);
    if !r.0.is_empty() {
        return None;
    }
    Some(Site { stone, trim, dome, floor, garden, walk, barrier })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palace_cache_preserves_meshes_and_rejects_changed_ground_or_damage() {
        let mut mesh = crate::MeshArrays::new("palace:stone");
        let tri = [[-1.0, 2.0, 3.0], [0.0, 2.0, 1.0], [2.0, 5.0, 4.0]];
        mesh.tri(tri[0], tri[1], tri[2], [0.1, 0.4, 0.6]);
        let mut stone = mesh.freeze();
        stone.tags = Some(vec![-74, -2, 0]);
        stone.sky = Some(vec![0.2, 1.0, 0.0]);
        let site = Site {
            garden: [mesh.freeze(), Frozen::default(), Frozen::default(), Frozen::default()],
            stone,
            trim: mesh.freeze(),
            dome: Frozen::default(),
            floor: Frozen::default(),
            walk: vec![[[1., 2., 3.], [1., 3., 4.], [2., 2., 3.]]],
            barrier: vec![tri.map(|p| p.map(|v| v as f32))],
        };
        let samples = [[1.0, 3.0, 4.0], [4.0, -1.0, 3.0]];
        let mut bytes = encode(&site, &samples);
        let ground = |x: f64, z: f64| x + z;
        let warm = decode(&bytes, &ground).unwrap();
        assert_eq!(warm.walk, site.walk);
        assert_eq!(warm.barrier, site.barrier);
        assert_eq!(warm.garden[0].indices, site.garden[0].indices);
        assert_eq!(encode(&warm, &samples), bytes);
        assert!(decode(&bytes, &|x, z| if x == 4.0 { 3.01 } else { ground(x, z) }).is_none());
        assert!(decode(&bytes[..bytes.len() - 1], &ground).is_none());
        bytes[60] ^= 1;
        assert!(decode(&bytes, &ground).is_none());
    }
}
