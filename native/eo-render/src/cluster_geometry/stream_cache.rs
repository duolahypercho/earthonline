//! Camera cache with independently checked physical pages. A warm open
//! consumes only the directory and pinned fallback. Other views retain exact
//! source addresses and bounds even before the first page has arrived.
use super::{
    Cluster, Cooked, MISSING, PAGE_INDICES, PageReport, Part, disk_pages,
    fine_reads::{Index, Reader},
    nanite_pages::{streaming::Streaming, triangles},
    packed_pages::Payload,
    shared,
};
use bytemuck::{Pod, Zeroable};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Write},
    path::Path,
    sync::Mutex,
};

const MAGIC: &[u8; 8] = b"EOpage01";
const STRIP_ROOTS: &[u8; 8] = b"EOpage02";
const HEADER: usize = 8 + 32 + 8 + 32;
const PREVIOUS: u32 = 1 << 30;
const COMPRESSED: u32 = 1 << 31;
const OFFSET: u32 = PREVIOUS - 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    stored_bytes: u32,
    words: u32,
    digest: [u8; 32],
}

#[derive(Debug)]
pub(crate) struct Runtime {
    pub spans: Vec<[u32; 4]>,
    pub streaming: Streaming,
    pub reader: Mutex<Reader>,
    pub logical_bytes: u64,
    pub encoded_page_bytes: u64,
    pub compressed: u32,
}

fn put<T: Pod>(out: &mut Vec<u8>, data: &[T]) {
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(bytemuck::cast_slice(data));
}

fn get<T: Pod>(buf: &mut &[u8]) -> Option<Vec<T>> {
    let n = usize::try_from(u64::from_le_bytes(buf.split_off(..8)?.try_into().ok()?)).ok()?;
    Some(bytemuck::pod_collect_to_vec(
        buf.split_off(..n.checked_mul(size_of::<T>())?)?,
    ))
}

fn digest(key: &[u8; 32], directory: &[u8], strip: bool) -> [u8; 32] {
    // Preserve the original digest for raw roots. Bind the representation
    // to the digest when the directory instead contains a strip stream.
    let mut h = Sha256::new();
    if strip {
        h.update(STRIP_ROOTS);
    }
    h.chain_update(key)
        .chain_update(directory)
        .finalize()
        .into()
}

fn write_roots(directory: &mut Vec<u8>, words: &[u32]) -> bool {
    let start = directory.len();
    disk_pages::write(directory, words);
    if directory.len() - start < 8 + std::mem::size_of_val(words) {
        return true;
    }
    directory.truncate(start);
    put(directory, words);
    false
}

/// Generated only from the source-checked logical cook. Store the final slot
/// payload once, so one demand is one independently decodable frame.
fn encode(mesh: &Cooked, parts: &[Part<'_>], key: &[u8; 32]) -> Option<(Vec<u8>, Vec<u8>)> {
    if mesh.pages.is_empty() || !shared::valid_sources(mesh, parts) {
        return None;
    }
    let mut packed = Payload::compress(mesh)?;
    let _ = packed.compact(crate::cluster_draw::arena::SLOTS);
    let objects: HashMap<_, _> = parts.iter().map(|p| (p.id, p)).collect();
    let mut spans = vec![[0u32; 4]; mesh.clusters.len()];
    for (i, c) in mesh
        .clusters
        .iter()
        .enumerate()
        .filter(|(_, c)| c.children == 0)
    {
        let source = objects.get(&c.object_id)?.indices;
        let offsets = shared::faces(mesh, c);
        let (mut lo, mut hi) = (u32::MAX, 0);
        for &first in offsets {
            for &v in source.get(first as usize..)?.get(..3)? {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        spans[i] = [*offsets.first()?, offsets.last()?.checked_add(3)?, lo, hi];
    }
    let mut data = Vec::new();
    let mut frames = Vec::with_capacity(packed.pages.len());
    for page in &packed.pages {
        let before = data.len();
        disk_pages::write(&mut data, page);
        frames.push(Frame {
            stored_bytes: (data.len() - before).try_into().ok()?,
            words: page.len().try_into().ok()?,
            digest: Sha256::digest(bytemuck::cast_slice(page)).into(),
        });
    }
    let report = &mesh.page_report;
    let fields = [
        report.original_pages as u64,
        report.payload_bytes as u64,
        report.peak_payload_bytes as u64,
        (mesh.coarse_indices.len() * 4) as u64,
    ];
    let mut directory = Vec::new();
    put(&mut directory, &fields);
    put(&mut directory, &packed.clusters);
    let strip = write_roots(&mut directory, &packed.pinned);
    put(&mut directory, &spans);
    put(&mut directory, &frames);
    let mut header = Vec::with_capacity(HEADER + directory.len());
    header.extend_from_slice(if strip { STRIP_ROOTS } else { MAGIC });
    header.extend_from_slice(key);
    header.extend_from_slice(&(directory.len() as u64).to_le_bytes());
    header.extend_from_slice(&digest(key, &directory, strip));
    header.extend(directory);
    Some((header, data))
}

pub(super) fn publish(
    path: &Path,
    tmp: &Path,
    key: &[u8; 32],
    mesh: &Cooked,
    parts: &[Part<'_>],
) -> Option<Cooked> {
    let (directory, data) = encode(mesh, parts, key)?;
    let write = || -> std::io::Result<()> {
        let mut file = File::create(tmp)?;
        file.write_all(&directory)?;
        file.write_all(&data)?;
        drop(file);
        std::fs::rename(tmp, path)
    };
    if write().is_err() {
        let _ = std::fs::remove_file(tmp);
        return None;
    }
    let _ = std::fs::remove_file(path.with_extension("repair"));
    let mut prepared = open(path, key, parts)?;
    prepared.cache_hit = false;
    Some(prepared)
}

// Validate packed addresses without eagerly expanding any detail packet.
// Sibling pieces on the preceding page require both pages to be resident.
fn layout(
    nodes: &[Cluster],
    pinned: &[u32],
    spans: &[[u32; 4]],
    frames: &[Frame],
    parts: &[Part<'_>],
) -> Option<Streaming> {
    if nodes.is_empty() || spans.len() != nodes.len() || frames.is_empty() {
        return None;
    }
    let mut owners: HashMap<_, _> = parts.iter().map(|p| (p.id, (p, 0u32))).collect();
    let mut groups = vec![(0u32, 0u32, 0u32); nodes.len()];
    // Bit zero is the request page, bit one its immediate predecessor.
    let mut sides = vec![0u8; nodes.len()];
    let mut deps = Vec::new();
    for (i, c) in nodes.iter().enumerate() {
        let (part, total) = owners.get_mut(&c.object_id)?;
        if c.coarse_count == 0
            || c.coarse_count % 3 != 0
            || !c.error_m.is_finite()
            || (0..3).any(|k| !c.min[k].is_finite() || !c.max[k].is_finite() || c.min[k] > c.max[k])
        {
            return None;
        }
        let compressed = c.coarse_first & COMPRESSED != 0;
        let previous = c.coarse_first & PREVIOUS != 0;
        let start = (c.coarse_first & OFFSET) as usize;
        let words = if c.page == MISSING {
            if c.error_m != 0. || c.fine_count != 0 || c.children != 0 || compressed {
                return None;
            }
            c.coarse_count / 3
        } else {
            let n = frames.get(c.page as usize)?.words;
            if c.error_m <= 0. || c.fine_count == 0 || c.fine_count % 3 != 0 {
                return None;
            }
            if c.children == 0 {
                if c.fine_first.checked_add(c.fine_count / 3)? > n {
                    return None;
                }
            } else {
                if groups[i] != (c.children, c.fine_count, c.source_or_cone)
                    || !(2..=4).contains(&c.children)
                {
                    return None;
                }
                let split = c.fine_first & PREVIOUS != 0;
                if sides[i] != (if split { 3 } else { 1 }) || c.fine_first & COMPRESSED != 0 {
                    return None;
                }
                if split {
                    deps.push((c.page, c.page.checked_sub(1)?));
                }
            }
            if compressed { 1 } else { c.coarse_count }
        };
        if c.parent == 0 {
            if previous {
                return None;
            }
            let root = pinned.get(start..)?;
            if compressed {
                let len = triangles::word_count(*root.first()?);
                triangles::decode(root.get(..len)?, c.coarse_count)?;
            } else {
                root.get(..words as usize)?;
            }
        } else {
            let j = c.parent as usize - 1;
            let p = nodes.get(j)?;
            if j <= i
                || p.children == 0
                || p.object_id != c.object_id
                || p.error_m <= c.error_m
                || (c.children != 0 && p.parent != 0)
                || (previous && p.fine_first & PREVIOUS == 0)
                || (0..3).any(|k| p.min[k] > c.min[k] || p.max[k] < c.max[k])
            {
                return None;
            }
            let page = p.page.checked_sub(u32::from(previous))?;
            if start.checked_add(words as usize)? > frames.get(page as usize)?.words as usize {
                return None;
            }
            if c.page != MISSING {
                deps.push((c.page, p.page));
            }
            let g = &mut groups[j];
            if g.0 == 0 && p.fine_first != (c.coarse_first & !COMPRESSED) {
                return None;
            }
            sides[j] |= if previous { 2 } else { 1 };
            g.0 += 1;
            g.1 = g.1.checked_add(c.coarse_count)?;
            g.2 = g.2.checked_add(c.original_count())?;
        }
        if c.children == 0 {
            let [a, b, lo, hi] = spans[i];
            if a >= b
                || a % 3 != 0
                || b % 3 != 0
                || b > part.object.index_count
                || lo > hi
                || b - a < c.original_count()
                || lo.checked_add_signed(part.object.base_vertex).is_none()
                || hi.checked_add_signed(part.object.base_vertex)? as usize >= part.vertices.len()
            {
                return None;
            }
            *total = total.checked_add(c.original_count())?;
        }
    }
    if !owners.values().all(|(p, n)| *n == p.object.index_count) {
        return None;
    }
    Streaming::new(frames.len(), deps)
}

pub(super) fn open(path: &Path, key: &[u8; 32], parts: &[Part<'_>]) -> Option<Cooked> {
    if path.with_extension("repair").exists() {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let size = usize::try_from(file.metadata().ok()?.len()).ok()?;
    let mut header = [0u8; HEADER];
    file.read_exact(&mut header).ok()?;
    let strip = &header[..8] == STRIP_ROOTS;
    if (!strip && &header[..8] != MAGIC) || &header[8..40] != key {
        return None;
    }
    let n = usize::try_from(u64::from_le_bytes(header[40..48].try_into().ok()?)).ok()?;
    let faces = parts
        .iter()
        .try_fold(0usize, |n, p| n.checked_add(p.indices.len() / 3))?;
    if n > faces.checked_mul(512)?.checked_add(256)? || n > size.checked_sub(HEADER)? {
        return None;
    }
    let mut directory = vec![0; n];
    file.read_exact(&mut directory).ok()?;
    if digest(key, &directory, strip) != header[48..] {
        return None;
    }
    let buf = &mut directory.as_slice();
    let [original, payload, peak, roots]: [u64; 4] = get::<u64>(buf)?.try_into().ok()?;
    let clusters: Vec<Cluster> = get(buf)?;
    if roots > faces.checked_mul(12)? as u64 || roots % 4 != 0 {
        return None;
    }
    let before = buf.len();
    let limit = usize::try_from(roots / 4).ok()?;
    let coarse_indices = if strip {
        disk_pages::read(buf, limit)?
    } else {
        get(buf)?
    };
    if coarse_indices.len() > limit {
        return None;
    }
    let stored_roots = (before - buf.len()) as u64;
    let spans = get(buf)?;
    let frames: Vec<Frame> = get(buf)?;
    if !buf.is_empty()
        || original < frames.len() as u64
        || original > faces as u64 * 3
        || peak > PAGE_INDICES as u64 * 4
        || peak > payload
        || payload > original * PAGE_INDICES as u64 * 4
    {
        return None;
    }
    let mut index = Index {
        path: Some(path.to_owned()),
        ..Default::default()
    };
    let mut plan = Vec::with_capacity(frames.len());
    let mut offset = HEADER + n;
    let mut encoded_page_bytes = 0;
    for f in &frames {
        if !(1..=PAGE_INDICES as u32).contains(&f.words)
            || !(1..=f.words * 4 + 10).contains(&f.stored_bytes)
        {
            return None;
        }
        let end = offset.checked_add(f.stored_bytes as usize)?;
        if end > size {
            return None;
        }
        index.ranges.push(offset..end);
        plan.push((f.words as u16, f.digest));
        encoded_page_bytes += u64::from(f.words) * 4;
        offset = end;
    }
    if offset != size {
        return None;
    }
    let streaming = layout(&clusters, &coarse_indices, &spans, &frames, parts)?;
    let reader = Reader::physical(index, file, &plan, (HEADER + n) as u64, stored_roots, strip)?;
    let compressed = clusters
        .iter()
        .filter(|c| c.coarse_first & COMPRESSED != 0)
        .count() as u32;
    Some(Cooked {
        page_report: PageReport {
            requested: true,
            applied: true,
            original_pages: original as usize,
            payload_bytes: payload as usize,
            peak_payload_bytes: peak as usize,
            ..Default::default()
        },
        shared: true,
        clusters,
        coarse_indices,
        pages: vec![Vec::new(); frames.len()],
        object_ids: parts.iter().map(|p| p.id).collect(),
        cache_hit: true,
        cache_id: Some(key.iter().map(|b| format!("{b:02x}")).collect()),
        runtime: Some(Runtime {
            spans,
            streaming,
            reader: Mutex::new(reader),
            logical_bytes: payload + roots,
            encoded_page_bytes,
            compressed,
        }),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanite_split_groups_reject_inconsistent_cached_sides() {
        let (v, ix, obj) = super::super::tests::grid(2);
        let objects = [obj];
        let parts = super::super::select(&v, &ix, &objects, &[0]);
        let leaf = Cluster {
            min: obj.min,
            max: obj.max,
            coarse_count: 12,
            page: MISSING,
            parent: 3,
            ..Cluster::zeroed()
        };
        let nodes = [
            Cluster {
                coarse_first: PREVIOUS,
                ..leaf
            },
            leaf,
            Cluster {
                coarse_count: 3,
                error_m: 1.,
                fine_first: PREVIOUS,
                fine_count: 24,
                page: 1,
                parent: 0,
                children: 2,
                source_or_cone: 24,
                ..leaf
            },
        ];
        let spans = [[0, 12, 0, 8], [12, 24, 0, 8], [0; 4]];
        let frames = [Frame {
            stored_bytes: 26,
            words: 4,
            digest: [0; 32],
        }; 2];
        let load = |groups: &[Cluster]| layout(groups, &[0, 1, 2], &spans, &frames, &parts);
        let manager = load(&nodes).unwrap();
        let mut table = super::super::Residency::new(2, 2);
        assert_eq!(manager.update(&mut table, &[1], &[0, 1], 1)[0].page, 0);
        assert_eq!(manager.update(&mut table, &[1], &[0, 1], 1)[0].page, 1);
        // Each child may individually address a valid range, yet the group
        // is incomplete if either page has no children assigned to it.
        for (i, first) in [(0, 0), (1, PREVIOUS), (2, 0), (2, PREVIOUS | 1)] {
            let mut corrupt = nodes;
            if i == 2 {
                corrupt[i].fine_first = first;
            } else {
                corrupt[i].coarse_first = first;
            }
            assert!(load(&corrupt).is_none(), "{i} {first}");
        }
    }

    #[test]
    fn nanite_gameplay_pinned_strip_uses_raw_fallback_and_opens_legacy_roots() {
        let raw = [0xc1805102, 0xa37f8112, 0x67182342, 0x3eb71399];
        let mut bytes = Vec::new();
        assert!(!write_roots(&mut bytes, &raw));
        assert_eq!(get::<u32>(&mut bytes.as_slice()).unwrap(), raw);
        let roots: Vec<_> = (0..PAGE_INDICES as u32 + 7).map(|v| v * 3).collect();
        bytes.clear();
        assert!(write_roots(&mut bytes, &roots));
        assert!(disk_pages::read(&mut bytes.as_slice(), roots.len() - 1).is_none());
        assert_eq!(
            disk_pages::read(&mut bytes.as_slice(), roots.len()).unwrap(),
            roots
        );

        let (v, ix, obj) = super::super::tests::grid(64);
        let objects = [obj];
        let parts = super::super::select(&v, &ix, &objects, &[0]);
        let mesh = super::super::cook_nanite_cached(&v, &ix, &objects, &[0], None, &[]).unwrap();
        let key = [7; 32];
        let (header, data) = encode(&mesh, &parts, &key).unwrap();
        let mut cursor = &header[HEADER..];
        let fields = get::<u64>(&mut cursor).unwrap();
        let clusters = get::<Cluster>(&mut cursor).unwrap();
        let pinned = if &header[..8] == STRIP_ROOTS {
            disk_pages::read(&mut cursor, fields[3] as usize / 4).unwrap()
        } else {
            get::<u32>(&mut cursor).unwrap()
        };
        let path = std::env::temp_dir().join(format!(
            "eo-camera-roots-{}-{}.pages",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for strip in [true, false] {
            let mut directory = Vec::new();
            put(&mut directory, &fields);
            put(&mut directory, &clusters);
            if strip {
                disk_pages::write(&mut directory, &pinned);
            } else {
                put(&mut directory, &pinned);
            }
            directory.extend_from_slice(cursor);
            let mut file = Vec::new();
            file.extend_from_slice(if strip { STRIP_ROOTS } else { MAGIC });
            file.extend_from_slice(&key);
            file.extend_from_slice(&(directory.len() as u64).to_le_bytes());
            file.extend_from_slice(&digest(&key, &directory, strip));
            file.extend_from_slice(&directory);
            file.extend_from_slice(&data);
            std::fs::write(&path, &file).unwrap();
            let loaded = open(&path, &key, &parts).unwrap();
            assert_eq!(loaded.coarse_indices, pinned);
            assert_eq!(loaded.clusters, clusters);
            assert!(loaded.pages.iter().all(Vec::is_empty));
            let mut reader = loaded.runtime.unwrap().reader.into_inner().unwrap();
            assert_eq!(reader.configure(1, 1).strip_roots, strip);
            drop(reader);
            file[..8].copy_from_slice(if strip { MAGIC } else { STRIP_ROOTS });
            std::fs::write(&path, file).unwrap();
            assert!(open(&path, &key, &parts).is_none());
        }
        std::fs::remove_file(path).unwrap();
    }
}
