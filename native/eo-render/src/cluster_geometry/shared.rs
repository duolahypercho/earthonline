//! A full-detail triangle is already in the city's index buffer. Keep one
//! object-relative offset to it. Simplifications alone need index triples.
//! Index counts always describe the draw, offsets address the packed words.
use super::{Cluster, Cooked, MISSING, Part, hierarchy};
use anyhow::{Result, ensure};

pub(crate) mod views;

/// Called after hierarchy validation, while page addresses are still local.
pub(crate) fn faces<'a>(mesh: &'a Cooked, c: &Cluster) -> &'a [u32] {
    debug_assert!(mesh.shared && c.children == 0);
    if c.page != MISSING {
        return &mesh.pages[c.page as usize][c.fine_first as usize..][..c.fine_count as usize / 3];
    }
    let src = if c.parent == 0 {
        &mesh.coarse_indices
    } else {
        &mesh.pages[mesh.clusters[c.parent as usize - 1].page as usize]
    };
    &src[c.coarse_first as usize..][..c.coarse_count as usize / 3]
}

/// Both raw and expanded cache entries reach this point after hierarchy
/// validation. Walk children first, so a parent can draw only from the
/// verified coarse triangles of its own immediate children.
pub(super) fn valid_sources(mesh: &Cooked, parts: &[Part<'_>]) -> bool {
    verify_sources(mesh, parts).is_some()
}

fn verify_sources(mesh: &Cooked, parts: &[Part<'_>]) -> Option<()> {
    use std::collections::{HashMap, HashSet};

    if !mesh.shared || !mesh.packets.is_empty() {
        return None;
    }
    if !mesh.extra_vertices.is_empty() {
        let [p] = parts else { return None };
        if p.object.object_kind() != crate::scene::ObjectKind::Kit as u32
            || p.object.base_vertex != 0
            || p.object.first_index != 0
            || p.packed_uv0
        {
            return None;
        }
    }
    let mut owners: HashMap<_, _> = parts
        .iter()
        .map(|p| (p.id, (p, vec![false; p.indices.len() / 3])))
        .collect();
    let mut children = vec![Vec::new(); mesh.clusters.len()];
    let mut source = Vec::new();
    let mut corners = HashSet::new();
    for (id, c) in mesh.clusters.iter().enumerate() {
        let (part, seen) = owners.get_mut(&c.object_id)?;
        let parent = c.parent.checked_sub(1).map(|n| n as usize);
        let payload = if let Some(i) = parent {
            let group = mesh.clusters.get(i)?;
            if i <= id || group.object_id != c.object_id || group.children == 0 {
                return None;
            }
            mesh.pages.get(group.page as usize)?
        } else {
            &mesh.coarse_indices
        };
        let exact = c.page == MISSING;
        let words = if exact {
            c.coarse_count / 3
        } else {
            c.coarse_count
        };
        let coarse = payload
            .get(c.coarse_first as usize..)?
            .get(..words as usize)?;
        source.clear();
        let detail = if c.children == 0 {
            let offsets = if exact {
                coarse
            } else {
                mesh.pages
                    .get(c.page as usize)?
                    .get(c.fine_first as usize..)?
                    .get(..c.fine_count as usize / 3)?
            };
            // Each leaf's offsets follow source order. Across the object
            // every original face must occur once, even for pinned leaves.
            if offsets.len() > super::CLUSTER_TRIANGLES || !offsets.is_sorted() {
                return None;
            }
            for &offset in offsets {
                let i = offset as usize;
                if i % 3 != 0 || std::mem::replace(seen.get_mut(i / 3)?, true) {
                    return None;
                }
                let tri = part.indices.get(i..i + 3)?;
                for &index in tri {
                    // A negative base can make a legal raw index exceed the
                    // vertex buffer length. Check the actual draw address.
                    let absolute = index.checked_add_signed(part.object.base_vertex)?;
                    let v = part.vertices.get(absolute as usize)?;
                    if (0..3).any(|axis| !(c.min[axis]..=c.max[axis]).contains(&v.pos[axis])) {
                        return None;
                    }
                }
                source.extend_from_slice(tri);
            }
            source.as_slice()
        } else {
            if exact || children[id].len() != c.fine_count as usize {
                return None;
            }
            children[id].as_slice()
        };

        if !exact && !valid_reduction(part, &mesh.extra_vertices, detail, coarse, &mut corners) {
            return None;
        }
        if let Some(i) = parent {
            children[i].extend_from_slice(if exact { &source } else { coarse });
        }
    }
    owners
        .values()
        .all(|(_, seen)| seen.iter().all(|&x| x))
        .then_some(())
}

// reduce emits surviving faces in input order and moves at most one
// corner per face. It may reuse a different vertex from the same patch,
// so requiring literal source triangles would reject real contractions.
fn valid_reduction(
    part: &Part<'_>,
    extras: &[crate::scene::Vertex],
    detail: &[u32],
    coarse: &[u32],
    corners: &mut std::collections::HashSet<u32>,
) -> bool {
    if coarse.is_empty() || coarse.len() % 3 != 0 || coarse.len() > detail.len() {
        return false;
    }
    let vertex = |id: u32| {
        let i = id.checked_add_signed(part.object.base_vertex)? as usize;
        part.vertices
            .get(i)
            .or_else(|| extras.get(i.checked_sub(part.vertices.len())?))
    };
    corners.clear();
    corners.extend(detail.iter().copied());
    let mut original = detail.chunks_exact(3);
    coarse.chunks_exact(3).all(|face| {
        original.any(|tri| {
            let mut changed = (0..3).filter(|&i| face[i] != tri[i]);
            let Some(k) = changed.next() else { return true };
            if changed.next().is_some() {
                return false;
            }
            let (Some(from), Some(to)) = (vertex(tri[k]), vertex(face[k])) else {
                return false;
            };
            if (from.normal ^ to.normal) & 0xff00_0000 != 0
                || (!part.packed_uv0 && from.color != to.color)
            {
                return false;
            }
            if corners.contains(&face[k]) {
                return true;
            }
            // Only the kit worker can append a copy retaining the face's
            // shading metadata at another corner's exact position.
            !extras.is_empty()
                && face[k] as usize >= part.vertices.len()
                && to.normal == from.normal
                && to.color == from.color
                && detail
                    .iter()
                    .any(|&i| vertex(i).is_some_and(|v| v.pos == to.pos && v.color == to.color))
        })
    })
}

pub(super) fn pack(mesh: &mut Cooked, offsets: &[u32]) -> Result<()> {
    let mut pinned = Vec::new();
    let mut pages: Vec<Vec<u32>> = mesh.pages.iter().map(|_| Vec::new()).collect();
    let mut at = 0;
    let mut exact = vec![&offsets[..0]; mesh.clusters.len()];
    let old = &mesh.clusters;
    let mut nodes = old.clone();

    // Exact detail pages precede sibling packets, even when both share a
    // physical slot. Nodes are in the same order as the partitioned faces.
    for (i, c) in old.iter().enumerate() {
        if c.children != 0 {
            continue;
        }
        let end = at + c.original_count() as usize / 3;
        ensure!(end <= offsets.len(), "missing source faces");
        if c.page == MISSING {
            exact[i] = &offsets[at..end];
        } else {
            let page = &mut pages[c.page as usize];
            nodes[i].fine_first = page.len() as u32;
            page.extend_from_slice(&offsets[at..end]);
        }
        at = end;
    }
    ensure!(at == offsets.len(), "unassigned source faces");
    for (i, c) in old.iter().enumerate() {
        let (dest, src) = if c.parent == 0 {
            (&mut pinned, &mesh.coarse_indices)
        } else {
            let parent = c.parent as usize - 1;
            let p = &old[parent];
            let page = p.page as usize;
            if p.fine_first == c.coarse_first {
                nodes[parent].fine_first = pages[page].len() as u32;
            }
            (&mut pages[page], &mesh.pages[page])
        };
        nodes[i].coarse_first = dest.len() as u32;
        if c.page == MISSING {
            dest.extend_from_slice(exact[i]);
        } else {
            let start = c.coarse_first as usize;
            dest.extend_from_slice(&src[start..start + c.coarse_count as usize]);
        }
    }
    ensure!(
        hierarchy::valid(&nodes, pinned.len(), &pages, true),
        "invalid shared geometry ranges"
    );
    mesh.shared = true;
    mesh.clusters = nodes;
    mesh.coarse_indices = pinned;
    mesh.pages = pages;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cluster_geometry::{
            KitConfig, Storage, cook_kit_cached, cook_shared_cached, cook_static_pages_cached,
            decode, encode, packed_pages::Payload, select,
        },
        scene::{GpuObject, ObjectKind, Vertex},
    };

    // Unused prefix, signed base, plus one in-bounds vertex outside the
    // primitive. Raw indices with a negative base can exceed vertices.len().
    fn patch(n: u32, base: i32) -> (Vec<Vertex>, Vec<u32>, GpuObject) {
        let vertex = |pos| Vertex {
            pos,
            color: 18,
            normal: 0,
        };
        let mut v = vec![vertex([0.; 3]); base.max(0) as usize];
        let mut i = vec![u32::MAX; 3];
        for y in 0..=n {
            for x in 0..=n {
                let z = if x == n / 2 { 0.25 } else { 0.0 };
                v.push(vertex([x as f32, y as f32, z]));
                if x < n && y < n {
                    let a = y * (n + 1) + x + (-base).max(0) as u32;
                    let b = a + n + 1;
                    i.extend([a, a + 1, b + 1, a, b + 1, b]);
                }
            }
        }
        v.push(v[0]);
        let o = GpuObject::new(
            ObjectKind::Model,
            [0.; 3],
            [n as f32, n as f32, 0.25],
            3,
            i.len() as u32 - 3,
            base,
        );
        (v, i, o)
    }

    // Regenerate the checksum and any compressed blocks, so rejection
    // depends on the owner's geometry, not a stale cache digest.
    fn reload(mesh: &Cooked) -> Cooked {
        decode(&encode(mesh, &[17; 32]), &[17; 32]).unwrap()
    }

    #[test]
    fn shared_raw_and_compressed_cuts_reject_foreign_corners_at_each_level() {
        for (base, packed) in [(-7, true), (3, false)] {
            let (v, i, o) = patch(40, base);
            let objects = [o];
            let parts = select(&v, &i, &objects, &[0]);
            let cook = if packed {
                cook_static_pages_cached
            } else {
                cook_shared_cached
            };
            let mesh = cook(&v, &i, &objects, &[0], None).unwrap();
            if packed {
                assert!(Payload::compress(&mesh).unwrap().encoded > 0);
            }
            assert!(valid_sources(&reload(&mesh), &parts));
            let foreign = (v.len() as u32 - 1).checked_add_signed(-base).unwrap();
            for (root, group) in [(true, true), (false, true), (false, false)] {
                let mut broken = reload(&mesh);
                let c = *broken
                    .clusters
                    .iter()
                    .find(|c| {
                        c.page != MISSING && (c.parent == 0) == root && (c.children != 0) == group
                    })
                    .unwrap();
                let words = if root {
                    &mut broken.coarse_indices
                } else {
                    let page = broken.clusters[c.parent as usize - 1].page;
                    &mut broken.pages[page as usize]
                };
                words[c.coarse_first as usize] = foreign;
                assert!(!valid_sources(&reload(&broken), &parts));
            }
        }
    }

    #[test]
    fn shared_exact_offsets_cover_the_original_once_in_face_order() {
        let (v, i, o) = patch(5, -4);
        let objects = [o];
        let parts = select(&v, &i, &objects, &[0]);
        let mut mesh = cook_shared_cached(&v, &i, &objects, &[0], None).unwrap();
        let c = mesh.clusters[0];
        let list = if c.page == MISSING {
            &mut mesh.coarse_indices[c.coarse_first as usize..]
        } else {
            &mut mesh.pages[c.page as usize][c.fine_first as usize..]
        };
        list.swap(0, 1);
        assert!(!valid_sources(&reload(&mesh), &parts));
        let mut pinned = cook_shared_cached(&v, &i, &objects, &[0], None).unwrap();
        let c = pinned.clusters[0];
        let list = if c.page == MISSING {
            &mut pinned.coarse_indices[c.coarse_first as usize..]
        } else {
            &mut pinned.pages[c.page as usize][c.fine_first as usize..]
        };
        list[1] = list[0];
        assert!(!valid_sources(&reload(&pinned), &parts));
    }

    #[test]
    fn shared_kit_corner_copies_keep_their_source_attributes() {
        let (mut v, i, mut o) = patch(8, 0);
        for (id, vertex) in v.iter_mut().enumerate() {
            vertex.pos = vertex.pos.map(|v| v * 0.05);
            vertex.normal = id as u32 + 1;
        }
        o.kind = ObjectKind::Kit as u32;
        o.first_index = 0;
        let objects = [o];
        let parts = select(&v, &i[3..], &objects, &[0]);
        let config = KitConfig {
            camera: false,
            cache_dir: None,
            storage: Storage::Shared,
        };
        let mut mesh = cook_kit_cached(&v, &i[3..], o, &config).unwrap();
        assert!(!mesh.extra_vertices.is_empty());
        assert!(valid_sources(&reload(&mesh), &parts));
        mesh.extra_vertices[0].color ^= 1;
        assert!(!valid_sources(&reload(&mesh), &parts));
    }
}
