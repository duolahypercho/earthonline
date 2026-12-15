//! A full-detail triangle is already in the city's index buffer. Keep one
//! object-relative offset to it. Simplifications alone need index triples.
//! Index counts always describe the draw, offsets address the packed words.
use super::{Cluster, Cooked, MISSING, Part, hierarchy};
use anyhow::{Result, ensure};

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

/// A cached face must address a whole triangle inside its own immutable
/// source range. Never permit an offset to read the camera scratch space.
pub(super) fn valid_sources(mesh: &Cooked, parts: &[Part<'_>]) -> bool {
    let lengths: std::collections::HashMap<_, _> =
        parts.iter().map(|p| (p.id, p.object.index_count)).collect();
    mesh.clusters.iter().filter(|c| c.children == 0).all(|c| {
        lengths.get(&c.object_id).is_some_and(|&n| {
            faces(mesh, c)
                .iter()
                .all(|&offset| offset % 3 == 0 && offset < n)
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
