//! Compact the GPU copy after triangle coding. A sibling group fits in one
//! logical page, so a cut between clusters can span at most two physical
//! pages. The last page is the group's request key and depends on the first.
//! Bit 30 is free in page-relative offsets. Bit 31 still tags triangle coding.
//! Pinned addresses never carry a page-relative flag.
use super::{COMPRESSED, MISSING, PAGE_INDICES, Payload};
use crate::cluster_geometry::nanite_pages::streaming::Streaming;

const PREVIOUS: u32 = 1 << 30;
const MAX_CLUSTERS: usize = 128; // same limit as page_assignment::apply

#[derive(Clone, Copy)]
struct Piece {
    page: u32,
    first: u32,
    group: usize,
    child: Option<usize>,
}

impl Payload {
    /// Only replace a validated layout if it frees a physical page and all
    /// transitive prerequisites of each page still fit the resident pool.
    pub(crate) fn compact(&mut self, capacity: usize) -> Option<Streaming> {
        if capacity < 2 || self.pages.len() < 2 {
            return None;
        }
        let mut pieces = Vec::with_capacity(self.clusters.len());
        for (id, c) in self.clusters.iter().enumerate() {
            if c.parent != 0 {
                let group = c.parent as usize - 1;
                pieces.push(Piece {
                    page: self.clusters.get(group)?.page,
                    first: c.coarse_first & !COMPRESSED,
                    group,
                    child: Some(id),
                });
            }
            if c.children == 0 && c.page != MISSING {
                pieces.push(Piece {
                    page: c.page,
                    first: c.fine_first,
                    group: id,
                    child: None,
                });
            }
        }
        pieces.sort_unstable_by_key(|p| (p.page, p.first));
        let mut clusters = self.clusters.clone();
        let mut pages = vec![Vec::new()];
        let mut count = 0;
        let mut deps = Vec::new();
        let mut index = 0;
        for group in pieces.chunk_by(|a, b| a.group == b.group) {
            let owner = group[0].group;
            let src = self.pages.get(group[0].page as usize)?;
            let end = |i: usize| {
                pieces
                    .get(i + 1)
                    .filter(|p| p.page == group[0].page)
                    .map_or(src.len(), |p| p.first as usize)
            };
            let mut start_page = pages.len() - 1;
            // Avoid chains of adjacent split gates through unrelated objects.
            let words = end(index + group.len() - 1).checked_sub(group[0].first as usize)?;
            let isolate = deps
                .last()
                .is_some_and(|&(gate, _)| gate == start_page as u32)
                && (count + group.len() > MAX_CLUSTERS
                    || pages.last()?.len() + words > PAGE_INDICES);
            for (part, piece) in group.iter().enumerate() {
                let block = src.get(piece.first as usize..end(index))?;
                if block.is_empty() || block.len() > PAGE_INDICES {
                    return None;
                }
                index += 1;
                if (isolate && part == 0)
                    || count == MAX_CLUSTERS
                    || pages.last()?.len() + block.len() > PAGE_INDICES
                {
                    if pages.len() + 1 >= self.pages.len() {
                        return None;
                    }
                    pages.push(Vec::new());
                    count = 0;
                }
                let page = pages.len() - 1;
                let dst = pages.last_mut()?;
                let first = dst.len() as u32;
                if part == 0 {
                    start_page = page;
                    clusters[owner].fine_first = first;
                } else if page != clusters[owner].page as usize {
                    if page != start_page + 1 {
                        return None;
                    }
                    // Only the preceding siblings need a slot adjustment.
                    for old in &group[..part] {
                        clusters[old.child?].coarse_first |= PREVIOUS;
                    }
                    clusters[owner].fine_first |= PREVIOUS;
                    deps.push((page as u32, start_page as u32));
                }
                clusters[owner].page = page as u32;
                if let Some(child) = piece.child {
                    clusters[child].coarse_first =
                        first | (clusters[child].coarse_first & COMPRESSED);
                }
                dst.extend_from_slice(block);
                count += 1;
            }
        }
        deps.extend(
            clusters
                .iter()
                .filter(|c| c.parent != 0 && c.page != MISSING)
                .map(|c| (c.page, clusters[c.parent as usize - 1].page)),
        );
        deps.sort_unstable();
        deps.dedup();
        let streaming = Streaming::new(pages.len(), deps.iter().copied())?;
        // Repacking may increase fan-in. Never leave a page permanently
        // unreachable in a small pool, even if the dependency depth is low.
        if capacity < pages.len() {
            let mut seen = vec![MISSING; pages.len()];
            let mut stack = Vec::new();
            for root in 0..pages.len() as u32 {
                let mut used = 0;
                stack.push(root);
                while let Some(page) = stack.pop() {
                    if seen[page as usize] == root {
                        continue;
                    }
                    seen[page as usize] = root;
                    used += 1;
                    if used > capacity {
                        return None;
                    }
                    let start = deps.partition_point(|&(child, _)| child < page);
                    stack.extend(
                        deps[start..]
                            .iter()
                            .take_while(|d| d.0 == page)
                            .map(|d| d.1),
                    );
                }
            }
        }
        self.pages = pages;
        self.clusters = clusters;
        Some(streaming)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::{Cluster, Residency};
    use bytemuck::Zeroable;

    // 21 three-child groups. A slot holds 32 children, or only ten
    // unsplit groups. Only a cross-page cut can fit these in two slots.
    fn fixture() -> Payload {
        let mut out = Payload {
            clusters: Vec::new(),
            pinned: Vec::new(),
            pages: vec![Vec::new(); 3],
            encoded: 0,
        };
        for i in 0..21 {
            let page = i / 7;
            let data = &mut out.pages[page];
            let parent = out.clusters.len() as u32 + 4;
            let first = data.len() as u32;
            for _ in 0..3 {
                let start = out.clusters.len() as u32 * 128;
                out.clusters.push(Cluster {
                    parent,
                    coarse_first: data.len() as u32,
                    coarse_count: 384,
                    page: MISSING,
                    ..Cluster::zeroed()
                });
                data.extend(start..start + 128);
            }
            out.clusters.push(Cluster {
                children: 3,
                coarse_first: out.pinned.len() as u32,
                coarse_count: 3,
                fine_first: first,
                fine_count: 1152,
                page: page as u32,
                error_m: 1.,
                source_or_cone: 1152,
                ..Cluster::zeroed()
            });
            out.pinned.extend([0, 1, 2]);
        }
        out
    }

    #[test]
    fn nanite_split_groups_keep_exact_sibling_offsets_through_reinstallation() {
        let mut mesh = fixture();
        let pinned = mesh.pinned.clone();
        let manager = mesh.compact(2).unwrap();
        assert_eq!(
            mesh.pages.iter().map(Vec::len).collect::<Vec<_>>(),
            [4096, 3968]
        );
        assert_eq!(mesh.pinned, pinned);
        let group = mesh.clusters[43];
        assert_eq!((group.page, group.fine_first), (1, PREVIOUS | 3840));
        assert_eq!(mesh.clusters[40].coarse_first, PREVIOUS | 3840);
        assert_eq!(mesh.clusters[41].coarse_first, PREVIOUS | 3968);
        assert_eq!(mesh.clusters[42].coarse_first, 0);

        // Two additional IDs simulate unrelated resident kit banks.
        let mut table = Residency::new(4, 2);
        let mut pool = [Vec::new(), Vec::new()];
        let mut hits = 0;
        let mut holes = 0;
        for request in [1, 1, 2, 3, 0, 1, 3, 2, 1, 1] {
            for upload in manager.update(&mut table, &[request], &[1; 4], 1) {
                pool[upload.slot as usize] = mesh
                    .pages
                    .get(upload.page as usize)
                    .cloned()
                    .unwrap_or_else(|| vec![MISSING; PAGE_INDICES]);
            }
            if table.slots()[1] == MISSING {
                holes += 1;
                assert_eq!(&mesh.pinned[group.coarse_first as usize..][..3], &[0, 1, 2]);
            } else {
                hits += 1;
                assert_ne!(table.slots()[0], MISSING);
                for (id, c) in mesh
                    .clusters
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.parent != 0)
                {
                    let p = mesh.clusters[c.parent as usize - 1];
                    let page = p.page - u32::from(c.coarse_first & PREVIOUS != 0);
                    let first = (c.coarse_first & !PREVIOUS) as usize;
                    let words = &pool[table.slots()[page as usize] as usize][first..][..128];
                    let start = id as u32 * 128;
                    assert!(words.iter().copied().eq(start..start + 128));
                }
            }
        }
        assert_eq!((hits, holes), (3, 7));
    }

    #[test]
    fn nanite_split_groups_keep_original_layout_when_pool_cannot_fit_both_pages() {
        let mut mesh = fixture();
        let source = fixture();
        assert!(mesh.compact(1).is_none());
        assert_eq!(mesh.clusters, source.clusters);
        assert_eq!(mesh.pages, source.pages);
        assert_eq!(mesh.pinned, source.pinned);
    }
}
