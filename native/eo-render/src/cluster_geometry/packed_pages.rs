//! Convert Earth shared index pages to the native GPU payload and back.
//! Logical ranges stay raw for validation and source consumers. A high bit
//! tags compressed coarse triples. Exact triangles still index the full
//! source stream used by the other passes.
use super::{Cluster, Cooked, MISSING, PAGE_INDICES, nanite_pages::triangles};

mod placement;

const COMPRESSED: u32 = 1 << 31;

#[derive(Debug)]
pub(crate) struct Payload {
    pub clusters: Vec<Cluster>,
    pub pinned: Vec<u32>,
    pub pages: Vec<Vec<u32>>,
    pub encoded: u32,
}

impl Payload {
    pub(crate) fn compress(mesh: &Cooked) -> Option<Self> {
        if !mesh.shared || !mesh.page_report.applied {
            return None;
        }
        Self::convert(&mesh.clusters, &mesh.coarse_indices, &mesh.pages, true)
    }

    pub(super) fn expand(nodes: &[Cluster], pinned: &[u32], pages: &[Vec<u32>]) -> Option<Self> {
        Self::convert(nodes, pinned, pages, false)
    }

    fn convert(
        nodes: &[Cluster],
        pinned: &[u32],
        pages: &[Vec<u32>],
        compress: bool,
    ) -> Option<Self> {
        // Every physical word belongs to exactly one leaf offset list or
        // coarse cluster. Interior fine ranges alias their children's data.
        // Sort in source order to preserve the cooker's page assignment.
        let mut pieces = Vec::with_capacity(nodes.len());
        let mut first_child = vec![None; nodes.len()];
        for (id, c) in nodes.iter().enumerate() {
            let mut page = MISSING;
            if c.parent != 0 {
                let parent = (c.parent - 1) as usize;
                let group = nodes.get(parent)?;
                if parent <= id || group.children == 0 || group.page == MISSING {
                    return None;
                }
                page = group.page;
                if first_child[parent].is_none() {
                    if group.fine_first != c.coarse_first & !COMPRESSED {
                        return None;
                    }
                    first_child[parent] = Some(id);
                }
            }
            pieces.push((page, c.coarse_first & !COMPRESSED, id, false));
            if c.page != MISSING && c.children == 0 {
                pieces.push((c.page, c.fine_first, id, true));
            }
        }
        pieces.sort_unstable();
        let mut out = Self {
            clusters: nodes.to_vec(),
            pinned: Vec::new(),
            pages: vec![Vec::new(); pages.len()],
            encoded: 0,
        };
        let mut prev = MISSING;
        let mut end = 0usize;
        for (page, start, id, fine) in pieces {
            if page != prev {
                if end != 0 && pages.get(prev as usize)?.len() != end {
                    return None;
                }
                prev = page;
                end = 0;
            }
            if start as usize != end {
                return None;
            }
            let (src, dst) = if page == MISSING {
                (pinned, &mut out.pinned)
            } else {
                (
                    pages.get(page as usize)?.as_slice(),
                    out.pages.get_mut(page as usize)?,
                )
            };
            let c = nodes[id];
            let count = if fine { c.fine_count } else { c.coarse_count };
            if count == 0 || !count.is_multiple_of(3) || count as usize > PAGE_INDICES * 3 {
                return None;
            }
            let offsets = fine || c.page == MISSING;
            let encoded = !fine && c.coarse_first & COMPRESSED != 0;
            let mut address = u32::try_from(dst.len()).ok()?;
            if address >= COMPRESSED || (encoded && (compress || offsets)) {
                return None;
            }
            if encoded {
                let stop = end.checked_add(triangles::word_count(*src.get(end)?))?;
                let raw = triangles::decode(src.get(end..stop)?, count)?;
                dst.extend_from_slice(&raw);
                out.encoded += 1;
                end = stop;
            } else {
                let stop = end.checked_add(if offsets { count / 3 } else { count } as usize)?;
                let words = src.get(end..stop)?;
                if compress
                    && !offsets
                    && let Some(block) = triangles::encode_for_page(words)
                {
                    address |= COMPRESSED;
                    dst.extend_from_slice(&block);
                    out.encoded += 1;
                } else {
                    dst.extend_from_slice(words);
                }
                end = stop;
            }
            if page != MISSING && dst.len() > PAGE_INDICES {
                return None;
            }
            if fine {
                out.clusters[id].fine_first = address;
            } else {
                out.clusters[id].coarse_first = address;
                if c.parent != 0 && first_child[(c.parent - 1) as usize] == Some(id) {
                    out.clusters[(c.parent - 1) as usize].fine_first = address & !COMPRESSED;
                }
            }
        }
        if prev != MISSING || end != pinned.len() || out.pages.iter().any(Vec::is_empty) {
            return None;
        }
        Some(out)
    }
}
