//! Group neighbouring leaves within one opaque object. A sibling packet fits
//! in a single page, so selection never needs a partially resident cut.
use super::{CLUSTER_TRIANGLES, Cluster, Cooked, MISSING, PAGE_INDICES, Part, reduce};
use anyhow::{Result, ensure};

#[path = "rigid_groups.rs"]
mod rigid_groups;

#[cfg(test)]
mod coarse_travel;

pub(super) fn build_nanite_groups(parts: &[Part<'_>], out: &mut Cooked) -> Result<()> {
    let mut arena = std::mem::take(&mut out.coarse_indices);
    rigid_groups::build(parts, &mut arena, out)?;
    pin_roots(&arena, out)
}

const FANOUT: usize = 4;
const _: () = assert!(2 * FANOUT * CLUSTER_TRIANGLES * 3 <= PAGE_INDICES);

impl Cluster {
    pub(crate) fn original_count(&self) -> u32 {
        if self.children == 0 {
            self.coarse_count.max(self.fine_count)
        } else {
            self.source_or_cone
        }
    }
}

pub(super) fn build_groups(
    parts: &[Part<'_>],
    kit: bool,
    palette: bool,
    out: &mut Cooked,
) -> Result<()> {
    // Children come first. Build in a scratch index arena, then keep only
    // the roots pinned. A failed merge leaves all its input nodes intact.
    let mut arena = std::mem::take(&mut out.coarse_indices);
    let leaves = out.clusters.len();
    let mut start = 0;
    for part in parts {
        let end = start + out.clusters[start..leaves].partition_point(|c| c.object_id == part.id);
        // A parent may only replace children of the same palette entry.
        // Kit reductions may synthesize a hard-edge corner, so inspect
        // both the input and appended corner arenas.
        let mut run = start;
        while run < end {
            let mut stop = end;
            if palette {
                let key = |i: usize| {
                    let vertex = arena[out.clusters[i].coarse_first as usize] as usize;
                    part.vertices
                        .get(vertex)
                        .unwrap_or_else(|| &out.extra_vertices[vertex - part.vertices.len()])
                        .color
                        >> 24
                };
                let first = key(run);
                stop = (run + 1..end).find(|&i| key(i) != first).unwrap_or(end);
            }
            for block in (run..stop).step_by(2 * FANOUT) {
                let mut parents = Vec::with_capacity(2);
                for first in (block..stop.min(block + 2 * FANOUT)).step_by(FANOUT) {
                    let ids: Vec<_> = (first..stop.min(first + FANOUT)).collect();
                    if let Some(i) = merge(part, kit, &ids, &mut arena, out, None)? {
                        parents.push(i);
                    }
                }
                if parents.len() == 2 {
                    merge(part, kit, &parents, &mut arena, out, None)?;
                }
            }
            run = stop;
        }
        start = end;
    }
    pin_roots(&arena, out)
}

fn pin_roots(arena: &[u32], out: &mut Cooked) -> Result<()> {
    for c in &mut out.clusters {
        if c.parent != 0 {
            continue;
        }
        let first = c.coarse_first as usize;
        c.coarse_first = u32::try_from(out.coarse_indices.len())?;
        out.coarse_indices
            .extend_from_slice(&arena[first..first + c.coarse_count as usize]);
    }
    ensure!(
        valid(&out.clusters, out.coarse_indices.len(), &out.pages, false),
        "invalid cluster hierarchy"
    );
    Ok(())
}

fn merge(
    part: &Part<'_>,
    kit: bool,
    ids: &[usize],
    arena: &mut Vec<u32>,
    out: &mut Cooked,
    rigid: Option<&mut rigid_groups::Level>,
) -> Result<Option<usize>> {
    if ids.len() < 2 {
        return Ok(None);
    }
    let mut packet = Vec::new();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut inherited = 0.0_f32;
    let mut source_count = 0;
    for &i in ids {
        let child = out.clusters[i];
        let start = child.coarse_first as usize;
        packet.extend_from_slice(&arena[start..start + child.coarse_count as usize]);
        inherited = inherited.max(child.error_m);
        source_count += child.original_count();
        for axis in 0..3 {
            min[axis] = min[axis].min(child.min[axis]);
            max[axis] = max[axis].max(child.max[axis]);
        }
    }
    // The merged patch can collapse newly interior edges. Its outer ring
    // remains locked, even next to a neighbour at a different cut.
    let before = arena.len();
    let copies = out.extra_vertices.len();
    let order: Vec<_> = (0..packet.len() / 3).collect();
    let error_m = if let Some(level) = rigid {
        let Some(error) = level.reduce(part, &out.clusters, ids, &packet, &order, arena) else {
            arena.truncate(before);
            return Ok(None);
        };
        error
    } else {
        let step = reduce::<4096>(
            part,
            &packet,
            &order,
            arena,
            kit.then_some(&mut out.extra_vertices),
        );
        // Bound accumulated displacement by the triangle inequality.
        if step == 0.0 {
            0.0
        } else {
            (inherited + step).next_up()
        }
    };
    if error_m == 0.0 || !error_m.is_finite() || out.extra_vertices.len() > 2048 {
        arena.truncate(before);
        out.extra_vertices.truncate(copies);
        return Ok(None);
    }
    // A child leaves the pinned arena only when the complete sibling
    // packet can be addressed with one page-table lookup.
    if out
        .pages
        .last()
        .is_none_or(|p| p.len() + packet.len() > PAGE_INDICES)
    {
        out.pages.push(Vec::with_capacity(PAGE_INDICES));
    }
    let page = u32::try_from(out.pages.len() - 1)?;
    let payload = out.pages.last_mut().unwrap();
    let fine_first = payload.len() as u32;
    payload.extend_from_slice(&packet);
    let id = out.clusters.len();
    let mut offset = fine_first;
    for &i in ids {
        let child = &mut out.clusters[i];
        child.parent = u32::try_from(id + 1)?;
        child.coarse_first = offset;
        offset += child.coarse_count;
    }
    out.clusters.push(Cluster {
        min,
        max,
        object_id: part.id,
        error_m,
        coarse_first: u32::try_from(before)?,
        coarse_count: (arena.len() - before) as u32,
        fine_first,
        fine_count: packet.len() as u32,
        page,
        parent: 0,
        children: ids.len() as u32,
        source_or_cone: source_count,
    });
    Ok(Some(id))
}

/// Verify both address spaces before routing an object away from its normal
/// draw. Forward-only parent links exclude cycles, even in a bad cache.
pub(crate) fn valid(nodes: &[Cluster], pinned: usize, pages: &[Vec<u32>], shared: bool) -> bool {
    // A sibling packet can mix original face offsets and simplified triples.
    // Keep the physical word length separate from the drawn index count.
    let mut totals = vec![(0u32, 0u32, 0u32, 0u32); nodes.len()];
    for (id, c) in nodes.iter().enumerate() {
        if c.coarse_count == 0 || c.coarse_count % 3 != 0 {
            return false;
        }
        if c.page != MISSING
            && !pages.get(c.page as usize).is_some_and(|p| {
                let words = if c.children != 0 {
                    totals[id].3
                } else if shared {
                    c.fine_count / 3
                } else {
                    c.fine_count
                };
                c.fine_count > 0
                    && c.fine_count % 3 == 0
                    && c.fine_first as usize + words as usize <= p.len()
            })
        {
            return false;
        }
        if c.children != 0
            && (c.page == MISSING
                || c.children < 2
                || c.children > FANOUT as u32
                || totals[id].0 != c.children
                || totals[id].1 != c.fine_count
                || totals[id].2 != c.source_or_cone)
        {
            return false;
        }
        let stored = if shared && c.page == MISSING {
            c.coarse_count / 3
        } else {
            c.coarse_count
        };
        if c.parent == 0 {
            if c.coarse_first as usize + stored as usize > pinned {
                return false;
            }
            continue;
        }
        let index = c.parent as usize - 1;
        let Some(p) = nodes.get(index) else {
            return false;
        };
        let (count, indices, source, words) = &mut totals[index];
        if index <= id
            || p.children == 0
            || p.object_id != c.object_id
            || p.error_m <= c.error_m
            || (c.children != 0 && p.parent != 0)
            || (0..3).any(|a| p.min[a] > c.min[a] || p.max[a] < c.max[a])
            || p.fine_first.checked_add(*words) != Some(c.coarse_first)
        {
            return false;
        }
        *count += 1;
        *indices = indices.saturating_add(c.coarse_count);
        *words = words.saturating_add(stored);
        *source = source.saturating_add(c.original_count());
    }
    true
}
