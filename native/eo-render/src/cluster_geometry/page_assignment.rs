//! Earth integration for the optional static page layout.
//! The optional layout uses a separate cache key. Rejection keeps the original mesh.
use super::{Cooked, MISSING, PAGE_INDICES, Part, hierarchy, nanite_pages, shared};

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct PageReport {
    pub requested: bool,
    pub applied: bool,
    pub nanite_lod: bool,
    pub nanite_groups: bool,
    pub fallback: Option<&'static str>,
    pub original_pages: usize,
    pub payload_bytes: usize,
    pub peak_payload_bytes: usize,
}

impl PageReport {
    pub(super) fn applied(mesh: &Cooked, original_pages: usize) -> Self {
        Self {
            applied: true,
            original_pages,
            ..Self::new(mesh, None)
        }
    }

    pub fn skipped(mesh: &Cooked, reason: &'static str) -> Self {
        Self::new(mesh, Some(reason))
    }

    fn new(mesh: &Cooked, fallback: Option<&'static str>) -> Self {
        Self {
            requested: true,
            applied: false,
            nanite_lod: false,
            nanite_groups: false,
            fallback,
            original_pages: mesh.pages.len(),
            payload_bytes: mesh.pages.iter().map(Vec::len).sum::<usize>() * 4,
            peak_payload_bytes: mesh.pages.iter().map(Vec::len).max().unwrap_or(0) * 4,
        }
    }
}

// The two valid hierarchies can co-reside on different pages. Compare the
// content of each logical cut, never the residency of a physical page number.
fn same_geometry(old: &Cooked, new: &Cooked) -> bool {
    fn coarse<'a>(mesh: &'a Cooked, c: &super::Cluster) -> &'a [u32] {
        let source = if c.parent == 0 {
            &mesh.coarse_indices
        } else {
            &mesh.pages[mesh.clusters[c.parent as usize - 1].page as usize]
        };
        let words = if c.page == MISSING {
            c.coarse_count / 3
        } else {
            c.coarse_count
        };
        &source[c.coarse_first as usize..][..words as usize]
    }
    old.clusters.len() == new.clusters.len()
        && old.clusters.iter().zip(&new.clusters).all(|(a, b)| {
            (a.page == MISSING) == (b.page == MISSING)
                && coarse(old, a) == coarse(new, b)
                && (a.children != 0 || shared::faces(old, a) == shared::faces(new, b))
        })
}

pub(super) fn apply(mesh: &mut Cooked, parts: &[Part<'_>]) {
    mesh.page_report = match candidate(mesh, parts) {
        Ok(planned) => {
            let report = PageReport::applied(&planned, mesh.pages.len());
            mesh.clusters = planned.clusters;
            mesh.pages = planned.pages;
            report
        }
        Err(why) => PageReport::skipped(mesh, why),
    };
}

fn candidate(mesh: &Cooked, parts: &[Part<'_>]) -> Result<Cooked, &'static str> {
    if !mesh.shared
        || !mesh.packets.is_empty()
        || mesh.stream_kit.is_some()
        || !mesh.extra_vertices.is_empty()
    {
        return Err("requires static shared geometry");
    }
    // An irreducible mesh still has a legal root cut, with no page I/O.
    if mesh.clusters.is_empty() {
        return Err("no static clusters");
    }
    if !hierarchy::valid(&mesh.clusters, mesh.coarse_indices.len(), &mesh.pages, true) {
        return Err("invalid shared hierarchy");
    }
    let entries: Vec<_> = mesh
        .clusters
        .iter()
        .map(|c| nanite_pages::Entry {
            object_id: c.object_id,
            center: std::array::from_fn(|a| c.min[a].midpoint(c.max[a])),
            children: c.children,
            parent: c.parent,
            coarse_count: c.coarse_count,
            fine_count: c.fine_count,
            address: nanite_pages::Address {
                page: c.page,
                fine_first: c.fine_first,
                coarse_first: c.coarse_first,
            },
        })
        .collect();
    // The pilot caps packed representations per slot independently of the
    // byte limit. A compressed leaf and its coarse packet are separate.
    let limits = nanite_pages::Limits {
        bytes: (PAGE_INDICES * 4) as u32,
        clusters: 128,
    };
    let plan = nanite_pages::plan(&entries, &mesh.pages, limits).map_err(|error| {
        use nanite_pages::Rejected::*;
        match error {
            InvalidLimits => "invalid slot budget",
            InvalidHierarchy => "unsupported hierarchy",
            InvalidPayload => "invalid page payload",
            OversizedPacket(_) => "sibling packet exceeds slot budget",
        }
    })?;
    if plan.pages.len() > mesh.pages.len() {
        return Err("plan needs more pages");
    }
    if plan.addresses.len() != mesh.clusters.len()
        || plan.pages.iter().any(|p| p.len() > PAGE_INDICES)
        || plan.pages.iter().map(Vec::len).sum::<usize>()
            != mesh.pages.iter().map(Vec::len).sum::<usize>()
    {
        return Err("payload size mismatch");
    }
    let mut next = Cooked {
        shared: true,
        coarse_indices: mesh.coarse_indices.clone(),
        clusters: mesh.clusters.clone(),
        pages: plan.pages,
        ..Default::default()
    };
    for (node, a) in next.clusters.iter_mut().zip(plan.addresses) {
        node.page = a.page;
        node.fine_first = a.fine_first;
        node.coarse_first = a.coarse_first;
    }
    if !hierarchy::valid(&next.clusters, next.coarse_indices.len(), &next.pages, true)
        || !shared::valid_sources(&next, parts)
        || !same_geometry(mesh, &next)
    {
        return Err("planned cut or source mismatch");
    }
    Ok(next)
}
