//! Adapter between the licensed Nanite rigid group policy in
//! nanite_pages/reduction.rs and Earth's ordered, single-page sibling cuts.
//! Earth supplies its existing independent-star simplifier and source vertices.
//! A native cut keeps its one or two 128-triangle blocks together. Its child
//! packet has one owner and either side of a page miss remains a closed cut.

use super::super::{
    CLUSTER_TRIANGLES, Cluster, Cooked, Part,
    nanite_pages::reduction::{Child, Group, Plan},
    reduce_to,
};
use anyhow::Result;
use std::collections::{HashMap, HashSet};

type Position = [u32; 3];
type Edge = [Position; 2];

fn edges<'a>(part: &'a Part<'_>, indices: &'a [u32]) -> impl Iterator<Item = Edge> + 'a {
    indices.chunks_exact(3).flat_map(move |tri| {
        let point = |i: usize| part.vertex(tri[i]).pos.map(f32::to_bits);
        let (a, b, c) = (point(0), point(1), point(2));
        [[a, b], [b, c], [c, a]]
    })
}

// Exact oriented positions are independent of UV and normal seams. The
// simplifier additionally checks the packed attributes at each candidate.
fn same_boundary(part: &Part<'_>, before: &[u32], after: &[u32]) -> bool {
    // Centers may share stationary neighbors. Reject opposing duplicate
    // triangles and newly doubled directed edges even if their signed
    // contributions would cancel in the boundary comparison.
    let mut faces = HashSet::with_capacity(after.len() / 3);
    for face in after.chunks_exact(3) {
        let mut vertices: [Position; 3] =
            std::array::from_fn(|k| part.vertex(face[k]).pos.map(f32::to_bits));
        vertices.sort_unstable();
        if vertices[0] == vertices[1] || vertices[1] == vertices[2] || !faces.insert(vertices) {
            return false;
        }
    }
    let mut balance = HashMap::<Edge, (i32, u8)>::with_capacity(before.len());
    for (indices, sign) in [(before, 1), (after, -1)] {
        for [a, b] in edges(part, indices) {
            let (edge, direction, bit) = if a < b {
                ([a, b], 1, 1)
            } else {
                ([b, a], -1, 2)
            };
            let (net, seen) = balance.entry(edge).or_default();
            *net += direction * sign;
            if sign < 0 {
                if *seen & bit != 0 {
                    return false;
                }
                *seen |= bit;
            }
        }
    }
    balance.values().all(|&(net, _)| net == 0)
}

fn sphere(c: &Cluster) -> [f32; 4] {
    let a = glam::Vec3::from(c.min);
    let b = glam::Vec3::from(c.max);
    ((a + b) * 0.5).extend((b - a).length() * 0.5).to_array()
}

#[derive(Default)]
pub(super) struct Level {
    // A non-manifold edge can include a neighbor outside the current
    // sibling packet. Never unlock it merely because two siblings touch.
    incidence: HashMap<Edge, u32>,
    generated: HashMap<usize, Group>,
}

impl Level {
    fn rebuild_edges(&mut self, part: &Part<'_>, ids: &[usize], nodes: &[Cluster], arena: &[u32]) {
        self.incidence.clear();
        for (owner, &id) in ids.iter().enumerate() {
            let c = nodes[id];
            let indices = &arena[c.coarse_first as usize..][..c.coarse_count as usize];
            for edge in edges(part, indices) {
                self.incidence
                    .entry(edge)
                    .and_modify(|id| *id = u32::MAX)
                    .or_insert(owner as u32);
            }
        }
    }

    fn owner(&self, edge: Edge) -> Option<usize> {
        let id = *self.incidence.get(&edge)?;
        (id != u32::MAX).then_some(id as usize)
    }

    // Only distances one and two can lie within a three-child packet.
    // Count a manifold edge once, regardless of UV splits or hash order.
    fn adjacency(&self, count: usize) -> Vec<[usize; 2]> {
        let mut links = vec![[0; 2]; count];
        for (&[a, b], &owner) in &self.incidence {
            if a >= b || owner == u32::MAX {
                continue;
            }
            let Some(other) = self.owner([b, a]) else {
                continue;
            };
            let here = owner as usize;
            let span = here.abs_diff(other);
            if (1..=2).contains(&span) {
                links[here.min(other)][span - 1] += 1;
            }
        }
        links
    }

    fn locks(
        &self,
        part: &Part<'_>,
        packet: &[u32],
        children: &[Child],
        plan: &Plan,
    ) -> Option<HashSet<Position>> {
        let corners: Vec<_> = edges(part, packet).collect();
        let index: HashMap<_, _> = corners
            .iter()
            .enumerate()
            .map(|(i, &e)| (e, i as u32))
            .collect();
        let owners: Vec<_> = children
            .iter()
            .enumerate()
            .flat_map(|(id, c)| std::iter::repeat_n(id, c.triangles as usize * 3))
            .collect();
        let mut external = vec![1u8; packet.len()];
        let mut pairs = Vec::new();
        for (i, &[a, b]) in corners.iter().enumerate() {
            // Open borders and ambiguous adjacency stay locked. A reverse
            // edge in this child is already internal. The Nanite merge
            // removes references to neighbors in other children together.
            if self.owner([a, b]).is_none() || self.owner([b, a]).is_none() {
                continue;
            }
            if let Some(&other) = index.get(&[b, a]) {
                if owners[i] == owners[other as usize] {
                    external[i] = 0;
                } else {
                    pairs.push((i as u32, other));
                }
            }
        }
        let counts = plan.boundary_edges(&external, pairs)?;
        Some(
            corners
                .into_iter()
                .zip(counts)
                .filter(|(_, n)| *n != 0)
                .flat_map(|(edge, _)| edge)
                .collect(),
        )
    }

    pub(super) fn reduce(
        &mut self,
        part: &Part<'_>,
        nodes: &[Cluster],
        ids: &[usize],
        packet: &[u32],
        order: &[usize],
        arena: &mut Vec<u32>,
    ) -> Option<f32> {
        let mut children = Vec::with_capacity(ids.len());
        for &id in ids {
            let c = nodes[id];
            let bounds = sphere(&c);
            let group = self.generated.get(&id);
            let count = c.coarse_count as usize / 3;
            for first in (0..count).step_by(CLUSTER_TRIANGLES) {
                children.push(Child {
                    triangles: (count - first).min(CLUSTER_TRIANGLES) as u32,
                    bounds,
                    lod_bounds: group.map_or(bounds, |g| g.lod_bounds),
                    lod_error: c.error_m,
                    mip: group.map_or(0, |g| g.mip + 1),
                });
            }
        }
        let plan = Plan::new(&children)?;
        let target = plan.targets().next()? as usize;
        if target >= order.len() || plan.max_parents > 2 {
            return None;
        }
        let locked = self.locks(part, packet, &children, &plan)?;
        let start = arena.len();
        let step = reduce_to::<4096>(part, packet, order, arena, None, target, &locked);
        let cut = &arena[start..];
        if step <= 0. || cut.len() >= packet.len() {
            return None;
        }
        // Contiguous chunks keep the original ordered faces. This split
        // cannot exceed the parent budget once the target is reached. If
        // it does exceed it, the reducer exhausted every eligible star;
        // a smaller target on the same input cannot remove more faces.
        let splits: Vec<_> = cut
            .chunks(3 * CLUSTER_TRIANGLES)
            .map(|p| (p.len() / 3) as u32)
            .collect();
        let inherited = children.iter().map(|c| c.lod_error).fold(0.0f32, f32::max);
        // Keep UE's sibling metadata. The native shader also needs an
        // accumulated displacement bound strictly larger than each child.
        let group = plan.finish(&splits, step)?;
        let error_m = group.parent_error.max((inherited + step).next_up());
        if !error_m.is_finite() || !same_boundary(part, packet, cut) {
            return None;
        }
        // The native cull still needs the union AABB, including the extents
        // of every finer cut. Check both UE spheres independently before
        // passing the group's LOD bounds on to the next reduction level.
        for [x, y, z, r] in [group.bounds, group.lod_bounds] {
            let center = glam::Vec3::new(x, y, z);
            let limit = r.next_up().powi(2);
            if cut
                .iter()
                .any(|&i| center.distance_squared(part.vertex(i).pos.into()) > limit)
            {
                return None;
            }
        }
        self.generated.insert(nodes.len(), group);
        Some(error_m)
    }
}

// Maximize the number of shared edges inside sibling packets. Preserve
// spatial order, which also preserves triangle order and source ownership.
// Equal scores keep the wider packet. Store the optimum for each suffix
// so a failed simplification can advance one child without replanning.
fn packet_widths(links: &[[usize; 2]], triangles: impl Fn(usize) -> usize) -> Vec<usize> {
    let n = links.len();
    let mut widths = vec![1; n];
    let mut best = vec![0; n + 1];
    for i in (0..n.saturating_sub(1)).rev() {
        // A pinned child can leave a stronger connected suffix intact.
        // At the second level a child may itself contain two blocks.
        // Plan::new budgets one parent per two input blocks, and this
        // renderer admits at most two parents in a single packet.
        best[i] = best[i + 1];
        let mut size = triangles(i);
        let mut internal = 0;
        for j in i + 1..(i + 3).min(n) {
            size += triangles(j);
            if size > 4 * CLUSTER_TRIANGLES { break; }
            internal += links[j - 1][0];
            if j == i + 2 { internal += links[i][1]; }
            let score = internal + best[j + 1];
            if score >= best[i] {
                best[i] = score;
                widths[i] = j + 1 - i;
            }
        }
    }
    widths
}

pub(super) fn build(parts: &[Part<'_>], arena: &mut Vec<u32>, out: &mut Cooked) -> Result<()> {
    group_with(parts, arena, out, graph_widths)
}

fn graph_widths(level: &Level, ids: &[usize], nodes: &[Cluster]) -> Vec<usize> {
    packet_widths(&level.adjacency(ids.len()), |i| nodes[ids[i]].coarse_count as usize / 3)
}

fn group_with(
    parts: &[Part<'_>],
    arena: &mut Vec<u32>,
    out: &mut Cooked,
    mut partition: impl FnMut(&Level, &[usize], &[Cluster]) -> Vec<usize>,
) -> Result<()> {
    let leaves = out.clusters.len();
    let mut begin = 0;
    for part in parts {
        let end = begin + out.clusters[begin..leaves].partition_point(|c| c.object_id == part.id);
        if part.direct_faces {
            // Neither dicing patches nor exact mask leaves can share a reduced parent.
            begin = end;
            continue;
        }
        let mut ids: Vec<_> = (begin..end).collect();
        let mut level = Level::default();
        // The native cut validator and shader admit at most two ancestors.
        // Adjacent leaves already follow spatial order within one object.
        for _ in 0..2 {
            if ids.len() < 2 {
                break;
            }
            let start = std::time::Instant::now();
            level.rebuild_edges(part, &ids, &out.clusters, arena);
            let widths = partition(&level, &ids, &out.clusters);
            *out.graph.partition.get_or_insert_default() += start.elapsed();
            let mut next = Vec::new();
            let mut remaining = &ids[..];
            while remaining.len() >= 2 {
                let width = widths[ids.len() - remaining.len()];
                if width == 1 {
                    remaining = &remaining[1..];
                    continue;
                }
                if let Some(id) = super::merge(
                    part,
                    false,
                    &remaining[..width],
                    arena,
                    out,
                    Some(&mut level),
                )? {
                    next.push(id);
                    remaining = &remaining[width..];
                } else {
                    // No legal cut. Keep the first input pinned and try the
                    // next adjacent group without changing any child data.
                    remaining = &remaining[1..];
                }
            }
            ids = next;
        }
        begin = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::{self, MISSING, hierarchy, shared};
    use crate::scene::{GpuObject, ObjectKind, Vertex};

    // Two independently indexed charts meet along x=24. Either their
    // packed normals disagree or their UV parameterizations are mirrored.
    fn charts(mapped: bool) -> (Vec<Vertex>, Vec<u32>, GpuObject) {
        let mut vertices = Vec::new();
        let mut indices = vec![u32::MAX; 3];
        for side in 0..2 {
            for y in 0..=48 {
                for x in 0..=24 {
                    let i = vertices.len() as u32 + 1;
                    let u = if side == 0 { x } else { 48 - x };
                    vertices.push(Vertex {
                        pos: [(x + side * 24) as f32, y as f32, 0.0],
                        normal: if mapped || side == 0 {
                            0x007f0000
                        } else {
                            0x006e0040
                        },
                        color: if mapped {
                            (0x3000 + u * 8) | ((0x3000 + y * 8) << 16)
                        } else {
                            0xffffffff
                        },
                    });
                    if x < 24 && y < 48 {
                        indices.extend([i, i + 1, i + 26, i, i + 26, i + 25]);
                    }
                }
            }
        }
        let object = GpuObject::new(
            ObjectKind::Model,
            [0.0; 3],
            [48.0, 48.0, 0.0],
            3,
            indices.len() as u32 - 3,
            -1,
        );
        (vertices, indices, object)
    }

    #[test]
    fn nanite_partition_keeps_the_stronger_cross_packet_connection() {
        // A fixed triple and a pair cut the 20-edge join. A pair and
        // a triple cut just one edge. Ties retain the previous grouping.
        let links = [[8, 0], [1, 0], [20, 0], [4, 0], [0, 0]];
        let width = packet_widths(&links, |_| 128);
        assert_eq!([width[0], width[width[0]]], [2, 3]);
        assert_eq!(packet_widths(&[[0, 0]; 5], |_| 128)[0], 3);
        // The edge skipping a child is internal only for the triple.
        let mut connected = links;
        connected[0][1] = 22;
        assert_eq!(packet_widths(&connected, |_| 128)[0], 3);
    }

    #[test]
    fn nanite_partition_leaves_an_island_pinned_and_never_budgets_three_large_parents() {
        let links = [[0, 0], [7, 1], [8, 0], [0, 0]];
        let widths = packet_widths(&links, |_| 128);
        assert_eq!([widths[0], widths[1]], [1, 3]);
        // A high-weight jump does not license an over-budget triple.
        let links = [[4, 40], [8, 0], [0, 0]];
        let sizes = [192, 192, 129];
        let widths = packet_widths(&links, |i| sizes[i]);
        assert_eq!([widths[0], widths[1]], [1, 2]);
        assert_eq!(packet_widths(&links, |i| [192, 192, 128][i])[0], 3);
    }

    #[test]
    fn nanite_partition_gameplay_reports_the_same_cut_on_warm_load_without_recooking() {
        let (vertices, indices, object) = charts(false);
        let objects = [object];
        let dir = std::env::temp_dir().join(format!(
            "eo-camera-graph-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let load = |enabled| cluster_geometry::cook_camera_pages(
            &vertices, &indices, &objects, &[0], Some(&dir), &[], enabled,
        ).unwrap();
        let cold = load(true);
        let warm = load(true);
        let off = load(false);
        assert!(!cold.cache_hit && warm.cache_hit && !off.cache_hit);
        assert!(cold.runtime.is_some() && warm.runtime.is_some());
        assert_eq!(cold.cache_id, warm.cache_id);
        assert_ne!(off.cache_id, warm.cache_id);
        let a = cold.graph.json(cold.page_report);
        let b = warm.graph.json(warm.page_report);
        let c = off.graph.json(off.page_report);
        assert_eq!(a["state"], "active");
        assert_eq!(c["state"], "disabled");
        assert_eq!(a["source_triangles"], object.index_count / 3);
        assert_eq!(a["source_triangles"], c["source_triangles"]);
        assert!(a["parents"].as_u64().unwrap() > 0);
        assert!(a["root_triangles"].as_u64().unwrap() < u64::from(object.index_count / 3));
        assert!(a["max_root_error_bound_m"].as_f64().unwrap() > 0.);
        assert!(a["build_ms"].as_f64().unwrap() >= a["partition_ms"].as_f64().unwrap());
        assert!(b["build_ms"].is_null() && b["partition_ms"].is_null());
        assert!(c["partition_ms"].is_null());
        for name in ["state", "roots", "parents", "source_triangles", "root_triangles", "max_root_error_bound_m"] {
            assert_eq!(a[name], b[name], "field {name}");
        }
        eprintln!("camera graph enabled={a} cached={b} disabled={c}");
        drop((cold, warm, off));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn nanite_partition_compares_equal_input_error_cost_and_open_edges() {
        use std::time::{Duration, Instant};
        for mapped in [false, true] {
            let (mut vertices, indices, object) = charts(mapped);
            // A gently corrugated surface on both sides of the chart cut.
            for v in &mut vertices {
                v.pos[2] = 0.2 * (v.pos[0] * 0.35).sin() * (v.pos[1] * 0.31).cos();
            }
            let objects = [GpuObject {
                min: [0., 0., -0.2],
                max: [48., 48., 0.2],
                ..object
            }];
            let mut parts = cluster_geometry::select(&vertices, &indices, &objects, &[0]);
            parts[0].packed_uv0 = mapped;
            let part = &parts[0];
            for graph in [false, true] {
                let begin = Instant::now();
                let mut offsets = Vec::new();
                let mut mesh =
                    cluster_geometry::build(&parts, false, false, Some(&mut offsets)).unwrap();
                let mut arena = std::mem::take(&mut mesh.coarse_indices);
                let mut partition_time = Duration::ZERO;
                group_with(&parts, &mut arena, &mut mesh, |level, ids, nodes| {
                    let start = Instant::now();
                    let widths = if graph {
                        graph_widths(level, ids, nodes)
                    } else {
                        (0..ids.len()).map(|i| (ids.len() - i).min(3)).collect()
                    };
                    partition_time += start.elapsed();
                    widths
                })
                .unwrap();
                hierarchy::pin_roots(&arena, &mut mesh).unwrap();
                let build_time = begin.elapsed();
                assert!(same_boundary(part, part.indices, &mesh.coarse_indices));
                assert!(mesh.coarse_indices.len() <= part.indices.len());
                let root_error = mesh
                    .clusters
                    .iter()
                    .filter(|c| c.parent == 0)
                    .map(|c| c.error_m)
                    .fold(0f32, f32::max);
                // Measure the vertical residual of the coarsest triangles
                // at every original grid vertex, including the shared seam.
                let mut max_error = 0f32;
                for v in &vertices {
                    let p = glam::Vec3::from(v.pos);
                    let mut covered = false;
                    for face in mesh.coarse_indices.chunks_exact(3) {
                        let [a, b, c] =
                            [0, 1, 2].map(|k| glam::Vec3::from(part.vertex(face[k]).pos));
                        let ab = b - a;
                        let ac = c - a;
                        let ap = p - a;
                        let det = ab.cross(ac).z;
                        if det == 0. {
                            continue;
                        }
                        let u = ap.cross(ac).z / det;
                        let w = ab.cross(ap).z / det;
                        if u >= 0. && w >= 0. && u + w <= 1. {
                            let error = (ap.z - u * ab.z - w * ac.z).abs();
                            max_error = max_error.max(error);
                            covered = true;
                            break;
                        }
                    }
                    assert!(covered, "uncovered source sample {p:?}");
                }
                assert!(root_error.is_finite() && max_error <= root_error);
                eprintln!(
                    "graph={graph} uv={mapped} roots={} max_height_m={max_error} bound_m={root_error} partition={partition_time:?} build={build_time:?}",
                    mesh.coarse_indices.len() / 3
                );
                shared::pack(&mut mesh, &offsets).unwrap();
                assert!(shared::valid_sources(&mesh, &parts));
            }
        }
    }

    #[test]
    fn rigid_groups_preserve_open_cuts_and_packed_seams() {
        for mapped in [false, true] {
            let (vertices, indices, object) = charts(mapped);
            let objects = [
                object,
                GpuObject {
                    material: 91,
                    ..object
                },
            ];
            let mut parts = cluster_geometry::select(&vertices, &indices, &objects, &[0, 1]);
            for p in &mut parts {
                p.packed_uv0 = mapped;
            }
            let mut offsets = Vec::new();
            let mut mesh =
                cluster_geometry::build(&parts, false, false, Some(&mut offsets)).unwrap();
            let pinned = mesh.coarse_indices.len();
            hierarchy::build_nanite_groups(&parts, &mut mesh).unwrap();
            assert!(
                mesh.coarse_indices.len() < pinned,
                "no legal parent, mapped={mapped}"
            );
            for p in &parts {
                let mut parents = 0;
                for node in mesh
                    .clusters
                    .iter()
                    .filter(|c| c.object_id == p.id && c.children > 0)
                {
                    parents += 1;
                    let data = if node.parent == 0 {
                        &mesh.coarse_indices
                    } else {
                        let parent = mesh.clusters[node.parent as usize - 1];
                        &mesh.pages[parent.page as usize]
                    };
                    let coarse = &data[node.coarse_first as usize..][..node.coarse_count as usize];
                    let fine = &mesh.pages[node.page as usize][node.fine_first as usize..]
                        [..node.fine_count as usize];
                    let limit = (fine.len() / 3).div_ceil(2 * CLUSTER_TRIANGLES);
                    assert!((coarse.len() / 3).div_ceil(CLUSTER_TRIANGLES) <= limit);
                    assert!(same_boundary(p, fine, coarse));
                    for face in coarse.chunks_exact(3) {
                        // A contraction to a geometrically coincident corner
                        // in the other chart would change normals or UVs.
                        let side = |i: u32| (i - 1) / (25 * 49);
                        assert!(face.iter().all(|&i| side(i) == side(face[0])));
                        if mapped {
                            let uv = |i| {
                                let word = p.vertex(i).color;
                                glam::IVec2::new((word & 65535) as i32, (word >> 16) as i32)
                            };
                            let orientation =
                                (uv(face[1]) - uv(face[0])).perp_dot(uv(face[2]) - uv(face[0]));
                            assert_eq!(
                                orientation.signum(),
                                if side(face[0]) == 0 { 1 } else { -1 }
                            );
                        }
                    }
                }
                assert!(parents > 0);
            }
            shared::pack(&mut mesh, &offsets).unwrap();
            assert!(shared::valid_sources(&mesh, &parts));
            assert_eq!(mesh.object_ids, [0, 1]);
        }
    }

    #[test]
    fn rigid_groups_keep_irreducible_faces_and_reject_doubled_edges() {
        let (vertices, _, mut object) = charts(false);
        let mut indices = vec![u32::MAX; 3];
        for _ in 0..300 {
            indices.extend([1, 2, 27]);
        }
        object.index_count = 900;
        let objects = [object];
        let parts = cluster_geometry::select(&vertices, &indices, &objects, &[0]);
        let mut offsets = Vec::new();
        let mut mesh = cluster_geometry::build(&parts, false, false, Some(&mut offsets)).unwrap();
        let original = mesh.coarse_indices.clone();
        hierarchy::build_nanite_groups(&parts, &mut mesh).unwrap();
        assert_eq!(mesh.coarse_indices, original);
        assert!(
            mesh.clusters
                .iter()
                .all(|c| c.page == MISSING && c.parent == 0)
        );
        shared::pack(&mut mesh, &offsets).unwrap();
        assert!(shared::valid_sources(&mesh, &parts));
        let p = &parts[0];
        assert!(!same_boundary(p, &[], &[1, 2, 27, 27, 2, 1]));
        let nonmanifold = [1, 2, 27, 2, 1, 26, 1, 2, 28];
        assert!(!same_boundary(p, &nonmanifold, &nonmanifold));
    }
}
