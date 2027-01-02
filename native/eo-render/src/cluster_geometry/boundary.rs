//! Diagnostic for fresh static shared cooks, before the camera can rewrite
//! any ranges. Check each selectable cut directly against its source faces.
//! A group merge already checks its immediate children. Here their original
//! descendants are recovered from the final shared page addresses instead.

use super::{Cooked, GpuObject, MISSING, Part, Vertex, checked_part, shared};
use glam::DVec3;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Summary {
    cuts: u32,
    parents: u32,
    open_edges: u64,
    changed_edges: u64,
    samples: u64,
    max_error_m: f64,
    over_bound: u32,
}

impl Summary {
    pub(super) fn json(self) -> Value {
        json!({
            "reduced_cuts": self.cuts, "parent_cuts": self.parents,
            "source_open_edges": self.open_edges, "changed_edges": self.changed_edges,
            "corner_and_centroid_samples": self.samples,
            "max_sample_error_m": (self.samples != 0).then_some(self.max_error_m),
            "cuts_over_bound": self.over_bound,
        })
    }

    fn include(&mut self, other: Self) {
        self.cuts += other.cuts;
        self.parents += other.parents;
        self.open_edges += other.open_edges;
        self.changed_edges += other.changed_edges;
        self.samples += other.samples;
        self.max_error_m = self.max_error_m.max(other.max_error_m);
        self.over_bound += other.over_bound;
    }
}

// The plane projection is closest inside a triangle. Else the closest point
// is on an edge, including the degenerate segment or point cases.
fn distance2(p: DVec3, [a, b, c]: [DVec3; 3]) -> f64 {
    let edges = [(a, b), (b, c), (c, a)];
    let n = (b - a).cross(c - a);
    if n.length_squared() > 0.
        && edges
            .iter()
            .all(|&(u, v)| n.dot((v - u).cross(p - u)) >= 0.)
    {
        return n.dot(p - a).powi(2) / n.length_squared();
    }
    edges
        .into_iter()
        .map(|(u, v)| {
            let d = v - u;
            let t = if d == DVec3::ZERO {
                0.
            } else {
                (p - u).dot(d) / d.length_squared()
            };
            p.distance_squared(u + d * t.clamp(0., 1.))
        })
        .fold(f64::INFINITY, f64::min)
}

fn compare(part: &Part<'_>, source: &[u32], cut: &[u32], bound: f32) -> Summary {
    let mut edges = HashMap::new();
    let point = |id| part.vertex(id).pos;
    let positions = |tri: &[u32]| [0, 1, 2].map(|k| DVec3::from(point(tri[k]).map(f64::from)));
    // Opposite directed occurrences cancel. Count each geometric segment
    // once per cut even when packed normals split the source vertex.
    for (side, indices) in [source, cut].into_iter().enumerate() {
        for face in indices.chunks_exact(3) {
            let p = [0, 1, 2].map(|k| point(face[k]).map(f32::to_bits));
            for (u, v) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
                if u == v {
                    continue;
                }
                let counts = edges.entry((u.min(v), u.max(v))).or_insert([0i32; 2]);
                counts[side] += if u < v { 1 } else { -1 };
            }
        }
    }
    let triangles: Vec<_> = cut.chunks_exact(3).map(positions).collect();
    let mut worst = 0f64;
    for face in source.chunks_exact(3) {
        let [a, b, c] = positions(face);
        for p in [a, b, c, (a + b + c) / 3.] {
            let d = triangles
                .iter()
                .map(|&t| distance2(p, t))
                .fold(f64::INFINITY, f64::min);
            worst = worst.max(d);
        }
    }
    Summary {
        cuts: 1,
        open_edges: edges.values().filter(|e| e[0] != 0).count() as u64,
        changed_edges: edges.values().filter(|e| e[0] != e[1]).count() as u64,
        samples: 4 * (source.len() / 3) as u64,
        max_error_m: worst.sqrt(),
        over_bound: u32::from(worst.sqrt() > f64::from(bound)),
        ..Default::default()
    }
}

impl Cooked {
    /// Opt-in startup evidence for a validated mesh straight from the cook.
    /// A warm directory retains offsets but cannot certify edges of unseen
    /// fine pages. Never read the pages solely to populate this report.
    pub fn audit_boundaries(
        &mut self,
        vertices: &[Vertex],
        indices: &[u32],
        objects: &[GpuObject],
    ) -> Option<Value> {
        self.graph.boundaries = None;
        if self.cache_hit
            || self.graph.build.is_none()
            || self.runtime.is_some()
            || !self.shared
            || !self.page_report.applied
            || self.stream_kit.is_some()
            || self.object_ids.is_empty()
            || !self.extra_vertices.is_empty()
        {
            return None;
        }
        let mut groups: HashMap<_, Vec<usize>> = HashMap::new();
        for (id, c) in self.clusters.iter().enumerate() {
            groups.entry(c.object_id).or_default().push(id);
        }
        let mut total = Summary::default();
        let mut rows = Vec::new();
        for &id in &self.object_ids {
            let part = checked_part(vertices, indices, objects.get(id as usize)?, id, true)?;
            let mut hash = Sha256::new();
            hash.update(bytemuck::cast_slice::<u32, u8>(part.indices));
            for &index in part.indices {
                hash.update(bytemuck::bytes_of(&part.vertex(index)));
            }
            let sha: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
            let mut stats = Summary::default();
            let mut parent = None;
            let mut roots = 0;
            let mut max_bound = 0f32;
            let mut originals = HashMap::<usize, Vec<u32>>::new();
            // Reuse the draw selector's stable IDs. A parent is stored as its
            // ID plus one, or zero for roots. Include pinned children too.
            let mut nodes = Vec::new();
            for i in groups.remove(&id)? {
                let c = &self.clusters[i];
                nodes.push([
                    u32::try_from(i).ok()?,
                    c.parent,
                    c.original_count() / 3,
                    c.coarse_count / 3,
                ]);
                let mut source = originals.remove(&i).unwrap_or_default();
                if c.children == 0 {
                    for &offset in shared::faces(self, c) {
                        source.extend_from_slice(part.indices.get(offset as usize..)?.get(..3)?);
                    }
                }
                if source.len() != c.original_count() as usize {
                    return None;
                }
                let storage = if let Some(p) = c.parent.checked_sub(1) {
                    originals
                        .entry(p as usize)
                        .or_default()
                        .extend_from_slice(&source);
                    self.pages
                        .get(self.clusters.get(p as usize)?.page as usize)?
                } else {
                    roots += c.coarse_count / 3;
                    max_bound = max_bound.max(c.error_m);
                    &self.coarse_indices
                };
                if c.page == MISSING {
                    continue;
                }
                let cut = storage
                    .get(c.coarse_first as usize..)?
                    .get(..c.coarse_count as usize)?;
                for &i in cut {
                    vertices.get(i.checked_add_signed(part.object.base_vertex)? as usize)?;
                }
                let mut result = compare(&part, &source, cut, c.error_m);
                if c.children != 0 {
                    result.parents = 1;
                    if parent.is_none() {
                        parent = Some(json!({
                            "id": i, "source": c.original_count()/3,
                            "children": c.fine_count/3, "cut": c.coarse_count/3,
                            "bound_m": c.error_m, "comparison": result.json(),
                        }));
                    }
                }
                stats.include(result);
            }
            if !originals.is_empty() {
                return None;
            }
            total.include(stats);
            rows.push(json!({
                "object": id, "source_sha256": sha,
                "source": part.indices.len()/3, "roots": roots, "bound_m": max_bound,
                "first_parent": parent, "comparison": stats.json(), "nodes": nodes,
            }));
        }
        if !groups.is_empty() {
            return None;
        }
        self.graph.boundaries = Some(total);
        Some(
            json!({"graph": self.page_report.nanite_groups, "summary": total.json(), "objects": rows}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::{cook_camera_pages, test_grid};

    #[test]
    fn nanite_partition_audit_compares_identical_sources_and_omits_cached_results() {
        let (v, ix, o) = test_grid(48);
        let objects = [o];
        let inspect = |graph| {
            let mut mesh = cook_camera_pages(&v, &ix, &objects, &[0], None, &[], graph).unwrap();
            assert!(mesh.graph.json(mesh.page_report)["boundary_audit"].is_null());
            let result = mesh.audit_boundaries(&v, &ix, &objects).unwrap();
            let summary = &result["summary"];
            assert_eq!(
                summary,
                &mesh.graph.json(mesh.page_report)["boundary_audit"]
            );
            assert!(summary["reduced_cuts"].as_u64().unwrap() > 0);
            assert!(summary["source_open_edges"].as_u64().unwrap() > 0);
            assert!(summary["corner_and_centroid_samples"].as_u64().unwrap() > 0);
            assert_eq!(summary["changed_edges"], 0);
            assert_eq!(summary["cuts_over_bound"], 0);
            assert_eq!(result["graph"], graph);
            assert_eq!(result["objects"][0]["source"], o.index_count / 3);
            let nodes = result["objects"][0]["nodes"].as_array().unwrap();
            assert_eq!(nodes.len(), mesh.clusters.len());
            for (i, c) in mesh.clusters.iter().enumerate() {
                let node = &nodes[i];
                assert_eq!(node[0], i);
                assert_eq!(node[1], c.parent);
                assert_eq!(node[2], c.original_count() / 3);
                assert_eq!(node[3], c.coarse_count / 3);
                if c.children != 0 {
                    let children: Vec<_> = nodes.iter().filter(|n| n[1] == i + 1).collect();
                    assert_eq!(children.len(), c.children as usize);
                    let triangles: u64 = children.iter().map(|n| n[3].as_u64().unwrap()).sum();
                    assert_eq!(triangles, u64::from(c.fine_count / 3));
                }
            }
            mesh.cache_hit = true;
            assert!(mesh.audit_boundaries(&v, &ix, &objects).is_none());
            assert!(mesh.graph.json(mesh.page_report)["boundary_audit"].is_null());
            result
        };
        let graph = inspect(true);
        let ordinary = inspect(false);
        assert_eq!(
            graph["objects"][0]["source_sha256"].as_str().unwrap().len(),
            64
        );
        assert_eq!(
            graph["objects"][0]["source_sha256"],
            ordinary["objects"][0]["source_sha256"]
        );
        assert!(graph["summary"]["parent_cuts"].as_u64().unwrap() > 0);
        let parent = &graph["objects"][0]["first_parent"];
        assert!(parent["source"].as_u64().unwrap() > parent["cut"].as_u64().unwrap());
        assert_eq!(parent["comparison"]["changed_edges"], 0);
    }

    #[test]
    fn nanite_partition_audit_separates_orientation_from_surface_error() {
        let (v, ix, o) = test_grid(2);
        let part = checked_part(&v, &ix, &o, 0, false).unwrap();
        let triangle = [0, 2, 8];
        let reverse = compare(&part, &triangle, &[0, 8, 2], 1.);
        assert_eq!(reverse.open_edges, 3);
        assert_eq!(reverse.changed_edges, 3);
        assert_eq!(reverse.max_error_m, 0.);
        // Project away the raised center of the grid without changing the outline.
        let source = [0, 2, 4, 2, 8, 4, 8, 6, 4, 6, 0, 4];
        let result = compare(&part, &source, &[0, 2, 8, 0, 8, 6], 0.2);
        assert_eq!(result.open_edges, 4);
        assert_eq!(result.changed_edges, 0);
        assert_eq!(result.max_error_m, 0.25);
        assert_eq!(result.over_bound, 1);
        // Equal endpoints form a segment, not a zero-distance face.
        assert_eq!(distance2(DVec3::Y, [DVec3::ZERO, DVec3::X, DVec3::X]), 1.);
    }
}
