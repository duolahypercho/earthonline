// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. This file contains Modified Code under that EULA.
//
// Rigid triangle subset of Unreal Engine 5.9.0-release at
// https://github.com/UnrealEngine/UnrealEngine/tree/3eff67728f3af055923319b71972e86b39cc77bd
// Engine/Source/Developer/NaniteBuilder/Private/ClusterDAG.cpp
//   730–761 GetMaxParents, GroupTriangleClusters, 1128–1174, 1271–1306 root,
//   1310–1379 SplitCluster, 1381–1482 and 1556–1598 ReduceGroup.
//   SHA-256 8364c04ece248ebe352f1485a79eae0c07c317e2430b969af0d9fe83d40591d4
// Engine/Source/Developer/NaniteBuilder/Private/ClusterDAG.h:34–39 FClusterGroup
//   SHA-256 d68c8a744ade6c1479f6e840aea6a5fae6ee38f0b69385a81192e7617ea1acbc
// Engine/Source/Developer/NaniteBuilder/Private/Cluster.h:271,308–321
//   SHA-256 5d279f0ed8958f38b8b4464f88b20c0ea8ae03be9e55bd388ada502634a089bb
// Engine/Source/Developer/NaniteBuilder/Private/Cluster.cpp
//   275,447,751–790 FCluster, 956–961,1070–1085,1124–1153 SimplifyTriangles.
//   SHA-256 4060bee34334e1fa29bb49aae147606f69f83748f22a407ae42977413e76695d
// Engine/Source/Runtime/Core/Private/Math/Sphere.cpp:82–127 ConstructFromSpheres
//   SHA-256 0c59d259082cf30e1d967bfbfc71858ecf5b6fde0a2b3cdc5b3e8bfa34673b0f
// Engine/Source/Runtime/Core/Public/Math/Sphere.h:326–366 operator+=
//   SHA-256 8fcae05f11b9e764a48d04dbdd48fa0a602f4d98bd4abff6be2af49924dda927
//
// The caller supplies the partition, simplifier and actual split sizes. No
// mesh mutation, instance transforms, voxel fallback or curve simplification.

use super::bvh::{Leaf, enclosing_sphere};

const CLUSTER_SIZE: u32 = 128;
const MAX_GROUP_SIZE: usize = 32;

/// One rigid input cluster. Spheres are [center.xyz, radius] in mesh space.
/// The geometric sphere can be tighter than the inherited LOD sphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Child {
    pub triangles: u32,
    pub bounds: [f32; 4],
    pub lod_bounds: [f32; 4],
    pub lod_error: f32,
    pub mip: u32,
}

fn valid_sphere(sphere: [f32; 4]) -> bool {
    sphere[3] >= 0.0 && sphere.iter().all(|v| v.is_finite())
}

impl Child {
    fn valid(self) -> bool {
        (1..=CLUSTER_SIZE).contains(&self.triangles)
            && valid_sphere(self.bounds)
            && valid_sphere(self.lod_bounds)
            && self.lod_error.is_finite()
            && self.lod_error >= 0.0
            && self.mip <= i32::MAX as u32
    }
}

/// Every parent generated from this group takes the same lod_bounds and
/// parent_error. Its own geometry bounds are recomputed after partitioning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Group {
    pub bounds: [f32; 4],
    pub lod_bounds: [f32; 4],
    pub parent_error: f32,
    /// Maximum child mip. The next level's generated clusters use mip + 1.
    pub mip: u32,
}

impl Group {
    /// A single remaining cluster ends reduction. Its own LOD error stays
    /// intact. The caller can clear all external edges at this final level.
    pub(crate) fn root(child: Child) -> Option<Self> {
        child.valid().then_some(Self {
            bounds: child.bounds,
            lod_bounds: child.lod_bounds,
            parent_error: 1.0e10,
            mip: child.mip,
        })
    }
}

pub(crate) struct Plan {
    pub max_parents: u32,
    edge_ends: Vec<u32>,
    group: Group,
}

impl Plan {
    /// GetMaxParents counts triangle material entries, including small
    /// clusters. A single cluster is already a root. Larger levels must
    /// first be partitioned into groups of at most 32.
    pub(crate) fn new(children: &[Child]) -> Option<Self> {
        if !(2..=MAX_GROUP_SIZE).contains(&children.len()) {
            return None;
        }
        let mut triangles = 0;
        let mut edge_ends = Vec::with_capacity(children.len());
        let mut mip = 0;
        let mut parent_error = 0.0f32;
        let mut parts = [Leaf::default(); MAX_GROUP_SIZE];
        let parts = &mut parts[..children.len()];
        for (child, part) in children.iter().zip(parts.iter_mut()) {
            if !child.valid() || child.mip == i32::MAX as u32 {
                return None;
            }
            triangles += child.triangles;
            edge_ends.push(3 * triangles);
            mip = mip.max(child.mip);
            parent_error = parent_error.max(child.lod_error);
            part.lod_bounds = child.bounds;
        }
        let bounds = enclosing_sphere(parts);
        for (child, part) in children.iter().zip(parts.iter_mut()) {
            part.lod_bounds = child.lod_bounds;
        }
        let lod_bounds = enclosing_sphere(parts);
        if !valid_sphere(bounds) || !valid_sphere(lod_bounds) {
            return None;
        }
        Some(Self {
            max_parents: triangles.div_ceil(2 * CLUSTER_SIZE),
            edge_ends,
            group: Group {
                bounds,
                lod_bounds,
                parent_error,
                mip,
            },
        })
    }

    /// Total triangle targets. Start each attempt from the original merged
    /// children, including their boundary counts. A target at or above the
    /// input count leaves geometry unchanged with zero simplification error.
    pub(crate) fn targets(&self) -> impl Iterator<Item = u32> {
        (CLUSTER_SIZE / 2 + 2..CLUSTER_SIZE)
            .step_by(2)
            .rev()
            .map(|per_parent| per_parent * self.max_parents)
    }

    /// Recompute a merged group's external edge counts. Entries and directed
    /// adjacency pairs use corner indices in the concatenated child meshes.
    /// Each remaining nonzero count locks both endpoint positions. An edge
    /// can have multiple neighbors, including one still outside this group.
    pub(crate) fn boundary_edges(
        &self,
        external: &[u8],
        adjacency: impl IntoIterator<Item = (u32, u32)>,
    ) -> Option<Vec<u8>> {
        let end = *self.edge_ends.last()?;
        if external.len() != end as usize {
            return None;
        }
        let child_of = |edge| self.edge_ends.partition_point(|&limit| limit <= edge);
        let mut counts = external.to_vec();
        for (edge, neighbor) in adjacency {
            if edge >= end || neighbor >= end {
                return None;
            }
            if child_of(edge) != child_of(neighbor) {
                let count = &mut counts[edge as usize];
                *count = count.saturating_sub(1);
            }
        }
        Some(counts)
    }

    /// SplitCluster uses one parent for up to 128 triangles. Larger results
    /// use the actual partition sizes (124–128 is the partitioner's target).
    /// A failed split retries at the next target. Measured error is a linear
    /// distance in mesh space, already unscaled by the simplifier.
    pub(crate) fn finish(&self, parent_triangles: &[u32], simplify_error: f32) -> Option<Group> {
        if !simplify_error.is_finite()
            || simplify_error < 0.0
            || parent_triangles.is_empty()
            || parent_triangles.len() > self.max_parents as usize
            || parent_triangles
                .iter()
                .any(|n| !(1..=CLUSTER_SIZE).contains(n))
        {
            return None;
        }
        let total = parent_triangles.iter().sum::<u32>();
        if total > *self.edge_ends.last()? / 3
            || (total <= CLUSTER_SIZE && parent_triangles.len() != 1)
        {
            return None;
        }
        Some(Group {
            parent_error: self.group.parent_error.max(simplify_error),
            ..self.group
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn child(triangles: u32) -> Child {
        Child {
            triangles,
            bounds: [0.0, -2.0, -4.0, 0.625],
            lod_bounds: [0.0, -1.5, -4.0, 2.5],
            lod_error: 0.0,
            mip: 0,
        }
    }

    #[test]
    fn parent_budget_counts_faces_and_retries_from_the_original_group() {
        let one = Plan::new(&[child(128), child(128)]).unwrap();
        assert_eq!(one.max_parents, 1);
        let targets: Vec<_> = one.targets().collect();
        assert_eq!(targets.len(), 31);
        assert_eq!(targets[0], 126);
        assert_eq!(targets[30], 66);
        assert!(targets.windows(2).all(|p| p[0] - p[1] == 2));
        assert!(one.finish(&[129], 1.0).is_none());
        assert!(one.finish(&[128], 1.0).is_some());

        let two = Plan::new(&[child(128), child(128), child(1)]).unwrap();
        assert_eq!(two.max_parents, 2);
        assert_eq!(two.targets().take(2).collect::<Vec<_>>(), [252, 248]);
        assert_eq!(two.targets().last(), Some(132));
        // An over-budget partition may fail even at the requested triangle count.
        assert!(two.finish(&[124, 124, 4], 5.0).is_none());
        let accepted = two.finish(&[124, 124], 0.25).unwrap();
        assert_eq!(accepted.parent_error, 0.25);
        assert!(two.finish(&[128], 0.25).is_some());
        assert!(two.finish(&[64, 64], 0.25).is_none());
    }

    #[test]
    fn small_exact_merge_retains_equal_error_and_root_has_its_own_threshold() {
        let a = Child {
            lod_error: 1.5,
            mip: 3,
            ..child(24)
        };
        let plan = Plan::new(&[a, child(32)]).unwrap();
        assert_eq!(plan.targets().next(), Some(126));
        let merged = plan.finish(&[56], 0.0).unwrap();
        assert_eq!(merged.parent_error, a.lod_error);
        assert_eq!(merged.mip, 3);
        let final_cluster = Child {
            lod_bounds: merged.lod_bounds,
            lod_error: merged.parent_error,
            mip: merged.mip + 1,
            ..child(56)
        };
        let root = Group::root(final_cluster).unwrap();
        assert_eq!(root.parent_error, 1.0e10);
        assert_eq!(root.mip, 4);
        assert_eq!(root.bounds, final_cluster.bounds);
        assert_eq!(root.lod_bounds, final_cluster.lod_bounds);
        assert_eq!(final_cluster.lod_error, 1.5);
    }

    #[test]
    fn geometric_and_lod_spheres_match_the_three_child_cpp_fixture() {
        let b = Child {
            bounds: [1.25, 5.0, -1.0, 0.875],
            lod_bounds: [1.0, 5.5, -1.0, 2.625],
            lod_error: 0.125,
            mip: 7,
            ..child(115)
        };
        let c = Child {
            bounds: [2.5, 1.0, 2.0, 1.125],
            lod_bounds: [2.0, 1.5, 2.0, 2.75],
            lod_error: 0.25,
            mip: 6,
            ..child(102)
        };
        let plan = Plan::new(&[child(128), b, c]).unwrap();
        let group = plan.finish(&[124, 116], 0.625).unwrap();
        assert_eq!(group.mip, 7);
        assert_eq!(group.parent_error, 0.625);
        assert_eq!(
            group.bounds.map(f32::to_bits),
            [0x3f687344, 0x3fc363a9, 0xbfe90f48, 0x40a98554]
        );
        assert_eq!(
            group.lod_bounds.map(f32::to_bits),
            [0x3f2e3201, 0x3fff0e6e, 0xbffab4fe, 0x40de74d3]
        );
        assert_eq!(plan.finish(&[120, 120], 0.125).unwrap().parent_error, 0.25);
    }

    #[test]
    fn merged_edges_keep_only_outside_neighbors_and_preserve_retry_inputs() {
        let plan = Plan::new(&[child(1), child(1)]).unwrap();
        let original = [2, 1, 0, 1, 1, 2];
        let pairs = [(0, 3), (3, 0), (0, 1), (1, 0), (2, 4), (4, 2), (5, 1)];
        // Pair 0/1 is internal to a child. Edge 2's stale zero cannot wrap.
        let merged = plan.boundary_edges(&original, pairs).unwrap();
        assert_eq!(merged, [1, 1, 0, 0, 0, 1]);
        assert_eq!(plan.boundary_edges(&original, []), Some(original.to_vec()));
        assert!(plan.boundary_edges(&original, [(0, 6)]).is_none());
        assert!(plan.boundary_edges(&original[..3], []).is_none());
    }

    #[test]
    fn invalid_or_oversized_groups_cannot_install_a_parent() {
        assert!(Plan::new(&[]).is_none());
        assert!(Plan::new(&[child(16)]).is_none());
        assert!(Plan::new(&[child(128); 33]).is_none());
        assert_eq!(Plan::new(&[child(128); 32]).unwrap().max_parents, 16);
        for invalid in [
            child(0),
            child(129),
            Child {
                lod_bounds: [f32::NAN; 4],
                ..child(1)
            },
            Child {
                bounds: [0.0, 0.0, 0.0, -1.0],
                ..child(1)
            },
            Child {
                lod_error: f32::INFINITY,
                ..child(1)
            },
        ] {
            assert!(Plan::new(&[child(1), invalid]).is_none());
            assert!(Group::root(invalid).is_none());
        }
        let plan = Plan::new(&[child(1), child(1)]).unwrap();
        for counts in [&[][..], &[0], &[3], &[u32::MAX]] {
            assert!(plan.finish(counts, 0.0).is_none());
        }
        assert!(plan.finish(&[1], f32::NAN).is_none());
        assert!(plan.finish(&[1], -1.0).is_none());
    }
}
