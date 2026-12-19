// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. This file contains Modified Code under that EULA.
//
// Adapted from Unreal Engine 5.9.0, revision 3eff67728f3af055923319b71972e86b39cc77bd.
// https://github.com/UnrealEngine/UnrealEngine/blob/3eff67728f3af055923319b71972e86b39cc77bd/Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncodePageAssignment.cpp
// CalculateClusterGroupPermutation (15–72), TryAddClusterToPage (92–119)
// and the static placement loop in AssignClustersToPages (122–231).
// Rust adaptation for a single static batch. Rank whole refinement packets,
// measure packed u32 payloads and keep sibling packets indivisible. The
// caller retains the existing pinned arena and every original triangle ID.
// No skeletal, voxel, instance, assembly or multi-page group encoding.

// Deterministic CPU checks for the UE-derived planner in this package.
// See LICENSE.txt and the upstream provenance in mod.rs.
use super::*;

const SLOT: Limits = Limits {
    bytes: 4096 * 4,
    clusters: 128,
};
const PINNED: [u32; 3] = [18, 21, 23];

fn node(parent: u32, children: u32, coarse: (u32, u32), fine: (u32, u32)) -> Entry {
    Entry {
        object_id: 7,
        center: [0.; 3],
        parent,
        children,
        coarse_count: coarse.1,
        fine_count: fine.1,
        address: Address {
            page: fine.0,
            fine_first: 0,
            coarse_first: coarse.0,
        },
    }
}

// Leaf 0 and 2 are already exact at the parent precision. Leaves 1
// and 3 have an extra page of source face offsets. Every original page
// holds one refinement packet, so it can serve as a reference oracle.
fn fixture() -> (Vec<Entry>, Vec<Vec<u32>>) {
    let mut nodes = vec![
        node(5, 0, (0, 6), (MISSING, 0)),
        node(5, 0, (2, 3), (0, 6)),
        node(6, 0, (0, 3), (MISSING, 0)),
        node(6, 0, (1, 3), (1, 9)),
        node(7, 2, (0, 6), (2, 9)),
        node(7, 2, (6, 3), (3, 6)),
        node(0, 2, (0, 3), (4, 9)),
    ];
    for (i, n) in nodes.iter_mut().enumerate() {
        n.center = [(i % 2) as f32, 1., 2.];
    }
    let pages = vec![
        vec![6, 9],
        vec![15, 18, 21],
        vec![0, 3, 5, 6, 7],
        vec![12, 13, 17, 23],
        vec![0, 1, 2, 3, 4, 5, 11, 13, 15],
    ];
    (nodes, pages)
}

fn assign(nodes: &[Entry], p: &Plan) -> Vec<Entry> {
    nodes
        .iter()
        .zip(&p.addresses)
        .map(|(n, &address)| Entry { address, ..*n })
        .collect()
}

fn cut(
    nodes: &[Entry],
    pages: &[Vec<u32>],
    resident: impl Fn(usize) -> bool,
) -> Vec<(usize, Vec<u32>)> {
    let mut selected = Vec::new();
    let mut pending = vec![6usize];
    while let Some(id) = pending.pop() {
        let n = nodes[id];
        let a = n.address;
        let fine = a.page != MISSING && resident(a.page as usize);
        if fine && n.children != 0 {
            pending.extend(
                (0..id)
                    .rev()
                    .filter(|&k| nodes[k].parent as usize == id + 1),
            );
            continue;
        }
        let (data, first, words): (&[u32], u32, u32) = if fine {
            (&pages[a.page as usize], a.fine_first, n.fine_count / 3)
        } else if n.parent == 0 {
            (&PINNED, a.coarse_first, n.coarse_count)
        } else {
            let parent = nodes[n.parent as usize - 1].address;
            assert!(resident(parent.page as usize));
            let count = if a.page == MISSING {
                n.coarse_count / 3
            } else {
                n.coarse_count
            };
            (&pages[parent.page as usize], a.coarse_first, count)
        };
        selected.push((id, data[first as usize..(first + words) as usize].to_vec()));
    }
    selected
}

#[test]
fn both_limits_hold_and_exact_boundary_fits() {
    let (n, old) = fixture();
    for words in 9..=24 {
        for clusters in 2..=8 {
            let p = plan(
                &n,
                &old,
                Limits {
                    bytes: words * 4,
                    clusters,
                },
            )
            .unwrap();
            assert!(p.pages.iter().all(|page| page.len() <= words as usize));
            assert!(p.clusters_per_page.iter().all(|&c| c <= clusters));
            assert_eq!(p.clusters_per_page.iter().sum::<u32>(), 8);
            assert_eq!(p.pages.iter().map(Vec::len).sum::<usize>(), 23);
            assert_eq!(p.addresses[6].coarse_first, n[6].address.coarse_first);
            let updated = assign(&n, &p);
            assert_eq!(
                plan(
                    &updated,
                    &p.pages,
                    Limits {
                        bytes: words * 4,
                        clusters
                    }
                )
                .unwrap(),
                p
            );
        }
    }
    let b = plan(
        &n,
        &old,
        Limits {
            bytes: 36,
            clusters: 8,
        },
    )
    .unwrap();
    assert_eq!(b.pages.iter().map(Vec::len).collect::<Vec<_>>(), [9, 9, 5]);
    let c = plan(
        &n,
        &old,
        Limits {
            bytes: 92,
            clusters: 2,
        },
    )
    .unwrap();
    assert_eq!(c.clusters_per_page, [2, 2, 2, 2]);
}

#[test]
fn every_page_subset_preserves_whole_siblings_and_parent_fallback() {
    let (n, old) = fixture();
    for limits in [
        SLOT,
        Limits {
            bytes: 36,
            clusters: 3,
        },
        Limits {
            bytes: 44,
            clusters: 4,
        },
    ] {
        let p = plan(&n, &old, limits).unwrap();
        let updated = assign(&n, &p);
        let mut from_original = vec![MISSING; old.len()];
        for (before, after) in n.iter().zip(&updated) {
            if before.address.page != MISSING {
                from_original[before.address.page as usize] = after.address.page;
            }
            if after.parent != 0 && after.address.page != MISSING {
                let parent = updated[after.parent as usize - 1];
                assert!(parent.address.page <= after.address.page);
            }
        }
        for mask in 0..(1usize << p.pages.len()) {
            let visible = |i: usize| mask & (1 << i) != 0;
            let expected = cut(&n, &old, |i| visible(from_original[i] as usize));
            assert_eq!(cut(&updated, &p.pages, visible), expected);
            if !visible(updated[6].address.page as usize) {
                assert_eq!(expected, vec![(6, PINNED.to_vec())]);
            }
        }
    }
}

#[test]
fn full_detail_replays_the_original_source_triangles_in_order() {
    let (n, old) = fixture();
    let p = plan(&n, &old, SLOT).unwrap();
    assert_eq!(p.pages.len(), 1);
    let records = cut(&assign(&n, &p), &p.pages, |_| true);
    let offsets = records.into_iter().flat_map(|r| r.1).collect::<Vec<_>>();
    assert_eq!(offsets, [0, 3, 6, 9, 12, 15, 18, 21]);
    let indices = std::array::from_fn::<u32, 24, _>(|i| (i as u32 * 37 + 17) % 101);
    let replay = offsets
        .into_iter()
        .flat_map(|j| &indices[j as usize..j as usize + 3])
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(replay, indices);
}

#[test]
fn rejects_oversize_group_before_publishing_partial_work() {
    let (n, old) = fixture();
    for limits in [
        Limits {
            bytes: 35,
            clusters: 8,
        },
        Limits {
            bytes: 92,
            clusters: 1,
        },
    ] {
        assert_eq!(plan(&n, &old, limits), Err(Rejected::OversizedPacket(6)));
    }
    assert_eq!(cut(&n, &old, |_| false), vec![(6, PINNED.to_vec())]);
}

#[test]
fn coarser_groups_lead_and_morton_direction_alternates() {
    let (mut n, old) = fixture();
    let p = plan(&n, &old, SLOT).unwrap();
    assert_eq!(p.addresses[6].fine_first, 0);
    assert!(p.addresses[5].fine_first < p.addresses[4].fine_first);
    assert!(p.addresses[4].fine_first < p.addresses[1].fine_first);
    assert!(p.addresses[1].fine_first < p.addresses[3].fine_first);
    for entry in &mut n {
        entry.center = [0., -0., 1.];
    }
    let tied = plan(&n, &old, SLOT).unwrap();
    assert!(tied.addresses[4].fine_first < tied.addresses[5].fine_first);
    assert_eq!(tied, plan(&n, &old, SLOT).unwrap());
}

#[test]
fn rejects_bad_layout_and_ignores_mesh_without_refinements() {
    let (mut n, mut old) = fixture();
    assert_eq!(
        plan(
            &n,
            &old,
            Limits {
                bytes: 3,
                clusters: 1
            }
        ),
        Err(Rejected::InvalidLimits)
    );
    n[1].address.coarse_first -= 1;
    assert_eq!(plan(&n, &old, SLOT), Err(Rejected::InvalidHierarchy));
    n[1].address.coarse_first += 1;
    n[1].object_id += 1;
    assert_eq!(plan(&n, &old, SLOT), Err(Rejected::InvalidHierarchy));
    n[1].object_id -= 1;
    old[0].pop();
    assert_eq!(plan(&n, &old, SLOT), Err(Rejected::InvalidPayload));
    n[1].center[2] = f32::NAN;
    assert_eq!(plan(&n, &old, SLOT), Err(Rejected::InvalidHierarchy));
    let pinned = node(0, 0, (42, 6), (MISSING, 0));
    let p = plan(&[pinned], &[], SLOT).unwrap();
    assert!(p.pages.is_empty());
    assert_eq!(p.addresses, [pinned.address]);
}

#[test]
fn packs_full_leaf_offsets_using_the_actual_sixteen_kib_slot() {
    let mut n = Vec::new();
    let mut pages = vec![Vec::new(); 10];
    // Earth packs at most ten 128-triangle full index triples per slot
    // before converting each triangle to a single shared offset.
    for id in 0..100u32 {
        let slot = id / 10;
        let mut leaf = node(0, 0, (id * 3, 3), (slot, 384));
        leaf.address.fine_first = id % 10 * 128;
        leaf.center = [(id % 10) as f32, (id / 10) as f32, 0.];
        pages[slot as usize].extend((0..128).map(|i| (id * 128 + i) * 3));
        n.push(leaf);
    }
    let p = plan(&n, &pages, SLOT).unwrap();
    // A sparse request for the first leaf costs more bytes despite the denser layout.
    assert_eq!(pages[0].len() * 4, 5120);
    assert_eq!(p.pages[p.addresses[0].page as usize].len() * 4, 16384);
    assert_eq!(pages.iter().map(Vec::len).sum::<usize>() * 4, 51200);
    assert_eq!(p.pages.iter().map(Vec::len).sum::<usize>() * 4, 51200);
    assert_eq!(
        p.pages.iter().map(Vec::len).collect::<Vec<_>>(),
        [4096, 4096, 4096, 512]
    );
    for (id, a) in p.addresses.iter().enumerate() {
        let start = a.fine_first as usize;
        let old_start = id % 10 * 128;
        assert_eq!(
            p.pages[a.page as usize][start..start + 128],
            pages[id / 10][old_start..old_start + 128]
        );
    }
}

#[test]
fn splitting_an_old_shared_page_compares_selection_by_node_identity() {
    let (n, old) = fixture();
    let dense = plan(&n, &old, SLOT).unwrap();
    assert_eq!(dense.pages.len(), 1);
    let packed = assign(&n, &dense);
    let split = plan(
        &packed,
        &dense.pages,
        Limits {
            bytes: 36,
            clusters: 3,
        },
    )
    .unwrap();
    assert!(split.pages.len() > 1);
    let after = assign(&packed, &split);
    for mask in 0..(1usize << split.pages.len()) {
        let visible = |i: usize| mask & (1 << i) != 0;
        // The old storage has only one addressable page. Select per logical
        // packet from the unmerged reference to model the new residency.
        let reference = cut(&n, &old, |page| {
            let node = n
                .iter()
                .position(|c| c.address.page as usize == page)
                .unwrap();
            visible(after[node].address.page as usize)
        });
        assert_eq!(cut(&after, &split.pages, visible), reference);
    }
}

#[test]
fn two_objects_keep_distinct_materials_and_signed_base_vertices() {
    let (mut first, old) = fixture();
    let count = first.len();
    let second: Vec<_> = first
        .iter()
        .map(|&n| {
            let mut b = n;
            b.object_id = 8;
            if b.parent != 0 {
                let parent = &first[b.parent as usize - 1];
                b.address.coarse_first += old[parent.address.page as usize].len() as u32;
                b.parent += count as u32;
            } else {
                b.address.coarse_first += 3;
            }
            if b.address.page != MISSING {
                b.address.fine_first += old[b.address.page as usize].len() as u32;
            }
            b
        })
        .collect();
    first.extend(second);
    let interleaved: Vec<_> = old.iter().map(|p| p.repeat(2)).collect();
    let output = plan(
        &first,
        &interleaved,
        Limits {
            bytes: 72,
            clusters: 6,
        },
    )
    .unwrap();
    let packed = assign(&first, &output);
    let source: Vec<u32> = (0..60u32).map(|i| i + 1).collect();
    let triangles = |nodes: &[Entry], pages: &[Vec<u32>]| {
        let mut found = Vec::new();
        for c in nodes.iter().filter(|c| c.children == 0) {
            let (material, start, base) = if c.object_id == 7 {
                (41, 3, -1)
            } else {
                (73, 30, 4)
            };
            let (page, first, len) = if c.address.page != MISSING {
                (c.address.page, c.address.fine_first, c.fine_count / 3)
            } else {
                (
                    nodes[c.parent as usize - 1].address.page,
                    c.address.coarse_first,
                    c.coarse_count / 3,
                )
            };
            for &offset in &pages[page as usize][first as usize..(first + len) as usize] {
                let at = start + offset as usize;
                let tri = std::array::from_fn::<_, 3, _>(|i| {
                    source[at + i].checked_add_signed(base).unwrap()
                });
                found.push((c.object_id, material, tri));
            }
        }
        found
    };
    let got = triangles(&packed, &output.pages);
    assert_eq!(got, triangles(&first, &interleaved));
    assert_eq!(got.len(), 16);
    assert_eq!(got[0], (7, 41, [3, 4, 5]));
    assert_eq!(got[8], (8, 73, [35, 36, 37]));
}

#[test]
fn three_mips_match_the_pinned_cpp_permutation() {
    // Calculated by CalculateClusterGroupPermutation and MortonCode3 from
    // the pinned source, with a single assembly part and distinct keys.
    let mut entries = Vec::new();
    let mut packets = Vec::new();
    for height in 0..3 {
        for center in [
            [4., -5., 6.],
            [3., 3., -2.],
            [-2., 2., 2.],
            [3., -3., 1.],
            [1., 0., 2.],
            [1., 0., -2.],
        ] {
            let id = entries.len();
            let mut entry = node(0, 0, (0, 3), (0, 3));
            entry.center = center;
            entries.push(entry);
            packets.push(Packet {
                id,
                height,
                clusters: 1,
                words: 1,
            });
        }
    }
    rank(&mut packets, &entries);
    assert_eq!(
        packets.iter().map(|p| p.id).collect::<Vec<_>>(),
        [15, 17, 13, 12, 16, 14, 8, 10, 6, 7, 11, 9, 3, 5, 1, 0, 4, 2]
    );
}
