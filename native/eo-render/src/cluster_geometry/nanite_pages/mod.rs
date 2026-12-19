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

#![forbid(unsafe_code)]

pub(crate) mod brick_raster;
pub(crate) mod bvh;
pub(crate) mod endpoint;
pub(crate) mod materials;
pub(crate) mod positions;
pub(crate) mod reduction;
pub(crate) mod streaming;
pub(crate) mod triangles;
pub(crate) mod visibility;

use std::cmp::Reverse;

pub const MISSING: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Address {
    pub page: u32,
    pub fine_first: u32,
    pub coarse_first: u32,
}

/// A projection of the shared static cluster table. Counts are draw indices.
/// Physical offsets count packed words. A parent is one-based, with 0 for a root.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub object_id: u32,
    pub center: [f32; 3],
    pub parent: u32,
    pub children: u32,
    pub coarse_count: u32,
    pub fine_count: u32,
    pub address: Address,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub bytes: u32,
    pub clusters: u32,
}

/// Replace only the three address fields on the corresponding input cluster.
/// Validate the resulting hierarchy and source references before publication.
#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    pub addresses: Vec<Address>,
    pub pages: Vec<Vec<u32>>,
    pub clusters_per_page: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejected {
    InvalidLimits,
    InvalidHierarchy,
    InvalidPayload,
    OversizedPacket(usize),
}

#[derive(Clone, Copy, Default)]
struct Children {
    count: u32,
    indices: u32,
    words: u32,
    height: u32,
}

struct Packet {
    id: usize,
    height: u32,
    clusters: u32,
    words: u32,
}

fn packets(nodes: &[Entry], pages: &[Vec<u32>]) -> Result<Vec<Packet>, Rejected> {
    use Rejected::{InvalidHierarchy as Tree, InvalidPayload as Data};
    let mut children = vec![Children::default(); nodes.len()];
    let mut packets = Vec::new();
    for (id, n) in nodes.iter().enumerate() {
        let c = children[id];
        if n.children != c.count
            || n.children == 1
            || n.children > 4
            || c.height > 2
            || !n.center.iter().all(|x| x.is_finite())
            || n.coarse_count == 0
            || !n.coarse_count.is_multiple_of(3)
            || !n.fine_count.is_multiple_of(3)
        {
            return Err(Tree);
        }
        let exact = n.address.page == MISSING;
        if exact {
            if n.fine_count != 0 || n.children != 0 {
                return Err(Tree);
            }
        } else {
            if n.fine_count == 0 || (n.children != 0 && n.fine_count != c.indices) {
                return Err(Tree);
            }
            let words = if n.children == 0 {
                n.fine_count / 3
            } else {
                c.words
            };
            packets.push(Packet {
                id,
                height: c.height,
                clusters: c.count.max(1),
                words,
            });
        }
        if n.parent != 0 {
            let p = (n.parent - 1) as usize;
            let parent = nodes.get(p).ok_or(Tree)?;
            let filled = &mut children[p];
            if p <= id
                || n.object_id != parent.object_id
                || parent.address.fine_first.checked_add(filled.words)
                    != Some(n.address.coarse_first)
            {
                return Err(Tree);
            }
            let words = if exact {
                n.coarse_count / 3
            } else {
                n.coarse_count
            };
            filled.count = filled.count.checked_add(1).ok_or(Tree)?;
            filled.indices = filled.indices.checked_add(n.coarse_count).ok_or(Tree)?;
            filled.words = filled.words.checked_add(words).ok_or(Data)?;
            filled.height = filled.height.max(c.height + 1);
        }
    }
    // Ensure every input word has exactly one owner before copying any payload.
    packets.sort_unstable_by_key(|p| {
        let a = nodes[p.id].address;
        (a.page, a.fine_first)
    });
    let mut used = vec![0u32; pages.len()];
    for packet in &packets {
        let a = nodes[packet.id].address;
        let offset = used.get_mut(a.page as usize).ok_or(Data)?;
        if a.fine_first != *offset {
            return Err(Data);
        }
        *offset = offset.checked_add(packet.words).ok_or(Data)?;
    }
    if used.iter().zip(pages).any(|(&n, p)| n as usize != p.len()) {
        return Err(Data);
    }
    Ok(packets)
}

fn rank(packets: &mut [Packet], nodes: &[Entry]) {
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for p in packets.iter() {
        for (a, center) in nodes[p.id].center.iter().enumerate() {
            low[a] = low[a].min(*center);
            high[a] = high[a].max(*center);
        }
    }
    let extent = (0..3).map(|i| high[i] - low[i]).fold(0.0_f32, f32::max);
    let scale = if extent == 0.0 { 0.0 } else { 1023.0 / extent };
    // Coarser levels lead every finer level. Reverse alternate Morton walks
    // for locality across a level boundary. Exact ties use stable node IDs.
    packets.sort_by_cached_key(|p| {
        let mut morton = 0u32;
        for (a, &center) in nodes[p.id].center.iter().enumerate() {
            let cell = ((center - low[a]) * scale + 0.5).clamp(0.0, 1023.0) as u32;
            for bit in 0..10 {
                morton |= ((cell >> bit) & 1) << (3 * bit + a);
            }
        }
        (
            Reverse(p.height),
            if p.height & 1 == 1 { !morton } else { morton },
            p.id,
        )
    });
}

#[derive(Default, Clone, Copy)]
struct Used {
    words: u32,
    clusters: u32,
}

impl Used {
    fn including(self, p: &Packet, limits: Limits) -> Option<Self> {
        let words = self.words.checked_add(p.words)?;
        let clusters = self.clusters.checked_add(p.clusters)?;
        (words <= limits.bytes / 4 && clusters <= limits.clusters)
            .then_some(Self { words, clusters })
    }
}

/// Nonmutating. On rejection the caller can keep its original shared mesh.
pub fn plan(nodes: &[Entry], pages: &[Vec<u32>], limits: Limits) -> Result<Plan, Rejected> {
    use Rejected::{InvalidHierarchy as Tree, InvalidPayload as Data, OversizedPacket};
    if limits.bytes < 4 || limits.clusters == 0 {
        return Err(Rejected::InvalidLimits);
    }
    let mut packets = packets(nodes, pages)?;
    rank(&mut packets, nodes);
    let mut result = Plan {
        addresses: nodes.iter().map(|n| n.address).collect(),
        pages: Vec::new(),
        clusters_per_page: Vec::new(),
    };
    let mut used = Used::default();
    for p in packets {
        let trial = used.including(&p, limits);
        let next = if trial.is_none() || result.pages.is_empty() {
            let empty = Used::default()
                .including(&p, limits)
                .ok_or(OversizedPacket(p.id))?;
            result.pages.push(Vec::new());
            result.clusters_per_page.push(0);
            empty
        } else {
            trial.unwrap()
        };
        let page = result.pages.len() - 1;
        let dst = &mut result.pages[page];
        let a = &mut result.addresses[p.id];
        let first = a.fine_first as usize;
        let source = &pages[a.page as usize][first..first + p.words as usize];
        dst.extend_from_slice(source);
        result.clusters_per_page[page] = next.clusters;
        a.page = u32::try_from(page)
            .ok()
            .filter(|&i| i != MISSING)
            .ok_or(Data)?;
        a.fine_first = next.words - p.words;
        used = next;
    }

    // Parent records move independently. Rebase immediate children using
    // their old physical offsets so packed faces and triples keep their order.
    for (id, n) in nodes.iter().enumerate().filter(|(_, n)| n.parent != 0) {
        let p = (n.parent - 1) as usize;
        let delta = n
            .address
            .coarse_first
            .checked_sub(nodes[p].address.fine_first)
            .ok_or(Tree)?;
        result.addresses[id].coarse_first = result.addresses[p]
            .fine_first
            .checked_add(delta)
            .ok_or(Data)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
