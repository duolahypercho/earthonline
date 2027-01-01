//! The existing grove slot is the physical page owner. Its visibility buffer
//! keeps its source IDs at the front, followed by one bounded range per slot.
//! All packed brick pages for an owner must be present before it replaces
//! the paired triangles. Its index and vertex addresses remain valid for
//! exact ray consumers and for incomplete, oversized or rejected packets.
use super::{
    MAX_COPY, Packed, Pair, Stream, Ticket,
    assembly::{PITCH_M, Source},
};
use crate::{
    cluster_geometry::{
        PAGE_INDICES,
        brick::{assembly::CHUNK, pages::Layout},
    },
    props_lib::PropVertex,
    props_page_cull::DrawBox,
    rigid_vegetation::assembly::voxel::{Brick, sampling::SurfaceVoxel},
};

// Two four-word headers (one per opaque role) followed by the same
// four attribute words per sample. Align the prefix and physical slot
// stride to whole chunks so instance_index recovers an absolute address.
const RECORD: usize = 4;
const HEADERS: usize = 2 * RECORD;
const CHUNK_WORDS: usize = HEADERS + CHUNK * RECORD;
// Reserve at most one normal grove transfer per slot. Keep both the
// addressable records and complete 16 KiB brick pages inside that bound.
const SLOT_WORDS: usize = MAX_COPY / size_of::<u32>();
const STRIDE: usize = SLOT_WORDS / CHUNK_WORDS * CHUNK_WORDS;
const _: () =
    assert!(CHUNK == 128 && SLOT_WORDS.is_multiple_of(PAGE_INDICES) && STRIDE <= SLOT_WORDS);

fn prefix_words(samples: usize) -> Option<usize> {
    samples
        .checked_mul(RECORD)?
        .checked_add(samples.div_ceil(CHUNK).checked_mul(HEADERS)?)
}
// Positive even on a signed base-instance implementation. All prop vertex
// streams are per-vertex. This range is never an index into the instance table.
pub(crate) const TAG: u32 = 1 << 30;
pub(super) const STALE: &str = "stale grove voxel packet";

pub(super) fn tail_words(n: usize, slots: usize, limit: usize) -> Option<usize> {
    let prefix = n.checked_next_multiple_of(CHUNK_WORDS)?;
    let end = prefix.checked_add(slots.checked_mul(STRIDE)?)?;
    (end.checked_mul(4)? <= limit && end / RECORD < TAG as usize).then_some(end - n)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    pub first: u32,
    pub samples: u32,
    pub pages: u32,
    pub reach: Option<DrawBox>,
}

pub(super) struct Packet {
    ticket: Ticket,
    words: Vec<u32>,
    written: usize,
    pages: u32,
    reach: Option<DrawBox>,
}

fn attributes(sample: &SurfaceVoxel, mesh: &Packed, material: u32) -> Option<[u32; 4]> {
    let at = sample.source_triangle as usize * 3;
    let indices: [u32; 3] = mesh.indices.get(at..at + 3)?.try_into().ok()?;
    let support = u32::from(sample.cell.bone);
    if !indices.contains(&support)
        || !indices.iter().all(|&v| {
            mesh.vertices
                .get(v as usize)
                .is_some_and(|v| v.material == material && v.color[3] == 255)
        })
    {
        return None;
    }
    let vertices = indices.map(|v| &mesh.vertices[v as usize]);
    let weights = sample.weights();
    let interpolate = |value: &dyn Fn(&PropVertex) -> f32| {
        (0..3).map(|k| weights[k] * value(vertices[k])).sum::<f32>()
    };
    let normal = sample.hit_normal.map(|n| (n * 127.).round() as i8 as u8);
    let coverage = (sample.coverage * 127.).round() as u8;
    if coverage == 0 || normal == [0; 3] {
        return None;
    }
    let color = std::array::from_fn(|i| interpolate(&|v| f32::from(v.color[i])).round() as u8);
    let [u, v] = [0, 1].map(|i| interpolate(&|v| f32::from(v.uv[i])).round() as u16);
    Some([
        u32::from_le_bytes([normal[0], normal[1], normal[2], coverage]),
        u32::from_le_bytes(color),
        u32::from(u) | u32::from(v) << 16,
        mesh.vertices[support as usize].pad,
    ])
}

impl Packet {
    pub fn pack(ticket: Ticket, source: &Source, mesh: &Packed) -> Result<Self, &'static str> {
        const INVALID: &str = "incomplete grove voxel packet";
        const LIMIT: &str = "grove voxel packet exceeds slot";
        let prefix = prefix_words(source.samples).ok_or(LIMIT)?;
        let budget = STRIDE.checked_sub(prefix).ok_or(LIMIT)? / PAGE_INDICES;
        if budget == 0 || prefix == 0 {
            return Err(LIMIT);
        }
        let assembly = &source.assembly;
        let layout = Layout::pack(&assembly.clusters().collect::<Vec<_>>())?;
        let selected = assembly.selection(ticket.generation).collect::<Vec<_>>();
        let order = layout.requests(&selected, budget).ok_or(LIMIT)?;
        let pages = order
            .iter()
            .map(|&id| layout.page(id, ticket.generation))
            .collect::<Option<Vec<_>>>()
            .ok_or(INVALID)?;
        let mut slots = vec![u32::MAX; layout.page_count()];
        for (slot, p) in pages.iter().enumerate() {
            slots[p.page as usize] = slot as u32;
        }
        let plan = layout
            .snapshot(&selected, ticket.generation, &slots, &pages)
            .ok_or(INVALID)?;
        let mut words = Vec::with_capacity(prefix + pages.len() * PAGE_INDICES);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut sway = 0f32;
        for (run, entry) in assembly.bindings().zip(&plan.entries) {
            let mut samples = run.samples();
            let mut expected = run.first_attribute;
            // motion_groups sorts the complete 128-sample chunk by role.
            // Each nonempty role therefore has one contiguous native run.
            if expected == 0 {
                if !words.len().is_multiple_of(CHUNK_WORDS) {
                    return Err(INVALID);
                }
                words.extend([u32::MAX; HEADERS]);
            }
            let role = run.cluster.primitive.key.part as usize;
            if role >= 2 || run.cluster.bricks.len() > CHUNK {
                return Err(INVALID);
            }
            let header = words
                .len()
                .checked_sub(HEADERS + expected * RECORD)
                .ok_or(INVALID)?
                + role * RECORD;
            if words[header] != u32::MAX {
                return Err(INVALID);
            }
            let offset = prefix + entry.slot as usize * PAGE_INDICES + entry.first_word as usize;
            let relative = offset.checked_sub(header).ok_or(INVALID)?;
            words[header..header + RECORD].copy_from_slice(&[
                ticket.source as u32,
                entry.material_id,
                relative as u32,
                u32::from(entry.brick_count),
            ]);
            for (j, &block) in run.cluster.bricks.iter().enumerate() {
                let brick = Brick::unpack(block).map_err(|_| INVALID)?;
                let mut occupied = brick.occupied;
                while occupied != 0 {
                    occupied &= occupied - 1;
                    let sample = samples.next().ok_or(INVALID)?;
                    if brick.vertex(sample.cell.position) != Some(expected)
                        || brick.bone != sample.cell.bone
                        || sample.cell.material != run.cluster.primitive.key.part
                    {
                        return Err(INVALID);
                    }
                    // Alpha is guaranteed opaque by attributes(). Recover
                    // it in the vertex shader after consuming the tag byte.
                    let mut payload = attributes(sample, mesh, entry.material_id).ok_or(INVALID)?;
                    payload[1] = (payload[1] & 0x00ff_ffff) | (((role << 7) | j) as u32) << 24;
                    words.extend(payload);
                    expected += 1;
                    // A coverage-scaled tangent square fits within a pitch of
                    // its centre in any orientation. Include wind separately.
                    for k in 0..3 {
                        let center = (sample.cell.position[k] as f32 + 0.5) * PITCH_M;
                        lo[k] = lo[k].min(center - PITCH_M);
                        hi[k] = hi[k].max(center + PITCH_M);
                    }
                    let w = f32::from_bits(payload[3]);
                    if !(0.0..=1.0).contains(&w) {
                        return Err(INVALID);
                    }
                    sway = sway.max(w);
                }
            }
            if samples.next().is_some() {
                return Err(INVALID);
            }
        }
        if words.len() != prefix {
            return Err(INVALID);
        }
        for p in &pages {
            words.extend_from_slice(p.words);
        }
        let reach = DrawBox::of(&[lo, hi].map(|pos| PropVertex {
            pos,
            pad: sway.to_bits(),
            ..Default::default()
        }));
        Ok(Self {
            ticket,
            words,
            written: 0,
            pages: pages.len() as u32,
            reach,
        })
    }
}

impl Stream {
    /// Consume only the remaining upload allowance. A partial transfer never
    /// changes the active cut. Slot::last already pins this selected pair to
    /// this submission, including partial writes and shadow-only requests.
    pub(super) fn upload_voxels(
        &mut self,
        index: usize,
        pair: Pair,
        bytes: &mut usize,
        writes: &mut usize,
        copy: impl FnOnce(usize, &[u8]) -> bool,
    ) -> Result<Span, &'static str> {
        if self.library.is_none() {
            return Err("grove voxels unavailable");
        }
        let slot = self.slots.get_mut(pair.slot).ok_or(STALE)?;
        if slot.ready != Some(pair)
            || slot.last != self.serial
            || self.table.slots().get(index).copied() != Some(pair.slot as u32)
        {
            return Err(STALE);
        }
        let source = slot
            .assembly
            .as_mut()
            .and_then(|v| v.as_mut().ok())
            .ok_or("grove voxel cook unavailable")?;
        let packet = source
            .packet
            .as_mut()
            .ok_or("grove voxel packet unavailable")?
            .as_mut()
            .map_err(|e| *e)?;
        let ticket = Ticket {
            source: index,
            slot: pair.slot,
            generation: pair.generation,
            epoch: self.epoch,
        };
        if packet.ticket != ticket {
            return Err(STALE);
        }
        let base = self.sources.len().next_multiple_of(CHUNK_WORDS) + pair.slot * STRIDE;
        let total =
            prefix_words(source.samples).ok_or(STALE)? + packet.pages as usize * PAGE_INDICES;
        if packet.written < total {
            let n = (total - packet.written).min(MAX_COPY.min(*bytes) / 4);
            if *writes > 0 && n > 0 {
                let payload = packet
                    .words
                    .get(packet.written..packet.written + n)
                    .ok_or(STALE)?;
                if !copy((base + packet.written) * 4, bytemuck::cast_slice(payload)) {
                    return Err("grove voxel upload refused");
                }
                *bytes -= n * 4;
                *writes -= 1;
                packet.written += n;
            }
            if packet.written < total {
                return Err("grove voxel upload pending");
            }
            packet.words = Vec::new();
        }
        Ok(Span {
            first: TAG + ((base / CHUNK_WORDS) * CHUNK) as u32,
            samples: source.samples as u32,
            pages: packet.pages,
            reach: packet.reach,
        })
    }
}
