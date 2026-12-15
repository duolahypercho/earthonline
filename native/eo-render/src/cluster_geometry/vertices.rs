//! Each residency unit has its own vertex address space. Preserve hard edges,
//! material tags and even signed zero by welding only byte-identical records.
use super::{Cooked, MISSING, Part, Vertex};
use anyhow::{Result, ensure};
use std::collections::HashMap;

#[derive(Default, Debug)]
pub(crate) struct Packet {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Packet {
    pub fn valid(&self, words: usize) -> bool {
        self.indices.len() == words
            && self.vertices.len() <= words
            && self
                .indices
                .iter()
                .all(|&i| (i as usize) < self.vertices.len())
    }
}

pub(super) fn pack(parts: &[Part<'_>], mesh: &Cooked) -> Result<Vec<Packet>> {
    let mut packets: Vec<_> = std::iter::once(&mesh.coarse_indices)
        .chain(&mesh.pages)
        .map(|src| Packet {
            indices: vec![MISSING; src.len()],
            vertices: vec![],
        })
        .collect();
    let by_id: HashMap<_, _> = parts.iter().map(|part| (part.id, part)).collect();
    let mut maps: Vec<HashMap<[u32; 5], u32>> =
        (0..packets.len()).map(|_| HashMap::new()).collect();
    for c in &mesh.clusters {
        let part = by_id[&c.object_id];
        let mut range = |page: usize, src: &[u32], first: u32, count: u32| -> Result<()> {
            let packet = &mut packets[page];
            let first = first as usize;
            for at in first..first + count as usize {
                let index = src[at]
                    .checked_add_signed(part.object.base_vertex)
                    .ok_or_else(|| anyhow::anyhow!("negative vertex address"))?
                    as usize;
                let vertex = if index < part.vertices.len() {
                    part.vertices[index]
                } else {
                    mesh.extra_vertices[index - part.vertices.len()]
                };
                packet.indices[at] =
                    *maps[page].entry(bytemuck::cast(vertex)).or_insert_with(|| {
                        let local = packet.vertices.len() as u32;
                        packet.vertices.push(vertex);
                        local
                    });
            }
            Ok(())
        };
        if c.parent == 0 {
            range(0, &mesh.coarse_indices, c.coarse_first, c.coarse_count)?;
        }
        // A group's fine range already contains every child's coarse range.
        if c.page != MISSING {
            range(
                1 + c.page as usize,
                &mesh.pages[c.page as usize],
                c.fine_first,
                c.fine_count,
            )?;
        }
    }
    ensure!(
        packets.iter().all(|p| p.valid(p.indices.len())),
        "unowned cluster index"
    );
    Ok(packets)
}
