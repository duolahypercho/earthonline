// SPDX-License-Identifier: Apache-2.0
//! Fuse EO's independent fitted parts into one draw range for a single pose.
//! Local references must be checked before relocation. A corrupt index could
//! otherwise silently point into another garment in the combined buffer.
use anyhow::{Result, ensure};

const HEADER: usize = 16;
const VERTEX: usize = 52;
const DELTA: usize = 32;
pub(super) const MAX_BYTES: usize = 128 << 20;

fn word(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
}

struct Part<'a> {
    vertices: &'a [u8],
    indices: &'a [u8],
    deltas: &'a [u8],
}

impl<'a> Part<'a> {
    fn read(data: &'a [u8]) -> Result<Self> {
        ensure!(
            data.len() >= HEADER && (data.starts_with(b"EOH1") || data.starts_with(b"EOH2")),
            "invalid fitted part"
        );
        let v = word(&data[4..]);
        let i = word(&data[8..]);
        let d = word(&data[12..]);
        ensure!(
            (3..=1_000_000).contains(&v)
                && (3..=6_000_000).contains(&i)
                && i % 3 == 0
                && d <= 8 * v,
            "invalid part counts"
        );
        let start = HEADER + VERTEX * v;
        let end = start + 4 * i;
        ensure!(end + DELTA * d == data.len(), "wrong fitted part length");
        Ok(Self {
            vertices: &data[HEADER..start],
            indices: &data[start..end],
            deltas: &data[end..],
        })
    }

    fn len(&self) -> usize {
        self.vertices.len() / VERTEX
    }
}

// The UV tiles are also the native wardrobe dye selectors. Check those in
// addition to the surface role since a cap, shoes and jacket all use cloth.
pub(super) fn check_slot(slot: usize, bytes: &[u8]) -> Result<()> {
    let part = Part::read(bytes)?;
    ensure!(
        slot == 0 || !bytes.starts_with(b"EOH2"),
        "EOH2 requires head slot"
    );
    let mut roles = 0u16;
    let (mut garment, mut shoes) = (false, false);
    for row in part.vertices.chunks_exact(VERTEX) {
        let role = row[51] & 15;
        roles |= 1 << role;
        if role == 9 {
            let u = f32::from_le_bytes(row[32..36].try_into().unwrap());
            let v = f32::from_le_bytes(row[36..40].try_into().unwrap());
            garment |= u >= 0.5 && v < 0.25;
            shoes |= u >= 0.5 && (0.25..0.5).contains(&v);
        }
    }
    const FACE: u16 = (1 << 1) | (1 << 4) | (1 << 5);
    const AFFILIATED: u16 = FACE | (1 << 7) | (1 << 8);
    let compatible = match slot {
        0 => roles & FACE == FACE && roles & !AFFILIATED == 0,
        1 => roles == 1 << 2,
        2 | 3 => (roles == 1 << 6 || roles == 1 << 9) && !garment && !shoes,
        4 | 5 => roles == 1 << 9 && garment && !shoes,
        6 => roles == 1 << 9 && shoes && !garment,
        _ => false,
    };
    ensure!(
        compatible,
        "geometry roles or UV chart do not match collection slot {slot}"
    );
    Ok(())
}

pub(super) fn join(data: &[Vec<u8>]) -> Result<Vec<u8>> {
    let parts = data
        .iter()
        .map(|bytes| Part::read(bytes))
        .collect::<Result<Vec<_>>>()?;
    let vertices: usize = parts.iter().map(Part::len).sum();
    let indices: usize = parts.iter().map(|p| p.indices.len() / 4).sum();
    let deltas: usize = parts.iter().map(|p| p.deltas.len() / DELTA).sum();
    let size = HEADER + VERTEX * vertices + 4 * indices + DELTA * deltas;
    ensure!(
        size <= MAX_BYTES && (3..=1_000_000).contains(&vertices) && indices <= 6_000_000,
        "assembled mesh exceeds native limits"
    );
    let mut bytes = Vec::with_capacity(size);
    // The checked head is the first part and the only possible EOH2 donor.
    bytes.extend_from_slice(&data[0][..4]);
    for count in [vertices, indices, deltas] {
        bytes.extend_from_slice(&(count as u32).to_le_bytes());
    }
    for p in &parts {
        bytes.extend_from_slice(p.vertices);
    }
    for is_delta in [false, true] {
        let mut base = 0;
        for p in &parts {
            let (stream, stride) = if is_delta {
                (p.deltas, DELTA)
            } else {
                (p.indices, 4)
            };
            for row in stream.chunks_exact(stride) {
                let local = word(row);
                ensure!(local < p.len(), "out-of-range vertex in fitted part");
                bytes.extend_from_slice(&((local + base) as u32).to_le_bytes());
                bytes.extend_from_slice(&row[4..]);
            }
            base += p.len();
        }
    }
    debug_assert_eq!(bytes.len(), size);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(index: u32, target: u32) -> Vec<u8> {
        let mut v = b"EOH1".to_vec();
        for n in [3u32, 3, 1] {
            v.extend(n.to_le_bytes());
        }
        v.resize(HEADER + VERTEX * 3, 0);
        for n in [0, 1, index, target, 23] {
            v.extend(n.to_le_bytes());
        }
        v.extend([31; DELTA - 8]);
        v
    }

    #[test]
    fn metahuman_assembly_rejects_wrong_garment_even_with_matching_hash() {
        let mut part = triangle(2, 0);
        for row in part[HEADER..HEADER + 3 * VERTEX].chunks_exact_mut(VERTEX) {
            row[51] = 9;
            row[32..36].copy_from_slice(&0.68f32.to_le_bytes());
            row[36..40].copy_from_slice(&0.34f32.to_le_bytes());
        }
        assert!(check_slot(6, &part).is_ok());
        for bad_slot in 0..6 {
            assert!(check_slot(bad_slot, &part).is_err());
        }
    }

    #[test]
    fn metahuman_eoh2_is_confined_to_the_head_part() {
        let mut head = triangle(2, 0);
        head[..4].copy_from_slice(b"EOH2");
        let key = 0x8000u32 | (39 << 8) | 58;
        let at = head.len() - DELTA + 4;
        head[at..at + 4].copy_from_slice(&key.to_le_bytes());
        for (i, role) in [17, 4, 5].into_iter().enumerate() {
            head[HEADER + i * VERTEX + 51] = role;
        }
        check_slot(0, &head).unwrap();
        let mut body = triangle(2, 2);
        for i in 0..3 {
            body[HEADER + i * VERTEX + 51] = 2;
        }
        body[..4].copy_from_slice(b"EOH2");
        assert!(check_slot(1, &body).is_err());
        body[..4].copy_from_slice(b"EOH1");
        check_slot(1, &body).unwrap();
        let joined = join(&[head, body]).unwrap();
        assert!(joined.starts_with(b"EOH2"));
        let p = Part::read(&joined).unwrap();
        assert_eq!(word(&p.deltas[4..]), key as usize);
        assert_eq!(word(&p.deltas[DELTA..]), 5);
    }

    #[test]
    fn metahuman_assembly_relocates_skinning_and_expression_targets() {
        let bytes = join(&[triangle(2, 1), triangle(2, 2)]).unwrap();
        let p = Part::read(&bytes).unwrap();
        assert_eq!(
            p.indices.chunks_exact(4).map(word).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5]
        );
        assert_eq!(word(p.deltas), 1);
        assert_eq!(word(&p.deltas[DELTA..]), 5);
        assert_eq!(word(&p.deltas[DELTA + 4..]), 23);
        assert_eq!(&p.deltas[DELTA + 8..], &[31; DELTA - 8]);
    }

    #[test]
    fn metahuman_assembly_rejects_cross_part_references_and_truncation() {
        assert!(join(&[triangle(3, 1), triangle(2, 2)]).is_err());
        assert!(join(&[triangle(2, 4), triangle(2, 2)]).is_err());
        let mut cut = triangle(2, 2);
        cut.pop();
        assert!(join(&[cut]).is_err());
        assert!(join(&[vec![0; 9]]).is_err());
    }
}
