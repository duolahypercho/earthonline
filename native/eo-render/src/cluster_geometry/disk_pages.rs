//! Disk representation of shared geometry. The camera, probes and shadows
//! keep the original face order, vertex IDs and material ownership. A strip
//! reuses a directed edge without reordering the triangles or their corners.
//! The payload contains either exact source-face offsets or reduced triples.
//! Decoding them directly avoids building a GPU packet only to take it apart
//! again before the cache's source checks.

use super::PAGE_INDICES;

pub(super) const TAG: &[u8; 8] = b"EOstrip1";
const EDGES: [(usize, usize); 6] = [(0, 2), (2, 1), (1, 0), (0, 1), (1, 2), (2, 0)];
const REUSE: u8 = 192;
const EDGE: u8 = REUSE + 32;
const LITERAL: u8 = 230;

// One frame per physical page. The pinned stream can be longer, so restart
// references at the same interval there. No lookup can cross a frame.
fn pack(words: &[u32], out: &mut Vec<u8>) {
    let mut i = 0;
    while i < words.len() {
        if i >= 3 && i + 1 < words.len() {
            let last = &words[i - 3..i];
            if let Some(edge) = EDGES
                .iter()
                .position(|&(a, b)| last[a] == words[i] && last[b] == words[i + 1])
            {
                out.push(EDGE + edge as u8);
                i += 2;
                continue;
            }
        }
        let word = words[i];
        let prev = words[..i].last().copied().unwrap_or(0);
        let delta = word.wrapping_sub(prev) as i32;
        let code = ((delta << 1) ^ (delta >> 31)) as u32;
        if code < u32::from(REUSE) {
            out.push(code as u8);
        } else if let Some(back) = words[i.saturating_sub(32)..i]
            .iter()
            .rev()
            .position(|&v| v == word)
        {
            out.push(REUSE + back as u8);
        } else {
            out.push(LITERAL);
            out.extend_from_slice(&word.to_le_bytes());
        }
        i += 1;
    }
}

pub(super) fn write(out: &mut Vec<u8>, words: &[u32]) {
    out.extend_from_slice(&(words.len() as u64).to_le_bytes());
    for frame in words.chunks(PAGE_INDICES) {
        let start = out.len();
        out.extend_from_slice(&[0; 2]);
        pack(frame, out);
        if out.len() - start - 2 >= frame.len() * 4 {
            out.truncate(start + 2);
            for word in frame {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
        let bytes = u16::try_from(out.len() - start - 2).expect("16 KiB page");
        out[start..start + 2].copy_from_slice(&bytes.to_le_bytes());
    }
}

fn unpack(mut bytes: &[u8], n: usize, out: &mut Vec<u32>) -> Option<()> {
    let start = out.len();
    if bytes.len() == 4 * n {
        for word in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes(word.try_into().ok()?));
        }
        return Some(());
    }
    if bytes.len() > 4 * n || bytes.len() < n.div_ceil(2) {
        return None;
    }
    while out.len() - start < n {
        let tag = bytes.split_off_first().copied()?;
        let frame = &out[start..];
        if tag < REUSE {
            let delta = i32::from(tag >> 1) ^ -i32::from(tag & 1);
            out.push(
                frame
                    .last()
                    .copied()
                    .unwrap_or(0)
                    .wrapping_add_signed(delta),
            );
        } else if tag < EDGE {
            let index = frame.len().checked_sub(1 + usize::from(tag - REUSE))?;
            out.push(frame[index]);
        } else if tag == LITERAL {
            out.push(u32::from_le_bytes(bytes.split_off(..4)?.try_into().ok()?));
        } else {
            let &(a, b) = EDGES.get(usize::from(tag - EDGE))?;
            if frame.len() + 2 > n {
                return None;
            }
            let last = &frame[frame.len().checked_sub(3)?..];
            out.extend_from_slice(&[last[a], last[b]]);
        }
    }
    bytes.is_empty().then_some(())
}

/// The caller supplies a source-derived ceiling. Each byte emits at most two
/// words, including malformed inputs. Never reserve a claimed output size
/// before inspecting the encoded extent.
pub(super) fn read(buf: &mut &[u8], limit: usize) -> Option<Vec<u32>> {
    let n = usize::try_from(u64::from_le_bytes(buf.split_off(..8)?.try_into().ok()?)).ok()?;
    if n > limit || n.div_ceil(2) > buf.len() {
        return None;
    }
    let mut words = Vec::with_capacity(n.min(PAGE_INDICES));
    while words.len() < n {
        let len = u16::from_le_bytes(buf.split_off(..2)?.try_into().ok()?);
        let frame = buf.split_off(..usize::from(len))?;
        unpack(frame, (n - words.len()).min(PAGE_INDICES), &mut words)?;
    }
    Some(words)
}

/// A leaf, group and root can each own one cluster, one page header and
/// at most three indices per original triangle. Include its exact source
/// offset, object ID and one extra frame header at each level. The fixed
/// bytes cover the key, digest, format tags and outer array lengths.
pub(super) fn load(path: &std::path::Path, faces: usize) -> Option<Vec<u8>> {
    use std::io::Read;
    const LEVEL: usize = size_of::<super::Cluster>() + 8 + 2 + 3 * 4;
    let limit = 128usize.checked_add(faces.checked_mul(3 * LEVEL + 8)?)?;
    let file = std::fs::File::open(path).ok()?;
    if file.metadata().ok()?.len() > limit as u64 {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() <= limit).then_some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanite_disk_strips_bound_each_frame_and_keep_exact_ids() {
        let mut source = Vec::new();
        for i in 0..900u32 {
            let a = i + 300;
            source.extend([a, a + 256, a + 257, a, a + 257, a + 1]);
        }
        source.extend([u32::MAX, 7, 1 << 31, 3, u32::MAX, 0]);
        let mut bytes = Vec::new();
        write(&mut bytes, &source);
        assert!(bytes.len() < source.len() * 3);
        let mut input = bytes.as_slice();
        assert_eq!(read(&mut input, source.len()).unwrap(), source);
        assert!(input.is_empty());
        assert!(read(&mut bytes.as_slice(), PAGE_INDICES).is_none());
        for i in [0, 7, 8, 9, bytes.len() - 1] {
            assert!(read(&mut &bytes[..i], source.len()).is_none());
        }
        for invalid in [&[REUSE][..], &[EDGE], &[LITERAL], &[231], &[0, 0]] {
            assert!(unpack(invalid, 1, &mut vec![5, 6, 7]).is_none());
        }
        assert!(unpack(&[0, 1, 2, EDGE], 4, &mut Vec::new()).is_none());
        assert!(read(&mut &[255u8; 16][..], usize::MAX).is_none());
    }

    #[test]
    fn nanite_disk_all_edge_orders_reuse_and_raw_fallback() {
        for (a, b) in EDGES {
            let tri = [13, 64, 35];
            let mut src = tri.to_vec();
            src.extend([tri[a], tri[b], 18]);
            let mut bytes = Vec::new();
            write(&mut bytes, &src);
            assert_eq!(bytes.len(), 10 + 5);
            assert_eq!(read(&mut bytes.as_slice(), 6).unwrap(), src);
        }
        let source = [0, 330000, 1, 330000, 0, 330000, 1, 330000];
        let mut bytes = Vec::new();
        write(&mut bytes, &source);
        assert!(bytes.len() < 10 + source.len() * 4);
        assert_eq!(read(&mut bytes.as_slice(), source.len()).unwrap(), source);
        let mut raw = Vec::new();
        write(&mut raw, &[123_456, 678_912]);
        assert_eq!(raw.len(), 18);
        assert_eq!(read(&mut raw.as_slice(), 2).unwrap(), [123_456, 678_912]);
    }
}
