//! The sun's depth compared page by page: a virtual page is its level and cell,
//! whatever slot of the atlas holds it.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use eo_render::{GpuContext, Renderer};

use crate::shadow_passes::{Reader, SIDE};

/// (level, cell x, cell y)
type Key = (usize, i64, i64);

pub(crate) struct Page {
    slot: usize,
    /// hashes of the static and the posed tile
    depth: [u64; 2],
    drawn: bool,
}

pub(crate) struct Frame {
    cascades: Vec<u64>,
    pages: BTreeMap<Key, Page>,
    serial: u64,
    /// the slots whose list overflowed; known after the next frame.
    overflow: Option<u64>,
}

fn hash(bytes: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

/// After a frame: the last judged frame's overflow mask and, when `judged`, this
/// frame's cascades and named pages.
pub(crate) fn record(ctx: &GpuContext, r: &Renderer, reader: &Reader, frames: &mut Vec<Frame>, judged: bool) {
    let stats = r.virtual_shadow_stats();
    let receipt = &stats["overflow_receipt"];
    if let Some(serial) = receipt["serial"].as_u64()
        && let Some(f) = frames.iter_mut().find(|f| f.serial == serial)
    {
        f.overflow = receipt["mask"].as_u64();
    }
    if !judged {
        return;
    }
    let views = r.look.shadow_layer_views();
    let cascades = views[..3].iter().map(|v| reader.layer(ctx, v).0).collect();
    let mut pages = BTreeMap::new();
    let table = &stats["c0_table"];
    let mut serial = 0;
    if table.is_object() {
        serial = table["serial"].as_u64().unwrap();
        let atlas = reader.raw(ctx, &views[3]);
        let side = SIDE as usize;
        let tile = side / 4;
        for pair in table["cell_slots"].as_array().unwrap() {
            let (cell, slot) = (pair[0].as_u64().unwrap() as usize, pair[1].as_u64().unwrap() as usize);
            let level = cell / 64;
            let origin = |a: usize| table["origin"][level][a].as_i64().unwrap();
            let key = (level, origin(0) + (cell % 8) as i64, origin(1) + (cell / 8 % 8) as i64);
            let mut drawn = false;
            let depth = [0, 2].map(|half| {
                let (x, y) = (slot % 4 * tile, (slot / 4 + half) * tile);
                let rows: Vec<&[u8]> = (y..y + tile).map(|row| &atlas[(row * side + x) * 4..(row * side + x + tile) * 4]).collect();
                drawn |= rows.iter().any(|r| r.chunks_exact(4).any(|t| f32::from_le_bytes(t.try_into().unwrap()) < 1.0));
                hash(rows)
            });
            assert!(pages.insert(key, Page { slot, depth, drawn }).is_none(), "one key twice in the table");
        }
    }
    frames.push(Frame { cascades, pages, serial, overflow: None });
}

#[derive(Debug, Default)]
pub(crate) struct Seen {
    /// pages compared, static and posed halves both
    pub pages: usize,
    pub drawn: usize,
    /// pages whose static half an overflow left out of the comparison
    pub overflowed: usize,
    /// pages compared whole after an earlier frame had overflowed them
    pub recovered: usize,
}

/// Every frame's cascades and named pages are equal; only the static half of an
/// overflowed page may differ.
pub(crate) fn compare(what: &str, a: &[Frame], b: &[Frame]) -> Seen {
    assert_eq!(a.len(), b.len());
    let mut seen = Seen::default();
    let mut once = std::collections::BTreeSet::new();
    let mut differed = 0;
    for (k, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.cascades, b.cascades, "{what} frame {k}: cascades");
        assert_eq!(a.pages.keys().collect::<Vec<_>>(), b.pages.keys().collect::<Vec<_>>(), "{what} frame {k}: the pages the table names");
        if a.pages.is_empty() {
            continue;
        }
        let masks = [a.overflow, b.overflow].map(|m| m.unwrap_or_else(|| panic!("{what} frame {k}: no overflow mask came back")));
        for ((key, x), y) in a.pages.iter().zip(b.pages.values()) {
            let over = [(masks[0], x.slot), (masks[1], y.slot)].map(|(m, s)| m & (1 << s) != 0);
            assert_eq!(over[0], over[1], "{what} frame {k} page {key:?}: overflow");
            assert_eq!(x.depth[1], y.depth[1], "{what} frame {k} page {key:?}: posed depth");
            if over[0] {
                once.insert(*key);
                seen.overflowed += 1;
                differed += usize::from(x.depth[0] != y.depth[0]);
                continue;
            }
            assert_eq!(x.depth[0], y.depth[0], "{what} frame {k} page {key:?} (slots {} and {}): static depth", x.slot, y.slot);
            seen.pages += 1;
            seen.drawn += usize::from(x.drawn);
            seen.recovered += usize::from(once.contains(key));
        }
    }
    eprintln!("{what}: {seen:?}; {differed} overflowed static halves differed");
    seen
}
