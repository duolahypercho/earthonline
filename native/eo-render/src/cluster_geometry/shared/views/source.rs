//! Source spans from submitted bounded lists. Diagnostics append a fixed tail
//! to each existing counter copy. The original words and cull stay in place.
use crate::scene::ObjectKind;
use serde_json::{Value, json};

const LIMIT: usize = 16; // all camera banks, per view
const ORDINARY: usize = 64;
const ROW: usize = 19;
const VIEW: usize = 4 + 6 * 4 + (3 * LIMIT + ORDINARY) * ROW;
const PROBE_WORDS: usize = 12;

#[derive(Clone, Copy, Default)]
pub(crate) struct Capture(pub bool);

impl Capture {
    pub(crate) fn bytes(self, sun: bool) -> u64 {
        let extra = if self.0 {
            VIEW * if sun { 3 } else { 1 }
        } else {
            0
        };
        ((prefix(sun) + extra) * 4) as u64
    }

    /// Shift the following regions past the enlarged handoffs. Preserve padding.
    pub(crate) fn offset(self, at: u64) -> u64 {
        if !self.0 || at < crate::FB_PROBE {
            return at;
        }
        at + VIEW as u64 * 4 * if at == crate::FB_PROBE { 3 } else { 4 }
    }

    pub(crate) fn shader(self, mut src: String, sun: bool) -> String {
        if !self.0 {
            return src;
        }
        super::replace(
            &mut src,
            &format!("array<atomic<u32>, {}>", prefix(sun)),
            &format!("array<atomic<u32>, {}>", self.bytes(sun) / 4),
        );
        if sun {
            let command = "write_cmd(c * n + slot, count, 1u, first, o.base_vertex, i);";
            super::replace(
                &mut src,
                command,
                &format!(
                    "{command}\n                observe_source(c, c, slot, i, original, vec2u(first, count));"
                ),
            );
        } else {
            super::replace(
                &mut src,
                "    s = vec3u(1u, span);",
                "    let original = s.yz;\n    s = vec3u(1u, span);",
            );
            let command = "draws[b + 4u] = i;";
            super::replace(
                &mut src,
                command,
                &format!("{command}\n    observe_source(0u, 6u, slot, i, original, span);"),
            );
        }
        src.push_str(&format!(
            "
const SOURCE_BASE: u32 = {}u;
const SOURCE_VIEW: u32 = {VIEW}u;
const SOURCE_LIMIT: u32 = {LIMIT}u;
const SOURCE_ORDINARY: u32 = {ORDINARY}u;
const SOURCE_MODEL: u32 = {}u;
const SOURCE_ROW: u32 = {ROW}u;
",
            prefix(sun),
            ObjectKind::Model as u32
        ));
        src.push_str(crate::wgsl!("source.wgsl"));
        src
    }
}

fn prefix(sun: bool) -> usize {
    if sun {
        crate::look::SHADOW_COUNTER_WORDS
    } else {
        PROBE_WORDS
    }
}

/// The stamp belongs to the copied list. No lookup against a potentially
/// recycled *current* camera bank is needed to establish a source range.
pub(super) fn read(
    serial: u64,
    sun: bool,
    view: u32,
    bound: u32,
    word: impl Fn(usize) -> u32,
) -> Value {
    let list = if sun { view as usize } else { 0 };
    let base = prefix(sun) + list * VIEW;
    let commands = word(list);
    let planes: [[f32; 4]; 6] = std::array::from_fn(|i| {
        std::array::from_fn(|j| f32::from_bits(word(base + 4 + 4 * i + j)))
    });
    let mut valid =
        serial != 0 && commands <= bound && planes.iter().flatten().all(|v| v.is_finite());
    let counts: [u32; 4] = std::array::from_fn(|i| word(base + i));
    valid &= counts.iter().map(|&n| u64::from(n)).sum::<u64>() <= u64::from(commands);
    let mut dropped = [0u32; 4];
    let mut spans = Vec::new();
    let mut slots = std::collections::BTreeSet::new();
    let mut ids = std::collections::BTreeSet::new();
    for (bin, count) in counts.into_iter().enumerate() {
        let cap = if bin == 3 { ORDINARY } else { LIMIT };
        dropped[bin] = count.saturating_sub(cap as u32);
        for n in 0..(count as usize).min(cap) {
            let at = base + 28 + (bin * LIMIT + n) * ROW;
            let f = |i: usize| word(at + i);
            let (slot, object, kind) = (f(0), f(1), f(2) & 255);
            let (first, total, selected, kept) = (f(7), f(8), f(9), f(10));
            let (leaves, bank) = (f(11), f(12).checked_sub(1));
            let lo = [13, 14, 15].map(|i| f32::from_bits(f(i)));
            let hi = [16, 17, 18].map(|i| f32::from_bits(f(i)));
            valid &= slot < commands
                && slot < bound
                && slots.insert(slot)
                && ids.insert(object)
                && kept > 0
                && total % 3 == 0
                && kept % 3 == 0
                && selected.checked_sub(first).is_some_and(|offset| {
                    offset % 3 == 0 && offset.checked_add(kept).is_some_and(|end| end <= total)
                })
                && first.checked_add(total).is_some()
                && (0..3).all(|k| lo[k].is_finite() && hi[k].is_finite() && lo[k] <= hi[k])
                && match bin {
                    0 => bank.is_some_and(|b| b < LIMIT as u32) && leaves > 1,
                    1 => bank.is_none() && leaves > 1 && kept < total,
                    2 => bank.is_none() && leaves > 1 && kept == total,
                    _ => {
                        bank.is_none()
                            && leaves == 0
                            && kept == total
                            && kind == ObjectKind::Model as u32
                    }
                };
            spans.push(json!({
                "slot":slot, "object":object, "kind":kind, "group":f(3), "role":f(4),
                "material":f(5), "base_vertex":f(6) as i32,
                "source_first":first, "source_count":total, "first":selected, "count":kept,
                "leaves":leaves, "bank":bank, "min":lo, "max":hi,
            }));
        }
    }
    let trimmed = word(if sun { [6, 7, 14][list] } else { 10 });
    let bank_trims = spans
        .iter()
        .filter(|s| !s["bank"].is_null() && s["count"] != s["source_count"])
        .count();
    valid &= dropped[0] == 0 && u64::from(trimmed) == u64::from(counts[1]) + bank_trims as u64;
    json!({
        "serial":serial, "view":view, "commands":commands, "bound":bound, "valid":valid,
        "planes":(commands > 0).then_some(planes), "spans":spans,
        "omitted":{"banked":dropped[0], "static_trimmed":dropped[1], "static_kept":dropped[2], "ordinary_models":dropped[3]},
    })
}
