//! Source spans from submitted bounded lists. Diagnostics append a fixed tail
//! to each existing counter copy. The original words and cull stay in place.
use crate::scene::ObjectKind;
use serde_json::{Value, json};

const LIMIT: usize = 16; // all camera banks, per view
const ORDINARY: usize = 64;
const ROW: usize = 19;
const VIEW: usize = 4 + 6 * 4 + (3 * LIMIT + ORDINARY) * ROW;
const PROBE_WORDS: usize = 12;
const PIN_LIMIT: usize = 8;
// Each pin either references a general sample from this view or contains
// one additional row. Categories are ordinary, kept and trimmed.
const PIN_WORDS: usize = 4 + 3 * PIN_LIMIT * (1 + ROW);
const SUN_VIEW: usize = VIEW + PIN_WORDS;

/// Diagnostic-only material mask. Leave the immutable headers and leaf
/// offsets alone and keep the streamed banks anchored at the buffer end.
/// Header y remains a nonzero bounded flag, or points at the first mask
/// word with the material count immediately before it.
pub(super) fn mark_projected(
    rows: &mut Vec<[u32; 4]>,
    materials: &[crate::authored::GpuMaterial],
    max_rows: u64,
) {
    use crate::cluster_geometry::submission::displacement::projected;
    let extra = 1 + materials.len().div_ceil(128);
    if materials.is_empty() || (rows.len() + extra) as u64 > max_rows.min(u32::MAX as u64) {
        return;
    }
    let mut mask = vec![[0u32; 4]; extra];
    for (i, m) in materials.iter().enumerate() {
        if projected::source_binding(m) {
            mask[1 + i / 128][i / 32 % 4] |= 1 << (i % 32);
        }
    }
    if mask.iter().all(|row| *row == [0; 4]) {
        return;
    }
    mask[0][0] = materials.len() as u32;
    let bank = rows[0][2] as usize;
    let at = if bank != 0 { bank } else { rows.len() };
    rows[0][1] = (at + 1) as u32;
    if bank != 0 {
        rows[0][2] = (bank + extra) as u32;
    }
    rows.splice(at..at, mask);
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Capture(pub bool);

impl Capture {
    pub(crate) fn bytes(self, sun: bool) -> u64 {
        let extra = if self.0 {
            if sun { 3 * SUN_VIEW } else { VIEW }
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
        let probe = if at == crate::FB_PROBE { 0 } else { VIEW };
        at + (3 * SUN_VIEW + probe) as u64 * 4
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
const SOURCE_VIEW: u32 = {}u;
const SOURCE_SUN: bool = {sun};
const SOURCE_PINS: u32 = {VIEW}u;
const SOURCE_PIN_LIMIT: u32 = {PIN_LIMIT}u;
const SOURCE_LANDMARK: u32 = {}u;
const SOURCE_LIMIT: u32 = {LIMIT}u;
const SOURCE_ORDINARY: u32 = {ORDINARY}u;
const SOURCE_MODEL: u32 = {}u;
const SOURCE_ROW: u32 = {ROW}u;
",
            prefix(sun),
            if sun { SUN_VIEW } else { VIEW },
            ObjectKind::Landmark as u32,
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
    let base = prefix(sun) + list * SUN_VIEW;
    let commands = word(list);
    let planes: [[f32; 4]; 6] = std::array::from_fn(|i| {
        std::array::from_fn(|j| f32::from_bits(word(base + 4 + 4 * i + j)))
    });
    let mut valid =
        serial != 0 && commands <= bound && planes.iter().flatten().all(|v| v.is_finite());
    let counts: [u32; 4] = std::array::from_fn(|i| word(base + i));
    let pin = base + VIEW;
    let pinned: [u32; 3] = if sun {
        std::array::from_fn(|i| word(pin + i))
    } else {
        [0; 3]
    };
    // Only unsliced projected cells are outside the four ordinary bins.
    let sampled = counts.iter().map(|&n| u64::from(n)).sum::<u64>();
    valid &= sampled + u64::from(pinned[0]) <= u64::from(commands)
        && pinned[1] <= counts[2]
        && pinned[2] <= counts[1];
    let mut dropped = [0u32; 7];
    let mut spans = Vec::new();
    let mut projected = Vec::new();
    let mut referenced = std::collections::BTreeSet::new();
    let mut inline = [0u32; 3];
    let mut slots = std::collections::BTreeSet::new();
    let mut ids = std::collections::BTreeSet::new();
    for (bin, count) in counts.into_iter().chain(pinned).enumerate() {
        let cap = match bin {
            0..=2 => LIMIT,
            3 => ORDINARY,
            _ => PIN_LIMIT,
        };
        dropped[bin] = count.saturating_sub(cap as u32);
        for n in 0..(count as usize).min(cap) {
            let (at, shared) = if bin < 4 {
                (base + 28 + (bin * LIMIT + n) * ROW, false)
            } else {
                let category = bin - 4;
                let slot = pin + 4 + (category * PIN_LIMIT + n) * (1 + ROW);
                let link = word(slot) as usize;
                if link == 0 {
                    inline[category] += 1;
                    (slot + 1, false)
                } else {
                    // Accept exact row starts in this view and category only.
                    // Never follow an unchecked offset from the GPU.
                    let source = if category == 1 { 2 } else { 1 };
                    let start = base + 28 + source * LIMIT * ROW;
                    let end = start + LIMIT.min(counts[source] as usize) * ROW;
                    if category == 0
                        || !(start..end).contains(&link)
                        || !(link - start).is_multiple_of(ROW)
                        || !referenced.insert(link)
                    {
                        valid = false;
                        continue;
                    }
                    (link, true)
                }
            };
            let f = |i: usize| word(at + i);
            let (slot, object, kind) = (f(0), f(1), f(2) & 255);
            let (first, total, selected, kept) = (f(7), f(8), f(9), f(10));
            let (leaves, bank) = (f(11), f(12).checked_sub(1));
            let lo = [13, 14, 15].map(|i| f32::from_bits(f(i)));
            let hi = [16, 17, 18].map(|i| f32::from_bits(f(i)));
            valid &= slot < commands
                && slot < bound
                && (shared || (slots.insert(slot) && ids.insert(object)))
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
                    3 => {
                        bank.is_none()
                            && leaves == 0
                            && kept == total
                            && kind == ObjectKind::Model as u32
                    }
                    _ => {
                        bank.is_none()
                            && f(2) == ObjectKind::Landmark as u32
                            && match bin {
                                4 => leaves == 0 && kept == total,
                                5 => leaves > 1 && kept == total,
                                6 => leaves > 1 && kept < total,
                                _ => false,
                            }
                    }
                };
            let output = if bin < 4 { &mut spans } else { &mut projected };
            output.push(json!({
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
    // An inline shared sample must account for a real omission from the
    // corresponding general sample. The cull and its trim count are unchanged.
    valid &= inline[1] <= dropped[2] && inline[2] <= dropped[1];
    let mut result = json!({
        "serial":serial, "view":view, "commands":commands, "bound":bound, "valid":valid,
        "planes":(commands > 0).then_some(planes), "spans":spans,
        "omitted":{"banked":dropped[0], "static_trimmed":dropped[1], "static_kept":dropped[2], "ordinary_models":dropped[3]},
    });
    if sun {
        result["projected"] = json!({
            "spans":projected,
            "omitted":{"ordinary":dropped[4], "kept":dropped[5], "trimmed":dropped[6]},
        });
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanite_aux_views_clip_projected_spans_survive_full_bins_and_refuse_false_links() {
        // Sixteen static trims fill the general sample before the projected
        // cells arrive. Each of the three pin bins also loses a distinct count.
        let mut words = vec![0u32; Capture(true).bytes(true) as usize / 4];
        let base = prefix(true) + SUN_VIEW;
        let pin = base + VIEW;
        let general = |bin: usize, n: usize| base + 28 + (bin * LIMIT + n) * ROW;
        let pinned = |bin: usize, n: usize| pin + 4 + (bin * PIN_LIMIT + n) * (ROW + 1);
        let row = |slot: u32, leaves: u32, count: u32| {
            [
                slot,
                100 + slot,
                ObjectKind::Landmark as u32,
                0,
                0,
                1,
                3,
                12,
                9,
                12,
                count,
                leaves,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ]
        };
        let mut put = |at, r: [u32; ROW]| words[at..at + ROW].copy_from_slice(&r);
        for n in 0..LIMIT {
            put(general(1, n), row(n as u32, 3, 3));
        }
        for n in 0..PIN_LIMIT {
            put(pinned(2, n) + 1, row(16 + n as u32, 3, 3));
            put(pinned(0, n) + 1, row(27 + n as u32, 0, 9));
        }
        for n in 0..10 {
            put(general(2, n), row(36 + n as u32, 3, 9));
        }
        for n in 0..PIN_LIMIT {
            words[pinned(1, n)] = general(2, n) as u32;
        }
        words[1] = 46;
        words[7] = 27;
        words[base + 1] = 27;
        words[base + 2] = 10;
        words[pin..pin + 3].copy_from_slice(&[9, 10, 11]);
        let report = |w: &[u32]| read(89, true, 1, 46, |i| w[i]);
        let data = report(&words);
        assert_eq!(data["valid"], true);
        assert_eq!(data["spans"].as_array().unwrap().len(), 26);
        assert_eq!(data["omitted"]["static_trimmed"], 11);
        assert_eq!(data["projected"]["spans"].as_array().unwrap().len(), 24);
        assert_eq!(
            data["projected"]["omitted"],
            json!({"ordinary":1,"kept":2,"trimmed":3})
        );
        // Reject unaligned, out-of-range, duplicate, unrelated or missing
        // references as well as invented slots, counts or triangle ranges.
        for (at, value) in [
            (pinned(1, 0), u32::MAX),
            (pinned(1, 0), general(2, 0) as u32 + 1),
            (pinned(1, 0), general(2, 1) as u32),
            (pinned(1, 0), general(1, 0) as u32),
            (pinned(1, 0), general(2, 10) as u32),
            (pinned(0, 0), general(2, 0) as u32),
            (pinned(0, 0) + 1, 46),
            (pinned(0, 0) + 1, 1),
            (pinned(0, 0) + 3, ObjectKind::Model as u32),
            (pinned(2, 0) + 10, 13),
            (pinned(2, 0) + 11, 12),
            (pin, 10),
            (pin + 1, 11),
            (7, 28),
        ] {
            let mut bad = words.clone();
            bad[at] = value;
            assert_eq!(report(&bad)["valid"], false, "word {at} = {value}");
        }
    }
}
