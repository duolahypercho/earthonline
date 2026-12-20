//! Exact feedback and residency receipts for the opt-in active split trial.
//! Record every non-zero page, including requests that missed, with the same
//! virtual ID used by the page reader. Zero entries are implicit. The capture
//! carries the four pack keys and their scan order separately.
#[cfg(test)]
#[path = "demand_tests.rs"]
mod tests;
use crate::virtual_texture as runtime;
#[cfg(test)]
use crate::virtual_texture::{BYTES, FEEDBACK_BYTES, SETS};
use eo_assets::virtual_texture as vt;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[cfg(test)]
const N: usize = SETS * vt::PAGES;
#[cfg(test)]
const P: usize = FEEDBACK_BYTES as usize;
#[cfg(test)]
const SLOTS: usize = (vt::SIDE / vt::PITCH).pow(2);
#[cfg(test)]
const LOCKED: usize = SETS * vt::PINNED;
fn word(data: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(data[4 * index..4 * index + 4].try_into().unwrap())
}

fn valid_table(bytes: &[u8]) -> bool {
    let layout = runtime::layout();
    let mut used = vec![false; layout.slots()];
    for id in 0..layout.count() {
        let entry = word(bytes, id) as usize;
        let local = id % vt::PAGES;
        if local >= vt::FINE {
            // Every ancestor search must terminate in its own pinned chain.
            if entry != 1 + id / vt::PAGES * vt::PINNED + (local - vt::FINE) {
                return false;
            }
        } else if entry != 0 && entry <= layout.locked() {
            return false;
        }
        if entry != 0 && (entry > layout.slots() || std::mem::replace(&mut used[entry - 1], true)) {
            return false;
        }
    }
    true
}

pub(super) fn report(before: &[u8], probe: &[u8], real: &[u8]) -> Option<Value> {
    let layout = runtime::layout();
    let n = layout.count();
    let p = layout.feedback() as usize;
    if p != 4 * (n + 2)
        || p + 4 * n > layout.bytes() as usize
        || [before, probe, real]
            .iter()
            .any(|d| d.len() != layout.bytes() as usize)
    {
        return None;
    }
    let table = &before[p..];
    let same_table = table == &probe[p..] && table == &real[p..];
    let valid = valid_table(table);
    let mut rows = Vec::new();
    let mut totals = [0u64; 2];
    let mut missing = [0u64; 2];
    let mut counters_ok = true;
    let mut unequal = 0;
    for id in 0..layout.count() {
        let a = word(before, id);
        let b = word(probe, id);
        let c = word(real, id);
        let slot = word(table, id);
        if b != c {
            unequal += 1;
        }
        if a | b | c | slot != 0 {
            rows.push([id as u32, slot, a, b, c]);
        }
        for (i, v) in [b, c].into_iter().enumerate() {
            let Some(n) = v.checked_sub(a) else {
                counters_ok = false;
                continue;
            };
            totals[i] += u64::from(n);
            if slot == 0 {
                missing[i] += u64::from(n);
            }
        }
    }
    let misses = [before, probe, real].map(|d| word(d, n));
    let outside = [before, probe, real].map(|d| word(d, n + 1));
    for i in 0..2 {
        counters_ok &= misses[i + 1].checked_sub(misses[0]).map(u64::from) == Some(missing[i]);
    }
    counters_ok &= outside == [0; 3]
        && u64::from(misses[0]) <= (0..n).map(|i| u64::from(word(before, i))).sum::<u64>();
    let equal = probe == real && same_table && valid && counters_ok;
    let sha256 = [before, probe, real].map(|d| {
        Sha256::digest(d)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    });
    Some(
        json!({"equal":equal,"counters_ok":counters_ok,"table_equal":same_table,
        "valid_table":valid,"unequal_pages":unequal,"outside":outside,"misses":misses,
        "samples":totals,"missing":missing,"pages":n,
        "sha256":sha256,
        "columns":["id","entry","before","probe","real"],"rows":rows}),
    )
}
