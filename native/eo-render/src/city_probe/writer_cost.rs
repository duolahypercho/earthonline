//! A matched pair of private redraws before the ordinary six-writer pass.
//! Only the selected writers can differ. Both redraws retain the original
//! street-near pipeline, every reader, the same tables, and all seven lists.
//! A contrast is a cost diagnostic, never an eligible rendering variant.
use super::split::PARTIAL;
use crate::virtual_texture as vt;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug)]
pub(super) struct Trial {
    /// Lane bits to omit only in the private contrast pass.
    pub omit: u8,
    pub reference: usize,
    pub copy: bool,
}

impl Trial {
    pub(super) fn at(frame: u64) -> Option<Self> {
        // One pair every four frames. Each round covers a null pair, six
        // single-writer contrasts and the six-writer floor. Eight rounds
        // give one copy and three non-copy pairs per mask and order.
        // No counter or attachment copy is timed as a draw.
        if frame % 4 != 0 {
            return None;
        }
        const BITS: [u8; 8] = [0, 2, 16, 1, PARTIAL, 32, 4, 64];
        let round = (frame / 32 % 8) as usize;
        let slot = (frame / 4 % 8) as usize;
        let index = if round % 2 == 0 { slot } else { 7 - slot };
        Some(Self {
            omit: BITS[(index + 3 * (round / 2)) % 8],
            reference: (round % 2) ^ (round / 4),
            copy: round % 4 == 0,
        })
    }

    pub(super) fn retained(self, arm: usize, lane: usize) -> bool {
        arm == self.reference || self.omit & (1 << lane) == 0
    }

    pub(super) fn timing(self, ts: &[u64], period_ns: f64, valid: bool) -> Value {
        let base = crate::QUERIES_PER_FRAME as usize;
        let pair = |offset: usize| {
            let a = ts[base + offset];
            let b = ts[base + offset + 1];
            (valid && a >= ts[0] && b > a && b <= ts[3]).then(|| (b - a) as f64 * period_ns / 1e6)
        };
        // The second private pass uses the existing comparison query pair.
        let ms = [pair(2), pair(0)];
        let offset = |slot: usize| (ts[slot] as i128 - ts[0] as i128) as f64 * period_ns / 1e6;
        let endpoints = ms[0].zip(ms[1]).map(|_| {
            [
                [offset(base + 2), offset(base + 3)],
                [offset(base), offset(base + 1)],
                [offset(2), offset(3)],
            ]
        });
        let gap = endpoints.map(|e| e[1][0] - e[0][1]);
        json!({"omit": self.omit, "reference_index": self.reference,
            "reference_ms": ms[self.reference], "contrast_ms": ms[1-self.reference],
            "private_gap_ms": gap, "intervals_from_cull_ms":endpoints, "copy_round": self.copy})
    }
}

// Check each page ID, not just aggregate volume. The full private pass
// must reproduce the *actual* global counter delta, including any requests
// issued by untouched street-near. Only an omitted writer may go to zero.
// The existing attribution verifier independently checks all immutable
// bytes, miss words, reserved words and lengths. Keep its strict equal flag.
pub(super) fn compare(
    trial: Trial,
    mapped: &[u8],
    before: &[u8],
    real: &[u8],
    mut report: Value,
) -> Value {
    let stride = vt::layout().bytes() as usize;
    let word = |buf: &[u8], off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
    let mut bad_reference = 0;
    let mut bad_contrast = 0;
    for i in (0..vt::layout().feedback() as usize).step_by(4) {
        let mut sum = u64::from(word(before, i));
        for lane in 0..7 {
            let value = |arm: usize| word(mapped, (7 * arm + lane) * stride + i);
            let a = value(trial.reference);
            let b = value(1 - trial.reference);
            sum += u64::from(a);
            if b != if trial.retained(1 - trial.reference, lane) {
                a
            } else {
                0
            } {
                bad_contrast += 1;
            }
        }
        if sum != u64::from(word(real, i)) {
            bad_reference += 1;
        }
    }
    report["columns"] = json!(["lane", "word", "first", "second"]);
    report["reference_index"] = json!(trial.reference);
    report["omit"] = json!(trial.omit);
    report["bad_reference_words"] = json!(bad_reference);
    report["bad_contrast_words"] = json!(bad_contrast);
    report["selection_matches"] = json!(
        bad_reference == 0
            && bad_contrast == 0
            && report["table_ok"] == true
            && report["misses_ok"] == true
            && (trial.omit != 0 || report["equal"] == true)
    );
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_counterbalanced_pairs_without_touching_street_near() {
        let mut counts = [[[[0usize; 2]; 2]; 128]; 2];
        for id in 0..512 {
            let Some(t) = Trial::at(id) else {
                assert_ne!(id % 4, 0);
                continue;
            };
            assert_eq!(id % 4, 0);
            for lane in 0..7 {
                assert!(t.retained(t.reference, lane));
                assert!(lane != 3 || t.retained(1 - t.reference, lane));
            }
            counts[id as usize / 256][t.omit as usize][t.reference][usize::from(t.copy)] += 1;
        }
        for cycle in counts {
            for (i, pair) in cycle.iter().enumerate() {
                let expected = if matches!(i, 0 | 1 | 2 | 4 | 16 | 32 | 64 | 119) {
                    [3, 1]
                } else {
                    [0, 0]
                };
                assert_eq!(pair, &[expected; 2]);
            }
        }
    }

    #[test]
    fn timers_follow_execution_order_and_missing_pairs_stay_missing() {
        let mut ts = [0; super::super::MAX_Q as usize];
        ts[0] = 9;
        ts[3] = 99;
        let q = crate::QUERIES_PER_FRAME as usize;
        ts[q..q + 4].copy_from_slice(&[40, 47, 10, 21]);
        for reference in 0..2 {
            let t = Trial {
                omit: 2,
                reference,
                copy: false,
            };
            let d = t.timing(&ts, 1e6, true);
            assert_eq!(d["reference_ms"], [11.0, 7.0][reference]);
            assert_eq!(d["contrast_ms"], [7.0, 11.0][reference]);
            assert_eq!(d["private_gap_ms"], 19.);
            assert!(t.timing(&ts, 1e6, false)["reference_ms"].is_null());
        }
        ts[q] = 20;
        let t = Trial::at(0).unwrap();
        assert_eq!(t.timing(&ts, 1e6, true)["private_gap_ms"], -1.0);
        ts[q + 2] = 0;
        assert!(t.timing(&ts, 1e6, true)["intervals_from_cull_ms"].is_null());
        assert!(t.timing(&ts, 1e6, true)["private_gap_ms"].is_null());
        assert!(Trial::at(0).unwrap().timing(&ts, 1e6, true)["reference_ms"].is_null());
    }
}
