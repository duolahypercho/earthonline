//! City cull output already copied by the benchmark. These are selected
//! objects. Padding, submit bounds and virtual geometry can change how
//! many nonempty indirect commands the GPU actually consumes.
use super::summary;
use eo_render::{CLASS_WORD, COUNTER_WORDS, NEAR_WORD};
use serde_json::{Value, json};

const FIRST: usize = CLASS_WORD as usize;
const NEAR: usize = NEAR_WORD as usize;
// cull.wgsl::class_word assigns adjacent early/late pairs to the split
// lists. General keeps the original opaque words, even without a split.
const LISTS: [(&str, usize, usize); 7] = [
    ("general", 0, 10),
    ("street", FIRST, FIRST + 1),
    ("landmark", FIRST + 2, FIRST + 3),
    ("special", FIRST + 4, FIRST + 5),
    ("opaque_glass", FIRST + 6, FIRST + 7),
    ("general_near", NEAR, NEAR + 1),
    ("street_near", NEAR + 2, NEAR + 3),
];

pub(super) fn report(
    stats: &[u32],
    range: std::ops::Range<usize>,
    detail: bool,
) -> (Vec<f64>, Value) {
    let mut totals = Vec::with_capacity(range.len());
    let mut rows = Vec::new();
    let mut pairs = [const { [Vec::new(), Vec::new()] }; LISTS.len()];
    for i in range {
        let words = &stats[i * COUNTER_WORDS..(i + 1) * COUNTER_WORDS];
        let mut count = f64::from(words[1]); // transparent
        for ((_, early, late), [a, b]) in LISTS.iter().zip(&mut pairs) {
            a.push(f64::from(words[*early]));
            b.push(f64::from(words[*late]));
            count += f64::from(words[*early]) + f64::from(words[*late]);
        }
        totals.push(count);
        if detail {
            let opaque = LISTS.map(|(_, a, b)| [words[a], words[b]]);
            rows.push(json!({"frame":i,"opaque_early_late":opaque,"transparent":words[1]}));
        }
    }
    let mut lists = json!({});
    for ((name, _, _), [early, late]) in LISTS.into_iter().zip(pairs) {
        lists[name] = json!({"early":summary(&early),"late":summary(&late)});
    }
    let mut report = json!({"scope":"Objects selected into ordinary city indirect lists, excluding separate cluster commands. Includes opaque glass and near-volume lists omitted by older totals.",
        "opaque":lists});
    if detail {
        report["order"] = json!(LISTS.map(|(name, _, _)| name));
        report["frames"] = Value::Array(rows);
    }
    (totals, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_every_cull_list_once_without_padding_or_warmup() {
        let mut stats = [[0_u32; COUNTER_WORDS]; 3];
        stats[0].fill(99);
        stats[1][0] = 2;
        stats[1][1] = 3;
        stats[1][10] = 5;
        stats[1][13] = 2; // early subtotal, not an additional list
        stats[2][11..20].fill(500);
        for (i, word) in stats[2][20..32].iter_mut().enumerate() {
            *word = 1 << i;
        }
        let (compact, summary) = report(stats.as_flattened(), 1..3, false);
        assert!(summary.get("frames").is_none() && summary.get("order").is_none());
        let (counts, report) = report(stats.as_flattened(), 1..3, true);
        assert_eq!(compact, counts);
        assert_eq!(summary["opaque"], report["opaque"]);
        for (counters, &count) in stats[1..].iter().zip(&counts) {
            let readback = eo_render::CullReadback {
                counters: *counters,
                draws: Vec::new(),
                blend_draws: Vec::new(),
            };
            assert_eq!(count, f64::from(readback.draw_count()));
        }
        assert_eq!(counts, [10., 4095.]);
        assert_eq!(report["frames"][0]["frame"], 1);
        assert_eq!(report["frames"][0]["opaque_early_late"][0], json!([2, 5]));
        assert_eq!(report["frames"][0]["transparent"], 3);
        assert_eq!(report["opaque"]["opaque_glass"]["early"]["max"], 64.);
        assert_eq!(report["opaque"]["general_near"]["late"]["max"], 512.);
        assert_eq!(report["opaque"]["street_near"]["late"]["max"], 2048.);
    }
}
