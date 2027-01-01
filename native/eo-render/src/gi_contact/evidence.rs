//! One bounded sample per observed frame, shared by play and stills.
//! Counters precede temporal filtering and use the existing card atlas.
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(crate) mod corner;
pub(crate) const WORDS: usize = 20;

pub(super) fn instrument(source: &mut String) {
    let refused = "    if (stencil.reason > 2u) {";
    super::swap(
        source,
        refused,
        &format!("    lc_observe(116u);\n{refused}\n        lc_observe(117u);"),
    );
    source.push('\n');
    source.push_str(crate::wgsl!("evidence.wgsl"));
    corner::instrument(source);
}

fn counts(data: &[u8]) -> [u32; WORDS] {
    bytemuck::pod_read_unaligned(data)
}

fn sum(w: &[u32; WORDS], slot: usize) -> u64 {
    u64::from(w[slot]) | (u64::from(w[slot + 1]) << 32)
}

/// Both the donor choice and the contact correction use the same guarded
/// stencil. If both are observed their receiver partitions must agree.
pub(crate) fn validate(data: &[u8], restir: [u64; 2]) -> Result<()> {
    ensure!(data.len() == WORDS * 4, "Incomplete GI contact evidence");
    let w = counts(data);
    let total = u64::from(w[0]);
    ensure!(
        w[1..6].iter().copied().map(u64::from).sum::<u64>() == total,
        "Unbalanced GI contact receiver decisions"
    );
    if total > 0 && restir != [0, 0] {
        ensure!(
            restir[1] == u64::from(w[1]) && restir[0] + restir[1] == total,
            "GI contact and ReSTIR disagree on donor support"
        );
    }
    ensure!(
        w[9] == 0
            && w[6..9].iter().all(|&v| v <= w[5])
            && [10, 12, 14]
                .iter()
                .all(|&i| sum(&w, i) <= (u64::from(w[5]) << 16)),
        "Invalid GI contact correction"
    );
    ensure!(
        if w[6] == 0 {
            w[16..].iter().all(|&x| x == 0)
        } else {
            w[17] != 0 && w[18] != 0
        },
        "Missing or stale GI contact normal pair"
    );
    Ok(())
}

fn normal(packed: u32) -> [f32; 3] {
    std::array::from_fn(|axis| (packed >> (axis * 8)) as i8 as f32 / 127.)
}

pub(crate) fn report(data: &[u8]) -> Value {
    let w = counts(data);
    if w[0] == 0 {
        return Value::Null;
    }
    let mean = |slot| (w[5] > 0).then(|| sum(&w, slot) as f64 / (65536. * f64::from(w[5])));
    json!({
        "schema":"eo-gi-contact/1",
        "receivers":w[0], "stencil_fallback":w[1], "ineligible":w[2],
        "clear":w[3], "already_covered":w[4], "corrected":w[5],
        "bent":w[6], "darkened":w[7], "bounce_fallback":w[8],
        "mean_residual":mean(10), "mean_bend_deg":mean(12).map(|v| v * 180.),
        "mean_relative_luma_loss":mean(14),
        "bent_sample":(w[6] > 0).then(|| json!({
            "pixel":[w[16] & 65535, w[16] >> 16],
            "normal":normal(w[17]), "bent_normal":normal(w[18]),
            "residual":f64::from(w[19] & 65535) / 65535.,
            "relative_luma_loss":f64::from(w[19] >> 16) / 65535.
        })),
        "scope":"Half-rate probe receivers on the parent frame. Means cover corrected irradiance before temporal filtering. One bent pair at its full-resolution pixel. Ineligible includes missing weight, inactive filter and thin cloth."
    })
}

#[cfg(test)]
mod tests;
