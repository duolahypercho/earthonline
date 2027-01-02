//! Count contributions in the spatial pass that writes the half-float atlas.
//! There is no extra dispatch, texture copy or binding.
use super::*;

pub(crate) mod trace;

pub(crate) const START: usize = super::groom::START + super::groom::WORDS;
pub(crate) const WORDS: usize = 4;

pub(crate) fn instrument(trace: &str, filter: &mut String) {
    if !enabled() || !trace.contains("fn lc_observe(") {
        return;
    }
    let mut append = |site: &str, code: &str| {
        assert_eq!(
            filter.matches(site).count(),
            1,
            "missing probe observation {site}"
        );
        *filter = filter.replacen(site, &format!("{site}\n{code}"), 1);
    };
    append("    var total = mine;", "    var lpf_positive = 0u;");
    append(
        "        total += weight;",
        "        lpf_positive += select(0u, 1u, weight > 0.);",
    );
    // Count the radiance written by the filter, ignoring sub-half precision
    // differences and the separate contact correction in alpha.
    append(
        "    textureStore(rt_out_a, vec2i(gid.xy), out);",
        &format!(
            r#"    if (lc.settings.y != 0u) {{
        lc_observe({START}u);
        if (total > 1e-3 && lpf_positive > 0u) {{
            lc_observe({}u);
            atomicAdd(&lc.counts[{}u], lpf_positive);
            let rounded = vec3f(unpack2x16float(pack2x16float(out.xy)), unpack2x16float(pack2x16float(out.zz)).x);
            if (any(rounded != own.rgb)) {{ lc_observe({}u); }}
        }}
    }}"#,
            START + 1,
            START + 2,
            START + 3
        ),
    );
}

pub(super) fn validate(data: &[u8]) -> Result<()> {
    ensure!(
        data.len() == WORDS * 4,
        "Incomplete spatial filter counters"
    );
    let [cells, shared, taps, changed]: [u32; WORDS] = bytemuck::pod_read_unaligned(data);
    ensure!(
        cells >= shared
            && shared >= changed
            && taps >= shared
            && u64::from(taps) <= 8 * u64::from(shared),
        "Inconsistent spatial filter contributions"
    );
    Ok(())
}

pub(crate) fn report(data: &[u8]) -> Value {
    let [cells, shared, taps, changed]: [u32; WORDS] = bytemuck::pod_read_unaligned(data);
    json!({
        "cells":cells, "shared":shared, "positive_taps":taps, "radiance_changed":changed,
        "scope":"Eligible directions, cells sharing positive neighbour weights, and changed half-float RGB before gather."
    })
}

#[test]
fn lumen_probe_filter_rejects_unpaired_taps_and_changes() {
    for words in [[2u32, 3, 3, 1], [3, 1, 0, 0], [3, 1, 9, 0], [3, 1, 1, 2]] {
        assert!(validate(bytemuck::cast_slice(&words)).is_err());
    }
    for words in [[0u32; 4], [2, 2, 16, 0], [4, 3, 8, 2]] {
        let bytes = bytemuck::cast_slice(&words);
        validate(bytes).unwrap();
        assert_eq!(report(bytes)["radiance_changed"], words[3]);
        assert!(validate(&bytes[4..]).is_err());
    }
}
