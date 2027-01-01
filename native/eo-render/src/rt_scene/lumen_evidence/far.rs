//! Observations on the existing near-miss paths, before compositing.
//! Do not bind a reflection-only atlas. Only scenes with the card slot
//! can collect counters, which are cleared and copied by the card owner.
use super::*;
use crate::rt_gi::lumen::scene::BINDING;

pub(crate) const START: usize = super::probe::START + super::probe::WORDS;
pub(crate) const WORDS: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct View {
    enabled: bool,
    reflections: Option<u64>,
}

impl View {
    pub(super) fn capture(renderer: &Renderer) -> Self {
        Self {
            enabled: crate::reflected_city::on() && renderer.planet_scene().is_none(),
            reflections: renderer.rt_reflect().map(|p| p.stats().traced_frames),
        }
    }
}

pub(super) fn validate(data: &[u8], misses: u32, before: View, after: View) -> Result<()> {
    ensure!(data.len() == WORDS * 4, "Incomplete far-field counters");
    let words: [u32; WORDS] = bytemuck::pod_read_unaligned(data);
    ensure!(
        before.enabled == after.enabled && (after.enabled || words == [0; WORDS]),
        "Far-field counters on a disabled or changed view"
    );
    for lane in words.chunks_exact(4) {
        ensure!(
            lane.windows(2).all(|p| p[0] >= p[1]),
            "Inconsistent far-field hits"
        );
    }
    ensure!(
        words[0] <= misses,
        "More far queries than native probe misses"
    );
    if words[4] > 0 {
        ensure!(
            before
                .reflections
                .zip(after.reflections)
                .is_some_and(|(a, b)| b.checked_sub(a) == Some(1)),
            "Far reflection without this draw's trace"
        );
    }
    Ok(())
}

pub(crate) fn report(data: &[u8]) -> Value {
    let words: [u32; WORDS] = bytemuck::pod_read_unaligned(data);
    let lane = |w: &[u32]| {
        json!({
            "queries":w[0], "misses":w[0].checked_sub(w[1]), "triangle_hits":w[1],
            "used":w[2], "changed":w[3]
        })
    };
    json!({
        "schema":"eo-far-field/1", "diffuse_probes":lane(&words[..4]),
        "reflections":lane(&words[4..]),
        "scope":"Only eligible distant queries after a detailed miss. Used means a probe wall replaced sky or a reflected wall was selected ahead of water. Changed compares RGB there, before subsequent shading, filtering and compositing. No final pixel attribution."
    })
}

/// Called after feature selection, when surface-cache binding 21 is present.
/// fc_far_query is shared by both consumers. Count after its range, pitch
/// and ceiling guards, excluding the same helper's separate shadow rays.
pub(crate) fn instrument(pass: &mut String) {
    let probe = pass.contains("fn lrc_relocate(") && pass.contains("fn fc_environment(");
    let mirror = pass.contains("fn rr_trace(") && pass.contains("fn fc_city(");
    if !probe && !mirror {
        return;
    }
    // The native updater already declares lc. The reflection module uses
    // just the counter/settings prefix of that same scene group.
    if mirror {
        pass.push_str(&format!(
            r#"
struct FcObservation {{
    counts: array<atomic<u32>, {count}>,
    settings: vec4u,
}};
@group(0) @binding({BINDING}) var<storage,read_write> lc: FcObservation;
fn lc_observe(i: u32) {{
    if (lc.settings.y != 0u) {{ atomicAdd(&lc.counts[i], 1u); }}
}}
"#,
            count = COUNTER_BYTES / 4
        ));
    }
    let mut replace = |from: &str, to: &str| {
        assert_eq!(
            pass.matches(from).count(),
            1,
            "missing far-field observation site {from}"
        );
        *pass = pass.replacen(from, to, 1);
    };
    let first = if probe { START } else { START + 4 };
    replace(
        "return fc_hit(o, d, first, last, false);",
        &format!(
            r#"
    lc_observe({first}u);
    let distant_hit = fc_hit(o, d, first, last, false);
    if (distant_hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {{ lc_observe({}u); }}
    return distant_hit;"#,
            first + 1
        ),
    );
    if probe {
        let result = "mix(bounce, sky, clamp(1. - exp(-h.t / 3600.), 0., .68))";
        replace(
            &format!("return {result};"),
            &format!(
                r#"
    let distant_light = {result};
    lc_observe({}u);
    if (any(distant_light != sky)) {{ lc_observe({}u); }}
    return distant_light;"#,
                first + 2,
                first + 3
            ),
        );
    } else {
        replace(
            "rad = city.rgb;",
            &format!(
                r#"
        lc_observe({}u);
        if (any(rad != city.rgb)) {{ lc_observe({}u); }}
        rad = city.rgb;"#,
                first + 2,
                first + 3
            ),
        );
    }
}

#[cfg(test)]
pub(crate) fn observing<R>(run: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_OBSERVE.set(self.0);
        }
    }
    let _restore = Restore(TEST_OBSERVE.replace(true));
    run()
}

#[cfg(test)]
mod tests;
