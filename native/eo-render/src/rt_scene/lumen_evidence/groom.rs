//! Actual transmission along the two mutually exclusive screen-probe paths.
//! These counters live in the existing card readback. No other view is drawn.
use super::*;

pub(crate) const START: usize = 116 + crate::gi_contact::evidence::WORDS;
pub(crate) const WORDS: usize = 8;

pub(crate) fn shader() -> String {
    format!(
        r#"
const LP_GROOM_SCREEN = {START}u;
const LP_GROOM_TRACED = {traced}u;
fn lp_observe_groom(i: u32, transmission: f32, before: vec3f, after: vec3f) {{
    if (lc.settings.y == 0u || lp_groom.params.z < .5) {{ return; }}
    lc_observe(i);
    if (transmission < 1.) {{
        lc_observe(i + 1u);
        if (any(before != after)) {{ lc_observe(i + 2u); }}
        atomicMax(&lc.counts[i + 3u], u32(round((1. - transmission) * 65535.)));
    }}
}}
"#,
        traced = START + 4
    )
}

pub(super) fn validate(data: &[u8]) -> Result<()> {
    ensure!(data.len() == WORDS * 4, "Incomplete groom counters");
    let words: [u32; WORDS] = bytemuck::pod_read_unaligned(data);
    for lane in words.chunks_exact(4) {
        ensure!(
            lane[0] >= lane[1]
                && lane[1] >= lane[2]
                && (lane[1] > 0 || lane[3] == 0)
                && lane[3] <= 55050,
            "Inconsistent probe transmission through hair"
        );
    }
    Ok(())
}

pub(crate) fn report(data: &[u8]) -> Value {
    let w: [u32; WORDS] = bytemuck::pod_read_unaligned(data);
    let path = |v: &[u32]| {
        json!({
            "queries":v[0], "attenuated":v[1], "radiance_changed":v[2],
            "max_loss":(v[0]>0).then_some(f64::from(v[3])/65535.)
        })
    };
    json!({
        "screen":path(&w[..4]), "traced":path(&w[4..]),
        "scope":"Rays tested against the active four-slab groom. Changes are measured at the probe before filtering and composition."
    })
}

#[test]
fn lumen_hair_receipt_distinguishes_occlusion_from_changed_probe_light() {
    let mut words = [5u32, 3, 2, 32768, 7, 1, 0, 45000];
    let bytes = bytemuck::cast_slice(&words);
    validate(bytes).unwrap();
    assert_eq!(report(bytes)["screen"]["radiance_changed"], 2);
    assert_eq!(report(bytes)["traced"]["attenuated"], 1);
    assert_eq!(report(bytes)["traced"]["radiance_changed"], 0);
    assert!(validate(&bytes[4..]).is_err());
    for (i, v) in [(1, 6), (2, 4), (5, 0), (6, 2), (7, 65535)] {
        let old = std::mem::replace(&mut words[i], v);
        assert!(validate(bytemuck::cast_slice(&words)).is_err());
        words[i] = old;
    }
    assert!(report(&[0; WORDS * 4])["traced"]["max_loss"].is_null());
}
