//! Count the traced diffuse additions at the selected screen receivers.
//! Clip mode borrows the still DI slots. Only the additive GI branch writes.
use super::{BYTES, INPUT, SAMPLES, probe_pixel};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) const MODE: u32 = 3;

pub(crate) fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let args = crate::rt_gi::process_args();
        crate::rt_scene::lumen_evidence::enabled()
            && !crate::restir_di::evidence::enabled()
            && args.iter().any(|a| a == "--clip")
            && args.iter().any(|a| a == "--light-samples")
            && args.iter().any(|a| crate::gi_contact::SWITCHES.contains(&a.as_str()))
            && std::env::var_os("EO_LIGHT_SAMPLES").is_some()
    })
}

pub(crate) fn instrument(source: String) -> String {
    let mut shader = source.replace("// gi:proof ", "");
    let taps = crate::wgsl!("../receiver_counts.wgsl");
    let (common, _) = taps.split_once("var<private> rc_positive_tap").unwrap();
    shader.push('\n');
    shader.push_str(common);
    shader
}

pub(crate) fn decode(bytes: &[u8], frame: u64, uv: &[[f32; 2]], size: [u32; 2]) -> Result<Value> {
    ensure!(
        bytes.len() == BYTES as usize && (1..=32).contains(&uv.len()),
        "invalid GI composite packet"
    );
    let words = bytemuck::pod_collect_to_vec::<_, u32>(bytes);
    if words[0] == 0 || words[1..3] != [frame as u32, (frame >> 32) as u32] {
        return Ok(json!({"state":"unavailable","scene_frame":frame,"reason":"no_current_additive_composite"}));
    }
    ensure!(
        words[0] == MODE && words[INPUT] as usize == uv.len() && size.iter().all(|&n| n > 0 && n <= 65536),
        "wrong GI composite layout"
    );
    let mut taps = Vec::with_capacity(uv.len());
    for (i, pair) in uv.iter().enumerate() {
        ensure!(
            words[INPUT + 1 + 2 * i..][..2] == pair.map(f32::to_bits),
            "wrong GI tap coordinates"
        );
        let pixel = probe_pixel(&words, i, size);
        let row = &words[SAMPLES + 11 * i..][..11];
        if row[0] == 0 {
            ensure!(row[1..].iter().all(|&v| v == 0), "stale GI addition");
            taps.push(json!({"pixel":pixel,"adds":0}));
            continue;
        }
        let [ao, fade, support] = [2, 3, 4].map(|at| f32::from_bits(row[at]));
        ensure!(
            row[1] == pixel[1] * size[0] + pixel[0]
                && row[5..].iter().all(|&v| v == 0)
                && ao.is_finite()
                && fade.is_finite()
                && fade > 0.
                && support.is_finite()
                && support > 0.,
            "invalid traced diffuse addition"
        );
        taps.push(json!({"pixel":pixel,"adds":row[0],"ao":ao,"fade":fade,"support":support}));
    }
    Ok(json!({"state":"recorded","scene_frame":frame,"size":size,"taps":taps,
        "scope":"Traced diffuse additions at the full-rate pixel, before blend. AO, fade and upsample support are from the first accepted addition."}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_composite_checks_pixel_clock_and_skipped_rows() {
        let uv = [[0.5f32, 0.25], [0., 0.]];
        let mut words = [0u32; BYTES as usize / 4];
        words[..3].copy_from_slice(&[MODE, 19, 0]);
        words[INPUT..INPUT + 3].copy_from_slice(&[2, 0.5f32.to_bits(), 0.25f32.to_bits()]);
        words[SAMPLES..SAMPLES + 5].copy_from_slice(&[1, 30, 1f32.to_bits(), 0.75f32.to_bits(), 1f32.to_bits()]);
        let read = |w: &[u32], frame| decode(bytemuck::cast_slice(w), frame, &uv, [12, 8]);
        let result = read(&words, 19).unwrap();
        assert_eq!(
            result["taps"][0],
            json!({"pixel":[6,2],"adds":1,"ao":1.,"fade":0.75,"support":1.})
        );
        assert_eq!(result["taps"][1], json!({"pixel":[0,0],"adds":0}));
        assert_eq!(read(&words, 20).unwrap()["state"], "unavailable");
        for (at, value) in [(SAMPLES, 0), (SAMPLES + 1, 31), (INPUT + 1, 0), (SAMPLES + 4, 0)] {
            let mut bad = words;
            bad[at] = value;
            assert!(read(&bad, 19).is_err());
        }
    }

    #[test]
    fn contact_composite_validates_both_additive_variants() {
        use crate::look::{ShaderFeatures, with_shader_features};
        for restir_di in [false, true] {
            let features = ShaderFeatures {
                rt_gi: true,
                light_field: true,
                restir_di,
                ..ShaderFeatures::NONE
            };
            let shader = with_shader_features(features, crate::rt_composite::shader_source);
            crate::cache_visibility_test::validate(&instrument(shader));
        }
    }

    #[test]
    fn contact_composite_gpu_reads_actual_factors_and_counts() {
        let src = crate::wgsl!("../../rt_composite.wgsl");
        let (_, at) = src.split_once("add = add + fade * (traced - ga.rgb);").unwrap();
        let record = at.lines().nth(1).unwrap();
        let kernel = format!(
            r#"
struct View {{ size: vec4f }}
var<private> rc_view: View;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {{
    rc_view.size = vec4f(6., 4., 12., 8.);
    for (var i = 0; i < 4; i++) {{
        let p = select(vec2i(6,2), vec2i(4,4), i > 0);
        let ao = select(1., 0.4, i > 0);
        let fade = 0.75;
        let s = vec4f(1.);
        {record}
    }}
    results[0] = vec4f(f32(atomicLoad(&rc_counts.samples[0])), f32(atomicLoad(&rc_counts.samples[1])),
        bitcast<f32>(atomicLoad(&rc_counts.samples[2])), bitcast<f32>(atomicLoad(&rc_counts.samples[3])));
    results[1] = vec4f(f32(atomicLoad(&rc_counts.samples[11])), f32(atomicLoad(&rc_counts.samples[12])),
        bitcast<f32>(atomicLoad(&rc_counts.samples[13])), f32(atomicLoad(&rc_counts.samples[22])));
}}"#
        );
        let mut words = [0u32; BYTES as usize / 4];
        words[0] = MODE;
        words[INPUT] = 3;
        words[INPUT + 1..INPUT + 5].copy_from_slice(&[0.5f32, 0.25, 4. / 12., 0.5].map(f32::to_bits));
        let rows = crate::metal_energy_tests::read_grid_with_input(
            instrument(kernel),
            1,
            1,
            Some((super::super::BINDING, bytemuck::cast_slice(&words))),
        )
        .expect("GPU readback required");
        assert_eq!(rows[0], [1., 30., 1., 0.75, 3., 52., 0.4, 0.]);
    }
}
