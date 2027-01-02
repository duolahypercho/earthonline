//! Sparse forward diffuse samples for a fixed light check or its reference.
//! The ordinary opaque draw exports candidates. Only the existing composite
//! knows which fragment won. Join the two in the existing sample readback.
use super::lamp_receivers;
use crate::rt_composite::receiver_counts;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

pub(super) mod sun;

const LIMIT: usize = 16;
const TAP: usize = 3 + LIMIT * 10;
pub(super) const BYTES: u64 = (3 + 32 * TAP) as u64 * 4;
pub(super) const READBACK: u64 = BYTES + receiver_counts::BYTES;

// The proof launcher explicitly sets 0 on --light-reference and 1 on the
// stochastic capture. Unset, arbitrary shots and the editor do not opt in.
pub(super) fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        sun::requested() || retained() || std::env::var("EO_RESTIR_EVIDENCE").as_deref() == Ok("0")
            && std::env::var_os("EO_SHOT_FRAMES").is_some()
            && !lamp_receivers::requested()
            && [
                "--shots",
                "--no-restir-di",
                "--light-samples",
                "--scene-light-capture",
            ]
            .iter()
            .all(|key| std::env::args().any(|arg| arg == *key))
    })
}

/// On active fixed shots the DI recorder owns the one composite winner
/// and the existing map. Do not arm a second composite or reuse its slots.
pub(crate) fn retained() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::restir_di::evidence::enabled()
            && std::env::var_os("EO_SHOT_FRAMES").is_some()
            && !lamp_receivers::requested()
            && ["--shots", "--restir-di", "--light-samples", "--scene-light-capture"]
                .iter()
                .all(|key| std::env::args().any(|arg| arg == *key))
    })
}

pub(crate) fn retained_buffer(renderer: &crate::Renderer) -> Option<&wgpu::Buffer> {
    let composite = renderer.rt_composite.as_ref()?;
    if !retained() || !supported_view() || !composite.restir_di || composite.pt_restir_di
        || !composite.gi || composite.compact_ab || composite.receiver_counts.is_none()
    {
        return None;
    }
    renderer.look.lamp_receivers.as_ref()
}

// Set while allocating the shared look bindings, before composing shaders.
pub(super) static BOUND: AtomicBool = AtomicBool::new(false);

pub(crate) fn bound() -> bool {
    BOUND.load(Ordering::Acquire)
}

// A VT split reader is required to be storage-write free. Never invalidate
// that contract to collect a tap, or force a different texture path.
pub(crate) fn supported_view() -> bool {
    bound()
        && !crate::city_probe::vt_control()
        && !crate::city_probe::vt_null()
        && !(crate::virtual_texture::enabled()
            && crate::pbr_pipeline::vt_split_feedback()
            && !crate::virtual_texture::visible::on())
}

// The city, props and agents share this operand. Only the opaque people
// material can reclassify an agent and apply its extra channel attenuation.
pub(crate) fn instrument(mut src: String, class: u32) -> String {
    if sun::requested() {
        return sun::instrument(src, class);
    }
    if !src.contains("fn sky_local_lights_ao(")
        || !src.contains("out.b = rtg_b;")
        || !src.contains("fn fs_rtg(")
        || !src.contains("// cl:proof ")
    {
        return src;
    }
    let support = if class == 3 {
        crate::agents::receiver_di_support(crate::look::shader_features())
    } else {
        crate::agents::DI_LAMP_SUPPORT.into()
    };
    let mut taps = 0;
    for (power, indoor) in [
        ("li.color * e", "!has_shadow_map"),
        ("li_col * e", "false"),
        ("ph_col * ph_e", "false"),
    ] {
        for d in [
            "sky_source_diffuse(diffuse, l, v, li.kind != 5u) / LK_PI",
            "diffuse / LK_PI",
        ] {
            let accumulation = if indoor == "false" {
                "out = out + "
            } else {
                "let contrib = "
            };
            let old = format!("{accumulation}{power} * ({d} + ");
            if !src.contains(&old) {
                continue;
            }
            let replacement = format!(
                "let cl_power = {power}; {accumulation}cl_power * (cl_operand({d}, cl_power, {indoor}, cl_inside && d2_raw < li.range * li.range && {support}) + "
            );
            src = src.replace(&old, &replacement);
            taps += 1;
        }
    }
    if taps == 0 {
        return src;
    }
    src = src.replace("// cl:proof ", "")
        .replace("    rtg_init();", "    rtg_init();\n    cl_start(in.clip);")
        .replace("        var rg_keep_s = rg_keep;",
                 "        cl_scale *= rg_keep * lk_portal_weight;\n        cl_submitted = true;\n        var rg_keep_s = rg_keep;");
    // Share the exact local caps and wet-surface gain with the saved summand.
    for prefix in ["local_lit = local_lit * ", "local_lit *= "] {
        let mut rest = 0;
        while let Some(at) = src[rest..].find(prefix) {
            let begin = rest + at + prefix.len();
            let end = begin + src[begin..].find(';').expect("local light attenuation");
            src.insert(end, ')');
            src.insert_str(begin, "cl_gain(");
            rest = end + "cl_gain()".len() + 1;
        }
    }
    let start = src.find("fn rtg_pack(").expect("G-buffer export");
    let at = start
        + src[start..]
            .find("    return out;")
            .expect("G-buffer return");
    src.insert_str(at, &format!("    cl_export(out.n, out.b, {class}u);\n"));
    src.push('\n');
    src.push_str(include_str!("clustered.wgsl"));
    src
}

pub(crate) fn composite(source: String) -> String {
    let marker = "let d = textureLoad(rc_depth, p, 0);";
    assert_eq!(source.matches(marker).count(), 1);
    source.replacen(marker, r#"let d = textureLoad(rc_depth, p, 0);
    if (rc_counts.mode != 0u && (p.x & 1) == 0 && (p.y & 1) == 0) {
        for (var i = 0u; i < rc_counts.probes[0]; i++) {
            let uv_cl = bitcast<vec2f>(vec2u(rc_counts.probes[2u*i+1u], rc_counts.probes[2u*i+2u]));
            let hp = min(vec2i(floor(uv_cl * dims + vec2f(0.5))) / 2, max(vec2i(dims) / 2 - vec2i(1), vec2i(0)));
            if (any(2 * hp != p)) { continue; }
            let off = 11u * i;
            let n_cl = vec3u(round(gn.xyz * 1023.));
            atomicStore(&rc_counts.samples[off], u32(round(gn.a * 3.)));
            atomicStore(&rc_counts.samples[off+1u], u32(p.y) * u32(dims.x) + u32(p.x));
            atomicStore(&rc_counts.samples[off+2u], bitcast<u32>(d));
            atomicStore(&rc_counts.samples[off+3u], n_cl.x | (n_cl.y << 10u) | (n_cl.z << 20u));
            let response_cl = textureLoad(rc_gb_b, p, 0);
            atomicStore(&rc_counts.samples[off+8u], pack2x16float(response_cl.xy));
            atomicStore(&rc_counts.samples[off+9u], pack2x16float(response_cl.zw));
            for (var j = 0u; j < 4u; j++) {
                atomicStore(&rc_counts.samples[off+4u+j], bitcast<u32>(response_cl[j]));
            }
        }
    }"#, 1)
}

fn probe_xy(uv: [f32; 2], size: [u32; 2]) -> [u32; 2] {
    [0, 1].map(|j| {
        2 * (((uv[j] * size[j] as f32).round() as u32 / 2).min((size[j] / 2).saturating_sub(1)))
    })
}

fn controls(uv: &[[f32; 2]], size: [u32; 2], frame: u64) -> Vec<u32> {
    let mut words = vec![0; BYTES as usize / 4];
    words[..3].copy_from_slice(&[uv.len() as u32, frame as u32, (frame >> 32) as u32]);
    for (tap, &coord) in words[3..].chunks_exact_mut(TAP).zip(uv) {
        tap[..2].copy_from_slice(&probe_xy(coord, size));
    }
    words
}

impl crate::Renderer {
    /// Arm a fixed reference still or a saved sun receiver draw. The ordinary
    /// sample map and the final composite transfer belong to that same draw.
    pub fn prepare_clustered_light_candidate(&self, ctx: &crate::GpuContext, size: [u32; 2]) {
        let Some(samples) = self.light_samples.get() else {
            return;
        };
        if retained() {
            if let Some(buffer) = retained_buffer(self)
                && let Some(frame) = crate::scene_light::recorded_frame().and_then(|n| n.checked_add(1))
            {
                let words = controls(&samples.uv, size, frame);
                ctx.queue.write_buffer(buffer, 0, bytemuck::cast_slice(&words));
            }
            return;
        }
        let Some(issue) = &samples.clustered_issue else {
            return;
        };
        let arm = || -> Result<(), &'static str> {
            let buffer = self.look.lamp_receivers.as_ref().ok_or(
                self.look
                    .lamp_receivers_unavailable
                    .unwrap_or("no_clustered_binding"),
            )?;
            if !supported_view() {
                return Err("read_only_texture_feedback");
            }
            let composite = self.rt_composite.as_ref().ok_or("no_composite")?;
            if composite.restir_di
                || composite.pt_restir_di
                || !composite.gi
                || composite.compact_ab
            {
                return Err("unsupported_reference_layout");
            }
            let counts = composite
                .receiver_counts
                .as_ref()
                .ok_or("no_composite_binding")?;
            let frame = crate::scene_light::recorded_frame()
                .and_then(|n| n.checked_add(1))
                .ok_or("no_scene_frame")?;
            let words = controls(&samples.uv, size, frame);
            ctx.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&words));
            counts.arm_with_clustered(frame, &samples.buffer, &samples.uv, Some(buffer.clone()));
            Ok(())
        };
        *issue.lock().unwrap() = arm().err();
    }
}

/// Convert the DI composite's own saved surface into the same join key
/// as a reference draw. The original counters are also used to validate
/// contributions, so change only the local copy of the packet.
pub(crate) fn decode_retained(
    bytes: &[u8], frame: u64, uv: &[[f32; 2]], size: [u32; 2],
) -> Result<Value> {
    let mut result = decode_packet(bytes, frame, uv, size, false, true)?;
    result["role"] = "retained".into();
    Ok(result)
}

pub(super) fn decode(bytes: &[u8], frame: u64, uv: &[[f32; 2]], size: [u32; 2]) -> Result<Value> {
    decode_as(bytes, frame, uv, size, sun::requested())
}

fn decode_as(bytes: &[u8], frame: u64, uv: &[[f32; 2]], size: [u32; 2], sun_taps: bool) -> Result<Value> {
    decode_packet(bytes, frame, uv, size, sun_taps, false)
}

fn decode_packet(
    bytes: &[u8], frame: u64, uv: &[[f32; 2]], size: [u32; 2], sun_taps: bool, retained: bool,
) -> Result<Value> {
    let stride = if sun_taps { sun::WORDS } else { 10 };
    let capacity = (TAP - 3) / stride;
    ensure!(
        bytes.len() == READBACK as usize && uv.len() <= 32 && size.iter().all(|&n| n > 0),
        "clustered sample extent"
    );
    let words = bytemuck::pod_collect_to_vec::<_, u32>(bytes);
    let (draw, saved) = words.split_at(BYTES as usize / 4);
    if saved[0] == 0 {
        return Ok(
            json!({"state":"unavailable","scene_frame":frame,"reason":"no_saved_composite"}),
        );
    }
    ensure!(
        matches!(saved[0], 1 | 2)
            && draw[0] as usize == uv.len()
            && draw[1..3] == saved[1..3]
            && draw[1] == frame as u32
            && draw[2] == (frame >> 32) as u32,
        "stale clustered frame"
    );
    let mut samples = Vec::new();
    for (i, &coord) in uv.iter().enumerate() {
        let tap = &draw[3 + i * TAP..][..TAP];
        let mut key = [0u32; 11];
        key.copy_from_slice(&saved[receiver_counts::SAMPLES + 11 * i..][..11]);
        let mut tagged = None;
        if retained && key[0] != 0 {
            // The DI class and acceptance bucket share a code. Keep the
            // exact class when the G-buffer supplied a tag.
            if saved[0] == 2 {
                tagged = Some(1 + (key[0] - 1) / 10);
            }
            key[0] = match key[0] {
                1..=5 | 11..=15 | 21..=25 => 2,
                31..=35 => 1,
                41 => 3,
                _ => anyhow::bail!("invalid retained DI class"),
            };
            let surface = &saved[receiver_counts::SURFACES + 6 * i..][..6];
            key[2..8].copy_from_slice(surface);
            let pack = |bits| u32::from(crate::ambient_bake::f16_bits(f32::from_bits(bits)));
            for j in 0..2 {
                key[8 + j] = pack(surface[2 + 2 * j]) | (pack(surface[3 + 2 * j]) << 16);
            }
        }
        let winner = &key[..];
        let xy = probe_xy(coord, size);
        ensure!(tap[..2] == xy, "wrong clustered tap");
        let seen = tap[2] as usize;
        let mut sample = json!({"full_xy":xy, "candidates":seen});
        if winner[0] != 0 {
            ensure!(
                winner[1] == xy[1] * size[0] + xy[0] && (1..=3).contains(&winner[0]),
                "wrong clustered winner"
            );
        }
        let mut candidates = tap[3..].chunks_exact(stride).take(seen).filter(|row| {
            tagged.is_none_or(|class| class == row[1])
                && (row[1] == 4) == (winner[0] == 1)
                && row[0] == winner[2]
                && row[7] == winner[3]
                && row[8..10] == winner[8..10]
        });
        let first = candidates.next();
        let state = match winner[0] {
            0 => "no_composite_sample",
            3 => {
                let depth = f32::from_bits(winner[2]);
                ensure!(
                    (0.0..=1.0).contains(&depth) && winner[3] < 1 << 30,
                    "invalid clustered glass surface"
                );
                sample["depth"] = depth.into();
                sample["normal_rgb10"] = winner[3].into();
                "glass_excluded"
            }
            _ if seen > capacity => "candidate_overflow",
            1 if first.is_none() => "unsupported_people",
            _ if first.is_none() => "no_matching_fragment",
            _ if candidates.next().is_some() => "ambiguous_fragment",
            _ if sun_taps => sun::decode(&mut sample, first.unwrap(), winner)?,
            _ => {
                let row = first.unwrap();
                let class = match row[1] {
                    1 => "opaque",
                    2 => "props",
                    3 => "vehicles",
                    4 => "people",
                    _ => anyhow::bail!("unknown clustered class"),
                };
                let scale = f32::from_bits(row[3]);
                let rgb = [4, 5, 6].map(|k| f32::from_bits(row[k]));
                let contribution = rgb.map(|v| v * scale);
                let depth = f32::from_bits(row[0]);
                let response = [4, 5, 6, 7].map(|k| f32::from_bits(winner[k]));
                ensure!(
                    (0.0..=1.0).contains(&depth)
                        && scale.is_finite()
                        && scale >= 0.
                        && rgb
                            .iter()
                            .chain(&contribution)
                            .chain(&response)
                            .all(|v| v.is_finite() && *v >= 0.)
                        && (row[2] > 0 || rgb == [0.; 3]),
                    "invalid clustered contribution"
                );
                sample["class"] = class.into();
                sample["depth"] = depth.into();
                sample["normal_rgb10"] = row[7].into();
                sample["response"] = json!(response);
                sample["terms"] = row[2].into();
                sample["diffuse_rgb"] = json!(rgb);
                sample["gain"] = scale.into();
                sample["contribution_rgb"] = json!(contribution);
                if row[2] == 0 {
                    "no_supported_term"
                } else if contribution.iter().any(|v| *v > 0.) {
                    "accepted_lit"
                } else {
                    "accepted_dark"
                }
            }
        };
        sample["state"] = state.into();
        samples.push(sample);
    }
    if sun_taps {
        return Ok(json!({"state":"recorded", "scene_frame":frame, "size":size, "capacity":capacity,
            "samples":samples, "scope":"Opaque C0 shadow map visibility before cloud, material and contact shading. Unique depth, normal and response match to the saved composite."}));
    }
    Ok(
        json!({"state":"recorded","scene_frame":frame,"size":size,"capacity":LIMIT,
        "samples":samples,"scope":"Sparse clustered diffuse from supported sky lamps, with local caps and the receiver base gain. Depth and normal matched to the saved composite. Excludes specular, pools, rare surface overrides, independent actor lamps, and any later processing. No frame sum."}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet() -> Vec<u32> {
        let mut values = controls(&[[0.5, 0.5]], [10, 10], 72);
        values.resize(READBACK as usize / 4, 0);
        let (draw, saved) = values.split_at_mut(BYTES as usize / 4);
        // The hidden candidate is brighter, appears first and has the same normal.
        draw[5] = 2;
        draw[6..16].copy_from_slice(&[
            0.3f32.to_bits(),
            1,
            1,
            1f32.to_bits(),
            9f32.to_bits(),
            0,
            0,
            77,
            0x3c00,
            0,
        ]);
        draw[16..26].copy_from_slice(&[
            0.6f32.to_bits(),
            2,
            1,
            0.5f32.to_bits(),
            2f32.to_bits(),
            0,
            0,
            77,
            0x3c00,
            0,
        ]);
        saved[..3].copy_from_slice(&[2, 72, 0]);
        saved[receiver_counts::SAMPLES..][..10].copy_from_slice(&[
            2,
            44,
            0.6f32.to_bits(),
            77,
            1f32.to_bits(),
            0,
            0,
            0,
            0x3c00,
            0,
        ]);
        values
    }

    fn read(values: &[u32]) -> Result<Value> {
        decode(bytemuck::cast_slice(values), 72, &[[0.5, 0.5]], [10, 10])
    }

    #[test]
    fn clustered_retained_joins_the_active_surface_without_overwriting_the_di_addition() {
        let mut values = packet();
        let base = BYTES as usize / 4;
        let at = base + receiver_counts::SAMPLES;
        let surface = base + receiver_counts::SURFACES;
        let read = |words: &[u32]| {
            decode_retained(bytemuck::cast_slice(words), 72, &[[0.5, 0.5]], [10, 10])
        };
        values[at] = 15; // tagged prop, positive DI contribution
        values[at+2..at+11].fill(9f32.to_bits());
        values[surface..surface+6].copy_from_slice(&[0.6f32.to_bits(), 77, 1f32.to_bits(), 0, 0, 0]);
        let result = read(&values).unwrap();
        assert_eq!(result["role"], "retained");
        let sample = &result["samples"][0];
        assert_eq!(sample["class"], "props");
        assert_eq!(sample["contribution_rgb"], json!([1., 0., 0.]));
        assert_eq!(values[at+2], 9f32.to_bits());
        // The eligible lamp was reached but its diffuse term was zeroed.
        values[20] = 0;
        assert_eq!(read(&values).unwrap()["samples"][0]["state"], "accepted_dark");
        values[18] = 0;
        assert_eq!(read(&values).unwrap()["samples"][0]["state"], "no_supported_term");
        values[18] = 1;
        values[surface+2] = 0.5f32.to_bits();
        assert_eq!(read(&values).unwrap()["samples"][0]["state"], "no_matching_fragment");
        values[surface+2] = 1f32.to_bits();
        values[at] = 25;
        assert_eq!(read(&values).unwrap()["samples"][0]["state"], "no_matching_fragment");
        values[at] = 35;
        assert_eq!(read(&values).unwrap()["samples"][0]["state"], "unsupported_people");
        values[at] = 41;
        assert_eq!(read(&values).unwrap()["samples"][0]["state"], "glass_excluded");
        values[at] = 0;
        assert_eq!(read(&values).unwrap()["samples"][0]["state"], "no_composite_sample");
        values[at] = 6;
        assert!(read(&values).is_err());
        values[at] = 15;
        values[base+1] -= 1;
        assert!(read(&values).is_err());
        assert!(read(&values[1..]).is_err());
    }

    #[test]
    fn clustered_reference_uses_only_the_winning_fragment() {
        let mut values = packet();
        let tap = &read(&values).unwrap()["samples"][0];
        assert_eq!(tap["state"], "accepted_lit");
        assert_eq!(tap["full_xy"], json!([4, 4]));
        assert_eq!(tap["class"], "props");
        assert_eq!(tap["contribution_rgb"], json!([1., 0., 0.]));
        values[16] = 0.1f32.to_bits();
        assert_eq!(
            read(&values).unwrap()["samples"][0]["state"],
            "no_matching_fragment"
        );
        values[16] = 0.6f32.to_bits();
        values[6] = values[16];
        values[14] = 0; // Equal depth and normal, different stored diffuse response.
        assert_eq!(
            read(&values).unwrap()["samples"][0]["state"],
            "accepted_lit"
        );
        values[14] = 0x3c00;
        assert_eq!(
            read(&values).unwrap()["samples"][0]["state"],
            "ambiguous_fragment"
        );
        values[5] = LIMIT as u32 + 1;
        assert_eq!(
            read(&values).unwrap()["samples"][0]["state"],
            "candidate_overflow"
        );
    }

    #[test]
    fn clustered_reference_rejects_old_frames_and_reports_unobserved_receivers() {
        let base = BYTES as usize / 4;
        let winner = base + receiver_counts::SAMPLES;
        for (offset, bad) in [
            (1, 71),
            (base + 1, 73),
            (3, 5),
            (winner + 1, 45),
            (20, f32::NAN.to_bits()),
            (18, 0),
        ] {
            let mut values = packet();
            values[offset] = bad;
            assert!(read(&values).is_err(), "accepted invalid word {offset}");
        }
        for (tag, state) in [
            (0, "no_composite_sample"),
            (1, "unsupported_people"),
            (3, "glass_excluded"),
        ] {
            let mut values = packet();
            values[winner] = tag;
            let tap = &read(&values).unwrap()["samples"][0];
            assert_eq!(tap["state"], state);
            assert!(tap.get("contribution_rgb").is_none());
        }
    }

    #[test]
    fn clustered_reference_requires_packed_person_winner_and_response() {
        let mut values = packet();
        let winner = BYTES as usize / 4 + receiver_counts::SAMPLES;
        values[17] = 4;
        assert_eq!(
            read(&values).unwrap()["samples"][0]["state"],
            "no_matching_fragment"
        );
        values[winner] = 1;
        let tap = &read(&values).unwrap()["samples"][0];
        assert_eq!(tap["class"], "people");
        assert_eq!(tap["state"], "accepted_lit");
        values[24] ^= 1;
        assert_eq!(
            read(&values).unwrap()["samples"][0]["state"],
            "unsupported_people"
        );
        values[winner] = 3;
        let glass = &read(&values).unwrap()["samples"][0];
        assert_eq!(glass["normal_rgb10"], 77);
        assert!(glass.get("response").is_none() && glass.get("contribution_rgb").is_none());
        values[winner + 2] = f32::NAN.to_bits();
        assert!(read(&values).is_err());
    }

    #[test]
    fn clustered_reference_gpu_preserves_the_operand_and_selects_the_requested_pixel() {
        let src = include_str!("clustered.wgsl")
            .replace("@group(1) @binding(33)", "@group(0) @binding(1)")
            + r#"
@group(0) @binding(0) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x != 0u) { return; }
    cl_start(vec4f(4.5, 4.5, .25, 1.));
    cl_inside = cl_index != 0u;
    cl_submitted = true;
    cl_scale = 1.;
    let base = cl_operand(vec3f(.5, .25, .125), vec3f(4.), false, true);
    _ = cl_operand(vec3f(20.), vec3f(3.), false, false);
    _ = cl_operand(vec3f(2.), vec3f(.5), true, true);
    cl_base += cl_interior * .5;
    let scale = cl_gain(.25);
    cl_export(vec4f(.5, 1., .5, .67), vec4f(.25,1.,0.,0.), 2u);
    result[0] = vec4f(base, scale);
    result[1] = vec4f(f32(atomicLoad(&cl_probes.taps[0].seen)),
        f32(cl_probes.taps[0].records[2]), bitcast<f32>(cl_probes.taps[0].records[4]),
        f32(atomicLoad(&cl_probes.taps[1].seen)));
}"#;
        let words = controls(&[[0.5, 0.5], [0.25, 0.75]], [10, 10], 72);
        let result = crate::metal_energy_tests::read_grid_with_input(
            src,
            1,
            1,
            Some((1, bytemuck::cast_slice(&words))),
        )
        .expect("GPU readback required");
        assert_eq!(result[0], [0.5, 0.25, 0.125, 0.25, 1., 2., 2.5, 0.]);
    }

    #[test]
    fn clustered_reference_gpu_follows_person_channels_and_packed_response() {
        let src = include_str!("clustered.wgsl")
            .replace("@group(1) @binding(33)", "@group(0) @binding(1)")
            + &crate::agents::people_receiver::clustered_material_keep()
            + r#"
var<private> rtg_a: vec4f;
var<private> rtg_b: vec4f;
var<private> rtg_c: vec4f;
var<private> rtg_d: vec4f;
@group(0) @binding(0) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x != 0u) { return; }
    cl_start(vec4f(4.5, 4.5, .25, 1.));
    cl_inside = true;
    cl_submitted = true;
    cl_scale = 1.;
    rtg_b = vec4f(.3, .7, .9, .45);
    _ = cl_operand(vec3f(.5, .25, .125), vec3f(4.), false, true);
    ag_receiver_keep(vec3f(.5, .125, .75));
    ag_receiver_keep(vec3f(.5));
    let n = vec4f(.5, 1., .5, 1. / 3.);
    cl_export(n, rtg_b, 3u);
    cl_export(vec4f(n.rgb, .67), rtg_b, 4u);
    cl_export(n, rtg_b, 4u);
    result[0] = vec4f(f32(atomicLoad(&cl_probes.taps[0].seen)),
        bitcast<f32>(cl_probes.taps[0].records[4]),
        bitcast<f32>(cl_probes.taps[0].records[5]),
        bitcast<f32>(cl_probes.taps[0].records[6]));
    result[1] = vec4f(unpack2x16float(cl_probes.taps[0].records[8]),
                      unpack2x16float(cl_probes.taps[0].records[9]));
}"#;
        let words = controls(&[[0.5, 0.5]], [10, 10], 72);
        let result = crate::metal_energy_tests::read_grid_with_input(
            src,
            1,
            1,
            Some((1, bytemuck::cast_slice(&words))),
        )
        .expect("GPU readback required");
        assert_eq!(result[0][..4], [1., 0.5, 0.0625, 0.1875]);
        use crate::ambient_bake::{f16_bits, f16_value};
        let packed =
            [0.3 * 0.25, 0.7 * 0.0625, 0.9 * 0.375, 0.45].map(|value| f16_value(f16_bits(value)));
        assert_eq!(result[0][4..], packed);
    }

    #[test]
    fn clustered_reference_validates_the_real_receiver_variants() {
        validate_receivers(false);
    }

    #[test]
    fn clustered_retained_validates_the_real_receiver_variants() {
        validate_receivers(true);
    }

    fn validate_receivers(restir_di: bool) {
        use crate::{agents, look, props};
        for base in [look::ShaderFeatures::NONE, look::ShaderFeatures::ALL] {
            let features = look::ShaderFeatures {
                rt_gi: true,
                rt_reflect: true,
                rt_shadows: true,
                restir_di,
                path_trace: false,
                pt_restir_di: false,
                ..base
            };
            look::with_shader_features(features, || {
                let city = look::city_shader_source();
                let objects = props::prop_receiver_source(&props::prop_draw_source_split(
                    &props::pr_types_src(),
                    true,
                ));
                let cars = agents::opaque_receiver_source(
                    &agents::physical_materials_test_source(),
                    "AgOut",
                    "ag_shade(in)",
                );
                for (class, raw) in [(1, city), (2, objects), (3, cars)] {
                    let source = instrument(raw, class);
                    let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
                    let info = wgpu::naga::valid::Validator::new(
                        wgpu::naga::valid::ValidationFlags::all(),
                        wgpu::naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap();
                    let (buffer, _) = module
                        .global_variables
                        .iter()
                        .find(|(_, v)| {
                            v.binding.is_some_and(|b| {
                                b.group == 1 && b.binding == lamp_receivers::DRAW_BINDING
                            })
                        })
                        .expect("clustered draw binding");
                    let entry = module
                        .entry_points
                        .iter()
                        .position(|e| e.name == "fs_rtg")
                        .unwrap();
                    assert!(info.get_entry_point(entry)[buffer].intersects(
                        wgpu::naga::valid::GlobalUse::WRITE | wgpu::naga::valid::GlobalUse::ATOMIC
                    ));
                }
            });
        }
    }
}
