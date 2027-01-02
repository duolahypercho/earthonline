//! Fixed-shot direct light and diagnostic clip GI use the same receiver slots
//! on separate draws. No target, pass or readback in ordinary play.
pub(crate) mod contact;
#[cfg(test)]
mod edge;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::sync::Mutex;
use wgpu::{Buffer, BufferUsages as U};

pub(super) const BINDING: u32 = 21;
const SUMS: usize = 4 + 4 * 10 + 2;
const SCALE: f64 = (1u32 << 24) as f64;
const INPUT: usize = SUMS + 4 * 2;
pub(crate) const SAMPLES: usize = INPUT + 65;
pub(crate) const SURFACES: usize = SAMPLES + 32 * 11;
const EDGES: usize = SURFACES + 32 * 6;
pub(crate) const BYTES: u64 = (EDGES + 4 * 6) as u64 * 4;

// K carries traced direct sun. These secondary receivers shade the sun
// forward, leaving K zero. The only shading read clamps K.a to [0,1] and
// reads K.rgb unchanged. Never tag person data, glass or any nonempty K.
pub(super) fn tag_receiver(mut source: String, props: bool) -> String {
    let anchor = "out.k = rtg_k;";
    let tag = if props { -1 } else { -2 };
    assert_eq!(source.matches(anchor).count(), 1);
    source = source.replacen(
        anchor,
        &format!(
            "{anchor}
    if (out.n.a == 0.67 && all(out.k == vec4f(0.))) {{ out.k.a = {tag}.0; }}"
        ),
        1,
    );
    source
}

pub(super) fn instrument(source: String) -> String {
    let mut shader = source.replace("// di:proof ", "");
    shader.push('\n');
    shader.push_str(crate::wgsl!("receiver_counts.wgsl"));
    shader
}

pub(super) struct Capture {
    frame: u64,
    dst: Buffer,
    coords: Vec<u32>,
    clustered: Option<Buffer>,
}

pub(crate) struct Counts {
    pub(super) buffer: Buffer,
    target: Mutex<Option<Capture>>,
}

impl Counts {
    pub(super) fn new(device: &wgpu::Device) -> Option<Self> {
        let limits = device.limits();
        if limits.max_bindings_per_bind_group <= BINDING
            || limits.max_storage_buffers_per_shader_stage < 8
            || u64::from(limits.max_storage_buffer_binding_size) < BYTES
        {
            return None;
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot-di-receiver-counts"),
            size: BYTES,
            usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Self {
            buffer,
            target: Mutex::new(None),
        })
    }

    pub(crate) fn arm(&self, frame: u64, dst: &Buffer, uv: &[[f32; 2]]) {
        self.arm_with_clustered(frame, dst, uv, None);
    }

    pub(crate) fn arm_with_clustered(
        &self, frame: u64, dst: &Buffer, uv: &[[f32; 2]], clustered: Option<Buffer>,
    ) {
        assert!(uv.len() <= 32);
        let mut coords = vec![uv.len() as u32];
        coords.extend(uv.iter().flatten().map(|v| v.to_bits()));
        *self.target.lock().unwrap() = Some(Capture { frame, dst: dst.clone(), coords, clustered });
    }

    pub(crate) fn cancel(&self) {
        self.target.lock().unwrap().take();
    }

    // Before display, recorded_frame() names the previous image. The
    // recorder independently verifies the completed frame and DI dispatch.
    pub(super) fn begin(&self, queue: &wgpu::Queue, tagged: bool) -> Option<Capture> {
        let mut target = self.target.lock().unwrap();
        let frame = target.as_ref()?.frame;
        if crate::scene_light::recorded_frame()?.checked_add(1)? != frame {
            return None;
        }
        let mode = if contact::requested() { contact::MODE } else if tagged { 2u32 } else { 1 };
        let header = [mode, frame as u32, (frame >> 32) as u32];
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&header));
        let capture = target.take()?;
        queue.write_buffer(&self.buffer, INPUT as u64 * 4, bytemuck::cast_slice(&capture.coords));
        Some(capture)
    }

    pub(super) fn finish(&self, enc: &mut wgpu::CommandEncoder, capture: &Capture) {
        let dst = &capture.dst;
        let offset = dst.size() - BYTES;
        if let Some(source) = &capture.clustered {
            enc.copy_buffer_to_buffer(source, 0, dst, offset - source.size(), source.size());
            enc.clear_buffer(source, 0, None);
        }
        enc.copy_buffer_to_buffer(&self.buffer, 0, dst, offset, BYTES);
        enc.clear_buffer(&self.buffer, 0, None);
    }
}

fn probe_pixel(words: &[u32], i: usize, size: [u32; 2]) -> [u32; 2] {
    [0, 1].map(|j| {
        let uv = f32::from_bits(words[INPUT + 1 + 2*i + j]);
        2 * (((uv * size[j] as f32).round() as u32 / 2).min((size[j] / 2).saturating_sub(1)))
    })
}

fn probe_values(words: &[u32], size: [u32; 2]) -> Result<Vec<Value>> {
    let count = words[INPUT] as usize;
    ensure!(count <= 32, "DI composite probe count");
    let mut probes = Vec::with_capacity(count);
    for i in 0..count {
        let xy = probe_pixel(words, i, size);
        let row = &words[SAMPLES + 11*i..][..11];
        if row[0] == 0 {
            probes.push(json!({"full_xy":xy, "state":"no_composite_sample"}));
            continue;
        }
        if row[0] == 41 {
            let surface = &words[SURFACES + 6*i..][..6];
            let depth = f32::from_bits(surface[0]);
            ensure!(words[3] != 0 && row[1] == xy[1] * size[0] + xy[0]
                && (0.0..=1.0).contains(&depth) && surface[1] < 1 << 30
                && row[2..].iter().chain(&surface[2..]).all(|&v| v == 0),
                "invalid DI glass exclusion");
            probes.push(json!({"full_xy":xy,"state":"glass_excluded",
                "depth":depth,"normal_rgb10":surface[1]}));
            continue;
        }
        let class = (row[0] - 1) as usize / 10;
        let bucket = (row[0] - 1) as usize % 10;
        ensure!(class < 4 && bucket <= 4 && row[1] == xy[1] * size[0] + xy[0], "DI composite tap mismatch");
        let signal = |at: usize| [0,1,2].map(|j| f32::from_bits(row[at + j]));
        let (rgb, incoming, gain) = (signal(2), signal(5), signal(8));
        ensure!(rgb.iter().chain(&incoming).chain(&gain).all(|v| v.is_finite()), "nonfinite DI composite sample");
        let state = ["zero_response", "rejected", "rejected_with_positive_tap", "accepted_dark", "accepted_lit"][bucket];
        let owner = match (words[0], class) {
            (1, 0) => "unclassified_opaque",
            (1, 1 | 2) => anyhow::bail!("DI composite sample tag without K"),
            _ => ["opaque","props","vehicles","people"][class],
        };
        let surface = &words[SURFACES + 6*i..][..6];
        let depth = f32::from_bits(surface[0]);
        let response = [2,3,4,5].map(|k| f32::from_bits(surface[k]));
        ensure!((0.0..=1.0).contains(&depth) && surface[1] < 1<<30
            && response.iter().all(|v| v.is_finite()), "invalid DI receiver surface");
        probes.push(json!({"full_xy":xy, "state":state,
            "class":owner, "depth":depth, "normal_rgb10":surface[1], "response":response,
            "contribution_rgb":rgb, "upsampled_rgb":incoming, "response_gain":gain}));
    }
    Ok(probes)
}

pub(crate) fn report(
    data: &[u8],
    frame: u64,
    size: [u32; 2],
    routes: &Value,
    eligible: u64,
) -> Result<Value> {
    let words = bytemuck::pod_collect_to_vec::<_, u32>(data);
    ensure!(data.len() as u64 == BYTES, "DI receiver size");
    if words[0] == 0 {
        return Ok(json!({"state":"unavailable", "reason":"no_saved_composite"}));
    }
    ensure!(
        matches!(words[0], 1 | 2) && words[1] == frame as u32 && words[2] == (frame >> 32) as u32,
        "DI receiver frame"
    );
    ensure!(
        routes["active"] == true && size[0] != 0 && size[1] != 0,
        "DI receiver route"
    );
    let tagged = words[0] == 2;
    let pixels = u64::from(size[0]) * u64::from(size[1]);
    let mut classified = u64::from(words[3]);
    let half = size.map(|n| (n / 2).max(1));
    let mut recovered = 0u64;
    let mut classes = json!({});
    let cd_per_unit = crate::scene_light::SceneLight::cd_per_unit();
    ensure!(words[45] == 0, "nonfinite or overflowing DI light sum, mask {}", words[45]);
    let mut total = 0.;
    for (index, (name, r)) in ["opaque", "props", "vehicles", "people"]
        .into_iter()
        .zip(words[4..44].chunks_exact(10))
        .enumerate()
    {
        let at = SUMS + 2 * index;
        let fixed = (u64::from(words[at + 1]) << 32) | u64::from(words[at]);
        ensure!(r[4] != 0 || fixed == 0, "DI sum without positive pixels for {name}");
        let sum = fixed as f64 / SCALE;
        total += sum;
        let observed = r[..5].iter().copied().map(u64::from).sum::<u64>();
        classified += observed;
        let edge = &words[EDGES + 6 * index..][..6];
        ensure!(
            edge[1] <= edge[0] && u64::from(edge[0]) <= u64::from(r[1]) + u64::from(r[2]),
            "DI edge recovery outside rejected footprint for {name}"
        );
        recovered += u64::from(edge[0]);
        let edge_sample = if edge[1] > 0 {
            let pixel = [edge[2] % size[0], edge[2] / size[0]];
            let rgb = [edge[3], edge[4], edge[5]].map(f32::from_bits);
            ensure!(
                eligible != 0
                    && u64::from(edge[2]) < pixels
                    && pixel.iter().zip(half).any(|(&p, h)| p % 2 != 0 || p / 2 >= h)
                    && rgb.iter().all(|v| v.is_finite() && *v >= 0.)
                    && rgb.iter().any(|v| *v > 0.),
                "DI edge recovery sample for {name}"
            );
            json!({"pixel":pixel, "linear_rgb":rgb})
        } else {
            ensure!(edge[2..].iter().all(|&v| v == 0), "stale DI edge sample for {name}");
            Value::Null
        };
        let route = &routes[name];
        if !tagged && matches!(name, "props" | "vehicles") {
            ensure!(observed == 0, "DI tag without K");
            classes[name] =
                json!({"state":"unavailable","reason":"no_class_channel","route":route});
            continue;
        }
        let routed = route["owner"] == "megalights";
        ensure!(
            routed || observed == 0,
            "DI pixels outside submitted receiver {name}"
        );
        let accepted = u64::from(r[3]) + u64::from(r[4]);
        ensure!(u64::from(r[9]) <= accepted, "DI fallback count");
        let sample = if r[4] > 0 {
            let rgb = [r[6], r[7], r[8]].map(f32::from_bits);
            ensure!(
                eligible != 0
                    && u64::from(r[5]) < pixels
                    && rgb.iter().all(|v| v.is_finite() && *v >= 0.)
                    && rgb.iter().any(|v| *v > 0.),
                "DI positive sample"
            );
            json!({"pixel":[r[5] % size[0], r[5] / size[0]], "linear_rgb":rgb})
        } else {
            Value::Null
        };
        let state = if !routed && name == "vehicles" && routes["vehicle_slots"] == 0 {
            "no_vehicle_slots"
        } else if !routed {
            "no_receiver_list"
        } else if observed == 0 {
            "no_pixels"
        } else if observed == u64::from(r[0]) {
            "no_diffuse_response"
        } else if eligible == 0 {
            "no_eligible_lights"
        } else if r[4] > 0 {
            "positive"
        } else if r[3] > 0 {
            "accepted_dark"
        } else if r[2] > 0 {
            "rejected_taps"
        } else {
            "dark_footprint"
        };
        let key = if !tagged && name == "opaque" {
            "unclassified_opaque"
        } else {
            name
        };
        classes[key] = json!({
            "state":state, "pixels":observed, "no_response":r[0], "dark_footprint":r[1],
            "rejected_taps":r[2], "accepted_dark":r[3], "positive":r[4], "nearest_accepted":r[9],
            "sample":sample,
            "edge_recovered":edge[0], "edge_recovered_lit":edge[1], "edge_recovered_sample":edge_sample,
            "linear_y_sum":sum,
            "frame_mean_y_cd_m2":sum * cd_per_unit / pixels as f64,
            "positive_mean_y_cd_m2":(r[4] > 0).then(|| sum * cd_per_unit / f64::from(r[4])),
        });
    }
    ensure!(
        recovered <= pixels - u64::from(half[0]) * u64::from(half[1]),
        "DI edge recoveries exceed the non-anchor pixel count"
    );
    ensure!(
        classified + u64::from(words[44]) == pixels,
        "DI composite pixel count"
    );
    Ok(json!({
        "state":"measured", "scene_frame":frame, "size":size, "eligible_lights":eligible,
        "vehicle_slots":routes["vehicle_slots"], "tagged":tagged, "classes":classes,
        "glass_excluded":words[3], "no_primary":words[44],
        "samples":probe_values(&words, size)?,
        "frame_mean_y_cd_m2":total * cd_per_unit / pixels as f64,
        "cd_per_unit":cd_per_unit, "linear_y_step":1. / SCALE,
        "scope":"Filtered DI diffuse before blending. Nearest is a subset of accepted pixels. Fresh edge recoveries are a subset of rejected footprints, excluded from filtered light sums. Frame mean uses all pixels at the scene PFM scale, including the night lamp multiplier. Glass is excluded. Does not establish per-light visibility, motion, hair, fog or reflection energy."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receiver_counts_match_the_source_cell_and_reject_a_stale_addend() {
        let mut words = [0u32; BYTES as usize / 4];
        words[0] = 2;
        words[INPUT..INPUT + 5].copy_from_slice(&[2, 0.25f32.to_bits(), 0.75f32.to_bits(), 0, 0]);
        words[SAMPLES..SAMPLES + 2].copy_from_slice(&[25, 810 * 1920 + 480]);
        for (i, value) in [1f32, 1., 3., 4., 2., 3., 0.25, 0.5, 1.].iter().enumerate() {
            words[SAMPLES + i + 2] = value.to_bits();
        }
        words[SURFACES..][..6].copy_from_slice(&[0.5f32.to_bits(),77,1f32.to_bits(),0,0,0]);
        let read = |data: &[u32]| probe_values(data, [1920,1080]);
        let samples = read(&words).unwrap();
        assert_eq!(samples[0]["full_xy"], json!([480,810]));
        assert_eq!(samples[0]["class"], "vehicles");
        assert_eq!(samples[0]["depth"], 0.5);
        assert_eq!(samples[0]["normal_rgb10"], 77);
        assert_eq!(samples[0]["response"], json!([1.,0.,0.,0.]));
        assert_eq!(samples[0]["state"], "accepted_lit");
        assert_eq!(samples[0]["contribution_rgb"], json!([1.,1.,3.]));
        assert_eq!(samples[1]["state"], "no_composite_sample");
        let mut glass = words;
        glass[3] = 1;
        glass[SAMPLES + 11] = 41;
        glass[SURFACES+6..SURFACES+8].copy_from_slice(&[0.25f32.to_bits(), 108]);
        assert_eq!(read(&glass).unwrap()[1], json!({"full_xy":[0,0], "state":"glass_excluded",
            "depth":0.25,"normal_rgb10":108}));
        for (index, value) in [(3,0), (SAMPLES+12,1), (SAMPLES+13,1), (SURFACES+6,f32::NAN.to_bits()),
                               (SURFACES+7,1<<30), (SURFACES+8,1)] {
            let mut bad = glass;
            bad[index] = value;
            assert!(read(&bad).is_err(), "wrong exclusion accepted at {index}");
        }
        let mut untagged = words;
        untagged[0] = 1;
        assert!(read(&untagged).is_err());
        untagged[SAMPLES] = 5;
        assert_eq!(read(&untagged).unwrap()[0]["class"], "unclassified_opaque");
        for (i, bad) in [(INPUT,33), (SAMPLES,9), (SAMPLES+1,0), (SAMPLES+3,f32::NAN.to_bits()), (SURFACES, f32::NAN.to_bits())] {
            let mut stale = words;
            stale[i] = bad;
            assert!(read(&stale).is_err());
        }
    }

    #[test]
    fn receiver_counts_keep_unknowns_and_empty_support_distinct() {
        let mut routes = json!({"active":true,"vehicle_slots":0});
        for k in ["opaque", "props", "people"] {
            routes[k] = json!({"owner":"megalights"});
        }
        routes["vehicles"] = json!({"owner":"raster"});
        let mut words = [0u32; BYTES as usize / 4];
        let inspect = |w: &[u32], n| report(bytemuck::cast_slice(w), 72, [8, 8], &routes, n);
        assert_eq!(inspect(&words, 1).unwrap()["state"], "unavailable");
        words[..5].copy_from_slice(&[1, 72, 0, 2, 4]);
        words[5] = 3;
        assert!(inspect(&words, 0).is_err(), "missing fragments");
        words[44] = 55;
        let v = inspect(&words, 0).unwrap();
        assert_eq!(
            v["classes"]["unclassified_opaque"]["state"],
            "no_eligible_lights"
        );
        assert_eq!(v["classes"]["props"]["reason"], "no_class_channel");
        assert_eq!(v["no_primary"], 55);
        words[0] = 2;
        let v = inspect(&words, 2).unwrap();
        assert_eq!(v["classes"]["opaque"]["state"], "dark_footprint");
        assert_eq!(v["classes"]["props"]["state"], "no_pixels");
        assert_eq!(v["classes"]["vehicles"]["state"], "no_vehicle_slots");
        words[24] = 1;
        assert!(
            inspect(&words, 2).is_err(),
            "vehicle without an uploaded slot"
        );
        words[24] = 0;
        words[44] -= 1;
        words[8..12].copy_from_slice(&[1, 18, 0, 0.5f32.to_bits()]);
        words[SUMS] = (0.5 * 0.7152 * SCALE).round() as u32;
        assert!(inspect(&words, 0).is_err(), "energy without a source");
        let v = inspect(&words, 1).unwrap();
        assert_eq!(v["classes"]["opaque"]["sample"]["pixel"], json!([2, 2]));
        let measured = &v["classes"]["opaque"];
        let y = measured["linear_y_sum"].as_f64().unwrap();
        assert!((y - 0.5 * 0.7152).abs() <= 0.5 / SCALE);
        assert_eq!(v["frame_mean_y_cd_m2"], measured["frame_mean_y_cd_m2"]);
        let per_lit = measured["positive_mean_y_cd_m2"].as_f64().unwrap();
        assert_eq!(per_lit, 64. * v["frame_mean_y_cd_m2"].as_f64().unwrap());
        assert!(v["classes"]["props"]["positive_mean_y_cd_m2"].is_null());
        words[SUMS+1] = 3;
        let high = inspect(&words, 1).unwrap();
        assert_eq!(high["classes"]["opaque"]["linear_y_sum"], y + 3. * 256.);
        words[SUMS+1] = 0;
        words[45] = 1;
        assert!(inspect(&words, 1).is_err(), "overflow or non-finite contribution");
        words[45] = 0;
        words[SUMS+2] = 1;
        assert!(inspect(&words, 1).is_err(), "sum on an empty receiver");
        words[SUMS+2] = 0;
        words[1] = 71;
        assert!(inspect(&words, 1).is_err(), "stale composite");
    }

    #[test]
    fn receiver_counts_validate_the_real_fragment_variants() {
        use crate::look::{ShaderFeatures, with_shader_features};
        for rt_shadows in [false, true] {
            for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
                let f = ShaderFeatures {
                    rt_shadows,
                    restir_di: true,
                    pt_restir_di: false,
                    path_trace: false,
                    ..base
                };
                let shader = with_shader_features(f, crate::rt_composite::shader_source);
                crate::cache_visibility_test::validate(&instrument(shader));
                let reference = with_shader_features(ShaderFeatures { rt_gi:true, restir_di:false, ..f },
                    crate::rt_composite::shader_source);
                crate::cache_visibility_test::validate(
                    &crate::light_samples::clustered::composite(instrument(reference)));
            }
        }
    }

    // The ordinary and instrumented variants run the actual K packing,
    // solar visibility clamp and DI acceptance/addition on identical inputs.
    // A single invocation can inspect all its counters without a GPU race.
    fn run(mark: bool) -> Vec<[f32; 8]> {
        let src = crate::wgsl!("../rt_composite.wgsl");
        let begin = src.find("fn rc_multi_bounce(").unwrap();
        let end = src[begin..].find("// sf:INTERIOR_PBR+").unwrap() + begin;
        let sample = &src[begin..end];
        // Take the entire fragment block, including the excluded glass count.
        let section = src[..src.find("var sample_di =").unwrap()]
            .rfind("// sf:RESTIR_DI+")
            .unwrap();
        let di = &src[section..];
        let di = &di[..di.find("// sf:end").unwrap()];
        // Exercise the real standalone DI receiver export. A packed person's
        // diffuse response is tripled before the Rgba8Unorm attachment store.
        use crate::look::{ShaderFeatures, with_shader_features};
        let features = ShaderFeatures {
            restir_di: true,
            physical_materials: true,
            ..ShaderFeatures::NONE
        };
        let receiver = with_shader_features(features, || {
            crate::rt_composite::receiver_wgsl("AgOut", "ag_shade(in)")
        });
        let compact_b = receiver.lines()
            .find(|line| line.trim_start().starts_with("out.b ="))
            .unwrap();
        let solar = |name: &str| src.lines().find(|l| l.contains(name)).unwrap();
        let pack = |props| {
            let raw = String::from("out.k = rtg_k;");
            if mark { tag_receiver(raw, props) } else { raw }
        };
        let mut kernel = format!(
            r#"
{sample}
struct View {{ restir: vec4f, size: vec4f }}
struct Out {{ n: vec4f, k: vec4f, b: vec4f }}
var<private> rc_view: View;
var<private> captured_k: vec2u;
fn read_key() -> vec4f {{
    return vec4f(unpack2x16float(captured_k.x), unpack2x16float(captured_k.y));
}}
var<private> test: u32;
const RC_GLASS_ALPHA = 0.85;
fn response(p: vec2i, level: i32) -> vec4f {{
    if (test >= 10u) {{
        var out: Out;
        let rtg_b = vec4f(bitcast<f32>(rc_counts.probes[56]), bitcast<f32>(rc_counts.probes[57]),
                         bitcast<f32>(rc_counts.probes[58]), bitcast<f32>(rc_counts.probes[59]));
        {compact_b}
        return unpack4x8unorm(pack4x8unorm(out.b));
    }}
    return vec4f(select(vec3f(0.5), vec3f(0.), test == 7u), 1.);
}}
fn rc_upsample_restir(p: vec2i, vd: f32, n_full: vec3f) -> RcSample {{
    // di:proof rc_positive_tap = test != 5u;
    // di:proof rc_nearest_di = test == 2u;
    let incident = vec4f(bitcast<f32>(rc_counts.probes[62]), bitcast<f32>(rc_counts.probes[63]),
                        bitcast<f32>(rc_counts.probes[64]), 1.);
    return rc_value(select(incident, vec4f(0.), test == 8u),
                    select(1., 0., test == 5u || test == 6u || test == 12u));
}}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    if (id.x != 0u) {{ return; }}
    rc_view = View(vec4f(1.,1.,0.,0.), vec4f(7.,1.,14.,1.));
    for (var i=0u; i<14u; i++) {{
        if (i == 11u || i == 13u) {{ continue; }}
        test = i;
        rc_view.restir.x = bitcast<f32>(rc_counts.probes[select(60u, 61u, i >= 10u)]);
        // di:proof if (i == 10u) {{ rc_counts.mode = 1u; }}
        let p = vec2i(i32(i), 0);
        let gn = vec4f(.5, .5, 1., select(select(.67, 1. / 3., i == 3u || i >= 10u), 1., i == 4u));
        let rtg_k = select(vec4f(0.), vec4f(0.5, 0.25, 0.125, 0.75), i == 0u || i == 9u);
        var out: Out;
        out.n = gn;
        if (i == 1u || i == 5u) {{ {props} }} else {{ {cars} }}
        // Emulate the signed RGBA16F store and point load that both consumers share.
        captured_k = vec2u(pack2x16float(out.k.xy), pack2x16float(out.k.zw));
        let gk = read_key();
        {clamp}
        {unshaded}
        var add = sun_unshad * vis_csm;
        let debug_view = false;
        let vd = 1.;
        let d = 0.5;
        let n_up = vec3f(0., 0., 1.);
        var any_term = false;
        {di}
        results[i*2u] = vec4f(add, vis_csm);
    }}
    // Full-resolution people at 10 and 12 share one response, with one rejected tap.
    // di:proof for (var j = 0u; j < 4u; j++) {{
    // di:proof     results[19][j] = bitcast<f32>(atomicLoad(&rc_counts.surfaces[20u+j]));
    // di:proof     results[21][j] = bitcast<f32>(atomicLoad(&rc_counts.surfaces[26u+j]));
    // di:proof }}
    // di:proof for (var j = 0u; j < 3u; j++) {{
    // di:proof     results[23][j] = bitcast<f32>(atomicLoad(&rc_counts.samples[41u+j]));
    // di:proof     results[25][j] = bitcast<f32>(atomicLoad(&rc_counts.samples[52u+j]));
    // di:proof }}
    // di:proof results[23].w = f32(atomicLoad(&rc_counts.samples[33]));
    // di:proof results[25].w = f32(atomicLoad(&rc_counts.samples[44]));
    // di:proof results[1] = vec4f(f32(atomicLoad(&rc_counts.rows[4])), f32(atomicLoad(&rc_counts.rows[14])), f32(atomicLoad(&rc_counts.rows[24])), f32(atomicLoad(&rc_counts.rows[34])));
    // di:proof results[3] = vec4f(f32(atomicLoad(&rc_counts.rows[11])), f32(atomicLoad(&rc_counts.rows[22])), f32(atomicLoad(&rc_counts.rows[20])), f32(atomicLoad(&rc_counts.rows[23])));
    // di:proof results[5] = vec4f(f32(atomicLoad(&rc_counts.glass)), f32(atomicLoad(&rc_counts.rows[29])), f32(atomicLoad(&rc_counts.rows[25])), bitcast<f32>(atomicLoad(&rc_counts.rows[28])));
    // di:proof results[7] = vec4f(f32(atomicLoad(&rc_counts.light[0])), f32(atomicLoad(&rc_counts.light[2])), f32(atomicLoad(&rc_counts.light[4])), f32(atomicLoad(&rc_counts.light[6]))) / 16777216.;
    // di:proof rc_add_light(0u, vec3f(255.));
    // di:proof rc_add_light(0u, vec3f(512.));
    // di:proof results[9] = vec4f(f32(atomicLoad(&rc_counts.light[0])) / 16777216., f32(atomicLoad(&rc_counts.light[1])), f32(atomicLoad(&rc_counts.invalid_sum)), 0.);
    // di:proof atomicStore(&rc_counts.light[1], 0xffffffffu);
    // di:proof rc_add_light(0u, vec3f(512.));
    // di:proof results[9].w = f32(atomicLoad(&rc_counts.invalid_sum));
    // di:proof results[11] = vec4f(f32(atomicLoad(&rc_counts.samples[0])), f32(atomicLoad(&rc_counts.samples[1])), bitcast<f32>(atomicLoad(&rc_counts.samples[4])), bitcast<f32>(atomicLoad(&rc_counts.samples[7])));
    // di:proof results[15] = vec4f(bitcast<f32>(atomicLoad(&rc_counts.surfaces[0])), f32(atomicLoad(&rc_counts.surfaces[1]) >> 20u), bitcast<f32>(atomicLoad(&rc_counts.surfaces[2])), bitcast<f32>(atomicLoad(&rc_counts.surfaces[5])));
    // di:proof results[13] = vec4f(bitcast<f32>(atomicLoad(&rc_counts.samples[10])), f32(atomicLoad(&rc_counts.samples[11])), f32(atomicLoad(&rc_counts.samples[12])), f32(atomicLoad(&rc_counts.samples[22])));
    // di:proof results[17] = vec4f(f32(atomicLoad(&rc_counts.samples[23])), bitcast<f32>(atomicLoad(&rc_counts.surfaces[12])), f32(atomicLoad(&rc_counts.surfaces[13]) >> 20u), f32(atomicLoad(&rc_counts.samples[24])));
}}
"#,
            props = pack(true),
            cars = pack(false),
            clamp = solar("let vis_csm = clamp(gk.a"),
            unshaded = solar("let sun_unshad = max(gk.rgb")
        );
        if mark {
            kernel = instrument(kernel);
        } else {
            // Both arms use the production buffer layout. The fixture's material,
            // view mode and lighting are inputs to both compiled kernels.
            let source = crate::wgsl!("receiver_counts.wgsl");
            let (declaration, _) = source.split_once("var<private> rc_positive_tap").unwrap();
            kernel.push_str(declaration);
        }
        let kernel = kernel
            .replace("textureLoad(rc_gb_k, p, 0)", "read_key()")
            .replace("textureLoad(rc_gb_b, ", "response(");
        let mut words = [0u32; BYTES as usize / 4];
        words[0] = 2;
        // Unused coordinate slots after the five taps hold the receiver,
        // the two runtime view modes and incident radiance, respectively.
        words[INPUT + 56..SAMPLES].copy_from_slice(
            &[0.25f32, 0.125, 0.0625, 1., 1., 2., 1., 2., 3.].map(f32::to_bits),
        );
        let pixels = [2u32, 6, 4, 10, 12];
        words[INPUT] = pixels.len() as u32;
        for (i, x) in pixels.into_iter().enumerate() {
            words[INPUT + 1 + i * 2] = (x as f32 / 14.).to_bits();
        }
        crate::metal_energy_tests::read_grid_with_input(
            kernel,
            14,
            1,
            Some((BINDING, bytemuck::cast_slice(&words))),
        )
        .expect("GPU readback required")
    }

    #[test]
    fn receiver_counts_gpu_keeps_colour_and_recovers_actual_classes() {
        use crate::rt_composite::{GSlot, gbuffer_layout_full};
        let layout = gbuffer_layout_full(true, true, true, false, false);
        assert!(layout.contains(&(GSlot::K, wgpu::TextureFormat::Rgba16Float)));
        let base = run(false);
        let marked = run(true);
        for (i, (a, b)) in base.iter().zip(&marked).enumerate() {
            assert_eq!(&a[..4], &b[..4], "RGB and solar visibility changed at {i}");
        }
        assert_eq!(
            &marked[0][4..],
            &[2., 1., 1., 2.],
            "lit opaque, props, cars and people"
        );
        assert_eq!(
            &marked[1][4..],
            &[1., 1., 1., 1.],
            "dark, rejected, no response and accepted dark"
        );
        assert_eq!(
            &marked[2][4..],
            &[1., 1., 2., 1.5],
            "excluded glass, nearest, car pixel and blue channel"
        );
        let y = 0.5 * 0.2126 + 0.7152 + 1.5 * 0.0722;
        let raw = [191., 96., 48., 255.].map(|v: f32| v / 255.);
        assert_eq!(marked[11][7], 35., "positive person");
        assert_eq!(&marked[12][4..], &[0., 0., 0., 33.], "rejected person and zero gain");
        assert_eq!(&marked[12][..3], &[0.; 3], "rejected lighting");
        for row in [9, 10] {
            for (value, expected) in marked[row][4..].iter().zip(raw) {
                assert!((*value - expected).abs() < 1e-6, "packed response {value} vs {expected}");
            }
        }
        for channel in 0..3 {
            let gain = raw[channel] / 3.;
            assert!((marked[11][4 + channel] - gain).abs() < 1e-6);
            let light = gain * (channel + 1) as f32;
            assert!((marked[10][channel] - light).abs() < 1e-6, "compact person lighting");
        }
        let person_y = (raw[0] * 0.2126 + 2. * raw[1] * 0.7152 + 3. * raw[2] * 0.0722) / 3.;
        for (actual, expected) in marked[3][4..].iter().zip([2.*y, y, y, y + person_y]) {
            assert!((*actual - expected).abs() < 1e-6, "class Y {actual} vs {expected}");
        }
        assert!((marked[4][4] - (2.*y - 1.)).abs() < 0.0001);
        assert_eq!(&marked[4][5..], &[3., 0., 1.], "carry and overflow flag");
        assert_eq!(&marked[5][4..], &[25., 2., 1.5, 3.], "vehicle addend and upsampled blue");
        assert_eq!(&marked[6][4..], &[0.5, 23., 6., 41.], "vehicle response, rejected tap and glass exclusion");
        assert_eq!(&marked[8][4..], &[4., 0.5, 1023., 0.], "glass pixel, depth, normal Z and absent addend");
        assert_eq!(&marked[7][4..], &[0.5, 1023., 0.5, 1.], "depth, normal Z and response of that vehicle");
    }
}
