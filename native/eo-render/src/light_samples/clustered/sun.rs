//! Opt-in evidence from opaque sun shading, joined to the exact same
//! composite winner as the clustered reference. Never re-evaluate a shadow.
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) const WORDS: usize = 20;
const _: () = assert!(super::TAP == 3 + 8 * WORDS);

fn clip_controls(args: &[String]) -> bool {
    let last = |name: &str| {
        let on = format!("--{name}");
        let off = format!("--no-{name}");
        args.iter()
            .rev()
            .find(|a| **a == on || **a == off)
            .map(|a| *a == on)
    };
    args.iter().any(|arg| arg == "--clip")
        && crate::scene_light::in_args(args)
        && last("light-samples") == Some(true)
        && last("virtual-shadow-maps").is_some()
        && ["restir-di", "rt-shadows", "dynamic-res", "sun-clipmap"]
            .iter()
            .all(|key| last(key) == Some(false))
        && last("vsm-compact-receivers") != Some(true)
}

pub(crate) fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("EO_VSM_RECEIVER_EVIDENCE").as_deref() == Ok("1")
            && !super::lamp_receivers::requested()
            && !super::receiver_counts::contact::requested()
            && clip_controls(crate::rt_gi::process_args())
    })
}

pub(super) fn instrument(mut source: String, class: u32) -> String {
    // Only the common inline sun operand belongs to this proof. Agent
    // pre-shading and the compact and page-first variants are separate routes.
    const CALL: &str = "sun_vis = lk_shadow(world, ng);";
    const PAGES: &str = "if (!probe && c == 0 && look.lx[59].x > 0.) {";
    const REJECT: &str = "if ((bitcast<u32>(layout_v.y) & (1u << slot)) != 0u) { return -1.; }";
    const FADE: &str = "let fade = lk_smooth(split.w, split.z, vd);";
    if !matches!(class, 1 | 2)
        || !source.contains("out.b = rtg_b;")
        || !source.contains("fn fs_rtg(")
        || !source.contains(CALL)
    {
        return source;
    }
    let pages = source.contains("fn lk_virtual_page(");
    if pages && (!source.contains(PAGES) || !source.contains(REJECT)) {
        return source;
    }
    let start = source.find("fn lk_shadow_ex(").expect("sun receiver");
    let fade = start
        + source[start..]
            .find(FADE)
            .expect("sun visibility before far blend");
    source.insert_str(fade, if pages {
        "if (vsm_tap_inside) { vsm_tap_mixed = vis; }\n    "
    } else {
        "if (vsm_tap_inside && !probe && c == 0 && vd >= 0.) { vsm_tap_mode = 1u; vsm_tap_cascade = vis; vsm_tap_mixed = vis; }\n    "
    });
    if pages {
        source = source.replacen(
            PAGES,
            &format!(
                "{PAGES}
        if (vsm_tap_inside && vd >= 0.) {{
            vsm_tap_mode = 2u;
            vsm_tap_cascade = vis;
            vsm_tap_mask = bitcast<u32>(look.lx[59].y);
        }}"
            ),
            1,
        );
        source = source.replacen(
            REJECT,
            r#"if (vsm_tap_inside) { vsm_tap_addresses |= address << (4u * level); }
    if ((bitcast<u32>(layout_v.y) & (1u << slot)) != 0u) {
        if (vsm_tap_inside) { vsm_tap_rejected |= 1u << slot; }
        return -1.;
    }"#,
            1,
        );
    }
    source = source.replacen(
        CALL,
        r#"vsm_tap_inside = cl_index != 0u;
            if (vsm_tap_inside) { vsm_tap_calls++; vsm_tap_world = world; vsm_tap_ng = ng; }
            sun_vis = lk_shadow(world, ng);
            if (vsm_tap_inside) { vsm_tap_returned = sun_vis; vsm_tap_inside = false; }"#,
        1,
    );
    source = source.replacen(
        "    rtg_init();",
        "    rtg_init();\n    cl_start(in.clip);",
        1,
    );
    let pack = source.find("fn rtg_pack(").expect("G-buffer export");
    let at = pack
        + source[pack..]
            .find("    return out;")
            .expect("G-buffer return");
    source.insert_str(at, &format!("    vsm_tap_export(out.n, out.b, {class}u);\n"));
    source.push('\n');
    source.push_str(
        include_str!("../clustered.wgsl")
            .split_once("fn cl_operand(")
            .unwrap()
            .0,
    );
    source.push_str(include_str!("sun.wgsl"));
    source
}

pub(super) fn decode(out: &mut Value, row: &[u32], winner: &[u32]) -> Result<&'static str> {
    let response = [4, 5, 6, 7].map(|k| f32::from_bits(winner[k]));
    ensure!(
        response.iter().all(|v| v.is_finite()),
        "invalid sun material response"
    );
    out["response"] = json!(response);
    let depth = f32::from_bits(row[0]);
    ensure!(
        matches!(row[1], 1 | 2)
            && depth.is_finite()
            && (0.0..=1.0).contains(&depth)
            && row[7] < 1 << 30,
        "invalid sun receiver"
    );
    out["class"] = if row[1] == 1 { "opaque" } else { "props" }.into();
    out["depth"] = depth.into();
    out["normal_rgb10"] = row[7].into();
    match row[3] {
        0 => return Ok("no_inline_sun"),
        1 => (),
        _ => return Ok("multiple_sun_calls"),
    }
    if row[18] == 0 {
        return Ok("no_c0_visibility");
    }
    let world = [4, 5, 6].map(|i| f32::from_bits(row[i]));
    let normal = [10, 11, 12].map(|i| f32::from_bits(row[i]));
    let [cascade, mixed, visibility, strength] = [15, 16, 17, 19].map(|i| f32::from_bits(row[i]));
    ensure!(
        world.iter().chain(&normal).all(|v| v.is_finite())
            && normal.iter().map(|v| v * v).sum::<f32>() > 0.
            && strength > 0.
            && [cascade, mixed, visibility, strength]
                .iter()
                .all(|v| (-1e-5..=1.00001).contains(v)),
        "invalid sun visibility"
    );
    let addresses = row[2];
    let mask = row[13];
    let rejected = row[14];
    let slots = [addresses & 15, addresses >> 4].map(|x| x.checked_sub(1));
    ensure!(
        slots.iter().flatten().all(|s| *s < 8)
            && (slots[0].is_none() || slots[0] != slots[1])
            && mask < 256,
        "invalid biased sun slots"
    );
    let visited = slots
        .iter()
        .flatten()
        .fold(0u32, |bits, slot| bits | (1 << slot));
    ensure!(
        rejected == visited & mask
            && matches!(row[18], 1 | 2)
            && (row[18] == 2 || (visited == 0 && mask == 0)),
        "inconsistent sun rejection"
    );
    out["world_m"] = json!(world);
    out["geometric_normal"] = json!(normal);
    out["fine_slot"] = json!(slots[0]);
    out["coarse_slot"] = json!(slots[1]);
    out["overflow_mask"] = mask.into();
    out["rejected_mask"] = rejected.into();
    out["cascade_visibility"] = cascade.into();
    out["mixed_visibility"] = mixed.into();
    out["visibility"] = visibility.into();
    out["sun_strength"] = strength.into();
    Ok(match (row[18], visited, rejected) {
        (1, _, _) => "ordinary_cascade",
        (_, 0, _) => "no_page_address",
        (_, _, 0) => "page_address",
        (_, a, b) if a == b => "overflow_cascade",
        _ => "partial_overflow",
    })
}

#[cfg(test)]
mod tests {
    use super::super::{BYTES, READBACK, controls, decode_as, receiver_counts};
    use super::*;

    #[test]
    fn sun_receiver_clip_needs_the_explicit_sampling_and_raster_controls() {
        let mut args = [
            "--clip",
            "--virtual-shadow-maps",
            "--light-samples",
            "--scene-light-capture",
            "--no-dynamic-res",
            "--no-sun-clipmap",
            "--no-restir-di",
            "--no-rt-shadows",
        ]
        .map(String::from)
        .to_vec();
        assert!(clip_controls(&args));
        args.push("--no-virtual-shadow-maps".into());
        assert!(clip_controls(&args));
        for blocked in [
            "--no-light-samples",
            "--no-scene-light-capture",
            "--dynamic-res",
            "--restir-di",
            "--sun-clipmap",
            "--rt-shadows",
            "--vsm-compact-receivers",
        ] {
            args.push(blocked.into());
            assert!(!clip_controls(&args));
            args.pop();
        }
        args[0] = "--play".into();
        assert!(!clip_controls(&args));
    }

    #[test]
    fn sun_receiver_assembled_city_and_prop_variants_write_the_existing_candidate_binding() {
        use crate::{look, props};
        for virtual_shadow_maps in [false, true] {
            let features = look::ShaderFeatures {
                rt_gi: true,
                rt_reflect: true,
                rt_shadows: false,
                restir_di: false,
                virtual_shadow_maps,
                vsm_compact_receivers: false,
                path_trace: false,
                pt_restir_di: false,
                ..look::ShaderFeatures::NONE
            };
            look::with_shader_features(features, || {
                let city = look::city_shader_source();
                let objects = props::prop_receiver_source(&props::prop_draw_source_split(
                    &props::pr_types_src(),
                    true,
                ));
                for (class, raw) in [(1, city), (2, objects)] {
                    let source = instrument(raw, class);
                    let module = wgpu::naga::front::wgsl::parse_str(&source)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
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
                                b.group == 1
                                    && b.binding
                                        == crate::light_samples::lamp_receivers::DRAW_BINDING
                            })
                        })
                        .expect("sun sample binding");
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

    fn packet() -> Vec<u32> {
        let mut data = controls(&[[0.5, 0.5]], [10, 10], 42);
        data.resize(READBACK as usize / 4, 0);
        let (draw, saved) = data.split_at_mut(BYTES as usize / 4);
        draw[5] = 2;
        let candidate = [
            0.3f32.to_bits(),
            1,
            0x14,
            1,
            1f32.to_bits(),
            2f32.to_bits(),
            3f32.to_bits(),
            72,
            0x3c00,
            0,
            0,
            1f32.to_bits(),
            0,
            255,
            9,
            0.25f32.to_bits(),
            0.25f32.to_bits(),
            0.25f32.to_bits(),
            2,
            1f32.to_bits(),
        ];
        draw[6..6 + WORDS].copy_from_slice(&candidate);
        draw[6 + WORDS..6 + 2 * WORDS].copy_from_slice(&candidate);
        draw[6] = 0.2f32.to_bits(); // hidden fragment visits a different page
        draw[8] = 0x54;
        saved[..3].copy_from_slice(&[1, 42, 0]);
        let winner = &mut saved[receiver_counts::SAMPLES..][..11];
        winner[..4].copy_from_slice(&[2, 44, candidate[0], 72]);
        winner[4] = 1f32.to_bits();
        winner[8] = 0x3c00;
        data
    }

    fn read(data: &[u32]) -> Result<Value> {
        Ok(decode_as(
            bytemuck::cast_slice(data),
            42,
            &[[0.5, 0.5]],
            [10, 10],
            true,
        )?["samples"][0]
            .take())
    }

    #[test]
    fn sun_receiver_only_the_composite_winner_can_identify_overflow_fallback() {
        let mut data = packet();
        let v = read(&data).unwrap();
        assert_eq!(v["state"], "overflow_cascade");
        assert_eq!(v["fine_slot"], 3);
        assert_eq!(v["coarse_slot"], 0);
        assert_eq!(v["visibility"], 0.25);
        assert_eq!(v["response"], json!([1.0, 0.0, 0.0, 0.0]));
        let start = 6 + WORDS;
        data[start + 13] = 8;
        data[start + 14] = 8;
        assert_eq!(read(&data).unwrap()["state"], "partial_overflow");
        data[start + 2] = 0;
        data[start + 14] = 0;
        assert_eq!(read(&data).unwrap()["state"], "no_page_address");
        data[start + 18] = 1;
        assert!(
            read(&data).is_err(),
            "ordinary draw cannot report a virtual mask"
        );
        data[start + 13] = 0;
        assert_eq!(read(&data).unwrap()["state"], "ordinary_cascade");
        data[start + 3] = 0;
        assert_eq!(read(&data).unwrap()["state"], "no_inline_sun");
    }

    #[test]
    fn sun_receiver_rejects_invalid_masks_and_withholds_ambiguous_or_stale_evidence() {
        for (offset, value) in [(2, 0x44), (2, 0x94), (14, 1), (17, f32::NAN.to_bits())] {
            let mut data = packet();
            data[6 + WORDS + offset] = value;
            assert!(read(&data).is_err());
        }
        let mut data = packet();
        data[6] = data[6 + WORDS];
        assert_eq!(read(&data).unwrap()["state"], "ambiguous_fragment");
        data[5] = 9;
        assert_eq!(read(&data).unwrap()["state"], "candidate_overflow");
        data[1] += 1;
        assert!(read(&data).is_err());
    }
}
