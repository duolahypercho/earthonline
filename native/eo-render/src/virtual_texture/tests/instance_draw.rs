//! Exercise the production instance shader variants and actual page lookups.
//! These tests do not establish visibility in a player camera.
use super::{MAIN, PRE, asset, draw, p, runtime};
use crate::{agents, city_probe::instance_votes::Receiver, look, props};
use wgpu::naga::{self, valid::GlobalUse};

const CITY: u32 = p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY;

fn check(source: &str, entries: &[&str], shared: bool) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    for name in entries {
        let index = module
            .entry_points
            .iter()
            .position(|e| e.name == *name)
            .unwrap();
        let used = info.get_entry_point(index);
        let usage = |binding| {
            module
                .global_variables
                .iter()
                .find_map(|(h, v)| {
                    v.binding
                        .filter(|b| b.group == 0 && b.binding == binding)
                        .map(|_| used[h])
                })
                .unwrap_or_else(GlobalUse::empty)
        };
        assert_eq!(usage(21).contains(GlobalUse::WRITE), shared, "{name}");
        assert_eq!(usage(21).contains(GlobalUse::READ), shared, "{name}");
        if shared {
            assert!(usage(16).is_empty(), "{name} still consumes probe stand-in");
            for binding in [18, 19, 22] {
                assert!(
                    !usage(binding).is_empty(),
                    "{name} missing map or metadata {binding}"
                );
            }
        }
    }
    for (i, ep) in module.entry_points.iter().enumerate() {
        if ep.stage == naga::ShaderStage::Vertex
            || ep.name.contains("depth")
            || ep.name.contains("marine_glass")
        {
            for (h, v) in module.global_variables.iter() {
                if v.binding.is_some_and(|b| b.group == 0 && b.binding == 21) {
                    assert!(
                        info.get_entry_point(i)[h].is_empty(),
                        "unexpected VT use by {}",
                        ep.name
                    );
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    naga::back::msl::write_string(
        &module,
        &info,
        &naga::back::msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        },
        &Default::default(),
    )
    .unwrap();
}

#[test]
fn shared_city_vt_instances_use_the_city_table_only_on_admission() {
    let features = look::ShaderFeatures {
        car_finish: true,
        car_materials: true,
        physical_materials: true,
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        virtual_shadow_maps: true,
        vsm_compact_receivers: true,
        supermarket: false,
        interior_pbr: false,
        ..look::ShaderFeatures::ALL
    };
    look::with_shader_features(features, || {
        let run = |shared| {
            assert_eq!(runtime::shared_city(), shared);
            let types = props::pr_types_src();
            let opaque = props::prop_draw_source_split(&types, true);
            check(&opaque, &["prop_fs", "prop_fs_fade"], shared);
            check(
                &props::prop_draw_source_split(&types, false),
                &["prop_fs_cut", "prop_fs_cut_fade"],
                shared,
            );
            let mixed = agents::physical_materials_test_source();
            check(
                &mixed,
                &["agent_fs", "agent_fs_ids", "agent_bore_fs"],
                shared,
            );
            if shared {
                check(
                    &agents::compact_agent_source(true, false),
                    &["agent_fs"],
                    true,
                );
                let receiver = crate::rt_composite::receiver_source(
                    &opaque,
                    "PrOut, @builtin(front_facing) front: bool",
                    "pr_shade(in, front, false)",
                );
                check(&receiver, &["fs_rtg"], true);
            }
        };
        p::with_mask(CITY | p::BIT_TAG_MATERIALS, || run(false));
        p::with_mask(
            CITY | p::BIT_TAG_MATERIALS | p::BIT_VT_SPLIT_FEEDBACK,
            || {
                runtime::with_shared_city_test(|| run(true));
            },
        );
    });
}

fn synthetic_shader() -> String {
    // One direct slice below four atlas slices. All three maps use the
    // same address. The second triangle and third row never cast votes.
    let count = runtime::layout().sets();
    let pre = PRE.replace("=4u;", &format!("={}u;", count + 1));
    let (head, _) = MAIN.split_once("fn sample_chart(").unwrap();
    let instance = runtime::specialization::instance_shader();
    format!("{pre}\n{instance}\n{head}\n")
        + r#"
@fragment fn fs_rtg(input: Raster) -> Out {
    let pixel = vec2u(input.clip.xy);
    if (pixel.x >= VT_SET_COUNT) { discard; }
    var value: Cc0Tap;
    let repeats = select(1u, 10u, pixel.y == 1u);
    for (var n = 0u; n < repeats; n++) {
        value = vt_tap(vec2f(0.), vec2f(0.), vec2f(0.), i32(pixel.x + 1u));
    }
    if (input.surface == 1u) { discard; }
    if (pixel.y != 2u) { vt_commit(); }
    return Out(value.alb, vec4f(value.n, value.rough, value.ao), vec4f(value.h, value.metal, 0., 1.));
}
"#
}

#[test]
fn shared_city_vt_instance_shader_validates() {
    p::with_mask(CITY, || {
        runtime::with_shared_city_test(|| {
            crate::cache_visibility_test::validate(&synthetic_shader());
            for receiver in [Receiver::Props, Receiver::Agents] {
                let source = receiver.instrument(synthetic_shader());
                crate::cache_visibility_test::validate(&source);
                let module = naga::front::wgsl::parse_str(&source).unwrap();
                let (_, storage) = module
                    .global_variables
                    .iter()
                    .find(|(_, g)| g.binding.is_some_and(|b| b.binding == 21))
                    .unwrap();
                let naga::TypeInner::Struct { members, .. } = &module.types[storage.ty].inner
                else {
                    panic!("missing diagnostic VT table");
                };
                let layout = runtime::layout();
                assert_eq!(members[1].offset as u64, layout.feedback());
                assert_eq!(
                    members[2].offset as u64,
                    layout.feedback() + 4 * layout.count() as u64
                );
                assert_eq!(members[2].offset as u64 + 8, layout.bytes());
                assert_eq!(members[3].offset as u64, layout.bytes());
            }
        })
    });
}

#[test]
fn shared_city_vt_gpu_instance_slices_fallback_and_vote_limit() -> anyhow::Result<()> {
    if std::env::var_os("EO_VT_TEST_CACHE").is_none() {
        eprintln!("SKIP set EO_VT_TEST_CACHE to run native VT fixture draws");
        return Ok(());
    }
    let options = crate::GpuOptions::default();
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)?;
    let (device, queue) = (&ctx.device, &ctx.queue);
    p::with_mask(CITY, || {
        runtime::with_shared_city_test(|| {
            let layout = runtime::layout();
            assert!(runtime::shared_city() && layout.sets() >= 36 && layout.sets() <= 64);
            let size = wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1 + layout.slices as u32,
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("VT distinct physical slices"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let colors: Vec<_> = (0..size.depth_or_array_layers)
                .flat_map(|i| [0, 1, 2, 3].map(|bit| if i & (1 << bit) != 0 { 255u8 } else { 0 }))
                .collect();
            queue.write_texture(
                texture.as_image_copy(),
                &colors,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                size,
            );
            let views = std::array::from_fn(|_| texture.create_view(&Default::default()));
            let sampler = device.create_sampler(&Default::default());
            let mut words = vec![0u32; (layout.bytes() / 4) as usize + 4];
            let table = (layout.feedback() / 4) as usize;
            for i in 0..layout.sets() {
                let offset = if i % 2 == 0 { 0 } else { asset::FINE };
                let slot = (i % layout.slices) * runtime::SLOTS + i;
                words[table + i * asset::PAGES + offset] = (slot + 1) as u32;
            }
            let original = words.clone();
            let (image, requests) = draw(
                device,
                queue,
                &views,
                &sampler,
                bytemuck::cast_slice(&words),
                &synthetic_shader(),
                false,
                64,
                3,
            );
            for i in 0..layout.sets() {
                // One vote, then a bounded eight votes, then a read-only tap.
                words[i * asset::PAGES] = 9;
                if i % 2 != 0 {
                    words[layout.count()] += 9;
                }
                let slice = 1 + i % layout.slices;
                for row in 0..3 {
                    let pixel = (64 * row + i) * 8;
                    for ch in 0..4 {
                        let index = pixel + ch * 2;
                        let half = u16::from_le_bytes([image[index], image[index + 1]]);
                        assert_eq!(
                            half,
                            if slice & (1 << ch) == 0 { 0 } else { 0x3c00 },
                            "scan {i}, row {row}"
                        );
                    }
                }
            }
            let got: Vec<u32> = bytemuck::pod_collect_to_vec(&requests);
            assert_eq!(got.len(), words.len());
            for (i, (a, b)) in got.iter().zip(&words).enumerate() {
                assert_eq!(a, b, "VT word {i}");
            }
            // The saved-draw variant must leave every page, sentinel,
            // material and color/depth byte identical to normal rendering.
            let gap = table + layout.count();
            let total = 9 * layout.sets() as u32;
            for (receiver, index, seed, expected) in [
                (Receiver::Props, 0, 0, total),
                (Receiver::Agents, 1, 0, total),
                (Receiver::Agents, 1, u32::MAX - 1, u32::MAX),
            ] {
                let mut initial = original.clone();
                initial[gap + index] = seed;
                let (colors, bytes) = draw(
                    device,
                    queue,
                    &views,
                    &sampler,
                    bytemuck::cast_slice(&initial),
                    &receiver.instrument(synthetic_shader()),
                    false,
                    64,
                    3,
                );
                assert_eq!(colors, image);
                let mut reference = words.clone();
                reference[gap + index] = expected;
                let measured: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
                assert_eq!(measured.len(), reference.len());
                for (i, (a, b)) in measured.iter().zip(&reference).enumerate() {
                    assert_eq!(a, b, "diagnostic VT word {i}");
                }
            }
        })
    });
    Ok(())
}
