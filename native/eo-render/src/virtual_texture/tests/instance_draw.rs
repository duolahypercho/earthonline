//! Exercise the production instance shader variants and actual page lookups.
//! These tests do not establish visibility in a player camera.
use super::{MAIN, PRE, asset, draw, p, runtime};
use crate::{agents, city_probe::instance_votes::Receiver, look, props};
use eo_farshore::half::f16;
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
    // One direct slice below four atlas slices. A and B are adjacent
    // charts. The last two rows (B's tail, then a second point on A)
    // and the discarded triangle never cast votes.
    let count = runtime::layout().sets();
    let pre = PRE.replace("=4u;", &format!("={}u;", count + 1));
    let (head, _) = MAIN.split_once("fn sample_chart(").unwrap();
    let instance = runtime::specialization::instance_shader();
    format!("{pre}\n{instance}\n{head}\n")
        + r#"
@fragment fn fs_rtg(input: Raster) -> Out {
    let pixel = vec2u(input.clip.xy);
    if (pixel.x >= VT_SET_COUNT) { discard; }
    let charts = array<vec2f, 4>(vec2f(664.,1240.), vec2f(792.,1240.),
                                 vec2f(792.,1240.), vec2f(728.,1208.));
    let uv = charts[pixel.y] / VT_SIDE;
    let step_uv = select(0., 32., pixel.y == 2u) / VT_SIDE;
    var value: Cc0Tap;
    let repeats = select(1u, 10u, pixel.y == 1u);
    for (var n = 0u; n < repeats; n++) {
        value = vt_tap(uv, vec2f(step_uv,0.), vec2f(0.,step_uv), i32(pixel.x + 1u));
    }
    if (input.surface == 1u) { discard; }
    if (pixel.y < 2u) { vt_commit(); }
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

// Downsample the physical texture by 32 so a tile plus guards still
// occupies exactly five texels. Keep the production 4K lookup constants.
// Every channel gets a separate, exactly representable half-float range.
const SIDE: usize = 128;
const WIDTH: usize = 64;
const CHARTS: [[usize; 2]; 4] = [[664, 1240], [792, 1240], [792, 1240], [728, 1208]];

fn pattern(map: usize, slice: usize, x: usize, y: usize) -> [f32; 4] {
    let signals = [x + 13 * slice, y + 7 * slice, slice, x + 3 * y + 5 * slice];
    std::array::from_fn(|ch| ((4 * map + ch) * SIDE + signals[ch] % SIDE) as f32 / 2048.)
}

fn maps(device: &wgpu::Device, queue: &wgpu::Queue, slices: usize) -> [wgpu::TextureView; 3] {
    let size = wgpu::Extent3d {
        width: SIDE as u32,
        height: SIDE as u32,
        depth_or_array_layers: 1 + slices as u32,
    };
    std::array::from_fn(|map| {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(["VT albedo", "VT normal", "VT RHM"][map]),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut data = Vec::with_capacity((1 + slices) * SIDE * SIDE);
        for slice in 0..=slices {
            for y in 0..SIDE {
                for x in 0..SIDE {
                    data.push(pattern(map, slice, x, y).map(|v| f16::from_f32(v).to_bits()));
                }
            }
        }
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 8),
                rows_per_image: Some(size.height),
            },
            size,
        );
        texture.create_view(&Default::default())
    })
}

fn assert_tap(image: &[u8], scan: usize, row: usize, slot: usize, mip: usize) {
    // The CPU oracle starts from the intended physical tile and the
    // unwrapped source coordinates. It never decodes the GPU page table.
    let slice = 1 + slot / runtime::SLOTS;
    let local = slot % runtime::SLOTS;
    let texel = |tile: usize, pos: usize| {
        let at = tile * asset::PITCH + asset::BORDER + ((pos >> mip) % asset::TILE);
        at * SIDE / asset::SIDE
    };
    let [u, v] = CHARTS[row];
    let x = texel(local % runtime::GRID, u);
    let y = texel(local / runtime::GRID, v);
    let [alb, normal, rhm] = [0, 1, 2].map(|map| pattern(map, slice, x, y));
    let expected = [
        alb,
        [normal[0] * 2. - 1., normal[1] * 2. - 1., rhm[0], rhm[1]],
        [rhm[2], rhm[3], 0., 1.],
    ];
    for (plane, channels) in expected.into_iter().enumerate() {
        let start = ((plane * CHARTS.len() + row) * WIDTH + scan) * 8;
        for (ch, value) in channels.into_iter().enumerate() {
            let at = start + 2 * ch;
            let actual = f16::from_bits(u16::from_le_bytes([image[at], image[at + 1]]));
            assert_eq!(
                actual.to_f32(),
                value,
                "scan {scan}, row {row}, slot {slot}, mip {mip}, attachment {plane}, channel {ch}"
            );
        }
    }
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
            assert!(runtime::shared_city() && (36..=WIDTH).contains(&layout.sets()));
            assert_eq!(layout.slices, 4);
            let views = maps(device, queue, layout.slices);
            let sampler = device.create_sampler(&Default::default());
            let mut words = vec![0u32; (layout.bytes() / 4) as usize + 4];
            let table = (layout.feedback() / 4) as usize;
            let a = asset::page_id(0, 5, 9).unwrap();
            let b = asset::page_id(0, 6, 9).unwrap();
            let parent_id = asset::page_id(1, 2, 4).unwrap();
            // B stays resident. Remove A on alternating groups of four
            // scans. Half the misses can use a mip-1 parent before the
            // pinned tail. Store those parents two rows below the pairs.
            let pair = |i: usize| {
                let group = i / layout.slices;
                let slot = i % layout.slices * runtime::SLOTS
                    + (17 + group / 8) * runtime::GRID
                    + 3
                    + 2 * (group % 8);
                assert!(slot >= layout.locked() && slot + 1 < layout.slots());
                let parent = (group % 4 == 3).then_some(slot + 2 * runtime::GRID);
                assert!(parent.is_none_or(|p| p / runtime::SLOTS == slot / runtime::SLOTS));
                (slot, group % 2 != 0, parent)
            };
            for i in 0..layout.sets() {
                let (slot, missing, parent) = pair(i);
                let scan = table + i * asset::PAGES;
                if !missing {
                    words[scan + a] = (slot + 1) as u32;
                }
                if let Some(p) = parent {
                    words[scan + parent_id] = (p + 1) as u32;
                }
                words[scan + b] = (slot + 2) as u32;
                for pin in 0..asset::PINNED {
                    words[scan + asset::FINE + pin] = (1 + i * asset::PINNED + pin) as u32;
                }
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
                WIDTH as u32,
                CHARTS.len() as u32,
            );
            for i in 0..layout.sets() {
                let (slot, missing, parent) = pair(i);
                let tail = i * asset::PINNED;
                words[i * asset::PAGES + a] = 1;
                words[i * asset::PAGES + b] = 8;
                words[layout.count()] += u32::from(missing);
                // Only the fine request votes. Resolving it through an
                // intermediate page must not vote for that page as well.
                let (left, level) = if let Some(p) = parent {
                    (p, 1)
                } else if missing {
                    (tail, asset::TAIL)
                } else {
                    (slot, 0)
                };
                assert_tap(&image, i, 0, left, level);
                assert_tap(&image, i, 1, slot + 1, 0);
                assert_tap(&image, i, 2, tail, asset::TAIL);
                assert_tap(&image, i, 3, left, level);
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
                    WIDTH as u32,
                    CHARTS.len() as u32,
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
