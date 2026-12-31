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
        // Admission replaces the probe slot even for entries that cast no votes.
        if shared || runtime::shared_city() {
            assert!(usage(16).is_empty(), "{name} still consumes probe stand-in");
        }
        if shared {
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
            check(
                &opaque,
                &["prop_fs", "prop_fs_fade", "prop_fs_ids", "prop_fs_fade_ids"],
                shared,
            );
            check(
                &props::prop_draw_source_split(&types, false),
                &[
                    "prop_fs_cut",
                    "prop_fs_cut_fade",
                    "prop_fs_cut_ids",
                    "prop_fs_cut_fade_ids",
                ],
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
                check(
                    &props::prop_receiver_source(&opaque),
                    &["fs_rtg", "prop_fade_rtg"],
                    true,
                );
            }
        };
        p::with_mask(CITY | p::BIT_TAG_MATERIALS, || run(false));
        let admitted = CITY | p::BIT_TAG_MATERIALS | p::BIT_VT_SPLIT_FEEDBACK;
        for extra in [0, p::BIT_SMOOTH_UV | p::BIT_VT_EXPANDED_SOURCES] {
            p::with_mask(admitted | extra, || {
                runtime::with_shared_city_test(|| run(true));
            });
        }
    });
}

#[test]
fn film_depth_keeps_colour_coverage_without_access_to_the_city_table() {
    let features = look::ShaderFeatures { car_materials: true, car_finish: true, ..look::ShaderFeatures::ALL };
    look::with_shader_features(features, || {
        let draw = agents::physical_materials_test_source;
        let regular = p::with_mask(0, || {
            assert!(agents::film_depth_source(draw).is_none());
            draw()
        });
        let mask = CITY | p::BIT_TAG_MATERIALS | p::BIT_VT_SPLIT_FEEDBACK;
        for extra in [0, p::BIT_SMOOTH_UV | p::BIT_VT_EXPANDED_SOURCES] {
            p::with_mask(mask | extra, || runtime::with_shared_city_test(|| {
                let material = draw();
                let depth = agents::film_depth_source(draw).unwrap();
                assert!(runtime::shared_city());
                for (src, film) in [(&regular, true), (&material, false), (&depth, true)] {
                    let module = naga::front::wgsl::parse_str(src).unwrap();
                    let has = |name| module.entry_points.iter().any(|ep| ep.name == name);
                    assert!(has("agent_vs") && has("agent_fs"));
                    assert_eq!(has("agent_film_depth"), film);
                    let entries = if film { ["agent_film_depth"] } else { ["agent_fs"] };
                    check(src, &entries, !film);
                }
                assert!(depth == p::with_mask((mask | extra) & !p::BIT_VIRTUAL_TEXTURES, draw));
            }));
        }
    });
}

#[test]
fn shared_city_vt_specialized_leaf_modules_keep_their_own_layouts() {
    let features = look::ShaderFeatures {
        virtual_shadow_maps: true,
        vsm_compact_receivers: true,
        rt_shadows: true,
        rt_gi: true,
        rt_reflect: true,
        ..look::ShaderFeatures::ALL
    };
    look::with_shader_features(features, || {
        let run = |shared| {
            assert_eq!(runtime::shared_city(), shared);
            // Both leaf draws share prop group 0 but use neither the probe
            // stand-in nor the writable feedback table when VT is admitted.
            for mode in [0, 1] {
                check(
                    &props::leaf_pbr_source_for(mode),
                    &[
                        "prop_fs_leaf_pbr",
                        "prop_fs_leaf_pbr_fade",
                        "prop_fs_leaf_pbr_ids",
                        "prop_fs_leaf_pbr_fade_ids",
                    ],
                    false,
                );
            }
            check(&props::leaf_fall_source(), &["lf_fs", "lf_fs_ids"], false);
        };
        p::with_mask(CITY | p::BIT_TAG_MATERIALS, || run(false));
        for features in [0, p::BIT_SMOOTH_UV | p::BIT_TAG_MATERIALS | p::BIT_VT_EXPANDED_SOURCES] {
            p::with_mask(CITY | p::BIT_VT_SPLIT_FEEDBACK | features, || {
                runtime::with_shared_city_test(|| run(true));
            });
        }
    });
}

fn synthetic_shader() -> String {
    // One direct slice below four atlas slices. A and B are adjacent
    // charts. The tail, a second point on A and the discarded triangle
    // never cast votes. The overflow round also draws a fractional
    // virtual mip and a 16-tap anisotropic footprint.
    let count = runtime::layout().sets();
    let pre = PRE.replace("=4u;", &format!("={}u;", count + 1));
    let (head, _) = MAIN.split_once("fn sample_chart(").unwrap();
    let instance = runtime::specialization::instance_shader();
    format!("{pre}\n{instance}\n{head}\n")
        + r#"
@fragment fn fs_rtg(input: Raster) -> Out {
    let pixel = vec2u(input.clip.xy);
    if (pixel.x >= VT_SET_COUNT) { discard; }
    let charts = array<vec2f, 6>(vec2f(664.,1240.), vec2f(792.,1240.),
                                 vec2f(792.,1240.), vec2f(728.,1208.),
                                 vec2f(664.,1240.), vec2f(691.,1240.));
    let uv = charts[pixel.y] / VT_SIDE;
    let step_uv = select(select(0., 32., pixel.y == 2u), sqrt(2.), pixel.y == 4u);
    let dx = select(step_uv, 16., pixel.y == 5u) / VT_SIDE;
    let dy = select(step_uv, 1., pixel.y == 5u) / VT_SIDE;
    var value: Cc0Tap;
    let repeats = select(1u, 10u, pixel.y == 1u);
    for (var n = 0u; n < repeats; n++) {
        value = vt_tap(uv, vec2f(dx,0.), vec2f(0.,dy), i32(pixel.x + 1u));
    }
    if (input.surface == 1u) { discard; }
    if (pixel.y < 2u || pixel.y >= 4u) { vt_commit(); }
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
const OVERFLOW_BASE: usize = 2500;
const OVERFLOW_GRID: usize = 12;
const OVERFLOW_ROWS: usize = 6;

fn pattern(map: usize, slice: usize, x: usize, y: usize, physical_mip: usize) -> [f32; 4] {
    // Opposite signs distinguish the physical levels on every map.
    // The larger adjacent-texel contrast at mip 1 makes the anisotropic
    // footprint sensitive to a factor-of-two error in its scale.
    let (x, y, sign) = if physical_mip == 0 {
        (x, y, 1.)
    } else {
        (37 * x, 43 * y, -1.)
    };
    let signals = [x + 13 * slice, y + 7 * slice, slice, x + 3 * y + 5 * slice];
    std::array::from_fn(|ch| sign * ((4 * map + ch) * SIDE + signals[ch] % SIDE) as f32 / 2048.)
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
            mip_level_count: 2,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for physical_mip in 0..2 {
            let side = SIDE >> physical_mip;
            let size = wgpu::Extent3d {
                width: side as u32,
                height: side as u32,
                ..size
            };
            let mut data = Vec::with_capacity((1 + slices) * side * side);
            for slice in 0..=slices {
                for y in 0..side {
                    for x in 0..side {
                        data.push(
                            pattern(map, slice, x, y, physical_mip)
                                .map(|v| f16::from_f32(v).to_bits()),
                        );
                    }
                }
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    mip_level: physical_mip as u32,
                    ..texture.as_image_copy()
                },
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 8),
                    rows_per_image: Some(size.height),
                },
                size,
            );
        }
        texture.create_view(&Default::default())
    })
}

fn tap_colors(chart: [usize; 2], slot: usize, mip: usize, offset: f32) -> [[f32; 4]; 3] {
    // The CPU oracle starts from the intended physical tile and the
    // unwrapped source coordinates. It never decodes the GPU page table.
    let (physical_mip, grid, atlas_slot) = if slot < OVERFLOW_BASE {
        (0, runtime::GRID, slot)
    } else {
        (1, OVERFLOW_GRID, slot - OVERFLOW_BASE)
    };
    let slice = 1 + atlas_slot / (grid * grid);
    let local = atlas_slot % (grid * grid);
    let texel = |tile: usize, pos: usize, delta: f32| {
        let source = pos as f32 / (1 << mip) as f32;
        let at = (tile * asset::PITCH + asset::BORDER) as f32
            + source % asset::TILE as f32
            + delta / (1 << mip) as f32;
        (at / (asset::SIDE / SIDE) as f32) as usize
    };
    let [u, v] = chart;
    let x = texel(local % grid, u, offset);
    let y = texel(local / grid, v, 0.);
    let [alb, normal, rhm] = [0, 1, 2].map(|map| pattern(map, slice, x, y, physical_mip));
    [
        alb,
        [normal[0] * 2. - 1., normal[1] * 2. - 1., rhm[0], rhm[1]],
        [rhm[2], rhm[3], 0., 1.],
    ]
}

fn assert_colors(
    image: &[u8],
    rows: usize,
    scan: usize,
    row: usize,
    expected: [[f32; 4]; 3],
    tolerance: f32,
) {
    for (plane, channels) in expected.into_iter().enumerate() {
        let start = ((plane * rows + row) * WIDTH + scan) * 8;
        for (ch, value) in channels.into_iter().enumerate() {
            let at = start + 2 * ch;
            let actual = f16::from_bits(u16::from_le_bytes([image[at], image[at + 1]])).to_f32();
            assert!(
                (actual - value).abs() <= tolerance,
                "scan {scan}, row {row}, attachment {plane}, channel {ch}: {actual} vs {value}"
            );
        }
    }
}

fn assert_tap(image: &[u8], scan: usize, row: usize, slot: usize, mip: usize) {
    assert_colors(
        image,
        CHARTS.len(),
        scan,
        row,
        tap_colors(CHARTS[row], slot, mip, 0.),
        0.,
    );
}

fn check_overflow(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    views: &[wgpu::TextureView; 3],
    sampler: &wgpu::Sampler,
    layout: runtime::Layout,
) {
    let overflow_slots = OVERFLOW_GRID * OVERFLOW_GRID;
    assert_eq!(layout.slots(), OVERFLOW_BASE + 4 * overflow_slots);
    let pair = |scan: usize| {
        let slice = scan % 4;
        let group = scan / 4;
        // Cover all four corners in every slice, including slots 2500
        // and 3075. Later scans have unique interior placements.
        let corner = match group {
            0 => 0,
            1 => OVERFLOW_GRID - 1,
            2 => overflow_slots - OVERFLOW_GRID,
            3 => overflow_slots - 1,
            _ => 2 * OVERFLOW_GRID + group,
        };
        let overflow = OVERFLOW_BASE + slice * overflow_slots + corner;
        let base = layout.locked() + 2 * scan;
        match group % 4 {
            0 => (
                Some(overflow),
                if scan == 0 { OVERFLOW_BASE - 1 } else { base },
                base + 1,
            ),
            1 => (None, base, overflow),
            2 => (Some(base), base + 1, overflow),
            _ => (Some(base), overflow, base + 1),
        }
    };
    let mut words = vec![0u32; (layout.bytes() / 4) as usize + 4];
    let table = (layout.feedback() / 4) as usize;
    let a = asset::page_id(0, 5, 9).unwrap();
    let b = asset::page_id(0, 6, 9).unwrap();
    let parent_id = asset::page_id(1, 2, 4).unwrap();
    for i in 0..layout.sets() {
        let (fine, neighbor, parent) = pair(i);
        let scan = table + i * asset::PAGES;
        if let Some(slot) = fine {
            words[scan + a] = (slot + 1) as u32;
        }
        words[scan + b] = (neighbor + 1) as u32;
        words[scan + parent_id] = (parent + 1) as u32;
        for pin in 0..asset::PINNED {
            words[scan + asset::FINE + pin] = (1 + i * asset::PINNED + pin) as u32;
        }
    }
    let (image, requests) = draw(
        device,
        queue,
        views,
        sampler,
        bytemuck::cast_slice(&words),
        &synthetic_shader(),
        false,
        WIDTH as u32,
        OVERFLOW_ROWS as u32,
    );
    for i in 0..layout.sets() {
        let (fine, neighbor, parent) = pair(i);
        let mip = usize::from(fine.is_none());
        let left = fine.unwrap_or(parent);
        let tail = i * asset::PINNED;
        words[i * asset::PAGES + a] = 3;
        words[i * asset::PAGES + b] = 8;
        words[i * asset::PAGES + parent_id] = 1;
        words[layout.count()] += 3 * u32::from(fine.is_none());
        for (row, slot, level) in [
            (0, left, mip),
            (1, neighbor, 0),
            (2, tail, asset::TAIL),
            (3, left, mip),
        ] {
            assert_colors(
                &image,
                OVERFLOW_ROWS,
                i,
                row,
                tap_colors(CHARTS[row], slot, level, 0.),
                0.,
            );
        }
        // The two requested virtual mips can reside on either physical
        // level. A missing fine page resolves to its resident parent.
        let lo = tap_colors(CHARTS[0], left, mip, 0.);
        let hi = tap_colors(CHARTS[0], parent, 1, 0.);
        let blend = std::array::from_fn(|p| {
            std::array::from_fn(|ch| (lo[p][ch] + hi[p][ch]) / 2.)
        });
        assert_colors(&image, OVERFLOW_ROWS, i, 4, blend, 1. / 1024.);

        // At virtual mip 0, the chart is three source pixels from a
        // downsampled texel boundary. Incorrect physical UV scale moves
        // some of the 16 taps to the wrong side of that boundary.
        let mut filtered = [[0.; 4]; 3];
        for n in 0..16 {
            let sample = tap_colors([691, 1240], left, mip, n as f32 - 7.5);
            for (plane, channels) in filtered.iter_mut().zip(sample) {
                for (sum, value) in plane.iter_mut().zip(channels) {
                    *sum += value / 16.;
                }
            }
        }
        assert_colors(&image, OVERFLOW_ROWS, i, 5, filtered, 1. / 1024.);
    }
    let got: Vec<u32> = bytemuck::pod_collect_to_vec(&requests);
    assert_eq!(got.len(), words.len());
    for (i, (a, b)) in got.iter().zip(&words).enumerate() {
        assert_eq!(a, b, "overflow VT word {i}");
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
            check_overflow(device, queue, &views, &sampler, layout);
        })
    });
    Ok(())
}
