//! One native fragment per byte lane. Compare all twelve f32 channels of
//! the production paving tap and independently predict every feedback word.
use super::fixture_draw::draw;
use crate::{look, pbr_pipeline as p, virtual_texture as runtime};
use eo_assets::virtual_texture as asset;
use eo_farshore::half::f16;

const CHART: &str = r#"
@group(0) @binding(0) var cc0_albedo: texture_2d_array<f32>;
@group(0) @binding(1) var cc0_normal: texture_2d_array<f32>;
@group(0) @binding(2) var cc0_rhm: texture_2d_array<f32>;
@group(0) @binding(3) var cc0_samp: sampler;
struct FixtureLook { cam_fwd: vec4f }
const look = FixtureLook(vec4f(0., 0., -1., -1.));

@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) inst: u32)
    -> @builtin(position) vec4f {
    let xy = array<vec2f, 3>(vec2f(-1.,-1.), vec2f(3.,-1.), vec2f(-1.,3.));
    // fixture_draw submits two instances. Clip the second before shading.
    return vec4f(xy[v] + vec2f(f32(inst) * 8.), .5, 1.);
}
struct Out {
    @location(0) a: vec4f,
    @location(1) b: vec4f,
    @location(2) c: vec4f,
}
// Integers 0..255 survive the fixture's three RGBA16F attachments exactly.
fn octet(v: vec4f, lane: u32) -> vec4f {
    return vec4f((bitcast<vec4u>(v) >> vec4u(lane * 8u)) & vec4u(255u));
}
fn chart(pos: vec4f) -> Out {
    let x = u32(pos.x);
    let at = (x / 4u) * 2u;
    let g = vt_materials.entries[at];
    let w = vt_materials.entries[at + 1u];
    let hx = SpHex(w.xyz, vec2f(0.), vec2f(.25, 0.), vec2f(.5, 0.));
    // Supply twice the desired derivatives. The actual TAAU bias should
    // halve them before mip selection and anisotropic footprint clamping.
    let t = sp_pave_taps(g.xy / VT_SIDE, hx, w.x != 1., i32(w.w),
        vec2f(2. * g.z / VT_SIDE, 0.), vec2f(0., 2. * g.w / VT_SIDE));
    let lane = x % 4u;
    return Out(octet(vec4f(t.alb, t.rough), lane),
               octet(vec4f(t.nrm, t.ao, t.tone), lane),
               octet(vec4f(t.h, t.mask), lane));
}
@fragment fn fs_rtg(@builtin(position) p: vec4f) -> Out { return chart(p); }
@fragment fn fs_read(@builtin(position) p: vec4f) -> Out { return chart(p); }
@fragment fn fs_feedback(@builtin(position) p: vec4f) { _ = chart(p); }
"#;

// Extract after the normal feature selection, including the CC0 wrappers
// used by the ordinary layer and by the independent per-map control.
fn shader(reuse: bool) -> (runtime::Layout, String) {
    let _lock = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let mask = p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_MATERIAL_PARALLAX;
    let (layout, city, mut src) = p::with_mask(mask, || {
        let features = look::ShaderFeatures {
            street_pbr: true, taau: true, ..look::ShaderFeatures::NONE
        };
        let city = crate::street_render::with_paving_feedback(reuse, || {
            look::with_shader_features(features, look::city_shader_source)
        });
        (runtime::layout(), city, runtime::shader())
    });
    assert!(!src.is_empty(), "VT shader unavailable");
    // Ordinary layer zero, then the registered logical VT layers.
    src.push_str(&format!("\nconst CC0_MAT_LAYERS: u32 = {}u;\n", layout.sets() + 1));
    for name in ["ST_HASH_SCALE", "SP_HEX_GAIN", "SP_HEX_SOFT"] {
        let key = format!("const {name}");
        let start = city.find(&key).unwrap_or_else(|| panic!("missing {name}"));
        let end = city[start..].find(';').unwrap();
        src.push_str(&city[start..=start + end]);
        src.push('\n');
    }
    for name in ["struct Cc0Tap", "struct SpHex", "struct SpTaps", "fn st_hash_fold(",
        "fn st_hash(", "fn taau_grad_scale(", "fn cc0_sample_albedo(",
        "fn cc0_sample_normal(", "fn cc0_sample_rhm(", "fn sp_hex_blend(", "fn sp_pave_taps("]
    {
        let start = city.find(name).unwrap_or_else(|| panic!("missing {name}"));
        let end = city[start..].find("\n}").unwrap();
        src.push_str(&city[start..start + end + 2]);
        src.push('\n');
    }
    src.push_str(CHART);
    (layout, src)
}

// Use the original 4096-wide logical address space and normalized sampler
// coordinates. A smaller synthetic texture gives every page a distinct
// signal without allocating three full 4K arrays or requiring BC assets.
fn maps(ctx: &crate::GpuContext) -> [wgpu::TextureView; 3] {
    const SIDE: u32 = 512;
    let size = wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 2 };
    [0u32, 1, 2].map(|map| {
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("paving VT synthetic maps"), size,
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let direct = [[17, 33, 129, 255], [76, 166, 87, 255], [204, 153, 128, 255]];
        let mut data = vec![direct[map as usize]; (SIDE * SIDE) as usize];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let n = x * 19 + y * 31 + map * 53;
                // Keep the three heights close enough to allow a three-way
                // tie while giving color, normal, roughness and AO variation.
                let z = if map == 2 { 126 + n % 4 } else { n * 3 + 29 };
                data.push([n as u8, (n * 7 + 13) as u8, z as u8, 255]);
            }
        }
        ctx.queue.write_texture(texture.as_image_copy(), bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout {
                offset: 0, bytes_per_row: Some(4 * SIDE), rows_per_image: Some(SIDE),
            }, size);
        texture.create_view(&Default::default())
    })
}

struct Case {
    layer: usize,
    // Texel coordinates, then magnitudes of the two biased gradients.
    chart: [f32; 4],
    weights: [f32; 3],
    winners: [u32; 3],
    // Explicit requested endpoints, independent of lookup and filtering.
    levels: &'static [usize],
    missing: bool,
}

fn cases(layout: runtime::Layout) -> [Case; 8] {
    let layer = |name: &str| layout.sources.iter().position(|&id| id == name).unwrap() + 1;
    let pavers = layer("patterned_concrete_pavers");
    let stone = layer("cobblestone_floor_08");
    let plain = |layer: usize, chart: [f32; 4], levels: &'static [usize]| Case {
        layer, chart, weights: [1., 0., 0.], winners: [1, 0, 0], levels, missing: false,
    };
    [
        plain(0, [7., 128.25, 3., 1.5], &[]),
        plain(pavers, [-0.25, -4096.5, 1., 1.], &[0]),
        plain(pavers, [0.25, -0.5, 24., 1.5], &[0, 1]),
        // All three survive just below a page boundary.
        Case { layer: stone, chart: [127.75, 16.5, 3., 1.5],
            weights: [1. / 3.; 3], winners: [1; 3], levels: &[0, 1], missing: false },
        // Width clamps to 48/16 = 3, so even the two height-only candidates
        // must vote on mips 1 and 2, and only the middle tile gets shaded.
        Case { layer: stone, chart: [128.25, 1280.5, 48., 0.5],
            weights: [0.125, 0.75, 0.125], winners: [0, 1, 0], levels: &[1, 2], missing: false },
        // Two requested mips collapse onto one pinned ancestor. Skip tile 0.
        Case { layer: stone, chart: [-1446.25, -1030.5, 1.5, 1.5],
            weights: [0., 0.5, 0.5], winners: [0, 1, 1], levels: &[0, 1], missing: true },
        plain(pavers, [-128.125, 3.5, 2048., 2048.], &[asset::LEVELS - 1]),
        // Integer LOD at the anisotropy limit. The middle tile is absent.
        Case { layer: stone, chart: [2047.75, 4000.5, 32., 0.5],
            weights: [0.5, 0., 0.5], winners: [1, 0, 1], levels: &[1], missing: false },
    ]
}

fn chart_data(layout: runtime::Layout, cases: &[Case]) -> (Vec<u8>, [Vec<u32>; 2]) {
    let mut pages = vec![0u32; layout.count()];
    let mut counts = [0; 2].map(|_| vec![0u32; layout.count() + 2]);
    let mut slot = 1u32;
    for c in cases.iter().filter(|c| c.layer != 0) {
        let base = (c.layer - 1) * asset::PAGES;
        if c.missing {
            pages[base + asset::FINE] = slot;
            slot += 1;
        }
        for &mip in c.levels {
            for k in 0..3 {
                if c.weights[k] == 0. { continue; }
                let tile = |v: f32| (v.rem_euclid(asset::SIDE as f32) as usize >> mip) / asset::TILE;
                let x = tile(c.chart[0] + (k * asset::SIDE / 4) as f32);
                let y = tile(c.chart[1]);
                let id = base + asset::page_id(mip, x, y).unwrap();
                assert_eq!(counts[0][id], 0, "chart must isolate each requested page");
                if !c.missing {
                    pages[id] = slot;
                    slot += 1;
                }
                // Four lanes per case. A surviving tile in the control
                // additionally walks both the color and the normal map.
                for (votes, n) in counts.iter_mut().zip([4 + 8 * c.winners[k], 4]) {
                    votes[id] += n;
                    if c.missing { votes[layout.count()] += n; }
                }
            }
        }
    }
    assert!(slot as usize <= runtime::SLOTS);
    let mut input = vec![0u8; layout.bytes() as usize];
    let start = layout.feedback() as usize;
    input[start..start + pages.len() * 4].copy_from_slice(bytemuck::cast_slice(&pages));
    for c in cases {
        input.extend_from_slice(bytemuck::cast_slice(&c.chart));
        input.extend_from_slice(bytemuck::cast_slice(&c.weights));
        input.extend_from_slice(&(c.layer as f32).to_le_bytes());
    }
    (input, counts)
}

fn values(bytes: &[u8], case: usize) -> [f32; 12] {
    std::array::from_fn(|channel| {
        let bits = std::array::from_fn(|lane| {
            let at = ((channel / 4 * 32 + 4 * case + lane) * 4 + channel % 4) * 2;
            let n = f16::from_bits(u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())).to_f32();
            assert!(n >= 0. && n <= 255. && n.fract() == 0.);
            n as u8
        });
        f32::from_le_bytes(bits)
    })
}

#[test]
#[ignore = "native GPU, run this case alone"]
fn paving_vt_exact_outputs_and_votes() -> anyhow::Result<()> {
    let (layout, source) = shader(true);
    let (_, control) = shader(false);
    assert!(control != source, "paving control was not installed");
    let options = crate::GpuOptions::default();
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)?;
    let views = maps(&ctx);
    let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear,
        address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat,
        ..Default::default()
    });
    let cases = cases(layout);
    let (input, expected) = chart_data(layout, &cases);
    let mut reference: Option<Vec<u8>> = None;
    for (name, code, split, index) in [
        ("per-map", &control, false, 0),
        ("shared", &source, false, 1),
        ("split", &source, true, 1),
    ] {
        let (out, feedback) = draw(&ctx.device, &ctx.queue, &views, &sampler, &input, code, split, 32, 1);
        let end = layout.feedback() as usize;
        assert!(feedback[end..] == input[end..], "{name}: changed table or chart");
        let actual: Vec<u32> = bytemuck::pod_collect_to_vec(&feedback[..end]);
        assert_eq!(actual.len(), expected[index].len());
        for (id, (&n, &want)) in actual.iter().zip(&expected[index]).enumerate() {
            assert_eq!(n, want, "{name}: feedback word {id}");
        }
        for (i, c) in cases.iter().enumerate() {
            let v = values(&out, i);
            assert!(v.iter().all(|f| f.is_finite()), "{name} case {i}: {v:?}");
            assert_eq!(v[9..], c.winners.map(|x| x as f32), "{name} case {i}: survivor mask");
            if i == 0 {
                for (j, value) in [(0usize, 17f32), (3, 204.), (6, 153.), (8, 128.)] {
                    assert!((v[j] * 255. - value).abs() < 0.1, "ordinary layer: {v:?}");
                }
            } else {
                assert!((0.48..0.52).contains(&v[8]), "{name} case {i}: missing RHM");
            }
        }
        assert_ne!(&values(&out, 1)[..3], &values(&out, 2)[..3], "flat atlas signal");
        if let Some(bytes) = &reference {
            assert!(bytes == &out, "{name}: paving channels or depth changed");
        } else {
            reference = Some(out);
        }
    }
    Ok(())
}
