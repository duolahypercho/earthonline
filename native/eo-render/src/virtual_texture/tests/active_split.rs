//! Real scanned pages on the native GPU, independent of the camera.
//! This fixture checks correctness. Frame timing uses the playable engine.
use super::{fixture_draw::draw, fixture_packs};
use crate::{pbr_pipeline as p, virtual_texture as runtime};
use eo_assets::{cc0 as ac, virtual_texture as asset};

const PRE: &str = r#"
@group(0) @binding(0) var cc0_albedo:texture_2d_array<f32>;
@group(0) @binding(1) var cc0_normal:texture_2d_array<f32>;
@group(0) @binding(2) var cc0_rhm:texture_2d_array<f32>;
@group(0) @binding(3) var cc0_samp:sampler;
const CC0_MAT_LAYERS:u32=4u;
struct Cc0Tap {alb:vec4f,n:vec2f,rough:f32,ao:f32,h:f32,metal:f32}
"#;

const MAIN: &str = r#"
struct Raster {
    @builtin(position) clip:vec4f,
    @location(0) @interpolate(flat) surface:u32,
}
@vertex fn vs(@builtin(vertex_index) vertex:u32,@builtin(instance_index) surface:u32)->Raster {
    let xy=array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.));
    return Raster(vec4f(xy[vertex],select(.75,.25,surface==1u),1.),surface);
}
struct Out {
    @location(0) alb:vec4f,
    @location(1) nra:vec4f,
    @location(2) hm:vec4f,
}
fn sample_chart(input:Raster)->Out {
    // 4x4 pixels per mip-0 page, one quadrant per pack. Each 2x2 derivative
    // quad lies entirely inside one chart. Include fractional LOD, negative
    // UV repeats and samples immediately next to a wrapped border.
    let pos=vec2u(input.clip.xy);
    let layer_id=(pos.x/128u+2u*(pos.y/128u)+input.surface)%4u;
    let entry=vt_materials.entries[layer_id];
    let layer=i32(entry.x);
    let cell=vec2f((pos%vec2u(128u))/4u);
    let local=vec2f(pos%vec2u(4u));
    let scale=select(vec2f(3.,.75),vec2f(2.5,1.5),local.x>=2.);
    let uv=(cell*128.+local*scale+vec2f(.5,.25))/VT_SIDE-vec2f(1.);
    let dx=dpdx(uv);
    let dy=dpdy(uv);
    let skip=layer_id+u32(cell.x)%2u;
    if (all(local==vec2f(3.)) || (input.surface==1u && local.y==0. && u32(local.x)<skip)) {
        return Out(entry,vec4f(0.),vec4f(0.));
    }
    let t=vt_tap(uv,dx,dy,layer);
    return Out(t.alb,vec4f(t.n,t.rough,t.ao),vec4f(t.h,t.metal,entry.y,1.));
}
@fragment fn fs_rtg(input:Raster)->Out{return sample_chart(input);}
@fragment fn fs_read(input:Raster)->Out{return sample_chart(input);}
@fragment fn fs_feedback(input:Raster){_ = sample_chart(input);}
"#;

fn shader() -> String {
    let vt = p::with_mask(
        p::BIT_VIRTUAL_TEXTURES | p::BIT_MATERIAL_PARALLAX,
        runtime::shader,
    );
    assert!(!vt.is_empty());
    format!("{PRE}\n{vt}\n{MAIN}")
}

#[test]
fn mixed_chart_shader_writes_only_for_original_and_feedback_entries() {
    use wgpu::naga;
    let src = shader();
    for (reader, text) in [
        (false, src.clone()),
        (true, crate::city_probe::variant::no_feedback(src)),
    ] {
        let module = naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        let h = module
            .global_variables
            .iter()
            .find(|(_, v)| v.name.as_deref() == Some("vt_materials"))
            .unwrap()
            .0;
        for (i, e) in module.entry_points.iter().enumerate() {
            if reader && e.name != "fs_read" || !reader && e.name == "fs_read" {
                continue;
            }
            assert_eq!(
                info.get_entry_point(i)[h].contains(naga::valid::GlobalUse::WRITE),
                !reader && e.name != "vs"
            );
            assert_eq!(e.function.result.is_none(), e.name == "fs_feedback");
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
        .expect("fixture MSL");
    }
}

#[test]
fn four_real_packs_compare_feedback_and_outputs() {
    if std::env::var_os("EO_LAB_VT_FIXTURE_CACHE").is_none() {
        eprintln!("SKIP real packs require EO_LAB_VT_FIXTURE_CACHE and EO_CC0_ROOT");
        return;
    }
    let old = ac::rough_mips();
    ac::set_rough_mips(true); // High play.
    let packs = fixture_packs::packs();
    ac::set_rough_mips(old);
    let mut packs = packs.expect("explicit fixture inputs");
    let options = crate::GpuOptions {
        backends: wgpu::Backends::METAL,
        ..Default::default()
    };
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)
        .expect("no native fixture adapter");
    assert_eq!(ctx.info.backend, wgpu::Backend::Metal);
    let (device, queue) = (&ctx.device, &ctx.queue);
    let src = shader();
    let mut failures = vec![];
    let mut previous = None;
    for fine in [0, 8, runtime::SLOTS - runtime::LOCKED] {
        let a = fixture_packs::atlas(device, queue, &mut packs, fine);
        let mut bytes = vec![0; runtime::BYTES as usize];
        let at = runtime::FEEDBACK_BYTES as usize;
        bytes[at..at + runtime::PILOT_LAYOUT.table() as usize]
            .copy_from_slice(bytemuck::cast_slice(&a.table));
        // Nontrivial slot order, independent of the index of a draw command.
        for id in [2, 0, 3, 1] {
            bytes.extend_from_slice(bytemuck::cast_slice(&[id as f32, 1.0, 0.0, 1.0]));
        }
        let render = |split| {
            draw(
                device, queue, &a.views, &a.sampler, &bytes, &src, split, 256, 256,
            )
        };
        let ((image, feedback), (other, candidate)) = if fine == 8 {
            let b = render(true);
            (render(false), b)
        } else {
            (render(false), render(true))
        };
        let pixels = 256 * 256;
        assert_eq!(image.len(), 28 * pixels);
        assert!(
            image[24 * pixels..]
                .chunks_exact(4)
                .all(|v| v == 0.75f32.to_le_bytes())
        );
        assert_eq!(feedback.len(), bytes.len());
        assert_eq!(candidate.len(), bytes.len());
        assert!(feedback[at..] == bytes[at..] && candidate[at..] == bytes[at..]);
        let counts = feedback[..at]
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        let mut expected_misses = 0u64;
        let mut sampled = 0;
        for (id, &entry) in a.table.iter().enumerate() {
            if entry == 0 {
                expected_misses += u64::from(counts[id]);
            }
            if counts[id] > 0 {
                sampled += 1;
            }
        }
        for set in 0..runtime::SETS {
            let base = set * asset::PAGES;
            // Both surfaces request 15 pixels per cell, including 7
            // trilinear pixels, before a material- and column-dependent
            // bypass on the back surface. A permutation must be detectable.
            let material = [1usize, 3, 0, 2][set];
            let mut expected = vec![0u32; asset::PAGES];
            for y in 0..32 {
                for x in 0..32 {
                    let skip = (material + x % 2) as u32;
                    expected[asset::page_id(0, x, y).unwrap()] += 30 - skip;
                    expected[asset::page_id(1, x / 2, y / 2).unwrap()] +=
                        14 - skip.saturating_sub(2);
                }
            }
            for (local, &n) in expected.iter().enumerate() {
                assert_eq!(
                    counts[base + local],
                    n,
                    "set {set}, page {local}, fine {fine}"
                );
            }
        }
        assert!(sampled > runtime::SLOTS && expected_misses > 0);
        assert_eq!(expected_misses, u64::from(counts[runtime::COUNT]));
        assert_eq!(0, counts[runtime::COUNT + 1]);
        let mut cache = runtime::Residency::new(runtime::SLOTS - runtime::LOCKED);
        cache.table.copy_from_slice(&a.table);
        for (id, &entry) in a.table.iter().enumerate() {
            if entry as usize > runtime::LOCKED {
                cache.owners[entry as usize - runtime::LOCKED - 1] = Some(id);
            }
        }
        cache.observe(&counts);
        if fine == cache.owners.len() {
            assert!(cache.wanted.is_empty() && cache.metrics.pressure > 0);
        } else {
            assert_eq!(cache.wanted.len(), cache.owners.len() - fine);
        }
        if let Some(old) = previous {
            assert!(old != image, "fine pages did not change sampled texels");
        }
        let differences = image.iter().zip(&other).filter(|(x, y)| x != y).count();
        let mismatches = feedback
            .chunks_exact(4)
            .zip(candidate.chunks_exact(4))
            .filter(|(x, y)| x != y)
            .count();
        eprintln!(
            "VT four packs fine={fine} pages={sampled} misses={expected_misses} pressure={} different_bytes={differences} different_words={mismatches}",
            cache.metrics.pressure
        );
        if image != other || feedback != candidate {
            failures.push(fine);
        }
        previous = Some(image);
    }
    assert!(
        failures.is_empty(),
        "different fixture outputs or requests at {failures:?}"
    );
}


fn city_shader(logical_layers: usize, reference: Option<bool>) -> String {
    let vt = p::with_mask(
        p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_MATERIAL_PARALLAX,
        runtime::shader,
    );
    assert!(!vt.is_empty());
    let pre = PRE.replace("CC0_MAT_LAYERS:u32=4u",
        &format!("CC0_MAT_LAYERS:u32={logical_layers}u"));
    let (head, rest) = MAIN.split_once("fn sample_chart(").unwrap();
    let (_, tail) = rest.split_once("@fragment fn fs_rtg").unwrap();
    let chart = r#"
fn sample_chart(input:Raster)->Out {
    let pos=vec2u(input.clip.xy);
    let material=pos.x/8u;
    if (material >= VT_SET_COUNT) {
        return Out(vec4f(0.),vec4f(0.),vec4f(0.));
    }
    let local=pos%vec2u(8u);
    // Unique request counts per chart, on each mip. The UV cell uses the
    // chart column, never the fetched material or source's layer.
    var vote=local.y*8u+local.x;
    if (pos.y>=8u) { vote=(pos.y-8u)%4u*8u+local.x; }
    if (input.surface==1u && vote<material) {
        return Out(vec4f(0.),vec4f(0.),vec4f(0.));
    }
    let cell=vec2f(vec2u((material*13u+5u)%32u,(material*7u+11u)%32u));
    let fine_px=vec2f(local)+vec2f(60.5);
    var level=0u;
    var uv=(cell*128.+fine_px)/VT_SIDE;
    if (pos.y>=8u) {
        level=VT_TAIL+(pos.y-8u)/4u;
        let side=VT_SIDE/exp2(f32(level));
        uv=(vec2f(vec2u(local.x+material*3u,local.y+material*5u))+.5)/side-vec2f(1.);
    }
"#;
    let sample = match reference {
        None => r#"
    let entry=vt_materials.entries[material];
    let layer=i32(entry.x);
    let step=exp2(f32(level))/VT_SIDE;
    let t=vt_tap(uv,vec2f(step,0.),vec2f(0.,step),layer);
    return Out(t.alb,vec4f(t.n,t.rough,t.ao),vec4f(t.h,t.metal,entry.y,1.));
"#.to_owned(),
        Some(fine) => format!("let resident_fine = {fine};") + r#"
    // Analytic expected source from the chart column, independent of the
    // city's material entries and physical page table. Direct BC samples
    // use the ordinary six-level tail or raw mip-zero interior.
    let source=(material*7u+3u)%VT_SET_COUNT;
    var layer=i32(source);
    var lod=f32(max(level,VT_TAIL)-VT_TAIL);
    var chart_uv=uv;
    if (level==0u && resident_fine) {
        layer+=i32(VT_SET_COUNT);
        lod=0.;
        chart_uv=fine_px/128.;
    }
    let alb=textureSampleLevel(cc0_albedo,cc0_samp,chart_uv,layer,lod);
    let n=textureSampleLevel(cc0_normal,cc0_samp,chart_uv,layer,lod).xy*2.-1.;
    let r=textureSampleLevel(cc0_rhm,cc0_samp,chart_uv,layer,lod);
    return Out(alb,vec4f(n,r.xy),vec4f(r.zw,f32(material+1u)/32.,1.));
"#,
    };
    format!("{pre}\n{vt}\n{head}{chart}{sample}\n}}\n@fragment fn fs_rtg{tail}")
}

fn compare_direct_bc(image: &[u8], reference: &[u8], pixels: usize) -> f32 {
    use eo_farshore::half::f16;
    assert_eq!(image.len(), pixels * 28);
    assert_eq!(reference.len(), image.len());
    assert_eq!(&image[pixels * 24..], &reference[pixels * 24..]);
    let mut max = 0.0f32;
    for (i, (a, b)) in image[..pixels * 24].chunks_exact(2)
        .zip(reference[..pixels * 24].chunks_exact(2)).enumerate()
    {
        let a = f16::from_bits(u16::from_le_bytes([a[0], a[1]])).to_f32();
        let b = f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
        assert!(a.is_finite() && b.is_finite());
        let difference = (a-b).abs();
        max = max.max(difference);
        assert!(difference <= 0.002, "ordinary BC mismatch at component {i}: VT={a}, direct={b}");
    }
    max
}

#[test]
fn city_real_packs_compare_feedback_and_outputs() {
    if std::env::var_os("EO_LAB_VT_CITY_FIXTURE_CACHE").is_none() {
        eprintln!("SKIP 27 real packs require private city fixtures and managed keys");
        return;
    }
    let old = ac::rough_mips();
    ac::set_rough_mips(true);
    let packs = fixture_packs::city_packs().expect("explicit city fixture");
    let options = crate::GpuOptions { backends: wgpu::Backends::METAL, ..Default::default() };
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)
        .expect("no native city fixture adapter");
    assert_eq!(ctx.info.backend, wgpu::Backend::Metal);
    let (device, queue) = (&ctx.device, &ctx.queue);
    let layout = runtime::CITY_LAYOUT;
    let mask = p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_MATERIAL_PARALLAX;
    let (logical_layers, layers) = p::with_mask(mask, || {
        let generated = crate::cc0::material_layers();
        // Optional UV0, terrain and station layers raise the atlas base.
        // Use the measured launch count if supplied; otherwise exercise
        // the real current registry with its ordinary base scan offset.
        let count = std::env::var("EO_LAB_VT_CITY_MAT_LAYERS").ok()
            .map(|s| s.parse::<usize>().expect("logical material count")).unwrap_or(generated);
        assert!(count >= ac::MATERIAL_SETS.len());
        let layers = layout.sources.iter().enumerate().map(|(set, name)| {
            let source = ac::MATERIAL_SETS.iter().position(|d| d.id == *name).unwrap();
            let layer = runtime::register(source, count);
            if count == generated {
                assert_eq!(crate::cc0::layer_of(name), Some(layer as u32));
            }
            assert_eq!(layer, count - layout.sets() + set);
            layer
        }).collect::<Vec<_>>();
        if count == generated {
            assert_eq!(crate::cc0::gpu_material_slices(), count - layout.sets() + layout.slices);
        }
        (count, layers)
    });
    let base = u32::try_from(logical_layers - layout.sets()).unwrap();
    let src = city_shader(logical_layers, None);
    let (reference_views, reference_sampler) = fixture_packs::city_reference(device, queue);
    ac::set_rough_mips(old);
    let mut atlas = fixture_packs::city_atlas(device, queue, &packs, base);
    let (width, height) = (256u32, 32u32);
    let pixels = (width * height) as usize;
    let mut previous: Option<Vec<u8>> = None;
    let at = layout.feedback() as usize;
    for fine in [false, true] {
        if fine { atlas.add_fine(queue, &packs); }
        let mut bytes = vec![0; layout.bytes() as usize];
        bytes[at..at + layout.table() as usize].copy_from_slice(bytemuck::cast_slice(&atlas.table));
        for column in 0..layout.sets() {
            let id = fixture_packs::city_set(column);
            let metadata = (column + 1) as f32 / 32.;
            bytes.extend_from_slice(bytemuck::cast_slice(&[layers[id] as f32, metadata, 0.0, 1.0]));
        }
        let render = |split| draw(device, queue, &atlas.views, &atlas.sampler, &bytes, &src, split, width, height);
        let (image, feedback) = render(false);
        let (other, candidate) = render(true);
        assert!(image == other, "all native city scan outputs with fine={fine}");
        assert!(feedback == candidate, "all city feedback with fine={fine}");
        assert_eq!(image.len(), pixels * 28);
        assert!(feedback[at..] == bytes[at..]);
        let reference_src = city_shader(logical_layers, Some(fine));
        let (reference, read_only) = draw(device, queue, &reference_views, &reference_sampler, &bytes,
            &reference_src, false, width, height);
        assert!(read_only == bytes, "ordinary reference must not write the VT table or counters");
        let max_direct_difference = compare_direct_bc(&image, &reference, pixels);
        let counts = feedback[..at].chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>();
        let mut expected_misses = 0u32;
        for material in 0..layout.sets() {
            let set = fixture_packs::city_set(material);
            let requested = &counts[set * asset::PAGES..(set + 1) * asset::PAGES];
            let page = fixture_packs::city_fine_page(material);
            let fine_votes = 128 - material as u32;
            let pin_votes = 64 - material as u32;
            assert_eq!(requested[page], fine_votes, "chart-specific page count for {}", layout.sources[set]);
            assert_eq!(requested[..asset::FINE].iter().sum::<u32>(), fine_votes);
            assert!(requested[asset::FINE..].iter().all(|&n| n == pin_votes),
                "chart-specific pinned request counts for {}", layout.sources[set]);
            if !fine { expected_misses += fine_votes; }
            if let Some(coarse) = &previous {
                let changed = (0..3).any(|plane| {
                    (0..8).any(|y| {
                        let first = (plane * pixels + y * width as usize + material * 8) * 8;
                        image[first..first + 64] != coarse[first..first + 64]
                    })
                });
                assert!(changed, "fine pages never changed sampled texels for {}", layout.sources[set]);
                // Only the mip-zero band may change when the same six pinned
                // pages are preserved and the real fine sample is admitted.
                for plane in 0..3 {
                    for y in 8..height as usize {
                        let first = (plane * pixels + y * width as usize + material * 8) * 8;
                        assert_eq!(image[first..first + 64], coarse[first..first + 64],
                            "pinned output changed for {}", layout.sources[set]);
                    }
                }
            }
        }
        assert_eq!(counts[layout.count()], expected_misses);
        assert_eq!(counts[layout.count() + 1], 0);
        eprintln!("VT city {} scans logical_layers={} base={} fine={} samples={} misses={} direct_max_err={} identical split",
            layout.sets(), logical_layers, base, fine, counts[..layout.count()].iter().sum::<u32>(),
            expected_misses, max_direct_difference);
        previous = Some(image);
    }
}
