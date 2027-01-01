//! Real scanned pages on the native GPU, independent of the camera.
//! This fixture checks correctness. Frame timing uses the playable engine.
use super::{fixture_draw::draw, fixture_packs};
use crate::{pbr_pipeline as p, virtual_texture as runtime};
use eo_assets::{cc0 as ac, virtual_texture as asset};

#[path = "batch.rs"]
mod batch;

#[path = "instance_draw.rs"]
mod instance_draw;

#[path = "rest.rs"]
mod rest;

#[path = "city_bins.rs"]
mod city_bins;

#[path = "visible.rs"]
mod visible;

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


/// The same source composition as the native opaque city recipe, including
/// volume-free lists, the G-buffer and the optional Nanite ownership route.
fn production_city_source(class: u32, free: bool, routed: bool) -> String {
    use crate::{look, rt_composite};

    let src = look::city_material_source(&[], class, true);
    let src = if free { look::volume_free(src) } else { src };
    let src = rt_composite::ensure_rt_gbuf_wgsl(src, true, true, false);
    if routed {
        crate::cluster_draw::raster::ownership::class_source(src, class)
    } else {
        src
    }
}

fn production_city_features() -> crate::look::ShaderFeatures {
    crate::look::ShaderFeatures {
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: false,
        virtual_shadow_maps: true,
        street_pbr: true,
        ..crate::look::ShaderFeatures::ALL
    }
}

fn assert_production_variant(
    src: &str,
    label: &str,
    sets: usize,
    logical_layers: usize,
    variant: Option<bool>,
    coverage: bool,
) {
    use wgpu::naga;
    use naga::valid::GlobalUse;

    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));

    let constant = |name: &str, expected: naga::Literal| {
        let (_, c) = module.constants.iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("{label}: missing {name}"));
        assert_eq!(
            module.global_expressions[c.init],
            naga::Expression::Literal(expected),
            "{label}: {name}"
        );
    };
    constant("CC0_MAT_LAYERS", naga::Literal::U32(logical_layers as u32));
    if sets != 0 {
        let layout = runtime::layout();
        assert_eq!(layout.sets(), sets);
        constant("VT_SET_COUNT", naga::Literal::U32(sets as u32));
        constant("VT_COUNT", naga::Literal::U32((sets * asset::PAGES) as u32));
        constant("VT_BASE", naga::Literal::I32((logical_layers - sets) as i32));
        for (i, id) in layout.sources.iter().enumerate() {
            let layer = logical_layers - sets + i;
            assert_eq!(crate::cc0::layer_of(id), Some(layer as u32), "{label}: {id}");
            constant(
                &format!("CC0_L_{}", id.to_uppercase()),
                naga::Literal::I32(layer as i32),
            );
        }
    } else {
        assert!(!module.constants.iter().any(|(_, c)| c.name.as_deref() == Some("VT_SET_COUNT")));
        for (layer, set) in ac::MATERIAL_SETS.iter().enumerate() {
            constant(
                &format!("CC0_L_{}", set.id.to_uppercase()),
                naga::Literal::I32(layer as i32),
            );
        }
    }

    let mut bindings = module.global_variables.iter()
        .filter(|(_, v)| v.binding.is_some_and(|b| b.group == 0 && b.binding == 21));
    let (material, global) = bindings.next().expect("city material binding");
    assert!(bindings.next().is_none(), "{label}: duplicate material binding");
    let access = if sets == 0 {
        assert_eq!(global.name.as_deref(), Some("cc0_mats"));
        naga::StorageAccess::LOAD
    } else {
        assert_eq!(global.name.as_deref(), Some("vt_materials"));
        let naga::TypeInner::Struct { members, .. } = &module.types[global.ty].inner else {
            panic!("{label}: missing VT material table");
        };
        assert_eq!(members[1].offset as u64, runtime::layout().feedback());
        assert_eq!(members[2].offset as u64, runtime::layout().bytes());
        naga::StorageAccess::LOAD | naga::StorageAccess::STORE
    };
    assert_eq!(global.space, naga::AddressSpace::Storage { access });

    let vs = module.entry_points.iter()
        .position(|e| e.name == "vs" && e.stage == naga::ShaderStage::Vertex)
        .expect("city vertex entry");
    assert!(info.get_entry_point(vs)[material].is_empty(), "{label}: vertex samples materials");
    let (fs, entry) = module.entry_points.iter().enumerate()
        .find(|(_, e)| e.name == "fs_rtg" && e.stage == naga::ShaderStage::Fragment)
        .expect("city G-buffer entry");
    let uses = info.get_entry_point(fs);
    let writes = sets != 0 && variant != Some(false);
    assert!(uses[material].contains(GlobalUse::READ), "{label}: no material reads");
    assert_eq!(uses[material].contains(GlobalUse::WRITE), writes, "{label}: feedback access");
    for (h, v) in module.global_variables.iter() {
        if v.binding.is_some() && h != material {
            assert!(!uses[h].intersects(GlobalUse::WRITE | GlobalUse::ATOMIC),
                "{label}: unexpected shared write {:?}", v.binding);
        }
    }

    // Color + diffuse/reflective G-buffer MRTs, with a trailing integer
    // face-key attachment for coverage. The feedback entry exports none.
    if variant == Some(true) {
        assert!(entry.function.result.is_none(), "{label}: writer has output");
    } else {
        let result = entry.function.result.as_ref().expect("city fragment output");
        let naga::TypeInner::Struct { members, .. } = &module.types[result.ty].inner else {
            panic!("{label}: expected G-buffer MRT struct");
        };
        assert_eq!(members.len(), 6 + usize::from(coverage), "{label}");
        for (slot, member) in members.iter().enumerate() {
            assert!(matches!(member.binding.as_ref(), Some(naga::Binding::Location { location, .. }) if *location as usize == slot),
                "{label}: MRT location {slot}");
            if coverage && slot == 6 {
                assert!(matches!(module.types[member.ty].inner, naga::TypeInner::Scalar(naga::Scalar::U32)));
            } else {
                assert!(matches!(module.types[member.ty].inner,
                    naga::TypeInner::Vector { size: naga::VectorSize::Quad, scalar: naga::Scalar::F32 }));
            }
        }
    }
}

#[test]
fn production_city_vt_split_shader_matrix() {
    use crate::{city_probe::shaded, look, virtual_texture::specialization};

    // Other renderer tests may temporarily register optional material
    // layers. Use the same registry lock and the generated layer count.
    let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let original_mask =
        p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_MATERIAL_PARALLAX;
    let split_mask = original_mask | p::BIT_VT_SPLIT_FEEDBACK;
    p::with_mask(split_mask, || {
        assert!(runtime::enabled(), "city VT requires the native 4K registry");
        assert_eq!(runtime::layout().sets(), 27);
        let logical_layers = crate::cc0::material_layers();
        assert!(logical_layers >= ac::MATERIAL_SETS.len() + 1);
        assert_eq!(crate::cc0::gpu_material_slices(), logical_layers - 27 + runtime::CITY_LAYOUT.slices);

        look::with_shader_features(production_city_features(), || {
            // All seven compiled production pipelines, including the
            // street-near original that is excluded from split submission.
            for (class, free) in [
                (look::CITY_GENERAL, true),
                (look::CITY_GENERAL, false),
                (look::CITY_STREET, true),
                (look::CITY_STREET, false),
                (look::CITY_LANDMARK, false),
                (look::CITY_SPECIAL, false),
                (look::CITY_GLASS, false),
            ] {
                let routed = crate::live_game::owns_camera_faces(class, look::shader_features().park_aaa);
                let src = production_city_source(class, free, routed);
                // Removing the split switch preserves the combined shader.
                assert_eq!(src, p::with_mask(original_mask, || production_city_source(class, free, routed)));
                for variant in [None, Some(false), Some(true)] {
                    let text = match variant {
                        None => src.clone(),
                        Some(false) => specialization::no_feedback(src.clone()),
                        Some(true) => specialization::feedback_only(src.clone()),
                    };
                    let label = format!("class {class} free={free} writer={variant:?}");
                    assert_production_variant(&text, &label, 27, logical_layers, variant, false);
                    // The face-key variant is used only for color-producing
                    // stages. The writer retains its empty output.
                    if variant != Some(true) {
                        let tagged = shaded::source(&text, 6, routed);
                        assert_production_variant(
                            &tagged, &format!("{label} coverage"), 27, logical_layers, variant, true,
                        );
                    }
                }
            }
        });
    });
}

#[test]
fn production_city_vt_shader_registry_rollback() {
    use crate::look;

    let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let base = p::PLAY_DEFAULT_MASK | p::BIT_MATERIAL_PARALLAX | p::BIT_VT_SPLIT_FEEDBACK;
    // Keep the split request present. The city kill switch falls back to
    // the four-pilot registry, and the VT master kill switch restores the
    // ordinary CC0 material binding even when the city option is present.
    for (mask, sets) in [
        (base | p::BIT_VIRTUAL_TEXTURES, 4),
        (base | p::BIT_VT_CITY, 0),
    ] {
        p::with_mask(mask, || {
            assert_eq!(runtime::enabled(), sets != 0);
            let count = crate::cc0::material_layers();
            let expected_slices = if sets == 0 { count } else { count - sets + runtime::layout().slices };
            assert_eq!(crate::cc0::gpu_material_slices(), expected_slices);
            look::with_shader_features(production_city_features(), || {
                for class in [look::CITY_GENERAL, look::CITY_STREET] {
                    let routed = class == look::CITY_GENERAL;
                    let src = production_city_source(class, true, routed);
                    assert_production_variant(
                        &src, &format!("rollback sets={sets} class={class}"), sets, count, None, false,
                    );
                }
            });
        });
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
    // Reconstruct each channel through the independent single-map filter.
    // This chart includes anisotropic footprints, negative UVs and fractional
    // LODs, where integer-level fetches alone cannot establish equivalence.
    let separate = src.replace("let t=vt_tap(uv,dx,dy,layer);", r#"
        let f = vt_filter(dx,dy);
        let lo = vt_lookup(layer,uv,u32(f.lod));
        var hi = lo;
        if (fract(f.lod) > 0.) { hi = vt_lookup(layer,uv,u32(ceil(f.lod))); }
        let pair = VtPair(lo,hi,f);
        let a = vt_map(cc0_albedo,pair);
        let n = vt_map(cc0_normal,pair).xy * 2. - 1.;
        let r = vt_map(cc0_rhm,pair);
        let t = Cc0Tap(a,n,r.x,r.y,r.z,r.w);
    "#);
    assert_ne!(src, separate, "independent chart was not installed");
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
        let (reference, requests) = draw(
            device, queue, &a.views, &a.sampler, &bytes, &separate, false, 256, 256,
        );
        assert!(reference == image, "single-map and shared footprints differ at {fine} fine pages");
        assert!(requests == feedback, "single-map and shared feedback differ at {fine} fine pages");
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
