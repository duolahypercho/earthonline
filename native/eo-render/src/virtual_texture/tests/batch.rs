use super::*;
use crate::virtual_texture::specialization::{self, batch};
use wgpu::naga;

// Include every actual ownership rejection as well as shader permutations
// with no visibility buffer. Force a new table layout in the shared case.
#[test]
fn feedback_batch_city_shader_and_exits() {
    use crate::{look, rt_composite};
    let _lock = crate::garage_lights::SWITCHES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mask = p::PLAY_DEFAULT_MASK
        | p::BIT_VIRTUAL_TEXTURES
        | p::BIT_VT_CITY
        | p::BIT_VT_SPLIT_FEEDBACK
        | p::BIT_MATERIAL_PARALLAX;
    let check = || {
        for shadows in [false, true] {
            let mut features = production_city_features();
            features.rt_shadows = shadows;
            look::with_shader_features(features, || {
                for (class, routed) in [
                    (look::CITY_GENERAL, true),
                    (look::CITY_GENERAL, false),
                    (look::CITY_STREET, false),
                ] {
                    let s = look::volume_free(look::city_material_source(&[], class, true));
                    let s = rt_composite::ensure_rt_gbuf_wgsl(s, true, true, shadows);
                    let s = if routed {
                        crate::cluster_draw::raster::ownership::source(s)
                    } else {
                        s
                    };
                    let text = batch::writer(s);
                    specialization::check_control(&text, true, true);
                    assert_production_variant(
                        &text,
                        "batched",
                        runtime::layout().sets(),
                        crate::cc0::material_layers(),
                        Some(true),
                        false,
                    );
                    #[cfg(target_os = "macos")]
                    {
                        let m = naga::front::wgsl::parse_str(&text).unwrap();
                        let v = naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all(),
                            naga::valid::Capabilities::all(),
                        )
                        .validate(&m)
                        .unwrap();
                        let (msl, info) = naga::back::msl::write_string(
                            &m,
                            &v,
                            &naga::back::msl::Options {
                                lang_version: (2, 4),
                                ..Default::default()
                            },
                            &naga::back::msl::PipelineOptions {
                                entry_point: Some((
                                    naga::ShaderStage::Fragment,
                                    "fs_rtg".to_owned(),
                                )),
                                ..Default::default()
                            },
                        )
                        .expect("batch writer Metal translation");
                        assert!(
                            info.entry_point_names.len() == 1 && info.entry_point_names[0].is_ok(),
                            "missing Metal fragment"
                        );
                        assert!(
                            msl.contains("atomic_fetch_add_explicit"),
                            "lost material demand"
                        );
                    }
                }
            });
        }
    };
    p::with_mask(mask, check);
    p::with_mask(mask | p::BIT_VT_EXPANDED_SOURCES, || {
        runtime::with_shared_city_test(check)
    });
}

fn repeated_chart() -> String {
    // Preserve the original mixed-layer early exits, then exercise repeated
    // trilinear taps, an intervening source, UV wrapping, and discard after
    // requests but before the final shading tap.
    let src = shader();
    let at = "let t=vt_tap(uv,dx,dy,layer);";
    assert_eq!(src.matches(at).count(), 1);
    src.replace(
        at,
        r#"
        let footprint=vt_filter(dx,dy);
        for(var j=0u;j<8u;j++){
            let source=select(layer,(layer+1)%4,j==3u);
            let offset=select(0.,1./32.,j==5u);
            _=vt_pair(source,uv+vec2f(offset,0.),footprint);
        }
        if(local.x==0. && local.y==1.){discard;}
        let t=vt_tap(uv,dx,dy,layer);
    "#,
    )
}

#[test]
#[should_panic(expected = "VT discard dropped pending votes")]
fn feedback_batch_rejects_unhandled_kill() {
    let bad = batch::instrument(repeated_chart(), "_ = sample_chart(input);")
        .replace("vt_flush_runs(); discard;", "discard;");
    let module = naga::front::wgsl::parse_str(&bad).unwrap();
    batch::verify_exits(&module, "fs_feedback");
}

#[test]
#[should_panic(expected = "VT writer returned with pending votes")]
fn feedback_batch_rejects_missing_final_flush() {
    let src = batch::instrument(repeated_chart(), "_ = sample_chart(input);");
    let bad = src.replace(
        "_ = sample_chart(input); vt_flush_runs();",
        "_ = sample_chart(input);",
    );
    let module = naga::front::wgsl::parse_str(&bad).unwrap();
    batch::verify_exits(&module, "fs_feedback");
}

#[test]
#[should_panic(expected = "VT writer returned with pending votes")]
fn feedback_batch_rejects_unflushed_early_return() {
    let src = batch::instrument(repeated_chart(), "_ = sample_chart(input);");
    let bad = src.replace(
        "_ = sample_chart(input);",
        "_ = sample_chart(input); if (input.surface == 0u) { return; }",
    );
    let module = naga::front::wgsl::parse_str(&bad).unwrap();
    batch::verify_exits(&module, "fs_feedback");
}

#[test]
fn feedback_batch_four_packs_metal() {
    if std::env::var_os("EO_LAB_VT_FIXTURE_CACHE").is_none() {
        eprintln!("SKIP real packs require EO_LAB_VT_FIXTURE_CACHE");
        return;
    }
    let previous = ac::rough_mips();
    ac::set_rough_mips(true);
    let packs = fixture_packs::packs();
    ac::set_rough_mips(previous);
    let mut packs = packs.expect("verified four-pack cache");
    let options = crate::GpuOptions {
        backends: wgpu::Backends::METAL,
        ..Default::default()
    };
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)
        .expect("no Metal device");
    assert_eq!(ctx.info.backend, wgpu::Backend::Metal);
    let (d, q) = (&ctx.device, &ctx.queue);
    for dependent in [false, true] {
        let mut source = repeated_chart();
        if dependent {
            let at = "let t=vt_tap(uv,dx,dy,layer);";
            assert_eq!(source.matches(at).count(), 1);
            source = source.replace(
                at,
                r#"
            let height = vt_map(cc0_rhm,vt_pair(layer,uv,footprint)).z;
            let next_uv = uv + vec2f((height-.5)*.25,0.);
            _ = vt_pair(layer,next_uv,footprint);
            let t=vt_tap(next_uv,dx,dy,layer);
        "#,
            );
        }
        let writer = batch::instrument(source.clone(), "_ = sample_chart(input);");
        let module = naga::front::wgsl::parse_str(&writer).unwrap();
        batch::verify_exits(&module, "fs_feedback");
        let mut original = None;
        for fine in [0, 8, runtime::SLOTS - runtime::LOCKED] {
            let a = fixture_packs::atlas(d, q, &mut packs, fine);
            let mut initial = vec![0; runtime::BYTES as usize];
            let at = runtime::FEEDBACK_BYTES as usize;
            let mut prior = vec![0u32; a.table.len() + 2];
            for (id, &entry) in a.table.iter().enumerate() {
                prior[id] = 1 + (id % 11) as u32;
                if entry == 0 {
                    prior[a.table.len()] += prior[id];
                }
            }
            initial[..at].copy_from_slice(bytemuck::cast_slice(&prior));
            initial[at..at + runtime::PILOT_LAYOUT.table() as usize]
                .copy_from_slice(bytemuck::cast_slice(&a.table));
            for id in [2, 0, 3, 1] {
                initial.extend_from_slice(bytemuck::cast_slice(&[id as f32, 1.0, 0.0, 1.0]));
            }
            let render = |writer: &str| {
                super::super::fixture_draw::draw_writer(
                    d,
                    q,
                    &a.views,
                    &a.sampler,
                    &initial,
                    &source,
                    Some(writer),
                    256,
                    256,
                )
            };
            let (reference, result) = if fine == 8 {
                let result = render(&writer);
                (render(&source), result)
            } else {
                (render(&source), render(&writer))
            };
            assert!(reference.0 == result.0, "differing HDR or depth at {fine}");
            assert!(
                reference.1 == result.1,
                "differing page counts or misses at {fine}"
            );
            assert!(result.1[at..] == initial[at..], "table changed");
            let words = result.1[..at]
                .chunks_exact(4)
                .zip(&prior)
                .map(|(w, initial)| {
                    u32::from_le_bytes(w.try_into().unwrap())
                        .checked_sub(*initial)
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let (votes, tail) = words.split_at(a.table.len());
            let missed: u32 = votes
                .iter()
                .zip(&a.table)
                .filter(|(_, e)| **e == 0)
                .map(|(v, _)| v)
                .sum();
            assert!(missed > 0 && tail == [missed, 0]);
            assert!(
                votes
                    .chunks_exact(asset::PAGES)
                    .all(|s| s.iter().sum::<u32>() > 150_000)
            );
            assert!(votes.iter().filter(|&&v| v > 0).count() > runtime::SLOTS);
            if let Some(first) = &original {
                if !dependent {
                    assert!(first == votes, "fixed UV votes depend on residency");
                } else if fine == runtime::SLOTS - runtime::LOCKED {
                    assert!(
                        first != votes,
                        "height-conditioned page addresses were not exercised"
                    );
                }
            } else {
                original = Some(votes.to_vec());
            }
            assert!(
                result.0[24 * 256 * 256..]
                    .chunks_exact(4)
                    .any(|z| z == 0.75f32.to_le_bytes())
            );
            eprintln!(
                "batch VT dependent={dependent} fine={fine} votes={} misses={missed} byte-exact",
                votes.iter().sum::<u32>()
            );
        }
    }
}
