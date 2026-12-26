use super::*;
use crate::ambient_bake::{f16_bits, f16_value};
use crate::city_bins::gpu_tests::{SIZE, city, frame, hold, materials, number, settle, step};
use crate::city_bins::traced_near::{LEAST, tests::play};
use crate::look::{self, ShaderFeatures, with_shader_features};

#[test]
fn drop_replaced_light_follows_the_last_switch() {
    let [on, off] = SWITCHES;
    assert!(accepts(on) && accepts(off) && !accepts("--city-bins"));
    assert!(!crate::facade::last_switch(&["--play".to_string()], on, off));
}

/// The toggle's 1 is the lists as before; 2 adds the special one, which keeps C.
#[test]
fn drop_replaced_light_takes_the_special_list_at_two_alone() {
    assert_eq!([last_list(1), last_list(2)], [4, 5]);
    assert_eq!((SPECIAL, OLD_LISTS, dropped(false)), (5, 6, traced_near::Dropped::Diffuse));
    let kernels = kernel(true).expect("the sort's kernels");
    assert!(kernels.contains("list > p.near_top.x ||") && kernels.contains("    near_top: vec4<u32>,\n};"));
    assert_eq!(std::mem::size_of::<Near>(), 48, "eye, porch, the last near list");
    let features = ShaderFeatures { station: true, house: true, ..play() };
    for features in [play(), features, ShaderFeatures { park_aaa: true, ..features }] {
        with_shader_features(features, || {
            let list = crate::city_bins::traced_near::tests::list_source(look::CITY_SPECIAL, false);
            let near = near_source(&list, false).expect("the special list has no line the near shader does not know");
            let old = old_source(&list, false).expect("nor the old-light one");
            assert!(near.contains("    indirect_d = vec3<f32>(0.0);\n    bounce = vec3<f32>(0.0);\n"));
            assert!(!near.contains("    indirect_s = vec3<f32>(0.0);\n    var lit"), "C stays: a reflection ray reads it");
            crate::cache_visibility_test::validate(&near);
            crate::cache_visibility_test::validate(&old);
        });
    }
}

#[test]
fn drop_replaced_light_off_leaves_every_text_as_it_was() {
    with_requested(false, || {
        assert_eq!(kernel(requested()).unwrap().as_bytes(), crate::wgsl!("../../city_bins.wgsl").as_bytes());
    });
    with_shader_features(play(), || {
        let composite = |on| with_requested(on, crate::rt_composite::shader_source);
        // the switch changes neither the composite's text nor the city's
        assert_eq!(composite(false).as_bytes(), composite(true).as_bytes());
        let list = |on| with_requested(on, || crate::city_bins::traced_near::tests::list_source(look::CITY_GENERAL, true));
        assert_eq!(list(false).as_bytes(), list(true).as_bytes());
    });
}

#[test]
fn drop_replaced_light_shaders_validate() {
    crate::cache_visibility_test::validate(&kernel(true).expect("the sort's kernels"));
    with_shader_features(play(), || {
        let src = composite_source(&crate::rt_composite::shader_source()).expect("a composite of known lines");
        crate::cache_visibility_test::validate(&src);
        assert_eq!(src.matches("@location(1) kept: vec2<f32>,").count(), 1);
        assert!(src.matches("kept.x -= ").count() > 0 && src.matches("kept.y -= ").count() > 0);
    });
}

/// What the rewritten composite takes for the old light, run from its own text: nothing of a
/// near shader's A, whose green is positive where the composite's share is not the whole.
#[test]
fn drop_replaced_light_composite_reads_no_light_in_a_near_shaders_a() {
    use crate::wgsl_cpu::{Shader, V};
    let features = ShaderFeatures { rt_gi: true, radiance_cache: true, ..play() };
    let src = with_shader_features(features, || composite_source(&crate::rt_composite::shader_source())).expect("a composite of known lines");
    let reads: Vec<&str> = src.lines().map(str::trim).filter_map(|l| {
        l.strip_prefix("var ga_rgb = ").or_else(|| l.strip_prefix("add = add + fade * (traced - ")?.strip_suffix(");"))
            .map(|r| r.trim_end_matches(';')).filter(|r| r.contains("ga."))
    }).collect();
    assert_eq!(reads.len(), 2, "the diffuse light's read and the radiance cache's: {reads:?}");
    for read in reads {
        let module = wgpu::naga::front::wgsl::parse_str(&format!("fn diffuse_read(ga: vec4<f32>) -> vec3<f32> {{ return {read}; }}")).unwrap();
        let shader = Shader::new(module);
        let of = |a: [f32; 4]| shader.call("diffuse_read", vec![V::vec(&a)]).unwrap().floats();
        assert_eq!(of([-0.7, 0.7, -0.7, 1.0]), [0.0; 3], "a part pixel: {read}");
        assert_eq!(of([-0.7, -0.7, -0.7, 1.0]), [0.0; 3], "{read}");
        assert_eq!(of([0.2, 0.3, 0.4, 1.0]), [0.2, 0.3, 0.4], "a whole shader's: {read}");
    }
}

/// The composite with the cars' mirror block and with `kept`, alone and together in either order.
#[test]
fn drop_replaced_light_and_the_mirror_compose_in_either_order() {
    use crate::rt_reflect::mirror;
    let features = ShaderFeatures { rt_reflect: true, glass_rt: true, ..play() };
    with_shader_features(features, || {
        let base = mirror::with_enabled(false, crate::rt_composite::shader_source);
        let with_mirror = |s: String| mirror::with_enabled(true, || mirror::composite(s));
        let kept = |s: &str| composite_source(s).expect("a composite of known lines");
        let mirrored = with_mirror(base.clone());
        let both = kept(&mirrored);
        let other = with_mirror(kept(&base));
        assert!(both == other, "the order of the two edits changes the text");
        for src in [&base, &mirrored, &kept(&base), &both] {
            crate::cache_visibility_test::validate(src);
        }
        assert!(mirrored.contains(mirror::COMPOSITE) && !both.contains(mirror::COMPOSITE));
        assert_eq!(both.matches("kept_part = min(mirror.a, 1.0);").count(), 1);
        assert!(both.matches(" * kept_part;").count() > 0);
        // an anchor of either that is gone is not passed over
        let unanchored = base.replace("if (fade > 0.0 && s.w > 0.0) {", "if (s.w > 0.0 && fade > 0.0) {");
        assert!(unanchored != base);
        assert!(std::panic::catch_unwind(|| mirror::with_enabled(true, || mirror::composite(unanchored.clone()))).is_err());
        assert!(composite_source(&base.replace("var add = vec3<f32>(0.0);", "var add = vec3f(0.0);")).is_none());
        assert!(mirror_block(&mirror::COMPOSITE.replace("under = vec4f(textureLoad", "under = vec4f( textureLoad")).is_none());
    });
}

/// A material's own shader, its constants built in, still has every line `traced_near` follows.
#[test]
fn drop_replaced_light_follows_the_materials_own_shaders() {
    use crate::city_bins::signature::{self, Known};
    let materials = materials();
    with_shader_features(play(), || {
        for (class, free, kind) in [(look::CITY_GENERAL, true, 5), (look::CITY_STREET, false, 6), (look::CITY_LANDMARK, false, 4), (look::CITY_SPECIAL, false, 4)] {
            let list = crate::city_bins::traced_near::tests::list_source(class, free);
            for record in 0..materials.len() {
                let src = signature::source(&list, Known { kind, record }, &materials);
                assert!(near_source(&src, free).is_some(), "{class} {record}");
            }
        }
    });
}

/// The composite's own `add` with A = C = 1 and nothing traced takes its weight off the colour,
/// and `kept` loses the same: what a line subtracts is what the table says it weighs.
#[test]
fn drop_replaced_light_weights_are_the_composites_own() {
    for (start, weight) in COMPOSITE {
        let (_, w) = weight.unwrap();
        assert!(start.contains(&format!("{w} * (")), "{start}");
    }
    let src = "    add += fade * trace_fraction * (traced - gc.rgb);\n";
    assert!(composite_source(src).is_none(), "a source without the composite's marks is refused");
    assert!(composite_source("    add = add + other * (traced - ga.rgb);\n").is_none(), "an unknown sum is refused");
}

/// Numbers through the old order (a whole shader, then the composite) and through the near
/// shader, the composite and the small pass, in half floats as the targets hold them.
#[test]
fn drop_replaced_light_adds_up_to_the_old_order() {
    let half = |v: f32| f16_value(f16_bits(v));
    let mut seed = 0x2545_f491_u32;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1 << 24) as f32
    };
    // each: (the stage's factor on the old light, the sheen's on the diffuse alone, the portal,
    // the composite's coverage of the reflection (0 skips it), the enclosure's skip)
    let stages = [
        "none", "street coat", "house coat", "house sheen", "fitted coat", "oak", "fibre sheen", "haze",
        "tunnel mouth", "portal", "rough finish", "finish skips the ray", "enclosure", "no traced diffuse", "mirror alone",
    ];
    for stage in stages {
        let mut worst = 0.0f32;
        for _ in 0..20_000 {
            let r = random();
            let t = match stage {
                "street coat" | "house coat" => 1.0 - r * 0.65,
                "fitted coat" | "oak" | "fibre sheen" | "house sheen" => 1.0 - r * 0.5,
                "haze" => 1.0 - r * 0.72,
                "tunnel mouth" => r,
                _ => 1.0,
            };
            let sheen = if stage == "house sheen" { random() * 0.4 } else { 0.0 };
            let portal = if stage == "portal" { random() } else { 1.0 };
            let coverage = match stage { "rough finish" => random(), "finish skips the ray" => 0.0, _ => 1.0 };
            let skipped = stage == "enclosure";
            let fog = 1.0 - random() * 0.3;
            let (w_d, w_s) = (if stage == "no traced diffuse" { 0.0 } else { random() }, random());
            let (base, d, s) = (random() * 4.0, random() * 2.0, random() * 2.0);
            let (traced_d, traced_s) = if skipped { (0.0, 0.0) } else { (random() * 2.0, random() * 2.0) };
            // the hook's values and the colour of a whole shader
            let (pd, ps) = (d * fog, s * fog);
            let colour = base + pd * (t + sheen) + ps * t;
            let (sd, ss) = if skipped { (0.0, 0.0) } else { (portal, portal * coverage) };
            let (a, c) = (half(pd * sd), half(ps * ss));
            // (the mirror ray alone lies over the raster's reflection by its share)
            let part = if stage == "mirror alone" { random() } else { 1.0 };
            let under = |raster: f32| raster + part * (traced_s - raster);
            let old = half(half(colour) + w_d * (traced_d - a) + w_s * (under(c) - c));
            // the near shader, the composite (a negative A or C counts as 0), the small pass
            let (t_d, t_s) = (half((t + sheen).max(LEAST)), half(t.max(LEAST)));
            let near = half(half(base) + w_d * traced_d + w_s * under(0.0));
            let (kept_d, kept_s) = (half(1.0 - w_d), half(1.0 - w_s * part));
            let add = pd * (t_d - (1.0 - kept_d) * sd) + ps * (t_s - (1.0 - kept_s) * ss);
            let new = half(near + add);
            let room = step(base + pd * 2.0 + ps * 2.0 + traced_d + traced_s);
            worst = worst.max((old - new).abs() / room);
        }
        println!("{stage}: at most {worst:.2} half-float steps");
        assert!(worst <= 2.0, "{stage}: {worst}");
    }
}

/// A list without its old-light shader keeps its whole light, and those behind it do not.
#[test]
fn drop_replaced_light_leaves_out_only_the_lists_without_a_shader() {
    let near = |reach| super::Near { top: [super::last_list(reach), 0, 0, 0], ..Default::default() };
    let landmark = 1 << 4;
    assert_eq!(near(2).without(landmark).unwrap().top, [5, landmark, 0, 0], "the special list stays near");
    assert_eq!(near(1).without(0).unwrap().top, [4, 0, 0, 0]);
    assert!(near(1).without(0b01_1111).is_none(), "no list is left");
    assert!(near(1).without(0b11_1111).is_none() && near(2).without(0b01_1111).is_some());
}

type Picture = Vec<(Vec<u8>, usize)>;

fn toggle(near: bool) {
    let all = [("city_solid", 1), ("city_bins", 1), ("drop_replaced_light", 2 * u32::from(near))];
    crate::lab::set_toggles(Some(all.map(|(k, v)| (k.to_string(), v.to_string())).into()));
}

fn half_at(picture: &(Vec<u8>, usize), pixel: usize, channel: usize) -> f32 {
    let k = 8 * pixel + 2 * channel;
    f16_value(u16::from_le_bytes([picture.0[k], picture.0[k + 1]]))
}

/// `on` against `off`: depth, colour and the G-buffer (rt_composite.rs `gbuffer_layout_full`).
fn held(name: &str, off: &Picture, on: &Picture, wrong: &mut Vec<String>) {
    assert_eq!(off.len(), on.len(), "{name}: another G-buffer");
    for (t, picture) in ["depth", "colour", "A", "B", "N", "C", "D", "K"].into_iter().enumerate() {
        if matches!(picture, "colour" | "A" | "C") {
            continue;
        }
        if off[t].0 != on[t].0 {
            let pixels = off[t].0.chunks(off[t].1).zip(on[t].0.chunks(on[t].1)).filter(|(a, b)| a != b).count();
            wrong.push(format!("{name}: {picture}: {pixels} pixels differ"));
        }
    }
    let (mut alpha, mut farthest, mut marked, mut part_pixels) = (0, 0.0f32, 0, 0);
    for p in 0..(SIZE.0 * SIZE.1) as usize {
        for t in [2, 5] {
            alpha += usize::from(half_at(&off[t], p, 3).to_bits() != half_at(&on[t], p, 3).to_bits());
        }
        marked += usize::from(half_at(&on[2], p, 0) < 0.0);
        part_pixels += usize::from(half_at(&on[2], p, 0) < 0.0 && half_at(&on[2], p, 1) > 0.0);
        for c in 0..3 {
            let (x, y) = (half_at(&off[1], p, c), half_at(&on[1], p, c));
            // a step of each part of the sum, and one of the sum
            let parts = [2, 5, 7].map(|k| half_at(&off[k], p, c).abs());
            let room = parts.map(step).iter().sum::<f32>() + step(parts.iter().sum::<f32>() + x.abs().max(y.abs()));
            let part = (x - y).abs() / room;
            farthest = if part.is_nan() { f32::INFINITY } else { farthest.max(part) };
        }
    }
    println!("  {name}: {marked} pixels drawn by near shaders, the colour off by at most {farthest:.2} of rounding, {alpha} alphas, {part_pixels} in part");
    if marked == 0 {
        wrong.push(format!("{name}: no pixel was drawn by a near shader"));
    }
    if alpha != 0 || farthest > 2.0 {
        wrong.push(format!("{name}: colour {farthest}, {alpha} alphas of A and C differ"));
    }
}

/// The same scene with and without the near shaders with traced diffuse light, plain and with
/// interior volumes and the physical materials; without that light the switch does nothing. (A
/// pixel whose share is not the whole stands in none of them: `..adds_up_to_the_old_order` has those.)
#[test]
#[ignore = "requires a ray-query GPU; builds the city's shaders three times; run it alone"]
fn drop_replaced_light_draws_the_same_picture_gpu() {
    let base = ShaderFeatures { rt_reflect: true, rt_shadows: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE };
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let mut c = city();
    // a pane before the walls, and a house far past 300 m
    let mut materials = materials();
    let pane = materials.len() as u32;
    materials.push(GpuMaterial { base: [0.5, 0.6, 0.7, 0.3], flags: F_BLEND | F_GLASS, ..GpuMaterial::vertex_colour() });
    c.add(ObjectKind::Building, pane, &[([1.6, 0.4, -3.2], [2.4, 2.0, -3.15], 0xff90_a0b0)]);
    c.add(ObjectKind::Building, 0, &[([-40.0, 0.0, -420.0], [40.0, 60.0, -400.0], 0xff40_80c0)]);
    crate::lab::keep_builders(true);
    crate::city_solid::set_on(true);
    crate::city_bins::set_on(true);
    let mut wrong = vec![];
    // a sealed room round the walls: its matt finishes are skipped by the traced reflection, so
    // those pixels are ones whose share is not the whole
    let room = InteriorVolume::from_basis([-8.0, -40.0], [1.0, 0.0], [0.0, 1.0], [16.0, 38.0], -0.6, 12.0, IV_SEAL_SUN | IV_SEAL_SKY).unwrap();
    let finishes = ShaderFeatures { rt_gi: true, interior_volumes: true, physical_materials: true, ..base };
    for (features, pictures) in [(ShaderFeatures { rt_gi: true, ..base }, 8), (base, 6), (finishes, 8)] {
        let (sealed, traced) = (features.interior_volumes, features.rt_gi);
        toggle(true);
        with_requested(true, || crate::rt_scene::with_test_ray_queries(|| with_shader_features(features, || CityClasses::with(true, || {
            let r = Renderer::from_init(&ctx, &RendererInit {
                vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
                materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
                color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
                blend_first_object: 0,
            }).unwrap();
            r.set_occlusion(true);
            if sealed {
                r.set_interior_volumes(&ctx.queue, &[room]);
            }
            r.look.set_time_of_day(13.0);
            let maps = KitUpload { res: 1, layers: vec![[vec![vec![160, 140, 110, 255]], vec![vec![128, 128, 255, 255]], vec![vec![255, 170, 0, 255]]]] };
            r.upload_kit(&ctx.queue, &maps).unwrap();
            // (the eye moves between poses: the last one is seen from a new place)
            for (name, eye, yaw, pitch, after) in [
                ("walls", Vec3::new(0.3, 1.6, 0.0), 0.0, 0.0, 8),
                ("walls, a step aside", Vec3::new(0.9, 1.7, 0.4), 0.08, 0.0, 1),
                ("above, with the far house", Vec3::new(4.0, 14.0, 4.0), 0.0, -0.2, 8),
            ] {
                let cam = Camera::new(eye, yaw, pitch, SIZE.0 as f32 / SIZE.1 as f32);
                toggle(true);
                settle(&ctx, &r, &cam);
                hold(&r, true);
                frame(&ctx, &r, &cam, after);
                let run = |near| {
                    toggle(near);
                    let picture = frame(&ctx, &r, &cam, after);
                    let s = r.drop_replaced_light_status();
                    assert_eq!(s["near_this_frame"].as_bool().unwrap_or(false), near && traced, "{name}: {s}");
                    picture
                };
                let (off, on) = (run(false), run(true));
                hold(&r, false);
                assert_eq!(off.len(), pictures, "{name}: another G-buffer");
                assert!(number(&r, "failed") == 0, "{name}: {}", r.city_bins_status());
                if traced {
                    held(name, &off, &on, &mut wrong);
                } else if off.iter().zip(&on).any(|(a, b)| a.0 != b.0) {
                    wrong.push(format!("{name}: another picture without the traced diffuse light"));
                }
            }
        }))));
    }
    crate::city_bins::set_on(false);
    crate::city_solid::set_on(false);
    crate::lab::set_toggles(None);
    crate::lab::keep_builders(false);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

use crate::authored::{F_BLEND, F_GLASS, GpuMaterial};
use crate::camera::Camera;
use crate::interior_volumes::{IV_SEAL_SKY, IV_SEAL_SUN, InteriorVolume};
use crate::scene::ObjectKind;
use crate::{CityClasses, KitUpload, Renderer, RendererInit};
use glam::Vec3;
