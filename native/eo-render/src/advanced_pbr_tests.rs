//! Shared glTF material rows, specialized draw pipelines and GPU response.
use crate::authored::{F_UV0_MAPS, GpuMaterial, MaterialTable};
use crate::brdf::PbrFeatures as Pbr;
use crate::look::{self, ShaderFeatures, with_shader_features};
use eo_assets::glb::{AlphaMode, CookedMaterial};
use eo_assets::material_extensions::MaterialExtensions;

#[test]
fn imported_finishes_keep_texture_layers_and_distinct_optics() {
    let g = GpuMaterial {
        base: [0.25, 0.4, 0.6, 1.],
        emissive: [0.4, 0.1, 0.3, 0.],
        layer: 17,
        flags: F_UV0_MAPS,
        ..GpuMaterial::vertex_colour()
    };
    let mut m = CookedMaterial {
        extension_maps: Vec::new(),
        extensions: MaterialExtensions {
            specular: [1.7, 0.9, 0.6, 0.8],
            finish: [1., 0.08, 0.6, -1.2],
            sheen: [0.4, 0.3, 0.2, 0.9],
            attenuation: [0.5, 0.75, 0.9, 1.8],
            optics: [1.52, 0.8, 0.01, 0.1],
            film: [0.2, 1.3, 100., 260.],
            diffuse: [0.2, 0.7, 0.8, 0.1],
            ..Default::default()
        },
        name: "paint".into(),
        base_color: g.base,
        metallic: g.params[1],
        roughness: g.params[0],
        emissive: [0.4, 0.1, 0.3],
        emissive_strength: 1.,
        alpha_mode: AlphaMode::Opaque,
        alpha_cutoff: 0.5,
        double_sided: false,
    };
    let mut table = MaterialTable::new();
    let start = table.gpu.len();
    let legacy = table.gltf("paint", g, &m);
    assert_eq!(table.gpu[legacy as usize], g);
    assert_eq!(table.gpu.len(), start + 1);
    table.gltf_materials = true;
    let a = table.gltf("paint", g, &m);
    assert_ne!(a, legacy);
    let count = table.gpu.len();
    assert_eq!(table.gltf("paint", g, &m), a);
    assert_eq!(table.gpu.len(), count);
    let parent = table.gpu[a as usize];
    assert_eq!(parent.layer, g.layer);
    assert_eq!(parent.flags, g.flags);
    assert_eq!(&parent.emissive[..3], &g.emissive[..3]);
    assert!(parent.emissive[3] < 0.);
    let i = (-parent.emissive[3]) as usize - 1;
    let [surface, volume] = [table.gpu[i], table.gpu[i + 1]];
    assert_eq!(surface.base, m.extensions.specular);
    assert_eq!(surface.emissive, m.extensions.finish);
    assert_eq!(surface.params, m.extensions.sheen);
    assert_eq!(volume.base, m.extensions.attenuation);
    assert_eq!(volume.emissive, m.extensions.optics);
    assert_eq!(volume.params, m.extensions.film);
    assert_eq!(
        [
            surface.rough_flatten,
            surface.thin_absorption,
            volume.rough_flatten,
            volume.thin_absorption
        ],
        m.extensions.diffuse
    );

    table.gltf_transmission = true;
    let pane = table.gltf("pane", g, &m);
    assert!(
        table.gpu[pane as usize].is_blend(),
        "OPAQUE transmission still needs background blending"
    );
    m.extensions.optics[0] = 1.33;
    let b = table.gltf("paint", g, &m);
    assert_ne!(b, a);
    assert_eq!(table.gpu[i + 1].emissive[0], 1.52);
    m.extensions = Default::default();
    assert_eq!(table.gltf("paint", g, &m), legacy);
    assert_eq!(table.gpu.len(), table.names.len());
}

#[test]
fn material_variants_validate_on_the_shared_draw_paths() {
    use crate::cache_visibility_test::validate;
    for (mask, base) in [
        (0, ShaderFeatures::NONE),
        (Pbr::ROUGH_DIFFUSE, ShaderFeatures::NONE),
        (Pbr::GLTF, ShaderFeatures::NONE),
        (
            Pbr::SPECULAR | Pbr::TRANSMISSION | Pbr::THIN_ONLY,
            ShaderFeatures::NONE,
        ),
        (Pbr::SPECULAR_AA, ShaderFeatures::NONE),
        (Pbr::SPECULAR | Pbr::MAPS, ShaderFeatures::NONE),
        (Pbr::LIGHTING, ShaderFeatures::NONE),
        (Pbr::ALL | Pbr::MAPS | Pbr::LIGHTING, ShaderFeatures::ALL),
        (Pbr::ALL | Pbr::MAPS, ShaderFeatures::NONE),
        (Pbr::ALL, ShaderFeatures::ALL),
    ] {
        let features = ShaderFeatures {
            pbr: Pbr(mask),
            ms_ggx: mask == Pbr::ALL,
            ..base
        };
        with_shader_features(features, || {
            validate(&look::city_shader_source());
            validate(&look::city_shader_source_blend());
            validate(&look::city_shader_source_far());
            validate(&crate::props::prop_draw_source());
            let agents = [
                super::agents_city_source(),
                super::people_shading_wgsl(),
                super::car_wgsl(),
                crate::wgsl!("agents_types.wgsl").into(),
                crate::wgsl!("agents_common.wgsl").into(),
                super::rail_variant(super::draw_source(false), false),
                look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                super::people_contact_wgsl(),
            ]
            .join("\n");
            validate(&agents);
        });
    }
}

#[test]
fn material_parallax_with_advanced_vehicle_and_city_maps() {
    crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_MATERIAL_PARALLAX, || {
        material_variants_validate_on_the_shared_draw_paths();
    });
}

#[test]
fn gpu_dielectric_fresnel_absorption_and_reciprocal_rough_diffuse() {
    let f = ShaderFeatures {
        pbr: Pbr(Pbr::ALL),
        ..ShaderFeatures::NONE
    };
    let light = with_shader_features(f, look::city_shader_source);
    let mut src = String::from("const LK_PI = 3.14159265359;\n");
    for name in [
        "pbr_oren_nayar",
        "pbr_f0",
        "pbr_slab",
        "pbr_absorption",
        "pbr_tint",
        "pbr_axis",
        "pbr_bent_normal",
        "pbr_variance",
        "lk_spec_aa_rough",
        "pbr_dispersion_ior",
        "pbr_scatter_split",
    ] {
        let body = &light[light.find(&format!("fn {name}(")).unwrap()..];
        src.push_str(&body[..body.find("\n}").unwrap() + 2]);
        src.push('\n');
    }
    src.push_str(
        r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let n = vec3f(0., 0., 1.);
    let c = f32(i) / 16.;
    let s = sqrt(max(0., 1.-c*c));
    let v = vec3f(s, 0., c);
    let l = vec3f(-0.8, 0., 0.6);
    if (id.y == 1u) {
        let slab = pbr_slab(n, v, 0.01, 1.5);
        let tint = vec4f(0.5, 0.75, 1., 0.01);
        results[2u*(17u+i)] = slab;
        results[2u*(17u+i)+1u] = vec4f(pbr_absorption(tint, slab.w), pbr_absorption(tint, 0.).x);
        return;
    }
    let dst = 2u * (17u * id.y + i);
    if (id.y == 2u) {
        // Replay a stationary pane in front of a coloured background.
        let behind = vec3f(0.7, 0.25, 0.6);
        let shine = vec3f(0.03, 0.05, 0.025);
        let through = vec3f(0.4, 0.45 + 0.45*c, 0.8);
        let previous = shine + through * behind;
        let pane = pbr_tint(through, previous, shine);
        let neutral = pbr_tint(vec3f(c), previous, shine);
        let blue = pbr_tint(vec3f(0., 0., 1.), previous, shine);
        results[dst] = vec4f(pane.rgb + pane.a * behind, pane.a);
        results[dst+1u] = vec4f(neutral.a, length(neutral.rgb - shine), blue.a, blue.b);
        return;
    }
    if (id.y == 3u) {
        let view = vec3f(0.6, 0., 0.8);
        let axis = pbr_axis(n, vec3f(1.,0.,1.), 0.);
        let rotated = pbr_axis(n, axis, 0.5 * LK_PI);
        let along = pbr_bent_normal(n, view, axis, 0., c);
        let across = pbr_bent_normal(n, view, rotated, 0., c);
        let variance = pbr_variance(c * axis, c * rotated);
        results[dst] = vec4f(along, variance);
        results[dst+1u] = vec4f(across, lk_spec_aa_rough(0.2, variance));
        return;
    }
    if (id.y == 4u) {
        let rb = pbr_dispersion_ior(1.5, c);
        let red = pbr_slab(n, v, 0.01, rb.x);
        let blue = pbr_slab(n, v, 0.01, rb.y);
        let slab = pbr_scatter_split(vec3f(1., 0.25, 0.), 0., true);
        let sheet = pbr_scatter_split(vec3f(0.), 2.*c-1., false);
        results[dst] = vec4f(rb, red.x, blue.x);
        results[dst+1u] = vec4f(slab, sheet.x);
        return;
    }
    let spec = pbr_f0(vec4f(1., 0.5, 0.25, 0.5), 1.5);
    results[2u*i] = vec4f(spec, pbr_f0(vec4f(1.), 1.).x);
    results[2u*i+1u] = vec4f(
        pbr_oren_nayar(n, v, v, 0.),
        pbr_oren_nayar(n, v, l, 0.8),
        pbr_oren_nayar(n, l, v, 0.8),
        pbr_oren_nayar(n, v, v, 0.8)
    );
}
"#,
    );
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 17, 5) else {
        return;
    };
    let (rows, rest) = rows.split_at(17);
    let (glass, rest) = rest.split_at(17);
    let (tint, rest) = rest.split_at(17);
    let (grain, scatter) = rest.split_at(17);
    for row in rows {
        assert!(row.iter().all(|x| x.is_finite() && *x >= 0.), "{row:?}");
        for (value, reference) in row.iter().zip([0.02, 0.01, 0.005, 0., 1.]) {
            assert!((value - reference).abs() < 1e-5, "{row:?}");
        }
        assert!((row[5] - row[6]).abs() < 1e-5, "{row:?}");
    }
    // At oblique incidence a rough surface returns more toward the light.
    assert!(rows[8][7] > rows[8][5]);
    assert!(rows[16][7] < 1.);

    // Snell's law fixes the lateral displacement. The reference transmittance
    // applies after one centimetre and decays exponentially on longer paths.
    for (i, row) in glass.iter().enumerate() {
        let cosine = i as f32 / 16.;
        let sine_t = (1. - cosine * cosine).sqrt() / 1.5;
        let path = 0.01 / (1. - sine_t * sine_t).sqrt();
        let expected = [
            -sine_t * path,
            0.,
            -0.01,
            path,
            0.5f32.powf(path / 0.01),
            0.75f32.powf(path / 0.01),
            1.,
            1.,
        ];
        for (value, reference) in row.iter().zip(expected) {
            assert!(
                (value - reference).abs() < 1e-5,
                "incidence cosine {cosine}: {row:?}"
            );
        }
    }

    // A flat history must keep both the background tint and the original
    // highlight. Even a fully saturated filter needs some live signal.
    for (i, row) in tint.iter().enumerate() {
        let c = i as f32 / 16.;
        let expected = [
            0.03 + 0.4 * 0.7,
            0.05 + (0.45 + 0.45 * c) * 0.25,
            0.025 + 0.8 * 0.6,
        ];
        for (value, reference) in row.iter().zip(expected) {
            assert!((value - reference).abs() < 1e-5, "pane {i}: {row:?}");
        }
        assert!(
            row[3] > 0. && (row[4] - c).abs() < 1e-5 && row[5] < 1e-5,
            "{row:?}"
        );
        assert!(
            row[6] > 0. && row[6] < 1. && row[7] > 0.025 && row[7] < expected[2],
            "{row:?}"
        );
    }

    // Rotating the grain by a quarter turn changes the reflection plane.
    // Normal variance broadens the lobe up to the same cap as temporal AA.
    for (i, row) in grain.iter().enumerate() {
        let c = i as f32 / 16.;
        let variance = (c * c).min(0.18);
        assert!(row[0].abs() < 1e-5 && row[1].abs() < 1e-5 && (row[2] - 1.).abs() < 1e-5);
        assert!(
            (row[3] - variance).abs() < 1e-5 && (row[7].powi(2) - 0.04 - variance).abs() < 1e-5
        );
        let norm = row[4..7].iter().map(|v| v * v).sum::<f32>();
        assert!((norm - 1.).abs() < 1e-5 && row[5].abs() < 1e-5, "{row:?}");
    }
    assert!(grain[0][4].abs() < 1e-5 && (grain[16][4] - 0.6).abs() < 1e-5);

    // The blue ray bends closer to the slab normal. Thin scattering splits
    // light by phase alone, while attenuation reduces thick backlighting.
    for (i, row) in scatter.iter().enumerate() {
        let c = i as f32 / 16.;
        assert!((row[1] - row[0] - c * 0.025).abs() < 1e-5, "{row:?}");
        if i == 0 || i == 16 {
            assert!((row[2] - row[3]).abs() < 1e-6);
        } else {
            assert!(row[2] < row[3], "{row:?}");
        }
        assert!((row[4] - 0.5).abs() < 1e-5 && row[4] > row[5] && row[5] > row[6]);
        assert!(row[6] < 1e-5 && (row[7] - c).abs() < 1e-5, "{row:?}");
    }
}

#[test]
fn gpu_mapped_extensions_match_linear_samples() {
    use eo_assets::material_extensions::{ExtensionMap, MapKind::*};
    use wgpu::util::DeviceExt;
    let maps: Vec<_> = [
        Specular,
        SpecularColor,
        Clearcoat,
        ClearcoatRoughness,
        ClearcoatNormal,
        Anisotropy,
        SheenColor,
        SheenRoughness,
        Transmission,
        Thickness,
        Iridescence,
        IridescenceThickness,
        DiffuseTransmission,
        DiffuseTransmissionColor,
        BaseColor,
        MetallicRoughness,
        Normal,
        Occlusion,
        Emissive,
        ScatterStrength,
        MultiscatterColor,
    ]
    .into_iter()
    .map(|kind| ExtensionMap {
        kind,
        uv_set: u32::from(matches!(
            kind,
            BaseColor
                | MetallicRoughness
                | Normal
                | Occlusion
                | Emissive
                | ScatterStrength
                | MultiscatterColor
        )),
        alpha_cutoff: if kind == BaseColor { 0.2 } else { -2. },
        width: 2,
        height: 1,
        rgba: vec![240, 80, 180, 40, 200, 112, 222, 64].into(),
        scale: [2., 1.],
        rotation: 0.,
        offset: [0.5, 0.],
        normal_scale: 0.5,
        wrap: [0, 1],
    })
    .collect();
    let mut atlas = eo_assets::extension_atlas::Atlas::default();
    let descriptors = atlas.descriptors(&maps);
    // One RGBA source sampled as both sRGB and linear data.
    assert_eq!(atlas.images.len(), 2);
    let mut rows = MaterialExtensions {
        finish: [1., 1., 1., 0.],
        optics: [1.5, 1., 1., 0.],
        sheen: [1.; 4],
        film: [1., 1.3, 100., 400.],
        diffuse: [1.; 4],
        ..Default::default()
    }
    .rows();
    rows[1].layer = -1 - descriptors.len() as i32;
    let table: Vec<_> = rows.into_iter().chain(descriptors).collect();
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP GPU material maps: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let view = crate::gltf_maps::upload(d, &ctx.queue, &atlas, false).unwrap();
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        min_filter: wgpu::FilterMode::Linear,
        mag_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let pairs = [
        [-0.5, 0.5, 0.125, 0.5],
        [1., 2., 3., 4.],
        [-2., 1., 2., -3.],
        [7., 8., -9., 10.],
        [11., -12., 13., -14.],
    ];
    let material_buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &crate::material_bytes(bytemuck::cast_slice(&table), &pairs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let make = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16 * 16,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = make(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = make(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let light = with_shader_features(ShaderFeatures::NONE, look::city_shader_source);
    let material = &light[light.find("struct Material {").unwrap()..];
    let mut src = material[..material.find('}').unwrap() + 1].to_string();
    let surface = &light[light.find("struct Surface {").unwrap()..];
    src.push_str(&surface[..surface.find('}').unwrap() + 1]);
    src.push_str(
        r#"
const PBR_COAT = true;
var<private> pbr_grain: vec3f;
var<private> pbr_scatter: vec4f;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(6) var kit_sampler: sampler;
"#,
    );
    src.push_str(crate::wgsl!("gltf_uv_pair.wgsl"));
    src.push_str(crate::wgsl!("gltf_maps.wgsl"));
    src.push_str(
        r#"
@compute @workgroup_size(1)
fn evaluate() {
    var a = materials[0];
    var b = materials[1];
    var n = vec3f(0.,0.,1.);
    let uv = pbr_uv_pair(0u);
    pbr_coordinates(uv.xy, vec2f(0.01,0.), vec2f(0.,0.01), vec3f(1.,0.,0.), vec3f(0.,1.,0.));
    pbr_second_uv(uv.zw, vec2f(0.01,0.), vec2f(0.,0.01));
    pbr_scatter = vec4f(1.);
    pbr_apply_maps(1u, &a, &b, &n);
    results[0] = a.base;
    results[1] = a.emissive;
    results[2] = a.params;
    results[3] = b.emissive;
    results[4] = b.params;
    results[5] = vec4f(a.rough_flatten, a.thin_absorption, b.rough_flatten, b.thin_absorption);
    results[6] = vec4f(n, 1.);
    results[7] = textureSampleLevel(pbr_maps, kit_sampler, vec2f(0.5), 1, 1.);
    var s: Surface;
    s.n = vec3f(0.,0.,1.);
    s.albedo = vec3f(0.5);
    s.alpha = 0.9;
    s.rough = 0.75;
    s.metal = 0.25;
    s.ao = 0.5;
    var m: Material;
    m.base = vec4f(1.);
    m.emissive = vec4f(2.,3.,4.,0.);
    let visible = pbr_core(1u, &s, &m);
    results[8] = vec4f(s.albedo, s.alpha);
    results[9] = vec4f(s.n, select(0., 1., visible));
    let scatter = pbr_scatter;
    var c = materials[0];
    var d = materials[1];
    pbr_apply_maps(1u, &c, &d, &n);
    results[10] = vec4f(m.emissive.rgb, d.emissive.y);
    m.base.a = 0.5;
    let masked = !pbr_core(1u, &s, &m);
    results[11] = vec4f(s.rough, s.metal, s.ao, select(0., 1., masked));
    results[12] = scatter;
    results[13] = pbr_uv_pair(2u);
    results[14] = pbr_uv_pair(3u);
    results[15] = pbr_uv_pair(4u);
}
"#,
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("evaluate"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: material_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 42,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, 16 * 16);
    ctx.queue.submit([enc.finish()]);
    let got: Vec<[f32; 4]> =
        bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
    let [r, g, b, a] = maps[0].sample([-0.5, 0.5]);
    let colour = maps[1].sample([-0.5, 0.5]);
    let normal = glam::Vec3::new(r - 0.5, g - 0.5, b * 2. - 1.).normalize();
    let [cr, cg, cb, ca] = maps[14].sample([0.125, 0.5]);
    let [mr, mg, mb, _] = maps[15].sample([0.125, 0.5]);
    let bumped = glam::Vec3::new(mr - 0.5, mg - 0.5, mb * 2. - 1.).normalize();
    let expected = [
        colour,
        [r, g, b, (g - 0.5).atan2(r - 0.5)],
        colour,
        [1.5, r, g, 0.],
        [r, 1.3, 100., 100. + 300. * g],
        [colour[0], colour[1], colour[2], a],
        normal.extend(1.).to_array(),
        colour,
        [cr * 0.5, cg * 0.5, cb * 0.5, 1.],
        bumped.extend(1.).to_array(),
        [2. * cr, 3. * cg, 4. * cb, r * (1. - 0.25 * mb)],
        [0.75 * mg, 0.25 * mb, 0.25 * (1. + mr), 1.],
        [cr, cg, cb, ca],
        pairs[2],
        pairs[3],
        pairs[4],
    ];
    assert_eq!(got.len(), expected.len());
    for (actual, reference) in got.iter().zip(expected) {
        for (x, y) in actual.iter().zip(reference) {
            assert!(
                (x - y).abs() < 0.002 * y.abs().max(1.),
                "{actual:?} != {reference:?}"
            );
        }
    }
}

#[test]
fn specialize_for_loaded_materials_only() {
    let requested = Pbr(Pbr::ALL);
    let mut t = MaterialTable::new();
    t.gltf_materials = true;
    t.gltf_transmission = true;
    let mut m = CookedMaterial {
        name: "pane".into(),
        base_color: [1.; 4],
        metallic: 0.,
        roughness: 0.1,
        emissive: [0.; 3],
        emissive_strength: 1.,
        alpha_mode: AlphaMode::Opaque,
        alpha_cutoff: 0.5,
        double_sided: false,
        extensions: Default::default(),
        extension_maps: Vec::new(),
    };
    let g = GpuMaterial::vertex_colour();
    t.gltf("ordinary", g, &m);
    assert_eq!(
        requested.for_table(&t.gpu),
        Pbr(Pbr::ROUGH_DIFFUSE | Pbr::SPECULAR_AA)
    );
    m.extensions.optics = [1.6, 0.9, 0., 0.];
    t.gltf("thin", g, &m);
    assert_eq!(
        requested.for_table(&t.gpu),
        Pbr(Pbr::ROUGH_DIFFUSE
            | Pbr::SPECULAR_AA
            | Pbr::SPECULAR
            | Pbr::TRANSMISSION
            | Pbr::THIN_ONLY)
    );
    m.extensions.optics = [1.6, 0.9, 0.01, 0.1];
    m.extensions.finish = [1., 0.05, 0.2, -1.];
    m.extensions.sheen = [0.1; 4];
    m.extensions.film[0] = 0.2;
    m.extensions.diffuse[3] = 1.;
    m.extensions.scatter[3] = 0.3;
    t.gltf("solid", g, &m);
    assert_eq!(requested.for_table(&t.gpu), requested);
    let disabled = Pbr(Pbr::ALL & !Pbr::ANISOTROPY);
    assert_eq!(disabled.for_table(&t.gpu), disabled);
}

/// The city has no shipped thick pane with a second UV set. Exercise the
/// native GLB reader and the actual material registration path together.
#[test]
fn imported_two_uv_glass_preserves_render_inputs() {
    use eo_assets::material_extensions::MapKind;
    use serde_json::json;
    let mut bin = Vec::new();
    for value in [
        0_f32, 0., 0., 1., 0., 0., 0., 1., 0., -1.5, 2., 0., 1., 1., 0., 0.25, 0.5, 0.75, 0.5,
        0.25, 0.75,
    ] {
        bin.extend(value.to_le_bytes());
    }
    let offset = bin.len();
    {
        let mut png = png::Encoder::new(&mut bin, 1, 1);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        png.write_header()
            .unwrap()
            .write_image_data(&[204, 128, 102, 200])
            .unwrap();
    }
    let doc = json!({
        "asset":{"version":"2.0"}, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
        "buffers":[{"byteLength":bin.len()}],
        "bufferViews":[{"buffer":0,"byteLength":offset},{"buffer":0,"byteOffset":offset,"byteLength":bin.len()-offset}],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
            {"bufferView":0,"byteOffset":36,"componentType":5126,"count":3,"type":"VEC2"},
            {"bufferView":0,"byteOffset":60,"componentType":5126,"count":3,"type":"VEC2"}
        ],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1,"TEXCOORD_1":2},"material":0}]}],
        "images":[{"bufferView":1,"mimeType":"image/png"}],"textures":[{"source":0}],
        "extensionsUsed":["KHR_materials_transmission","KHR_materials_volume","KHR_materials_dispersion","KHR_materials_scatter"],
        "materials":[{"name":"test:glass","pbrMetallicRoughness":{
            "baseColorTexture":{"index":0}, "metallicFactor":0.0
        },"extensions":{
            "KHR_materials_transmission":{"transmissionFactor":0.85},
            "KHR_materials_volume":{"thicknessFactor":0.02,"thicknessTexture":{"index":0,"texCoord":1},
                                    "attenuationDistance":0.1,"attenuationColor":[0.6,0.8,0.9]},
            "KHR_materials_dispersion":{"dispersion":0.05},
            "KHR_materials_scatter":{"scatterStrengthFactor":0.2,"scatterAnisotropy":-0.15}
        }}]
    });
    let bytes = gltf::binary::Glb {
        header: gltf::binary::Header {
            magic: *b"glTF",
            version: 2,
            length: 0,
        },
        json: serde_json::to_vec(&doc).unwrap().into(),
        bin: Some(bin.into()),
    }
    .to_vec()
    .unwrap();
    let model = eo_assets::glb::cook_glb(&bytes).unwrap();
    let kit = eo_assets::kit::KitLibrary::load().unwrap();
    // A texture-driven dielectric must still reach the blend pass when the
    // scalar metalness is one. A solid untextured metal must remain opaque.
    let mut mixed = model.materials[0].clone();
    mixed.name = "mixed".into();
    mixed.metallic = 1.;
    let mut reg = MaterialTable::new();
    reg.gltf_materials = true;
    reg.gltf_transmission = true;
    let metal = reg.resolve(&kit, &mixed);
    assert!(!reg.gpu[metal as usize].is_blend());
    let mut orm = mixed.extension_maps[0].clone();
    orm.kind = MapKind::MetallicRoughness;
    mixed.extension_maps.push(orm);
    let composite = reg.resolve(&kit, &mixed);
    assert!(reg.gpu[composite as usize].is_blend());
    for factors_only in [true, false] {
        let mut t = MaterialTable::new();
        t.gltf_materials = true;
        t.gltf_transmission = true;
        t.gltf_factors_only = factors_only;
        t.register_gltf_uvs(&model).unwrap();
        let parent = t.resolve(&kit, &model.materials[0]) as usize;
        assert!(t.gpu[parent].is_blend());
        let pbr = Pbr(Pbr::ALL).for_table(&t.gpu);
        assert!(pbr.has(Pbr::DISPERSION) && pbr.has(Pbr::SUBSURFACE) && !pbr.has(Pbr::THIN_ONLY));
        assert_eq!(t.uses_gltf_uv0(parent), !factors_only);
        let record = (-t.gpu[parent].emissive[3]) as usize;
        assert_eq!(t.gpu[record].emissive, [1.5, 0.85, 0.02, 0.05]);
        assert_eq!(t.gpu[parent - 1].base, [1., 1., 1., 0.2]);
        assert_eq!(t.gpu[parent - 1].emissive[0], -0.15);
        if factors_only {
            assert!(t.gltf_maps.is_empty() && t.gltf_maps.uv_pairs.is_empty());
            continue;
        }
        let slot = t.packed_gltf_uv(&model, 0);
        assert_eq!(slot & 0xfc00_0000, 0x7c00_0000);
        assert_eq!(
            t.gltf_maps.uv_pairs[(slot & 0x03ff_ffff) as usize],
            [-1.5, 2., 0.25, 0.5]
        );
        let slots = &t.gpu[record + 1..parent - 1];
        assert_eq!(slots.len(), 2);
        for (kind, uv_set, srgb) in [
            (MapKind::Thickness, 1., false),
            (MapKind::BaseColor, 0., true),
        ] {
            let map = slots
                .iter()
                .find(|m| m.emissive[3] == kind as u32 as f32)
                .unwrap();
            assert_eq!(map.params[3], uv_set);
            assert_eq!(t.gltf_maps.images[map.params[0] as usize].srgb, srgb);
        }
    }
}
