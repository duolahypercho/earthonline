//! GPU probes of the opt-in surface treatments.
use crate::look::{self, ShaderFeatures};

#[test]
fn patina_response_compiles_only_in_opt_in_surface_pass() {
    for global_patina in [false, true] {
        look::with_shader_features(ShaderFeatures { global_patina, ..ShaderFeatures::NONE }, || {
            let src = look::city_shader_source();
            let shader = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            assert_eq!(shader.functions.iter().any(|(_, f)| f.name.as_deref() == Some("cc0_conductor_response")), global_patina);
            assert!(!look::city_shader_source_far().contains("fn cc0_conductor_response("));
        });
    }
}

fn probe(src: String, count: u64) -> Option<Vec<[f32; 4]>> {
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP patina GPU: {e}");
            return None;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("patina"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("check_patina"), compilation_options: Default::default(), cache: None,
    });
    let size = count * 16;
    let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([enc.finish()]);
    let got: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
    Some(got)
}

fn wgsl_fn(src: &str, name: &str) -> String {
    let start = src.find(&format!("fn {name}(")).unwrap();
    let end = src[start..].find("\n}").unwrap() + start + 2;
    src[start..end].to_string() + "\n"
}

#[test]
fn kit_wall_datum_scanned_drips_follow_floor_and_fade_on_skirt_gpu() {
    let cc0 = crate::wgsl!("cc0.wgsl");
    let src = wgsl_fn(cc0, "kit_wall_levels")
        + &wgsl_fn(cc0, "wall_drip_band")
        + r#"
@group(0) @binding(0) var<storage, read_write> samples: array<vec4f, 3>;
@compute @workgroup_size(3)
fn check_patina(@builtin(local_invocation_index) i: u32) {
    let ground = array<f32, 3>(17., 20., 22.);
    let levels = kit_wall_levels(20., ground[i], true);
    samples[i] = vec4f(wall_drip_band(23.65 - levels.x), wall_drip_band(25.65 - levels.x),
                       wall_drip_band(16.35 - levels.x), max(22.1 - levels.y, 0.));
}
"#;
    let Some(samples) = probe(src, 3) else { return };
    for (row, above_ground) in samples.iter().zip([5.1, 2.1, 0.1]) {
        assert!(row[0] > 0.88 && row[1] == 0.);
        assert_eq!(row[2], 0., "drip repeated down foundation");
        assert!((row[3] - above_ground).abs() < 1e-5);
    }
}

#[test]
fn kit_wall_datum_upper_runoff_tapers_without_folding_the_scan_gpu() {
    let cc0 = crate::wgsl!("cc0.wgsl");
    let src = wgsl_fn(cc0, "wall_drip_band")
        + &wgsl_fn(cc0, "wall_drip_opacity")
        + r#"
@group(0) @binding(0) var<storage, read_write> samples: array<vec4f, 32>;
@compute @workgroup_size(32)
fn check_patina(@builtin(local_invocation_index) i: u32) {
    // The 262740297 rear wall, plus skirt and non-kit controls. Cross each
    // seam with the same scanned alpha. The chart must keep its direction.
    let floor_y = 87.822746;
    let level = array<f32, 4>(0., 1., 2., 3.)[i / 8u];
    let delta = array<f32, 8>(-.001, .001, .0875, .175, .2625, .35, .70, 2.)[i % 8u];
    let h = (floor_y + (level * 3.65 - .35) + delta) - floor_y;
    let b = wall_drip_band(h);
    samples[i] = vec4f(b, wall_drip_opacity(h, b, true), wall_drip_opacity(h, b, false),
                       clamp(1. - b, .02, .98));
}
"#;
    let Some(samples) = probe(src, 32) else { return };
    for (level, s) in samples.chunks_exact(8).enumerate() {
        assert!(s.iter().all(|v| v[2] == v[0] && v[1] >= 0. && v[1] <= v[0]));
        assert!(s[0][1] == 0. && s[1][1] < 0.0001, "abrupt onset at {level}: {s:?}");
        assert!(s[1..=5].windows(2).all(|w| w[0][1] < w[1][1]));
        assert!(s[5][1] > 0.88 && s[6][1] == s[6][0] && s[7][1] == 0.);
        if level == 0 {
            assert!(s.iter().all(|v| v[0] == v[1]), "foundation fade changed");
        } else {
            assert!(s[1][0] > 0.99 && s[1..].windows(2).all(|w| w[0][3] <= w[1][3]));
        }
    }
}

#[test]
fn kit_wall_datum_ground_contact_and_storey_height_gpu() {
    let age = crate::wgsl!("age_model.wgsl");
    let src = wgsl_fn(crate::wgsl!("cc0.wgsl"), "kit_wall_levels")
        + &wgsl_fn(age, "age_wall_heights")
        + &wgsl_fn(age, "age_moss_falloff")
        + r#"
@group(0) @binding(0) var<storage, read_write> samples: array<vec4f, 5>;
@compute @workgroup_size(5)
fn check_patina(@builtin(local_invocation_index) i: u32) {
    let terrain = array<f32, 5>(17., 20., 22., 17., -80.);
    let level = kit_wall_levels(20., terrain[i], i != 3u);
    let a = age_wall_heights(24., level);
    let b = age_wall_heights(19., level);
    samples[i] = vec4f(a, age_moss_falloff(b.y), age_moss_falloff(age_wall_heights(terrain[i], level).y));
}
"#;
    let Some(samples) = probe(src, 5) else { return };
    for (row, above_ground) in samples.iter().zip([7., 4., 2., 4., 4.]) {
        assert_eq!(row[0], 4.);
        assert_eq!(row[1], above_ground);
        assert!((row[3] - 1.).abs() < 1e-5);
    }
    assert!(samples[0][2] < 0.01, "exposed skirt two metres above ground is damp");
    assert!(samples[1][2] > 0.99);
}

#[test]
fn palace_earth_bed_keeps_green_in_the_blades() {
    let turf = crate::wgsl!("palace_turf.wgsl");
    let luma = crate::wgsl!("cc0.wgsl").lines().find(|l| l.starts_with("const CC0_LUMA:")).unwrap();
    let src = format!("{luma}\n")
        + &wgsl_fn(turf, "palace_earth_bed")
        + &wgsl_fn(turf, "palace_turf_albedo")
        + &wgsl_fn(turf, "palace_living_leaf")
        + r#"
@group(0) @binding(0) var<storage, read_write> samples: array<vec4f, 48>;
@compute @workgroup_size(12)
fn check_patina(@builtin(local_invocation_index) i: u32) {
    let east = f32((i / 3u) % 2u);
    let wear = select(0., 1., i % 3u == 2u);
    let soil = select(0., 1., i % 3u != 0u);
    // Try an extreme green scan as well as a mean texel for both materials.
    let texel = select(vec3f(1.), vec3f(0.08, 1.3, 0.04), i >= 6u);
    let base = palace_earth_bed(east, 0.5, wear, soil, texel, texel);
    let leaf = palace_living_leaf(east, 0., 1., 0.5);
    samples[4u*i] = vec4f(base, 1.);
    samples[4u*i+1u] = vec4f(palace_turf_albedo(base, leaf, 9.5, 0., 1.), 1.);
    samples[4u*i+2u] = vec4f(palace_turf_albedo(base, leaf, 44., 1., 1.), 1.);
    samples[4u*i+3u] = vec4f(palace_turf_albedo(base, leaf, 44., 0., 1.), 1.);
}
"#;
    let Some(got) = probe(src, 48) else { return };
    for (i, row) in got.chunks_exact(4).enumerate() {
        let [r, g, b, _] = row[0];
        assert!(1.0 >= r && r > g && g > b && b > 0., "soil or straw {i} lost its warm hue: {row:?}");
        assert_eq!(row[1], row[0], "fully resolved blades stained the ground");
        assert_eq!(row[2], row[0], "bare soil turned green at a distance");
        assert_ne!(row[3], row[0], "missing distant foliage");
    }
    for site in [0, 12] {
        assert!(got[site + 8][0] > got[site + 4][0], "worn dust should be lighter than loam");
    }
}

#[test]
fn patina_response_gpu_bounds_f0_and_separates_grain_from_wear() {
    // Copper from eo-app shader_lab.rs and a bright metal with a scan overshoot.
    let src = wgsl_fn(crate::wgsl!("cc0.wgsl"), "cc0_conductor_response") + r#"
@group(0) @binding(0) var<storage, read_write> samples: array<vec4f, 7>;
@compute @workgroup_size(1)
fn check_patina() {
    let copper = vec3f(0.95, 0.48, 0.19);
    samples[0] = cc0_conductor_response(copper, 0.19, 0, 0, 0, 0);
    samples[1] = cc0_conductor_response(copper, 0.19, 0.36, 0, 0, 0);
    samples[2] = cc0_conductor_response(copper, 0.19, -0.36, 0, 0, 0);
    samples[3] = cc0_conductor_response(copper, 0.19, 0, 0, 1, 0);
    samples[4] = cc0_conductor_response(copper, 0.19, 0, -0.5, 0, 0);
    samples[5] = cc0_conductor_response(copper, 0.19, 0, 0, 0, 1);
    samples[6] = cc0_conductor_response(vec3f(1.2, 1.0, 0.6), 0.95, 0.36, 0.5, 1, 1);
}
"#;
    let Some(got) = probe(src, 7) else { return };
    assert!(got.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
    let clean = got[0];
    for (v, expected) in clean.into_iter().zip([0.95, 0.48, 0.19, 0.19]) {
        assert!((v - expected).abs() < 1e-6);
    }
    assert_eq!(&got[1][..3], &clean[..3]);
    assert_eq!(&got[2][..3], &clean[..3]);
    assert!(got[2][3] < clean[3] && clean[3] < got[1][3]);
    for worn in &got[3..6] {
        assert!(worn[3] > clean[3] && (0..3).all(|i| worn[i] < clean[i]));
        assert!((worn[0] * clean[2] - worn[2] * clean[0]).abs() < 1e-6, "hue shifted");
    }
    assert!((got[6][0] - 2.0 * got[6][2]).abs() < 1e-6);
}

#[test]
fn patina_response_sign_wear_runs_downward_and_respects_mast_arm_artwork() {
    // The production props base always folds SF_AAA_DETAIL out. Check the
    // ordinary variant and exercise its actual plate masks on the GPU.
    let props = look::with_shader_features(ShaderFeatures::NONE, crate::props::prop_draw_source);
    wgpu::naga::front::wgsl::parse_str(&props).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&props)));
    let src = ["st_hash", "st_noise", "pr_face_uv", "pr_sign_wear"].into_iter()
        .map(|name| wgsl_fn(&props, name)).collect::<String>() + r#"
@group(0) @binding(0) var<storage, read_write> samples: array<vec4f, 6>;
@compute @workgroup_size(1)
fn check_patina() {
    let south = vec2f(0.0, 1.0);
    let above = vec3f(0.0, 0.42, 0.0);
    let below = vec3f(0.0, 0.30, 0.0);
    samples[0] = pr_sign_wear(above, south, 1.0, 1.0, 1.0);
    samples[1] = pr_sign_wear(below, south, 1.0, 1.0, 1.0);
    samples[2] = pr_sign_wear(-above, south, 1.0, 1.0, 1.0);
    samples[3] = pr_sign_wear(below, -south, 1.0, 1.0, 1.0);
    samples[4] = pr_sign_wear(below, south, 1.0, 1.0, 0.65);
    samples[5] = pr_sign_wear(vec3f(0.5, 0.30, 0.0), south, 1.0, 1.0, 1.0);
}
"#;
    let Some(wear) = probe(src, 6) else { return };
    assert_eq!(wear[0][1], 0.0, "no rust above the upper bolt");
    assert!(wear[1][1] > 0.0 && wear[2][1] > 0.0, "trails below both bolts");
    assert!(wear[0][3] > wear[2][3] && wear[1][3] > wear[3][3], "exposure depends on height and orientation");
    assert_eq!(wear[4], [0.0; 4], "already weathered matte D3-1 sheeting");
    assert!(wear[5][0] > wear[1][0] && wear[5][1] == 0.0, "oxide at the rim, rust along the post");
}

// No current skyline roof is a pure, smooth conductor. Exercise a synthetic one
// through the full roof function with both pixel footprints and both switches.
#[test]
fn surface_lighting_roof_preserves_only_uncoated_conductor_finish() {
    for surface_lighting in [false, true] {
        let features = ShaderFeatures {
            surface_lighting,
            aaa_buildings: look::AAA_DETAIL | look::AAA_BRDF,
            ..ShaderFeatures::NONE
        };
        let city = look::with_shader_features(features, look::city_shader_source);
        let mut src = String::from(r#"
struct Surface { albedo: vec3f, rough: f32, metal: f32, n: vec3f, ao: f32, env: i32 }
var<private> aaa_bldg_on: bool;
var<private> aaa_glass_cov: f32;
const SF_AAA_SKYLINE_FIELD = false;
@group(0) @binding(0) var<storage, read_write> samples: array<vec4f, 3>;
"#);
        for name in ["ST_HASH_SCALE", "ENV_PAINTED_METAL"] {
            let start = city.find(&format!("const {name}")).unwrap();
            src.push_str(city[start..].lines().next().unwrap());
            src.push('\n');
        }
        for name in ["st_hash_fold", "st_hash", "st_noise", "lm_pcg", "lm_cell_hash", "lm_noise", "lm_ss", "lm_line", "lm_bump", "lm_aaa_roof"] {
            src.push_str(&wgsl_fn(&city, name));
        }
        src.push_str(r#"
fn finish(r: f32, m: f32, env: i32, fp: f32) -> f32 {
    let up = vec3f(0, 1, 0);
    var s = Surface(vec3f(0.4), r, m, up, 1, env);
    // The noise fields at the origin have zero aggregate drift and ponding.
    lm_aaa_roof(&s, vec3f(0), up, vec3f(fp, 0, 0), vec3f(0, 0, fp), vec2f(0));
    return s.rough;
}
@compute @workgroup_size(1)
fn check_patina() {
    for (var i = 0; i < 2; i++) {
        let fp = select(0.01, 1.0, i == 1);
        samples[i] = vec4f(finish(0.35, 1, 0, fp), finish(0.35, 1, ENV_PAINTED_METAL, fp),
                           finish(0.35, 0.6, 0, fp), finish(0.35, 0, 0, fp));
    }
    samples[2] = vec4f(finish(0.85, 1, 0, 0.01), finish(0.85, 1, 0, 1),
                       finish(0.55, 0.3, 0, 0.01), finish(0.55, 0.3, 0, 1));
}
"#);
        wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let Some(got) = probe(src, 3) else { return };
        let bare = if surface_lighting { 0.35 } else { 0.64 };
        let roof = [bare, 0.64, 0.64, 0.80];
        assert_eq!(got, [roof, roof, [0.85, 0.85, 0.64, 0.64]]);
    }
}
