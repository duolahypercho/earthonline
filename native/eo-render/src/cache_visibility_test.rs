//! Shader permutations and pixel support on a synthetic, five-pixel surface.
use crate::look::{ShaderFeatures, with_shader_features};
use wgpu::naga;

pub(crate) fn validate(src: &str) {
    let m =
        naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    #[cfg(target_os = "macos")]
    {
        let opts = naga::back::msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        };
        naga::back::msl::write_string(&m, &info, &opts, &Default::default()).unwrap();
    }
    let _ = info;
    let looped = queries_set_again(&m);
    assert!(looped.is_empty(), "a ray query declared in a loop, which Metal refuses (declare it before the loop): {looped:?}");
}

/// The functions that set a ray query variable to a value. A `var rq: ray_query;` inside a loop
/// does it on every turn; the module validates, and Metal then refuses the pipeline ("no viable
/// overloaded '='"), which stops the program.
pub(crate) fn queries_set_again(m: &naga::Module) -> Vec<String> {
    use naga::{Block, Expression, Statement};
    fn sets(m: &naga::Module, f: &naga::Function, block: &Block) -> bool {
        block.iter().any(|s| match s {
            Statement::Store { pointer, .. } => matches!(f.expressions[*pointer], Expression::LocalVariable(v) if matches!(m.types[f.local_variables[v].ty].inner, naga::TypeInner::RayQuery { .. })),
            Statement::Block(b) => sets(m, f, b),
            Statement::If { accept, reject, .. } => sets(m, f, accept) || sets(m, f, reject),
            Statement::Switch { cases, .. } => cases.iter().any(|c| sets(m, f, &c.body)),
            Statement::Loop { body, continuing, .. } => sets(m, f, body) || sets(m, f, continuing),
            _ => false,
        })
    }
    let functions = m.functions.iter().map(|(_, f)| (f.name.as_deref().unwrap_or("?"), f));
    functions.chain(m.entry_points.iter().map(|e| (e.name.as_str(), &e.function))).filter(|(_, f)| sets(m, f, &f.body)).map(|(name, _)| name.to_owned()).collect()
}

#[test]
fn ray_queries_declared_in_a_loop_are_found() {
    let source = |before: &str, inside: &str| {
        format!(
            "enable wgpu_ray_query;\n@group(0) @binding(0) var acc: acceleration_structure;\nfn trace(o: vec3f) -> f32 {{\n    var past = 0.0;\n    {before}\n    for (var i = 0u; i < 3u; i++) {{\n        {inside}\n        rayQueryInitialize(&rq, acc, RayDesc(0u, 0xffu, past, 1.0, o, vec3f(0.0, 1.0, 0.0)));\n        while (rayQueryProceed(&rq)) {{}}\n        past = rayQueryGetCommittedIntersection(&rq).t;\n    }}\n    return past;\n}}\n@compute @workgroup_size(1) fn main() {{ _ = trace(vec3f(0.0)); }}"
        )
    };
    let query = "var rq: ray_query;";
    assert_eq!(queries_set_again(&naga::front::wgsl::parse_str(&source("", query)).unwrap()), ["trace"]);
    validate(&source(query, ""));
}

#[test]
fn compact_cache_permutations_validate() {
    for mask in 0..8 {
        let f = ShaderFeatures {
            radiance_cache: true,
            dynamic_lighting: mask & 4 != 0,
            cache_precision: mask & 1 != 0,
            cache_visibility: mask & 2 != 0,
            rt_reflect: true,
            hybrid_reflect: true,
            glass_rt: true,
            rt_refine: true,
            ..ShaderFeatures::NONE
        };
        with_shader_features(f, || {
            let comp = crate::rt_composite::shader_source();
            let city = crate::rt_composite::ensure_rt_gbuf_wgsl(
                crate::look::city_shader_source(),
                false,
                true,
                false,
            );
            assert_eq!(
                comp.contains("fn rc_reconstruct_cache("),
                f.cache_visibility
            );
            assert_eq!(
                comp.contains("let hs = rc_reconstruct_cache("),
                f.cache_visibility
            );
            for module in [&city, &comp] {
                assert_eq!(module.contains("fn rc_diffuse_code("), f.cache_precision);
                validate(module);
            }
            assert!(city.contains("out.a = rc_encode_diffuse(rtg_a.rgb, look.key.w);"));
            assert!(comp.contains("ga_rgb = rc_decode_diffuse(ga, look.key.w);"));
        });
    }
    validate(&grid());
}

// Feed the production filter an orthographic depth/normal grid with known
// irradiance. The full-resolution fallback marker is separate from black.
fn grid() -> String {
    let body = crate::wgsl!("cache_visibility.wgsl")
        .replace("textureDimensions(rc_gi)", "vec2u(2)")
        .replace("textureLoad(rc_gi_z, ", "test_z(")
        .replace("textureLoad(rc_gb_n, ", "test_n(")
        .replace("textureLoad(rc_gi, ", "test_energy(");
    let mut src = String::from(
        r#"
struct RcSample { v: vec4f, w: f32 }
fn rc_value(v: vec4f, w: f32) -> RcSample { return RcSample(v,w); }
var<private> scenario: u32;
fn test_z(q: vec2i, level:i32) -> vec4f {
    if (scenario >= 5u) {
        let height = select(2., 3., scenario == 5u && q.y == 0);
        return vec4f(height * 960. / (30.5 + 2. * f32(q.y)));
    }
    let z = select(10., 10.39, scenario == 3u);
    return vec4f(select(z,-1.,scenario == 4u && q.x == 0));
}
fn test_n(p:vec2i, level:i32)->vec4f {
    if (scenario >= 5u) { return vec4f(.5,1.,.5,.67); }
    return select(vec4f(.5,.5,1.,.67),vec4f(1.,.5,.5,.67),scenario==2u);
}
fn test_energy(q:vec2i, level:i32)->vec4f {
    if (scenario == 1u) { return select(vec4f(0.,0.,0.,1.),vec4f(20.,20.,20.,0.),q.x==0); }
    return vec4f(vec3f(f32(q.x+2*q.y)),1.);
}
fn rc_ray_rel(q:vec2i,z:f32)->vec3f {
    if (scenario >= 5u) {
        return vec3f(f32(2*q.x)*z/960., (30.5+f32(2*q.y))*z/960., z);
    }
    return vec3f(vec2f(q*2),z);
}
@group(0) @binding(0) var<storage,read_write> meter: array<vec4f>;
"#,
    );
    src += &body;
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id:vec3u) {
    scenario=id.y;
    let p=vec2i(i32(id.x%5u),i32(id.x/5u));
    let vd=select(10.,2.*960./(30.5+f32(p.y)),scenario>=5u);
    let rel=select(vec3f(vec2f(p),vd),vec3f(f32(p.x)*vd/960.,2.,vd),scenario>=5u);
    let n=select(vec3f(0.,0.,1.),vec3f(0.,1.,0.),scenario>=5u);
    let r=rc_reconstruct_cache(p,rel,n,vd);
    let i=2u*(id.x+25u*id.y);
    meter[i]=r.v;
    meter[i+1u]=vec4f(r.w);
}
"#;
    src
}

#[test]
fn compact_cache_gpu_subpixel_and_silhouette() {
    let Some(g) = crate::metal_energy_tests::read_grid(grid(), 25, 7) else {
        return;
    };
    for (i, r) in g[..25].iter().enumerate() {
        // 5x5 full resolution produces a 2x2 cache covering pixels 0,2.
        // The odd trailing pixel at 3 lacks a majority, 4 has no base tap.
        if i % 5 >= 3 || i / 5 >= 3 {
            assert_eq!(r[4], 0., "unrepresented edge {i} must fall back");
            continue;
        }
        let value = ((i % 5) + 2 * (i / 5)) as f32 * 0.5;
        assert_eq!(&r[..5], &[value, value, value, 1., 1.], "grid {i}");
    }
    assert_eq!(
        &g[25 + 6][..5],
        &[0., 0., 0., 0.5, 1.],
        "untrusted brightness"
    );
    for case in 2..=4 {
        assert_eq!(
            g[case * 25 + 6][4],
            0.,
            "case {case} must query exact receiver"
        );
    }
    // At a shallow angle neighbouring rays may land metres apart. Only
    // taps on the same receiver plane are valid, even with equal normals.
    assert_eq!(
        g[5 * 25 + 5][4],
        0.,
        "one metre step must query exact receiver"
    );
    assert_eq!(
        &g[6 * 25 + 5][..5],
        &[1., 1., 1., 1., 1.],
        "continuous road"
    );
    eprintln!(
        "cache samples centre {:?}, mixed {:?}, perpendicular {:?}, depth {:?}, missing {:?}",
        g[6], g[31], g[56], g[81], g[106]
    );
}

/// Compile the actual camera fragment entry with the High play options,
/// with and without the forward irradiance feed. Inferred layouts avoid
/// constructing a complete city for a single material regression.
#[cfg(target_os = "macos")]
pub(crate) fn high_receiver_pipeline(
    label: &str,
    build: impl Fn(&wgpu::Device) -> wgpu::RenderPipeline,
) {
    use crate::{GpuContext, GpuOptions, look, pbr_pipeline};

    let opts = GpuOptions { backends: wgpu::Backends::METAL, ..Default::default() };
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
    let mask = pbr_pipeline::PLAY_DEFAULT_MASK | pbr_pipeline::mask_from_args(&[
        "--material-parallax", "--virtual-texturing", "--virtual-texturing-city",
        "--vt-split-feedback", "--periodic-road-detail", "--metahuman-trace-pose",
    ]);
    let high = look::ShaderFeatures {
        lx_bits: look::LX_BIT_CASCADE_BLEND | look::LX_BIT_FAR_SHADOWS | look::LX_BIT_AMBIENT_VOLUME
            | look::LX_BIT_LIGHT_SHADOWS | look::LX_BIT_HEADLIGHT_SHADOWS | look::LX_BIT_LIT_FOG | look::LX_BIT_SMOOTH_TIME,
        nature: look::NATURE_ALL,
        aaa_buildings: look::AAA_ALL,
        camera_bits: crate::cine_post::CAM_BIT_RESOLVE,
        street: look::STREET_WEAR | look::STREET_GLARE | look::STREET_AGGREGATE | look::PLAZA_SETTS
            | look::WALK_RELIEF | look::MATTE_WHEEL_PATHS | look::AGED_AGGREGATE | look::ROAD_WEAR
            | look::PAVEMENT_AGE | look::REAL_SWITCHBACKS,
        rt_gi: true, rt_reflect: true, blender_camera: false, player_contact: false, far_facades: false,
        facade_patina: true, window_depth: true, street_pbr: true, probe_sky: false, car_finish: true,
        npc_hero: true, supermarket: true, park_aaa: true, uv0_maps: true, interior_pbr: true,
        house_cycles_pbr: true, garage_lights: true, rt_refine: true, unified_reflect: true,
        window_sunlight: true, glass_rt: true, hybrid_rooms: true, rt_shadows: true, foliage_velocity: true,
        clump_sward: true, taa_polish: true, taau: true, rcas: true, auto_exposure_v2: true,
        motion_blur: true, bloom_karis: true, motion_vectors: true, tsr: true, drs: true, station: true,
        escalators: true, lift_car: true, cinematic_shaders: true, neutral_sun_key: true, night_light: true,
        window_glass: true, car_rt: true, rt_contact: true, interior_volumes: true, far_haze: true,
        far_filter: true, anamorphic: true, shadow_grain: true, virtual_shadow_maps: true,
        vsm_compact_receivers: true, photo_tonemap: true, hyper_tonemap: true, trace_authored: true,
        station_patina: true, hybrid_reflect: true, radiance_cache: true, restir_di: true,
        underwater_gi_atten: true, aniso_16x: true, ssaa: true, procedural_aa: true,
        ..look::ShaderFeatures::ALL
    };
    pbr_pipeline::with_mask(mask, || {
        for feed in [false, true] {
            let features = look::ShaderFeatures { light_field: feed, gi_visibility: feed, ..high };
            look::with_shader_features(features, || {
                let device = &ctx.device;
                let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
                let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let _pipeline = crate::pipeline_threads::defer(|| build(device));
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())];
                if let Some(error) = errors.into_iter().flatten().next() {
                    panic!("{label} (light field and GI visibility = {feed}): {error}");
                }
            });
        }
    });
}
