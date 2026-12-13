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
