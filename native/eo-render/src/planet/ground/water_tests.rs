//! Test the regional receiver and both production ray samplers together.
use super::section;

#[test]
fn regional_water_rgb10_horizon_and_polar_wind() {
    let reflect = crate::wgsl!("../../rt_reflect.wgsl");
    let src = [
        section(reflect, "fn rr_vndf(", "fn rr_hemi_oct("),
        section(
            crate::wgsl!("../../rt_scene.wgsl"),
            "fn rt_basis(",
            "fn rt_cosine(",
        ),
        crate::wgsl!("../../lumen/reflection_math.wgsl"),
        section(
            crate::wgsl!("../ground.wgsl"),
            "fn ground_gain(",
            "struct GroundLight",
        ),
        r#"
const FS_PI = 3.141592653589793;
const GROUND_PERIOD_M = 15.;
struct Sky { wet: vec4f, wind: vec4f }
var<private> skyu: Sky;
struct Row { normal: vec4f, light: vec4f }
@group(0) @binding(0) var<storage, read_write> data: array<Row>;

fn decoded(n: vec3f, sea: bool) -> vec3f {
    return round(rr_ground_normal(n, sea) * 1023.) * (2. / 1023.) - 1.;
}

// Count both valid rays and those that cleared the facet but entered the
// water. The geometry here is exactly horizontal, independent of the waves.
fn classify(n: vec3f, l: vec3f) -> f32 {
    if (dot(l, n) < 0.001) { return 0.; }
    let above = rr_above_sea(rr_sea_up(vec2f(0.)), l);
    if (above != (l.y > 0.)) { return 2.; }
    return select(-1., 1., above);
}

@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let bits = vec3u(id.y) & vec3u(1u, 2u, 4u);
    let octant = select(vec3f(-1.), vec3f(1.), bits != vec3u(0u));
    let q = vec2f(vec2u(id.x % 16u, id.x / 16u));
    let normal = normalize(vec3f(q, 15.)) * octant;
    let sea = decoded(normal, true);
    let land = decoded(normal, false);
    // Adversarial rounding in every channel towards the other radius.
    let edge = octant / 1023.;
    let ok = rr_is_sea(sea) && !rr_is_sea(land)
        && rr_is_sea(rr_ground_normal(normal, true) * 2. - 1. + edge)
        && !rr_is_sea(normal - edge);
    let error = max(distance(normal, normalize(land)), distance(normal, normalize(sea)));

    let n = normalize(decoded(normalize(vec3f(-0.13, 1., 0.14)), true));
    let v = normalize(vec3f(1., 0.3, 0.));
    let basis = rt_basis(n);
    let uv = (q + 0.5) / 16.;
    let lumen = lr_direction(v, n, basis[0], basis[1], 0.4, uv);
    let legacy = reflect(-v, rr_vndf(v, n, 0.16, uv));
    let law = vec4f(select(0., 1., ok), error, classify(n, lumen.xyz), classify(n, legacy));

    // Across the cut even a ray falling slightly in local Y can be
    // above the tangent. The opposite ray must still be rejected.
    let up = rr_sea_up(vec2f(380., 0.));
    let grazing = normalize(vec3f(1., -0.00003, 0.));
    let visible = rr_above_sea(up, grazing) && !rr_above_sea(up, -grazing);
    skyu.wet.w = f32(id.x);
    skyu.wind = vec4f(3., 4., 0., 0.);
    let pole = vec3f(0., 0., octant.z);
    let wind = vec3f(skyu.wind.xy, 0.);
    let a = ground_waves(normal, vec3f(0.), vec3f(0.), pole, pole, wind, pole, 1.);
    let b = ground_waves(normal, vec3f(0.), vec3f(0.), pole, pole, -wind, pole, 1.);
    let weather = abs(ground_spreading(vec3f(1., 0., 0.), 5.) - 1.) + distance(a, b);
    let wet = f32(id.y) / 7.;
    let env = ground_gain(0.3, 1.2, wet, 1., 1.);
    let coarse = ground_gain(0.3, 1.2, wet, 1., 0.);
    data[id.y * 256u + id.x] = Row(law, vec4f(select(0., 1., visible), weather, env, coarse));
}
"#,
    ]
    .join("\n");
    crate::cache_visibility_test::validate(&src);
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 256, 8) else {
        return;
    };
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row[0], 1., "RGB10 water identity at {i}: {row:?}");
        assert!(row[1] < 0.0018, "normal error at {i}: {row:?}");
        assert_eq!(row[4], 1., "grazing geometry at {i}: {row:?}");
        assert!(row[5] < 1e-5, "polar reversal at {i}: {row:?}");
        assert!((row[6] - 1.).abs() < 1e-5 && (row[7] - 0.3).abs() < 1e-5);
    }
    for sampler in [2, 3] {
        assert!(rows.iter().all(|r| r[sampler].abs() <= 1.));
        assert!(
            rows.iter().any(|r| r[sampler] == -1.),
            "no self hits exercised"
        );
        assert!(rows.iter().any(|r| r[sampler] == 1.), "no valid reflections");
    }
}
