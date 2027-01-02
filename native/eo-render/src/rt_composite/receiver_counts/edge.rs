//! Run the live DI filter and receiver counters together on a one-pixel edge.
//! Each case supplies only the data that an attachment load would return.
use super::{BINDING, BYTES, instrument};

#[test]
fn direct_edge_coverage_distinguishes_shadow_from_missing_surface_gpu() {
    const CASES: u32 = 22;
    let src = crate::wgsl!("../../rt_composite.wgsl");
    let start = src.find("fn rc_multi_bounce(").unwrap();
    let common = src[start..].split_once("// sf:INTERIOR_PBR+").unwrap().0;
    let start = src.find("fn rc_di_taps(").unwrap();
    let filter = src[start..].split_once("// sf:end").unwrap().0;
    let start = src[..src.find("var sample_di =").unwrap()]
        .rfind("// sf:RESTIR_DI+")
        .unwrap();
    let add = src[start..].split_once("    if (!any_term)").unwrap().0;
    let kernel = instrument(format!(
        r#"
{common}
struct View {{ size: vec4f, restir: vec4f }}
struct Look {{ inv_view_proj: mat4x4f, cam_fwd: vec3f }}
var<private> rc_view: View;
var<private> look: Look;
var<private> test: u32;
var<private> edge_reads: u32;
var<private> edge_slot: vec2i;
const RC_GLASS_ALPHA = 0.85;
fn rc_debug() -> bool {{ return false; }}
fn read_light(q: vec2i, level: i32) -> vec4f {{
    if (any(q >= vec2i(2))) {{
        edge_reads += select(100u, 1u, all(q == edge_slot));
        let rgb = select(vec3f(6., 3., 1.), vec3f(0.), test == 9u);
        return vec4f(rgb, select(1., 0., test == 13u));
    }}
    // A bright tap behind an edge cannot invalidate the dark shadow in front.
    let black = test <= 1u || test == 4u || ((test == 3u || test == 5u) && q.x == 0)
                || (test == 8u && all(q < vec2i(2)));
    return select(vec4f(2., 4., 6., 1.), vec4f(0.), black);
}}
fn read_normal(p: vec2i, level: i32) -> vec4f {{
    if (test == 2u) {{ return vec4f(.5, .5, 0., .67); }}
    return vec4f(.5, .5, 1., select(.67, 1., test == 9u));
}}
fn read_depth(p: vec2i, level: i32) -> f32 {{
    if (test == 13u) {{ return 0.; }}
    if (test == 1u || test >= 12u || ((test == 3u || test == 5u) && p.x == 2)
        || (test == 8u && all(p == vec2i(2)))) {{ return .9; }}
    return select(.5, .64, test == 3u || test == 4u || test == 7u);
}}
fn read_response(p: vec2i, level: i32) -> vec4f {{
    if (test == 15u) {{ return vec4f(.75, .375, .1875, .5); }}
    return vec4f(select(vec3f(.5), vec3f(0.), test == 12u), 1.);
}}
{filter}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    if (id.x != 0u) {{ return; }}
    look = Look(mat4x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.),
        vec4f(0.,0.,1.,0.), vec4f(0.,0.,0.,1.)), vec3f(0.,0.,1.));
    for (var i = 0u; i < {CASES}u; i++) {{
        test = i;
        rc_nearest_di = false;
        rc_positive_tap = false;
        edge_reads = 0u;
        for (var j = 0u; j < 40u; j++) {{ atomicStore(&rc_counts.rows[j], 0u); }}
        for (var j = 0u; j < 24u; j++) {{ atomicStore(&rc_counts.edges[j], 0u); }}
        rc_view = View(vec4f(2.,2.,5.,5.), vec4f(select(1.,0.,i == 11u),1.,0.,0.));
        if (i == 15u) {{ rc_view.restir = vec4f(2.,.5,0.,0.); }}
        let d = select(.5, 0., i == 14u);
        let vd = select(.5, -1., i == 18u);
        let n_up = vec3f(0.,0.,1.);
        let gn = vec4f(.5,.5,1.,select(select(.67,.333,i == 17u),1.,i == 10u));
        var p = vec2i(1);
        edge_slot = vec2i(3);
        if (i == 0u || i == 20u) {{ p = vec2i(0); }}
        if (i == 8u) {{ p = vec2i(4); edge_slot = vec2i(2); }}
        if (i == 15u) {{ p = vec2i(1,2); edge_slot = vec2i(3,1); }}
        if (i == 17u) {{ p = vec2i(2,1); edge_slot = vec2i(1,3); }}
        if (i == 19u) {{ p = vec2i(4,3); edge_slot = vec2i(2,4); }}
        if (i == 21u) {{ p = vec2i(3,4); edge_slot = vec2i(4,2); }}
        let debug_view = false;
        var add = vec3f(.25);
        var any_term = false;
        {add}
        let base = select(0u,30u,i == 17u);
        let e = select(0u,18u,i == 17u);
        results[4u*i] = vec4f(add, select(0.,1.,any_term));
        results[4u*i+1u] = vec4f(f32(atomicLoad(&rc_counts.rows[base+1u])),
            f32(atomicLoad(&rc_counts.rows[base+2u])), f32(atomicLoad(&rc_counts.rows[base+3u])),
            f32(atomicLoad(&rc_counts.rows[base+9u])));
        results[4u*i+2u] = vec4f(f32(edge_reads),f32(atomicLoad(&rc_counts.edges[e])),
            f32(atomicLoad(&rc_counts.edges[e+1u])),f32(atomicLoad(&rc_counts.rows[base+4u])));
        results[4u*i+3u] = vec4f(bitcast<f32>(atomicLoad(&rc_counts.edges[e+3u])),
            bitcast<f32>(atomicLoad(&rc_counts.edges[e+4u])),
            bitcast<f32>(atomicLoad(&rc_counts.edges[e+5u])),
            f32(atomicLoad(&rc_counts.edges[e+2u])));
    }}
}}
"#
    ))
    .replace(
        "textureDimensions(rc_restir_di)",
        "select(vec2u(5), vec2u(2), test == 16u)",
    )
    .replace("textureLoad(rc_restir_di, ", "read_light(")
    .replace("textureLoad(rc_gb_n, ", "read_normal(")
    .replace("textureLoad(rc_depth, ", "read_depth(")
    .replace("textureLoad(rc_gb_b, ", "read_response(")
    .replace("textureLoad(rc_gb_k, p, 0)", "vec4f(0.)");
    let mut words = [0u32; BYTES as usize / 4];
    words[0] = 1;
    let rows = crate::metal_energy_tests::read_grid_with_input(
        kernel,
        2 * CASES,
        1,
        Some((BINDING, bytemuck::cast_slice(&words))),
    )
    .expect("GPU readback required");
    for (i, pair) in rows.chunks_exact(2).enumerate() {
        let [row, edge] = pair else { unreachable!() };
        let bit = |b| if b { 1. } else { 0. };
        let lit = matches!(i, 6 | 7);
        let recovered = matches!(i, 1 | 2 | 8 | 9 | 15 | 17 | 19 | 21);
        let relit = recovered && i != 9;
        let expected_edge = if i == 15 {
            let v = 0.675f32;
            let ao = v.max(((v * 1.09588 - 2.71487) * v + 2.61894) * v);
            [6. * 0.25, 3. * 0.125, 0.0625].map(|x| x * ao * 0.5)
        } else if relit {
            [3., 1.5, 0.5]
        } else {
            [0.; 3]
        };
        for (k, value) in expected_edge.into_iter().enumerate() {
            let expected = 0.25 + value + bit(lit) * (k + 1) as f32;
            assert!(
                (row[k] - expected).abs() < 1e-5,
                "case {i} channel {k}: {row:?}"
            );
            assert!(
                (edge[k + 4] - value).abs() < 1e-5,
                "case {i} sample {edge:?}"
            );
        }
        assert_eq!(
            &row[3..],
            &[
                bit(lit || relit),
                bit(matches!(i, 1 | 8)),
                bit(matches!(i, 2 | 9 | 13..=21)),
                bit(matches!(i, 0 | 3 | 4 | 5)),
                bit(matches!(i, 3 | 4 | 7)),
            ],
            "case {i} emitted, rejected dark, rejected bright, accepted dark, nearest"
        );
        assert_eq!(
            &edge[..4],
            &[
                bit(recovered || i == 13),
                bit(recovered),
                bit(relit),
                bit(lit)
            ],
            "case {i} reads, recovered, recovered lit, filtered lit"
        );
        let pixel = match i {
            8 => 24,
            15 => 11,
            17 => 7,
            19 => 19,
            21 => 23,
            _ => 6,
        };
        assert_eq!(
            edge[7],
            bit(relit) * pixel as f32,
            "case {i} recovered pixel"
        );
    }
}

#[test]
fn direct_edge_report_counts_only_rejected_non_anchor_pixels() {
    use super::{EDGES, report};
    use serde_json::json;

    let routes = json!({"active":true, "vehicle_slots":0, "opaque":{"owner":"megalights"}});
    let check =
        |words: &[u32], lights| report(bytemuck::cast_slice(words), 21, [5, 5], &routes, lights);
    let mut words = [0u32; BYTES as usize / 4];
    words[..2].copy_from_slice(&[2, 21]);
    words[5] = 1;
    words[6] = 1;
    words[44] = 23;
    words[EDGES..EDGES + 6].copy_from_slice(&[2, 1, 24, 1f32.to_bits(), 0, 0]);
    let saved = check(&words, 1).unwrap();
    let row = &saved["classes"]["opaque"];
    assert_eq!(row["pixels"], 2);
    assert_eq!(row["edge_recovered"], 2);
    assert_eq!(row["edge_recovered_lit"], 1);
    assert_eq!(row["edge_recovered_sample"]["pixel"], json!([4, 4]));
    assert_eq!(row["positive"], 0);
    assert_eq!(row["linear_y_sum"], 0.);
    assert_eq!(saved["frame_mean_y_cd_m2"], 0.);
    assert!(row["sample"].is_null());
    assert!(check(&words, 0).is_err());
    for (at, bad) in [
        (0, 3),
        (1, 3),
        (1, 0),
        (2, 12),
        (2, 25),
        (3, f32::NAN.to_bits()),
        (3, 0),
    ] {
        let mut invalid = words;
        invalid[EDGES + at] = bad;
        assert!(check(&invalid, 1).is_err(), "edge word {at} = {bad}");
    }
    words[EDGES + 1..EDGES + 6].fill(0);
    assert!(check(&words, 0).is_ok(), "an evaluated black edge is valid");
    words[5] = 22;
    words[44] = 2;
    words[EDGES] = 22;
    assert!(
        check(&words, 1).is_err(),
        "only 21 pixels are outside the 2x2 anchors"
    );
}
