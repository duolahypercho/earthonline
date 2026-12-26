//! `--traced-near-hits`: the near query against `rt_hit_ex` with its cut-off
//! past the ray's end, over the scene of every candidate kind (walls, alpha
//! cutout, foliage lace, moving foliage and figure, the sea).

use super::visibility::{IO, RAYS, run, scene};
use crate::look::{ShaderFeatures, with_shader_features};
use crate::rt_scene::{module_source, test_context};

/// What a pass adds inside the cut-off test (lumen/history.rs records the owner).
const OWNER: &str = "if (h.t < distance_only_before) { stamp = vec4u(h.instance_custom_data + 1u, h.geometry_index, h.primitive_index, h.instance_index); return r; }";

/// `QUERY` is replaced by the query's name: the same probe for both forms.
const PROBE: &str = r#"
@compute @workgroup_size(64)
fn near_probe(@builtin(global_invocation_id) id: vec3u) {
    let o = probe_in[2u * id.x];
    let d = probe_in[2u * id.x + 1u];
    stamp = vec4u(0u);
    let was = QUERY(o.xyz, d.xyz, o.w, d.w, false, d.w+1. );
    let was_stamp = stamp;
    stamp = vec4u(0u);
    let now = QUERY(o.xyz,d.xyz,o.w,d.w,false,d.w+1.);
    let differs = was.hit != now.hit || bitcast<u32>(was.t) != bitcast<u32>(now.t) || any(was_stamp != stamp);
    probe_out[id.x] = vec4u(u32(differs), u32(was.hit), u32(any(was_stamp != vec4u(0u))), bitcast<u32>(now.t));
}
"#;

#[test]
fn near_query_keeps_hit_distance_and_owner_bits() {
    let Some(ctx) = test_context() else {
        eprintln!("SKIP: no ray-query adapter");
        return;
    };
    let variants = [
        ("foliage lace", ShaderFeatures::NONE),
        ("alpha cutouts", ShaderFeatures { trace_authored: true, park_aaa: true, ..ShaderFeatures::NONE }),
        ("photoreal gaps", ShaderFeatures { photoreal: true, ..ShaderFeatures::NONE }),
    ];
    let mut ctx = Some(ctx);
    let mut s = None;
    for (name, f) in variants {
        for query in ["rt_hit_ex", "rt_secondary_hit_ex"] {
            with_shader_features(f, || {
                let made = s.get_or_insert_with(|| scene(ctx.take().unwrap(), &[[0.; 16]], 0.));
                let probe = PROBE.replace("QUERY", query);
                let mut source = module_source(&format!("var<private> stamp: vec4u;\n{IO}{probe}"));
                let cut = "if (h.t < distance_only_before) { return r; }";
                assert_eq!(source.matches(cut).count(), 1);
                source = source.replace(cut, OWNER);
                let source = crate::rt_near::specialize(source, &["o.xyz,d.xyz,o.w,d.w,false,d.w+1."]);
                let out = run(made, source, "near_probe");
                let (mut hits, mut sea) = (0, 0);
                for (i, o) in out.iter().enumerate() {
                    assert_eq!(o[0], 0, "{name} {query}: ray {i}");
                    hits += o[1];
                    sea += u32::from(o[1] == 1 && o[2] == 0);
                }
                eprintln!("{name} {query}: {hits} of {RAYS} hit, {sea} on the sea");
                assert!(hits > 500 && hits < RAYS as u32 - 500);
                assert!(sea > 20, "{name}: the sea never won");
            });
        }
    }
}
