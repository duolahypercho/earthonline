//! `--ray-waves`: `rt_hit_ex` against the traversal in one kernel, its stored
//! intersection, and the shading in a second, over walls, an alpha cutout,
//! foliage lace, moved foliage and figure instances, back faces, the sea and
//! rays that miss.

use super::visibility::{IO, RAYS, scene_at};
use crate::look::{ShaderFeatures, with_shader_features};
use crate::rt_scene::{module_source, test_context};

const PROBE: &str = r#"
var<private> stamp: vec4u;
@group(1) @binding(2) var<storage, read_write> stored: array<RtHitRecord>;
@group(1) @binding(3) var<storage, read_write> matrices: array<RtHitMatrix>;

@compute @workgroup_size(64)
fn wave_rays(@builtin(global_invocation_id) id: vec3u) {
    let o = probe_in[2u * id.x];
    let d = probe_in[2u * id.x + 1u];
    let h = rt_hit_trace(o.xyz, d.xyz, o.w, d.w);
    let r = rt_hit_store(h);
    stored[id.x] = r;
    if (rt_hit_moving(r)) { matrices[id.x] = rt_hit_matrix(h); }
}

fn differs3(a: vec3f, b: vec3f) -> bool { return any(bitcast<vec3u>(a) != bitcast<vec3u>(b)); }
fn differs1(a: f32, b: f32) -> bool { return bitcast<u32>(a) != bitcast<u32>(b); }

@compute @workgroup_size(64)
fn wave_shade(@builtin(global_invocation_id) id: vec3u) {
    let o = probe_in[2u * id.x];
    let d = probe_in[2u * id.x + 1u];
    // Backface returns (the probe tracer's form) on every other ray.
    let stop = (id.x % 2u) == 1u;
    stamp = vec4u(0u);
    let was = rt_hit_ex(o.xyz, d.xyz, o.w, d.w, stop, 0.);
    let was_stamp = stamp;
    stamp = vec4u(0u);
    let h = rt_hit_stored(stored[id.x], matrices[id.x]);
    // The rebuilt matrix against the query's own, bit for bit.
    let queried = rt_hit_trace(o.xyz, d.xyz, o.w, d.w);
    var turned = false;
    if (rt_hit_moving(stored[id.x])) {
        for (var i = 0u; i < 4u; i++) { turned = turned || differs3(queried.world_to_object[i], h.world_to_object[i]); }
    }
    let now = rt_hit_shade(h, o.xyz, d.xyz, o.w, d.w, stop, 0.);
    var bad = 0u;
    if (was.hit != now.hit) { bad |= 1u; }
    if (differs1(was.t, now.t)) { bad |= 2u; }
    if (differs3(was.n, now.n)) { bad |= 4u; }
    if (differs3(was.albedo, now.albedo)) { bad |= 8u; }
    if (differs3(was.conductor_f0, now.conductor_f0) || differs1(was.metal, now.metal) || differs1(was.rough, now.rough)) { bad |= 16u; }
    if (differs3(was.emissive, now.emissive)) { bad |= 32u; }
    if (was.flags != now.flags) { bad |= 64u; }
    if (any(was_stamp != stamp)) { bad |= 128u; }
    if (turned) { bad |= 256u; }
    let met = h.kind != RAY_QUERY_INTERSECTION_NONE;
    let kinds = u32(met) | (u32(met && !h.front_face) << 1u)
        | (u32(met && (h.instance_custom_data & RT_DYN_BIT) != 0u) << 2u) | (u32(was.hit) << 3u);
    probe_out[id.x] = vec4u(bad, kinds, 0u, 0u);
}
"#;

#[test]
fn ray_waves_keep_every_field_of_every_hit() {
    let Some(ctx) = test_context() else {
        eprintln!("SKIP: no ray-query adapter");
        return;
    };
    let variants = [
        ("foliage lace", ShaderFeatures { surface_lighting: true, ..ShaderFeatures::NONE }),
        ("alpha cutouts", ShaderFeatures {
            surface_lighting: true, source_lighting: true, rt_refine: true, trace_authored: true, park_aaa: true,
            ..ShaderFeatures::NONE
        }),
    ];
    let mut ctx = Some(ctx);
    let mut made = None;
    for (name, f) in variants {
        with_shader_features(f, || {
            let s = made.get_or_insert_with(|| scene_at(ctx.take().unwrap(), &[[0.; 16]], 0., true));
            let mut source = module_source(&format!("{IO}{PROBE}"));
            crate::rt_waves::swap(&mut source, "    // lc:owner\n",
                "    stamp = vec4u(h.instance_index + 1u, h.instance_custom_data, h.geometry_index, h.primitive_index);\n");
            let source = crate::rt_waves::split_query(source);
            let out = s.run_two(source, ["wave_rays", "wave_shade"]);
            let (mut met, mut back, mut moving, mut hit) = (0, 0, 0, 0);
            for (i, o) in out.iter().enumerate() {
                assert_eq!(o[0], 0, "{name}: ray {i} fields {:#x}", o[0]);
                met += o[1] & 1;
                back += o[1] >> 1 & 1;
                moving += o[1] >> 2 & 1;
                hit += o[1] >> 3 & 1;
            }
            let missed = RAYS as u32 - hit;
            eprintln!("{name}: {met} met a face, {back} from behind, {moving} a moving body, {hit} hits, {missed} misses");
            assert!(back > 100 && moving > 50 && missed > 500 && hit > met, "every branch, the sea included");
        });
    }
}
