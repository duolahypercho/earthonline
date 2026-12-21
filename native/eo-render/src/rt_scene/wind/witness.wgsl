// Test a few deterministically spaced primitives in the selected actual
// card BLAS. The short normal ray queries its resident hardware TLAS,
// independently of the sampled vertex positions. The alpha receipt uses
// the production primary-shadow card mask at the actual committed hit.
@group(1) @binding(0) var<storage, read> witness_job: array<vec4u>;
@group(1) @binding(1) var<storage, read> witness_poses: array<vec4f>;
@group(1) @binding(2) var<storage, read_write> witness_out: array<vec4u>;

fn witness_rest(i: u32) -> vec3f {
    let word = (witness_job[1].x + i) * 4u;
    let local = bitcast<vec3f>(vec3u(rt_dyn[word], rt_dyn[word + 1u], rt_dyn[word + 2u]));
    let p = vec4f(local, 1.);
    return vec3f(dot(bitcast<vec4f>(witness_job[2]), p),
                 dot(bitcast<vec4f>(witness_job[3]), p),
                 dot(bitcast<vec4f>(witness_job[4]), p));
}

@compute @workgroup_size(8)
fn witness_cards(@builtin(global_invocation_id) id: vec3u) {
    let job = witness_job[0];
    if (id.x >= job.w) { return; }
    let first = id.x * 10u;
    for (var i = 0u; i < 10u; i++) { witness_out[first + i] = vec4u(0u); }
    witness_out[first + 1u] = vec4u(0xffffffffu);
    let count = witness_job[1].z;
    let primitive = min(count - 1u, ((id.x * 2u + 1u) * count) / (job.w * 2u));
    let at = witness_job[1].y + primitive * 3u;
    let ids = vec3u(rt_dyn[at], rt_dyn[at + 1u], rt_dyn[at + 2u]);
    let a = witness_rest(ids.x);
    let b = witness_rest(ids.y);
    let c = witness_rest(ids.z);
    var p = vec4f(a, 0.);
    var q = vec4f(b, 0.);
    var r = vec4f(c, 0.);
    let posed = witness_job[1].w != 0xffffffffu;
    if (posed) {
        let base = witness_job[1].w;
        p = witness_poses[base + ids.x];
        q = witness_poses[base + ids.y];
        r = witness_poses[base + ids.z];
    }
    witness_out[first + 2u] = bitcast<vec4u>(vec4f(a, 0.));
    witness_out[first + 3u] = bitcast<vec4u>(vec4f(b, 0.));
    witness_out[first + 4u] = bitcast<vec4u>(vec4f(c, 0.));
    witness_out[first + 5u] = bitcast<vec4u>(p);
    witness_out[first + 6u] = bitcast<vec4u>(q);
    witness_out[first + 7u] = bitcast<vec4u>(r);
    let n = cross(q.xyz - p.xyz, r.xyz - p.xyz);
    let n2 = dot(n, n);
    let valid = n2 > 1e-14;
    witness_out[first] = vec4u(primitive, select(0u, 1u, valid), select(0u, 1u, posed), 0u);
    if (!valid) { return; }
    let direction = -n * inverseSqrt(n2);
    let center = (p.xyz + q.xyz + r.xyz) / 3.;
    let origin = center - direction * 0.02;
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_LEAF_CARDS, 0.001, 0.04, origin, direction));
    while (rayQueryProceed(&rq)) {}
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { return; }
    witness_out[first + 1u] = vec4u(hit.instance_index, hit.instance_custom_data, hit.geometry_index, hit.primitive_index);
    let exact = hit.instance_index == job.x && hit.instance_custom_data == job.y
        && hit.geometry_index == job.z && hit.primitive_index == primitive && abs(hit.t - 0.02) < 0.001;
    let max_delta = max(length(p.xyz - a), max(length(q.xyz - b), length(r.xyz - c)));
    witness_out[first + 8u] = bitcast<vec4u>(vec4f(hit.t, hit.barycentrics, max_delta));
    var blocks = false;
    if (exact) {
        blocks = rt_leaf_card_blocks(hit.instance_custom_data, hit.geometry_index, hit.primitive_index, hit.barycentrics);
    }
    witness_out[first + 9u] = vec4u(1u, select(0u, 1u, exact), select(0u, 1u, blocks), 0u);
}
