// Append to the exact instance functions used by the prop shadow pass.
struct WindJob {
    span_v: vec4u, // instance, source map, count, expected variant
    pos_yaw: vec4f,
    scale: vec3f,
    model: u32,
}
@group(0) @binding(0) var<uniform> pr: PrParams;
@group(0) @binding(1) var<storage, read> wind_instances: array<PrInstance>;
@group(0) @binding(2) var<storage, read> wind_vertices: array<u32>;
@group(0) @binding(3) var<storage, read> wind_map: array<u32>;
@group(0) @binding(4) var<storage, read> wind_jobs: array<WindJob>;
@group(0) @binding(5) var<storage, read_write> wind_output: array<vec4f>;

@compute @workgroup_size(64)
fn pose_cards(@builtin(global_invocation_id) id: vec3u) {
    let j = wind_jobs[id.y];
    if (id.x >= j.span_v.z) { return; }
    let word = wind_map[j.span_v.y + id.x];
    let base = (word & 0x7fffffffu) * 8u;
    let p = bitcast<vec3f>(vec3u(wind_vertices[base], wind_vertices[base+1u], wind_vertices[base+2u]));
    // Never borrow the pose of a replacement in the same arena slot.
    var world = j.pos_yaw.xyz + pr_rot(j.pos_yaw.w, p * j.scale);
    if (j.span_v.x < min(pr.counts.x, arrayLength(&wind_instances))) {
        let i = wind_instances[j.span_v.x];
        if (i.model == j.model && i.variant == j.span_v.w && i.yaw == j.pos_yaw.w
            && all(i.pos == j.pos_yaw.xyz) && all(i.scale == j.scale)) {
            let uv = unpack2x16unorm(wind_vertices[base+4u]);
            let sway = bitcast<f32>(wind_vertices[base+7u]);
            var pos = p;
            if (PR_NANITE_FOLIAGE) { pos = pr_verge_vertex(i, p); }
            world = pr_world_leaf(i, pos, uv, sway, (word & 0x80000000u) != 0u);
        }
    }
    wind_output[id.y * WIND_SLOT_VERTICES + id.x] = vec4f(world, 1.);
}
