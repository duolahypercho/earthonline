// Composed with the same instance functions and bound buffers as raster.
struct GroveJob {
    source: vec4u, // instance, vertex, index, wood vertex count
    counts: vec4u, // vertices, indices, instance word, geometry word
    output_at: vec4u, // first vertex word, first index word
}
@group(0) @binding(0) var<uniform> pr: PrParams;
@group(0) @binding(1) var<storage, read> gr_instances: array<PrInstance>;
@group(0) @binding(2) var<storage, read> gr_vertices: array<u32>;
@group(0) @binding(3) var<storage, read> gr_indices: array<u32>;
@group(0) @binding(4) var<storage, read> gr_jobs: array<GroveJob>;
@group(0) @binding(5) var<storage, read_write> gr_pool: array<u32>;

struct GroveMaterial {
    base: vec4f, emissive: vec4f, params: vec4f,
    layer: i32, flags: u32, rough_flatten: f32, thin_absorption: f32,
}
@group(0) @binding(6) var<storage, read> gr_materials: array<GroveMaterial>;
@group(0) @binding(7) var gr_atlas: texture_2d_array<f32>;
@group(0) @binding(8) var gr_sampler: sampler;

// The same linear pigment product as the prop pass and the same storage
// encoding as posed fig vertices. No alpha test on a geometric blade.
fn gr_pigment(src: u32, uv: vec2f, m: GroveMaterial) -> vec3f {
    let c = unpack4x8unorm(gr_vertices[src+5u]).rgb;
    let tint = select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
    var a = tint * m.base.rgb;
    if ((m.flags & GR_ATLAS) == GR_ATLAS && m.layer >= 0) {
        a *= textureSampleLevel(gr_atlas, gr_sampler, uv, m.layer, 0.).rgb;
    }
    a = saturate(a);
    return select(1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055, 12.92 * a, a <= vec3f(0.0031308));
}

@compute @workgroup_size(64)
fn grove_trace(@builtin(global_invocation_id) id: vec3u) {
    let j = gr_jobs[id.y];
    let v = j.output_at.x;
    let ix = j.output_at.y;
    if (id.x < j.counts.y) {
        gr_pool[ix + id.x] = gr_indices[j.source.z + id.x];
    }
    if (id.x >= j.counts.x) { return; }
    let inst = gr_instances[j.source.x];
    let src = (j.source.y + id.x) * 8u;
    let p = bitcast<vec3f>(vec3u(gr_vertices[src], gr_vertices[src+1u], gr_vertices[src+2u]));
    let uv = unpack2x16unorm(gr_vertices[src+4u]);
    let sway = bitcast<f32>(gr_vertices[src+7u]);
    // Folded blades are real triangles. Only the shared branch motion
    // applies. The leaf-card wiggle would pull apart the stem junction.
    let wp = pr_world_leaf(inst, p, uv, sway, false);
    let dst = v + id.x * 5u;
    gr_pool[dst] = bitcast<u32>(wp.x);
    gr_pool[dst+1u] = bitcast<u32>(wp.y);
    gr_pool[dst+2u] = bitcast<u32>(wp.z);
    let m = gr_materials[gr_vertices[src+6u]];
    let normal = unpack4x8snorm(gr_vertices[src+3u]).xyz;
    gr_pool[dst+3u] = pack4x8snorm(vec4f(normal, clamp(m.params.x, 0.04, 1.)));
    let tag = select(GR_WOOD, GR_BLADE, id.x >= j.source.w);
    gr_pool[dst+4u] = pack4x8unorm(vec4f(gr_pigment(src, uv, m), 0.)) | (tag << 24u);

    if (id.x == 0u) {
        let b = j.counts.z;
        let g = j.counts.w;
        gr_pool[b] = bitcast<u32>(1.);
        gr_pool[b+1u] = bitcast<u32>(1.);
        gr_pool[b+2u] = bitcast<u32>(1.);
        gr_pool[b+3u] = 0u;
        gr_pool[b+4u] = (g - GR_GEOMETRY) / 4u;
        gr_pool[b+5u] = GR_PROP;
        gr_pool[b+6u] = 0u;
        gr_pool[b+7u] = 0u;
        gr_pool[b+8u] = bitcast<u32>(inst.pos.x);
        gr_pool[b+9u] = bitcast<u32>(inst.pos.y);
        gr_pool[b+10u] = bitcast<u32>(inst.pos.z);
        gr_pool[b+11u] = 0u;
        gr_pool[g] = (v - GR_VERTEX) / 5u;
        gr_pool[g+1u] = ix - GR_INDEX;
        gr_pool[g+2u] = GR_PART;
        gr_pool[g+3u] = 0u;
    }
}
