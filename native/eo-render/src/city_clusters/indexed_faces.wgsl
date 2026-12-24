// (`--cluster-models`; city_clusters/indexed.rs) The faces pass of `--city-bins`
// over clusters with vertex lists of their own: an index is the drawn cluster
// and a place in its list. The position is the city's own `vs_body`.
// object, first triangle in the draw, vertex list, base vertex
@group(2) @binding(20) var<storage, read> ci_slots: array<vec4<u32>>;
@group(2) @binding(22) var<storage, read> ci_vertices: array<u32>;
@group(2) @binding(24) var<storage, read> ci_refs: array<u32>;

struct IndexedOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(1) @interpolate(flat) object: u32,
    @location(2) @interpolate(flat) first: u32,
};

@vertex
fn vs_indexed(@builtin(vertex_index) index: u32) -> IndexedOut {
    let e = ci_slots[index >> 8u];
    let vertex = e.w + ci_refs[e.z + (index & 255u)];
    let at = vertex * 5u;
    let v = vs_body(
        bitcast<vec3<f32>>(vec3<u32>(ci_vertices[at], ci_vertices[at + 1u], ci_vertices[at + 2u])),
        unpack4x8snorm(ci_vertices[at + 3u]),
        unpack4x8unorm(ci_vertices[at + 4u]),
        e.x,
        vertex,
    );
    return IndexedOut(v.clip, e.x, e.y);
}

// What `fs_faces` writes. Every draw starts a cluster at a multiple of 128
// triangles. No material here has holes.
@fragment
fn fs_indexed(in: IndexedOut, @builtin(primitive_index) primitive: u32) -> @location(0) vec2<u32> {
    return vec2<u32>(in.object + 1u, in.first + (primitive & 127u));
}
