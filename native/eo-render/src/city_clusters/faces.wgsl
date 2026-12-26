// (`--city-clusters`; city_clusters.rs) The faces pass of `--city-bins` over the
// drawn clusters: instance = place in the drawn list, 384 corners each, the
// vertices pulled from the city's buffers. A corner past the cluster's last
// triangle has no area. The position is the city's own `vs_body`.
// object, its first triangle in the draw, its triangles
@group(2) @binding(20) var<storage, read> cc_visible: array<vec4<u32>>;
@group(2) @binding(21) var<storage, read> cc_indices: array<u32>;
@group(2) @binding(22) var<storage, read> cc_vertices: array<u32>;

struct ClusterOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(1) @interpolate(flat) object: u32,
    @location(2) @interpolate(flat) triangle: u32,
};

// The vertex at `corner` of the drawn cluster `e` of an object.
fn cc_vertex(e: vec4<u32>, corner: u32) -> u32 {
    let o = objects[e.x];
    return u32(i32(cc_indices[o.first_index + e.y * 3u + corner]) + o.base_vertex);
}

@vertex
fn vs_cluster(@builtin(vertex_index) corner: u32, @builtin(instance_index) slot: u32) -> ClusterOut {
    let e = cc_visible[slot];
    let t = corner / 3u;
    if (t >= e.z) { return ClusterOut(vec4<f32>(0.0), 0u, 0u); }
    let triangle = e.y + t;
    let vertex = cc_vertex(e, corner);
    let at = vertex * 5u;
    let v = vs_body(
        bitcast<vec3<f32>>(vec3<u32>(cc_vertices[at], cc_vertices[at + 1u], cc_vertices[at + 2u])),
        unpack4x8snorm(cc_vertices[at + 3u]),
        unpack4x8unorm(cc_vertices[at + 4u]),
        e.x,
        vertex,
    );
    return ClusterOut(v.clip, e.x, triangle);
}

// What `fs_faces` writes. No material here has holes (city_clusters.rs leaves
// those objects to the lists), so there is nothing to test.
@fragment
fn fs_cluster(in: ClusterOut) -> @location(0) vec2<u32> {
    return vec2<u32>(in.object + 1u, in.triangle);
}
