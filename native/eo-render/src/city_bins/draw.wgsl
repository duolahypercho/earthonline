// (`--city-bins`; city_bins.rs) The city's own vertex and fragment shaders over
// the triangles `scatter` put in a bin. A pixel runs the material of the face it
// shows and of no other, and the rest of its quad as the face's plane runs on.
@group(2) @binding(0) var bin_ids: texture_2d<u32>;
// object | bin << 24, the triangle in its draw, its first index, the base vertex
@group(2) @binding(1) var<storage, read> bin_entries: array<vec4<u32>>;
@group(2) @binding(2) var<storage, read> bin_indices: array<u32>;
@group(2) @binding(3) var<storage, read> bin_vertices: array<u32>;

@vertex
fn vs_bin(@builtin(vertex_index) corner: u32) -> VOut {
    let e = bin_entries[corner / 3u];
    let vertex = bin_indices[e.z + corner % 3u] + e.w;
    let at = vertex * 5u;
    var out = vs_body(
        bitcast<vec3<f32>>(vec3<u32>(bin_vertices[at], bin_vertices[at + 1u], bin_vertices[at + 2u])),
        unpack4x8snorm(bin_vertices[at + 3u]),
        unpack4x8unorm(bin_vertices[at + 4u]),
        e.x & 0xffffffu,
        vertex,
    );
    out.bin_triangle = e.y;
    return out;
}

fn bin_owns(object: u32, triangle: u32, at: vec2<f32>) -> bool {
    return all(textureLoad(bin_ids, vec2<i32>(at), 0).xy == vec2<u32>(object + 1u, triangle));
}
