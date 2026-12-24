// (`--cluster-models`; city_clusters/indexed.rs) The drawn clusters' indices:
// for drawn cluster `slot`, 384 of `slot << 8 | local vertex`, those past its
// last triangle all one vertex (no area). One indexed draw a group follows, so
// `primitive_index & 127` is the triangle in its cluster.

struct Record {
    lo: vec3<f32>,
    moves: u32,
    hi: vec3<f32>,
    span: u32,
    vertex_at: u32,
    triangle_at: u32,
    vertex_base: u32,
    cone: u32,
};

const GROUPS: u32 = 14u;
const STATS: u32 = GROUPS * 4u;
const CORNERS: u32 = 384u;

// object, its first triangle in the draw, its triangles, its record
@group(0) @binding(0) var<storage, read> visible: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> records: array<Record>;
// three bytes a triangle
@group(0) @binding(2) var<storage, read> corners: array<u32>;
// the cull's: a draw of four words for each group, then what was drawn
@group(0) @binding(3) var<storage, read> counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> indices: array<u32>;
// object, first triangle, vertex list, base vertex: what the vertex shader reads
@group(0) @binding(5) var<storage, read_write> slots: array<vec4<u32>>;
// five words a group
@group(0) @binding(6) var<storage, read_write> draws: array<u32>;
@group(0) @binding(7) var<storage, read_write> dispatch: array<u32>;

@compute @workgroup_size(1)
fn plan() {
    for (var g = 0u; g < GROUPS; g++) {
        let instances = counts[g * 4u + 1u];
        let first = counts[g * 4u + 3u];
        draws[g * 5u] = instances * CORNERS;
        draws[g * 5u + 1u] = min(instances, 1u);
        draws[g * 5u + 2u] = first * CORNERS;
        draws[g * 5u + 3u] = 0u;
        draws[g * 5u + 4u] = 0u;
    }
    // (64 clusters a workgroup, one a thread)
    dispatch[0] = (counts[STATS + 1u] + 63u) / 64u;
    dispatch[1] = 1u;
    dispatch[2] = 1u;
}

@compute @workgroup_size(64)
fn write_indices(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = id.x;
    if (slot >= counts[STATS + 1u]) { return; }
    let v = visible[slot];
    let r = records[v.w];
    slots[slot] = vec4<u32>(v.x, v.y, r.vertex_at, r.vertex_base);
    let count = v.z * 3u;
    for (var c = 0u; c < CORNERS; c++) {
        var local = 0u;
        if (c < count) {
            let byte = r.triangle_at * 3u + c;
            local = (corners[byte >> 2u] >> ((byte & 3u) * 8u)) & 255u;
        }
        indices[slot * CORNERS + c] = (slot << 8u) | local;
    }
}
