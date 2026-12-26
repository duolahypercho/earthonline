// A ray's hit between the kernel that traces it and the kernel that shades it
// (rt_waves.rs, which also cuts `rt_hit_ex` into `rt_hit_trace` and
// `rt_hit_shade`). Every field is something only the query knows.
const RT_REC_NONE: u32 = 0u;    // no ray: nothing to shade
const RT_REC_SCREEN: u32 = 1u;  // the screen answered; `ids` is the sender's
const RT_REC_TRACED: u32 = 2u;  // the structure was walked; the rest is what it committed

struct RtHitRecord {
    // custom data, instance, geometry, primitive: which triangle of which instance
    ids: vec4u,
    // x state | kind << 8 | front face << 16, y t, zw barycentrics (all bits)
    hit: vec4u,
}

// A moving instance's world-to-object matrix by columns, the one the shading
// reads with surface lighting. The driver makes it from the instance's
// transform and no buffer of the scene holds it, so it cannot be fetched
// again. Kept apart: only a hit on a moving instance writes or reads one.
struct RtHitMatrix {
    c: array<vec4f, 3>,
}

fn rt_hit_store(h: RayIntersection) -> RtHitRecord {
    let bary = bitcast<vec2u>(h.barycentrics);
    return RtHitRecord(
        vec4u(h.instance_custom_data, h.instance_index, h.geometry_index, h.primitive_index),
        vec4u(RT_REC_TRACED | (h.kind << 8u) | select(0u, 1u << 16u, h.front_face), bitcast<u32>(h.t), bary.x, bary.y));
}

// Whether this hit's matrix is to be kept (`rt_hit_matrix`).
fn rt_hit_moving(r: RtHitRecord) -> bool {
    return (r.hit.x & 255u) == RT_REC_TRACED && ((r.hit.x >> 8u) & 255u) != RAY_QUERY_INTERSECTION_NONE
        && (r.ids.x & RT_DYN_BIT) != 0u;
}

fn rt_hit_matrix(h: RayIntersection) -> RtHitMatrix {
    let w = h.world_to_object;
    return RtHitMatrix(array<vec4f, 3>(vec4f(w[0], w[1].x), vec4f(w[1].yz, w[2].xy), vec4f(w[2].z, w[3])));
}

// The committed intersection `rt_hit_store` was given, as far as the shading
// reads it. `m` is read only where `rt_hit_moving`.
fn rt_hit_stored(r: RtHitRecord, m: RtHitMatrix) -> RayIntersection {
    var h: RayIntersection;
    h.kind = (r.hit.x >> 8u) & 255u;
    h.front_face = (r.hit.x & (1u << 16u)) != 0u;
    h.t = bitcast<f32>(r.hit.y);
    h.barycentrics = bitcast<vec2f>(r.hit.zw);
    h.instance_custom_data = r.ids.x;
    h.instance_index = r.ids.y;
    h.geometry_index = r.ids.z;
    h.primitive_index = r.ids.w;
    h.world_to_object = mat4x3f(m.c[0].xyz, vec3f(m.c[0].w, m.c[1].xy), vec3f(m.c[1].zw, m.c[2].x), m.c[2].yzw);
    return h;
}
