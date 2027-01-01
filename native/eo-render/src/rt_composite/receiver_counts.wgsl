// Only compiled for a fixed ReSTIR DI capture. Armed for one composite.
struct RcCounters {
    mode: u32, // 0 idle, 1 normals only, 2 tagged K available
    frame_lo: u32,
    frame_hi: u32,
    glass: atomic<u32>,
    rows: array<atomic<u32>, 40>,
    no_primary: atomic<u32>,
    reserved: u32,
}
@group(0) @binding(21) var<storage, read_write> rc_counts: RcCounters;
var<private> rc_positive_tap: bool;
var<private> rc_nearest_di: bool;

fn rc_primary_class(alpha: f32, key: vec4f) -> u32 {
    if (alpha < 0.5) { return 3u; } // packed person
    if (all(key == vec4f(0., 0., 0., -1.))) { return 1u; }
    if (all(key == vec4f(0., 0., 0., -2.))) { return 2u; }
    return 0u;
}

fn rc_count_di(p: vec2i, alpha: f32, response: vec3f, accepted: bool, contribution: vec3f) {
    var key = vec4f(0.);
    if (rc_counts.mode == 2u) { key = textureLoad(rc_gb_k, p, 0); }
    let base = 10u * rc_primary_class(alpha, key);
    var bucket = 0u;
    if (any(response > vec3f(0.))) {
        if (!accepted) {
            bucket = select(1u, 2u, rc_positive_tap);
        } else {
            bucket = select(3u, 4u, any(contribution > vec3f(0.)));
            if (rc_nearest_di) { atomicAdd(&rc_counts.rows[base + 9u], 1u); }
        }
    }
    let prior = atomicAdd(&rc_counts.rows[base + bucket], 1u);
    // A single invocation owns this positive sample. Read only after pass completion.
    if (bucket == 4u && prior == 0u) {
        atomicStore(&rc_counts.rows[base + 5u], u32(p.y) * u32(rc_view.size.z) + u32(p.x));
        atomicStore(&rc_counts.rows[base + 6u], bitcast<u32>(contribution.r));
        atomicStore(&rc_counts.rows[base + 7u], bitcast<u32>(contribution.g));
        atomicStore(&rc_counts.rows[base + 8u], bitcast<u32>(contribution.b));
    }
}
