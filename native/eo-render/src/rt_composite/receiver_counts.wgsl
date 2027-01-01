// Only compiled for a fixed ReSTIR DI capture. Armed for one composite.
struct RcCounters {
    mode: u32, // 0 idle, 1 normals only, 2 tagged K available
    frame_lo: u32,
    frame_hi: u32,
    glass: atomic<u32>,
    rows: array<atomic<u32>, 40>,
    no_primary: atomic<u32>,
    invalid_sum: atomic<u32>,
    // Low/high words of the four class luminance sums, in units of 2^-24.
    light: array<atomic<u32>, 8>,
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

// Accumulate the positive addend, before blend or temporal resolve.
// Split Q40.24 across portable u32 atomics. Every wrapping addition
// contributes exactly one carry, independent of invocation order.
fn rc_add_light(index: u32, rgb: vec3f) {
    let y = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
    if (!(y >= 0. && y < 4294967296.)) {
        atomicOr(&rc_counts.invalid_sum, 1u << index);
        return;
    }
    let high = u32(y / 256.);
    let low = u32(round((y - f32(high) * 256.) * 16777216.));
    let before = atomicAdd(&rc_counts.light[2u * index], low);
    let increment = high + select(0u, 1u, before > 0xffffffffu - low);
    if (increment != 0u) {
        let prev = atomicAdd(&rc_counts.light[2u * index + 1u], increment);
        if (prev > 0xffffffffu - increment) {
            atomicOr(&rc_counts.invalid_sum, 1u << index);
        }
    }
}

fn rc_count_di(p: vec2i, alpha: f32, response: vec3f, accepted: bool, contribution: vec3f) {
    var key = vec4f(0.);
    if (rc_counts.mode == 2u) { key = textureLoad(rc_gb_k, p, 0); }
    let index = rc_primary_class(alpha, key);
    let base = 10u * index;
    var bucket = 0u;
    if (any(response > vec3f(0.))) {
        if (!accepted) {
            bucket = select(1u, 2u, rc_positive_tap);
        } else {
            bucket = select(3u, 4u, any(contribution > vec3f(0.)));
            if (rc_nearest_di) { atomicAdd(&rc_counts.rows[base + 9u], 1u); }
        }
    }
    if (bucket == 4u) { rc_add_light(index, contribution); }
    let prior = atomicAdd(&rc_counts.rows[base + bucket], 1u);
    // A single invocation owns this positive sample. Read only after pass completion.
    if (bucket == 4u && prior == 0u) {
        atomicStore(&rc_counts.rows[base + 5u], u32(p.y) * u32(rc_view.size.z) + u32(p.x));
        atomicStore(&rc_counts.rows[base + 6u], bitcast<u32>(contribution.r));
        atomicStore(&rc_counts.rows[base + 7u], bitcast<u32>(contribution.g));
        atomicStore(&rc_counts.rows[base + 8u], bitcast<u32>(contribution.b));
    }
}
