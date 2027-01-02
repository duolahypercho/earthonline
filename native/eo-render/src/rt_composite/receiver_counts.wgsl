// Diagnostic receiver taps, armed for one composite.
struct RcCounters {
    mode: u32, // 0 idle, 1 normals only, 2 tagged K available, 3 traced GI additions
    frame_lo: u32,
    frame_hi: u32,
    glass: atomic<u32>,
    rows: array<atomic<u32>, 40>,
    no_primary: atomic<u32>,
    invalid_sum: atomic<u32>,
    // Low/high words of the four class luminance sums, in units of 2^-24.
    light: array<atomic<u32>, 8>,
    // Count and up to 32 normalized pairs. One full-resolution invocation
    // owns each slot. The DI ray origin uses the even pixel in that cell.
    probes: array<u32, 65>,
    samples: array<atomic<u32>, 352>,
    // Per-probe winning depth, packed normal and diffuse response for the
    // matching clustered still. No independent texture lookup.
    surfaces: array<atomic<u32>, 192>,
    // Per class: supported edge, lit edge, and one lit pixel plus RGB.
    edges: array<atomic<u32>, 24>,
}
@group(0) @binding(21) var<storage, read_write> rc_counts: RcCounters;
fn rc_probe_pixel(i: u32) -> vec2i {
    let uv = bitcast<vec2f>(vec2u(rc_counts.probes[2u*i+1u], rc_counts.probes[2u*i+2u]));
    let hp = min(vec2i(floor(uv * rc_view.size.zw + vec2f(0.5))) / 2, max(vec2i(rc_view.size.zw) / 2 - vec2i(1), vec2i(0)));
    return 2 * hp;
}

// This mode has exclusive use of the DI probe rows. Count actual additions,
// including a valid black result. Leave rejected and faded pixels at zero.
fn rc_contact_add(p: vec2i, ao: f32, fade: f32, support: f32) {
    if (rc_counts.mode != 3u || (p.x & 1) != 0 || (p.y & 1) != 0) { return; }
    for (var i = 0u; i < rc_counts.probes[0]; i++) {
        if (any(rc_probe_pixel(i) != p)) { continue; }
        let off = 11u * i;
        if (atomicAdd(&rc_counts.samples[off], 1u) != 0u) { continue; }
        atomicStore(&rc_counts.samples[off+1u], u32(p.y) * u32(rc_view.size.z) + u32(p.x));
        atomicStore(&rc_counts.samples[off+2u], bitcast<u32>(ao));
        atomicStore(&rc_counts.samples[off+3u], bitcast<u32>(fade));
        atomicStore(&rc_counts.samples[off+4u], bitcast<u32>(support));
    }
}

var<private> rc_positive_tap: bool;
var<private> rc_nearest_di: bool;
var<private> rc_di_class: u32;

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

// Code 41 denotes the architectural glass exclusion, outside the four
// opaque classes. That slot carries geometry only, never a diffuse addend.
fn rc_save_receiver(p: vec2i, depth: f32, gn: vec4f, response: vec4f, code: u32,
                    contribution: vec3f, irradiance: vec3f, gain: vec3f) {
    if ((p.x & 1) == 0 && (p.y & 1) == 0) {
        for (var i = 0u; i < rc_counts.probes[0]; i++) {
            if (any(rc_probe_pixel(i) != p)) { continue; }
            let off = 11u * i;
            let base_surface = 6u * i;
            let n = vec3u(round(gn.xyz * 1023.));
            atomicStore(&rc_counts.surfaces[base_surface], bitcast<u32>(depth));
            atomicStore(&rc_counts.surfaces[base_surface+1u], n.x | (n.y << 10u) | (n.z << 20u));
            for (var j = 0u; j < 4u; j++) {
                atomicStore(&rc_counts.surfaces[base_surface+2u+j], bitcast<u32>(response[j]));
            }
            atomicStore(&rc_counts.samples[off], code);
            atomicStore(&rc_counts.samples[off+1u], u32(p.y) * u32(rc_view.size.z) + u32(p.x));
            for (var j = 0u; j < 3u; j++) {
                atomicStore(&rc_counts.samples[off+2u+j], bitcast<u32>(contribution[j]));
                atomicStore(&rc_counts.samples[off+5u+j], bitcast<u32>(irradiance[j]));
                atomicStore(&rc_counts.samples[off+8u+j], bitcast<u32>(gain[j]));
            }
        }
    }
}

fn rc_count_di(p: vec2i, depth: f32, gn: vec4f, response: vec4f, accepted: bool, contribution: vec3f,
               irradiance: vec3f, gain: vec3f) {
    var key = vec4f(0.);
    if (rc_counts.mode == 2u) { key = textureLoad(rc_gb_k, p, 0); }
    let index = rc_primary_class(gn.a, key);
    rc_di_class = index;
    let base = 10u * index;
    var bucket = 0u;
    if (any(response.rgb > vec3f(0.))) {
        if (!accepted) {
            bucket = select(1u, 2u, rc_positive_tap);
        } else {
            bucket = select(3u, 4u, any(contribution > vec3f(0.)));
            if (rc_nearest_di) { atomicAdd(&rc_counts.rows[base + 9u], 1u); }
        }
    }
    rc_save_receiver(p, depth, gn, response, 1u + index * 10u + bucket, contribution, irradiance, gain);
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

// Subset of rejected footprints. Never attribute these fresh samples to
// an accepted half-grid tap or include them in the filtered energy sum.
fn rc_count_edge(p: vec2i, contribution: vec3f) {
    let base = 6u * rc_di_class;
    atomicAdd(&rc_counts.edges[base], 1u);
    if (!any(contribution > vec3f(0.))) { return; }
    if (atomicAdd(&rc_counts.edges[base + 1u], 1u) == 0u) {
        atomicStore(&rc_counts.edges[base + 2u], u32(p.y) * u32(rc_view.size.z) + u32(p.x));
        for (var j = 0u; j < 3u; j++) {
            atomicStore(&rc_counts.edges[base + 3u + j], bitcast<u32>(contribution[j]));
        }
    }
}
