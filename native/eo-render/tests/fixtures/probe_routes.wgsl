// Inspector-only, one writer per valid direction in the first dispatch.
// The second dispatch reads exactly the lanes contributing to its integral.
// Bits 0..2 reason, 3..9 positive directions, 10..30 three UNORM7 shares.
// Bit 31 distinguishes these observations from the support-only encoding.
fn lp_route_word(reason: u32, directions: u32, shares: vec3f) -> u32 {
    let total = dot(shares, vec3f(1.));
    if (!(total > 0.) || !all(shares >= vec3f(0.))) {
        return reason | (directions << 8u);
    }
    let q = vec3u(round(saturate(shares / total) * 127.));
    return 0x80000000u | reason | (directions << 3u) |
        (q.x << 10u) | (q.y << 17u) | (q.z << 24u);
}

// lp:observed-storage
struct LpObservation {
    counts: array<atomic<u32>, 8>,
    source: array<u32>,
}

@group(2) @binding(16) var<storage, read_write> lp_observed: LpObservation;
var<private> lp_tag: u32;
var<private> lp_refused: u32;
var<private> lp_shares: vec3f;
var<private> lp_unknown: bool;

fn lp_atlas_lane(p: vec2u) -> u32 {
    return p.x + p.y * lp_grid(rt.size.zw).x * 8u;
}

fn lp_has_tags() -> bool {
    let size = lp_grid(rt.size.zw);
    return size.x * size.y * 64u <= arrayLength(&lp_observed.source);
}

fn lp_record_route(p: vec2u, hardware: bool, route: u32) {
    if (lp_has_tags()) {
        lp_observed.source[lp_atlas_lane(p)] = select(1u, route, hardware);
    }
}

fn lp_observe_incident(p: vec2u, weight: f32) {
    if (!lp_has_tags()) { lp_unknown = true; return; }
    let source = lp_observed.source[lp_atlas_lane(p)];
    if (source < 1u || source > 3u) { lp_unknown = true; return; }
    lp_shares[source - 1u] += weight;
}

fn lp_observe_primary(hardware: bool, valid: bool) -> u32 {
    var weights = vec3f(0.);
    let source = select(1u, lp_tag, hardware);
    if (valid && source >= 1u && source <= 3u) { weights[source - 1u] = 1.; }
    return lp_route_word(lp_refused, 0u, weights);
}
