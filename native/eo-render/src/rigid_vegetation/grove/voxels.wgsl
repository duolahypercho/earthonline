
// A grove marker draws one six-corner surface element per occupied cell.
// The unmodified prop vertex functions own displacement and clipping in
// all views. The bound stream is per-vertex, so the tagged instance_index
// selects only a record in this grove's private visibility buffer.
// Batched blade instance numbers can also reach the tagged range. Their
// own source marker wins even on a far cascade with many visible blades.
fn pr_grove_marker(ii: u32, vi: u32, other_marker: bool) -> bool {
    return PR_GROVE_VOXELS && (ii & 0xc0000000u) == PR_GROVE_TAG
        && vi < 6u && !other_marker;
}

// Chunks contain two four-word role headers then 128 four-word records.
// The final chunk may be short. A tag byte carries role and local brick.
fn pr_grove_chunk(ii: u32) -> u32 {
    return ((ii - PR_GROVE_TAG) >> 7u) * 520u;
}

fn pr_grove_record(ii: u32) -> u32 {
    return pr_grove_chunk(ii) + 8u + (ii & 127u) * 4u;
}

fn pr_grove_header(ii: u32, color: u32) -> u32 {
    return pr_grove_chunk(ii) + (color >> 31u) * 4u;
}

fn pr_grove_block(header: u32, relative: u32, color: u32) -> u32 {
    return header + relative + ((color >> 24u) & 127u) * 5u;
}

// Native brick masks are bit-reversed. The fifth word stores the first
// attribute in chunk order, then the support joint. Select the ranked
// occupied bit, skipping an entire 32-bit lane when possible.
fn pr_grove_bit(ii: u32, mask: vec2u, first_joint: u32) -> u32 {
    var rank = (ii & 127u) - (first_joint & 65535u);
    let low = reverseBits(mask.y);
    let preceding = countOneBits(low);
    let upper = rank >= preceding;
    var bits = select(low, reverseBits(mask.x), upper);
    if (upper) { rank -= preceding; }
    for (var k = 0u; k < rank && bits != 0u; k++) {
        bits = bits & (bits - 1u);
    }
    return select(0u, 32u, upper) + countTrailingZeros(bits);
}

fn pr_grove_coord(bits: u32) -> i32 {
    return bitcast<i32>(bits << 13u) >> 13u;
}

fn pr_grove_vertex(vi: u32, material: u32, bit: u32, payload: vec4u, brick: vec4u) -> PrPageVertex {
    let anchor = vec3i(pr_grove_coord(brick.z >> 6u),
        pr_grove_coord((brick.z >> 25u) | (brick.w << 7u)),
        pr_grove_coord(brick.w >> 12u));
    let cell = vec3u(bit, bit >> 2u, bit >> 4u) & vec3u(3u);
    let center = (vec3f(anchor + vec3i(cell)) + vec3f(0.5)) * PR_GROVE_PITCH;
    let mask_bit = 63u - bit;
    let occupied = (brick[mask_bit >> 5u] & (1u << (mask_bit & 31u))) != 0u;
    let sample_n = unpack4x8snorm(payload.x);
    let n = normalize(sample_n.xyz);
    let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(n.y) > 0.9);
    let tangent = normalize(cross(up, n));
    let side = cross(n, tangent);
    let corners = array<vec2f, 6>(vec2f(-1., -1.), vec2f(1., -1.), vec2f(1., 1.),
        vec2f(-1., -1.), vec2f(1., 1.), vec2f(-1., 1.));
    let xy = corners[vi];
    // The sampled coverage is an area fraction. Preserve area when
    // expanding the footprint in the plane of the sampled surface.
    let radius = select(0., 0.5 * PR_GROVE_PITCH * sqrt(sample_n.w), occupied);
    let p = center + radius * (xy.x * tangent + xy.y * side);
    return PrPageVertex(p, vec4f(n, 0.), unpack2x16unorm(payload.z),
        unpack4x8unorm(payload.y | 0xff000000u), material, bitcast<f32>(payload.w));
}
