// Only appended to the opt-in forward light-field evidence shader.
const LF_SUPPORT_NO: u32 = 0xffffffffu;
const LF_SUPPORT_HEAD: u32 = 16u;
const LF_SUPPORT_CASCADE_WORDS: u32 = 8u;
const LF_SUPPORT_TAP_WORDS: u32 = 19u;
const LF_SUPPORT_TAP_BASE: u32 = LF_SUPPORT_HEAD + 3u * LF_SUPPORT_CASCADE_WORDS;
const LF_SUPPORT_ROW_WORDS: u32 = LF_SUPPORT_TAP_BASE + 24u * LF_SUPPORT_TAP_WORDS;

struct LfSupportControl {
    bounds: vec4u, // count, exit mode, minimum y, maximum y
    points: array<vec4u, 32>,
};
@group(1) @binding(5) var<uniform> lf_support_control: LfSupportControl;
@group(1) @binding(6) var<storage, read_write> lf_support_output: array<u32>;
var<private> lf_support_row: u32 = LF_SUPPORT_NO;
var<private> lf_support_tap: u32 = LF_SUPPORT_NO;

fn lf_support_begin(hp: vec2i, depth: f32) {
    if (lf.params.y == 0. || u32(hp.y) < lf_support_control.bounds.z ||
        u32(hp.y) > lf_support_control.bounds.w) { return; }
    for (var i = 0u; i < lf_support_control.bounds.x; i++) {
        if (all(vec2u(hp) == lf_support_control.points[i].xy)) {
            lf_support_row = i * LF_SUPPORT_ROW_WORDS;
            lf_support_output[lf_support_row] = 1u + (rc.update_counts.z & 0xffffffu);
            lf_support_output[lf_support_row + 1u] = u32(hp.x);
            lf_support_output[lf_support_row + 2u] = u32(hp.y);
            lf_support_output[lf_support_row + 3u] = select(2u, 1u, depth <= 0.);
            lf_support_output[lf_support_row + 4u] = bitcast<u32>(depth);
            lf_support_output[lf_support_row + 13u] = rc.update_counts.z;
            return;
        }
    }
}

fn lf_support_surface(world: vec3f, normal: vec3f) {
    if (lf_support_row == LF_SUPPORT_NO) { return; }
    let w = bitcast<vec3u>(world);
    let n = bitcast<vec3u>(normal);
    for (var i = 0u; i < 3u; i++) {
        lf_support_output[lf_support_row + 5u + i] = w[i];
        lf_support_output[lf_support_row + 8u + i] = n[i];
    }
}
fn lf_support_finish(confidence: f32, weight: f32) {
    if (lf_support_row == LF_SUPPORT_NO) { return; }
    lf_support_output[lf_support_row + 11u] = bitcast<u32>(confidence);
    lf_support_output[lf_support_row + 12u] = bitcast<u32>(weight);
}
fn lf_support_cascade(c: u32, stage: u32, edge: f32, total: f32, valid: f32, confidence: f32, spacing: f32) {
    if (lf_support_row == LF_SUPPORT_NO) { return; }
    let b = lf_support_row + LF_SUPPORT_HEAD + c * LF_SUPPORT_CASCADE_WORDS;
    lf_support_output[b] = stage;
    lf_support_output[b + 1u] = bitcast<u32>(edge);
    lf_support_output[b + 2u] = bitcast<u32>(total);
    lf_support_output[b + 3u] = bitcast<u32>(valid);
    lf_support_output[b + 4u] = bitcast<u32>(confidence);
    lf_support_output[b + 5u] = bitcast<u32>(spacing);
}
fn lf_support_corner(c: u32, i: u32, slot: vec3u, published: f32, tri: f32) {
    if (lf_support_row == LF_SUPPORT_NO) { return; }
    lf_support_tap = lf_support_row + LF_SUPPORT_TAP_BASE + (c * 8u + i) * LF_SUPPORT_TAP_WORDS;
    let b = lf_support_tap;
    lf_support_output[b] = 1u; // unpublished until an actual segment is attempted
    lf_support_output[b + 1u] = slot.x;
    lf_support_output[b + 2u] = slot.y;
    lf_support_output[b + 3u] = slot.z;
    lf_support_output[b + 4u] = bitcast<u32>(published);
    lf_support_output[b + 5u] = bitcast<u32>(tri);
}
fn lf_support_stage(stage: u32, weight: f32) {
    if (lf_support_tap == LF_SUPPORT_NO) { return; }
    lf_support_output[lf_support_tap] = stage;
    lf_support_output[lf_support_tap + 6u] = bitcast<u32>(weight);
}
fn lf_support_empty_ray(span: f32) {
    if (lf_support_tap == LF_SUPPORT_NO) { return; }
    lf_support_output[lf_support_tap + 7u] = bitcast<u32>(span);
    lf_support_output[lf_support_tap + 9u] = 2u; // degenerate segment: no ray
}
fn lf_support_ray(span: f32, h: RtHit) {
    if (lf_support_tap == LF_SUPPORT_NO) { return; }
    let b = lf_support_tap;
    lf_support_output[b + 7u] = bitcast<u32>(span);
    lf_support_output[b + 8u] = bitcast<u32>(h.t);
    lf_support_output[b + 9u] = 1u; // actual query
    lf_support_output[b + 10u] = h.lf_support_extra.x; // 0 miss, 1 triangle, 2 analytic water
    for (var i = 0u; i < 4u; i++) {
        lf_support_output[b + 11u + i] = h.lf_support_owner[i];
    }
    lf_support_output[b + 15u] = h.lf_support_extra.y; // geo base
    lf_support_output[b + 16u] = h.lf_support_extra.z; // dynamic kind
    lf_support_output[b + 17u] = h.lf_support_extra.w; // signed winding alignment
    lf_support_output[b + 18u] = select(0u, 1u, h.lf_support_facing_valid);
}

// lf-exit: opt-in sidecar
// Additional queries write only evidence. No visibility decision reads them.
const LF_EXIT_HEAD: u32 = 44u;
const LF_EXIT_TAP: u32 = 16u;
const LF_EXIT_NEAR: f32 = 0.05; // diagnostic envelope, not a bias
var<private> lf_exit_base: u32 = LF_SUPPORT_NO;
var<private> lf_exit_n: vec3f;

fn lf_exit_begin(i: u32, hp: vec2i) {
    let b = 32u * LF_SUPPORT_ROW_WORDS + i * (LF_EXIT_HEAD + 24u * LF_EXIT_TAP);
    lf_support_output[b] = rc.update_counts.z;
    lf_support_output[b + 1u] = u32(hp.x);
    lf_support_output[b + 2u] = u32(hp.y);
    lf_support_output[b + 3u] = lf_support_control.bounds.y;
    if (lf_support_control.bounds.y != 2u) { return; }
    lf_exit_base = b;
    for (var j = 0u; j < 10u; j++) {
        let pair = lf_support_control.points[j].zw;
        lf_support_output[b + 4u + 2u * j] = pair.x;
        lf_support_output[b + 5u + 2u * j] = pair.y;
    }
}

fn lf_exit_player(h: RtHit) -> bool {
    let id = lf_support_control.points[0].zw;
    let mesh = lf_support_control.points[1].zw;
    return lf_exit_base != LF_SUPPORT_NO && h.lf_support_extra.x == 1u &&
        all(h.lf_support_owner.xy == id) && h.lf_support_owner.z == 0u &&
        h.lf_support_owner.w < mesh.y && h.lf_support_extra.y == mesh.x &&
        h.lf_support_extra.z == RT_DYN_KIND_PERSON;
}

fn lf_exit_vn(i: u32) -> vec3f {
    return unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + i * 5u + 3u]).xyz;
}

// Eight words common to the camera and continuation. The original ray
// retains its full existing support entry, including signed winding.
fn lf_exit_hit(b: u32, h: RtHit) {
    lf_support_output[b] = h.lf_support_extra.x;
    lf_support_output[b + 1u] = bitcast<u32>(select(0., h.t, h.hit));
    for (var i = 0u; i < 4u; i++) {
        lf_support_output[b + 2u + i] = h.lf_support_owner[i];
    }
    lf_support_output[b + 6u] = h.lf_support_extra.y;
    lf_support_output[b + 7u] = h.lf_support_extra.z;
}

fn lf_exit_projection(b: u32, d: vec3f, h: RtHit) {
    lf_support_output[b] = 1u;
    lf_support_output[b + 1u] = bitcast<u32>(dot(lf_exit_n, d));
    if (!lf_exit_player(h) || !h.lf_support_facing_valid) { return; }
    for (var i = 0u; i < 4u; i++) {
        lf_support_output[b + 2u + i] = bitcast<u32>(h.lf_exit_align[i]);
    }
    lf_support_output[b + 6u] = select(1u, 2u, h.lf_exit_smooth);
    lf_support_output[b + 7u] = h.lf_support_extra.w;
}

fn lf_exit_surface(world: vec3f, n: vec3f, bias: f32) {
    if (lf_exit_base == LF_SUPPORT_NO) { return; }
    lf_exit_n = n * inverseSqrt(max(dot(n,n), 1e-12));
    let origin = world + lf_exit_n * bias;
    let delta = lf.cam.xyz - origin;
    let dist = length(delta);
    let span = min(dist, LF_EXIT_NEAR);
    if (!(span > 1e-5)) { return; }
    let d = delta / dist;
    let b = lf_exit_base + 24u;
    for (var i = 0u; i < 3u; i++) {
        lf_support_output[b + i] = bitcast<u32>(origin[i]);
    }
    lf_support_output[b + 3u] = bitcast<u32>(span);
    let shell = rt_hit_ex(origin, d, 1e-5, span, false, span + 1.);
    lf_exit_projection(b + 4u, d, shell);
    lf_exit_hit(b + 12u, shell);
}

fn lf_exit_ray(origin: vec3f, d: vec3f, span: f32, h: RtHit) {
    if (lf_exit_base == LF_SUPPORT_NO || lf_support_tap == LF_SUPPORT_NO) { return; }
    let i = (lf_support_tap - lf_support_row - LF_SUPPORT_TAP_BASE) / LF_SUPPORT_TAP_WORDS;
    let b = lf_exit_base + LF_EXIT_HEAD + i * LF_EXIT_TAP;
    lf_exit_projection(b, d, h);
    // Keep orientation disagreements: an outgoing receiver direction alone
    // does not establish which side of a posed triangle it crosses.
    if (!lf_exit_player(h) || !(h.t > 0. && h.t <= LF_EXIT_NEAR && dot(lf_exit_n, d) > 0.)) { return; }
    let start = bitcast<f32>(bitcast<u32>(h.t) + 1u);
    if (!(start < span)) { return; }
    lf_support_output[b] = 2u;
    lf_support_output[b + 7u] = bitcast<u32>(start);
    let farther_hit = rt_hit_ex(origin, d, start, span, false, span + 1.);
    lf_exit_hit(b + 8u, farther_hit);
}
