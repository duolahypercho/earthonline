// Only appended to the opt-in forward light-field evidence shader.
const LF_SUPPORT_NO: u32 = 0xffffffffu;
const LF_SUPPORT_HEAD: u32 = 16u;
const LF_SUPPORT_CASCADE_WORDS: u32 = 8u;
const LF_SUPPORT_TAP_WORDS: u32 = 19u;
const LF_SUPPORT_TAP_BASE: u32 = LF_SUPPORT_HEAD + 3u * LF_SUPPORT_CASCADE_WORDS;
const LF_SUPPORT_ROW_WORDS: u32 = LF_SUPPORT_TAP_BASE + 24u * LF_SUPPORT_TAP_WORDS;

struct LfSupportControl {
    bounds: vec4u, // count, unused, minimum y, maximum y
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
