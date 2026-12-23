// (`--light-field-link-history`; history.rs) The feed's link answers, kept from one frame to
// the next. Per half-resolution pixel three words: the visible bits (3 cascades x 8 corners)
// with the low byte of the key, the known bits with the key's ninth bit and the age, and the
// view depth. history.rs splices the calls into the feed; nothing here is in the shader
// without the switch.

struct LfHistory {
    // this frame's camera-relative position -> last frame's clip
    prev: mat4x4<f32>,
    // x frame count, y 1 with a usable last frame, z log2 of the rotation's tile, w spare
    info: vec4<u32>,
};
@group(1) @binding(7) var<uniform> lf_hist: LfHistory;
@group(1) @binding(8) var<storage, read> lf_hist_prev: array<u32>;
@group(1) @binding(9) var<storage, read_write> lf_hist_next: array<u32>;

var<private> lf_hist_old_vis: u32;
var<private> lf_hist_old_known: u32;
var<private> lf_hist_old_key: u32;
var<private> lf_hist_usable: u32;
var<private> lf_hist_vis: u32;
var<private> lf_hist_known: u32;
var<private> lf_hist_key: u32;
// frames since this answer's pixel last traced every corner
var<private> lf_hist_age: u32;
var<private> lf_hist_posed: bool;

// One pixel in eight (by tiles) traces every corner again, each in turn.
fn lf_hist_due(hp: vec2<u32>, frame: u32, shift: u32) -> bool {
    let t = hp >> vec2<u32>(shift);
    return ((t.x + 3u * t.y + frame) & 7u) == 0u;
}

fn lf_hist_screen(q: vec4<f32>, dims: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5) * dims;
}

// The view depth last frame's camera saw at pixel position `at` on the receiver's plane
// through `p` (1/w is affine over the screen on a plane). `q` is `p` in that clip space.
fn lf_hist_plane_depth(p: vec3<f32>, n: vec3<f32>, q: vec4<f32>, at: vec2<f32>, dims: vec2<f32>) -> f32 {
    let t1 = normalize(cross(n, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.5)));
    let t2 = cross(n, t1);
    let q1 = lf_hist.prev * vec4<f32>(p + t1 * (0.05 * q.w), 1.0);
    let q2 = lf_hist.prev * vec4<f32>(p + t2 * (0.05 * q.w), 1.0);
    if (!(q1.w > 0.0 && q2.w > 0.0)) {
        return q.w;
    }
    let s = lf_hist_screen(q, dims);
    let a = lf_hist_screen(q1, dims) - s;
    let b = lf_hist_screen(q2, dims) - s;
    let d = at - s;
    let det = a.x * b.y - a.y * b.x;
    if (!(abs(det) > 1e-6)) {
        return q.w;
    }
    let u = (d.x * b.y - d.y * b.x) / det;
    let v = (a.x * d.y - a.y * d.x) / det;
    let r = 1.0 / q.w;
    let inv = r + u * (1.0 / q1.w - r) + v * (1.0 / q2.w - r);
    // behind the eye: no stored depth is near a negative one
    return select(-1.0, 1.0 / inv, inv > 0.0);
}

// Find last frame's record of the receiver at camera-relative `p`.
fn lf_hist_begin(hp: vec2<i32>, p: vec3<f32>, n: vec3<f32>) {
    lf_hist_old_vis = 0u;
    lf_hist_old_known = 0u;
    lf_hist_old_key = 0u;
    lf_hist_usable = 0u;
    lf_hist_vis = 0u;
    lf_hist_known = 0u;
    lf_hist_key = 0u;
    lf_hist_age = 0u;
    if (lf_hist.info.y == 0u || lf_hist_due(vec2<u32>(hp), lf_hist.info.x, lf_hist.info.z)) {
        return;
    }
    let q = lf_hist.prev * vec4<f32>(p, 1.0);
    if (!(q.w > 0.0)) {
        return;
    }
    let dims = vec2<f32>(lf.size.zw);
    // half pixel h was made at full pixel centre 2h + 0.5: the nearest one
    let h = floor((lf_hist_screen(q, dims) + 0.5) * 0.5);
    if (!(all(h >= vec2<f32>(0.0)) && all(h < vec2<f32>(lf.size.xy)))) {
        return;
    }
    let i = 3u * (u32(h.y) * lf.size.x + u32(h.x));
    let w1 = lf_hist_prev[i + 1u];
    let age = w1 >> 25u;
    let depth = bitcast<f32>(lf_hist_prev[i + 2u]);
    if (age >= 7u || !(depth > 0.0)) {
        return;
    }
    let want = lf_hist_plane_depth(p, n, q, h * 2.0 + 0.5, dims);
    if (!(abs(depth - want) <= 0.005 * want + 0.002)) {
        return;
    }
    let w0 = lf_hist_prev[i];
    lf_hist_old_vis = w0 & 0xffffffu;
    lf_hist_old_known = w1 & 0xffffffu;
    lf_hist_old_key = (w0 >> 24u) | (((w1 >> 24u) & 1u) << 8u);
    lf_hist_age = age + 1u;
}

// The base corner of cascade `c`, as a world cell (a grid scroll does not change it). Its
// low bit on each axis is the key: a base one cell away differs, and no accepted history is
// two cells away.
fn lf_hist_cascade(c: u32, cell: vec3<i32>) {
    let b = bitcast<vec3<u32>>(cell) & vec3<u32>(1u);
    let key = b.x | (b.y << 1u) | (b.z << 2u);
    lf_hist_key |= key << (3u * c);
    lf_hist_usable = select(0u, 0xffu << (8u * c), ((lf_hist_old_key >> (3u * c)) & 7u) == key);
}

// Whether static geometry that changed this frame (rt_scene.rs `StaticChanges`) can cross
// the segment.
fn lf_hist_changed(a: vec3<f32>, b: vec3<f32>) -> bool {
    let lo = min(a, b);
    let hi = max(a, b);
    for (var i = 0u; i < min(u32(rt_water.lights.w), 4u); i++) {
        if (all(rt_water.changes[i][0].xyz <= hi) && all(rt_water.changes[i][1].xyz >= lo)) {
            return true;
        }
    }
    return false;
}

fn lf_hist_connected(c: u32, i: u32, origin: vec3<f32>, probe: vec3<f32>) -> bool {
    let bit = 1u << (8u * c + i);
    if ((lf_hist_old_known & lf_hist_usable & bit) != 0u && !lf_hist_changed(origin, probe)) {
        let kept = (lf_hist_old_vis & bit) != 0u;
        lf_hist_known |= bit;
        lf_hist_vis |= select(0u, bit, kept);
        return kept;
    }
    lf_hist_posed = false;
    let open = lrc_connected(origin, probe);
    // an answer a posed body had a part in is not kept
    if (!lf_hist_posed) {
        lf_hist_known |= bit;
        lf_hist_vis |= select(0u, bit, open);
    }
    return open;
}

fn lf_hist_store(hp: vec2<i32>, depth: f32) {
    let i = 3u * (u32(hp.y) * lf.size.x + u32(hp.x));
    lf_hist_next[i] = lf_hist_vis | ((lf_hist_key & 0xffu) << 24u);
    lf_hist_next[i + 1u] = lf_hist_known | (((lf_hist_key >> 8u) & 1u) << 24u) | (lf_hist_age << 25u);
    lf_hist_next[i + 2u] = bitcast<u32>(depth);
}

// A pixel without a receiver keeps nothing (the buffer holds the frame before last's).
fn lf_hist_empty(hp: vec2<i32>) {
    let i = 3u * (u32(hp.y) * lf.size.x + u32(hp.x));
    lf_hist_next[i] = 0u;
    lf_hist_next[i + 1u] = 0u;
    lf_hist_next[i + 2u] = 0u;
}
