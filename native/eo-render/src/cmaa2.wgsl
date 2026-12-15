// Pure-WGSL Conservative Morphological Anti-Aliasing 2 (CMAA2) compute pass (`--cmaa2` / `--no-cmaa2`).
//
// Two-dispatch spatial anti-aliasing running on native `out_size` HDR (`Rgba16Float`)
// with zero temporal history and zero ghosting:
//   1. `cmaa2_detect_edges`: symmetrical canonical right/bottom perceptual edge detection
//      with CMAA2 Local Contrast Adaptation (suppressing noisy 4K brick/foliage micro-contrast
//      while preserving clean geometric silhouettes), written to portable `r32uint` storage.
//   2. `cmaa2_blend`: exact symmetric 4-bit edge reconstruction, 1-px line/dot and U-shape
//      preservation (keeping 90-deg window frames, brick courses, and text crisp), Z-shape
//      analytical trapezoid coverage + conservative one-sided L-shape sub-pixel blending in
//      perceptual HDR space with channel-wise [min, max] firefly clamping and verbatim `.a`
//      preservation for downstream `--cine-camera` DoF.

struct Cmaa2Uniform {
    // xy = (width, height), zw = unused
    dims: vec4<u32>,
    // x = exposure, y = edge_threshold, z = local_contrast_adaptation, w = max_blend
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Cmaa2Uniform;
@group(0) @binding(1) var cmaa_src: texture_2d<f32>;
@group(0) @binding(2) var cmaa_edges_out: texture_storage_2d<r32uint, write>;
@group(0) @binding(3) var cmaa_edges_in: texture_2d<u32>;
@group(0) @binding(4) var cmaa_out: texture_storage_2d<rgba16float, write>;

const CMAA_EDGE_RIGHT: u32 = 1u;
const CMAA_EDGE_BOTTOM: u32 = 2u;
const CMAA_MAX_LINE_LEN: i32 = 16;

/// Exposure-normalized Karis + gamma-2 perceptual encoding for HDR input.
fn cmaa_to_perceptual(c: vec3<f32>, exposure: f32) -> vec3<f32> {
    let v = max(c, vec3<f32>(0.0)) * max(exposure, 1e-4);
    let tm = clamp(v / (vec3<f32>(1.0) + v), vec3<f32>(0.0), vec3<f32>(0.9995));
    return sqrt(tm);
}

/// Exact inverse of `cmaa_to_perceptual`, clamped to `[lo, hi]` so no firefly or NaN can appear.
fn cmaa_from_perceptual(p: vec3<f32>, exposure: f32, lo: vec3<f32>, hi: vec3<f32>) -> vec3<f32> {
    let pc = clamp(p, vec3<f32>(0.0), vec3<f32>(0.999749));
    let tm = pc * pc;
    let raw = (tm / max(vec3<f32>(1.0) - tm, vec3<f32>(5e-4))) / max(exposure, 1e-4);
    return clamp(raw, lo, hi);
}

/// Perceptual Rec.709 color contrast between two perceptual-space pixels (`0.0..=1.0`).
fn cmaa_edge_contrast(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = abs(a - b);
    return dot(d, vec3<f32>(0.2126, 0.7152, 0.0722)) * 0.75 + max(d.r, max(d.g, d.b)) * 0.25;
}

fn cmaa_load_perceptual(p: vec2<i32>, dims: vec2<i32>, exposure: f32) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), dims - vec2<i32>(1));
    return cmaa_to_perceptual(textureLoad(cmaa_src, q, 0).rgb, exposure);
}

fn cmaa_load_edge(x: i32, y: i32, dims: vec2<i32>) -> u32 {
    if (x < 0 || y < 0 || x >= dims.x || y >= dims.y) {
        return 0u;
    }
    return textureLoad(cmaa_edges_in, vec2<i32>(x, y), 0).r;
}

fn cmaa_has_right(x: i32, y: i32, dims: vec2<i32>) -> bool {
    return (cmaa_load_edge(x, y, dims) & CMAA_EDGE_RIGHT) != 0u;
}

fn cmaa_has_bottom(x: i32, y: i32, dims: vec2<i32>) -> bool {
    return (cmaa_load_edge(x, y, dims) & CMAA_EDGE_BOTTOM) != 0u;
}

fn cmaa_has_left(x: i32, y: i32, dims: vec2<i32>) -> bool {
    return (cmaa_load_edge(x - 1, y, dims) & CMAA_EDGE_RIGHT) != 0u;
}

fn cmaa_has_top(x: i32, y: i32, dims: vec2<i32>) -> bool {
    return (cmaa_load_edge(x, y - 1, dims) & CMAA_EDGE_BOTTOM) != 0u;
}

/// Evaluate CMAA2 shape coverage weight (`0.0..=0.5`) along an edge run given distances
/// `dist_a`, `dist_b` to the two ends and whether each end turns toward the pixel's own side
/// (`same_*`) or the opposite side (`opp_*`).
///
/// - U-shapes (`step_a == step_b != 0`) and straight lines (`step_a == 0 && step_b == 0`) return `0.0`.
/// - Z-shapes (`step_a * step_b < 0`) return exact analytical trapezoid coverage (`0.25` for `len == 1`).
/// - One-sided L-shapes (`len >= 2`) return conservative corner coverage capped to `k < min(len / 2, 4)`.
fn cmaa_eval_shape(dist_a: i32, dist_b: i32, same_a: bool, opp_a: bool, same_b: bool, opp_b: bool) -> f32 {
    let step_a = select(0, -1, same_a && !opp_a) + select(0, 1, opp_a && !same_a);
    let step_b = select(0, -1, same_b && !opp_b) + select(0, 1, opp_b && !same_b);
    if (step_a * step_b > 0 || (step_a == 0 && step_b == 0)) {
        return 0.0;
    }
    if (step_a != -1 && step_b != -1) {
        return 0.0;
    }
    let len = dist_a + dist_b + 1;
    let k = select(dist_b, dist_a, step_a == -1);
    if (step_a * step_b < 0) {
        if (len == 1) {
            return 0.25;
        }
        return 0.5 * clamp(1.0 - (f32(k) + 0.5) / (0.5 * f32(len)), 0.0, 1.0);
    }
    if (len >= 2 && k < min(len / 2, 4)) {
        return 0.35 * clamp(1.0 - (f32(k) + 0.5) / (0.5 * f32(len)), 0.0, 1.0);
    }
    return 0.0;
}

/// Trace a horizontal edge (`edge_y` separating `y_same` and `y_opp`) left and right from `p.x`
/// and return the sub-pixel blend weight toward `(p.x, y_opp)`.
fn cmaa_trace_horiz(p: vec2<i32>, edge_y: i32, y_same: i32, y_opp: i32, dims: vec2<i32>) -> f32 {
    var dist_l = 0;
    var xl = p.x;
    for (var i = 0; i < CMAA_MAX_LINE_LEN; i = i + 1) {
        if (cmaa_has_left(xl, y_same, dims) || cmaa_has_left(xl, y_opp, dims)) {
            break;
        }
        if (xl <= 0 || !cmaa_has_bottom(xl - 1, edge_y, dims)) {
            break;
        }
        xl = xl - 1;
        dist_l = dist_l + 1;
    }
    var dist_r = 0;
    var xr = p.x;
    for (var i = 0; i < CMAA_MAX_LINE_LEN; i = i + 1) {
        if (cmaa_has_right(xr, y_same, dims) || cmaa_has_right(xr, y_opp, dims)) {
            break;
        }
        if (xr + 1 >= dims.x || !cmaa_has_bottom(xr + 1, edge_y, dims)) {
            break;
        }
        xr = xr + 1;
        dist_r = dist_r + 1;
    }
    let same_l = cmaa_has_left(xl, y_same, dims);
    let opp_l = cmaa_has_left(xl, y_opp, dims);
    let same_r = cmaa_has_right(xr, y_same, dims);
    let opp_r = cmaa_has_right(xr, y_opp, dims);
    return cmaa_eval_shape(dist_l, dist_r, same_l, opp_l, same_r, opp_r);
}

/// Trace a vertical edge (`edge_x` separating `x_same` and `x_opp`) up and down from `p.y`
/// and return the sub-pixel blend weight toward `(x_opp, p.y)`.
fn cmaa_trace_vert(p: vec2<i32>, edge_x: i32, x_same: i32, x_opp: i32, dims: vec2<i32>) -> f32 {
    var dist_t = 0;
    var yt = p.y;
    for (var i = 0; i < CMAA_MAX_LINE_LEN; i = i + 1) {
        if (cmaa_has_top(x_same, yt, dims) || cmaa_has_top(x_opp, yt, dims)) {
            break;
        }
        if (yt <= 0 || !cmaa_has_right(edge_x, yt - 1, dims)) {
            break;
        }
        yt = yt - 1;
        dist_t = dist_t + 1;
    }
    var dist_b = 0;
    var yb = p.y;
    for (var i = 0; i < CMAA_MAX_LINE_LEN; i = i + 1) {
        if (cmaa_has_bottom(x_same, yb, dims) || cmaa_has_bottom(x_opp, yb, dims)) {
            break;
        }
        if (yb + 1 >= dims.y || !cmaa_has_right(edge_x, yb + 1, dims)) {
            break;
        }
        yb = yb + 1;
        dist_b = dist_b + 1;
    }
    let same_t = cmaa_has_top(x_same, yt, dims);
    let opp_t = cmaa_has_top(x_opp, yt, dims);
    let same_b = cmaa_has_bottom(x_same, yb, dims);
    let opp_b = cmaa_has_bottom(x_opp, yb, dims);
    return cmaa_eval_shape(dist_t, dist_b, same_t, opp_t, same_b, opp_b);
}

@compute @workgroup_size(8, 8, 1)
fn cmaa2_detect_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(i32(u.dims.x), i32(u.dims.y));
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let exposure = u.params.x;
    let threshold = u.params.y;
    let lca = u.params.z;

    let pc = cmaa_load_perceptual(p, dims, exposure);
    let pr = cmaa_load_perceptual(p + vec2<i32>(1, 0), dims, exposure);
    let pb = cmaa_load_perceptual(p + vec2<i32>(0, 1), dims, exposure);
    let pl = cmaa_load_perceptual(p + vec2<i32>(-1, 0), dims, exposure);
    let pt = cmaa_load_perceptual(p + vec2<i32>(0, -1), dims, exposure);
    let pr2 = cmaa_load_perceptual(p + vec2<i32>(2, 0), dims, exposure);
    let pb2 = cmaa_load_perceptual(p + vec2<i32>(0, 2), dims, exposure);

    var mask = 0u;
    if (p.x + 1 < dims.x) {
        let e_r = cmaa_edge_contrast(pc, pr);
        let par_l = select(0.0, cmaa_edge_contrast(pl, pc), p.x > 0);
        let par_r = select(0.0, cmaa_edge_contrast(pr, pr2), p.x + 2 < dims.x);
        if (e_r - lca * max(par_l, par_r) > threshold) {
            mask = mask | CMAA_EDGE_RIGHT;
        }
    }
    if (p.y + 1 < dims.y) {
        let e_b = cmaa_edge_contrast(pc, pb);
        let par_t = select(0.0, cmaa_edge_contrast(pt, pc), p.y > 0);
        let par_b = select(0.0, cmaa_edge_contrast(pb, pb2), p.y + 2 < dims.y);
        if (e_b - lca * max(par_t, par_b) > threshold) {
            mask = mask | CMAA_EDGE_BOTTOM;
        }
    }
    textureStore(cmaa_edges_out, p, vec4<u32>(mask, 0u, 0u, 0u));
}

@compute @workgroup_size(8, 8, 1)
fn cmaa2_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(i32(u.dims.x), i32(u.dims.y));
    let p = vec2<i32>(i32(gid.x), i32(gid.y));
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }

    let src_px = textureLoad(cmaa_src, p, 0);
    let center_e = textureLoad(cmaa_edges_in, p, 0).r;
    let r = (center_e & CMAA_EDGE_RIGHT) != 0u;
    let b = (center_e & CMAA_EDGE_BOTTOM) != 0u;
    let l = p.x > 0 && ((textureLoad(cmaa_edges_in, p - vec2<i32>(1, 0), 0).r & CMAA_EDGE_RIGHT) != 0u);
    let t = p.y > 0 && ((textureLoad(cmaa_edges_in, p - vec2<i32>(0, 1), 0).r & CMAA_EDGE_BOTTOM) != 0u);

    // Fast path: flat interior pixels copy `src` bit-exact.
    if (!(r || b || l || t)) {
        textureStore(cmaa_out, p, src_px);
        return;
    }
    // Preserve 1-px vertical strokes, 1-px horizontal strokes, and isolated 1-px dots verbatim.
    if ((l && r && !t && !b) || (t && b && !l && !r) || (l && r && t && b)) {
        textureStore(cmaa_out, p, src_px);
        return;
    }

    var w_h = 0.0;
    var p_h_coord = p;
    if (b) {
        let wb = cmaa_trace_horiz(p, p.y, p.y, p.y + 1, dims);
        if (wb > w_h) {
            w_h = wb;
            p_h_coord = vec2<i32>(p.x, min(p.y + 1, dims.y - 1));
        }
    }
    if (t) {
        let wt = cmaa_trace_horiz(p, p.y - 1, p.y, p.y - 1, dims);
        if (wt > w_h) {
            w_h = wt;
            p_h_coord = vec2<i32>(p.x, max(p.y - 1, 0));
        }
    }

    var w_v = 0.0;
    var p_v_coord = p;
    if (r) {
        let wr = cmaa_trace_vert(p, p.x, p.x, p.x + 1, dims);
        if (wr > w_v) {
            w_v = wr;
            p_v_coord = vec2<i32>(min(p.x + 1, dims.x - 1), p.y);
        }
    }
    if (l) {
        let wl = cmaa_trace_vert(p, p.x - 1, p.x, p.x - 1, dims);
        if (wl > w_v) {
            w_v = wl;
            p_v_coord = vec2<i32>(max(p.x - 1, 0), p.y);
        }
    }

    let w_sum = w_h + w_v;
    if (w_sum <= 1e-4) {
        textureStore(cmaa_out, p, src_px);
        return;
    }

    let exposure = u.params.x;
    let max_blend = u.params.w;
    let c_c = max(src_px.rgb, vec3<f32>(0.0));
    let p_c = cmaa_to_perceptual(c_c, exposure);

    var target_p = vec3<f32>(0.0);
    var lo = c_c;
    var hi = c_c;
    if (w_h > 0.0) {
        let c_h = max(textureLoad(cmaa_src, p_h_coord, 0).rgb, vec3<f32>(0.0));
        target_p = target_p + cmaa_to_perceptual(c_h, exposure) * w_h;
        lo = min(lo, c_h);
        hi = max(hi, c_h);
    }
    if (w_v > 0.0) {
        let c_v = max(textureLoad(cmaa_src, p_v_coord, 0).rgb, vec3<f32>(0.0));
        target_p = target_p + cmaa_to_perceptual(c_v, exposure) * w_v;
        lo = min(lo, c_v);
        hi = max(hi, c_v);
    }
    target_p = target_p / w_sum;

    // Symmetric max weight prevents double-blending 45-degree Z-steps while capping at `max_blend`.
    let w_tot = min(max(w_h, w_v), max_blend);
    let blended_p = mix(p_c, target_p, w_tot);
    let out_rgb = cmaa_from_perceptual(blended_p, exposure, lo, hi);
    if (any(out_rgb != out_rgb)) {
        textureStore(cmaa_out, p, src_px);
        return;
    }
    textureStore(cmaa_out, p, vec4<f32>(out_rgb, src_px.a));
}
