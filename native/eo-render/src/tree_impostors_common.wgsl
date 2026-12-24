// (`--tree-impostors`) What the impostors' draw (tree_impostors.wgsl) and their far shadow
// casters (tree_impostors_shadow.wgsl) share: the far tree and form records, the form's frame,
// the hemi-octahedral grid (impostor_bake.rs), a tagged tree's yaw and scale.

struct FarTree {
    pos: vec3<f32>,
    height: f32,
    crown: f32,
    tint: u32,
    seed: u32,
    species: u32,
};

struct TiInfo {
    center: vec3<f32>,
    radius: f32,
    fade: vec4<f32>,
    top: f32,
    reach: f32,
    transmission: f32,
    flags: u32,
};

fn ti_rot(cs: vec2<f32>, v: vec3<f32>) -> vec3<f32> {
    // props_types.wgsl `pr_rot`
    return vec3<f32>(v.x * cs.x + v.z * cs.y, v.y, -v.x * cs.y + v.z * cs.x);
}

fn ti_unrot(cs: vec2<f32>, w: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(w.x * cs.x - w.z * cs.y, w.y, w.x * cs.y + w.z * cs.x);
}

// impostor_bake.rs `frame_dir`, `frame_basis`, `oct_grid`
fn ti_frame_dir(g: vec2<f32>) -> vec3<f32> {
    let u = g / f32(TI_GRID - 1u) * 2.0 - 1.0;
    let x = (u.x + u.y) * 0.5;
    let z = (u.x - u.y) * 0.5;
    return normalize(vec3<f32>(x, max(1.0 - abs(x) - abs(z), 0.0), z));
}

fn ti_right(f: vec3<f32>) -> vec3<f32> {
    let r = cross(vec3<f32>(0.0, 1.0, 0.0), f);
    if (dot(r, r) < 1e-8) {
        return vec3<f32>(1.0, 0.0, 0.0);
    }
    return normalize(r);
}

fn ti_oct_grid(d: vec3<f32>) -> vec2<f32> {
    let e = vec3<f32>(d.x, max(d.y, 0.0), d.z);
    let s = max(abs(e.x) + e.y + abs(e.z), 1e-8);
    let x = e.x / s;
    let z = e.z / s;
    return (vec2<f32>(x + z, x - z) * 0.5 + 0.5) * f32(TI_GRID - 1u);
}

// A tagged far tree's yaw, scale and form, its `seed` the yaw (16 bits), the tint jitter and the
// depth over the width (8 bits each), its height and crown the drawn top and reach (m;
// hlod_trees.rs `FarTree::impostor`).
fn ti_yaw(t: FarTree) -> f32 {
    return f32(t.seed & 0xffffu) / 65536.0 * 6.2831853;
}

fn ti_scale(t: FarTree, info: TiInfo) -> vec3<f32> {
    let sy = t.height / max(info.top, 1e-3);
    let s = t.crown / max(info.reach, 1e-3);
    let ratio = exp2(f32((t.seed >> 24u) & 255u) / 255.0 - 0.5);
    if (ratio >= 1.0) {
        return vec3<f32>(s / ratio, sy, s);
    }
    return vec3<f32>(s, sy, s * ratio);
}

// Interleaved gradient noise (props_draw.wgsl `pr_dither`, hlod_trees.wgsl `hlod_dither`).
fn ti_dither(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}
// far:FULL+

// (`--full-far-crowns`) The blended outline at the views' own mean coverage. Let b_k be view k's
// test (alpha at or over the level its mips keep their coverage at) and w_k its weight. A test on
// the blend, sum w_k a_k >= 0.5, passes only where enough weight agrees, so views that disagree
// thin the crown. Here the pixel passes with probability p = sum w_k b_k / sum w_k, so over an
// area the share that passes is E[p] = the weighted mean of the views' own shares, whatever their
// overlap. Views that agree give p = 0 or 1: no noise, the same outline. Nothing outside every
// view passes, so no fringe grows. `sum` is sum w_k b_k, `total` sum w_k. The dither takes the
// pixel's axes swapped, apart from the hand-over's (tree_impostors_common.wgsl `ti_dither`).
fn ti_cover_pass(sum: f32, total: f32, pixel: vec2<f32>) -> bool {
    return ti_dither(floor(pixel).yx) * total < sum;
}
// far:end

// A view's texel at p (the view's plane, -1..1 across its square; outside: nothing), at a
// level of `side` px a view (its texels' half kept inside the view, so no neighbour bleeds in).
fn ti_view_uv(g: vec2<f32>, p: vec2<f32>, lod: f32, side: f32) -> vec2<f32> {
    return ti_page_uv(g, p, lod, side, 1.0);
}

// Each page contains a smaller grid of larger views. Its individual
// frames are still isolated at both levels of a trilinear sample.
fn ti_page_uv(g: vec2<f32>, p: vec2<f32>, lod: f32, side: f32, scale: f32) -> vec2<f32> {
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    let half = 0.5 * exp2(ceil(lod)) / (side * scale); // (the coarser of the two levels a fractional one blends)
    return (g + clamp(uv, vec2<f32>(half), vec2<f32>(1.0 - half))) * scale / f32(TI_GRID);
}
