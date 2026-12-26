// (`--far-canopy`, far_canopy.rs) The trees that stand on the far terrain, from their own
// list's map: appended to farshore.wgsl (its `fu`, `fs_samp`, `fs_uv`) after the constants
// far_canopy.rs's loader writes. farshore.wgsl's `fc:` blocks call these: the surface
// raised by the trees' mean height, lit by its own slope, its crown layer (`fs_cover`) given
// the mapped cover, the crowns' shape and their leaves' colour.

struct FcUniform {
    // origin x, z (game m), 1 / width m, 1 / height m
    rect: vec4<f32>,
    // texel m, map present (1/0), lift share, shown (1/0)
    k: vec4<f32>,
};

@group(0) @binding(7) var fc_shape: texture_2d<f32>; // cover, lift, cover x radius
@group(0) @binding(8) var fc_colour: texture_2d<f32>; // leaf colour x cover, cover
@group(0) @binding(9) var<uniform> fc: FcUniform;

struct FcPixel {
    known: f32, // 1: inside the map
    cover: f32,
    br: f32, // the crowns' half height over their radius
    albedo: vec3<f32>,
};

var<private> fc_px: FcPixel;

fn fc_at(p: vec2<f32>) -> vec2<f32> {
    return (p - fc.rect.xy) * fc.rect.zw;
}

fn fc_inside(uv: vec2<f32>) -> bool {
    return fc.k.y > 0.5 && fc.k.w > 0.5 && all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
}

// The mip whose texel is `m` metres.
fn fc_lod(m: f32) -> f32 {
    return log2(max(m, fc.k.x) / fc.k.x);
}

// The canopy's height over the ground at p (m), averaged over `m` metres.
fn fc_lift(p: vec2<f32>, m: f32) -> f32 {
    let uv = fc_at(p);
    if (!fc_inside(uv)) {
        return 0.0;
    }
    return textureSampleLevel(fc_shape, fs_samp, uv, fc_lod(m)).g * FC_LIFT_FULL_M * fc.k.z;
}

// A vertex's lift: only where the camera's far plane has taken the trees themselves.
fn fc_vertex_lift(p: vec2<f32>, world: vec3<f32>) -> f32 {
    let view = (fu.view_proj * vec4<f32>(world, 1.0)).w;
    return smoothstep(0.85 * fu.cam.w, fu.cam.w, view) * fc_lift(p, fu.lod.x);
}

fn fc_load(p: vec2<f32>, fp: f32) {
    fc_px = FcPixel(0.0, 0.0, 1.0, vec3<f32>(0.0));
    let uv = fc_at(p);
    if (!fc_inside(uv)) {
        return;
    }
    let lod = fc_lod(fp);
    let s = textureSampleLevel(fc_shape, fs_samp, uv, lod);
    let c = textureSampleLevel(fc_colour, fs_samp, uv, max(lod - FC_COLOUR_LOD, 0.0));
    fc_px.known = 1.0;
    fc_px.cover = s.r;
    if (s.r > 0.004) {
        let height = s.g * FC_LIFT_FULL_M / s.r;
        let radius = max(s.b * FC_RADIUS_FULL_M / s.r, 0.5);
        fc_px.br = clamp(FC_HALF_H * height / radius, 0.2, 6.0);
        fc_px.albedo = c.rgb / max(c.a, 0.004);
    }
}

// The ground's normal `n` with the canopy surface's slope added (differences a pixel apart).
fn fc_normal(n: vec3<f32>, p: vec2<f32>, fp: f32) -> vec3<f32> {
    if (fc_px.known < 0.5) {
        return n;
    }
    let e = max(fp, fc.k.x);
    let gx = (fc_lift(p + vec2<f32>(e, 0.0), e) - fc_lift(p - vec2<f32>(e, 0.0), e)) / (2.0 * e);
    let gz = (fc_lift(p + vec2<f32>(0.0, e), e) - fc_lift(p - vec2<f32>(0.0, e), e)) / (2.0 * e);
    let ny = max(n.y, 0.05);
    return normalize(vec3<f32>(n.x / ny - gx, 1.0, n.z / ny - gz));
}
