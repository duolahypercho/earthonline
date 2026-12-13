// Reprojection may straddle a wall even when the nearest texel belongs
// to this surface. Test the *same* four contributors as the linear filter.
// Negative alpha tells the caller to use its normal disocclusion fallback.
fn gi_visible_bilinear(uv: vec2f, expect: f32, tol: f32, tex: texture_2d<f32>, depth: texture_2d<f32>, linear_samp: sampler) -> vec4f {
    let size = vec2i(textureDimensions(depth));
    let p = uv * vec2f(size) - 0.5;
    let f = fract(p);
    let i = vec2i(floor(p));
    let lo = clamp(i, vec2i(0), size - 1);
    let hi = clamp(i + 1, vec2i(0), size - 1);
    let z = vec4f(textureLoad(depth, lo, 0).r,
                  textureLoad(depth, vec2i(hi.x, lo.y), 0).r,
                  textureLoad(depth, vec2i(lo.x, hi.y), 0).r,
                  textureLoad(depth, hi, 0).r);
    let keep = (z > vec4f(0.)) & (abs(z - expect) <= vec4f(tol));
    // Same surface throughout. Keep hardware interpolation and its rounding.
    if (all(keep)) { return textureSampleLevel(tex, linear_samp, uv, 0.); }
    let nearest = select(0u, 1u, f.x >= 0.5) + select(0u, 2u, f.y >= 0.5);
    if (!keep[nearest]) { return vec4f(0., 0., 0., -1.); }
    // Retaining the nearest guarantees at least 1/4 total weight.
    let x = vec2f(1. - f.x, f.x);
    let y = vec2f(1. - f.y, f.y);
    let w = select(vec4f(0.), x.xyxy * y.xxyy, keep);
    let c = textureLoad(tex, lo, 0) * w.x
          + textureLoad(tex, vec2i(hi.x, lo.y), 0) * w.y
          + textureLoad(tex, vec2i(lo.x, hi.y), 0) * w.z
          + textureLoad(tex, hi, 0) * w.w;
    return c / dot(w, vec4f(1.));
}
