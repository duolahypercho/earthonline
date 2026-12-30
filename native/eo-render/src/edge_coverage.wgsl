fn edge_luma(src: texture_2d<f32>, p: vec2i, dims: vec2i, e: f32, gradient: vec2f, mn: f32, mx: f32, ec: f32, ls: f32) -> f32 {
    // Weight a pair together. Rejecting its brighter or darker end alone
    // biases a sloped contour toward whichever side hit this pixel.
    let g = abs(gradient);
    let major = max(g.x, g.y);
    let slope = min(g.x, g.y) / max(major, 1e-6);
    let span = mx - mn;
    let coverage = smoothstep(.37, .8, major / max(span, 1e-6))
        * (1. - smoothstep(.14, .5, slope)) * smoothstep(.006, .035, span / max(mx, 1e-6));
    if (coverage > 0.) {
        let tangent = select(vec2i(1, 0), vec2i(0, 1), g.x > g.y);
        var accum = ec;
        var weight = 1.;
        for (var d = 2; d <= 10; d += 2) {
            let a = clamp(p + d * tangent, vec2i(0), dims - 1);
            let b = clamp(p - d * tangent, vec2i(0), dims - 1);
            let lw = vec3f(.2126, .7152, .0722);
            let t = max(vec2f(dot(textureLoad(src, a, 0).rgb, lw),
                              dot(textureLoad(src, b, 0).rgb, lw)) * e, vec2f(0.));
            if (!all(t <= vec2f(3.4e38))) { break; }
            let v = t / (1. + t);
            let excess = max(max(v.x, v.y) - mx, mn - min(v.x, v.y));
            let w = (1. - smoothstep(.15, .6, excess / max(span, 1e-6))) * (1. - .06 * f32(d));
            if (w == 0.) { break; }
            accum += w * (v.x + v.y);
            weight += 2. * w;
        }
        return min(mix(ls, clamp(accum / weight, mn, mx), coverage), .999);
    }
    return ls;
}
