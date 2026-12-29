fn edge_luma(src: texture_2d<f32>, p: vec2i, dims: vec2i, e: f32, gradient: vec2f, mn: f32, mx: f32, ec: f32, ls: f32) -> f32 {
    // Limit along-edge reconstruction to nearly horizontal or vertical steps.
    // Never cross the local luminance envelope or blend chroma.
    let g = abs(gradient);
    let major = max(g.x, g.y);
    let slope = min(g.x, g.y) / max(major, 1e-6);
    let span = mx - mn;
    let coverage = smoothstep(.55, .95, major / max(span, 1e-6))
        * (1. - smoothstep(.08, .35, slope)) * smoothstep(.015, .08, span / max(mx, 1e-6));
    if (coverage > 0.) {
        let tangent = select(vec2i(1, 0), vec2i(0, 1), g.x > g.y);
        var accum = ec;
        var weight = 1.;
        for (var d = -4; d <= 4; d += 2) {
            if (d == 0) { continue; }
            let q = clamp(p + d * tangent, vec2i(0), dims - 1);
            let t = max(dot(textureLoad(src, q, 0).rgb, vec3f(.2126, .7152, .0722)) * e, 0.);
            if (!(t <= 3.4e38)) { continue; }
            let y = t / (1. + t);
            let w = (1. - smoothstep(.3, .8, abs(y - ec) / max(span, 1e-6))) * (1. - .15 * f32(abs(d)));
            accum += w * clamp(y, mn, mx);
            weight += w;
        }
        return min(mix(ls, accum / weight, coverage), .999);
    }
    return ls;
}
