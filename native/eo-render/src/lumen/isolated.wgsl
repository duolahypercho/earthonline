// A cosine-polar stratum and an independent proposal selector. All four
// shifts are shared across the gather but scrambled for each receiver and
// frame. Opposite azimuths visit the same radius. Zero-valued proposals
// still count toward the mean.
const RT_ISOLATED_RAYS: u32 = 8u;

fn rt_isolated_base(pixel: vec2u, frame: u32) -> vec4f {
    let seed = rt_pcg(rt_pcg(pixel.x) ^ rt_pcg(pixel.y + 0x93a4c2d1u)
        ^ rt_pcg(frame + 0xc851b3e7u));
    let h = vec4u(rt_pcg(seed ^ 0xa3f68dc1u), rt_pcg(seed ^ 0x81d76ab5u),
        rt_pcg(seed ^ 0xc7aef329u), rt_pcg(seed ^ 0x1f123bb5u));
    return vec4f(h >> vec4u(8u)) * (1. / 16777216.);
}

fn rt_isolated_stratum(base: vec4f, index: u32) -> vec4f {
    return fract(base + vec4f(.25 * f32((3u * index) & 3u), .125 * f32(index),
        .125 * f32((5u * index) & 7u), .125 * f32((3u * index) & 7u)));
}

fn rt_isolated_mean(total: vec4f) -> vec4f {
    return total / f32(RT_ISOLATED_RAYS);
}
