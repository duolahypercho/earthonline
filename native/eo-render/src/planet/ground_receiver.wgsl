// Same decomposition as rt_gi_use.wgsl. No city shadow visibility has
// already been applied. The regional sun trace can shadow the full key.
fn ground_receiver(v: GroundV) -> vec4f {
    let s = ground_shade(v);
    // Radius .99 marks water for rr_trace, before it normalizes the
    // directly loaded RGB10 texel. GI and shadows use the same direction.
    rtg_n = vec4f(rr_ground_normal(s.n, s.sea), 0.67);
    rtg_a = vec4f(s.indirect, s.env);
    rtg_b = vec4f(s.response, 1.);
    rtg_c = vec4f(s.reflection, s.rough);
    rtg_d = vec4f(s.fresnel, clamp(s.env * 0.25, 0., 1.));
    rtg_k = vec4f(s.direct, 1.);
    return ground_color(s);
}
