// Same decomposition as rt_gi_use.wgsl. No city shadow visibility has
// already been applied. The regional sun trace can shadow the full key.
fn ground_receiver(v: GroundV) -> vec4f {
    let s = ground_shade(v);
    let env = look.ambient.w * look.env_class.w;
    rtg_n = vec4f(s.n * 0.5 + 0.5, 0.67);
    rtg_a = vec4f(s.indirect, env);
    rtg_b = vec4f(s.response, 1.);
    rtg_c = vec4f(s.reflection, s.rough);
    rtg_d = vec4f(s.fresnel, clamp(env * 0.25, 0., 1.));
    rtg_k = vec4f(s.direct, 1.);
    return ground_color(s);
}
