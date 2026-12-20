
// The globe's forward surface has diffuse skylight and direct sunlight.
// Expose those same contributions to the shared deferred composite.
fn planet_receiver(v: PlanetV) -> vec4<f32> {
    let n = normalize(v.normal);
    let direct = planet_direct(n);
    let indirect = planet_indirect(n);
    let diffuse = v.albedo / FS_PI;
    let env = look.ambient.w * look.env_class.w;
    rtg_n = vec4<f32>(n * 0.5 + 0.5, 0.67);
    rtg_a = vec4<f32>(diffuse * indirect, env);
    rtg_b = vec4<f32>(diffuse, 1.0);
    rtg_c = vec4<f32>(0.0, 0.0, 0.0, 0.9);
    rtg_d = vec4<f32>(0.0, 0.0, 0.0, clamp(env * 0.25, 0.0, 1.0));
    rtg_k = vec4<f32>(diffuse * direct, 1.0);
    return vec4<f32>(v.albedo * max(vec3<f32>(0.0), indirect + direct) / FS_PI, 1.0);
}
