// The native cache stores irradiance, including sky. A single selection
// between the field and a fresh ray preserves the trilinear coverage
// weight while keeping a single writer per receiver. Dark is valid.
fn lite_accept(field: vec4f, u: f32) -> bool {
    return field.w > u && all(field.rgb >= vec3f(0.)) && all(field.rgb <= vec3f(65504.));
}

fn lite_receiver(hp:vec2i, c:vec3f, n:vec3f, depth:f32) -> bool {
    let field=rc_sample_irradiance(c+rt.cam.xyz,n,normalize(-c));
    let use_field=lite_accept(field,rt_rand2(vec2u(hp),u32(rt.cam.w),0x146bu).x);
    // lite:observe
    if(!use_field){return false;}
    textureStore(rt_out_a,hp,vec4f(field.rgb,0.));
    textureStore(rt_out_b,hp,vec4f(n,depth));
// sf:SURFACE_LIGHTING+
    // The field has no directional moment. A unit broad response lets
    // the composite apply its usual material directional albedo once.
    let y=lk_luma(field.rgb);
    textureStore(rt_out_c,hp,vec4f(y,y,0.,0.));
// sf:end
    return true;
}
