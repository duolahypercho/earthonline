@group(0) @binding(35) var park_surface_map: texture_2d<f32>;
@group(0) @binding(36) var<uniform> park_surface_transform: vec4<f32>;

// Pixel derivatives keep the ground pattern locked to metres across camera
// heights. Normalized convolution prevents missing observations bleeding black.
fn park_observation(p: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    let uv=(p-park_surface_transform.xy)*park_surface_transform.zw;
    if (any(uv<=vec2<f32>(0.0)) || any(uv>=vec2<f32>(1.0))) { return vec4<f32>(0.0); }
    let v=textureSampleGrad(park_surface_map,street_sampler,uv,dx*park_surface_transform.zw,dy*park_surface_transform.zw);
    return vec4<f32>(min(v.rgb/max(v.a,0.0001),vec3<f32>(1.0)),v.a);
}
