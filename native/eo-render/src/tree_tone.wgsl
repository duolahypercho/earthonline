// Scene-linear tree tone, after leaf transmission and before the camera.
// Use the daylight exposure shared by all views, never a per-tree meter.
// Pin 18% grey, limit deep shade to 2.2x (+1.14 EV) and approach 0.82x
// in sun. The derivative of Y * gain is 0.82 + 1.38 / (1 + Y / 0.027)^2.
// Scaling all channels together preserves hue and leaves black at zero.
fn tree_tone(c: vec4<f32>, exposure: f32, sun_y: f32, fog: f32) -> vec4<f32> {
    let y = max(dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * exposure, 0.0);
    let daylight = smoothstep(0.0, 0.26, sun_y);
    let weight = daylight * (1.0 - clamp(fog, 0.0, 1.0));
    let delta = 0.18 * (0.18 - y) / (0.027 + y);
    return vec4<f32>(c.rgb * (1.0 + weight * delta), c.a);
}
