// The quads eo-player car_fx.rs makes round a driven car (skid marks, their
// shadows, smoke, dust, sparks, glass), over the lit scene with its depth.
// Colour is premultiplied: black with alpha darkens the road, alpha 0 adds.
@group(0) @binding(0) var<uniform> view_proj: mat4x4<f32>;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) round: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn vs(@location(0) pos: vec3<f32>, @location(1) round: vec2<f32>, @location(2) color: vec4<f32>) -> Out {
    return Out(view_proj * vec4<f32>(pos, 1.0), round, color);
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    // a soft round edge for puffs (`round` -1..1); a flat quad has it zero
    return in.color * (1.0 - smoothstep(0.2, 1.0, length(in.round)));
}
