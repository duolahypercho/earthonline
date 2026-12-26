// How far the prop vertex stage can move a street tree's vertex from where its
// pose alone puts it (props_instance.wgsl `pr_world_leaf`, `pos + pr_rot(yaw, p * scale)`):
// the largest each added term of props_types.wgsl `pr_wind` and `pr_leaf_wiggle`
// can reach, summed. props_page_cull.rs `reach` is the same in Rust, and its
// tests hold both against the vertex stage itself.
//
// Returns (horizontal, vertical) metres.
//  wmax     the model's largest sway weight (a leaf's `bend` for -1 - w cards)
//  sy       the instance's height scale
//  gain     1.32 for a palm's fronds under weather wind, else 1
//  mode     PrParams.mode.z (wind bits)
//  wind     PrParams.wind (xy direction, z strength)
//  ws, rain storm 0..1 and rain 0..1
fn pr_caster_reach(wmax: f32, sy: f32, gain: f32, mode: u32, wind: vec4<f32>, ws: f32, rain: f32) -> vec2<f32> {
    let w = max(wmax, 0.0);
    if ((mode & 2u) == 0u || w <= 0.0) {
        return vec2<f32>(0.0);
    }
    let along = length(wind.xy);
    let strength = abs(wind.z);
    let tall = abs(sy);
    if ((mode & 32u) == 0u) {
        // calm wind: gust (0.6 + 0.3) and flutter (0.1 w), dipping 0.05 of it
        let a = (0.9 + 0.1 * w) * w * strength * tall;
        return vec2<f32>(along * a, 0.05 * a);
    }
    let storm = clamp(ws, 0.0, 1.0);
    // gust front (squall 0..1) and the two travelling waves
    let gust = 0.88 * 0.55 * storm + 0.96 * 1.1;
    let flutter_along = (0.12 + 0.24 * storm) * w;
    // cross-wind vortex sway and flutter
    let cross_sway = 0.52 * (0.35 + 0.65 * storm);
    let flutter_cross = (0.09 + 0.19 * storm) * w;
    let scale = w * strength * tall * gain;
    let bend = along * scale * (gust + flutter_along + cross_sway + flutter_cross);
    // droop by the bend (over a height never under 2.5 m) and the up-down flutter
    let droop = bend * bend / 5.0 + (0.04 + 0.1 * storm) * w * w * strength * tall;
    // leaf-card wiggle: along, across, twist, and a raindrop's dip
    let amp = (0.018 + 0.068 * storm + 0.018 * abs(rain)) * clamp(w, 0.2, 1.0) * max(sy, 0.7);
    return vec2<f32>(bend + 2.0 * along * amp, droop + 0.8 * amp + 0.05);
}
