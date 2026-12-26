// SPDX-License-Identifier: Apache-2.0
const HERO_JOB_LOCK_CLEARANCE: u32 = 1u << 1u;

// Fitted locks use the same clearance in current and previous skinning.
// The eye midpoint and head height are supplied by the fitted rig.
fn lock_tip(attrs: vec4<u32>, joint: u32, height: f32, rest_y: f32) -> bool {
    // Hair micro-groom: generated lock or its flyaway, rigidly attached to J_HEAD.
    return attrs.w == 0x86u && (attrs.x == 8u || attrs.x == 1u)
        && joint == 5u && height > 0.05 && rest_y > 0.065 * height;
}

fn lock_clearance(
    rest: vec3<f32>, posed: vec3<f32>, eyes: vec4<f32>, torso: mat3x4<f32>
) -> vec3<f32> {
    let h = eyes.w;
    let support = smoothstep(0.065, 0.50, (eyes.y - rest.y) / h);
    let up = vec3<f32>(torso[0].y, torso[1].y, torso[2].y);
    let trunk = vec3<f32>(dot(torso[0].xyz, rest), dot(torso[1].xyz, rest), dot(torso[2].xyz, rest))
        + vec3<f32>(torso[0].w, torso[1].w, torso[2].w);
    // Counter the downward component of the head turn, preserving swing
    // along the shoulder. The root and high crown stay rigid on the head.
    let drop = max(0.0, dot(trunk - posed, up));
    let lift = 0.93 * drop * support;
    // Approximate the collar axis behind the eye midpoint. Keep loose
    // tips outside its radius when a downward turn draws them inwards.
    let axis = vec4<f32>(eyes.xyz - vec3<f32>(0.0, 0.0, 0.35 * h), 1.0);
    let center = vec3<f32>(dot(torso[0], axis), dot(torso[1], axis), dot(torso[2], axis));
    let offset = posed - center;
    let side = offset - up * dot(offset, up);
    let radius = length(side);
    let push = 0.8 * (0.14 * lift + max(0.0, 0.41 * h - radius) * support);
    return posed + up * lift + side * (push / max(radius, 0.001));
}
