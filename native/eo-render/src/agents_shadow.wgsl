// Moving things into the sun shadow cascades: appended to agents_common.wgsl.
// Group 0: the look's cascade view (dynamic offset, as look_shadow_draw.wgsl);
// group 2: the agent data. Depth only.

const SF_NPC_FADE: bool = false;
// No light turns between the spokes beside a driving car (false: the wheels cast as they are drawn).
const AG_SHADOW_DISC_WHEELS: bool = true;

struct AgShadowView {
    view_proj: mat4x4<f32>,
    copy_step: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ag_sv: AgShadowView;

@vertex
fn agent_shadow_vs(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
    @location(5) tag: u32,
    @builtin(instance_index) inst: u32,
    @builtin(vertex_index) vertex: u32,
) -> @builtin(position) vec4<f32> {
    return ag_shadow_position(pos, normal, joints, weights, tag, inst, vertex);
}

fn ag_shadow_position(pos: vec3f, normal: vec4f, joints: vec4u, weights: vec4f, tag: u32, inst: u32, ag_dent_vid: u32) -> vec4f {
    ag_disc_wheels = AG_SHADOW_DISC_WHEELS;
    let pose = ag_pose(ag_visible[inst], pos, normal.xyz, joints, weights, tag);
    if (SF_NPC_FADE) {
        let fade_u = (ag_agents[pose.agent].color >> 24u) & 255u;
        if (fade_u < 96u) {
            return vec4<f32>(0.0, 0.0, 2.0, 1.0);
        }
    }
    return ag_sv.view_proj * vec4<f32>(pose.world, 1.0);
}

// The atlas layer and flags in eo_agents::AgentMaterial, with its 64-byte stride.
struct AgShadowMaterial {
    base: vec4f,
    emissive: vec4f,
    params: vec4f,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
}

@group(1) @binding(0) var<storage, read> ag_shadow_materials: array<AgShadowMaterial>;
@group(1) @binding(1) var ag_shadow_albedo: texture_2d_array<f32>;
@group(1) @binding(2) var ag_shadow_sampler: sampler;

struct AgShadowOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) material: u32,
}

@vertex
fn agent_shadow_atlas_vs(
    @location(0) pos: vec3f, @location(1) normal: vec4f, @location(2) uv: vec2f,
    @location(3) joints: vec4u, @location(4) weights: vec4f, @location(5) tag: u32,
    @builtin(instance_index) inst: u32,
    @builtin(vertex_index) vertex: u32,
) -> AgShadowOut {
    let clip = ag_shadow_position(pos, normal, joints, weights, tag, inst, vertex);
    let material = select(0xffffffffu, tag & 0xffffu, ag_sv.copy_step.w > 0.);
    return AgShadowOut(clip, uv, material);
}

@fragment
fn agent_shadow_atlas_fs(in: AgShadowOut) {
    // Same atlas and 0.5 cut as ag_surface. Derivatives belong to this
    // shadow view. Preserve conservative coverage for non-atlas materials.
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    if (in.material >= arrayLength(&ag_shadow_materials)) { return; }
    let m = ag_shadow_materials[in.material];
    if ((m.flags & 32768u) != 0u && m.layer >= 0 && u32(m.layer) < textureNumLayers(ag_shadow_albedo)) {
        let c = textureSampleGrad(ag_shadow_albedo, ag_shadow_sampler, in.uv, m.layer, dx, dy);
        if (c.a < 0.5) { discard; }
    }
}
