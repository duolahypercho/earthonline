// Moving things (eo-render/src/agents.rs): the records the agent passes share
// (the cull compute, the colour pass, the sun shadow pass). Every name here
// starts with ag_ / Ag so nothing collides with draw.wgsl or the look.
// Layouts match eo-agents (GpuAgent, GpuModel, GpuMesh) and agents.rs (AgParams).

struct AgParams {
    planes: array<vec4<f32>, 6>,
    // xyz eye
    cam: vec4<f32>,
    // x agents, y meshes, z capacity (visible list stride per view), w models
    counts: vec4<u32>,
    // vehicles: LOD0, LOD1, LOD2 radii, box max distance
    veh_radius: vec4<f32>,
    veh_cap: vec4<u32>,
    // hero, near, mid tier radii, far max distance
    ped_radius: vec4<f32>,
    ped_cap: vec4<u32>,
    clip_frames: vec4<u32>,
    clip_base: vec4<u32>,
    // tail day, tail night, brake day, brake night
    lamp_tail: vec4<f32>,
    // head day, head night, indicator day, indicator night
    lamp_head: vec4<f32>,
    // x night factor 0..1, y daytime running floor, z seconds, w reverse
    lamp_misc: vec4<f32>,
    // x the views this cull dispatch serves (bit 0 the camera, bits 1..3
    // the cascades): before the shadows the cascades (and the camera without
    // an occlusion pass), after the pyramid the camera alone.
    // w bit 0 keeps corridor boxes. Bits 1..15 identify the player row
    // for C0. Bits 16..31 store the model index plus one, or zero to disable.
    misc: vec4<u32>,
    // the camera's view-projection (the pyramid test).
    view_proj: mat4x4<f32>,
    // creatures (eo-agents CLASS_CREATURE): tier radii at the reference
    // body radius `AG_CRE_REF_R` (a larger body keeps its tier further out)
    // and the tiers' caps.
    cre_radius: vec4<f32>,
    cre_cap: vec4<u32>,
    // (`--bus-sign`, agents.rs `pack_bus_sign`) the destination sign's
    // glyphs, one a byte; sign[4].w the bus's model index + 1; all 0 without it.
    sign: array<vec4<u32>, 5>,
};

struct AgAgent {
    pos: vec3<f32>,
    model: u32,
    rot: vec4<f32>,
    color: u32,
    flags: u32,
    anim: f32,
    steer: f32,
    speed: f32,
    scale: f32,
    clip_phase: f32,
    clip: u32,
};

struct AgModel {
    meshes: vec4<u32>,
    wheel: array<vec4<f32>, 4>,
    center: vec3<f32>,
    radius: f32,
    model_class: u32,
    skeleton: u32,
    joints: u32,
    wheel_radius: f32,
    driver_door: vec4<f32>,
    pad: vec4<u32>,
};

struct AgMesh {
    first_index: u32,
    index_count: u32,
    glass_first: u32,
    glass_count: u32,
    base_vertex: i32,
    // first joint matrix of the mesh's skeleton bake, joints
    skeleton: u32,
    joints: u32,
    live_palette: u32,
};

const AG_VEHICLE: u32 = 0u;
const AG_RAIL: u32 = 0x5241494cu; // eo_agents::rail::RAIL
const AG_PERSON: u32 = 1u;
// eo-agents CLASS_CREATURE: an animal skinned from its own clip set (the
// model's wheel[0] the frames of each slot, wheel[1] where each slot starts,
// as whole numbers) with the instance's steer as its walk weight; with
// `AG_CREATURE_STRETCH` in pad.w an unskinned part stretched along local z by
// steer (a leash's segment).
const AG_CREATURE: u32 = 2u;
const AG_CREATURE_STRETCH: u32 = 1u;
// The body radius (m) the creature tier radii are given at.
const AG_CRE_REF_R: f32 = 0.2;
const AG_FLAG_BRAKING: u32 = 1u;
const AG_FLAG_STOPPED: u32 = 2u;
const AG_FLAG_TURN_LEFT: u32 = 4u;
const AG_FLAG_TURN_RIGHT: u32 = 8u;
const AG_FLAG_REVERSE: u32 = 16u;
const AG_FLAG_HEADLAMPS: u32 = 32u;
const AG_FLAG_FAR: u32 = 64u;
const AG_FLAG_CORNERING: u32 = 128u;
const AG_FLAG_STROBE_PHASE: u32 = 256u;
const AG_FLAG_STROBE_KIND_SHIFT: u32 = 9u;
const AG_FLAG_INCIDENT_SMOKE: u32 = 2048u;
const AG_FLAG_INCIDENT_DEBRIS: u32 = 4096u;
const AG_FLAG_EMERGENCY_STROBE: u32 = 8192u;
const AG_FLAG_PARKED: u32 = 16384u;
const AG_CAR_EMPTY: u32 = 16386u; // eo_agents::CAR_EMPTY: nobody in it, its lamps and displays dark
const AG_FLAG_HORN: u32 = 32768u;
const AG_CABIN_CLIP: u32 = 259u;
const AG_RIDING_CLIP: u32 = 515u;
const AG_MOUNTING_BICYCLE_CLIP: u32 = 771u;
const AG_PLAYER: u32 = 65536u;
const AG_CABIN_WIDE: u32 = 128u; // eo_agents::AGENT_CABIN_WIDE, on a car's occupant and the player's driver only
const AG_BLINK_ON: u32 = 131072u;
// eo-agents AGENT_CORRIDOR: a corridor vehicle, drawn as its box rung past
// the box tier's radius out to the frustum's far plane.
const AG_CORRIDOR: u32 = 524288u; // eo_agents::AGENT_CORRIDOR (1 << 19)

fn ag_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
