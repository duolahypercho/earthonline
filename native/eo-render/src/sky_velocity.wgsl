// the moving agents' screen motion for the temporal resolve (appended to
// the agent draw shader: draw.wgsl + the look + agents_*.wgsl). The agents
// are drawn again after the city pass into a velocity target, depth-tested
// against the depth they wrote, each vertex at its pose now and where its
// body was a frame ago (the agent's position less its velocity along its
// heading x the frame time; under `--taa-polish` / `--motion-blur`, the true
// previous-frame per-agent pose including turning yaw, spinning/steering wheels,
// doors, and walking pedestrian limbs). Elsewhere the target keeps its clear
// value and the resolve reprojects by the camera's motion and the depth.

// sf:TAA_POLISH|MOTION_BLUR|METALFX+
struct AgPrevAgent {
    pos: vec3<f32>,
    valid: u32,
    rot: vec4<f32>,
    anim: f32,
    steer: f32,
    clip_phase: f32,
    clip: u32,
    speed: f32,
    scale: f32,
    prev_live_base: u32,
    pad1: u32,
};

@group(3) @binding(0) var<storage, read> ag_prev: array<AgPrevAgent>;
@group(3) @binding(1) var<storage, read> ag_prev_live_bones: array<vec4<f32>>;

fn ag_prev_world(
    entry: u32,
    pos: vec3<f32>,
    joints: vec4<u32>,
    weights: vec4<f32>,
    tag: u32,
    cur_world: vec3<f32>,
    fallback_prev: vec3<f32>,
) -> vec3<f32> {
    let index = entry & 0x0fffffffu;
    let lod = entry >> 28u;
    let a = ag_agents[index];
    let pa = ag_prev[index];
    if (pa.valid == 0u) {
        return fallback_prev;
    }
    let m = ag_models[a.model];
    if (m.skeleton == AG_RAIL) {
        if ((a.clip & 255u) != 1u) { return cur_world; }
        var n: vec3f;
        return pa.pos + ag_rotate(pa.rot, ag_rail_axle(ag_rail_door(pos, tag, pa.clip_phase), &n, tag, pa.steer));
    }
    var p = pos;
    if (m.model_class == AG_PERSON) {
        let mesh = ag_meshes[m.meshes[lod]];
        if (mesh.live_palette != 0u) {
            if (pa.prev_live_base != 0xffffffffu) {
                var sp = vec3<f32>(0.0);
                let p4 = vec4<f32>(pos, 1.0);
                let bone_len = arrayLength(&ag_prev_live_bones);
                var w_sum = 0.0;
                for (var i = 0u; i < 4u; i = i + 1u) {
                    let w = weights[i];
                    if (w > 0.0) {
                        let at = (pa.prev_live_base + joints[i]) * 3u;
                        if (at + 2u < bone_len) {
                            let r0 = ag_prev_live_bones[at];
                            let r1 = ag_prev_live_bones[at + 1u];
                            let r2 = ag_prev_live_bones[at + 2u];
                            sp = sp + w * vec3<f32>(dot(r0, p4), dot(r1, p4), dot(r2, p4));
                            w_sum = w_sum + w;
                        }
                    }
                }
                if (w_sum > 1e-4) {
                    return pa.pos + ag_rotate(pa.rot, sp * pa.scale);
                }
            }
            let inv = vec4<f32>(-a.rot.xyz, a.rot.w);
            let local_cur = ag_rotate(inv, cur_world - a.pos);
            let sratio = pa.scale / max(a.scale, 1e-4);
            return pa.pos + ag_rotate(pa.rot, local_cur * sratio);
        }
        let jn = mesh.joints;
        let wn = ag.clip_frames.x;
        let wf = fract(pa.anim) * f32(wn);
        let wf0 = u32(floor(wf)) % wn;
        let wf1 = (wf0 + 1u) % wn;
        let wt = fract(wf);
        let c = min(pa.clip, 3u);
        let cn = ag.clip_frames[c];
        let cb = ag.clip_base[c];
        let cf = fract(pa.clip_phase) * f32(cn);
        let cf0 = cb + u32(floor(cf)) % cn;
        let cf1 = cb + (u32(floor(cf)) + 1u) % cn;
        let ct = fract(cf);
        let ww = ag_walk_weight(pa.clip, pa.steer, pa.speed);
        let base = mesh.skeleton;
        let wb = ag.clip_base.x;
        var sp = vec3<f32>(0.0);
        let p4 = vec4<f32>(pos, 1.0);
        for (var i = 0u; i < 4u; i = i + 1u) {
            let w = weights[i];
            if (w > 0.0) {
                let r = ag_joint_rows(base, jn, joints[i], wb + wf0, wb + wf1, wt, cf0, cf1, ct, ww, false);
                sp = sp + w * vec3<f32>(dot(r[0], p4), dot(r[1], p4), dot(r[2], p4));
            }
        }
        return pa.pos + ag_rotate(pa.rot, sp * pa.scale);
    }
    let part = (tag >> 16u) & 255u;
    let leaf = ag_opening_row(part, pa.clip);
    if (leaf != 0u) {
        p = vec4f(p, 1.) * mat3x4f(ag_bones[leaf], ag_bones[leaf + 1u], ag_bones[leaf + 2u]);
    } else if (part >= 200u) {
    } else if (part == 9u && pa.clip_phase > 0.0) {
        let mesh = ag_meshes[m.meshes[lod]];
        let axis = bitcast<vec3<f32>>(vec3<u32>(mesh.skeleton, mesh.joints, mesh.live_palette));
        let angle = pa.clip_phase * m.driver_door.w;
        p = m.driver_door.xyz + ag_rotate_axis(p - m.driver_door.xyz, axis, cos(angle), sin(angle));
    } else if (part > 0u && part < 9u) {
        let wheel = part;
        let wi = (wheel - 1u) % 4u;
        let piv = m.wheel[wi].xyz;
        var q = p - piv;
        if (wheel <= 4u) {
            let cs = cos(pa.anim);
            let sn = sin(pa.anim);
            q = vec3<f32>(q.x, q.y * cs - q.z * sn, q.y * sn + q.z * cs);
        }
        if (wi < 2u) {
            let cs = cos(pa.steer);
            let sn = sin(pa.steer);
            q = vec3<f32>(q.x * cs + q.z * sn, q.y, -q.x * sn + q.z * cs);
        }
        p = q + piv;
    }
    return pa.pos + ag_rotate(pa.rot, p * pa.scale);
}
// sf:end

struct AgVelOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) cur: vec4<f32>,
    @location(1) prev: vec4<f32>,
// sf:TAA_POLISH|MOTION_BLUR|METALFX+
    @location(2) @interpolate(flat) material: u32,
// sf:end
};

@vertex
fn agent_vel_vs(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
    @location(5) tag: u32,
    @builtin(instance_index) inst: u32,
) -> AgVelOut {
    let entry = ag_visible[inst];
    let pose = ag_pose(entry, pos, normal.xyz, joints, weights, tag);
    let a = ag_agents[pose.agent];
    let fwd = ag_rotate(a.rot, vec3<f32>(0.0, 0.0, 1.0));
    let fixed_rail = ag_models[a.model].skeleton == AG_RAIL && (a.clip & 255u) != 1u;
    var prev_world = pose.world - fwd * select(a.speed, 0., fixed_rail) * skyu.taa.w;
// sf:TAA_POLISH|MOTION_BLUR|METALFX+
    prev_world = ag_prev_world(entry, pos, joints, weights, tag, pose.world, prev_world);
// sf:end
    var out: AgVelOut;
    // The very position the picture drew (agent_vs): this pass is depth-tested against it. Projected
    // from world coordinates a car kilometres from the origin stood a millimetre or so off, which at
    // arm's length fails the test: that pixel kept no velocity, was taken for still ground passing
    // the camera, and the cabin and its mirrors smeared at speed.
    var drawn = pose.world;
    if (ag_own_head(pose.world, pose.agent, joints, weights)) {
        drawn = frame.cam_pos.xyz - vec3f(0., 0.32, 0.);
    }
    out.clip = zstab_project(drawn, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 8u, 0u);
    out.cur = skyu.vp * vec4<f32>(pose.world, 1.0);
    out.prev = skyu.prev_vp * vec4<f32>(prev_world, 1.0);
// sf:TAA_POLISH|MOTION_BLUR|METALFX+
    out.material = tag & 0xffffu;
// sf:end
    return out;
}

@fragment
fn agent_vel_fs(in: AgVelOut) -> @location(0) vec4<f32> {
    let c = in.cur.xy / in.cur.w;
    let p = in.prev.xy / in.prev.w;
    return vec4<f32>((c - p) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}

// sf:TAA_POLISH|MOTION_BLUR|METALFX+
@fragment
fn agent_vel_glass_fs(in: AgVelOut) -> @location(0) vec4<f32> {
    if ((materials[in.material].flags & AG_M_CONTACT) != 0u) {
        discard;
    }
    let cw = select(1.0, in.cur.w, abs(in.cur.w) > 1e-4);
    let pw = select(1.0, in.prev.w, abs(in.prev.w) > 1e-4);
    let c = in.cur.xy / cw;
    let p = in.prev.xy / pw;
    return vec4<f32>((c - p) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
// sf:end
