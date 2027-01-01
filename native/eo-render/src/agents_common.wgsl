// Moving things: the agent vertex stages' bindings (group 2) and posing,
// shared by the colour pass and the sun shadow pass (appended to
// agents_types.wgsl).
//
// A draw's instance index (first_instance + i, written by agents_cull.wgsl)
// selects an entry of the visible list: the agent index in the low 28 bits,
// the level of detail it was drawn at in the top 4. The agent gives the
// model, pose and animation state; a person is skinned from the baked joint
// matrices (two frames of the walk and two of the standing clip, blended by
// explicit gait weight or ground speed); a car's wheel parts spin about their pivot's x axis and the
// front ones steer about y.

@group(2) @binding(0) var<uniform> ag: AgParams;
@group(2) @binding(1) var<storage, read> ag_agents: array<AgAgent>;
@group(2) @binding(2) var<storage, read> ag_models: array<AgModel>;
@group(2) @binding(3) var<storage, read> ag_meshes: array<AgMesh>;
@group(2) @binding(4) var<storage, read> ag_bones: array<vec4<f32>>;
@group(2) @binding(5) var<storage, read> ag_visible: array<u32>;

// Only player vehicles in a bore can carry lamp controls in the high
// paint byte. NPCs and the player body still use their actual fade.
fn ag_fade_byte(a: AgAgent) -> u32 {
    let alpha = a.color >> 24u;
    if ((a.flags & 0x50000u) == 0x50000u && alpha >= 128u && (alpha & 7u) != 7u
            && ag_models[a.model].model_class == AG_VEHICLE) {
        return 255u;
    }
    return alpha;
}

struct AgPose {
    world: vec3<f32>,
    normal: vec3<f32>,
    // body-frame position (the indicator side, the lamp lenses)
    local: vec3<f32>,
    agent: u32,
};

fn ag_rotate_axis(v: vec3<f32>, axis: vec3<f32>, cs: f32, sn: f32) -> vec3<f32> {
    return v * cs + cross(axis, v) * sn + axis * dot(axis, v) * (1.0 - cs);
}

// The locomotion controller stores its blend in steer so speed can still
// describe actual ground travel, including a turn on the spot.
fn ag_walk_weight(clip: u32, steer: f32, speed: f32) -> f32 {
    if (clip < 4u && steer >= 1.0) {
        return clamp(steer - 1.0, 0.0, 1.0);
    }
    return smoothstep(0.15, 0.60, speed);
}

// One joint's skinning matrix, rows r0..r2, blended over two frames of the
// walk and two of the standing clip.
fn ag_joint_rows(base: u32, joints: u32, j: u32, wf0: u32, wf1: u32, wt: f32, cf0: u32, cf1: u32, ct: f32, ww: f32, live: bool) -> mat3x4<f32> {
    if (live) {
        let at = (base + j) * 3u;
        return mat3x4<f32>(ag_bones[at], ag_bones[at + 1u], ag_bones[at + 2u]);
    }
    var r: mat3x4<f32>;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let w0 = ag_bones[(base + wf0 * joints + j) * 3u + k];
        let w1 = ag_bones[(base + wf1 * joints + j) * 3u + k];
        let c0 = ag_bones[(base + cf0 * joints + j) * 3u + k];
        let c1 = ag_bones[(base + cf1 * joints + j) * 3u + k];
        r[k] = mix(mix(c0, c1, ct), mix(w0, w1, wt), ww);
    }
    return r;
}

// Sliding leaves use the same pose in the colour, shadow and velocity
// passes. A stopped train must have zero residual motion in a held frame.
// Parts 15 and 16 are the plain cars' leaves, 17 to 20 the textured car's
// double and single doors. Odd ones slide to +Z, all as far as `SLIDES` in
// eo_agents::rail::lrv4 (rail_lrv4_tests.rs compares the two).
const AG_RAIL_SLIDES: vec3f = vec3f(0.68, 0.60, 0.88);
fn ag_rail_door(pos: vec3f, tag: u32, phase: f32) -> vec3f {
    let part = (tag >> 16u) & 255u;
    if (pos.x * phase <= 0.0 || part < 15u || part > 20u) { return pos; }
    let plug = sign(pos.x) * 0.064 * smoothstep(0.0, 0.18, abs(phase));
    let reach = AG_RAIL_SLIDES[(part - 15u) / 2u];
    let slide = select(-reach, reach, (part & 1u) == 1u) * smoothstep(0.12, 1.0, abs(phase));
    return pos + vec3f(plug, 0., slide);
}

// The textured car's wheelsets are parts 21 to 26 from the B end (rail::lrv4
// `TRUCK`, `AXLE`, `WHEEL_RADIUS`). Its `steer` carries the travel direction
// in the sign and one plus the wheel's turn in the magnitude.
fn ag_rail_axle(pos: vec3f, normal: ptr<function, vec3f>, tag: u32, steer: f32) -> vec3f {
    let axle = ((tag >> 16u) & 255u) - 21u;
    if (axle > 5u) { return pos; }
    let hub = vec3f(0., 0.33, (f32(axle / 2u) - 1.) * 7.25 + select(-0.95, 0.95, (axle & 1u) == 1u));
    let angle = (abs(steer) - 1.) * 6.283185307;
    let c = cos(angle);
    let s = sin(angle);
    let d = pos - hub;
    let n = *normal;
    *normal = vec3f(n.x, n.y * c - n.z * s, n.y * s + n.z * c);
    return hub + vec3f(d.x, d.y * c - d.z * s, d.y * s + d.z * c);
}

// Set by a shadow caster's vertex stage: the wheels cast as closed discs.
var<private> ag_disc_wheels: bool = false;

// (`--car-openings`, eo-agents occupants/openings.rs) The first of the three palette rows that move
// an opening's leaf on this instance, or 0: nothing open on this car, or any other part.
fn ag_opening_row(part: u32, clip: u32) -> u32 {
    let place = clip >> 28u;
    if (place == 0u || !(part == 9u || (part >= 200u && part < 208u))) { return 0u; }
    let closing = ag_bones[arrayLength(&ag_bones) - 1u];
    if (closing.z != 27041.0 || closing.w <= 0.0) { return 0u; }
    let slot = select(part - 199u, 0u, part == 9u);
    return u32(closing.w) + ((place - 1u) * 9u + slot) * 3u;
}

fn ag_pose(entry: u32, pos: vec3<f32>, normal: vec3<f32>, joints: vec4<u32>, weights: vec4<f32>, tag: u32) -> AgPose {
    let index = entry & 0x0fffffffu;
    let lod = entry >> 28u;
    let a = ag_agents[index];
    let m = ag_models[a.model];
    var p = pos;
    var n = normal;
    let creature = m.model_class == AG_CREATURE;
    if (m.skeleton == AG_RAIL) {
        let kind = a.clip & 255u;
        // At island platforms only the bay behind the tactile strip
        // contracts. The same fit applies to walls, lights and signage.
        if ((a.clip >> 21u) != 0u) {
            let hinge = f32((a.clip >> 9u) & 4095u) * 0.001;
            var ratio = f32(a.clip >> 21u) / 2047.0;
            // The paired Caltrain modules carry the width at either
            // end of the eight-metre source mesh. Interpolate before
            // longitudinal scaling and before mitering the joint.
            if (kind == 2u && (a.color & 0xffc00000u) == 0xff800000u) {
                let near_fit = f32(a.color & 2047u);
                let far_fit = f32((a.color >> 11u) & 2047u);
                ratio = mix(near_fit, far_fit, clamp(pos.z * 0.125 + 0.5, 0.0, 1.0)) / 2047.0;
            }
            p.x = min(p.x, hinge) + max(0.0, p.x - hinge) * ratio;
        }
        if (kind == 2u) {
            // The city already owns the grooved rails in the central
            // corridor. Collapse those triangles only, keeping the wires.
            if (a.color == 0xff000000u && (tag & (1u << 20u)) != 0u) {
                p = vec3f(0.);
            }
            p.z *= a.steer;
            // Continuous extrusions span the full eight-metre module.
            // Fit just their ends to the adjacent track's miter plane.
            if (abs(pos.z) >= 3.999) {
                p.z += p.x * select(a.speed, a.clip_phase, pos.z > 0.);
            }
        } else if (kind == 4u) {
            // The well's mapped open length scales only the canopy run.
            p.z *= a.steer;
            n = normalize(vec3f(n.xy,n.z/max(0.01,a.steer)));
        } else if (kind == 5u) {
            // Span the surveyed Caltrain tracks with a transverse gantry.
            p.x *= a.steer;
            n = normalize(vec3f(n.x/max(0.01,a.steer),n.yz));
        } else if (kind == 1u) {
            p = ag_rail_axle(ag_rail_door(pos, tag, a.clip_phase), &n, tag, a.steer);
        }
    } else if (creature && (m.pad.w & AG_CREATURE_STRETCH) != 0u) {
        // a leash's segment: the unit-long part stretched to its span (steer), its
        // girth by the instance scale.
        p = vec3<f32>(pos.xy * a.scale, pos.z * a.steer);
    } else if (m.model_class == AG_PERSON || creature) {
        let mesh = ag_meshes[m.meshes[lod]];
        let jn = mesh.joints;
        // The slots' frames and starts: the people's bake's (`AgParams`), or a
        // creature's own clip set (its model's wheel[0..1]).
        var frames = ag.clip_frames;
        var bases = ag.clip_base;
        // locomotionBlend's walk ramp (smoothstep 0.15 .. 0.60 m/s); a creature's walk weight is its steer.
        var ww: f32;
        if (creature) {
            frames = vec4<u32>(m.wheel[0]);
            bases = vec4<u32>(m.wheel[1]);
            ww = clamp(a.steer, 0.0, 1.0);
        } else {
            ww = ag_walk_weight(a.clip, a.steer, a.speed);
        }
        // Walk: the clip's own phase (0 = left heel strike), one stride a cycle.
        let transfer = !creature && a.clip == AG_MOUNTING_BICYCLE_CLIP;
        let wn = select(frames.x, frames.w, transfer);
        let wf = fract(a.anim) * f32(wn);
        let wf0 = u32(floor(wf)) % wn;
        let wf1 = (wf0 + 1u) % wn;
        let wt = fract(wf);
        // Standing clip.
        let c = min(a.clip, 3u);
        let cn = frames[c];
        let cb = bases[c];
        let cf = fract(a.clip_phase) * f32(cn);
        let cf0 = cb + u32(floor(cf)) % cn;
        let cf1 = cb + (u32(floor(cf)) + 1u) % cn;
        let ct = fract(cf);
        var base = mesh.skeleton;
        let frozen = !creature && a.clip == AG_CABIN_CLIP;
        if (frozen) { base += (cb + u32(round(cf))) * jn; }
        let wb = select(bases.x, bases.w, transfer);
        if (transfer) {
            ww = a.steer;
        }
        var sp = vec3<f32>(0.0);
        var sn = vec3<f32>(0.0);
        let p4 = vec4<f32>(pos, 1.0);
        let n4 = vec4<f32>(normal, 0.0);
        for (var i = 0u; i < 4u; i = i + 1u) {
            let w = weights[i];
            if (w > 0.0) {
                let r = ag_joint_rows(base, jn, joints[i], wb + wf0, wb + wf1, wt, cf0, cf1, ct, ww, mesh.live_palette != 0u || frozen);
                sp = sp + w * vec3<f32>(dot(r[0], p4), dot(r[1], p4), dot(r[2], p4));
                sn = sn + w * vec3<f32>(dot(r[0], n4), dot(r[1], n4), dot(r[2], n4));
            }
        }
        if (a.clip == AG_RIDING_CLIP && abs(a.steer) > 0.001) {
            // The standard civilian rig has a 19-joint arm on each side:
            // clavicle, upper arm, forearm, wrist, fingers.
            var amount = 0.0;
            for (var i = 0u; i < 4u; i += 1u) {
                let j = joints[i];
                if (j >= 9u && j < 47u) {
                    let arm = (j - 9u) % 19u;
                    let influence = array<f32, 4>(0.0, 0.18, 0.62, 1.0)[min(arm, 3u)];
                    amount += weights[i] * influence;
                }
            }
            if (amount > 0.0) {
                let cycle = ag_models[u32(a.anim)];
                let rig = ag_meshes[cycle.meshes.x];
                let axis = bitcast<vec3<f32>>(vec3<u32>(rig.skeleton, rig.joints, rig.live_palette));
                let saddle = vec3<f32>(cycle.wheel[0].w, cycle.wheel[1].w, cycle.wheel[2].w);
                let pivot = cycle.driver_door.xyz - saddle;
                let angle = a.steer * amount;
                sp = pivot + ag_rotate_axis(sp - pivot, axis, cos(angle), sin(angle));
                sn = ag_rotate_axis(sn, axis, cos(angle), sin(angle));
            }
        }
        p = sp * a.scale;
        n = sn;
    } else {
        let part = (tag >> 16u) & 255u;
        let leaf = ag_opening_row(part, a.clip);
        if (leaf != 0u) {
            let pose = mat3x4f(ag_bones[leaf], ag_bones[leaf + 1u], ag_bones[leaf + 2u]);
            p = vec4f(p, 1.) * pose;
            n = vec4f(n, 0.) * pose;
        } else if (part >= 200u) {
            // a shut leaf of an opening stands as built
        } else if (part == 9u && a.clip_phase > 0.0) {
            let mesh = ag_meshes[m.meshes[lod]];
            let axis = bitcast<vec3<f32>>(vec3<u32>(mesh.skeleton, mesh.joints, mesh.live_palette));
            let angle = a.clip_phase * m.driver_door.w;
            let cs = cos(angle);
            let sn = sin(angle);
            p = m.driver_door.xyz + ag_rotate_axis(p - m.driver_door.xyz, axis, cs, sn);
            n = ag_rotate_axis(n, axis, cs, sn);
        } else if (part >= 17u && part <= 25u) {
            // Private workshop. Nine rigid transforms immediately before the panel clips.
            let at = 3u * (m.skeleton - 9u + (part - 17u));
            let pose = mat3x4f(ag_bones[at], ag_bones[at + 1u], ag_bones[at + 2u]);
            p = vec4f(p, 1.) * pose;
            n = vec4f(n, 0.) * pose;
        } else if (part >= 27u && part <= 29u) {
            // The driver's wheel and needles (eo-agents cockpit.rs): eight rows a model in a
            // table after the joint rows, its first row and count in the very last one.
            let head = ag_bones[arrayLength(&ag_bones) - 1u];
            if (head.z == 27041.0 && f32(a.model) < head.y) {
                let row = u32(head.x) + a.model * 8u + (part - 27u) * 2u;
                let pivot = ag_bones[row].xyz;
                let axis = ag_bones[row + 1u].xyz;
                // the wheel by the seated hands' own turn (eo-agents occupants.rs STEERING);
                // needles from empty over 264 degrees (local coupe's SWEEP) to 120 mph, 8000 rpm
                // (`--hand-over-hand`) a longer lock rides in the axis row (wheel_grip.rs `with_lock`)
                var angle = -clamp(a.steer / 0.34, -1.0, 1.0) * select(1.16, ag_bones[row + 1u].w, ag_bones[row + 1u].w > 0.0);
                if (part == 28u) { angle = clamp(abs(a.speed) / 53.6448, 0.0, 1.0) * 4.60767; }
                if (part == 29u) { angle = f32(a.clip & 0xfffu) / 4095.0 * 4.60767; }
                if (dot(axis, axis) > 0.5) {
                    let cs = cos(angle);
                    let sn = sin(angle);
                    p = pivot + ag_rotate_axis(p - pivot, axis, cs, sn);
                    n = ag_rotate_axis(n, axis, cs, sn);
                }
            }
        } else if (part >= 32u) {
            // Local car, rigid Blender clips in the joint palette. The three
            // clip bytes can move independently while the driver gets in.
            let channel = part & 3u;
            let phase = select(f32((a.clip >> (8u * channel)) & 255u) / 255., a.clip_phase, channel == 3u);
            if (phase > 0.) {
                let frame = clamp(phase, 0., 1.) * 45.;
                let lo = min(u32(frame), 44u);
                let at = 3u * (m.skeleton + ((part - 32u) >> 2u) * 46u + lo);
                let t = frame - f32(lo);
                let x = mix(ag_bones[at], ag_bones[at + 3u], t);
                let y = mix(ag_bones[at + 1u], ag_bones[at + 4u], t);
                let z = mix(ag_bones[at + 2u], ag_bones[at + 5u], t);
                p = vec4f(p, 1.) * mat3x4f(x, y, z);
                // Inverse transpose up to scale for the telescoping linkages.
                n = normalize(n * mat3x3f(cross(y.xyz, z.xyz), cross(z.xyz, x.xyz), cross(x.xyz, y.xyz)));
            }
        } else if (part >= 10u && part <= 14u) {
            // Commuter GLB: chainset, level pedal platforms, and the inclined head tube.
            if (part <= 12u) {
                let crank = m.wheel[1].xyz;
                let axle = vec3<f32>(1.0, 0.0, 0.0);
                let cs = cos(a.clip_phase);
                let sn = sin(a.clip_phase);
                if (part == 10u) {
                    p = crank + ag_rotate_axis(p - crank, axle, cs, sn);
                    n = ag_rotate_axis(n, axle, cs, sn);
                } else {
                    let arm = (m.wheel[3].xyz - crank) * select(-1.0, 1.0, part == 11u);
                    p += ag_rotate_axis(arm, axle, cs, sn) - arm;
                }
            } else {
                if (part == 13u) {
                    let axle = m.wheel[0].xyz;
                    let axis = vec3<f32>(1.0, 0.0, 0.0);
                    p = axle + ag_rotate_axis(p - axle, axis, cos(a.anim), sin(a.anim));
                    n = ag_rotate_axis(n, axis, cos(a.anim), sin(a.anim));
                }
                let mesh = ag_meshes[m.meshes[lod]];
                let axis = bitcast<vec3<f32>>(vec3<u32>(mesh.skeleton, mesh.joints, mesh.live_palette));
                let pivot = m.driver_door.xyz;
                p = pivot + ag_rotate_axis(p - pivot, axis, cos(a.steer), sin(a.steer));
                n = ag_rotate_axis(n, axis, cos(a.steer), sin(a.steer));
            }
        } else if (part > 0u && part < 9u) {
            let wheel = part;
            let wi = (wheel - 1u) % 4u;
            let piv = m.wheel[wi].xyz;
            var q = p - piv;
            var qn = n;
            // Rim and spokes go to the axle, so the tyre's sidewall closes the disc. A rim's flange is at most 0.77
            // of the tyre's radius on 205/55 R16, 225/45 R18 and 275/70 R22.5 size codes, so 0.8 takes all of it.
            if (ag_disc_wheels && length(q.yz) < 0.8 * m.wheel_radius) {
                q = vec3<f32>(q.x, 0.0, 0.0);
            }
            if (wheel <= 4u) {
                // Spin about the pivot's x axis (rotation.x = spin, three's convention).
                let cs = cos(a.anim);
                let sn = sin(a.anim);
                q = vec3<f32>(q.x, q.y * cs - q.z * sn, q.y * sn + q.z * cs);
                qn = vec3<f32>(qn.x, qn.y * cs - qn.z * sn, qn.y * sn + qn.z * cs);
            }
            if (wi < 2u) {
                // Front wheels steer about y (rotation.y = steer).
                let cs = cos(a.steer);
                let sn = sin(a.steer);
                q = vec3<f32>(q.x * cs + q.z * sn, q.y, -q.x * sn + q.z * cs);
                qn = vec3<f32>(qn.x * cs + qn.z * sn, qn.y, -qn.x * sn + qn.z * cs);
            }
            p = q + piv;
            n = qn;
        }
    }
    var out: AgPose;
    out.local = p;
    // a vehicle drawn at its instance scale (1.0 except in the trial
    // switch; a person's or a creature's position above already carries it).
    var pw = p;
    // (`--wheel-travel`) the player's car: each wheel rides its own spring. Only the
    // drawn place moves; `local` stays the model's, which the tyres' maps read.
    if (m.model_class == AG_VEHICLE && (a.flags & AG_PLAYER) != 0u && (a.clip & 0x800000u) != 0u) {
        let part = tag >> 16u;
        if (part > 0u && part < 9u) {
            let wi = (part - 1u) % 4u;
            let corner = select(2u, 0u, wi < 2u) + select(1u, 0u, m.wheel[wi].x > 0.0);
            pw.y += f32(extractBits(i32(a.clip), 5u * corner, 5u)) * 0.008;
        }
    }
    if (m.model_class == AG_VEHICLE) {
        pw = p * a.scale;
    }
    out.world = a.pos + ag_rotate(a.rot, pw);
    out.normal = ag_rotate(a.rot, n);
    out.agent = index;
    return out;
}
