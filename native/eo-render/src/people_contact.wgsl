// Appended to the agents' colour shader (agents.rs) with `--people-contact` (default on;
// `--no-people-contact` omits it): its own pipeline, drawn after the agents' opaque list in the city pass.

// ---- the ground a person stands on, occluded by them (`--people-contact`;
// agents.rs `PEOPLE_CONTACT`, its own pipeline drawn after the agents) ----
// A person's body hides part of the sky (and interior room bounce / overhead
// practical light) from the ground round them: most at the shoes' edges, a soft
// pool under the legs and hips. Each person is 9 posed spheres riding their
// skeleton (eo-agents `people::add_contact_anchors`: heels and toes, shins,
// thighs, the pelvis). Outdoors the sky/ambient share is occluded by the
// cosine-weighted solid angle product over those spheres; inside `InteriorVolume`s
// (`SF_INTERIOR_VOLUMES`), direct sun key is sealed by `(1 - iv.seal_sun)`,
// ambient irradiance blends toward the volume's floor bounce (`iv.ambient_floor`),
// outdoor marine fog scales by `(1 - iv.weight)`, and the single dominant overhead
// practical casts a soft pelvis + shoe ground shadow onto glossy marble floors,
// stairs, and under benches. Each fragment intersects the view ray with the ground
// plane under the feet so shadows seat flush on sloped walkways and ramps.
const PC_PARTS: u32 = 9u;
// the joint posing each anchor (eo-agents people `CONTACT_JOINTS`): the left
// shoe's heel and toe halves on Bip01 L Foot, the right's on R Foot, the
// calves, the thighs, the pelvis.
const PC_JOINTS: array<u32, 9> = array<u32, 9>(49u, 49u, 53u, 53u, 48u, 52u, 47u, 51u, 0u);
const PC_EXTENT_M: f32 = 1.35;
const PC_REACH_M: f32 = 45.0;
const PC_FADE_SPAN_M: f32 = 8.0;
const PC_LIFT_M: f32 = 0.03;

struct PcOut {
    @builtin(position) clip: vec4<f32>,
    // xyz the quad's lifted point, w the ground's height under the person
    @location(0) world: vec4<f32>,
    @location(1) @interpolate(flat) s0: vec4<f32>,
    @location(2) @interpolate(flat) s1: vec4<f32>,
    @location(3) @interpolate(flat) s2: vec4<f32>,
    @location(4) @interpolate(flat) s3: vec4<f32>,
    @location(5) @interpolate(flat) s4: vec4<f32>,
    @location(6) @interpolate(flat) s5: vec4<f32>,
    @location(7) @interpolate(flat) s6: vec4<f32>,
    @location(8) @interpolate(flat) s7: vec4<f32>,
    @location(9) @interpolate(flat) s8: vec4<f32>,
    // xy feet middle xz, z quad half-extent (m), w distance fade (0..1)
    @location(10) @interpolate(flat) body: vec4<f32>,
};

fn pc_in_frustum(center: vec3<f32>, radius: f32) -> bool {
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = ag.planes[p];
        if (dot(pl.xyz, center) + pl.w < -radius) {
            return false;
        }
    }
    return true;
}

// Joint `j`'s skinning rows as ag_pose blends them for agent `a`.
fn pc_rows(a: AgAgent, m: AgModel, j: u32) -> mat3x4<f32> {
    let wn = ag.clip_frames.x;
    let wf = fract(a.anim) * f32(wn);
    let wf0 = u32(floor(wf)) % wn;
    let wf1 = (wf0 + 1u) % wn;
    let c = min(a.clip, 3u);
    let cn = ag.clip_frames[c];
    let cb = ag.clip_base[c];
    let cf = fract(a.clip_phase) * f32(cn);
    let cf0 = cb + u32(floor(cf)) % cn;
    let cf1 = cb + (u32(floor(cf)) + 1u) % cn;
    let ww = ag_walk_weight(a.clip, a.steer, a.speed);
    let wb = ag.clip_base.x;
    return ag_joint_rows(m.skeleton, m.joints, j, wb + wf0, wb + wf1, fract(wf), cf0, cf1, fract(cf), ww, false);
}

fn pc_apply(a: AgAgent, r: mat3x4<f32>, p: vec3<f32>) -> vec3<f32> {
    let p4 = vec4<f32>(p, 1.0);
    let q = vec3<f32>(dot(r[0], p4), dot(r[1], p4), dot(r[2], p4)) * a.scale;
    return a.pos + ag_rotate(a.rot, q);
}

@vertex
fn agent_contact_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> PcOut {
    var out: PcOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0); // nothing drawn
    if (ii >= ag.counts.x) {
        return out;
    }
    let a = ag_agents[ii];
    let m = ag_models[a.model];
    let anchors = m.pad.x;
    let dist = distance(a.pos, frame.cam_pos.xyz);
    if (m.model_class != AG_PERSON || m.pad.y < PC_PARTS || a.scale <= 0.0 || a.clip == AG_CABIN_CLIP || a.clip == AG_RIDING_CLIP || dist >= PC_REACH_M) {
        return out;
    }
    // Frustum cull before skinning any bone matrices.
    if (!pc_in_frustum(vec3<f32>(a.pos.x, a.pos.y + 0.1, a.pos.z), PC_EXTENT_M * 1.5 + 0.5)) {
        return out;
    }
    var s: array<vec4<f32>, 9>;
    var c = vec2<f32>(0.0);
    var joints = PC_JOINTS;
    var last_j = 0xffffffffu;
    var r: mat3x4<f32>;
    for (var k = 0u; k < PC_PARTS; k = k + 1u) {
        let j = joints[k];
        if (j != last_j) {
            r = pc_rows(a, m, j);
            last_j = j;
        }
        let b = ag_bones[anchors + k];
        s[k] = vec4<f32>(pc_apply(a, r, b.xyz), b.w * a.scale);
        if (k < 4u) {
            c = c + s[k].xz * 0.25;
        }
    }
    // Shift the lifted quad's XZ toward the camera along the view ray through `c`
    // so the fragment's view-ray ground intersection stays centered on the feet
    // even at shallow angles on long walkways.
    let eye = frame.cam_pos.xyz;
    var q_center = c;
    let eye_h = eye.y - a.pos.y;
    if (eye_h > PC_LIFT_M + 0.05) {
        let shift = (eye.xz - c) * (PC_LIFT_M / eye_h);
        let sl = length(shift);
        let max_shift = PC_EXTENT_M * 0.65;
        q_center = c + select(shift, shift * (max_shift / sl), sl > max_shift);
    }
    var corner = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let xz = q_center + corner[vi % 6u] * PC_EXTENT_M;
    let w = vec3<f32>(xz.x, a.pos.y + PC_LIFT_M, xz.y);
    let dist_fade = 1.0 - smoothstep(max(PC_REACH_M - PC_FADE_SPAN_M, 0.0), PC_REACH_M, dist);
    out.clip = frame.view_proj * vec4<f32>(w, 1.0);
    out.world = vec4<f32>(w, a.pos.y);
    out.s0 = s[0];
    out.s1 = s[1];
    out.s2 = s[2];
    out.s3 = s[3];
    out.s4 = s[4];
    out.s5 = s[5];
    out.s6 = s[6];
    out.s7 = s[7];
    out.s8 = s[8];
    out.body = vec4<f32>(c.x, c.y, PC_EXTENT_M, dist_fade);
    return out;
}

// 1 - a sphere's cosine-weighted solid angle seen from ground point g (normal up).
fn pc_sphere(g: vec3<f32>, s: vec4<f32>) -> f32 {
    let d = s.xyz - g;
    let l2 = dot(d, d);
    let r2 = s.w * s.w;
    if (l2 <= r2) {
        return 0.0;
    }
    let l = sqrt(l2);
    return 1.0 - clamp(d.y / l, 0.0, 1.0) * r2 / l2;
}

// Soft disc-over-disc cover of a luminaire (radius `src`, `dist` away along unit `l`)
// by body sphere `s` (xyz center, w radius), seen from ground point `g`.
fn pc_lamp_sphere(g: vec3<f32>, l: vec3<f32>, dist: f32, src: f32, s: vec4<f32>) -> f32 {
    if (s.w <= 0.0) {
        return 0.0;
    }
    let d = s.xyz - g;
    let t = dot(d, l);
    if (t <= 0.0 || t >= dist) {
        return 0.0;
    }
    let perp = length(d - l * t);
    let rl = max(src * t / dist, 0.02);
    let r = s.w;
    let most = min(1.0, (r * r) / (rl * rl));
    return most * (1.0 - smoothstep(abs(r - rl), r + rl, perp));
}

fn pc_factor(in: PcOut) -> f32 {
    // View-ray ground plane intersection (ported from people_capsules.wgsl):
    // eliminates parallax lag and floating on sloped walkways, hills, and ramps.
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let eye = frame.cam_pos.xyz;
    var g = vec3<f32>(in.world.x, in.world.w, in.world.z);
    let drop = eye.y - in.world.y;
    if (drop > 1e-3 && eye.y > in.world.w) {
        let t = min((eye.y - in.world.w) / drop, 2.5);
        g = eye + (in.world.xyz - eye) * t;
    }
    let half = in.body.z;
    let rd = length(g.xz - in.body.xy);
    if (rd >= half) {
        return 1.0;
    }
    let edge_fade = (1.0 - smoothstep(half * 0.65, half, rd)) * in.body.w;
    if (edge_fade <= 1e-4) {
        return 1.0;
    }
    var vis = pc_sphere(g, in.s0) * pc_sphere(g, in.s1) * pc_sphere(g, in.s2) * pc_sphere(g, in.s3) * pc_sphere(g, in.s4);
    vis = vis * pc_sphere(g, in.s5) * pc_sphere(g, in.s6) * pc_sphere(g, in.s7) * pc_sphere(g, in.s8);

    var iv_weight = 0.0;
    var iv_seal_sun = 0.0;
    var iv_seal_sky = 0.0;
    var iv_amb_floor = vec4<f32>(0.0);
    var iv_haze = vec4<f32>(0.0);
    var iv_flags = 0u;
// sf:INTERIOR_VOLUMES+
    if (SF_INTERIOR_VOLUMES) {
        let iv = iv_eval(g);
        iv_weight = iv.weight;
        iv_seal_sun = iv.seal_sun;
        iv_seal_sky = iv.seal_sky;
        iv_amb_floor = iv.ambient_floor;
        iv_haze = iv.haze_params;
        iv_flags = iv.flags;
    }
// sf:end
    if (iv_weight <= 1e-4 && vis >= 0.999) {
        return 1.0;
    }

    // The ground's light: ambient (sky/env or interior room bounce), direct sun key (sealed inside
    // IV_SEAL_SUN volumes), and clustered local practicals (tracking the single dominant overhead
    // practical inside InteriorVolumes for soft pelvis + shoe ground shadow projection).
    let lifted = g + up * PC_LIFT_M;
    let env_i = look.ambient.w * look.env_class.w;
    var e_amb = lk_luma(look.hemi_sky.xyz + look.ambient.xyz + lk_sh(up) * env_i);
    var e_key = 0.0;
    if (look.key_dir.y > 0.0 && iv_seal_sun < 0.999) {
        e_key = lk_luma(look.key.xyz) * look.key_dir.y * lk_shadow(lifted, up) * sky_cloud_transmittance(g) * (1.0 - iv_seal_sun);
    }
    var e_lamps = 0.0;
    var dom_e = 0.0;
    var dom_l = up;
    var dom_dist = 1.0;
    var dom_src = 0.35;
    if (sky_on(skyu.flags.x, SKY_LIGHTS) && skyu.lights.x != 0u && frame.copy_step.z < 0.5) {
        let cl = pl_cluster(g);
        if (cl.y > 0u) {
            let cine = SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC);
            for (var i = 0u; i < cl.y; i = i + 1u) {
                let li = sky_lights[sky_clusters[cl.x + i]];
                let d = li.pos - g;
                let d2 = dot(d, d);
                if (d.y <= 0.0 || d2 >= li.range * li.range) {
                    continue;
                }
                let dist = max(sqrt(d2), 1e-3);
                let l = d / dist;
                let e = pl_shape(li, l, dist, cine) * l.y * lk_luma(li.color);
                if (e <= 0.0) {
                    continue;
                }
                e_lamps = e_lamps + e;
                if (iv_weight > 0.01 && l.y > 0.20 && e > dom_e) {
                    dom_e = e;
                    dom_l = l;
                    dom_dist = dist;
                    let is_tube = (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0;
                    dom_src = clamp(select(SKY_CINE_SRC_STREET, 0.35 * max(li.size, 0.25), is_tube), 0.18, 0.55);
                }
            }
        }
    }
    if (iv_seal_sky > 0.0) {
        let iv_base = select(max(e_amb * 0.18, 0.030 / max(look.key.w, 0.25)), iv_amb_floor.w, iv_amb_floor.w > 0.0);
        let iv_tint_l = select(1.0, lk_luma(iv_amb_floor.rgb), any(iv_amb_floor.rgb > vec3<f32>(1e-4)));
        // Blend ambient toward the volume's base floor irradiance plus indirect wall/ceiling bounce
        // from overhead practicals so shadows read naturally on glossy marble floors and benches.
        let e_iv_amb = iv_base * iv_tint_l * 1.08 + 0.32 * e_lamps;
        e_amb = mix(e_amb, e_iv_amb, iv_seal_sky);
    }
    var lost = e_amb * (1.0 - vis);
    if (iv_weight > 0.01 && dom_e > 1e-4) {
        var dom_vis = 1.0;
        dom_vis = dom_vis * (1.0 - pc_lamp_sphere(g, dom_l, dom_dist, dom_src, in.s0));
        dom_vis = dom_vis * (1.0 - pc_lamp_sphere(g, dom_l, dom_dist, dom_src, in.s1));
        dom_vis = dom_vis * (1.0 - pc_lamp_sphere(g, dom_l, dom_dist, dom_src, in.s2));
        dom_vis = dom_vis * (1.0 - pc_lamp_sphere(g, dom_l, dom_dist, dom_src, in.s3));
        dom_vis = dom_vis * (1.0 - pc_lamp_sphere(g, dom_l, dom_dist, dom_src, vec4<f32>(in.s8.xyz, in.s8.w * 1.15)));
        lost = lost + dom_e * (1.0 - dom_vis) * iv_weight;
    }
    if (lost <= 0.0) {
        return 1.0;
    }
    let vd = dot(g - look.cam_pos.xyz, look.cam_fwd.xyz);
    var fog = lk_smooth(look.fog.x, look.fog.y, vd) * (1.0 - iv_weight);
// sf:INTERIOR_VOLUMES+
    if (SF_INTERIOR_VOLUMES && iv_weight > 0.0 && (iv_flags & IV_DEPTH_HAZE) != 0u && iv_haze.w > 0.0) {
        fog = clamp(fog + (1.0 - exp(-max(vd, 0.0) * iv_haze.w)) * iv_weight, 0.0, 1.0);
    }
// sf:end
    let max_dark = mix(1.0, 0.78, iv_weight);
    let dark = min(lost / max(e_amb + e_key + e_lamps, 1e-6), max_dark);
    return 1.0 - dark * edge_fade * (1.0 - fog);
}

@fragment
fn agent_contact_fs(in: PcOut) -> @location(0) vec4<f32> {
    return vec4<f32>(vec3<f32>(pc_factor(in)), 1.0);
}

@fragment
fn agent_contact_fs_ids(in: PcOut) -> AgIdsOut {
    var out: AgIdsOut;
    out.color = vec4<f32>(vec3<f32>(pc_factor(in)), 1.0);
    out.ids = vec2<u32>(0u, 0u);
    return out;
}
