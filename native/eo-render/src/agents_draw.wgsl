// Moving things in the city pass: appended to draw.wgsl + look_common.wgsl +
// look_light.wgsl + agents_common.wgsl (agents.rs). Group 0 has draw.wgsl's
// layout but the agent library's own buffers (frame, one object entry for the
// look's material class, the agent materials, the civilian atlases); group 1
// is the look's; group 2 the agent data. Lighting, shadows and fog are the
// city's own `look_light`.

const AG_M_PAINT: u32 = 256u;
// eo-agents automotive.rs: a working vehicle's paint, and one in its file's own colour
const AG_M_COMMERCIAL: u32 = 262144u;
const AG_M_OWN_PAINT: u32 = 524288u;
const AG_M_TAIL: u32 = 512u;
const AG_M_BRAKE: u32 = 1024u;
const AG_M_INDICATOR: u32 = 2048u;
const AG_M_HEAD: u32 = 4096u;
const AG_M_DRL: u32 = 8192u;
const AG_M_REVERSE: u32 = 16384u;
const AG_M_REFLEX: u32 = 128u;
const AG_M_ATLAS: u32 = 32768u;
// eo-agents automotive.rs `M_MARKER`: a truck's steady amber front marker.
const AG_M_MARKER: u32 = 67108864u;
// eo_agents AGENT_IN_BORE, BORE_DEPTH_SHIFT, BORE_DEPTH_QUANT (agents.rs tests them):
// a car in a tunnel's bore and how far in from its portal.
const AG_IN_BORE: u32 = 262144u;
const AG_BORE_DEPTH_SHIFT: u32 = 20u;
const AG_BORE_DEPTH_QUANT: f32 = 4.0;

// (`--car-finish`, `--car-signals`, agents.rs `AgentPipes`) Which agents a colour
// pipeline draws: 0 every one (one pipeline, as before), 1 the cars, 2 the
// people; each compiled without the other's code.
const AG_PIPE: u32 = 0u;
// (`agent_solid`, agents.rs `solid_depth`) Whether the pipeline draws only the triangles no
// fragment of which can be discarded (`ag_holes`): their depth, before every agent is shaded.
const AG_SOLID: bool = false;
// (`--npc-fade`; specialized by agents.rs when enabled) Screen-space IGN dither fade.
const SF_NPC_FADE: bool = false;
// (`--npc-realism`; specialized by agents.rs when enabled) Living character skin, eye,
// rain-wetness, cloth micro-weave, and shoe-to-pavement grounding (off restores exact prior output).
const SF_NPC_REALISM: bool = false;

// (`--car-split`, agents_car_split.rs `Kinds`) What the materials a car pipeline
// draws can be, from its draws' own materials: a `false` only where no material
// it draws is of that kind (the code the kind guards never runs there, and
// compiles out). All `true` without the switch and in every other pipeline.
const AG_FAM_PAINT: bool = true;
const AG_FAM_LAMP: bool = true;
const AG_FAM_GLASS: bool = true;
const AG_FAM_THIN: bool = true;
const AG_FAM_BLEND: bool = true;
const AG_FAM_OPAQUE: bool = true;
// bit r: role r (`AG_ROLE_*`)
const AG_FAM_ROLES: u32 = 0xffffu;

fn ag_fam_role(r: u32) -> bool {
    return (AG_FAM_ROLES & (1u << r)) != 0u;
}

// `F_BLEND` is never set by the shader: a pipeline drawing one side alone knows it.
fn ag_fam_blend(flags: u32) -> bool {
    return AG_FAM_BLEND && (!AG_FAM_OPAQUE || (flags & F_BLEND) != 0u);
}

fn ag_fam_glass(flags: u32) -> bool {
    return AG_FAM_GLASS && (flags & F_GLASS) != 0u;
}

fn ag_fam_thin(flags: u32) -> bool {
    return AG_FAM_THIN && (flags & F_THIN_GLASS) != 0u;
}

fn ag_pipe_cars() -> bool {
    return AG_PIPE != 2u;
}

fn ag_pipe_people() -> bool {
    return AG_PIPE != 1u;
}

// `@invariant`, here and in the velocity pass (sky_velocity.wgsl): that pass is depth-tested against
// this position from a shader compiled apart. Under fast math the two may round a vertex differently,
// by up to the world's own step at city distance, and single triangles then fail the test.
struct AgOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) local: vec3<f32>,
    @location(4) @interpolate(flat) material: u32,
    @location(5) @interpolate(flat) agent: u32,
    // CAR_WEAR_OUT
// sf:PBR_MAPS+
    @location(6) material_uv: vec4f,
// sf:end
// sf:CAR_WHEEL_MASTER+
    // (`--car-wheel-master`) the drawn level of detail (the cull's `ag_visible` entry): the tyres' maps by level
    @location(7) @interpolate(flat) wheel_lod: u32,
// sf:end
// sf:CAR_GLASS+
    // (`--car-glass-master`) the pane class from the body's glass components (glass.rs
    // `tag_vertices`): 0 the old normal/split rule, 1 windscreen, 2 front side, 3 rear side,
    // 4 rear window.
    @location(8) @interpolate(flat) glass_pane: u32,
// sf:end
    // NPC_REALISM_OUT
// sf:CAR_SURFACES+
    // (`--car-surfaces`) the point on the part as built, so a door's or a seat's grain stays on it
    // Wear, dents and resident roles can occupy 9, 10 and 11 together.
    @location(12) sf_rest: vec3f,
// sf:end
};

fn ag_person_vrole(in: AgOut) -> u32 { return 0u; }

// Whether a fragment of material `mi` on this agent can be discarded (`ag_surface`,
// `ag_car_finish`, gltf_maps.wgsl `pbr_core`): the same answer at the three corners of a
// triangle (one material, one agent). Wider than the fragments' own tests, never narrower: a
// new `ag_hole` in the opaque agents' shader needs its condition here, or what is seen
// through the hole is lost.
fn ag_holes(mi: u32, a: AgAgent) -> bool {
    let m = materials[mi];
    if (SF_NPC_FADE && (m.flags & AG_M_CONTACT) == 0u && ag_fade_byte(a) < 255u) {
        return true; // the dithered fade
    }
    if (ag_pipe_people() && (m.flags & AG_M_ATLAS) != 0u) {
        // A fitted model's pad.z is zero or one plus a verified opaque
        // albedo layer. Another layer or an alpha mask still needs cut-outs.
        let model = ag_models[a.model];
        let role = (m.flags >> 27u) & 15u;
        let fitted = model.model_class == AG_PERSON && model.pad.w == 0x31484f45u
            && m.layer >= 0 && model.pad.z == u32(m.layer) + 1u
            && (m.flags & 0x02000000u) != 0u && role >= 1u && role <= 9u
            && (m.flags & (F_BLEND | F_GLASS | F_THIN_GLASS)) == 0u
            && m.params.w == 0.0 && m.emissive.w >= 0.0;
        if (!fitted) { return true; }
    }
    if (ag_pipe_cars() && m.layer != -2) {
        // the perforated trim (family 9), the material's own or the player's finish over it (`ag_vehicle_instance`)
        if (m.params.w == -9.) {
            return true;
        }
        let code = a.clip >> 24u;
        let slot = (u32(abs(m.rough_flatten)) >> 11u) & 63u;
        if (m.params.w < 0. && code >= 8u && slot > 0u && slot < 64u
            && ag_models[a.model].model_class == AG_VEHICLE) {
            let start = arrayLength(&materials) - (code - 7u) * 64u;
            if (materials[start + slot].params.w == -9.) {
                return true;
            }
        }
    }
// sf:PBR_MAPS+
    if (m.emissive.w < 0.) {
        // an alpha-masked base colour map
        let record = u32(-m.emissive.w);
        let count = u32(-1 - materials[record].layer);
        for (var i = 0u; i < count; i++) {
            let desc = materials[record + 1u + i];
            if (u32(desc.emissive.w) == 14u && desc.rough_flatten >= 0.) {
                return true;
            }
        }
    }
// sf:end
    return false;
}

// (`--muni-lrv4`) The textured rail car's normal: the 8-bit one and the two
// bytes that hold what its two smaller components lost, the largest from unit
// length (eo_agents::rail::lrv4 `unpack_rail_normal`).
fn ag_rail_normal(p: vec3f, rest: vec2u) -> vec3f {
    let q = round(p * 127.0);
    let a = abs(q);
    let e = (vec2f(rest) - 127.0) / 254.0;
    if (a.x >= a.y && a.x >= a.z) {
        let v = (q.yz + e) / 127.0;
        return vec3f(sign(q.x) * sqrt(max(1.0 - dot(v, v), 0.0)), v);
    }
    if (a.y >= a.z) {
        let v = (q.xz + e) / 127.0;
        return vec3f(v.x, sign(q.y) * sqrt(max(1.0 - dot(v, v), 0.0)), v.y);
    }
    let v = (q.xy + e) / 127.0;
    return vec3f(v, sign(q.z) * sqrt(max(1.0 - dot(v, v), 0.0)));
}

// A car's screen (finish kind 12, VehicleScreen): the corner's place on its glass, -1..1
// across as the driver reads it and up, from the body's screen row (eo-agents cockpit.rs); the
// cluster's carries +4 across. Every other corner keeps `uv`.
fn ag_screen_uv(uv: vec2f, pos: vec3f, mi: u32, agent: u32) -> vec2f {
    let m = materials[mi];
    let model = ag_agents[agent].model;
    if (m.params.w >= 0. || ((u32(abs(m.rough_flatten)) >> 7u) & 15u) != 12u || ag_models[model].model_class != AG_VEHICLE) {
        return uv;
    }
    let head = ag_bones[arrayLength(&ag_bones) - 1u];
    if (head.z != 27041.0 || f32(model) >= head.y) {
        return uv;
    }
    // (CLUSTER_X_M, cockpit.rs)
    let cluster = pos.x > 0.22;
    let r = ag_bones[u32(head.x) + model * 8u + select(7u, 6u, cluster)];
    if (r.z <= 0.) {
        return uv;
    }
    return vec2f((r.x - pos.x) / r.z, (pos.y - r.y) / r.w) + vec2f(select(0., 4., cluster), 0.);
}

// A screen's white by day, as a share of a white face under the sky, the ambient and a quarter
// of the sun: real car screens turn themselves up to about 500 to 800 cd/m2 (estimate).
const AG_SCREEN_DAY: f32 = 0.2;

// One lit character of the plates' font in the box of half size `h` round `c`.
fn ag_screen_char(p: vec2f, c: vec2f, h: vec2f, k: u32, f: f32) -> f32 {
    let q = (p - c) / (2. * h) + 0.5;
    if (any(q < vec2f(0.)) || any(q > vec2f(1.))) {
        return 0.;
    }
    return ag_car_font_ink(ag_car_font(k), q, vec2f(f) / (2. * h));
}

// The needles' sweep from zero to full (agents_common.wgsl turns them by the same), and the
// full scales: 120 mph and 8000 rpm (cockpit.rs).
const AG_DIAL_SWEEP: f32 = 4.60767;

// A line `half` wide, `off` from the pixel's middle, the pixel `f` across: its share of the
// pixel, so a mark thinner than a pixel fades instead of crawling.
fn ag_dial_line(off: f32, half: f32, f: f32) -> f32 {
    return clamp((half + 0.5 * f - off) / f, 0., 1.) * min(2. * half / f, 1.);
}

fn ag_dial_at(angle: f32, r: f32) -> vec2f {
    return vec2f(cos(angle), sin(angle)) * r;
}

// The printed face of a drawn dial (eo-agents cockpit.rs `add_dial_faces`) at `p`, -1..1 across
// and up the disc as the driver reads it: x the white ink, y the red. `par` is the material's
// `base` (kind / 4, the needle's zero in turns, the red line's share), `f` a pixel in radii.
// Marks as production clusters print them: on a 45 mm radius, numerals 5.6 mm and major ticks 6.
fn ag_dial_face(p: vec2f, par: vec4f, f: f32) -> vec2f {
    let kind = u32(par.x * 4. + 0.5);
    let r = length(p);
    var ink = 0.;
    var red = 0.;
    if (kind >= 2u) {
        // fuel and temperature: from lower left, 270 degrees clockwise to lower right
        let zero = -2.35619;
        let sweep = 4.71239;
        let t = ((zero - atan2(p.y, p.x)) / 6.283185 + 1.) % 1. * 6.283185 / sweep;
        let k = round(t * 4.);
        if (k >= 0. && k <= 4.) {
            let major = (u32(k) % 2u) == 0u;
            ink = ag_dial_line(abs(t * 4. - k) * sweep / 4. * r, 0.02, f)
                * ag_dial_line(abs(r - select(0.76, 0.72, major)), select(0.06, 0.1, major), f);
        }
        // E and F, or C and H, inside the ends
        let h = vec2f(0.09, 0.13);
        ink += ag_screen_char(p, ag_dial_at(zero, 0.42), h, select(14u, 12u, kind == 3u), f)
            + ag_screen_char(p, ag_dial_at(zero - sweep, 0.42), h, select(15u, 17u, kind == 3u), f);
        return vec2f(min(ink, 1.), 0.);
    }
    let zero = par.y * 6.283185;
    // how far round from zero, the needle's way (clockwise); the gap below counts from -gap/2
    let gap = 6.283185 - AG_DIAL_SWEEP;
    let turn = ((zero - atan2(p.y, p.x) + 0.5 * gap) / 6.283185 + 2.) % 1. * 6.283185 - 0.5 * gap;
    let t = turn / AG_DIAL_SWEEP;
    let majors = select(8., 6., kind == 0u);
    let minors = select(16., 24., kind == 0u);
    let each = u32(minors / majors);
    let k = clamp(round(t * minors), 0., minors);
    let major = (u32(k) % each) == 0u;
    let tick = ag_dial_line(abs(t * minors - k) * AG_DIAL_SWEEP / minors * r, select(0.008, 0.014, major), f)
        * ag_dial_line(abs(r - select(0.9, 0.865, major)), select(0.035, 0.067, major), f);
    if (kind == 1u && t >= par.z && t <= 1. + 0.01) {
        red = max(ag_dial_line(abs(r - 0.955), 0.022, f), tick);
    } else {
        ink = tick;
    }
    // the numeral of the nearest major tick: 0 to 120 by 20, or 0 to 8 (times 1000)
    let m = clamp(round(t * majors), 0., majors);
    let c = ag_dial_at(zero - m / majors * AG_DIAL_SWEEP, 0.64);
    let h = vec2f(0.052, 0.08);
    if (kind == 0u) {
        let v = u32(m) * 20u;
        if (v >= 100u) {
            ink += ag_screen_char(p, c - vec2f(0.123, 0.), h, 1u, f) + ag_screen_char(p, c, h, (v / 10u) % 10u, f)
                + ag_screen_char(p, c + vec2f(0.123, 0.), h, 0u, f);
        } else if (v > 0u) {
            ink += ag_screen_char(p, c - vec2f(0.062, 0.), h, v / 10u, f) + ag_screen_char(p, c + vec2f(0.062, 0.), h, 0u, f);
        } else {
            ink += ag_screen_char(p, c, h, 0u, f);
        }
        // MPH
        let s = vec2f(0.035, 0.052);
        ink += ag_screen_char(p, vec2f(-0.085, -0.42), s, 21u, f) + ag_screen_char(p, vec2f(0., -0.42), s, 23u, f)
            + ag_screen_char(p, vec2f(0.085, -0.42), s, 17u, f);
    } else {
        ink += ag_screen_char(p, c, h, u32(m), f);
        // X1000
        let s = vec2f(0.028, 0.042);
        ink += ag_screen_char(p, vec2f(-0.14, -0.42), s, 30u, f) + ag_screen_char(p, vec2f(-0.07, -0.42), s, 1u, f)
            + ag_screen_char(p, vec2f(0., -0.42), s, 0u, f) + ag_screen_char(p, vec2f(0.07, -0.42), s, 0u, f)
            + ag_screen_char(p, vec2f(0.14, -0.42), s, 0u, f);
    }
    return vec2f(min(ink, 1.), red);
}

// Our own pictures for a car's screens, at `uv` (`ag_screen_uv`), `f` a pixel's footprint in
// those units: the cluster's speed in miles an hour and its gear (P, D, R), the centre's map,
// north up, that moves with the car. Shares of the screen's own glow.
// `light` 0: the night's dark theme, 1: the day's light one, as car screens change by themselves.
fn ag_cockpit_screen(uv: vec2f, a: AgAgent, f: f32, light: f32) -> vec3f {
    if (uv.x > 2.) {
        let p = uv - vec2f(4., 0.);
        let mph = u32(min(round(abs(a.speed) * 2.23694), 199.));
        var ink = ag_screen_char(p, vec2f(0., 0.12), vec2f(0.17, 0.62), mph % 10u, f);
        if (mph >= 10u) {
            ink += ag_screen_char(p, vec2f(-0.4, 0.12), vec2f(0.17, 0.62), (mph / 10u) % 10u, f);
        }
        if (mph >= 100u) {
            ink += ag_screen_char(p, vec2f(-0.8, 0.12), vec2f(0.17, 0.62), 1u, f);
        }
        // "MPH" under the speed (M 21, P 23, H 17 in the font)
        ink += 0.6 * (ag_screen_char(p, vec2f(-0.16, -0.75), vec2f(0.06, 0.18), 21u, f)
            + ag_screen_char(p, vec2f(0., -0.75), vec2f(0.06, 0.18), 23u, f)
            + ag_screen_char(p, vec2f(0.16, -0.75), vec2f(0.06, 0.18), 17u, f));
        let gear = select(select(13u, 23u, abs(a.speed) < 0.3), 24u, (a.flags & AG_FLAG_REVERSE) != 0u);
        let g = ag_screen_char(p, vec2f(0.66, 0.05), vec2f(0.11, 0.42), gear, f);
        return vec3f(0.012, 0.016, 0.024) + vec3f(0.95) * ink + vec3f(0.25, 0.85, 0.55) * g;
    }
    // the map: 2.5 screens' half width is 150 m of ground; streets every 90 m and 180 m
    let at = a.pos.xz + vec2f(uv.x, -uv.y * 0.4) * 150.;
    let px = max(f * 150., 1.);
    let street = abs(fract(at / vec2f(90., 180.)) - 0.5) * vec2f(90., 180.);
    let road = 1. - smoothstep(4., 4. + px, min(street.x, street.y));
    // some blocks are parks
    let green = st_hash(floor(at / vec2f(90., 180.) + 0.5)) > 0.82;
    let block = mix(select(vec3f(0.035, 0.055, 0.085), vec3f(0.03, 0.075, 0.05), green), select(vec3f(0.74, 0.75, 0.73), vec3f(0.55, 0.74, 0.5), green), light);
    var col = mix(block, mix(vec3f(0.22, 0.26, 0.32), vec3f(1.), light), road);
    // the car, an arrow along its heading
    let fwd = ag_rotate(a.rot, vec3f(0., 0., 1.));
    let h = normalize(vec2f(fwd.x, -fwd.z) + vec2f(1e-5, 0.));
    let q = vec2f(uv.x, uv.y * 0.4);
    let along = dot(q, h);
    let side = abs(q.x * h.y - q.y * h.x);
    col = mix(col, mix(vec3f(0.3, 0.75, 1.), vec3f(0.03, 0.2, 0.85), light), step(-0.07, along) * step(along, 0.1) * step(side, (0.1 - along) * 0.45));
    // a bar along the foot: the audio's track and how far into it
    if (uv.y < -0.68) {
        let done = fract(abs(a.pos.x + a.pos.z) / 900.);
        col = mix(vec3f(0.02, 0.026, 0.04), vec3f(0.62, 0.63, 0.64), light);
        if (abs(uv.y + 0.84) < 0.035 && abs(uv.x) < 0.85) {
            col = select(mix(vec3f(0.14), vec3f(0.4), light), mix(vec3f(0.95, 0.6, 0.25), vec3f(0.85, 0.3, 0.05), light), uv.x < done * 1.7 - 0.85);
        }
    }
    return col;
}

// A vertex of the seated player's own head or neck round the lens (the driver's view): those of
// neck, head and face (joints 4 to 8) gather below the eye. By the bone, not by the place alone, so
// shoulders, arms and sleeves stay whole. The shadow and the other people are as before.
fn ag_own_head(world: vec3<f32>, agent: u32, joints: vec4<u32>, weights: vec4<f32>) -> bool {
    let own = ag_agents[agent];
    if ((own.flags & AG_PLAYER) == 0u || ag_models[own.model].model_class != AG_PERSON) {
        return false;
    }
    let off = world - frame.cam_pos.xyz;
    let of_head = dot(weights, vec4<f32>((joints >= vec4<u32>(4u)) & (joints <= vec4<u32>(8u))));
    // (getting in and out, a little wider: the eye trails the head as it ducks)
    let moving = (own.flags & AG_CABIN_WIDE) == 0u;
    return dot(off.xz, off.xz) < select(0.09, 0.18, moving) && off.y > select(-0.17, -0.30, moving) && of_head > 0.35;
}

@vertex
fn agent_vs(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
    @location(5) tag: u32,
    @builtin(instance_index) inst: u32,
) -> AgOut {
    if (AG_SOLID) {
        // a triangle that can have holes, or an agent in a bore (the opaque pipeline discards it): off the screen
        let a = ag_agents[ag_visible[inst] & 0x0fffffffu];
        if ((SF_TUNNELS && (a.flags & AG_IN_BORE) != 0u) || ag_holes(tag & 0xffffu, a)) {
            var none: AgOut;
            none.clip = vec4f(2., 2., 0., 1.);
            return none;
        }
    }
    // (`--car-materials`) a car's normal with its refinement (`ag_car_normal`; a person's spare byte is 0).
    var nrm = normal.xyz;
    var tex = uv;
    var lanes = joints;
    // 127 and 126 in the spare byte, beyond every code of a road car, are the
    // textured rail car's (lrv4 `NORMAL_IN_JOINTS`, `NORMAL_IN_UV`).
    if (normal.w > 0.9) {
        if (normal.w > 0.996) {
            nrm = ag_rail_normal(normal.xyz, joints.xy);
            lanes = vec4u(0u);
        } else {
            nrm = ag_rail_normal(normal.xyz, vec2u(round(uv * 65535.0)));
            tex = vec2f(0.);
        }
    } else if (SF_CAR_MATERIALS && normal.w != 0.0 && ag.misc.y != 0u) {
        nrm = ag_car_normal(normal);
    }
    var bind_pos = pos;
    let pose = ag_pose(ag_visible[inst], bind_pos, nrm, joints, weights, tag);
    var out: AgOut;
    out.clip = zstab_project(pose.world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 8u, 0u);
    out.world = pose.world;
    out.normal = pose.normal;
    out.uv = tex;
// sf:PBR_MAPS+
    // Rigid meshes carry a full float pair or two half pairs in the skinning lanes.
    let u = lanes.x | (lanes.y << 8u) | (lanes.z << 16u) | (lanes.w << 24u);
    let w = pack4x8unorm(weights);
    out.material_uv = vec4f(bitcast<vec2f>(vec2u(u,w)), 0., 0.);
    if ((tag & 0x80000000u) != 0u) {
        out.material_uv = vec4f(unpack2x16float(u), unpack2x16float(w));
    }
// sf:end
    out.local = pose.local;
// sf:CAR_SURFACES+
    out.sf_rest = pos;
// sf:end
// sf:CAR_WHEEL_MASTER+
    out.wheel_lod = ag_visible[inst] >> 28u;
// sf:end
    out.material = tag & 0xffffu;
    out.uv = ag_screen_uv(out.uv, pos, tag & 0xffffu, pose.agent);
    out.agent = pose.agent;
// sf:CAR_GLASS+
    out.glass_pane = (tag >> 24u) & 15u;
// sf:end
    // NPC_REALISM_VERTEX
    // CAR_WEAR_VERTEX
    // (the driver's view) the seated player's own head round the lens is not drawn
    if (ag_own_head(pose.world, pose.agent, joints, weights)) {
        out.world = frame.cam_pos.xyz - vec3f(0., 0.32, 0.);
        out.clip = zstab_project(out.world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 8u, 0u);
    }
    return out;
}

@group(2) @binding(9) var ag_coupe: texture_2d_array<f32>;
// sf:CAR_WHEEL_MASTER+
// (`--car-wheel-master`, CM7 of Docs/CAR-MATERIALS-PLAN.md; eo-render car_wheel_master.rs) The
// tyres' baked maps (type x {tread, sidewall} x {normal, height-occlusion-mask}, from their
// mip 2) and the table of the measured tyres, and the wheels' records (car-wheels.json,
// car-calipers.json; car_records sets these literals from them).
@group(2) @binding(23) var ag_cm7_maps: texture_2d_array<f32>;
@group(2) @binding(24) var ag_cm7_table: texture_2d<f32>;
const AG_CM7_RUBBER_NEW: vec3<f32> = vec3<f32>(0.0376, 0.0379, 0.0386);
const AG_CM7_RUBBER_ROUGH: f32 = 0.7;
const AG_CM7_TYRE_BLOOM: vec3<f32> = vec3<f32>(0.0532, 0.0432, 0.0315);
// (car-wheels.json car/tread/wear-bars, car/tread/<type> new_depth_mm as their records)
// The wear bars rise AG_CM7_TWI_MM above the groove floor on AG_CM7_TWI_COUNT tiles a
// turn; the recorded height is a share AG_CM7_TWI_MM / depth of a type's new tread depth.
const AG_CM7_TWI_MM: f32 = 1.6;
const AG_CM7_TWI_COUNT: f32 = 6.0;
const AG_CM7_TREAD_DEPTH_PASSENGER: f32 = 7.94;
const AG_CM7_TREAD_DEPTH_LIGHT_TRUCK: f32 = 9.52;
const AG_CM7_TREAD_DEPTH_BUS_TRUCK: f32 = 16.67;
// Set in a record-rubber tyre fragment while CM3's age layer runs (see `case 3u` and
// `CAR_WEAR_SURFACE`): its role is held at brake's during that call, which has the tyre's
// dirt and mark weights but no sun-fade bloom, and restored to tyre afterward.
var<private> ag_cm7_bloom_guard: bool = false;
const AG_CM7_ROTOR_TRACK_IN: vec2<f32> = vec2<f32>(0.57, 0.653);
const AG_CM7_ROTOR_TRACK_OUT: f32 = 0.984;
const AG_CM7_ROTOR_IRON: vec3<f32> = vec3<f32>(0.53, 0.513, 0.494);
const AG_CM7_ROTOR_RUST: vec3<f32> = vec3<f32>(0.181, 0.057, 0.017);
const AG_CM7_ROTOR_RUST_ROUGH: f32 = 1.0;
const AG_CM7_ROTOR_PARKED_WET: f32 = 1.0;
const AG_CM7_CALIPER_ZINC: vec3<f32> = vec3<f32>(0.808, 0.844, 0.865);
const AG_CM7_CALIPER_ZINC_ROUGH: f32 = 0.5;
const AG_CM7_CALIPER_BLACK: vec3<f32> = vec3<f32>(0.027, 0.026, 0.026);
const AG_CM7_CALIPER_BLACK_ROUGH: f32 = 0.45;
const AG_CM7_CALIPER_WHITE_RUST: vec3<f32> = vec3<f32>(0.3, 0.3, 0.29);
const AG_CM7_CALIPER_PLATED_SHARE: f32 = 0.5;

// One texel of the tyre table (car_wheel_master.rs `TABLE_WIDTH` 64 a row).
fn ag_cm7_texel(i: u32) -> vec4f {
    return textureLoad(ag_cm7_table, vec2u(i & 63u, i >> 6u), 0);
}

// A wheel-frame vector (the steer undone: `case 3u`'s q) back in the body's frame.
fn ag_cm7_unsteer(v: vec3f, cs: f32, sn: f32) -> vec3f {
    return vec3f(v.x * cs + v.z * sn, v.y, -v.x * sn + v.z * cs);
}

// Whether a caliper floats: every rear one, and the front where the body's brake class has
// no `front_fixed` (car-wheels.json car/brake/*; the table's brake texel).
fn ag_cm7_floating(a: AgAgent, front: bool) -> bool {
    return !(front && ag_cm7_texel(a.model * 5u + 4u).x > 0.5);
}

// A floating caliper's finish (car-calipers.json): plated or black cast iron by the car's own
// lottery, with no enamel and no clear coat; the plate whitens as it corrodes with the car's
// age (ag_car_prepare's per-car input), the casting's grain (`grain`, about -0.3 to 0.2) and
// `relief` from the caliper texture where it is drawn. Returns the far reflection's kind.
fn ag_cm7_caliper(g: ptr<function, AgSurf>, a: AgAgent, dust: f32, grain: f32, relief: f32, dn: f32) -> u32 {
    let hs = vec2f(f32(a.color & 0xfffu), f32(a.model) + f32((a.color >> 12u) & 0xfffu) * 0.37);
    let plated = st_hash(hs + vec2f(5.3, 9.1)) < AG_CM7_CALIPER_PLATED_SHARE;
    let age = select(smoothstep(0.25, 1.0, st_hash(hs + vec2f(7.7, 2.1))), 0., lk_coupe_lacquer);
    let white = select(0., saturate(age * (0.6 + 0.8 * grain)), plated);
    let body = select(AG_CM7_CALIPER_BLACK, mix(AG_CM7_CALIPER_ZINC, AG_CM7_CALIPER_WHITE_RUST, white), plated);
    (*g).s.albedo = mix(body, AG_CAR_BRAKE_DUST, dust);
    (*g).s.ao *= 0.93 - 0.38 * dust;
    (*g).s.metal = select(0., (1. - white) * (1. - dust), plated);
    let bare = select(AG_CM7_CALIPER_BLACK_ROUGH, mix(AG_CM7_CALIPER_ZINC_ROUGH, 1., white), plated);
    (*g).s.rough = ag_car_aa(clamp(bare + 0.5 * relief + 0.3 * dust, 0.2, 1.), dn);
    (*g).s.env = ENV_PAINTED_METAL;
    sky_coat = 0.;
    return select(0u, 2u, plated);
}

// What the maps found at a tyre's pixel: `part` 0 none (drawn as before), 1 the tread's
// face, 2 a sidewall; `walled` the body's tyre is in the table (its sidewall lettering is
// the map's, not `ag_car_glyph`'s). `height` hao R (sidewall 0..1 over its relief range,
// tread 0 groove floor..1 top); `ink` hao B (tread void / sidewall size-code lettering);
// `rib` hao A (sidewall ribs / tread wear-bar footprint gated to the TWI tiles); `bar_lift`
// a wear bar's height as a share of the type's new tread depth.
struct AgCm7Tyre {
    part: u32,
    walled: bool,
    height: f32,
    ink: f32,
    rib: f32,
    bar_lift: f32,
};

// (`--car-wheel-master`) A tyre pixel's maps: which measured tyre of the wheel `wi` it is on
// (the table, by model and level of detail), where on that tyre's tread or sidewall map it
// lies (projected per pixel in the wheel's frame: `q` from the pivot, the steer undone,
// `tw` the angle with the spin undone), its occlusion (levels 0 and 1), the hao masks
// (level 0 for the wear bars) and its normal (level 0, fading out from 15 to 22 m).
// Level 2 and the box: nothing.
fn ag_cm7_tyre(g: ptr<function, AgSurf>, a: AgAgent, lod: u32, q: vec3f, piv: vec3f, wi: u32, tw: f32, dist: f32) -> AgCm7Tyre {
    var t = AgCm7Tyre(0u, false, 1.0, 0.0, 0.0, 0.0);
    let dir = ag_cm7_texel(a.model * 5u + min(lod, 1u) * 2u + (wi >> 1u));
    let pair = select(dir.xy, dir.zw, (wi & 1u) != 0u);
    let count = u32(pair.y);
    t.walled = count > 0u;
    if (count == 0u || lod > 1u) {
        return t;
    }
    let sx = select(-1., 1., piv.x > 0.);
    let ax = q.x * sx * 1000.;
    let rho_m = max(length(q.yz), 1e-4);
    let rho = rho_m * 1000.;
    // the tyre on this hub whose axial span holds the pixel (duals: inboard, then outboard)
    var at = 0u;
    var found = false;
    for (var i = 0u; i < count; i = i + 1u) {
        let b = u32(pair.x) + i * 8u;
        let span = ag_cm7_texel(b + 1u);
        if (!found && ax > span.x - 3. && ax < span.y + 3.) {
            at = b;
            found = true;
        }
    }
    if (!found) {
        return t;
    }
    let head = ag_cm7_texel(at);
    let span = ag_cm7_texel(at + 1u);
    let radii = ag_cm7_texel(at + 2u);
    let front = wi < 2u;
    let cs = select(1., cos(a.steer), front);
    let sn = select(0., sin(a.steer), front);
    // the normal and the position's change across the pixel in the wheel's frame
    let nb = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), (*g).n);
    let nw = vec3f(nb.x * cs - nb.z * sn, nb.y, nb.x * sn + nb.z * cs);
    let qx = vec3f(ag_body_dx.x * cs - ag_body_dx.z * sn, ag_body_dx.y, ag_body_dx.x * sn + ag_body_dx.z * cs);
    let qy = vec3f(ag_body_dy.x * cs - ag_body_dy.z * sn, ag_body_dy.y, ag_body_dy.x * sn + ag_body_dy.z * cs);
    let dtw = vec2f(q.y * qx.z - q.z * qx.y, q.y * qy.z - q.z * qy.y) / (rho_m * rho_m);
    let dax = vec2f(qx.x, qy.x) * sx * 1000.;
    let drho = vec2f(dot(q.yz, qx.yz), dot(q.yz, qy.yz)) / rho_m * 1000.;
    let radial = vec3f(0., q.y, q.z) / rho_m;
    let around = vec3f(0., -q.z, q.y) / rho_m; // the angle's growth
    let mid = 0.5 * (span.z + span.w);
    let side = abs(nw.x) > 0.55;
    let radial_face = abs(dot(nw, radial)) > 0.5;
    var uv = vec2f(0.);
    var gx = vec2f(0.);
    var gy = vec2f(0.);
    var tu = vec3f(0.);
    var tv = vec3f(0.);
    var layer = i32(head.x);
    if (head.y > 0.5 && !side && radial_face && ax >= span.z && ax <= span.w) {
        // the tread: columns across it through the knots (map mm from mesh mm), rows round it
        let k0 = ag_cm7_texel(at + 4u);
        let k1 = ag_cm7_texel(at + 5u);
        let k2 = ag_cm7_texel(at + 6u);
        let kmap = array<f32, 6>(k0.x, k0.y, k0.z, k0.w, k1.x, k1.y);
        let kmesh = array<f32, 6>(k1.z, k1.w, k2.x, k2.y, k2.z, k2.w);
        var um = kmap[0];
        var slope = 1.;
        for (var i = 1u; i < 6u; i = i + 1u) {
            let w = kmesh[i] - kmesh[i - 1u];
            if (ax > kmesh[i - 1u] && w > 1e-3) {
                slope = (kmap[i] - kmap[i - 1u]) / w;
                um = mix(kmap[i - 1u], kmap[i], clamp((ax - kmesh[i - 1u]) / w, 0., 1.));
            }
        }
        let tiles = head.z / 6.2831853;
        uv = vec2f(um / head.w + 0.5, fract(tw * tiles));
        gx = vec2f(dax.x * slope / head.w, dtw.x * tiles);
        gy = vec2f(dax.y * slope / head.w, dtw.y * tiles);
        tu = vec3f(sx, 0., 0.); // +column: outboard
        tv = -around; // image up: the rows' way back
        t.part = 1u;
    } else {
        let outboard = ax >= mid;
        let sh = select(radii.z, radii.w, outboard);
        if (side && rho >= radii.y - 1. && rho <= sh + 1. && sh > radii.y + 1.) {
            // a sidewall: columns round it (clockwise seen from its own side), rows from the shoulder to the bead
            let s = select(1., -1., outboard) / 3.1415927;
            let h = sh - radii.y;
            uv = vec2f(fract(tw * s), clamp((sh - rho) / h, 0., 1.));
            gx = vec2f(dtw.x * s, -drho.x / h);
            gy = vec2f(dtw.y * s, -drho.y / h);
            tu = around * select(1., -1., outboard);
            tv = radial; // image up: toward the shoulder
            layer = layer + 2;
            t.part = 2u;
        }
    }
    if (t.part == 0u) {
        return t;
    }
    // level 1: the occlusion only, from the 4096 map's mip 4 (the bound array's mip 2) down
    let side_px = f32(textureDimensions(ag_cm7_maps).x);
    let widest = max(max(length(gx), length(gy)) * side_px, 1e-6);
    let grow = select(1., max(1., 4. / widest), lod == 1u);
    let hao = textureSampleGrad(ag_cm7_maps, kit_sampler, uv, layer + 1, gx * grow, gy * grow);
    t.height = hao.r;
    if (t.part == 1u) {
        // tread: B is the void mask and A the wear-bar footprint, shown on the TWI count
        // tiles nearest equal spacing a turn (every tread_tiles / count tile); the bars are
        // resolved at level 0 only (level 1 is the occlusion alone)
        let nt = max(round(head.z), AG_CM7_TWI_COUNT);
        let tile_i = floor(fract(tw / 6.2831853) * nt);
        let j = clamp(floor((tile_i + 0.5) * AG_CM7_TWI_COUNT / nt), 0., AG_CM7_TWI_COUNT - 1.);
        let twi = select(0., 1., tile_i == floor((j + 0.5) * nt / AG_CM7_TWI_COUNT));
        let bar = select(0., 1., lod == 0u) * saturate(hao.a) * twi;
        let kind = u32(head.x + 0.5) / 4u;
        var depth = AG_CM7_TREAD_DEPTH_PASSENGER;
        if (kind == 1u) {
            depth = AG_CM7_TREAD_DEPTH_LIGHT_TRUCK;
        } else if (kind >= 2u) {
            depth = AG_CM7_TREAD_DEPTH_BUS_TRUCK;
        }
        t.ink = saturate(hao.b);
        t.rib = bar;
        t.bar_lift = clamp(AG_CM7_TWI_MM / depth, 0., 1.);
        // a bar standing bar_lift of the depth above the groove floor takes that share of
        // the floor's baked occlusion away (the map's G was baked with the bar flat)
        let raised = 1. - (1. - hao.g) * (1. - t.bar_lift);
        (*g).s.ao = (*g).s.ao * mix(hao.g, raised, bar);
    } else {
        t.ink = saturate(hao.b); // sidewall: the size code's letters
        t.rib = saturate(hao.a); // sidewall: the raised ribs
        (*g).s.ao = (*g).s.ao * hao.g;
    }
    let fade = select(1. - smoothstep(15., 22., dist), 0., lod != 0u);
    if (fade > 0.) {
        let m = textureSampleGrad(ag_cm7_maps, kit_sampler, uv, layer, gx, gy).xyz * 2. - 1.;
        // the map's tilt on the mesh's own normal, its frame from the wheel's (steer and body undone)
        let n0 = (*g).n;
        let bu = ag_rotate(a.rot, ag_cm7_unsteer(tu, cs, sn));
        let bv = ag_rotate(a.rot, ag_cm7_unsteer(tv, cs, sn));
        let eu = normalize(bu - n0 * dot(bu, n0));
        let ev = normalize(bv - n0 * dot(bv, n0) - eu * dot(bv, eu));
        let n = normalize(eu * (m.x * fade) + ev * (m.y * fade) + n0 * max(m.z, 0.05));
        (*g).s.n = n;
        (*g).n = n;
    }
    return t;
}
// sf:end

fn ag_unpack_srgb(c: u32) -> vec3<f32> {
    let s = vec3<f32>(f32(c & 255u), f32((c >> 8u) & 255u), f32((c >> 16u) & 255u)) / 255.0;
    return select(pow((s + 0.055) / 1.055, vec3<f32>(2.4)), s / 12.92, s <= vec3<f32>(0.04045));
}

// (`--car-lamps`; SF_CAR_LAMPS compiles it out) The fragment's car is parked
// (`ag_car_parked`): every lamp of it is off (set by `ag_surface`).
var<private> ag_lamps_off: bool;

// Whether the cars' lamps are worked as a driver works them (`--car-lamps`,
// agents.rs `AgParams::misc.z` bit 0).
fn ag_car_lamps_on() -> bool {
    return SF_CAR_LAMPS && SF_CAR_MATERIALS && (ag.misc.z & 1u) != 0u;
}

// Where the lamps stand between their day and night values. (`--car-lamps`)
// A lamp is lit or not: its luminance is the same at dusk as at midnight (the
// camera's exposure makes the difference), so the lamps are at their night
// values whenever the vehicle lamps are on (eo-sky `night::vehicle_lamps`:
// from dusk, and in rain or fog; the sky's `night.w`), at the day's otherwise;
// without it the sun's altitude fades them (night below -6 deg, day above 6).
fn ag_lamp_night() -> f32 {
    if (ag_car_lamps_on()) {
        return select(0.0, 1.0, skyu.night.w > 0.0);
    }
    return ag.lamp_misc.x;
}

// Nobody sits in the car (eo_agents::CAR_EMPTY).
fn ag_car_empty(flags: u32) -> bool {
    return (flags & AG_CAR_EMPTY) == AG_CAR_EMPTY;
}

// The lamp channels (`heroLampState` with `HERO_LAMP`): intensity for the
// agent's state between the day and night values (`--car-lamps`: none on a
// parked car).
// car-lamp-flags
fn ag_lamp_input(a: AgAgent) -> u32 {
    var flags = a.flags;
    // car-beam-site: flags = vehicle_lamp_flags(flags, a.color);
    return flags;
}

// Active player controls supersede scripted traffic's automatic lamps.
fn ag_driven_lamps(a: AgAgent) -> bool {
    var driven = false;
    // car-beam-site: driven = (ag_lamp_input(a) & 0x100000u) != 0u;
    return driven;
}

fn ag_lamp(flags: u32, lamps: u32, local_x: f32) -> f32 {
    // (with nobody in it the hazards alone)
    let mflags = select(lamps, lamps & AG_M_INDICATOR, ag_car_empty(flags));
    if (SF_CAR_LAMPS && ag_lamps_off) {
        return 0.0;
    }
    let night = ag_lamp_night();
    let tail = mix(ag.lamp_tail.x, ag.lamp_tail.y, night);
    let brake = mix(ag.lamp_tail.z, ag.lamp_tail.w, night);
    let head = mix(ag.lamp_head.x, ag.lamp_head.y, night);
    let ind = mix(ag.lamp_head.z, ag.lamp_head.w, night);
    let braking = (flags & AG_FLAG_BRAKING) != 0u;
    var i = 0.0;
    if ((mflags & AG_M_TAIL) != 0u) {
        // No separate brake material on most bodies: the tail lens lights for the brake.
        i = max(tail, select(0.0, brake, braking));
    }
    if ((mflags & AG_M_BRAKE) != 0u && braking) {
        i = max(i, brake);
    }
    if ((mflags & AG_M_MARKER) != 0u) {
        i = max(i, tail);
    }
    if ((mflags & AG_M_HEAD) != 0u) {
        i = max(i, head);
    }
    if ((mflags & AG_M_DRL) != 0u) {
        // (`--car-lamps`) a moving car's running lamps by day at their own
        // luminance (agents.rs `DRL_CD`: a bright strip in sunlight), as before at night
        var drl = max(head, ag.lamp_misc.y);
        if (SF_CAR_LAMPS && ag_car_lamps_on()) {
            drl = mix(AG_CAR_DRL_DAY, drl, night);
        }
        i = max(i, drl);
    }
    if ((mflags & AG_M_INDICATOR) != 0u && (flags & AG_BLINK_ON) != 0u) {
        // +x is the body's left flank.
        let left = local_x > 0.0;
        if ((left && (flags & AG_FLAG_TURN_LEFT) != 0u) || (!left && (flags & AG_FLAG_TURN_RIGHT) != 0u)) {
            i = max(i, ind);
        }
    }
    if ((mflags & AG_M_REVERSE) != 0u) {
        i = max(i, ag.lamp_misc.w);
    }
// sf:CAR_BEAMS+
    // (`--car-lights`, eo-player car_lights) flags 20 driven, 21 low, 22 high, 23 side: the driver says what is lit
    if ((flags & 0x100000u) != 0u) {
        let auto_on = (flags & 0x10000000u) != 0u && night > 0.5; // bit 28: the switch at automatic
        let head_on = (flags & 0x600000u) != 0u || auto_on;
        let side_on = (flags & 0x800000u) != 0u || auto_on;
        var d = 0.0;
        if ((mflags & AG_M_HEAD) != 0u && head_on) { d = ag.lamp_head.y; }
        if ((mflags & AG_M_DRL) != 0u && side_on) { d = max(d, ag.lamp_misc.y); }
        if ((mflags & (AG_M_TAIL | AG_M_MARKER)) != 0u && side_on) { d = max(d, mix(ag.lamp_tail.x, ag.lamp_tail.y, night)); }
        if (braking && (mflags & (AG_M_TAIL | AG_M_BRAKE)) != 0u) { d = max(d, brake); }
        if ((mflags & AG_M_INDICATOR) != 0u && (flags & AG_BLINK_ON) != 0u) {
            if ((local_x > 0.0 && (flags & AG_FLAG_TURN_LEFT) != 0u) || (local_x <= 0.0 && (flags & AG_FLAG_TURN_RIGHT) != 0u)) { d = max(d, ind); }
        }
        if ((mflags & AG_M_REVERSE) != 0u && (flags & AG_FLAG_REVERSE) != 0u) { d = max(d, mix(ag.lamp_tail.z, ag.lamp_tail.w, night)); }
        // bits 24 to 27: a broken lamp is dark (front left, front right, rear left, rear right)
        let side_bit = select(1u, 0u, local_x > 0.0);
        if ((mflags & (AG_M_HEAD | AG_M_DRL)) != 0u && (flags & (1u << (24u + side_bit))) != 0u) { d = 0.0; }
        if ((mflags & (AG_M_TAIL | AG_M_BRAKE | AG_M_REVERSE)) != 0u && (flags & (1u << (26u + side_bit))) != 0u) { d = 0.0; }
        return d;
    }
// sf:end
    return i;
}
// sf:CAR_SIGNALS+

// ---- `--car-signals`: live vehicle signals, emergency strobes & incident FX (SF_CAR_SIGNALS) ----
// Runtime bit 3 of `ag.misc.z` enables `--car-signals`; bit 4 enables incident smoke/debris
// (`--no-injury-fx` clears bit 4). Compiles out completely when `SF_CAR_SIGNALS` is false.

fn ag_car_signals_on() -> bool {
    return SF_CAR_SIGNALS && (ag.misc.z & 8u) != 0u;
}

fn ag_injury_fx_on() -> bool {
    return SF_CAR_SIGNALS && (ag.misc.z & 16u) != 0u;
}

// Locked Rule 1: parked vehicles shut off driving lamps while keeping hazards & emergency strobes.
fn ag_sig_parked(flags: u32, speed: f32, anim: f32) -> bool {
    return ((flags & AG_FLAG_PARKED) != 0u) || (flags == 2u && speed == 0.0 && anim == 0.0);
}

fn ag_sig_stagger(color: u32, model: u32) -> f32 {
    return fract(f32(color & 0xffffu) * 0.000173 + f32(model) * 0.137 + f32((color >> 16u) & 255u) * 0.00391);
}

// Locked Rule 3: staggered ~1.4 Hz turn/hazard flasher when seconds > 0, honoring AG_BLINK_ON at t == 0.
fn ag_sig_blink(flags: u32, color: u32, model: u32) -> f32 {
    if (ag.lamp_misc.z <= 0.01) {
        return select(0.0, 1.0, (flags & AG_BLINK_ON) != 0u);
    }
    let p = fract(ag.lamp_misc.z * 1.4 + ag_sig_stagger(color, model));
    return smoothstep(0.0, 0.06, p) * (1.0 - smoothstep(0.46, 0.54, p));
}

// Double-pulse ~5 Hz alternating emergency roof lightbar strobe (left, right).
fn ag_sig_strobe(flags: u32, color: u32, model: u32) -> vec2<f32> {
    if (ag.lamp_misc.z <= 0.01) {
        let r = f32((flags & AG_FLAG_STROBE_PHASE) != 0u);
        return vec2<f32>(1.0 - r, r);
    }
    let p = fract(ag.lamp_misc.z * 2.5 + ag_sig_stagger(color, model));
    let hp = fract(p * 2.0);
    let dbl = min(step(0.02, hp) * step(hp, 0.30) + step(0.38, hp) * step(hp, 0.66), 1.0);
    return vec2<f32>(step(p, 0.5), step(0.5, p)) * dbl;
}

fn ag_sig_strobe_color(kind: u32, left: bool) -> vec3<f32> {
    let red = vec3<f32>(1.0, 0.025, 0.01);
    let blue = vec3<f32>(0.03, 0.22, 1.0);
    let white = vec3<f32>(0.94, 0.98, 1.05);
    let amber = vec3<f32>(1.0, 0.40, 0.01);
    let rcol = select(select(select(amber, amber, kind == 2u), white, kind == 1u), blue, kind == 0u);
    let lcol = select(red, amber, kind == 2u);
    return select(rcol, lcol, left);
}

// Compact polynomial pattern for incident soot/smoke/scrape/crack decals (no sin/cos under relaxed-math).
fn ag_sig_pat(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

// Live per-vehicle lamp emission obeying all 3 locked traffic rules.
fn ag_sig_lamp_eval(agent_idx: u32, mflags: u32, local_x: f32, base_em: vec3<f32>) -> vec3<f32> {
    let flags = ag_agents[agent_idx].flags;
    let parked = ag_sig_parked(flags, ag_agents[agent_idx].speed, ag_agents[agent_idx].anim);
    let hazards = (flags & (AG_FLAG_TURN_LEFT | AG_FLAG_TURN_RIGHT)) == (AG_FLAG_TURN_LEFT | AG_FLAG_TURN_RIGHT);
    let in_bore = (flags & AG_IN_BORE) != 0u;
    // Locked Rule 2: auto headlamps on explicit bit, dusk/night/rain/fog, or inside tunnel bore.
    let rain_head = sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.15;
    let auto_head = !parked && (((flags & AG_FLAG_HEADLAMPS) != 0u) || (skyu.night.w > 0.0) || in_bore || rain_head);
    let night = select(ag.lamp_misc.x, 1.0, auto_head || skyu.night.w > 0.0);
    let tail_i = mix(ag.lamp_tail.x, ag.lamp_tail.y, night);
    let brake_i = mix(ag.lamp_tail.z, ag.lamp_tail.w, night);
    let head_i = mix(ag.lamp_head.x, ag.lamp_head.y, night);
    let ind_i = mix(ag.lamp_head.z, ag.lamp_head.w, night);
    let braking = !parked && (flags & AG_FLAG_BRAKING) != 0u;
    let reversing = !parked && (flags & AG_FLAG_REVERSE) != 0u;
    let left = local_x > 0.0;
    let ind_on = hazards || (!parked && ((left && (flags & AG_FLAG_TURN_LEFT) != 0u) || (!left && (flags & AG_FLAG_TURN_RIGHT) != 0u)));

    var out = vec3<f32>(0.0);
    let red_i = max(
        select(0.0, max(select(0.0, tail_i, auto_head), select(0.0, brake_i, braking)), (mflags & AG_M_TAIL) != 0u && !parked),
        select(0.0, brake_i * 1.15, (mflags & AG_M_BRAKE) != 0u && braking),
    );
    out = max(out, AG_CAR_LED_RED * red_i);
    // (a marker is lit with the headlamps or tail lamps, in its own amber)
    out = max(out, base_em * select(0.0, tail_i, (mflags & AG_M_MARKER) != 0u && auto_head));
    let white_i = max(
        select(0.0, head_i, (mflags & AG_M_HEAD) != 0u && auto_head),
        max(
            select(0.0, select(max(ag.lamp_head.x, ag.lamp_misc.y), head_i, auto_head), (mflags & AG_M_DRL) != 0u && !parked),
            select(0.0, mix(ag.lamp_head.x * 0.48, ag.lamp_head.y * 0.42, night), (mflags & AG_M_REVERSE) != 0u && reversing),
        ),
    );
    out = max(out, vec3<f32>(0.93, 0.97, 1.10) * white_i);
    if ((mflags & AG_M_INDICATOR) != 0u && ind_on) {
        out = max(out, AG_CAR_LED_AMBER * (ind_i * 1.25 * ag_sig_blink(flags, ag_agents[agent_idx].color, ag_agents[agent_idx].model)));
    }
    let typed = (mflags & (AG_M_MARKER | AG_M_TAIL | AG_M_BRAKE | AG_M_INDICATOR | AG_M_HEAD | AG_M_DRL | AG_M_REVERSE)) != 0u;
    return select(select(vec3<f32>(0.0), base_em, !parked), out, typed);
}

// Live lamp cover fill for `--car-materials` tinted/clear covers when `--car-signals` is active.
fn ag_sig_lens(tinted: bool, red: bool, local: vec3<f32>, center: vec3<f32>, agent_idx: u32) -> vec3<f32> {
    let flags = ag_agents[agent_idx].flags;
    let parked = ag_sig_parked(flags, ag_agents[agent_idx].speed, ag_agents[agent_idx].anim);
    let hazards = (flags & (AG_FLAG_TURN_LEFT | AG_FLAG_TURN_RIGHT)) == (AG_FLAG_TURN_LEFT | AG_FLAG_TURN_RIGHT);
    let in_bore = (flags & AG_IN_BORE) != 0u;
    let rain_head = sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.15;
    let auto_head = !parked && (((flags & AG_FLAG_HEADLAMPS) != 0u) || (skyu.night.w > 0.0) || in_bore || rain_head);
    let night = select(ag.lamp_misc.x, 1.0, auto_head || skyu.night.w > 0.0);
    if (tinted) {
        if (local.y < AG_CAR_LAMP_LOWEST * center.y) {
            return vec3<f32>(0.0);
        }
        let hold = min(1.0, AG_CAR_LAMP_WHITE / max(ag.lamp_tail.w * look.key.w, 1e-4));
        if (red) {
            let braking = !parked && (flags & AG_FLAG_BRAKING) != 0u;
            let i = max(select(0.0, mix(ag.lamp_tail.x, ag.lamp_tail.y, night), auto_head), select(0.0, mix(ag.lamp_tail.z, ag.lamp_tail.w, night), braking));
            return AG_CAR_LED_RED * (i * hold * AG_CAR_LENS_FILL);
        }
        let left = local.x > 0.0;
        let ind_on = hazards || (!parked && ((left && (flags & AG_FLAG_TURN_LEFT) != 0u) || (!left && (flags & AG_FLAG_TURN_RIGHT) != 0u)));
        let ind_i = select(0.0, mix(ag.lamp_head.z, ag.lamp_head.w, night) * ag_sig_blink(flags, ag_agents[agent_idx].color, ag_agents[agent_idx].model), ind_on);
        return AG_CAR_LED_AMBER * (ind_i * hold * AG_CAR_LENS_FILL);
    }
    let front = local.z > center.z;
    let head_i = select(0.0, mix(ag.lamp_head.x, ag.lamp_head.y, night), front && auto_head);
    let rev_i = select(0.0, mix(ag.lamp_head.x * 0.48, ag.lamp_head.y * 0.42, night), !front && !parked && (flags & AG_FLAG_REVERSE) != 0u);
    return vec3<f32>(0.93, 0.97, 1.10) * (max(head_i, rev_i) * AG_CAR_LENS_FILL_CLEAR);
}

// CHMSL third brake strip and emergency roof lightbar strobes + roof spill (pure additive emissive).
fn ag_sig_emissive(world_n: vec3<f32>, local: vec3<f32>, agent_idx: u32) -> vec3<f32> {
    let flags = ag_agents[agent_idx].flags;
    if ((flags & (AG_FLAG_BRAKING | AG_FLAG_EMERGENCY_STROBE)) == 0u) {
        return vec3<f32>(0.0);
    }
    let parked = ag_sig_parked(flags, ag_agents[agent_idx].speed, ag_agents[agent_idx].anim);
    let rot = ag_agents[agent_idx].rot;
    let nb = ag_rotate(vec4<f32>(-rot.xyz, rot.w), world_n);
    let night_w = max(1.0 - smoothstep(-0.04, 0.08, look.sun.y), clamp(skyu.night.w, 0.0, 1.0));
    let mid = ag_agents[agent_idx].model;
    let center = ag_models[mid].center;
    let rad = max(ag_models[mid].radius, 1.2);
    var add = vec3<f32>(0.0);

// sf:CAR_SIGNALS&!CAR_LAMP_MASTER+
    // 1. CHMSL (Center High-Mounted Stop Lamp): horizontal LED crimson bar on upper rear center.
    if (!parked && (flags & AG_FLAG_BRAKING) != 0u && local.z < center.z - rad * 0.28 && nb.z < -0.18) {
        let strip = (1.0 - smoothstep(0.11, 0.15, abs(local.x)))
            * (1.0 - smoothstep(0.016, 0.032, abs(local.y - (center.y + rad * 0.16))));
        let brake_i = mix(ag.lamp_tail.z, ag.lamp_tail.w, night_w);
        let hold = min(1.0, 6.5 / max(brake_i * look.key.w, 1e-4));
        add = add + AG_CAR_LED_RED * (brake_i * hold * 1.15 * strip);
    }

    // 2. Emergency roof lightbar strobes + colored upper-body spill wash (active even when parked).
    if ((flags & AG_FLAG_EMERGENCY_STROBE) != 0u) {
// sf:CAR_SIGNALS&CAR_LAMP_MASTER+
    // (`--car-lamp-master`: the high-mounted stop lamp is a lens of the body's, `ag_lm_emit`, and
    // so are the warning lamps, `ag_lm_warn`; a body with no such lens keeps the painted bar)
    if ((flags & AG_FLAG_EMERGENCY_STROBE) != 0u && all(ag_lm_area(mid, 2u) <= vec4<f32>(0.0))) {
// sf:CAR_SIGNALS+
        let pulse = ag_sig_strobe(flags, ag_agents[agent_idx].color, mid);
        let skind = (flags >> AG_FLAG_STROBE_KIND_SHIFT) & 3u;
        let col_l = ag_sig_strobe_color(skind, true);
        let col_r = ag_sig_strobe_color(skind, false);
        let roof_y = center.y + rad * 0.24;
        let bar = smoothstep(roof_y - 0.12, roof_y + 0.06, local.y)
            * (1.0 - smoothstep(0.10, 0.26, abs(local.z - center.z + 0.05)))
            * (1.0 - smoothstep(0.46, 0.58, abs(local.x)));
        let hdr_gain = mix(2.2, 5.8, max(night_w, skyu.wet.x * 0.6)) / max(look.key.w, 0.12);
        let is_left = local.x > 0.0;
        let emit_bar = select(col_r, col_l, is_left) * (select(pulse.y, pulse.x, is_left) * bar * smoothstep(0.04, 0.10, abs(local.x)) * hdr_gain);
        let d_bar = length(vec3<f32>(local.x * 0.7, (local.y - roof_y - 0.15) * 1.1, (local.z - center.z) * 0.65));
        let wash_w = (1.0 - smoothstep(0.15, 2.2, d_bar)) * smoothstep(-0.15, 0.45, nb.y) * (0.35 + 0.65 * night_w);
        let side_l = smoothstep(-0.4, 0.5, local.x);
        let spill_c = col_l * (pulse.x * side_l) + col_r * (pulse.y * (1.0 - side_l));
        // (`--true-sources`) no wash painted on the body round the bar
        add = add + emit_bar + spill_c * (select(wash_w, 0.0, TRUE_SOURCES) * 0.14 * hdr_gain);
    }
    return add * (1.0 - look.sources.x);
}

// sf:CAR_SIGNALS&CAR_LAMP_MASTER+
// (`--car-lamp-master`) A warning lamp's lens (`mflags`' role) toward the eye `v` (world): the lit
// side's Class C intensity there (car/lamp/warning) over the side's lenses seen from there.
fn ag_lm_warn(agent_idx: u32, mflags: u32, local: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let a = ag_agents[agent_idx];
    if ((a.flags & AG_FLAG_EMERGENCY_STROBE) == 0u || ((mflags >> AG_ROLE_SHIFT) & 15u) != AG_ROLE_EMERGENCY) {
        return vec3<f32>(0.0);
    }
    let right = local.x <= 0.0;
    if (right != ag_lm_warning_right(ag.lamp_misc.z, ag_sig_stagger(a.color, a.model), (a.flags & AG_FLAG_STROBE_PHASE) != 0u)) {
        return vec3<f32>(0.0);
    }
    let e = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), v);
    let areas = ag_lm_area(a.model, 2u) * (a.scale * a.scale);
    let side = select(areas.xz, areas.yw, right);
    let area = max(select(side.y, side.x, e.z >= 0.0), 1e-3);
    let along = abs(e.z);
    let lamp = ag_lm_warning((a.flags >> AG_FLAG_STROBE_KIND_SHIFT) & 3u, right);
    let cd = lamp.w * ag_lm_cd(6u, degrees(atan2(e.x, max(along, 1e-4))), degrees(asin(clamp(e.y, -1.0, 1.0))));
    return lamp.rgb * (cd * ag_lm_units() / (max(along, 0.2) * area)) * (1.0 - look.sources.x);
}
// sf:CAR_SIGNALS+

// Optional incident smoke/steam & debris decals (strictly gated by `--no-injury-fx`).
fn ag_sig_incident(albedo: vec3<f32>, rough: f32, world_n: vec3<f32>, local: vec3<f32>, agent_idx: u32, is_window: bool) -> vec4<f32> {
    let flags = ag_agents[agent_idx].flags;
    if (!ag_injury_fx_on() || (flags & (AG_FLAG_INCIDENT_SMOKE | AG_FLAG_INCIDENT_DEBRIS)) == 0u) {
        return vec4<f32>(albedo, rough);
    }
    let rot = ag_agents[agent_idx].rot;
    let nb = ag_rotate(vec4<f32>(-rot.xyz, rot.w), world_n);
    let mid = ag_agents[agent_idx].model;
    let center = ag_models[mid].center;
    let rad = max(ag_models[mid].radius, 1.2);
    var alb = albedo;
    var rgh = rough;
    if ((flags & AG_FLAG_INCIDENT_SMOKE) != 0u) {
        let hood_m = smoothstep(center.z + rad * 0.12, center.z + rad * 0.50, local.z) * smoothstep(0.10, 0.65, nb.y);
        let soot = smoothstep(0.35, 0.78, ag_sig_pat(local.xz * 7.6 + 4.1)) * hood_m;
        let wisp = smoothstep(0.45, 0.85, ag_sig_pat(vec2<f32>(local.x * 10.4, local.z * 6.8 - ag.lamp_misc.z * 3.6))) * hood_m;
        alb = mix(mix(alb, vec3<f32>(0.025, 0.025, 0.026), soot * 0.65), vec3<f32>(0.62, 0.64, 0.66), wisp * 0.40);
        rgh = max(rgh, max(soot * 0.90, wisp * 0.92));
    }
    if ((flags & AG_FLAG_INCIDENT_DEBRIS) != 0u) {
        let end_m = smoothstep(rad * 0.55, rad * 0.85, abs(local.z - center.z)) * (1.0 - smoothstep(center.y - 0.15, center.y + 0.25, local.y));
        if (!is_window) {
            let scrape = smoothstep(0.45, 0.76, ag_sig_pat(vec2<f32>(local.x * 13.0, local.y * 32.0 + 3.1))) * end_m;
            alb = mix(alb, vec3<f32>(0.22, 0.22, 0.23), scrape * 0.75);
            rgh = mix(rgh, 0.86, scrape * 0.80);
        }
        if (is_window && local.z > center.z - 0.1) {
            let cp = vec2<f32>(local.x - 0.22, local.y - (center.y + 0.22));
            let crack = smoothstep(0.58, 0.86, ag_sig_pat(cp * 44.0 + 3.7)) * (1.0 - smoothstep(0.18, 0.52, length(cp)));
            alb = mix(alb, vec3<f32>(0.72, 0.75, 0.78), crack * 0.65);
            rgh = mix(rgh, 0.65, crack * 0.75);
        }
    }
    return vec4<f32>(alb, rgh);
}
// sf:end

// Weathering (`--grime`, weathering.rs; reached only with the level on): a
// car's paint dusty on the lower body up to about the wheels' tops, grimy
// round the wheel arches, older cars' paint dull; each car its own (some
// clean, most a little dirty, a few filthy), keyed on its colour and model.
fn ag_weather(s: ptr<function, Surface>, local: vec3<f32>, a: AgAgent, fw: f32) {
    let m = ag_models[a.model];
    if (m.model_class == AG_PERSON || m.wheel_radius <= 0.05) {
        return;
    }
    let hs = vec2<f32>(f32(a.color & 0xfffu), f32(a.model) + f32((a.color >> 12u) & 0xfffu) * 0.37);
    let h = st_hash(hs + vec2<f32>(3.3, 1.7));
    let dirt = select(select(WX_CAR_SOME, WX_CAR_FILTHY, h > 1.0 - WX_CAR_FILTHY_SHARE), WX_CAR_CLEAN, h < WX_CAR_CLEAN_SHARE);
    let r = m.wheel_radius;
    let y = local.y - (m.wheel[0].y - r);
    let ragged = mix(0.5, st_noise(local.xz / 0.22 + local.y * 3.0 + h * 9.0), wx_keep(0.22, fw));
    let dust = (1.0 - smoothstep(r * 1.2, r * 2.5, y + (ragged - 0.5) * r * 0.9)) * dirt;
    let arch = 1.0 - smoothstep(r * 1.04, r * 1.8, min(length(local.yz - m.wheel[0].yz), length(local.yz - m.wheel[2].yz)) + (ragged - 0.5) * r * 0.5);
    let grime = arch * (0.35 + 0.65 * dirt);
    (*s).albedo = mix((*s).albedo, WX_CAR_DUST, clamp(dust * WX_CAR_DUST_COVER, 0.0, 1.0));
    (*s).albedo = mix((*s).albedo, WX_CAR_GRIME, clamp(grime * WX_CAR_GRIME_COVER, 0.0, 1.0));
    let old = smoothstep(0.45, 1.0, st_hash(hs + vec2<f32>(7.7, 2.1))) * select(0.0, 1.0, (*s).metal < 0.5 || (*s).rough > 0.2);
    (*s).rough = clamp(mix((*s).rough, 0.85, max(dust, grime) * 0.8) + WX_CAR_DULL * old, 0.03, 1.0);
}

// ---- another player's ground contact (eo-agents `rig::contact_instances`,
// material flag M_CONTACT; the glass pass only). The instance is a quad on
// the ground around one box of the body (a shoe, half a shin or thigh, a
// crouch's seat): `anim` half width, `steer` half length, `speed` top,
// `clip_phase` bottom (metres over the ground), `color` the weight (low
// byte) and the sun bit (bit 8). The patch darkens the ground under it
// (blended black: the ground times 1 - alpha) by the share of its light the
// box takes away: the sky the box hides (its exact view factor, mirrored by
// `rig::box_view_factor`) of the indirect and rim light, and for a low box
// the sun it blocks (a ray to the sun against the box), out of all the
// light this renderer puts there (the key with its cascades, clouds and
// screen-space contact ray, the rim, the sky and ambient with the
// screen-space occlusion). Physical in sun and in shade alike: a sole's
// edge loses the sun only on its shadow side.
const AG_M_CONTACT: u32 = 16777216u;
const AG_INV_2PI: f32 = 0.15915494;

// Howell's catalogue: a plane element to a rectangle in a plane at 90 degrees
// to it, h high and b wide, its bottom corner at the foot of the element's
// perpendicular, c away.
fn ag_vf_wall(c: f32, h: f32, b: f32) -> f32 {
    if (h <= 0.0 || b <= 0.0) {
        return 0.0;
    }
    let x = h / b;
    let y = max(c, 1e-4) / b;
    let s = sqrt(x * x + y * y);
    return AG_INV_2PI * (atan(1.0 / y) - y / s * atan(1.0 / s));
}

// Howell's catalogue: a plane element to a parallel rectangle a by b, c over
// it, the element's normal through one corner.
fn ag_vf_ceiling(c: f32, a: f32, b: f32) -> f32 {
    if (a <= 0.0 || b <= 0.0) {
        return 0.0;
    }
    let x = a / max(c, 1e-4);
    let y = b / max(c, 1e-4);
    let sx = sqrt(1.0 + x * x);
    let sy = sqrt(1.0 + y * y);
    return AG_INV_2PI * (x / sx * atan(y / sx) + y / sy * atan(x / sy));
}

// A wall face from h0 to h1, its lateral edge `e` from the foot (signed).
fn ag_vf_wall_band(c: f32, h0: f32, h1: f32, e: f32) -> f32 {
    let u = abs(e);
    var f = ag_vf_wall(c, h1, u);
    if (h0 > 0.002) {
        f = f - ag_vf_wall(c, h0, u);
    }
    return select(-f, f, e >= 0.0);
}

fn ag_vf_side(c: f32, t: f32, half_w: f32, h0: f32, h1: f32) -> f32 {
    return ag_vf_wall_band(c, h0, h1, half_w - t) - ag_vf_wall_band(c, h0, h1, -half_w - t);
}

fn ag_vf_corner(c: f32, u: f32, v: f32) -> f32 {
    return sign(u) * sign(v) * ag_vf_ceiling(c, abs(u), abs(v));
}

fn ag_box_view_factor(px: f32, pz: f32, hx: f32, hz: f32, h0: f32, h1: f32) -> f32 {
    if (abs(px) <= hx && abs(pz) <= hz && h0 < 0.002) {
        // Under the sole: all of it, but a shoe is round at the toe and heel,
        // so the box's corners (outside a rounded footprint, corner radius
        // 0.9 of the half width) keep the value at its faces (about 0.45).
        let r = 0.9 * min(hx, hz);
        let e = vec2<f32>(abs(px) - hx + r, abs(pz) - hz + r);
        let sd = length(max(e, vec2<f32>(0.0))) + min(max(e.x, e.y), 0.0) - r;
        return mix(0.45, 1.0, 1.0 - smoothstep(-0.01, 0.0, sd));
    }
    var f = 0.0;
    if (h0 > 0.002) {
        f = f + ag_vf_corner(h0, hx - px, hz - pz) - ag_vf_corner(h0, -hx - px, hz - pz) - ag_vf_corner(h0, hx - px, -hz - pz) + ag_vf_corner(h0, -hx - px, -hz - pz);
    }
    if (px > hx) {
        f = f + ag_vf_side(px - hx, pz, hz, h0, h1);
    }
    if (px < -hx) {
        f = f + ag_vf_side(-hx - px, pz, hz, h0, h1);
    }
    if (pz > hz) {
        f = f + ag_vf_side(pz - hz, px, hx, h0, h1);
    }
    if (pz < -hz) {
        f = f + ag_vf_side(-hz - pz, px, hx, h0, h1);
    }
    return clamp(f, 0.0, 1.0);
}

// Whether the ray from p along d meets the box lo..hi (slabs).
fn ag_ray_box(p: vec3<f32>, d: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let dd = select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    let inv = 1.0 / dd;
    let t0 = (lo - p) * inv;
    let t1 = (hi - p) * inv;
    let tn = min(t0, t1);
    let tf = max(t0, t1);
    let near = max(max(tn.x, tn.y), tn.z);
    let far = min(min(tf.x, tf.y), tf.z);
    return far >= max(near, 0.0);
}

/// (`--station-rider-light`, natural_sky.rs) A person below ground whose light is dim is
/// raised by `extra.x` times: what already stands as bright as a lit floor (about 0.1 of the
/// renderer's units) is left as it is.
fn ag_station_person(c: vec3<f32>, y: f32) -> vec3<f32> {
    let gain = skyu.extra.x;
    // (`--true-sources`) a lift of the dim is a glow
    if (gain <= 1.0 || y > -2.5 || TRUE_SOURCES) {
        return c;
    }
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return c * mix(gain, 1.0, smoothstep(0.02, 0.1, lum));
}

// (`--true-sources`) The rail and its riders are lit as everything else is: the
// station's tubes, the car's lamps, headlamps, what reaches in and its bounce
// (`look_light`), and between stations the bore's lamps (`sx_bore_light_at`).
// Their own authored light is not used; with the lamps off they are black.
fn ag_iv_active() -> bool {
// sf:INTERIOR_VOLUMES_AGENTS+
    return SF_INTERIOR_VOLUMES && iv_enabled();
// sf:end
// sf:INTERIOR_VOLUMES_AGENTS-
    return false;
// sf:end
}

fn ag_contact(in: AgOut, a: AgAgent) -> vec4<f32> {
    let inv = vec4<f32>(-a.rot.xyz, a.rot.w);
    let q = ag_rotate(inv, in.world - a.pos);
    let reach = max(a.scale, 1e-3);
    let window = 1.0 - smoothstep(0.75, 1.0, max(abs(q.x), abs(q.z)) / reach);
    let hx = a.anim;
    let hz = a.steer;
    let h1 = a.speed;
    let h0 = a.clip_phase;
    let f = ag_box_view_factor(q.x, q.z, hx, hz, h0, h1);
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let l = look.key_dir.xyz;
    var iv_sun_keep = 1.0;
    var iv_sky_seal = 0.0;
    var iv_weight = 0.0;
    var iv_amb_floor = vec4<f32>(0.0);
// sf:INTERIOR_VOLUMES_AGENTS+
    if (iv_enabled()) {
        let iv_c = iv_eval(in.world);
        iv_sun_keep = 1.0 - iv_c.seal_sun;
        iv_sky_seal = iv_c.seal_sky;
        iv_weight = iv_c.weight;
        iv_amb_floor = iv_c.ambient_floor;
    }
// sf:end
    var e_key = 0.0;
    var blocked = 0.0;
    if (l.y > 0.0 && iv_sun_keep > 0.001) {
        e_key = dot(look.key.xyz, lum) * l.y * lk_shadow(in.world, up) * sky_cloud_transmittance(in.world) * sky_contact_shadow(in.world, up) * iv_sun_keep;
        if (((a.color >> 8u) & 1u) != 0u && ag_ray_box(vec3<f32>(q.x, 0.0, q.z), ag_rotate(inv, l), vec3<f32>(-hx, h0, -hz), vec3<f32>(hx, h1, hz))) {
            // Only the first few centimetres past the footprint: beyond them
            // the cascades and the screen-space ray draw the shadow (taking
            // it again there would cut a box's shape into theirs).
            let o = max(abs(q.xz) - vec2<f32>(hx, hz), vec2<f32>(0.0));
            blocked = 1.0 - smoothstep(0.01, 0.05, length(o));
        }
    }
    let e_rim = dot(look.rim.xyz, lum) * max(look.rim_dir.y, 0.0) * (1.0 - max(1.0 - iv_sun_keep, iv_sky_seal));
    let env_i = look.ambient.w * look.env_class.w;
    var e_amb = dot(look.hemi_sky.xyz + look.ambient.xyz + lk_sh(up) * env_i, lum);
    if (iv_sky_seal > 0.001) {
        let iv_base = select(max(e_amb * 0.18, 0.030 / max(look.key.w, 0.25)), iv_amb_floor.w, iv_amb_floor.w > 0.0);
        let iv_lum = max(dot(iv_amb_floor.rgb * 1.08, lum) * iv_base, 1e-4);
        e_amb = mix(e_amb, iv_lum, iv_sky_seal);
    }
    let e_ind = e_amb * ao_multi_bounce(ao_fetch(in.world).a);
    let total = e_key + e_rim + e_ind;
    let share = (f * (e_rim + e_ind) + blocked * e_key) / max(total, 1e-6);
    let weight = f32(a.color & 255u) / 255.0;
    var fog_keep = 1.0;
// sf:INTERIOR_VOLUMES_AGENTS+
    if (iv_enabled()) {
        let vd = dot(in.world - look.cam_pos.xyz, look.cam_fwd.xyz);
        let fog = lk_smooth(look.fog.x, look.fog.y, vd) * (1.0 - iv_weight);
        fog_keep = 1.0 - fog;
    }
// sf:end
    return vec4<f32>(0.0, 0.0, 0.0, clamp(share * weight * window * fog_keep, 0.0, 0.98));
}

// A fragment's surface, its material (the lamps' glow set), the view and the
// shading normal (`ag_shade`, `ag_shade_bore`).
struct AgSurf {
    s: Surface,
    m: Material,
    v: vec3<f32>,
    n: vec3<f32>,
    ng: vec3<f32>,
};

// `bore`: whether the pipeline draws the agents in a tunnel's bore (eo_agents
// AGENT_IN_BORE, `--tunnels`) or every other: the fragments of the others are
// discarded (each agent is drawn by one of the two).
// The profile occupies the last 64 material rows per customized vehicle.
// Preserve the original lamp, rig, atlas, map and blend flags when substituting
// an instance. Ordinary traffic never indexes the player profile table.
// Whether this fragment is a hole. Marked where it is found and discarded as the last act
// (`ag_shade`, `ag_shade_bore`): several `discard`s in the middle of a shader this long leave
// black with no alpha in the hole on Apple's GPU, not what is behind it (tests/agent_solid.rs).
var<private> ag_hole: bool;
var<private> ag_treatment: u32;
var<private> ag_paint_finish: u32;
var<private> ag_controls: Material;
var<private> ag_selected: Material;
var<private> ag_rim_weight: f32;
var<private> ag_body_dx: vec3f;
var<private> ag_body_dy: vec3f;

fn ag_vehicle_instance(src: Material, a: AgAgent) -> Material {
    var m = src;
    let code = a.clip >> 24u;
    ag_paint_finish = max(1u,code);
    ag_controls.params = vec4f(1.,1.,0.65,0.12);
    ag_controls.thin_absorption = 0.38;
    ag_controls.rough_flatten = 1.;
    let slot = (u32(abs(m.rough_flatten)) >> 11u) & 63u;
    if (code >= 8u && slot > 0u && slot < 64u) {
        let start = arrayLength(&materials) - (code-7u)*64u;
        let controls = materials[start];
        if (controls.flags > 0u && controls.flags <= 4u) {
            ag_controls = controls;
            ag_paint_finish = controls.flags;
            let alt = materials[start+slot];
            if (alt.params.w < 0.) {
                m.params = vec4f(alt.params.xy, m.params.z, alt.params.w);
                m.rough_flatten = alt.rough_flatten;
                if (alt.params.w == -7. || alt.params.w == -10.) {
                    // Emission strength remains relative to the signal source.
                    let peak = max(m.emissive.r,max(m.emissive.g,m.emissive.b));
                    m.emissive = vec4f(alt.emissive.rgb * max(peak,0.01), m.emissive.w);
                } else if (m.layer == -2) {
                    m.base = vec4f(alt.emissive.rgb, m.base.a);
                } else {
                    m.base = vec4f(alt.base.rgb, m.base.a);
                    if (alt.params.w == -2. || alt.params.w == -3.) {
                        m.base.a = alt.base.a;
                        m.thin_absorption = alt.thin_absorption;
                    }
                }
            }
        }
    }
    let packed_finish = u32(abs(m.rough_flatten));
    ag_treatment = (packed_finish >> 7u) & 15u;
// sf:CAR_SURFACES+
    ag_sf_layer = packed_finish >> 17u;
// sf:end
    m.rough_flatten = sign(m.rough_flatten) * f32(packed_finish & 127u) * 0.01;
    return m;
}

// (`--true-sources`) Below ground, a face shows what its lamp sends, in the station's
// units (lux's, as its lamps in lux):
// - a saloon diffuser: 12 lamps x 1800 lm over its 6.65 m2, L = flux / (pi area);
// - a headlamp: 20,000 cd dipped to 0.3 in a station over 0.1 m2 of lens;
// - a destination sign or screen: its lit pixels at 300 cd/m2 (authored about 1.9 units).
const AG_UNITS_PER_CD: f32 = 6.2e-5; // 1 / lux_per_unit: the lamps' own (room_base `units_per_nit`)
const AG_SALOON_NITS: f32 = 1030.0;
const AG_HEADLAMP_NITS: f32 = 60000.0;
const AG_SIGN_NITS: f32 = 300.0;

fn ag_rail_face(src: Material, m: Material) -> vec3<f32> {
    let e = src.emissive.rgb;
    let lum = dot(e, vec3<f32>(0.2126, 0.7152, 0.0722));
    let white = e.b > 0.65 * e.r && lum > 0.0;
    if (src.params.w == 0.0 && white && !ag_fam_glass(src.flags)) {
        return e / lum * (AG_SALOON_NITS * AG_UNITS_PER_CD);
    }
    // (the red of a tail lamp stays as the finish set it)
    if (src.params.w == 6.0 && white && m.emissive.b > 0.5 * m.emissive.r) {
        // (dark at the trailing end, as the finish left it)
        return select(vec3<f32>(0.0), e / lum * (AG_HEADLAMP_NITS * AG_UNITS_PER_CD), any(m.emissive.rgb > vec3<f32>(0.0)));
    }
    if (src.params.w == 13.0) {
        return m.emissive.rgb * (AG_SIGN_NITS * AG_UNITS_PER_CD / 1.9);
    }
    return m.emissive.rgb;
}

// The world's change along `d`, a change of `in.local` across the pixel: the vertex's own turn
// (agents_common.wgsl `ag_pose`). Not from `in.world`: it holds half a millimetre 6 km from the
// map's origin, a pixel's width from the driver's seat, so each pixel's face normal came out at
// random and its sun shadow with it (black specks on sunlit trim and on panels seen close).
fn ag_step(d: vec3f, a: AgAgent) -> vec3f {
    return ag_rotate(a.rot, d * select(1., a.scale, ag_models[a.model].model_class == AG_VEHICLE));
}

fn ag_surface(in: AgOut, bore: bool) -> AgSurf {
    var m = materials[in.material];
    var a = ag_agents[in.agent];
    if (ag_pipe_cars() && ag_models[a.model].model_class == AG_VEHICLE) {
        a.flags = ag_lamp_input(a);
    }
    if (ag_pipe_cars() && m.params.w < 0. && ag_models[a.model].model_class == AG_VEHICLE) {
        m = ag_vehicle_instance(m,a);
    }
    ag_selected = m;
// sf:PBR_MATERIALS+
    if (m.emissive.w < 0.) {
        pbr_record = u32(-m.emissive.w);
        pbr_grain = ag_rotate(a.rot, vec3f(0,0,1));
        m.emissive.w = 0.;
    }
// sf:end
    let rail_dx = dpdx(in.local);
    let rail_dy = dpdy(in.local);
    let dpx = ag_step(rail_dx, a);
    let dpy = ag_step(rail_dy, a);
    // Derivatives first, in uniform control flow.
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
// sf:PBR_MAPS+
    let mdx = dpdx(in.material_uv);
    let mdy = dpdy(in.material_uv);
    pbr_coordinates(in.material_uv.xy, mdx.xy, mdy.xy, dpx, dpy);
    pbr_second_uv(in.material_uv.zw, mdx.zw, mdy.zw);
// sf:PBR_MAPS&MATERIAL_PARALLAX+
    if (pbr_record != 0u) {
        pom_gltf(pbr_record, frame.cam_pos.xyz - in.world, look.key_dir.xyz);
    }
// sf:PBR_SPECULAR_AA+
    pbr_normal_variance = pbr_variance(dpdx(in.normal), dpdy(in.normal));
// sf:end
    ag_body_dx = rail_dx;
    ag_body_dy = rail_dy;
// sf:CAR_SURFACES+
    // (`--car-surfaces`) the change across the pixel on the part as built, and in the world
    ag_rest_dx = dpdx(in.sf_rest);
    ag_rest_dy = dpdy(in.sf_rest);
    ag_world_dx = dpx;
    ag_world_dy = dpy;
// sf:end
    // (SF_TUNNELS false: no bore, no agent in one, and the test compiled out; look.rs `ShaderFeatures`)
    if (SF_TUNNELS && ((a.flags & AG_IN_BORE) != 0u) != bore) {
        ag_hole = true;
    }
    // (`--npc-fade`; compiled out unless enabled) Smooth screen-space IGN dither fade from
    // `a.color`'s high byte (skip ground-contact patches whose `color` carries weight/sun bits).
    if (SF_NPC_FADE && (m.flags & AG_M_CONTACT) == 0u) {
        let fade_u = ag_fade_byte(a);
        if (fade_u < 255u) {
            let fade = f32(fade_u) / 255.0;
            let ign = fract(52.9829189 * fract(dot(floor(in.clip.xy), vec2<f32>(0.06711056, 0.00583715))));
            if (fade <= ign) {
                ag_hole = true;
            }
        }
    }
    let v = normalize(frame.cam_pos.xyz - in.world);
    let dn = cross(dpx, dpy);
    var n = normalize(in.normal);
    if (dot(in.normal, in.normal) < 1e-8) {
        n = normalize(dn);
    }
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    var ng = n;
    if (dot(dn, dn) > 1e-12) {
        ng = normalize(dn);
        if (dot(ng, v) < 0.0) {
            ng = -ng;
        }
    }
    var s: Surface;
    s.albedo = m.base.rgb;
    s.rough = m.params.x;
    s.metal = m.params.y;
    s.ao = 1.0;
    s.n = n;
    s.alpha = m.base.a;
    if ((m.flags & AG_M_PAINT) != 0u) {
        s.albedo = ag_unpack_srgb(a.color);
    }
    let coupe = ag_pipe_cars() && m.layer == -2;
    if (coupe || (ag_pipe_people() && (m.flags & AG_M_ATLAS) != 0u)) {
        var alb: vec4f;
        var orm: vec4f;
        var nxy: vec2f;
        let normal_gain = m.params.z;
        var uv_pbr = in.uv;
// sf:MATERIAL_PARALLAX+
        if (coupe && (m.flags & (0x80000000u | F_GLASS | F_BLEND)) == 0x80000000u) {
            uv_pbr = pom_surface(ag_coupe, kit_sampler, 2, 3u, in.uv, duvx, duvy, dpx, dpy,
                                 frame.cam_pos.xyz - in.world, look.key_dir.xyz, m.thin_absorption, true);
        }
// sf:end
        if (coupe) {
            let c = textureSampleGrad(ag_coupe, kit_sampler, uv_pbr, 0, duvx, duvy).rgb;
            alb = vec4f(select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)), 1.);
            nxy = textureSampleGrad(ag_coupe, kit_sampler, uv_pbr, 1, duvx, duvy).xy * 2. - 1.;
            orm = textureSampleGrad(ag_coupe, kit_sampler, uv_pbr, 2, duvx, duvy);
        } else {
        let layer = m.layer;
// sf:MIP_BIAS-
        alb = textureSampleGrad(kit_albedo, kit_sampler, uv_pbr, layer, duvx, duvy);
        orm = textureSampleGrad(kit_orm, kit_sampler, uv_pbr, layer, duvx, duvy);
        nxy = textureSampleGrad(kit_normal, kit_sampler, uv_pbr, layer, duvx, duvy).xy * 2.0 - 1.0;
// sf:MIP_BIAS+
        let gs = taau_grad_scale();
        let gdux = duvx * gs;
        let gduy = duvy * gs;
        alb = textureSampleGrad(kit_albedo, kit_sampler, uv_pbr, layer, gdux, gduy);
        orm = textureSampleGrad(kit_orm, kit_sampler, uv_pbr, layer, gdux, gduy);
        nxy = textureSampleGrad(kit_normal, kit_sampler, uv_pbr, layer, gdux, gduy).xy * 2.0 - 1.0;
// sf:end
        if (alb.a < 0.5) {
            ag_hole = true;
        }
        }
        // z rebuilt from xy (the BC5 normal maps carry only xy; for the
        // RGBA8 maps it is the stored z of a unit normal).
        let nt = vec3<f32>(nxy, sqrt(max(1.0 - dot(nxy, nxy), 0.0)));
        s.albedo = alb.rgb;
        s.ao = orm.r;
// sf:PHYSICAL_MATERIALS+
        let surface_rm = finish_orm(orm, m.params.xy, 0.);
        s.rough = surface_rm.x;
        s.metal = surface_rm.y;
// sf:PHYSICAL_MATERIALS-
        s.rough = orm.g;
        s.metal = orm.b;
// sf:end
        s.alpha = 1.0;
        // Tangent frame from screen derivatives (the GLBs carry no tangents).
// sf:CONTINUOUS_SURFACES+
        let nm0 = uv_relief(n, dpx, dpy, duvx, duvy, nt, normal_gain);
// sf:CONTINUOUS_SURFACES-
        let dp1 = dpx;
        let dp2 = dpy;
        let r1 = cross(dp2, n);
        let r2 = cross(n, dp1);
        let t = r1 * duvx.x + r2 * duvy.x;
        let b = r1 * duvx.y + r2 * duvy.y;
        let inv = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
        // glTF's v runs down the image: the derived bitangent is flipped (three's
        // GLTFLoader negates normalScale.y for meshes without tangents).
        let nm0 = normalize(t * inv * nt.x * normal_gain - b * inv * nt.y * normal_gain + n * max(nt.z, 0.05));
// sf:end
        if (all(nm0 == nm0)) {
            // Keep normal-mapped skin/hair/cloth in the eye's hemisphere so silhouette
            // pixels never drop to nv -> 0 (which caused blinding white grazing Fresnel rims).
            let g_soft = smoothstep(0.04, 0.28, dot(n, v));
            var nm = normalize(mix(n, nm0, mix(0.25, 1.0, g_soft)));
            let snv = dot(nm, v);
            if (snv < 0.14) {
                nm = normalize(nm + v * (0.14 - snv));
            }
            s.n = nm;
        }
        // FITTED_MATERIAL
    }
    if (AG_HAS_RAIL && ag_models[a.model].skeleton == AG_RAIL) {
        let moving = (a.clip & 255u) == 1u;
// sf:PBR_MAPS+
        if (pbr_record != 0u && !pbr_core(pbr_record, &s, &m)) { ag_hole = true; }
// sf:end
        let local_n = ag_rotate(vec4f(-a.rot.xyz,a.rot.w),n);
// sf:CAR_SURFACES+
        // the textured car's own row, read before the finish replaces it; a turning wheel takes none
        let sf_row = u32(max(m.params.w - 100., 0.));
        let sf_named = moving && m.params.w >= 100. && m.params.z != 7.;
// sf:end
        ag_rail_finish(&s,&m,a,select(in.world,in.local,moving),in.uv,
                       select(dpx,rail_dx,moving),select(dpy,rail_dy,moving),select(n,local_n,moving));
// sf:CAR_SURFACES+
        if (sf_named) {
            ag_sf_layer = ag_sf_rail(sf_row);
            var grain = AgSurf(s,m,v,s.n,ng);
            ag_car_surface(&grain, in.sf_rest, max(length(dpx),length(dpy)));
            s = grain.s;
        }
// sf:end
        s.rough = clamp(s.rough,0.035,1.0);
        if (TRUE_SOURCES && a.anim > 0.0) {
            m.emissive = vec4f(ag_rail_face(materials[in.material], m), m.emissive.w);
        }
        // (`lights_out`) lamps, signs and screens are sources
        m.emissive = vec4f(m.emissive.rgb * (1.0 - look.sources.x), m.emissive.w);
        return AgSurf(s,m,v,s.n,ng);
    }
// sf:PBR_MAPS+
    if (pbr_record != 0u && !pbr_core(pbr_record, &s, &m)) { ag_hole = true; }
// sf:end
    let lamp = m.flags & (AG_M_MARKER | AG_M_TAIL | AG_M_BRAKE | AG_M_INDICATOR | AG_M_HEAD | AG_M_DRL | AG_M_REVERSE);
    if (SF_CAR_LAMPS) {
        ag_lamps_off = ag_car_lamps_on() && ag_car_parked(a); // (`--car-lamps`) a parked car's lamps are dark
    }
    if (lamp == 0u && wx_level() != 0u && !ag_car_on() && ag_pipe_cars()) {
        ag_weather(&s, in.local, a, wx_fw(dpx, dpy)); // weathering (`--grime`): a vehicle's body, wheels and trim (`--car-materials`: ag_car_grime)
    }
    if (AG_FAM_LAMP && lamp != 0u) {
        var em = m.emissive.rgb * ag_lamp(a.flags, m.flags, in.local.x);
// sf:CAR_SIGNALS+
        if (SF_CAR_SIGNALS && ag_car_signals_on() && ag_pipe_cars() && !ag_driven_lamps(a)) {
            em = ag_sig_lamp_eval(in.agent, m.flags, in.local.x, m.emissive.rgb);
        }
// sf:CAR_LAMP_MASTER+
        // (`--car-lamp-master`, item 6) a signal lens from its tables
        let lm_on = (m.flags & AG_LM_SIGNAL) != 0u && (m.flags & (AG_M_HEAD | AG_M_DRL)) == 0u;
        if (lm_on) {
            var st = ag_lm_state(a, in.local.x);
// sf:CAR_SIGNALS&CAR_LAMP_MASTER+
            if (SF_CAR_SIGNALS && ag_car_signals_on() && ag_pipe_cars() && !ag_driven_lamps(a)) {
                st = ag_lm_state_signals(in.agent, in.local.x);
            }
// sf:CAR_LAMP_MASTER+
            em = ag_lm_emit(a, m.flags, in.local, v, st);
        }
// sf:end
        // (`--garage-enclosure`) Parked vehicles inside covered parking garages keep tail/brake/head
        // lamps off at night even when `--car-lamps` is off or `--car-signals` is active.
        if (look.lx[17].w > 0.0 && ((a.flags & AG_FLAG_PARKED) != 0u || ag_car_parked(a))) {
            em = vec3<f32>(0.0);
        }
// sf:CAR_LAMP_MASTER+
        let lm_em = em; // the tables' luminance, kept past the looks' recolours below
// sf:end
        if (SF_AAA_BRDF) {
            let night_l = max(1.0 - smoothstep(-0.04, 0.08, look.sun.y), ag_lamp_night());
            if (night_l > 0.02) {
                let em_l = lk_luma(em);
                if (em_l > 1e-4) {
                    if ((lamp & (AG_M_HEAD | AG_M_DRL)) != 0u) {
                        // Crisp 5500K cool-white LED headlamps contrasting against warm streetlamps.
                        let led_w = vec3<f32>(0.90, 0.97, 1.18);
                        let led_n = led_w / lk_luma(led_w);
                        em = mix(em, led_n * (em_l * 1.32), night_l * 0.88);
                    } else if ((lamp & (AG_M_TAIL | AG_M_BRAKE)) != 0u) {
                        // Deep-crimson ruby LED taillights, held below sensor-crosstalk whitening.
                        let led_r = vec3<f32>(1.0, 0.015, 0.008);
                        let target_r = led_r * (em_l / max(lk_luma(led_r), 1e-4)) * 1.38;
                        let r_cap = 8.5 / max(look.key.w, 0.15);
                        let r_scale = min(1.0, r_cap / max(lk_luma(target_r), 1e-4));
                        em = mix(em, target_r * r_scale, night_l * 0.92);
                    }
                }
            }
        }
        if (m.layer == -3 || m.layer == -4) {
            em = ag_coupe_optic(&s, lamp, m.layer == -4, in.uv, abs(duvx)+abs(duvy), em);
            if ((ag.misc.z & 2048u) != 0u) {
                // The projector is more directional than a diffusing guide.
                let facing = saturate(abs(dot(n, v)));
                let edge = select(0.72, 0.38, (lamp & AG_M_HEAD) != 0u);
                em *= mix(edge, 1., smoothstep(0., 0.86, facing));
            }
        }
        if (m.params.w == -7. || m.params.w == -10.) {
            let facing = abs(dot(n,v));
            let peak = max(em.r,max(em.g,em.b));
            let source = m.emissive.rgb/max(0.001,max(m.emissive.r,max(m.emissive.g,m.emissive.b)));
            let gain = mix(0.65,1.,smoothstep(0.,0.75,facing))*ag_controls.rough_flatten;
            em = source*peak*gain;
            if ((lamp & (AG_M_TAIL|AG_M_BRAKE)) != 0u) {
                // Angle-dependent absorption in the red film behind the clear face.
                em *= exp(-vec3f(0.04,0.61,0.87)*(1.-facing));
            }
        }
// sf:CAR_LAMP_MASTER+
        em = select(em, lm_em, lm_on & (m.layer != -3) & (m.layer != -4));
        if ((m.flags & AG_M_HEAD) != 0u) {
            // (item 10) the light through the car's aged cover (its look is CM3's, `--car-wear`)
            em = em * ag_lm_cover(a);
        }
// sf:end
        // (`--true-sources`) a reflex reflector is no lamp: a real lamp's light sent back to it
        if (TRUE_SOURCES && (m.flags & AG_M_REFLEX) != 0u) {
            em = vec3<f32>(0.0);
            sky_retro = vec4<f32>(clamp(m.base.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
        }
        // (`lights_out`) real sources only: the vehicle's lamps
        m.emissive = vec4<f32>(em * (1.0 - look.sources.x), 0.0);
    } else {
        // its screens and signs
        m.emissive = vec4<f32>(m.emissive.rgb * (1.0 - look.sources.x), m.emissive.w);
    }
// sf:BRUSHED_METAL+
    if (brushed_tag(m.thin_absorption) && (m.flags & (F_GLASS | F_BLEND | AG_M_PAINT)) == 0u) {
        let scale = select(1., a.scale, ag_models[a.model].model_class == AG_VEHICLE);
        brushed_local(&s, in.local * scale, max(length(dpx), length(dpy)), ng,
                      ag_rotate(a.rot, vec3f(0,1,0)), ag_rotate(a.rot, vec3f(1,0,0)));
    }
// sf:end
    s.rough = clamp(s.rough, 0.03, 1.0);
    return AgSurf(s, m, v, n, ng);
}

// (`--look cinematic`, stage L3; eo-sky `cine_wet`, kept equal by eo-render
// tests/cine_wet.rs) car paint's clearcoat: a clear lacquer over the base
// coat (automotive clearcoat GGX roughness ~0.05-0.1), the grime of
// `--grime` (how much it roughened the paint) roughening the coat toward a
// dull film.
const AG_CINE_COAT_ROUGH: f32 = 0.07;
const AG_CINE_COAT_GRIME_ROUGH: f32 = 0.35;

// (`--rain-beads`) Drops standing on paint: one in most 14 mm cells, 2 to 5 mm
// across its radius, round on the roof and bonnet and drawn into short runs
// down the doors. Returns the normal (xyz) and the drop's coverage (w), faded
// out before a drop is smaller than a pixel.
const AG_BEAD_CELL_M: f32 = 0.014;
const AG_BEAD_FADE_M: vec2<f32> = vec2<f32>(3.5, 9.0);
fn ag_rain_bead(local: vec3<f32>, n: vec3<f32>, dist: f32, wet: f32) -> vec4<f32> {
    let near = 1.0 - smoothstep(AG_BEAD_FADE_M.x, AG_BEAD_FADE_M.y, dist);
    if (near <= 0.0) {
        return vec4<f32>(n, 0.0);
    }
    let up = abs(n.y);
    let side = 1.0 - smoothstep(0.35, 0.75, up);
    var q = vec2<f32>(local.x + local.z, local.y);
    if (up > 0.6) {
        q = local.xz;
    }
    q = q / (AG_BEAD_CELL_M * vec2<f32>(1.0, mix(1.0, 2.6, side)));
    let cell = floor(q);
    let h = fract(sin(vec3<f32>(dot(cell, vec2<f32>(127.1, 311.7)), dot(cell, vec2<f32>(269.5, 183.3)), dot(cell, vec2<f32>(419.2, 371.9)))) * 43758.5453);
    if (h.z > 0.35 + 0.5 * wet) {
        return vec4<f32>(n, 0.0);
    }
    let radius = mix(0.14, 0.36, h.z * h.z);
    let d = (fract(q) - (0.36 + 0.28 * h.xy)) / radius;
    let r2 = dot(d, d);
    if (r2 >= 1.0) {
        return vec4<f32>(n, 0.0);
    }
    let cover = (1.0 - smoothstep(0.7, 1.0, r2)) * near;
    let t = normalize(cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), up > 0.9), n));
    let b = cross(n, t);
    return vec4<f32>(normalize(n + (t * d.x + b * d.y) * 0.75 * cover), cover);
}

// ---- the people's materials (`--people-shading`; agents.rs `SF_PEOPLE_SHADING`) ----
// A fitted mesh tags each material independently of its colour and ORM.
const PP_NONE: u32 = 0u;
const PP_SKIN: u32 = 1u;
const PP_CLOTH: u32 = 2u;
const PP_HAIR: u32 = 3u;
const PP_CLASS_BY_ROLE = array<u32, 16>(
    PP_NONE, PP_SKIN, PP_SKIN, PP_SKIN, PP_NONE, PP_NONE, PP_HAIR, PP_HAIR,
    PP_NONE, PP_CLOTH, PP_NONE, PP_NONE, PP_NONE, PP_NONE, PP_NONE, PP_NONE,
);
fn person_material_role(flags: u32) -> u32 { return (flags >> 27u) & 15u; }

// Skin: light enters and leaves the skin apart, so the lit side's light
// spreads across the shadow terminator, red furthest. A diffusion profile of
// mean free path ld on a feature of radius R blurs the key's Lambert term
// over an angle sigma = ld / R: near the terminator the clamped cosine is the
// ramp max(d, 0) in d = asin(n.l), which a Gaussian of sigma turns into
// d Phi(d / sigma) + sigma phi(d / sigma), so the term adds that minus the
// ramp (a soft, red-weighted band either side of the terminator, nothing far
// from it, the energy it adds of order sigma^2). Mean free paths
// ld = 1 / sqrt(3 sa (sa + ss')) from Jensen et al. 2001 (skin1: sa 0.032 /
// 0.17 / 0.48 per mm, ss' 0.74 / 0.88 / 1.01 per mm): 3.67 / 1.37 / 0.68 mm;
// R 15 mm, between a nose's or a lip's and a cheek's. The skin's specular
// keeps the city's lobe at the cook's roughness and adds a second, sharper
// one for its oily film at the skin's F0 (n 1.4: 0.028), a two-lobe skin
// specular.
const PP_SKIN_MFP_MM: vec3<f32> = vec3<f32>(3.67, 1.37, 0.68);
const PP_SKIN_FEATURE_MM: f32 = 15.0;
const PP_SKIN_F0: f32 = 0.028;
const PP_SKIN_SHARP_ROUGH: f32 = 0.34;
const PP_SKIN_SHARP_WEIGHT: f32 = 0.10;
// Cloth: the fibres' grazing sheen, the Charlie sheen (Estevez and Kulla
// 2017) with the Neubelt-Pettineo visibility, from the key, its colour the
// fabric's own at half strength (sqrt(albedo), the cloth model's default
// sheen colour, x 0.5: everyday cotton, denim and wool, not velvet) and a
// broad roughness.
const PP_CLOTH_SHEEN: f32 = 0.42;
const PP_CLOTH_SHEEN_ROUGH: f32 = 0.72;
// Hair: Kajiya-Kay strand highlights (1989) on two shifted lobes (Scheuermann
// 2004: a white primary shifted toward the tip, a broader secondary in the
// hair's colour toward the root, the light that passes through a strand), the
// strands taken to run down the head (gravity on the surface: the cards carry
// no strand direction).
const PP_HAIR_SHIFT: vec2<f32> = vec2<f32>(0.08, -0.08);
const PP_HAIR_EXP: vec2<f32> = vec2<f32>(80.0, 20.0);
const PP_HAIR_SPEC: vec2<f32> = vec2<f32>(0.032, 0.09);

// (`--npc-realism`) Crowd person flag bits packed into `AgAgent::flags` bits 8..14
// (zeroed by Feeder on walkers; strictly disjoint from vehicles & AGENT_HERO_CLAIMED)
// and extended non-bore channels in bits 20..23 (read only when `AG_IN_BORE == 0u`).
const AG_PERSON_SHELTERED: u32 = 256u;
const AG_PERSON_FLUSH_SHIFT: u32 = 9u;
const AG_PERSON_SWEAT_SHIFT: u32 = 11u;
const AG_PERSON_WET_SHIFT: u32 = 13u;
const AG_PERSON_PALLOR_SHIFT: u32 = 20u;
const AG_PERSON_MOUTH_AO_SHIFT: u32 = 22u;

// Per-fragment crowd realism state (only read/written when `SF_NPC_REALISM` is true).
var<private> pp_real_sweat: f32 = 0.0;
var<private> pp_real_wet: f32 = 0.0;
var<private> pp_real_flush: f32 = 0.0;
var<private> pp_real_sheen_var: f32 = 1.0;

// (`--npc-realism`) Physically top-down graded rain soak factor [0..1] mirroring `hero_rain_height_grade`:
// crown/collar/shoulders soak fastest while lower trousers and under-arm creases stay visibly drier.
fn pp_real_rain_height_grade(wet: f32, h_foot: f32, scale: f32, n_y: f32, ao: f32) -> f32 {
    let h_norm = clamp(max(h_foot, 0.0) / max(scale * 1.72, 0.5), 0.0, 1.0);
    let up_expo = smoothstep(-0.18, 0.58, n_y);
    let top_grade = mix(0.30, 1.0, smoothstep(0.18, 0.82, h_norm));
    let shoulder_cap = smoothstep(0.66, 0.86, h_norm) * up_expo;
    let hem_wick = (1.0 - smoothstep(0.05, 0.16, h_norm)) * smoothstep(0.35, 0.85, wet) * 0.22;
    let crease_shield = mix(0.56, 1.0, smoothstep(0.45, 0.88, ao));
    let soak_profile = clamp(top_grade * mix(0.24, 1.0, up_expo) * crease_shield + shoulder_cap * 0.28 + hem_wick, 0.08, 1.0);
    return clamp(wet * pow(soak_profile, mix(1.45, 0.78, wet)), 0.0, 1.0);
}

// Fast bind-space pseudo-noise in [0, 1] for close-range skin pores & fabric weave (zero texture taps).
fn pp_real_hash(p: vec3<f32>) -> f32 {
    let q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    let r = q + dot(q, q.yxz + 33.33);
    return fract((r.x + r.y) * r.z);
}

fn pp_real_vnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(pp_real_hash(i), pp_real_hash(i + vec3<f32>(1.0, 0.0, 0.0)), u.x);
    let b = mix(pp_real_hash(i + vec3<f32>(0.0, 1.0, 0.0)), pp_real_hash(i + vec3<f32>(1.0, 1.0, 0.0)), u.x);
    let c = mix(pp_real_hash(i + vec3<f32>(0.0, 0.0, 1.0)), pp_real_hash(i + vec3<f32>(1.0, 0.0, 1.0)), u.x);
    let d = mix(pp_real_hash(i + vec3<f32>(0.0, 1.0, 1.0)), pp_real_hash(i + vec3<f32>(1.0, 1.0, 1.0)), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

// (`--npc-realism`) Resolve effective per-person crowd rain wetness, physiological flush/sweat,
// close-range pore/weave breakup, crowd eyeball prep, and foot-to-pavement sole contact AO.
fn pp_npc_realism_prepare(
    g: ptr<function, AgSurf>,
    in: AgOut,
    a: AgAgent,
    cls: u32,
    vrole: u32,
    px_fw: f32,
) {
    let dist = length(frame.cam_pos.xyz - in.world);
    let h_foot = max(in.world.y - a.pos.y, 0.0);
    let is_eye = vrole == 4u || vrole == 5u;
    let is_face = vrole == 1u || vrole == 3u;
    let seated = a.clip == AG_CABIN_CLIP || a.clip == AG_RIDING_CLIP;

    // 1. Per-person rain wetness respecting umbrella/awning shelter, tunnel bores, and indoor sky sealing.
    let sheltered = (a.flags & AG_PERSON_SHELTERED) != 0u;
    let wet_q = (a.flags >> AG_PERSON_WET_SHIFT) & 3u;
    var outdoor_w = select(1.0, 0.0, (a.flags & AG_IN_BORE) != 0u);
// sf:INTERIOR_VOLUMES_AGENTS+
    if (iv_enabled()) {
        outdoor_w = outdoor_w * (1.0 - iv_eval(in.world).seal_sky);
    }
// sf:end
    var wet = 0.0;
    if (wet_q > 0u) {
        wet = f32(wet_q) / 3.0;
    } else {
        let sky_wet = clamp(select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET)) * outdoor_w, 0.0, 1.0);
        wet = select(sky_wet, sky_wet * 0.10, sheltered);
    }
    let up_expo = smoothstep(-0.22, 0.62, (*g).s.n.y);

    // 2. Bi-directional physiological vascular response (adrenaline fear pallor vs anger/brawl flush),
    // exertion sweat, and dynamic mouth-open AO (extended bits 20..23 read only outside tunnel bores).
    let not_bore = (a.flags & AG_IN_BORE) == 0u;
    let flush_q = f32((a.flags >> AG_PERSON_FLUSH_SHIFT) & 3u) / 3.0;
    let sweat_q = f32((a.flags >> AG_PERSON_SWEAT_SHIFT) & 3u) / 3.0;
    let pallor_q = select(0.0, f32((a.flags >> AG_PERSON_PALLOR_SHIFT) & 3u) / 3.0, not_bore);
    let mouth_ao_q = select(0.0, f32((a.flags >> AG_PERSON_MOUTH_AO_SHIFT) & 3u) / 3.0, not_bore);
    let run_exert = smoothstep(1.55, 3.50, a.speed);
    let exert = clamp(max(sweat_q, run_exert), 0.0, 1.0);
    let fog_cold = clamp(skyu.cloud4.z * 115.0, 0.0, 0.28);
    let flush_raw = max(flush_q, run_exert * 0.55);
    var flush = clamp(flush_raw - select(0.0, fog_cold * 0.45, flush_raw <= 0.05), -0.35, 1.0);
    if (pallor_q > 0.01 && flush_q <= 0.01) {
        flush = -clamp(max(pallor_q, fog_cold * 0.45), 0.0, 1.0);
    }
    let talk_phase = fract(a.clip_phase + f32(a.color & 127u) / 128.0);
    let talk_open = select(0.0, 0.30 + 0.55 * (0.5 + 0.5 * sin(talk_phase * 56.549)), a.clip == 2u);
    let mouth_open = clamp(max(mouth_ao_q, talk_open), 0.0, 1.0);

    pp_real_wet = wet;
    pp_real_sweat = 0.0;
    pp_real_flush = 0.0;
    pp_real_sheen_var = 1.0;

    let aa_detail = 1.0 - smoothstep(0.0014, 0.0048, px_fw);

    if (is_eye && dist < 8.5) {
        // Pigment and occlusion are already in the calibrated eye chart.
        // Widen only the reflection to cover the pixel footprint.
        (*g).s.rough = clamp(sqrt(0.022 * 0.022 + min(0.08 * px_fw, 0.02)), 0.022, 0.16);
    } else if (vrole == 8u && dist < 9.5) {
        // Close-up crowd oral cavity & teeth: deep cavity AO at rear/corners + wet anterior enamel catchlight.
        let oral_d = smoothstep(0.105, 0.065, in.local.z);
        let corner_d = smoothstep(0.016, 0.032, abs(in.local.x));
        let cav_d = clamp(oral_d * 0.65 + corner_d * 0.68, 0.0, 1.0);
        (*g).s.ao = clamp((*g).s.ao * mix(mix(0.44, 0.68, mouth_open), 0.14, cav_d), 0.10, 0.72);
        let front_tooth = (1.0 - oral_d) * (1.0 - corner_d) * smoothstep(0.15, 0.60, mouth_open);
        (*g).s.rough = mix(0.28, 0.12, front_tooth);
    } else if (cls == PP_SKIN) {
        let mel = clamp(1.0 - smoothstep(0.035, 0.46, lk_luma((*g).s.albedo)), 0.0, 1.0);
        let chrom_s = mix(1.0, 0.45, mel);
        let head_zone = select(0.38, smoothstep(1.44, 1.54, in.local.y), is_face);
        // Stronger capillary density across cheeks, nose, ears, and upper anterior neck.
        let cheek_band = smoothstep(1.50, 1.60, in.local.y) * smoothstep(1.74, 1.64, in.local.y);
        let neck_band = smoothstep(1.38, 1.48, in.local.y) * smoothstep(1.57, 1.48, in.local.y);
        let lip_band = select(
            smoothstep(1.560, 1.582, in.local.y) * smoothstep(1.608, 1.588, in.local.y)
                * (1.0 - smoothstep(0.020, 0.036, abs(in.local.x))) * smoothstep(0.055, 0.095, in.local.z),
            1.0,
            vrole == 3u,
        );
        let vasc = clamp(mix(0.42, 1.0, max(head_zone * mix(0.65, 1.0, cheek_band), neck_band * 0.72)), 0.35, 1.0);
        if (flush > 0.0) {
            (*g).s.albedo = mix((*g).s.albedo, (*g).s.albedo * vec3<f32>(1.09, 0.84, 0.79), flush * vasc * 0.42 * chrom_s);
            (*g).s.rough = max((*g).s.rough - flush * vasc * 0.045, 0.22);
            pp_real_flush = flush * vasc * mix(1.0, 0.58, mel);
        } else if (flush < 0.0) {
            let pallor = clamp(-flush, 0.0, 1.0);
            let lum_p = lk_luma((*g).s.albedo);
            let pale_t = clamp(mix((*g).s.albedo, vec3<f32>(lum_p), 0.34) * vec3<f32>(0.92, 0.99, 1.06), min((*g).s.albedo, vec3<f32>(0.025)), max((*g).s.albedo, vec3<f32>(0.85)));
            let drain_w = clamp(pallor * (vasc * 0.46 + lip_band * 0.34) * mix(1.0, 0.54, mel), 0.0, 0.60);
            (*g).s.albedo = mix((*g).s.albedo, pale_t, drain_w);
            (*g).s.rough = min((*g).s.rough + pallor * vasc * 0.030, 0.86);
            pp_real_flush = -pallor * vasc * mix(1.0, 0.58, mel);
        }
        // Forehead, temple & cheekbone exertion sweat sheen.
        let forehead_band = smoothstep(1.58, 1.69, in.local.y);
        let sweat_zone = select(0.35, clamp(forehead_band * 0.95 + cheek_band * 0.55, 0.25, 1.0) * (1.0 - lip_band * 0.75), is_face);
        let sweat_eff = exert * sweat_zone;
        pp_real_sweat = sweat_eff;
        if (sweat_eff > 0.01) {
            (*g).s.rough = mix((*g).s.rough, max((*g).s.rough * 0.64, 0.24), sweat_eff * 0.52);
        }
        // Dynamic mouth-cavity occlusion & wet vermilion lip specular when speaking, shouting, or gasping.
        if (is_face && dist < 9.5 && (lip_band > 0.02 || mouth_open > 0.04)) {
            let dy_m = abs(in.local.y - (1.584 - 0.004 * mouth_open)) / mix(0.0045, 0.013, mouth_open);
            let dx_m = abs(in.local.x) / mix(0.024, 0.032, mouth_open);
            let cav_m = exp(-(dx_m * dx_m + dy_m * dy_m)) * smoothstep(0.118, 0.072, in.local.z) * mouth_open;
            if (cav_m > 0.01) {
                (*g).s.ao = clamp((*g).s.ao * (1.0 - 0.72 * cav_m), 0.08, 1.0);
                (*g).s.albedo = (*g).s.albedo * (1.0 - 0.52 * cav_m);
                pp_real_sweat = pp_real_sweat * (1.0 - cav_m);
            }
            let outer_lip = lip_band * (1.0 - cav_m);
            if (outer_lip > 0.02) {
                let lip_wet = clamp(0.28 + 0.48 * mouth_open + 0.22 * wet, 0.0, 1.0) * outer_lip;
                (*g).s.rough = mix((*g).s.rough, 0.22, lip_wet * 0.55);
                pp_real_sweat = max(pp_real_sweat, lip_wet * 0.45);
            }
        }
        // Top-down graded rain moisture on exposed skin.
        if (wet > 0.02) {
            let skin_wet = pp_real_rain_height_grade(wet, h_foot, a.scale, (*g).s.n.y, (*g).s.ao);
            (*g).s.rough = mix((*g).s.rough, 0.24, skin_wet * 0.52);
            pp_real_sweat = max(pp_real_sweat, skin_wet * 0.85);
        }
    } else if (cls == PP_CLOTH) {
        let is_shoe = h_foot < 0.14;
        if (!is_shoe) {
            // Deterministic per-citizen street-worn garment wear & crease micro-variation
            // (subtle worn knees, shoulder seams, cuffs & fabric fuzz sheen breakup within [0.03..0.85]).
            let c_seed = pp_real_hash(vec3<f32>(
                f32(a.model) * 1.37 + 0.5,
                f32(a.color & 4095u) * 0.073 + 1.1,
                f32((a.color >> 12u) & 4095u) * 0.113 + 2.3,
            ));
            let wear_amt = mix(0.20, 0.85, c_seed);
            let h_norm = clamp(h_foot / max(a.scale * 1.72, 0.5), 0.0, 1.0);
            let dk = (h_norm - 0.30) / 0.068;
            let ds = (h_norm - 0.79) / 0.055;
            let dc = (h_norm - 0.13) / 0.042;
            let knee_w = exp(-(dk * dk)) * smoothstep(0.55, 0.90, (*g).s.ao);
            let shoulder_w = exp(-(ds * ds)) * smoothstep(0.15, 0.72, up_expo);
            let cuff_w = exp(-(dc * dc));
            let wear_zone = clamp(knee_w * 0.85 + shoulder_w * 0.72 + cuff_w * 0.58, 0.0, 1.0) * wear_amt;
            let base_alb = (*g).s.albedo;
            let lum_c = lk_luma(base_alb);
            let wash_mul = mix(0.965, 1.035, fract(c_seed * 7.31));
            let fade_target = mix(base_alb, vec3<f32>(lum_c), 0.22) * 1.065;
            let worn_alb = mix(base_alb * wash_mul, fade_target, wear_zone * 0.42);
            (*g).s.albedo = clamp(worn_alb, min(base_alb, vec3<f32>(0.03)), max(base_alb, vec3<f32>(0.85)));
            (*g).s.rough = clamp((*g).s.rough - 0.025 * wear_zone + (c_seed - 0.5) * 0.05, 0.58, 0.96);

            // Distance- & footprint-attenuated fabric micro-weave + natural movement crease breakup.
            let weave_fade = (1.0 - smoothstep(1.8, 6.5, dist)) * aa_detail;
            var crease_n = 0.5;
            if (weave_fade > 0.01) {
                let warp = sin(in.local.x * 260.0 + in.local.z * 190.0);
                let weft = sin(in.local.y * 260.0 - in.local.z * 160.0);
                crease_n = pp_real_vnoise(in.local * 26.0 + vec3<f32>(c_seed * 13.0, 0.0, c_seed * 7.0));
                let weave = 0.5 + 0.25 * (warp * weft) + 0.25 * (pp_real_vnoise(in.local * 110.0) - 0.5);
                (*g).s.rough = clamp((*g).s.rough + (weave - 0.5) * 0.11 * weave_fade, 0.58, 0.96);
                let dw = (h_norm - 0.54) / 0.085;
                let joint_band = clamp(knee_w + exp(-(dw * dw)) * 0.65, 0.0, 1.0);
                let crease_ao = mix(1.0, mix(0.93, 1.02, crease_n), joint_band * weave_fade * wear_amt * 0.75);
                (*g).s.ao = (*g).s.ao * mix(1.0, 0.92 + 0.10 * weave, weave_fade) * crease_ao;
            }
            pp_real_sheen_var = mix(0.84, 1.18, fract(c_seed * 13.7 + crease_n * 0.35));
            // Physically top-down graded porous cloth rain darkening (`porosity * height_grade`) + water film.
            if (wet > 0.02) {
                let porosity = clamp(((*g).s.rough - 0.62) * 2.5, 0.40, 1.0);
                let cloth_wet = pp_real_rain_height_grade(wet, h_foot, a.scale, (*g).s.n.y, (*g).s.ao);
                (*g).s.albedo = (*g).s.albedo * mix(1.0, 1.0 - 0.44 * porosity, cloth_wet);
                (*g).s.rough = mix((*g).s.rough, mix(0.46, 0.28, up_expo), cloth_wet * 0.72);
                pp_real_wet = cloth_wet;
            }
        } else if (wet > 0.02) {
            (*g).s.albedo = (*g).s.albedo * mix(1.0, 0.74, wet);
            (*g).s.rough = mix((*g).s.rough, 0.16, wet * 0.68);
        }
    } else if (cls == PP_HAIR) {
        if (wet > 0.02) {
            let hair_wet = wet * mix(0.45, 1.0, up_expo) * mix(0.68, 1.0, (*g).s.ao);
            (*g).s.albedo = (*g).s.albedo * mix(1.0, 0.62, hair_wet);
            (*g).s.rough = mix((*g).s.rough, 0.18, hair_wet * 0.75);
            pp_real_wet = hair_wet;
        }
    } else if (wet > 0.02) {
        // Gear / shoes / accessories in rain: darker, slicker water film.
        (*g).s.albedo = (*g).s.albedo * mix(1.0, 0.76, wet);
        (*g).s.rough = mix((*g).s.rough, 0.18, wet * 0.62);
    }

    // 3. Physically grounded foot-to-pavement sole contact AO (outdoor sidewalks & plazas;
    // skips seated drivers/riders and avoids double-darkening when `ag_iv_active()` already ran).
    if (!seated && !ag_iv_active() && h_foot < 0.24) {
        let h_t = smoothstep(0.0, 0.22, h_foot);
        let down_w = mix(1.0, 0.58, clamp((*g).s.n.y, 0.0, 1.0));
        let foot_ao = mix(1.0 - 0.50 * down_w, 1.0, h_t);
        (*g).s.ao = (*g).s.ao * foot_ao;
    }
}

// (`--npc-realism`) Post-lighting indirect cloth velvet/fuzz grazing rim + close-up crowd eye
// corneal catchlights & lower-lid wet tear-line meniscus highlight.
fn pp_npc_realism_post(g: AgSurf, in: AgOut, cls: u32, vrole: u32) -> vec3<f32> {
    let fog_keep = 1.0 - lk_fog_out;
    if (fog_keep <= 0.005) {
        return vec3<f32>(0.0);
    }
    let n = g.s.n;
    let v = g.v;
    let nv = max(dot(n, v), 1e-4);
    let dist = length(frame.cam_pos.xyz - in.world);
    var add = vec3<f32>(0.0);

    // The ordinary globe receives the local sky and visible key.
    if ((vrole == 4u || vrole == 5u) && dist < 8.5) {
        let eye_fade = 1.0 - smoothstep(5.0, 8.5, dist);
        let ey_up = clamp(n.y, -1.0, 1.0);
        let lid_vis = 1.0 - smoothstep(0.14, 0.36, ey_up);
        let fres = 0.026 + 0.974 * pow(1.0 - nv, 5.0);
        let l_key = look.key_dir.xyz;
        let nl_k = max(dot(n, l_key), 0.0);
        var spec = vec3<f32>(0.0);
        if (nl_k > 0.0 && lk_key_vis > 0.01) {
            let g_pin = lk_ggx(n, v, l_key, vec3<f32>(0.042), 0.018);
            spec = spec + min(look.key.xyz * lk_key_vis * nl_k * g_pin, vec3<f32>(3.6)) * mix(0.15, 1.0, lid_vis);
        }
        let refl = reflect(-v, n);
        let env_sky = ag_aaa_glass_env(refl, 0.03) * mix(0.55, 1.15, smoothstep(-0.08, 0.25, refl.y));
        spec = spec + min(env_sky * (fres * 0.65), vec3<f32>(1.8)) * mix(0.18, 1.0, lid_vis);
        add = add + spec * eye_fade;
    }

    // 2. Indirect grazing velvet/cotton cloth fuzz rim (exposure-safe, damped by rain wetness;
    // gives shaded jackets & knitwear natural tactile fabric grazing instead of flat plastic).
    if (cls == PP_CLOTH && (in.world.y - ag_agents[in.agent].pos.y) >= 0.14) {
        let ind_irr = max(look.hemi_sky.xyz * (0.45 + 0.55 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0)) + look.ambient.xyz, vec3<f32>(0.0));
        let fuzz_graz = pow(1.0 - nv, 3.2) * (1.0 - 0.55 * pp_real_wet) * pp_real_sheen_var * g.s.ao;
        let sheen_col = sqrt(max(g.s.albedo, vec3<f32>(0.008)));
        add = add + ind_irr * (fuzz_graz * 0.11) * sheen_col;
    }

    return add * fog_keep;
}

// The Gaussian-blurred terminator's addition to the key's Lambert term, per
// channel (sigma in radians): d Phi(d / sigma) + sigma phi(d / sigma) - max(d, 0),
// Phi by its tanh form (within 1e-3).
fn pp_terminator(nl: f32, sigma: vec3<f32>) -> vec3<f32> {
    let d = asin(clamp(nl, -1.0, 1.0));
    let z = vec3<f32>(d) / sigma;
    let cdf = 0.5 * (vec3<f32>(1.0) + tanh(0.7978846 * (z + 0.044715 * z * z * z)));
    let pdf = exp(-0.5 * z * z) * 0.3989423;
    return max(vec3<f32>(d) * cdf + sigma * pdf - vec3<f32>(max(d, 0.0)), vec3<f32>(0.0));
}

fn pp_charlie(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, alpha: f32) -> f32 {
    let h = normalize(l + v);
    let nh = clamp(dot(n, h), 0.0, 1.0);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 0.12);
    let sin2 = max(1.0 - nh * nh, 0.0);
    let inv = 1.0 / alpha;
    let d = (2.0 + inv) * pow(sin2, 0.5 * inv) / (2.0 * LK_PI);
    let vis = 1.0 / max(4.0 * (nl + nv - nl * nv), 1e-4);
    return d * vis;
}

fn pp_strand(t: vec3<f32>, n: vec3<f32>, h: vec3<f32>, shift: f32, e: f32) -> f32 {
    let ts = normalize(t + n * shift);
    let th = dot(ts, h);
    let s = sqrt(max(1.0 - th * th, 0.0));
    return smoothstep(-1.0, 0.0, th) * pow(s, e);
}

// The light the city's rig leaves out for a person's skin, cloth and hair,
// from the key (the sun or the moon), added after `look_light` under the fog
// it laid (look_light.wgsl `lk_fog_out`), at the key's visibility it found
// (`lk_key_vis`: shadow, clouds, contact; 0 where the key does not reach; for
// skin looked up past the terminator as far as its band reaches,
// `lk_vis_wrap`, set before `look_light`: one shadow lookup, the city's own;
// a second does not fit the agents' pipeline on Apple's compiler). The
// band reaches past the terminator about three red sigmas (0.73 rad: n.l
// down to -0.67).
const PP_SKIN_WRAP_REACH: f32 = 0.67;

// (`--people-city-light`, agents.rs `people_city_light`) people lit as the
// ground and walls beside them are.
const SF_PEOPLE_CITY_LIGHT: bool = false;

fn pp_person(g: AgSurf, cls: u32) -> vec3<f32> {
    let n = g.s.n;
    let l = look.key_dir.xyz;
    let nl = dot(n, l);
    if (cls == PP_NONE || lk_key_vis <= 0.0 || (nl <= 0.0 && cls != PP_SKIN)) {
        return vec3<f32>(0.0);
    }
    let key = look.key.xyz * lk_key_vis;
    return pp_lobes(g, cls, l, nl, key) * (1.0 - lk_fog_out);
}

// The skin's, cloth's and hair's own terms for one light: `key` its irradiance
// across a surface facing it (at its visibility), `l` toward it, nl = n.l.
fn pp_lobes(g: AgSurf, cls: u32, l: vec3<f32>, nl: f32, key: vec3<f32>) -> vec3<f32> {
    let n = g.s.n;
    let v = g.v;
    var out = vec3<f32>(0.0);
    if (cls == PP_SKIN) {
        var term = pp_terminator(nl, PP_SKIN_MFP_MM / PP_SKIN_FEATURE_MM);
        var s_rough = PP_SKIN_SHARP_ROUGH;
        var s_weight = PP_SKIN_SHARP_WEIGHT;
        var s_f0 = PP_SKIN_F0;
        if (SF_NPC_REALISM) {
            if (pp_real_flush > 0.005) {
                term = term * vec3<f32>(1.0 + 0.28 * pp_real_flush, 1.0 - 0.14 * pp_real_flush, 1.0 - 0.22 * pp_real_flush);
            } else if (pp_real_flush < -0.005) {
                let p_f = -pp_real_flush;
                term = term * vec3<f32>(1.0 - 0.22 * p_f, 1.0 - 0.03 * p_f, 1.0 + 0.08 * p_f);
            }
            if (pp_real_sweat > 0.01) {
                s_rough = mix(PP_SKIN_SHARP_ROUGH, 0.14, pp_real_sweat * 0.72);
                s_weight = PP_SKIN_SHARP_WEIGHT + pp_real_sweat * 0.22;
                s_f0 = mix(PP_SKIN_F0, 0.036, pp_real_sweat * 0.50);
            }
        }
        out = key * term * g.s.albedo / LK_PI;
        out = out + key * max(nl, 0.0) * lk_ggx(n, v, l, vec3<f32>(s_f0), s_rough) * s_weight;
    } else if (cls == PP_CLOTH) {
        let wet_damp = select(1.0, (1.0 - 0.55 * pp_real_wet) * pp_real_sheen_var, SF_NPC_REALISM);
        out = key * nl * pp_charlie(n, v, l, PP_CLOTH_SHEEN_ROUGH) * (PP_CLOTH_SHEEN * wet_damp) * sqrt(max(g.s.albedo, vec3<f32>(0.0)));
        if (SF_NPC_REALISM && pp_real_wet > 0.04) {
            out = out + key * nl * lk_ggx(n, v, l, vec3<f32>(0.022), 0.22) * (pp_real_wet * 0.28);
        }
    } else {
        // FITTED_HAIR_LOBES
        let down = vec3<f32>(0.0, -1.0, 0.0);
        let t0 = down - n * dot(n, down);
        let t_len = length(t0);
        if (t_len > 1e-3) {
            let t = t0 / t_len;
            let h = normalize(l + v);
            // Fade the vertical-strand highlight smoothly near the crown pole (where gravity tangent degenerates).
            let pole_fade = smoothstep(0.08, 0.42, t_len);
            let exp1 = select(PP_HAIR_EXP.x, mix(PP_HAIR_EXP.x, 145.0, pp_real_wet), SF_NPC_REALISM);
            let exp2 = select(PP_HAIR_EXP.y, mix(PP_HAIR_EXP.y, 42.0, pp_real_wet), SF_NPC_REALISM);
            let spec1 = select(PP_HAIR_SPEC.x, PP_HAIR_SPEC.x * mix(1.0, 1.65, pp_real_wet), SF_NPC_REALISM);
            let s1 = pp_strand(t, n, h, PP_HAIR_SHIFT.x, exp1) * spec1;
            let s2 = pp_strand(t, n, h, PP_HAIR_SHIFT.y, exp2) * PP_HAIR_SPEC.y;
            out = key * smoothstep(0.0, 0.25, nl) * pole_fade * (vec3<f32>(s1) + s2 * g.s.albedo);
        }
    }
    return out;
}

// ---- the lamps on a person (`--people-lamps`; agents.rs `SF_PEOPLE_LAMPS`) ----
// The rig lights a person from each street lamp, headlamp and lit shop window
// with the city's two lobes (Lambert and the GGX at the texel's roughness,
// sky_light.wgsl `sky_local_lights_ao`); what `pp_person` adds for the key,
// the skin's blurred terminator and oily lobe, the cloth's sheen and the
// hair's strand highlights, it adds for each of those lights too: the
// frame's lights of the fragment's cluster, each at its irradiance there
// (shaped and reached as sky_light.wgsl shapes them, `pl_shape`) and, where
// the light keeps a shadow map (`--light-shadows`), at its visibility
// (looked up at any n.l, so the skin's band reaches past the terminator as
// the key's does). At night this is the light that outlines a person
// against the dark: the sheen of a jacket's shoulders and sleeves and the
// glint of hair toward a lamp behind them, the warm band on a cheek turned
// from a shop window. Under the fog look_light found.

// A frame light's irradiance factor at a point `dist` away along unit `l`
// toward it (x its colour and intensity, before n.l): its luminaire's shape
// toward the point and its reach, as `sky_local_lights_ao` computes them.
fn pl_shape(li: SkyLight, l: vec3<f32>, dist: f32, cine: bool) -> f32 {
    let d2 = max(dist * dist, 0.04);
    let w = clamp(1.0 - pow(dist / li.range, 4.0), 0.0, 1.0);
    let ca = dot(-l, li.dir);
    var shape = 1.0;
    if (li.kind == 0u) {
        shape = (1.0 + 1.5 * (1.0 - ca * ca)) * smoothstep(li.cos_outer, li.cos_inner, ca);
        if (cine) {
            shape = sky_cine_cobra(l, li.dir);
        }
    } else if (li.kind == 1u) {
        let dep = asin(clamp(l.y, -1.0, 1.0)) * 57.29578;
        var vert = 1.0;
        if (dep < 0.6) {
            vert = 0.031;
        } else if (dep < 1.3) {
            vert = mix(0.031, 1.0, (dep - 0.6) / 0.7);
        } else if (dep > 2.5) {
            vert = (2.5 / dep) * (2.5 / dep);
        }
        let hl = normalize(vec2<f32>(-l.x, -l.z) + vec2<f32>(1e-6, 0.0));
        let ha = normalize(vec2<f32>(li.dir.x, li.dir.z) + vec2<f32>(1e-6, 0.0));
        let side = smoothstep(li.cos_outer, li.cos_inner, dot(hl, ha));
        let near = clamp(max(dist, 0.4) / 6.5, 0.0, 1.0);
        if (cine) {
            let hr = vec2<f32>(-ha.y, ha.x);
            vert = sky_cine_low_beam(dep, atan2(dot(hl, hr), dot(hl, ha)) * 57.29578);
        }
        shape = vert * side * near * near;
        // car-beam-site: shape = car_beam_toward(l, li.dir, li.cos_outer, li.cos_inner, li.size, dist);
        if (TRUE_SOURCES && li.size < 0.5) {
            shape = sf_head_lamp_shape(l, li.dir); // (head_lamp.rs) the rule's beam
        }
    } else if (li.kind >= 2u) {
        shape = smoothstep(li.cos_outer, li.cos_inner, ca);
    }
    return li.intensity * shape * w * w / d2;
}

// The frame's light cluster at a world point: (first record, count), count 0 outside the clusters.
fn pl_cluster(world: vec3<f32>) -> vec2<u32> {
    let rel = world - skyu.eye.xyz;
    let vz = dot(rel, skyu.cam_fwd.xyz);
    if (vz <= 0.0 || vz > skyu.cluster.y) {
        return vec2<u32>(0u, 0u);
    }
    let vx = dot(rel, skyu.cam_right.xyz);
    let vy = dot(rel, skyu.cam_up.xyz);
    let ndc = vec2<f32>(vx / (vz * skyu.cluster.z * skyu.cluster.w), vy / (vz * skyu.cluster.z));
    let gr = skyu.lights.yzw;
    let tx = u32(clamp((ndc.x * 0.5 + 0.5) * f32(gr.x), 0.0, f32(gr.x) - 1.0));
    let ty = u32(clamp((0.5 - ndc.y * 0.5) * f32(gr.y), 0.0, f32(gr.y) - 1.0));
    let tz = u32(clamp(log(vz / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x) * f32(gr.z), 0.0, f32(gr.z) - 1.0));
    let c = (tz * gr.y + ty) * gr.x + tx;
    return vec2<u32>(gr.x * gr.y * gr.z + c * SKY_CLUSTER_CAP, min(sky_clusters[c], SKY_CLUSTER_CAP));
}

const PL_SHOP_KIND: u32 = 4u;
const PL_GL_DECK_KIND: u32 = 10u;
const PL_INTERIOR_SHADOW_KIND: u32 = 11u;

fn pl_person(g: AgSurf, world: vec3<f32>, cls: u32) -> vec3<f32> {
    if (cls == PP_NONE || !sky_on(skyu.flags.x, SKY_LIGHTS) || skyu.lights.x == 0u || frame.copy_step.z > 0.5) {
        return vec3<f32>(0.0);
    }
    let cl = pl_cluster(world);
    let cine = SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC);
    let n = g.s.n;
    let reach = select(0.0, -PP_SKIN_WRAP_REACH, cls == PP_SKIN);
// sf:INTERIOR_VOLUMES_AGENTS+
    let iv_pl = iv_eval(world);
    let receiver = iv_light_receiver(world, TRUE_SOURCES && cl.y > 0u);
// sf:end
    var out = vec3<f32>(0.0);
    for (var k = 0u; k < cl.y; k = k + 1u) {
        let li = sky_lights[sky_clusters[cl.x + k]];
        if (li.kind == PL_GL_DECK_KIND) {
            continue;
        }
        // (`--lamps-stay-on-their-storey`)
        if (li.pad < -500.0 && world.y < li.pad + 1000.0) {
            continue;
        }
        let d_raw = li.pos - world;
        let r_max = max(li.range, 1e-4);
        let d2_center = dot(d_raw, d_raw);
        if (d2_center >= r_max * r_max) {
            continue;
        }
        var d = d_raw;
        let is_int_tube = (li.kind == PL_SHOP_KIND || li.kind == PL_INTERIOR_SHADOW_KIND) && li.cos_outer < 0.0;
// sf:INTERIOR_VOLUMES_AGENTS+
        if (is_int_tube && iv_enabled()) {
            // Project onto the linear fluorescent tube segment so skin SSS wrap, cloth Charlie sheen,
            // and hair highlights respond smoothly along full overhead station/store practicals.
            let t_axis = select(vec3<f32>(0.0, 0.0, 1.0), iv_tube_axis(iv_pl.inv_basis, li.cos_outer), iv_pl.weight > 0.01);
            let half_len = clamp(li.size, 0.06, 2.5);
            let proj = clamp(dot(-d_raw, t_axis), -half_len, half_len);
            d = d_raw + t_axis * proj;
        }
// sf:end
        let dist = max(length(d), 1e-3);
        let l = d / dist;
        let nl = dot(n, l);
        if (nl <= reach || (nl <= 0.0 && cls != PP_SKIN)) {
            continue;
        }
        var e = 0.0;
        if (is_int_tube) {
            let ca = dot(-l, li.dir);
            if (ca <= li.cos_outer) {
                continue;
            }
            let r2 = d2_center / (r_max * r_max);
            let w = clamp(1.0 - r2 * r2, 0.0, 1.0);
            let w2 = w * w;
            if (w2 < 0.015) {
                continue;
            }
            let d2_tube = max(dot(d, d) + 0.06, 0.16);
            e = li.intensity * smoothstep(li.cos_outer, li.cos_inner, ca) * w2 / d2_tube;
            if (LS_SHADER && li.pad >= 1.0) {
                e = e * g.s.ao * ls_light_visibility(u32(li.pad) - 1u, world, g.n);
            } else {
                e = e * mix(1.0, g.s.ao, 0.68);
            }
            let cap_e = 6.0 / max(look.key.w, 0.20);
            e = min(e, cap_e);
        } else {
            e = pl_shape(li, l, dist, cine);
            if (e <= 0.0) {
                continue;
            }
            if (LS_SHADER && li.pad >= 1.0) {
                e = e * ls_light_visibility(u32(li.pad) - 1u, world, g.n);
            }
        }
        if (e <= 0.0) {
            continue;
        }
// sf:INTERIOR_VOLUMES_AGENTS+
        if (!iv_receives_lamp(receiver, li.pos, is_int_tube)) {
            continue;
        }
// sf:end
        out = out + pp_lobes(g, cls, l, nl, li.color * e);
    }
    var fog_keep = 1.0 - lk_fog_out;
// sf:INTERIOR_VOLUMES_AGENTS+
    if (iv_enabled() && (iv_pl.flags & IV_DEPTH_HAZE) != 0u && iv_pl.haze_params.w > 0.0 && iv_pl.weight > 0.01) {
        let iv_dist = length(world - look.cam_pos.xyz);
        let iv_h = clamp((1.0 - exp(-iv_dist * iv_pl.haze_params.w)) * iv_pl.weight, 0.0, 0.72);
        fog_keep = fog_keep * (1.0 - iv_h);
    }
// sf:end
    return out * fog_keep;
}

// ---- the ground's light on a person (`--people-bounce`; agents.rs `SF_PEOPLE_BOUNCE`) ----
// The rig lights the lower half of every surface's world with its ground
// lobe (look.hemi_ground, and with the ground bounce the sunlit open ground's
// exitance, ambient.wgsl `amb_bounce`): one colour for every street at every
// hour, nothing from the street lamps. A person stands a metre or two over the
// very ground the camera sees round their feet, so that ground's radiance L
// is measured there instead: the previous frame (sky_prev, the scene's
// radiance before exposure) read at a ring of points on the ground round the
// feet (`PB_RING_M`, `PB_SAMPLES` of them), each kept only where the previous
// frame's depth (lk_ao_z) shows that ground and not a body or car in front of
// it, and the rig's ground term is replaced by a uniform lower half-space of
// that radiance: irradiance pi L (1 - n.y) / 2 (the view factor of an infinite
// plane below), weighted by the share of the ring found. A lamp's pool lights
// a person from below at night, a sunlit street warms their underside by
// day, a shaded alley's dark paving gives them little.
const PB_RING_M: f32 = 0.9;
const PB_SAMPLES: u32 = 6u;
// how far the depth found may stand from the ring point's (m, and per m of distance)
const PB_DEPTH_TOL: vec2<f32> = vec2<f32>(0.2, 0.02);

// (radiance, share of the ring found) round the ground point `foot`.
fn pb_ground(foot: vec3<f32>) -> vec4<f32> {
    if (look.ao_params.x < 0.5 || frame.copy_step.z > 0.5) {
        return vec4<f32>(0.0);
    }
// sf:DRS-
    let dims = vec2<i32>(textureDimensions(lk_ao_z));
// sf:DRS+
    let dims = drs_ao_dims(textureDimensions(lk_ao_z));
// sf:end
    var sum = vec3<f32>(0.0);
    var found = 0.0;
    var brightest = vec3<f32>(0.0);
    var peak = 0.0;
    var runner_up = 0.0;
    for (var k = 0u; k < PB_SAMPLES; k = k + 1u) {
        let a = (f32(k) + 0.5) * (2.0 * LK_PI / f32(PB_SAMPLES));
        let p = foot + vec3<f32>(cos(a) * PB_RING_M, 0.02, sin(a) * PB_RING_M);
        let clip = look.ao_vp * vec4<f32>(p, 1.0);
        if (clip.w <= 1e-3) {
            continue;
        }
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            continue;
        }
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        if (z <= 0.0 || abs(zr - z) > PB_DEPTH_TOL.x + PB_DEPTH_TOL.y * zr) {
            continue;
        }
        let tap = max(textureSampleLevel(sky_prev, lk_ao_samp, uv, 0.0).rgb, vec3<f32>(0.0));
        let luminance = dot(tap, vec3<f32>(0.2126, 0.7152, 0.0722));
        runner_up = max(runner_up, min(peak, luminance));
        if (luminance > peak) {
            peak = luminance;
            brightest = tap;
        }
        sum += tap;
        found = found + 1.0;
    }
    if (found < 1.0) {
        return vec4<f32>(0.0);
    }
    // A single reflected lamp is a poor estimate of diffuse irradiance. Limit
    // that tap to its brightest neighbour, preserving uniform light at any exposure.
    if (found >= 3.0 && peak > 0.0) {
        sum -= brightest * (1.0 - runner_up / peak);
    }
    return vec4<f32>(sum / found, found / f32(PB_SAMPLES));
}

// What the measured ground adds to a person's fragment (outgoing radiance,
// before the fog; may be negative where the ground is darker than the rig's).
fn pb_person(g: AgSurf, world: vec3<f32>, foot: vec3<f32>) -> vec3<f32> {
    var iv_pb_keep = 1.0;
// sf:INTERIOR_VOLUMES_AGENTS+
    if (iv_enabled()) {
        // Inside sky-sealed interior volumes `look_light` already replaced the outdoor ground lobe
        // with `iv.ambient_floor`, so skip subtracting outdoor `look.hemi_ground` here.
        iv_pb_keep = 1.0 - iv_eval(world).seal_sky;
        if (iv_pb_keep <= 0.005) {
            return vec3<f32>(0.0);
        }
    }
// sf:end
    let lg = pb_ground(foot);
    if (lg.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n = g.s.n;
    let lower = 0.5 - 0.5 * n.y;
    var rig = look.hemi_ground.xyz * lower;
    if (AMB_SHADER_LEVELS > 0u && amb_on() && any(look.lx[0].yzw > vec3<f32>(0.0))) {
        let ground = amb_ground(world, g.n);
        let trans = sky_cloud_transmittance(world);
        var reflected = amb_bounce(ground, n, trans);
// sf:SKY_TRANSPORT+
        reflected = amb_day_return(ground, n, trans, reflected);
// sf:end
        rig += reflected;
    }
// sf:SKY_TRANSPORT+
    // The foot sample replaces the combined sky-lit ground and sun return.
    rig += amb_day_kept * amb_day_weight();
// sf:end
    let measured = LK_PI * lg.rgb * lower;
    let diffuse = g.s.albedo * (1.0 - g.s.metal);
    let f0 = mix(vec3<f32>(0.04), g.s.albedo, g.s.metal);
    let dfg = lk_dfg(max(dot(n, g.v), 1e-4), g.s.rough);
    let fss = f0 * dfg.x + vec3<f32>(dfg.y);
    var ao = g.s.ao;
    if (frame.copy_step.z < 0.5) {
        ao = ao * ao_multi_bounce(ao_fetch(world).a);
    }
    return (measured - rig) * lg.w * iv_pb_keep * diffuse / LK_PI * (vec3<f32>(1.0) - fss) * ao;
}

// An umbrella's canopy (eo-agents props.rs `UMBRELLA_CLIP`): of a rainy crowd
// three in five black or navy, the rest red, clear, patterned, green and beige.
fn ag_canopy(kind: u32, p: vec3<f32>, base: vec3<f32>) -> vec3<f32> {
    switch (kind) {
        case 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u: { return vec3<f32>(0.018, 0.018, 0.02); }
        case 8u, 9u, 10u, 11u: { return base; }
        case 12u, 13u: { return vec3<f32>(0.3, 0.025, 0.02); }
        case 14u, 15u: { return vec3<f32>(0.4, 0.43, 0.45); }
        case 16u: { return select(vec3<f32>(0.05, 0.05, 0.06), vec3<f32>(0.45, 0.42, 0.35), fract(atan2(p.z, p.x) * 1.2732395) < 0.5); }
        case 17u, 18u: { return vec3<f32>(0.03, 0.12, 0.06); }
        default: { return vec3<f32>(0.34, 0.27, 0.17); }
    }
}

fn ag_patch(p: vec2<f32>) -> f32 {
    return fract(sin(dot(floor(p), vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

// The painted bird is a blue-bar; the other forms of a city flock are made from
// it. `code` 0: as painted.
fn ag_plumage(base: vec3<f32>, uv: vec2<f32>, code: u32) -> vec3<f32> {
    if (code == 0u) {
        return base;
    }
    let tone = 0.85 + 0.3 * f32((code >> 4u) & 255u) / 255.0;
    let seed = vec2<f32>(f32((code >> 4u) & 15u), f32((code >> 8u) & 15u)) * 7.0;
    let lum = dot(base, vec3<f32>(0.2126, 0.7152, 0.0722));
    var c = base;
    switch (code & 15u) {
        case 2u: { c = base * select(1.0, 0.35, ag_patch(uv * 70.0 + seed) > 0.55); }
        case 3u: { c = base * 0.3; }
        case 4u: { c = mix(base, lum * vec3<f32>(1.5, 0.75, 0.5), 0.85); }
        case 5u: { c = mix(base, vec3<f32>(0.65, 0.63, 0.6), step(0.6, ag_patch(uv * 9.0 + seed))); }
        default: {}
    }
    return c * tone;
}

// (`--people-surface`, people_surface.rs) Rain on the crowd: what faces the
// sky (shoulders, hat, the top of the head) darkens and takes a gloss.
const SF_PEOPLE_WET: bool = false;

// (`--animal-coats`, animal_coats.rs) Fur and feathers: never a mirror or a
// metal (only the eye's and nose's near-black texels keep some gloss), a warm
// coat toward fawn (its own hue, not the sun's: linear about 0.35 0.22 0.12),
// blue-grey feathers toward grey and no paler than 0.40, and a weak soft sheen
// at grazing angles.
const SF_ANIMAL_COATS: bool = false;
fn ag_animal_coat(s: ptr<function, Surface>, nv: f32) {
    let w = vec3<f32>(0.2126, 0.7152, 0.0722);
    var c = (*s).albedo;
    let lum = dot(c, w);
    if (c.r > c.g && c.g > c.b) {
        c *= mix(vec3<f32>(1.0), vec3<f32>(1.0, 1.17, 1.42), smoothstep(0.01, 0.06, lum));
    } else if (c.b > c.g && c.g > c.r) {
        c = mix(c, lum * vec3<f32>(0.955, 1.0, 1.07), 0.7);
        c *= min(1.0, 0.40 / max(dot(c, w), 0.001));
    }
    let graze = 1.0 - clamp(nv, 0.0, 1.0);
    (*s).albedo = c * (1.0 + 0.3 * graze * graze * graze);
    (*s).rough = max((*s).rough, mix(0.5, 0.82, smoothstep(0.004, 0.02, lum)));
    (*s).metal = 0.0;
}

// Every agent but those in a tunnel's bore: the city's light rig (look_light.wgsl).
// (`--soft-shadows`, look_light.wgsl `lk_sun_pre`) the sun's visibility at the
// fragment's geometric normal (as ag_surface takes it), looked up before the shading.
fn ag_sun_pre(in: AgOut) {
    let a = ag_agents[in.agent];
    let dn = cross(ag_step(dpdx(in.local), a), ag_step(dpdy(in.local), a));
    var n = in.normal;
    if ((ag.misc.z & 32u) != 0u) {
        if (dot(dn, dn) > 1e-12) {
            n = dn;
        } else if (dot(n, n) < 1e-8) {
            n = vec3<f32>(0.0, 1.0, 0.0);
        }
    } else if (dot(n, n) < 1e-8) {
        n = dn;
    }
    n = normalize(n);
    if (dot(n, frame.cam_pos.xyz - in.world) < 0.0) {
        n = -n;
    }
    lk_sun_pre = lk_shadow(in.world, n);
}

// (`SF_AAA_BRDF`) Seamless hemi-octahedral UV matching sky_clouds.wgsl / look_light.wgsl.
fn ag_aaa_hemi_oct(d: vec3<f32>) -> vec2<f32> {
    let du = normalize(vec3<f32>(d.x, max(d.y, 0.004), d.z));
    let p = du.xz / max(abs(du.x) + abs(du.y) + abs(du.z), 1e-5);
    return vec2<f32>(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}

// (`SF_AAA_BRDF`) Lean polynomial night midnight-indigo sky + storefront reflection tint
// (zero trig/exp/ambient-volume inlining so `agent-opaque` stays well under Metal's IR cap).
fn ag_aaa_night_refl(r: vec3<f32>, world: vec3<f32>, night_w: f32) -> vec3<f32> {
    let inv_ex = 1.0 / max(look.key.w, 0.22);
    let indigo = vec3<f32>(0.010, 0.024, 0.072) * (0.45 + 0.55 * smoothstep(-0.04, 0.55, r.y));
    let hz = max(1.0 - r.y * r.y * 9.0, 0.0) * clamp(skyu.night.x, 0.0, 1.0);
    let sw = fract(r.x * 1.3 + r.z * 0.9 + (world.x + world.z) * 0.012);
    let warm_w = 1.0 - abs(sw * 2.0 - 1.0);
    let urban = (vec3<f32>(0.115, 0.066, 0.024) * (0.35 + 0.65 * warm_w)
        + vec3<f32>(0.046, 0.078, 0.122) * (1.0 - 0.65 * warm_w)) * (hz * 0.65);
    return (indigo + urban) * (night_w * inv_ex);
}

// (`SF_AAA_BRDF`) Lean volumetric cloud + sky-dome environment for automotive windshields
// (avoids re-inlining full Preetham sky / SH9 / ambient-volume inside `agent-opaque`).
fn ag_aaa_glass_env(r: vec3<f32>, rough: f32) -> vec3<f32> {
    let up = normalize(vec3<f32>(r.x, max(r.y, 0.008), r.z) + vec3<f32>(1e-5, 0.0, 0.0));
    // (the sky as it is drawn, by day: the dome's two colours put a deep blue in every raked pane)
    var sky = lk_sky_spec(up, lk_js_dome(up));
    if (SF_AAA_CLOUD_REFL && sky_vol_clouds_on(skyu.cirrus) && sky_on(skyu.flags.x, SKY_CLOUDS) && skyu.cloud0.z > 0.0) {
        let mip = clamp((rough - 0.03) * 6.0, 0.0, 3.0);
        let cr = textureSampleLevel(lk_cloud_refl, lk_ao_samp, ag_aaa_hemi_oct(up), mip);
        let comp = sky * (1.0 - clamp(cr.a, 0.0, 1.0)) + max(cr.rgb, vec3<f32>(0.0));
        sky = comp * min(1.0, (lk_luma(sky) * 7.5 + 1e-4) / max(lk_luma(comp), 1e-6));
    }
    let env_i = sky_w2_env(mix(look.ambient.w * look.env_class.y, 1.0, lk_phys()));
    let below = look.hemi_ground.xyz * (0.28 / LK_PI);
// sf:ENCLOSED_LIGHT+
    // Car and train glazing and eyes all sample this dome after look_light.
    return mix(below, sky, smoothstep(-0.04, 0.04, r.y)) * env_i * lk_outdoor_visibility;
// sf:ENCLOSED_LIGHT-
    return mix(below, sky, smoothstep(-0.04, 0.04, r.y)) * env_i;
// sf:end
}

fn ag_shade(in: AgOut) -> vec4<f32> {
    let c = ag_shade_all(in);
    if (ag_hole) {
        discard;
    }
// sf:SHARED_CITY_VT+
    // Blended glass can sample the atlas, but never requests a page.
    if ((ag_selected.flags & F_BLEND) == 0u) { vt_commit(); }
// sf:end
    return c;
}

fn ag_shade_all(in: AgOut) -> vec4<f32> {
    // (`ao_fetch`) read last frame's occlusion where this car was then, its travel as the velocity pass's.
    let ta = ag_agents[in.agent];
    let still = ag_models[ta.model].skeleton == AG_RAIL && (ta.clip & 255u) != 1u;
    ao_travel = ag_rotate(ta.rot, vec3<f32>(0.0, 0.0, 1.0)) * select(ta.speed, 0.0, still) * skyu.taa.w;
    if (LK_SUN_PRE) {
        ag_sun_pre(in); // (`--soft-shadows`) the penumbra first, where little else is live (look_light.wgsl `lk_sun_pre`)
    }
    if (AMB_OL_PRE) {
        amb_ol_pre(); // (`--occluder-light`) what hides the sky's light first too (ambient.wgsl)
    }
    let cd = ag_car_derivs(in); // (`--car-materials`) in uniform control flow; nothing without it
    var g = ag_surface(in, false);
    // (`SF_AAA_BRDF`) derivatives in uniform control flow for specular AA on curved vehicle panels.
    let aaa_dn_x = dpdx(g.n);
    let aaa_dn_y = dpdy(g.n);
    let aaa_dn = dot(aaa_dn_x, aaa_dn_x) + dot(aaa_dn_y, aaa_dn_y);
    let ag_dx = dpdx(in.world);
    let ag_dy = dpdy(in.world);
    var ag_npc_fw = 0.0;
    if (SF_NPC_REALISM) {
        ag_npc_fw = max(length(ag_dx), length(ag_dy));
    }
// sf:EDGE_ROUND_ALL|ORGANIC_WARP_ALL+
    let gp_ag_fw = max(length(dpdx(in.local)), length(dpdy(in.local)));
// sf:end
    let rail_agent = ag_agents[in.agent];
    let rail = AG_HAS_RAIL && ag_models[rail_agent.model].skeleton == AG_RAIL;
    // (`--true-sources`) the share of the bore's light: 1 between stations, 0 in one
    var ts_bore = 0.0;
    if (rail && TRUE_SOURCES && rail_agent.anim > 0.0) {
        ts_bore = 1.0 - saturate(rail_agent.anim - 1.0);
    }
    if (rail) {
        if (rail_agent.anim > 0.0 && !TRUE_SOURCES) {
            if (ag_rail_lit()) {
                return ag_rail_platform(g,rail_agent,in.local,in.world,aaa_dn);
            }
            return ag_rail_indoor(g,rail_agent,in.local,in.world,aaa_dn);
        }
        // Above ground the same daylight, wet-weather reflections and
        // environment lighting as the rest of the city.
        if (g.m.params.w == 7.0) {
            sky_coat = 1.0;
            sky_coat_rough = 0.09;
        }
        if (ag_rail_lit() && (rail_agent.clip & 255u) == 1u) {
            // Reuse the city's wet and dry clearcoat, sky and screen reflections.
            // The steel shell shelters the saloon even at an open-air stop.
            let paint = g.m.params.w == 7.0;
            let glass = ag_fam_glass(g.m.flags);
            if (paint || glass) {
                sky_coat_env = 1.0;
                sky_coat_rough = sqrt(clamp(g.s.rough*g.s.rough*0.17+0.12*aaa_dn,0.0025,0.15));
                if (glass) {
                    if (!ag_rail_layered()) {
                        g.m.thin_absorption = mix(0.52,0.76,saturate(g.s.alpha));
                    } else {
                        g.s.rough = min(0.46,sqrt(g.s.rough*g.s.rough+0.12*aaa_dn));
                    }
                }
            } else if (g.m.params.w >= 10. && g.m.params.w <= 12.) {
                if (ag_rail_layered() && (rail_agent.clip & 512u) != 0u) {
                    // The same diffusers stay lit after leaving the tunnel.
                    // Add soft daylight through the two window bands instead
                    // of letting full outdoor sun reach a seat through the roof.
                    return ag_rail_platform(g,rail_agent,in.local,in.world,aaa_dn);
                }
                if (!TRUE_SOURCES) {
                    g.s.albedo *= 0.54;
                    g.m.emissive = vec4f(g.m.emissive.rgb+g.s.ao*g.s.albedo*vec3f(0.18,0.17,0.15),0.);
                }
            }
        }
    }
    // (SF_PLAYER_CONTACT false: no patch is drawn, and the test compiled out; look.rs `ShaderFeatures`)
    if (SF_PLAYER_CONTACT && (g.m.flags & AG_M_CONTACT) != 0u) {
        return ag_contact(in, ag_agents[in.agent]);
    }
    if (SF_LANDMARK_ACCESS) {
        // in a landmark deck's room, the room's sky (landmarks_deck.wgsl).
        g.s.ao = g.s.ao * deck_room_vis(in.world);
    }
    let ag_role = (g.m.flags >> AG_ROLE_SHIFT) & 15u;
    let ag_is_car = !rail && ag_pipe_cars() && ag_models[rail_agent.model].model_class == AG_VEHICLE;
    // Layer -2 is the private coupe atlas. Other cars keep their normal finish.
    lk_coupe_finish = ag_is_car && g.m.layer == -2 && (ag.misc.z & 512u) != 0u;
    // Note: `M_ROLE_SHIFT` is only populated when `--car-materials` is enabled, whereas
    // `vehicles.rs` sets `F_GLASS` unconditionally on `VehicleGlass` and `VehicleGlassTint` alone.
    lk_coupe_lacquer = ag_is_car && g.m.layer == -2 && (g.m.flags & AG_M_PAINT) != 0u && (ag.misc.z & 1024u) != 0u;
    let coupe_cover = ag_is_car && g.m.layer == -5 && (ag.misc.z & 2048u) != 0u;
    let ag_is_window = ag_is_car && !coupe_cover && ag_fam_glass(g.m.flags) && (ag_role == 0u || ag_role == AG_ROLE_GLASS || ag_role == AG_ROLE_GLASS_TINT);
    let ag_is_lamp = AG_FAM_LAMP && (g.m.flags & (AG_M_MARKER | AG_M_TAIL | AG_M_BRAKE | AG_M_INDICATOR | AG_M_HEAD | AG_M_DRL | AG_M_REVERSE)) != 0u;
    if (SF_CINEMATIC && AG_FAM_PAINT && ag_pipe_cars() && (g.m.flags & AG_M_PAINT) != 0u && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
        let grime = clamp((g.s.rough - materials[in.material].params.x) / 0.4, 0.0, 1.0);
        sky_coat = 1.0;
        sky_coat_rough = mix(AG_CINE_COAT_ROUGH, AG_CINE_COAT_GRIME_ROUGH, grime);
        if (SF_AAA_BRDF && !SF_REF_LOOKDEV) {
            // Crisp polished automotive lacquer clearcoat (`0.028..0.065`) with tight
            // Tokuyoshi-Kaplanyan specular AA so vehicle bodies reflect bridges, sky,
            // blue glass canopies, and streetlights crisply without night fireflies.
            let graz = pow(1.0 - max(dot(g.n, g.v), 0.0), 3.0);
            let cr_base = max(sky_coat_rough, mix(0.028, 0.065, graz));
            sky_coat_rough = sqrt(min(cr_base * cr_base + min(0.30 * aaa_dn, 0.07), 1.0));
            g.s.rough = sqrt(min(g.s.rough * g.s.rough + min(0.36 * aaa_dn, 0.11), 1.0));
        } else if (SF_AAA_BRDF && SF_REF_LOOKDEV) {
            // (`--ref-lookdev`) Keep true mirror-gloss automotive clearcoat with tight normal-variance AA.
            let cr_base = max(sky_coat_rough, 0.032);
            sky_coat_rough = sqrt(min(cr_base * cr_base + min(0.28 * aaa_dn, 0.06), 1.0));
            g.s.rough = sqrt(min(g.s.rough * g.s.rough + min(0.35 * aaa_dn, 0.10), 1.0));
        }
    }
    if (SF_RAIN_BEADS && AG_FAM_PAINT && ag_pipe_cars() && (g.m.flags & AG_M_PAINT) != 0u && sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.15) {
        let bead = ag_rain_bead(in.local, g.n, length(in.world - look.cam_pos.xyz), skyu.wet.x);
        g.n = bead.xyz;
        g.s.albedo *= 1.0 - 0.12 * bead.w;
        sky_coat = max(sky_coat, bead.w);
        sky_coat_rough = mix(sky_coat_rough, 0.03, bead.w);
    }
    // (`--car-materials`) the cars' own materials and lamps: the surface and
    // its coat set before the one look_light, the glass's reflection after.
// sf:CAR_GLASS-
    var car = AgCar(0u, false, vec3<f32>(0.0), 0u, 0.0, vec4<f32>(0.0));
// sf:CAR_GLASS+
    var car = AgCar(0u, false, vec3<f32>(0.0), 0u, 0.0, vec4<f32>(0.0), 1.0);
// sf:end
    let car_on = ag_car_on() && !rail;
    if (coupe_cover) {
        // A single thin dielectric surface over the separate lamp internals.
        // Keep the reflection neutral. Only the transmitted light passes
        // through the red tint, which is stronger on a longer grazing path.
        let shell = ag_selected;
        let ruby = shell.base.r > shell.base.b;
        let nv = saturate(dot(g.n, g.v));
        let path = inverseSqrt(1. - 0.4 * (1. - nv * nv));
        g.m.flags |= F_GLASS | F_THIN_GLASS;
        g.m.thin_absorption = shell.base.a * select(0.34, 1.2, ruby) * path;
        g.s.albedo = vec3f(0.);
        g.s.metal = 0.;
        g.s.n = g.n;
        g.s.rough = ag_car_aa(shell.params.x, cd.dn);
        sky_coat = 1.;
        sky_coat_rough = g.s.rough;
        car.glass = true;
        car.far = 1u;
        car.far_rough = g.s.rough;
    } else if (car_on) {
        car = ag_car_prepare(&g, in, cd);
    } else if (SF_AAA_BRDF && ag_is_window) {
        // Replace frosted matte-grey GLB windshield albedo (`VehicleGlass` [0.55, 0.58, 0.58])
        // with glossy tinted automotive glass reflecting live sky, clouds, and street lamps.
        let is_tint = (ag_role == AG_ROLE_GLASS_TINT) || (materials[in.material].base.r < 0.10);
        g.s.albedo = vec3<f32>(0.0);
        g.s.metal = 0.0;
        g.s.rough = sqrt(min(0.042 * 0.042 + min(0.5 * aaa_dn, 0.10), 1.0));
        g.m.flags = g.m.flags | F_THIN_GLASS;
        g.m.thin_absorption = select(select(0.68, 0.84, is_tint), g.m.thin_absorption, g.m.thin_absorption > 0.0);
        sky_coat = 1.0;
        sky_coat_rough = g.s.rough;
    }
    // CAR_WEAR_SURFACE
// sf:CAR_WHEEL_MASTER+
    // (`--car-wheel-master`) the tyre's role back after CM3's age layer (above; a select, no
    // branch: `ag_cp_settle`)
    g.m.flags = select(g.m.flags, (g.m.flags & ~(15u << AG_ROLE_SHIFT)) | (AG_ROLE_TYRE << AG_ROLE_SHIFT), ag_cm7_bloom_guard);
    ag_cm7_bloom_guard = false;
// sf:end
    // CAR_DECALS_SURFACE
    // CAR_DAMAGE_SURFACE
// sf:CAR_PAINT_DRAW+
    ag_cp_settle(&g);
// sf:end
    // (`--people-shading`) a person's skin, cloth and hair; compiled out without it.
    let is_person_model = ag_pipe_people() && ag_models[ag_agents[in.agent].model].model_class == AG_PERSON;
    let is_person = is_person_model && (g.m.flags & AG_M_ATLAS) != 0u; // (`AG_PIPE`)
    // Use the same material class for key visibility, the key and local lamps.
    var person_class = PP_NONE;
    var person_vrole = 0u;
    if (is_person && (SF_PEOPLE_SHADING || SF_PEOPLE_LAMPS || SF_NPC_REALISM)) {
        person_vrole = person_material_role(g.m.flags);
        if (person_vrole == 0u) {
            person_vrole = ag_person_vrole(in);
        }
        person_class = PP_CLASS_BY_ROLE[person_vrole];
    }
    // Subway riders outside Embarcadero's light volume, or in a moving
    // carriage, travel under the fittings of their own bay.
    let subway_rider = AG_HAS_RAIL && is_person_model && (rail_agent.steer == -3. || rail_agent.steer == -4.);
    if (subway_rider && TRUE_SOURCES && in.world.y < -2.5) {
        ts_bore = 1.0;
// sf:INTERIOR_VOLUMES_AGENTS+
        if (ag_iv_active()) {
            ts_bore = 1.0 - saturate(iv_eval(in.world).weight);
        }
// sf:end
    }
    if (subway_rider && !TRUE_SOURCES) {
        // (`--station-rider-light`, natural_sky.rs) a rider waiting inside a station's light
        // volume is lit by it, as anyone else standing there
        var in_hall = false;
// sf:INTERIOR_VOLUMES_AGENTS+
        if (skyu.extra.x > 0.0 && rail_agent.steer == -4. && ag_iv_active()) {
            in_hall = iv_eval(in.world).weight > 0.5;
        }
// sf:end
        if (!in_hall) {
            let rider = ag_rail_rider(g,rail_agent,in.world,person_class);
            return vec4<f32>(ag_station_person(rider.rgb, in.world.y), rider.a);
        }
    }
    // Universal grounded shoe-sole contact AO under unified InteriorVolume lighting.
    if (ag_iv_active() && is_person_model) {
        let h_foot = max(in.world.y - ag_agents[in.agent].pos.y, 0.0);
        g.s.ao = g.s.ao * mix(0.58, 1.0, smoothstep(0.0, 0.22, h_foot));
    }
// sf:CAR_DAY_GLASS|SEATED_LIGHT+
    // (`--car-day-glass`, `--seated-light`) lit at the end, by how far inside a car they are
    let reaching = ag_reaching(rail_agent, in.local);
    let in_cabin = select(0.0, max(ag_within(rail_agent), reaching), is_person_model);
// sf:end
    if (SF_NPC_REALISM && is_person_model) {
        pp_npc_realism_prepare(&g, in, ag_agents[in.agent], person_class, person_vrole, ag_npc_fw);
    }
    if (SF_PEOPLE_WET && is_person_model && sky_on(skyu.flags.x, SKY_WET)) {
        let soak = smoothstep(0.1, 0.5, skyu.wet.x) * smoothstep(0.15, 0.85, g.n.y);
        g.s.albedo *= 1.0 - 0.3 * soak;
        g.s.rough = mix(g.s.rough, 0.32, soak);
    }
    let person = (SF_PEOPLE_SHADING || SF_NPC_REALISM) && is_person;
    // FITTED_SKIN_VISIBILITY
    var fitted_eye = false;
    // FITTED_SURFACE
    if (person && person_class == PP_SKIN && !(SF_NPC_REALISM && (person_vrole == 4u || person_vrole == 5u))) {
        lk_vis_wrap = PP_SKIN_WRAP_REACH; // the key's visibility past the terminator, for the band's tail
    }
// sf:CAR_SIGNALS+
    if (SF_CAR_SIGNALS && ag_car_signals_on() && ag_is_car) {
        g.m.emissive = vec4<f32>(g.m.emissive.rgb + ag_sig_emissive(g.n, in.local, in.agent), 0.0);
// sf:CAR_SIGNALS&CAR_LAMP_MASTER+
        g.m.emissive = vec4<f32>(g.m.emissive.rgb + ag_lm_warn(in.agent, materials[in.material].flags, in.local, g.v), 0.0);
// sf:CAR_SIGNALS+
        let inc = ag_sig_incident(g.s.albedo, g.s.rough, g.n, in.local, in.agent, ag_is_window);
        g.s.albedo = inc.rgb;
        g.s.rough = inc.a;
    }
// sf:end
    let coat_atten_aaa = select(1.0, 1.0 - sky_coat * (0.04 + 0.96 * pow(1.0 - max(dot(g.n, g.v), 1e-4), 5.0)), SKY_CINE_FULL && sky_coat > 0.0);
    // AG_CAR_RT_TRACE (`--car-rt`: agents.rs `car_rt_source` splices the cars' traced reflections in here, in their own pipelines only)
    let stable_sh = (ag.misc.z & 32u) != 0u;
    // All tagged paint uses the continuous panel normal and the shared
    // two-hemisphere horizon filter, including newly exported vehicles.
    if (ag_is_car && g.m.layer != -2 && (g.m.params.w == -1. || (g.m.params.w == -8. && g.m.rough_flatten < 0.))) {
        lk_coupe_finish = true;
        lk_coupe_lacquer = true;
    }
    let sh_ng = select(g.n, g.ng, stable_sh && !lk_coupe_finish && !lk_coupe_lacquer);
// sf:EDGE_ROUND_ALL|ORGANIC_WARP_ALL+
    if (!(person && person_class == PP_SKIN)) {
        let gp_dist = length(look.cam_pos.xyz - in.world);
        let gp_curv = length(aaa_dn_x) + length(aaa_dn_y);
        let gp_glass = ag_is_window || ag_fam_glass(g.m.flags);
        let gp_seed = fract(f32(in.agent) * 0.6180339);
// sf:EDGE_ROUND_ALL+
        let gp_er = geom_edge_round(
            g.s.n, g.s.albedo, g.s.rough, g.s.ao, sh_ng, in.world,
            vec3<f32>(0.0), vec3<f32>(0.0), gp_ag_fw, gp_curv, gp_dist,
            false, gp_glass, false,
        );
        g.s.n = gp_er.n;
        g.s.albedo = gp_er.albedo;
        g.s.rough = gp_er.rough;
        g.s.ao = gp_er.ao;
// sf:EDGE_ROUND_ALL|ORGANIC_WARP_ALL+
// sf:ORGANIC_WARP_ALL+
        // Trowel and stud bow of walls, not pressed car panels: on a 12 m side it bent
        // the reflected facades into S waves.
        if (!ag_is_car) {
            let gp_ow = geom_organic_warp(
                g.s.n, g.s.albedo, g.s.rough, g.s.ao, sh_ng, in.world,
                gp_ag_fw, gp_dist, gp_glass, false, false, gp_seed,
            );
            g.s.n = gp_ow.n;
            g.s.albedo = gp_ow.albedo;
            g.s.rough = gp_ow.rough;
            g.s.ao = gp_ow.ao;
        }
// sf:EDGE_ROUND_ALL|ORGANIC_WARP_ALL+
    }
// sf:end
// sf:!CAR_SIGNALS|!CAR_LAMP_MASTER+
    if (ag_is_car) {
        g.m.emissive = vec4<f32>(g.m.emissive.rgb + ag_warn_emit(in.agent, materials[in.material].flags, in.local.x), g.m.emissive.w);
    }
// sf:end
    // An additive guide contributes radiance on top of its housing, without
    // changing either the housing's alpha or the lamp controller's state.
    var guide = vec3f(0.);
    if (ag_is_car && g.m.params.w == -10.) {
        guide = g.m.emissive.rgb;
        g.m.emissive = vec4f(0.);
    }
    lk_no_contact_shadow = ag_is_car && stable_sh;
    // (`--people-city-light`) past the frame's lamp lights the ground takes the
    // lamp map's pools (draw.wgsl); so does a person standing on it.
    var far_pool = vec3<f32>(0.0);
    if (SF_PEOPLE_CITY_LIGHT && is_person_model) {
        far_pool = lk_far_street_light(in.world, frame.cam_pos.xyz);
        // the city's own night weight (look_light.wgsl `night_b`); none indoors
        lk_person_night_cap = max(clamp(look.rooms_env.x, 0.0, 1.0), smoothstep(0.25, 0.75, skyu.night.z)) * (1.0 - smoothstep(-0.01, 0.08, look.sun.y));
// sf:INTERIOR_VOLUMES_AGENTS+
        if (ag_iv_active()) {
            lk_person_night_cap *= 1.0 - iv_eval(in.world).seal_sky;
        }
// sf:end
    }
    // a rock pigeon's own plumage (eo-agents feed.rs `bird_look`)
    if (ag_models[rail_agent.model].model_class == AG_CREATURE) {
        if (SF_ANIMAL_COATS) {
            var coat = g.s;
            ag_animal_coat(&coat, dot(coat.n, g.v));
            g.s = coat;
        }
        g.s.albedo = ag_plumage(g.s.albedo, in.uv, ~rail_agent.color & 0x00ffffffu);
    }
    if ((rail_agent.clip & 0x00ff0000u) == 0x00ab0000u && in.local.y > 0.55) {
        g.s.albedo = ag_canopy(rail_agent.clip & 31u, in.local, g.s.albedo);
    }
// sf:CAR_DAY_GLASS+
    sky_silvered = ag_silver.x > 0.0;
    if (OP_ON && sky_silvered) {
        op_front = dot(in.normal, g.v) >= 0.;
        let wing = select(2u, 1u, in.local.x >= 0.);
        op_uv = in.uv;
        op_car = vec2u(in.agent + 1u, select(wing, 3u, in.glass_pane == 8u));
        let row = op_at(in.world, 0u, op_car, false);
        if (row != 0u) {
            let refl = op_load(row + 2u).z;
            let tint = op_load(row + 3u).xyz;
            if (refl >= 0.) { ag_silver = vec3f(refl); }
            if (tint.x >= 0.) { ag_silver *= tint; }
            if (!op_reflects(row, op_front)) { ag_silver = vec3f(0.); }
        }
    }
    // Measure each part's view of the windows before either lamp schedule.
    // A mirror keeps the street it shows.
    if (car_on && ag_dg_in > 0.0 && car.cg >= 0.0 && car.role != AG_ROLE_CHROME && car.role != AG_ROLE_REFLECTOR) {
        let a = ag_agents[in.agent];
        ag_dg_vis = ag_dg_windows(in.local, normalize(ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), g.s.n)), a.model);
        if (ag_leaf_open(a)) {
            ag_dg_vis = min(ag_dg_vis + ag_dg_doorway(in.local, a.model), 0.55);
        }
        let at = ag_dg_at(vec2<f32>(car.cg, ag_dg_sun), ag_dg_in, ag_dg_vis);
        car.cg = at.x;
        ag_dg_sun = at.y;
    }
    let under_lid = car_on && car.role != AG_ROLE_TYRE && ag_leaf_open(ag_agents[in.agent]) && ag_under_lid(in.local, ag_agents[in.agent].model);
    let cg_in = ag_dg_kept(car.cg);
    // The seat lift and the minimum light through the windows act on
    // the panel's final light. A deferred lamp would miss both.
    var from_seat = 0.0;
    if (car_on && cg_in > 0.0) {
        from_seat = ag_cg_eye_near(ag_agents[in.agent]);
    }
    let seat_day = ag_dg_seat_day() * from_seat;
    var panel_gain = 1.0;
    // CAR_DIFFUSE_GAIN
    if (car_on && (ag_dg_in > 0.0 || under_lid)) {
        ag_dg_lamp = ag_dg_car_lamp(car.cg, under_lid || panel_gain == 0.0);
    }
// sf:CAR_DAY_GLASS|SEATED_LIGHT+
    var share = vec2<f32>(0.0);
    if (in_cabin > 0.0) {
        share = ag_dg_seat();
        ag_dg_lamp = ag_dg_seat_lamp(in_cabin, share.x, ag_dg_seat_day());
    }
// sf:end
    var c = look_light(g.s, g.m, g.v, in.world, sh_ng, 0u);
    if (ts_bore > 0.0) {
        let bore = sx_bore_light_at(g.s, g.m, g.v, in.world, 0u, -1.0).rgb + g.m.emissive.rgb * (1.0 - look.sources.x);
        c = vec4<f32>(mix(c.rgb, bore, ts_bore), c.a);
    }
    c = vec4<f32>(c.rgb + far_pool * g.s.albedo * (1.0 - lk_fog_out), c.a);
    let pane_light = c;
    // Reflected alloy is lit by the current sky and key through the
    // wheel opening. Preserve darkness in covered spaces and at night.
    if (ag_rim_weight > 0.) {
        let env_i = sky_w2_env(mix(look.ambient.w * look.env_class.y, 1.0, lk_phys()));
        var irradiance = look.hemi_sky.xyz + look.ambient.xyz + lk_sh(vec3f(0.,1.,0.))*env_i;
// sf:ENCLOSED_LIGHT+
        irradiance *= lk_outdoor_visibility;
// sf:end
        irradiance += look.key.xyz * (lk_key_vis * max(look.key_dir.y,0.));
// sf:GARAGE_LIGHTS+
        irradiance *= gl_e_last;
// sf:end
        let lip = irradiance * (0.82/LK_PI) * g.s.ao;
        c = vec4f(c.rgb + lip*(ag_rim_weight*(1.-lk_fog_out)),c.a);
    }
    lk_no_contact_shadow = false;
    if (ag_is_car && g.m.params.w == -10.) {
        c = vec4f(c.rgb + guide * look.key.w * (1. - lk_fog_out), c.a);
    }
// sf:CAR_GLASS-
    if (ag_is_car && (g.m.params.w == -2. || g.m.params.w == -3.) && ag_is_window) {
// sf:CAR_GLASS+
    // (`--car-glass-master`) the reflection off the glass's face is the light's own colour;
    // the second face's, under the tint, is `ag_cg_pane`'s
    if (ag_is_car && (g.m.params.w == -2. || g.m.params.w == -3.) && ag_is_window && !car.glass) {
// sf:end
        let pane = ag_selected.base;
        let transmitted = mix(vec3f(1.), pane.rgb, pane.a * 0.28);
        c = vec4f(c.rgb * transmitted, c.a);
    }
    if (ag_is_window && (ag_treatment == 8u || ag_treatment == 9u)) {
        // Two air/glass boundaries with the laminate between them. The
        // interior interface is attenuated twice by the tinted layer.
        let nv = saturate(dot(g.v,g.n));
        let path = inverseSqrt(1.-0.438*(1.-nv*nv));
        let trans = pow(max(0.02,1.-ag_selected.base.a),path);
        let edge = min(min(in.uv.x,1.-in.uv.x),min(in.uv.y,1.-in.uv.y));
        let frit = 1.-smoothstep(0.004,0.019,edge);
        let band = smoothstep(0.83,0.99,in.uv.y)*ag_controls.thin_absorption;
        let surface = 1.-mix(1.-frit,0.,band);
        let internal = ag_rail_fresnel(nv)*trans*trans*select(0.45,0.18,ag_treatment==9u);
        let opacity = clamp(1.-(1.-c.a)*(1.-surface)*(1.-internal),0.02,0.99);
        let inner_light = ag_aaa_glass_env(reflect(-g.v,g.n),g.s.rough+0.03)*ag_selected.base.rgb*internal;
        c = vec4f((c.rgb*c.a + inner_light + vec3f(0.012,0.016,0.021)*surface)/opacity,opacity);
    }
    if (rail && ag_rail_layered() && (rail_agent.clip & 255u) == 1u && ag_fam_glass(g.m.flags)) {
        // The thin glass branch of look_light already corrects for the
        // framebuffer blend on traced/conserved glass. Do it once on plain raster too.
        let fog = look.fog_color.xyz*lk_fog_out;
        let spec = max(c.rgb-fog,vec3f(0.))*select(1.,c.a,(SF_GLASS_RT || SF_AAA_BRDF) && ag_fam_blend(g.m.flags));
        let r = reflect(-g.v,g.n);
        let sky = ag_aaa_glass_env(r,g.s.rough);
        let day = smoothstep(-0.03,0.18,look.sun.y);
        let f = ag_rail_fresnel(saturate(dot(g.n,g.v)));
        let cover = 1.-(1.-g.s.alpha)*(1.-f);
        let sheen = max(spec*1.36,sky*(f*day*0.58)*(1.-lk_fog_out));
        let film = g.s.albedo*(0.19+0.33*day)*(1.-lk_fog_out);
        c = vec4f(sheen/max(cover,0.04)+film+fog,cover);
    }
    // FITTED_SKIN_LIGHT
    if (car_on) {
        c = ag_car_finish(c, car, in.world, g, in.local, cd.px); // (a person comes back as it went: `ag_car_prepare` leaves them out)
    }
    if (coupe_cover) {
        // The blend pass expects straight alpha. Keep the specular energy
        // already recovered in ag_car_finish and let the red backing show.
        let fog = look.fog_color.xyz * lk_fog_out;
        let r = reflect(-g.v, g.n);
        let f = ag_rail_fresnel(saturate(dot(g.n, g.v)));
        // Only the second interface is seen through the dye. The front
        // reflection of the sky stays white even over the red rear optics.
        let tint = ag_selected.base.rgb;
        let second = select(vec3f(1.), tint * tint, tint.r > tint.b);
        let outer = f / (2. - f);
        let env = ag_aaa_glass_env(r, g.s.rough) * (g.s.ao * (1. - lk_fog_out))
            * (vec3f(outer) + (f - outer) * second);
        let a = max(c.a, 0.04);
        let reflectance = max((c.rgb - fog) * a, env);
        c = vec4f(reflectance / a + fog, a);
    }
    if (SF_AAA_BRDF && ag_is_car && !coupe_cover) {
        let night_w = max(1.0 - smoothstep(-0.04, 0.08, look.sun.y), clamp(look.rooms_env.x, 0.0, 1.0));
        let nv_v = max(dot(g.n, g.v), 1e-3);
        let fv_v = 0.05 + 0.95 * pow(1.0 - nv_v, 4.5);
        let refl_v = reflect(-g.v, g.n);
// sf:SOURCE_LIGHTING+
        var nr_v = vec3<f32>(0.0);
// sf:SOURCE_LIGHTING-
        var nr_v = select(vec3<f32>(0.0), ag_aaa_night_refl(refl_v, in.world, night_w), night_w > 0.01 && !TRUE_SOURCES);
// sf:end
// sf:ENCLOSED_LIGHT+
        nr_v = nr_v * lk_outdoor_visibility;
// sf:end
// sf:GARAGE_LIGHTS+
        nr_v = nr_v * gl_e_last;
// sf:end
        if (ag_is_window) {
            var live_env = ag_aaa_glass_env(refl_v, g.s.rough);
// sf:GARAGE_LIGHTS+
            live_env = live_env * gl_e_last;
// sf:end
            if (night_w > 0.01) {
                live_env = max(live_env, nr_v * 0.65) + nr_v * 0.55;
            }
            let lamp_cap = 3.5 / max(look.key.w, 0.15);
            let l_glint = sky_coat_lights * min(1.0, lamp_cap / max(lk_luma(sky_coat_lights), 1e-5));
            let fog_w = lk_fog_out;
            let ff_g = look.fog_color.xyz * fog_w;
            if (!car_on) {
                let base_spec = max(c.rgb - ff_g, vec3<f32>(0.0)) * select(1.0, c.a, ag_fam_blend(g.m.flags));
// sf:ENCLOSED_LIGHT+
                // The dome already includes sky visibility. Keep the local reflection in the
                // covered fraction, and add the actual lamp glint once, even in a sealed room.
                let tint_body = vec3<f32>(0.008, 0.015, 0.014) * max(lk_luma(live_env), select(0.015 * lk_outdoor_visibility, 0.0, TRUE_SOURCES));
                let reflected = live_env * fv_v * g.s.ao + base_spec * (1.0 - lk_outdoor_visibility);
                let refl_col = mix(base_spec, reflected, 0.88) + tint_body * (1.0 - fv_v) + l_glint * (1.0 - fog_w);
// sf:ENCLOSED_LIGHT-
                let tint_body = vec3<f32>(0.008, 0.015, 0.014) * max(lk_luma(live_env), select(0.015, 0.0, TRUE_SOURCES));
                let refl_col = mix(base_spec, live_env * fv_v * g.s.ao, 0.88) + tint_body * (1.0 - fv_v) + l_glint * (1.0 - fog_w);
// sf:end
                let a_g = select(clamp(max(c.a, 0.35), 0.35, 0.98), clamp(c.a, 0.04, 0.98), materials[in.material].thin_absorption > 0.0);
                c = vec4<f32>(refl_col / a_g + ff_g, a_g);
            } else if (SF_AAA_CLOUD_REFL) {
// sf:ENCLOSED_LIGHT+
                let day_g = smoothstep(0.02, 0.16, look.sun.y) * lk_outdoor_visibility;
// sf:ENCLOSED_LIGHT-
                let day_g = smoothstep(0.02, 0.16, look.sun.y);
// sf:end
                let a_g = max(c.a, 0.05);
                let live_add = (live_env * fv_v * g.s.ao) * (1.0 - fog_w) / a_g;
// sf:CAR_DAY_GLASS-
                c = vec4<f32>(mix(c.rgb, max(live_add + ff_g, c.rgb * 0.45), 0.55 * day_g), c.a);
// sf:CAR_DAY_GLASS+
                // (`--car-day-glass`) the open sky only where no ray said what the window mirrors
                c = vec4<f32>(mix(c.rgb, max(live_add + ff_g, c.rgb * 0.45), ag_dg_sky(day_g)), c.a);
// sf:end
            }
        } else if (!ag_is_lamp) {
            // Suppress stochastic `surfaces_ao` bounce fireflies at night (white cargo van in `06b`).
            if (frame.copy_step.z < 0.5 && night_w > 0.01) {
                let ao4_v = ao_fetch(in.world);
                let b_cap = mix(2.5, 0.035 / max(look.key.w, 0.15), night_w);
                let excess_b = max(ao4_v.rgb - min(ao4_v.rgb, vec3<f32>(b_cap)), vec3<f32>(0.0));
                let diff_v = g.s.albedo * (1.0 - g.s.metal);
                c = vec4<f32>(max(c.rgb - excess_b * diff_v * coat_atten_aaa * (1.0 - lk_fog_out), vec3<f32>(0.0)), c.a);
                // cl:proof if (any((excess_b > vec3f(0.)) & (c.rgb < cl_base * cl_scale))) { cl_submitted = false; }
            }
            if (night_w > 0.01 && (g.m.flags & AG_M_PAINT) != 0u) {
                let gloss_p = 1.0 - clamp(max(sky_coat_rough, 0.06) * 2.4, 0.0, 0.85);
                c = vec4<f32>(c.rgb + nr_v * (fv_v * gloss_p * g.s.ao * 0.95 * (1.0 - lk_fog_out)), c.a);
            }
            let spec_cap = mix(18.0, 5.5, night_w) / max(look.key.w, 0.15);
            let cl = lk_luma(c.rgb);
            if (cl > spec_cap) {
                // cl:proof if (any(cl_base * cl_scale > vec3f(0.))) { cl_submitted = false; }
                c = vec4<f32>(c.rgb * (spec_cap * (1.0 + 0.35 * log(cl / spec_cap)) / max(cl, 1e-5)), c.a);
            }
        }
    }
// sf:CAR_GLASS+
    // (`--car-glass-master`) a window's reflection with its second face's, or the
    // cabin's light through the glass (`ag_cg_pane`), the fog as it was; a pane gone, nothing
    // (a select, no branch: `ag_cp_settle`)
    let cg_fog = look.fog_color.xyz * ag_car_fog(in.world, g.m);
// sf:CAR_DAY_GLASS+
    let cg_direct = ag_dg_direct(g, c.rgb - cg_fog, (1.0 - ag_car_fog(in.world, g.m)) * select(vec3<f32>(1.0), ag_cf_cabin, car.fx.y > 0.0));
    let cg_sun = ag_dg_sun;
    // A capped sun estimate can contain part of the lamp. In that case
    // its contribution cannot be reported as a scaled diffuse term.
    // cl:proof if (cg_sun > 0.0 && any((cl_base * cl_scale > vec3f(0.)) & (c.rgb - cg_fog - cl_base * cl_scale < cg_direct))) { cl_submitted = false; }
// sf:end
// sf:CAR_GLASS+
    // cl:proof if (car_on) { cl_base *= max(car.cg, 0.0); }
    c = select(c, select(vec4<f32>(cg_fog + (c.rgb - cg_fog) * car.cg, c.a), vec4<f32>(0.0), car.cg < 0.0), car_on & (car.cg != 1.0));
// sf:CAR_DAY_GLASS+
    car.cg = ag_dg_traced(car.cg);
    // (`--car-openings`) with a leaf open, what lies behind it takes no ray-traced shade: the
    // rays' car is shut, so an engine bay or a boot met a lid that is not there and went black
    if (under_lid) {
        car.cg = 0.0;
    }
// sf:end
// sf:CAR_GLASS+
    // CAR_RECEIVER_KEEP
// sf:CAR_DAY_GLASS+
    c = vec4<f32>(c.rgb + cg_direct * cg_sun, c.a); // (`--car-day-glass`) the sun where it reaches into the cabin
// sf:end
    if (person && !(SF_NPC_REALISM && (person_vrole == 4u || person_vrole == 5u))) {
        c = vec4<f32>(c.rgb + pp_person(g, person_class), c.a);
    }
    // (`--people-lamps`) the lamps' skin, cloth and hair terms; compiled out without it.
    if (SF_PEOPLE_LAMPS && !SF_PEOPLE_CITY_LIGHT && is_person && !(SF_NPC_REALISM && (person_vrole == 4u || person_vrole == 5u))) {
        c = vec4<f32>(c.rgb + pl_person(g, in.world, person_class), c.a);
    }
    if (SF_NPC_REALISM && is_person_model && !fitted_eye) {
        c = vec4<f32>(c.rgb + pp_npc_realism_post(g, in, person_class, person_vrole), c.a);
    }
    // (`--people-bounce`) the ground round the feet in place of the rig's ground lobe; compiled out without it.
    if (SF_PEOPLE_BOUNCE && !SF_PEOPLE_CITY_LIGHT && is_person) {
        c = vec4<f32>(max(c.rgb + pb_person(g, in.world, ag_agents[in.agent].pos) * (1.0 - lk_fog_out), vec3<f32>(0.0)), c.a);
    }
    // Legacy hardcoded Embarcadero Station character fill: strictly gated behind `!ag_iv_active()`
    // (`--no-interior-volumes` kill-switch). When `--interior-volumes` is active, characters shade
    // directly through unified `look_light()` + `InteriorVolume` + clustered practicals + `foot_ao`.
    if (!ag_iv_active() && !TRUE_SOURCES && SF_LANDMARK_ACCESS && is_person_model) {
        let ap = ag_agents[in.agent].pos;
        if (ap.x > 1870.0 && ap.x < 2095.0 && ap.z > -1755.0 && ap.z < -1530.0 && ap.y < 1.2) {
            let sub_w = smoothstep(0.8, -1.6, ap.y);
            if (sub_w > 0.001) {
                let h_foot = max(in.world.y - ap.y, 0.0);
                let foot_ao = mix(0.46, 1.0, smoothstep(0.0, 0.24, h_foot))
                    * mix(0.86, 1.0, smoothstep(0.0, 0.55, h_foot));
                let l_top = normalize(vec3<f32>(0.22, 0.94, -0.24));
                let ndl_wrap = 0.52 + 0.48 * clamp(dot(g.n, l_top) * 0.65 + 0.35, 0.0, 1.0);
                let overhead = vec3<f32>(1.01, 1.00, 0.96) * (1.42 * ndl_wrap);
                let floor_bounce = vec3<f32>(0.92, 0.93, 0.96) * (0.34 + 0.24 * max(-g.n.y, 0.0));
                let wall_fill = vec3<f32>(0.97, 0.96, 0.93) * (0.28 * (1.0 - abs(g.n.y)));
                let st_irrad = overhead + floor_bounce + wall_fill;
                let char_ao = g.s.ao * foot_ao;
                let diff_c = g.s.albedo * (1.0 - g.s.metal) * st_irrad * char_ao;
                let f0_p = mix(vec3<f32>(0.04), g.s.albedo, g.s.metal);
                let r_p = clamp(g.s.rough, 0.24, 0.96);
                let spec_c = vec3<f32>(1.01, 1.00, 0.96) * lk_ggx(g.n, g.v, l_top, f0_p, r_p) * (0.90 * max(dot(g.n, l_top), 0.0) * char_ao);
                c = vec4<f32>(mix(c.rgb, diff_c + spec_c + g.m.emissive.rgb, sub_w), c.a);
            }
        }
    }
    if (is_person_model && !SF_PEOPLE_CITY_LIGHT) {
        c = vec4<f32>(ag_station_person(c.rgb, in.world.y), c.a);
    }
// sf:CAR_DAY_GLASS+
    // the light that bounces about inside (`ag_dg_bounce`), once, for the car's parts
    let bounce_in = cg_in * select(1.0, AG_CG_OPEN_SHARE / max(ag_dg_vis, 1e-3), ag_dg_vis > 0.0);
    let bounce_kept = (1.0 - ag_car_fog(in.world, g.m)) * select(vec3<f32>(1.0), ag_cf_cabin, car.fx.y > 0.0);
    if (bounce_in > 0.0) {
        // (car-glass/cabin/light seat_fill) seen from a seat in it, as an eye used to the cabin sees it
        var fill = 1.0;
        let own = cg_fog + cg_direct * cg_sun;
        var through = vec3<f32>(0.0);
        if (from_seat > 0.0) {
            fill = mix(1.0, ag_dg_seat_fill(g, select(0.8 * AG_CG_SEAT_OPEN, ag_dg_vis, ag_dg_vis > 0.0)), from_seat);
        }
// sf:CAR_DAY_GLASS&SEATED_LIGHT+
        // (seat_sky) by day no less than what the windows give it, matte and sheen
        if (from_seat > 0.0 && ag_dg_vis > 0.0) {
            through = ag_dg_through(g, in.local, ag_dg_vis, ag_agents[in.agent]) * bounce_kept * AG_CG_SEAT_LIFT;
        }
// sf:CAR_DAY_GLASS+
        c = vec4<f32>(ag_dg_adapt(c.rgb, own, through, seat_day), c.a);
        let a = ag_agents[in.agent];
        // (over the roof: the glass's top)
        let roof = a.pos + vec3<f32>(0.0, (max(ag_cg_frame(a.model).y, 1.5) + 0.3) * a.scale, 0.0);
        c = vec4<f32>(c.rgb + ag_dg_bounce(g, roof, bounce_in) * bounce_kept * fill, c.a);
    }
    // the dials' glow, for one seated in the car looking (no cost from the street, none by day)
    if (skyu.spare.r > 0.0 && ag_dg_in > 0.0 && car_on) {
        let a = ag_agents[in.agent];
        if (ag_cg_eye_inside(a) && !ag_car_parked(a)) {
            c = vec4<f32>(c.rgb + g.s.albedo * (1.0 - g.s.metal) / LK_PI * ag_dg_dials(in.local, a.model) * g.s.ao, c.a);
        }
    }
// sf:CAR_DAY_GLASS|SEATED_LIGHT+
    // (`--car-day-glass`, `--seated-light`) a driver or passenger sits in the cabin's light
    var seat = vec3<f32>(0.0);
    if (in_cabin > 0.0) {
        // (the roof over one seated: 1.8 m above the car's ground)
        let roof = rail_agent.pos + vec3<f32>(0.0, AG_DG_SEAT_ROOF * rail_agent.scale, 0.0);
        var lit_g = g;
        let away = distance(look.cam_pos.xyz, in.world);
        // (the generated body's skin swatches, humans.rs: rougher than pp_class's skin band and
        // with no role in the material, so they would pass for cloth and be given its weave)
        let swatch = person_class == PP_NONE && (g.m.flags >> 27u & 15u) == 0u && in.uv.x < 0.25 && ((in.uv.y > 0.25 && in.uv.y < 0.5) || in.uv.y > 0.75);
        // (the player's own hands: humans/hand_marks.rs, their row of swatches)
        let hand = person_class == PP_NONE && (g.m.flags >> 27u & 15u) == 0u && in.uv.x < 0.25 && in.uv.y > 0.5 && in.uv.y < 0.75;
        if ((person_class == PP_SKIN || swatch) && away < 2.5) {
            lit_g = ag_dg_skin(g, in.local, away * 0.0008);
        } else if (hand && away < 2.5) {
            lit_g = ag_dg_hand(g, ag_dg_skin(g, in.local, away * 0.0008), in.uv);
        } else if (person_class != PP_HAIR && away < 2.5) {
            lit_g = ag_dg_cloth(g, in.local, away * 0.0008);
        }
        // (one reaching in has the open doorway, the widest of the openings, behind them)
        let q = rail_agent.rot;
        let turn = select(q, vec4<f32>(-q.z, q.w, q.x, -q.y), reaching > 0.0);
        c = vec4<f32>(mix(c.rgb, ag_dg_person(lit_g, c.rgb, roof, share, turn), in_cabin), c.a);
        // cl:proof cl_base *= 1.0 - in_cabin + in_cabin * share.x * (1.0 - ag_dg_seat_day());
        if (skyu.spare.r > 0.0 && distance(look.cam_pos.xyz, in.world) < 2.0) {
            // (the cluster's and screen's light at arm's length: 2 lux on what faces them, ahead of one seated and a
            // little below. The backs of the hands on the wheel look at the driver, away from it, and take the 6 %
            // the cabin throws back: lit from every side they glowed in a black car.)
            let from_dash = 0.06 + 0.94 * max(dot(ag_rotate(vec4<f32>(-q.xyz, q.w), g.s.n), vec3<f32>(0.0, -0.2, 0.98)), 0.0);
            c = vec4<f32>(c.rgb + g.s.albedo * (1.0 - g.s.metal) / LK_PI * (2.0 * in_cabin * from_dash * dot(skyu.spare.rgb, vec3<f32>(0.2126, 0.7152, 0.0722))) * g.s.ao, c.a);
        }
        seat = vec3<f32>(1.0 - in_cabin, in_cabin * (share.x + share.y), 1.0); // (the traced passes keep out)
    }
    // SEAT_RECEIVER_KEEP
// sf:end
    // Car finishes add glints after the common lighting pass.
    if (!op_reflects(op_pane_row, op_front)) { c = pane_light; }
    return op_film(c, in.clip.xy, ag_fam_blend(g.m.flags));
}

// ---- (`--car-materials`; SF_CAR_MATERIALS, look.rs `ShaderFeatures`: compiled
// out without it, so the agents' pipelines are as before) The cars' own
// materials: a two-layer paint (the base, metallic where the body's paint is,
// under a clear lacquer: F0 0.04, GGX ~0.04 when new, rougher with age and
// grime) reflecting the environment at its physical strength (the painted
// metal class, ~1 x the environment, where a facade's paint takes 0.45);
// thin tinted glass (a dielectric's Fresnel reflection of the probes, the
// screen-space reflection and the street's lamps over the cabin seen through
// it, instead of a lit beige panel); a cabin in its own shade; lamps in
// saturated LED colours (red, amber) behind a clear or tinted cover, with
// the LED or reflector structure where a pixel resolves it, a lamp's
// reflector bowl lit with it and the rear plate under its lamp; a light bar
// lit only on a moving unit that is answering a call (never on a parked one);
// road grime in the spray band up the lower body (highest behind each wheel,
// in run-off streaks), round the arches and as a dust film on the roof;
// California plates (white sheeting, the red script, seven embossed navy
// characters, the frame, bolts, the year sticker and dirt); weathered tyres
// (rubber, road dust, raised sidewall lettering) and brake-dusted wheels;
// sun-faded black trim on older cars; the wheel arches and the underside in
// the body's own shade; and every glossy part's roughness widened by its
// normal's change across the pixel (specular anti-aliasing: no sparkle on a
// curved panel or a rim's edge). Roles from eo-agents `vehicles::role_of`. ----

// eo-agents vehicles.rs `M_ROLE_SHIFT` and the roles (agents.rs tests them).
const AG_ROLE_SHIFT: u32 = 20u;
const AG_ROLE_GLASS: u32 = 1u;
const AG_ROLE_GLASS_TINT: u32 = 2u;
const AG_ROLE_TYRE: u32 = 3u;
const AG_ROLE_PLATE: u32 = 4u;
const AG_ROLE_CHROME: u32 = 5u;
const AG_ROLE_LENS: u32 = 6u;
const AG_ROLE_INTERIOR: u32 = 7u;
const AG_ROLE_WHEEL: u32 = 8u;
const AG_ROLE_TRIM: u32 = 9u;
const AG_ROLE_REFLECTOR: u32 = 10u;
const AG_ROLE_EMERGENCY: u32 = 11u;
const AG_ROLE_BRAKE: u32 = 12u;
const AG_ROLE_LIVERY: u32 = 13u;
const AG_ROLE_BADGE: u32 = 14u;

// Specular anti-aliasing (Tokuyoshi and Kaplanyan 2019, as Filament filters
// a normal): the GGX alpha^2 widened by 2 x variance x the normal's squared
// change across the pixel, at most the clamp.
const AG_CAR_AA_VARIANCE: f32 = 0.15;
const AG_CAR_AA_CLAMP: f32 = 0.2;
// The lacquer's GGX roughness: a new car's (automotive clearcoat 0.03-0.05)
// and an old one's (swirls, wash marring, oxidation: ~0.12); grime takes it
// toward a dull film as the cinematic coat's grime does.
const AG_CAR_COAT_NEW: f32 = 0.04;
const AG_CAR_COAT_OLD: f32 = 0.12;
// Road grime over the lacquer: the share of it a dense film covers, and the
// lacquer's roughness between the film's particles.
const AG_CAR_FILM_COVER: f32 = 0.85;
const AG_CAR_COAT_FILMED: f32 = 0.16;
// A metallic base coat is flake in a binder, not bare metal: its metalness.
// Which cars are metallic goes by the paint (the instance colour; the
// body's own paint material says nothing of it): silvers and greys always,
// whites never (solid or pearl), dark and coloured paints half of them.
const AG_CAR_FLAKE_METAL: f32 = 0.55;
// The base coat's share of the paint's colour (the lacquer passes ~96 % each
// way, a white pigment returns ~0.85: a palette white of 0.89 is ~0.7 under
// the lacquer) and an old coat's chalking (a warm grey cast).
const AG_CAR_BASE_COAT: f32 = 0.8;
const AG_CAR_CHALK: vec3<f32> = vec3<f32>(0.96, 0.94, 0.89);

// ---- (`--muni-livery`; agents.rs `set_muni_livery`: `ag.cam.w` is the city
// bus's model index + 1, 0 without the switch, so nothing changes) The Muni
// bus livery, silver with red bands, measured on a real Muni bus (Commons
// "Mission and 30th Street with route 49 bus, April 2026", CC BY-SA 4.0;
// engine-loop refs/vehicles/measure_muni_livery.py, muni-livery.json):
// * the body's silver: the catalogue's own `silver` paint (agents-js.json
//   paint_sets, #a6abaf), metallic as the catalogue's silvers are;
// * the red: its chromaticity the photo's (linear G/R 0.149, B/R 0.200, the
//   mean of the shaded lower band and the sunlit upper band), its luminance
//   0.40 x the silver's: the geometric mean of the photo's two red-to-silver
//   ratios, 0.648 on one shaded side panel (the metallic silver mirroring the
//   dark street: an upper bound) and 0.25 against the sunlit roof (the roof
//   facing the sky: a lower bound);
// * the bands, in the body frame as fractions of the side window's height
//   (the bus model's window 1.22-2.33 m; the photo's edges along the middle
//   door): a red band 0.348 W tall 0.043 W over the windows' top, a red
//   band 0.435 W tall under 0.391 W of silver below the windows' bottom.
//   Only on the sides (the photo's front is silver).
const AG_MUNI_SILVER_SRGB: vec3<f32> = vec3<f32>(166.0, 171.0, 175.0) / 255.0;
const AG_MUNI_RED_CHROMA: vec3<f32> = vec3<f32>(1.0, 0.149, 0.200);
const AG_MUNI_RED_OVER_SILVER_Y: f32 = 0.40;
const AG_MUNI_WIN_BOTTOM: f32 = 1.22;
const AG_MUNI_WIN_TOP: f32 = 2.33;
const AG_MUNI_UP_GAP: f32 = 0.043;
const AG_MUNI_UP_H: f32 = 0.348;
const AG_MUNI_LOW_SILVER: f32 = 0.391;
const AG_MUNI_LOW_H: f32 = 0.435;

fn ag_muni_bus(model: u32) -> bool {
    return ag.cam.w > 0.5 && u32(ag.cam.w + 0.5) == model + 1u;
}

// (`--muni-livery`) Is this body-frame point (normal `nb`) on a red band?
fn ag_muni_red(local: vec3<f32>, nb: vec3<f32>) -> bool {
    let w = AG_MUNI_WIN_TOP - AG_MUNI_WIN_BOTTOM;
    let up0 = AG_MUNI_WIN_TOP + AG_MUNI_UP_GAP * w;
    let low1 = AG_MUNI_WIN_BOTTOM - AG_MUNI_LOW_SILVER * w;
    let side = abs(nb.x) > abs(nb.z);
    let upper = local.y >= up0 && local.y <= up0 + AG_MUNI_UP_H * w;
    let lower = local.y <= low1 && local.y >= low1 - AG_MUNI_LOW_H * w;
    return side && (upper || lower);
}

// (`--muni-livery`) The livery's colour there, linear, before the base coat.
fn ag_muni_albedo(red: bool) -> vec3<f32> {
    let s = AG_MUNI_SILVER_SRGB;
    let silver = select(pow((s + 0.055) / 1.055, vec3<f32>(2.4)), s / 12.92, s <= vec3<f32>(0.04045));
    let ys = dot(silver, vec3<f32>(0.2126, 0.7152, 0.0722));
    let yc = dot(AG_MUNI_RED_CHROMA, vec3<f32>(0.2126, 0.7152, 0.0722));
    return select(silver, AG_MUNI_RED_CHROMA * (AG_MUNI_RED_OVER_SILVER_Y * ys / yc), red);
}
// ---- (`--bus-sign`; agents.rs `set_bus_sign`/`pack_bus_sign`: `ag.sign`
// carries the glyphs and, in sign[4].w, the city bus's model index + 1; all 0
// without the switch, so nothing changes) The front destination sign as an
// LED dot matrix:
// * 16 rows x 160 columns: the published size of the transit fleet's front
//   sign (Luminator Horizon front sign, 16 x 160), over the bus model's own
//   lit width (DestSign_LED, x -0.96..0.96 m): a 12 mm pitch, the rows
//   centred on its lit band (y 2.52..2.77 m);
// * the route number in the font at twice the size on the left, then two
//   lines: the route's long name and the trip's headsign (the feed's, read
//   at run time), as the photographed bus's sign lays them out (route number
//   block, two lines of text: Commons "Mission and 30th Street with route 49
//   bus, April 2026", CC BY-SA 4.0; engine-loop refs/vehicles/muni-sign.json);
// * colours: the photo's, each block's lit pixels less the dark board
//   (linear G/R, B/R): the route number warm white 0.955 / 0.881, the text
//   red 0.576 / 0.654 (the phone's 4:2:0 chroma blurs the dots into the
//   board, so the text's red may be purer than read);
// * a lit dot's luminance the model's own LED material's (VehicleSignLED,
//   emissive (1, 0.5, 0.06) x 6: Y 3.447); the dot's shape is the cars' LED
//   dot (`ag_car_led`'s 0.2-0.38 pitch radius), a pixel wider than 0.7 pitch
//   gets the dot's mean over its cell.
// The font: 5 x 7 dots (engine-loop rounds/r4/vehicles/tools/font5x7.py,
// written for this; agents.rs `BUS_SIGN_CHARS` is its order), rows 0-3 in
// .x and 4-6 in .y, 5 bits a row, bit 4 the left column.
const AG_SIGN_GLYPHS: array<vec2<u32>, 43> = array<vec2<u32>, 43>(
    vec2<u32>(0u, 0u), vec2<u32>(708142u, 14905u), vec2<u32>(135556u, 14468u), vec2<u32>(67118u, 32004u),
    vec2<u32>(69727u, 14881u), vec2<u32>(600258u, 2143u), vec2<u32>(64031u, 14881u), vec2<u32>(999686u, 14897u),
    vec2<u32>(133183u, 8456u), vec2<u32>(476718u, 14897u), vec2<u32>(509486u, 12353u), vec2<u32>(1033774u, 17969u),
    vec2<u32>(1001022u, 31281u), vec2<u32>(541230u, 14896u), vec2<u32>(575038u, 31281u), vec2<u32>(999967u, 32272u),
    vec2<u32>(999967u, 16912u), vec2<u32>(770606u, 15921u), vec2<u32>(1033777u, 17969u), vec2<u32>(135310u, 14468u),
    vec2<u32>(67655u, 12866u), vec2<u32>(807505u, 18004u), vec2<u32>(541200u, 32272u), vec2<u32>(710513u, 17969u),
    vec2<u32>(714289u, 17971u), vec2<u32>(575022u, 14897u), vec2<u32>(1001022u, 16912u), vec2<u32>(575022u, 13909u),
    vec2<u32>(1001022u, 18004u), vec2<u32>(475663u, 30753u), vec2<u32>(135327u, 4228u), vec2<u32>(575025u, 14897u),
    vec2<u32>(575025u, 4433u), vec2<u32>(706097u, 10933u), vec2<u32>(141873u, 17962u), vec2<u32>(141873u, 4228u),
    vec2<u32>(133183u, 32264u), vec2<u32>(1015808u, 0u), vec2<u32>(283212u, 13909u), vec2<u32>(133152u, 520u),
    vec2<u32>(0u, 12672u), vec2<u32>(8324u, 0u), vec2<u32>(1020032u, 132u),
);
const AG_SIGN_COLS: i32 = 160;
const AG_SIGN_ROWS: i32 = 16;
const AG_SIGN_HALF_W: f32 = 0.96;
const AG_SIGN_MID_Y: f32 = 2.645;
const AG_SIGN_ROUTE_N: u32 = 3u;
const AG_SIGN_LINE_N: u32 = 22u;
const AG_SIGN_ROUTE_RGB: vec3<f32> = vec3<f32>(1.0, 0.955, 0.881);
const AG_SIGN_TEXT_RGB: vec3<f32> = vec3<f32>(1.0, 0.576, 0.654);
const AG_SIGN_LED_Y: f32 = 3.447;
// the mean of the dot (1 - smoothstep(0.2, 0.38, r)) over its unit cell.
const AG_SIGN_DOT_MEAN: f32 = 0.2693;
// the board between the dots: the model's VehicleSign base colour.
const AG_SIGN_BOARD: vec3<f32> = vec3<f32>(0.010, 0.010, 0.011);

fn ag_bus_sign_on(model: u32) -> bool {
    return ag.sign[4].w != 0u && ag.sign[4].w == model + 1u;
}

fn ag_sign_byte(i: u32) -> u32 {
    return (ag.sign[i / 16u][(i / 4u) % 4u] >> ((i % 4u) * 8u)) & 255u;
}

// Is dot (gx, gy) of glyph g lit (gx 0..4 from the left, gy 0..6 from the top)?
fn ag_sign_glyph_dot(g: u32, gx: i32, gy: i32) -> bool {
    if (g == 0u || g >= 43u || gx < 0 || gx > 4 || gy < 0 || gy > 6) {
        return false;
    }
    let gl = AG_SIGN_GLYPHS[g];
    let w = select(gl.y, gl.x, gy < 4);
    let r = select(gy - 4, gy, gy < 4);
    return ((w >> u32(r * 5 + (4 - gx))) & 1u) != 0u;
}

// (`--bus-sign`) A dot of the matrix (col 0 the viewer's left, row 0 the top):
// x lit, y 1 for the route number's colour.
fn ag_sign_matrix(col: i32, row: i32, dir: u32) -> vec2<f32> {
    var nr = 0u;
    for (var i = 0u; i < AG_SIGN_ROUTE_N; i = i + 1u) {
        if (ag_sign_byte(i) != 0u) {
            nr = i + 1u;
        }
    }
    // the route number, each dot 2 x 2, a glyph 12 columns with its gap, rows 1-14.
    let rw = i32(nr) * 12;
    if (col < rw) {
        let k = u32(col / 12);
        let on = ag_sign_glyph_dot(ag_sign_byte(k), (col % 12) / 2, (row - 1) / 2) && row >= 1 && row <= 14;
        return vec2<f32>(select(0.0, 1.0, on), 1.0);
    }
    let tc = col - rw - select(0, 3, nr > 0u);
    if (tc < 0 || (row > 6 && row < 9)) {
        return vec2<f32>(0.0);
    }
    let k = u32(tc / 6);
    if (k >= AG_SIGN_LINE_N) {
        return vec2<f32>(0.0);
    }
    let line2 = row >= 9;
    let at = select(4u + k, 4u + AG_SIGN_LINE_N * (1u + dir) + k, line2);
    let on = ag_sign_glyph_dot(ag_sign_byte(at), tc % 6, select(row, row - 9, line2));
    return vec2<f32>(select(0.0, 1.0, on), 0.0);
}

// (`--bus-sign`) The sign's emission at a body-frame point of its board
// (`local`), the pixel's footprint `px` (m), the trip's direction `dir`.
fn ag_bus_sign(local: vec2<f32>, px: f32, dir: u32) -> vec3<f32> {
    let pitch = 2.0 * AG_SIGN_HALF_W / f32(AG_SIGN_COLS);
    let u = (local.x + AG_SIGN_HALF_W) / pitch;
    let v = (AG_SIGN_MID_Y + 0.5 * f32(AG_SIGN_ROWS) * pitch - local.y) / pitch;
    if (u < 0.0 || v < 0.0 || u >= f32(AG_SIGN_COLS) || v >= f32(AG_SIGN_ROWS)) {
        return vec3<f32>(0.0);
    }
    let m = ag_sign_matrix(i32(u), i32(v), dir);
    let c = fract(vec2<f32>(u, v)) - 0.5;
    let spot = 1.0 - smoothstep(0.2, 0.38, length(c));
    let keep = 1.0 - smoothstep(0.3, 0.7, px / pitch);
    let rgb = select(AG_SIGN_TEXT_RGB, AG_SIGN_ROUTE_RGB, m.y > 0.5);
    let y = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    return rgb * (AG_SIGN_LED_Y / y) * m.x * mix(AG_SIGN_DOT_MEAN, spot, keep);
}
// A red or amber lamp's luminance (the brightest lamp, the brake at night)
// held under this many times the exposure's white: past it the camera's
// crosstalk (eo-look `tone::SENSOR_CROSSTALK`) whitens the core, as a real
// sensor does; held under it the core keeps its red and the bloom its hue
// (8 x: still bright enough that a wet street mirrors it, the crosstalk
// tinting the core only a little).
const AG_CAR_LAMP_WHITE: f32 = 8.0;
// Glass: the key light's lobe as wide as the sun's disc gives (0.27 deg:
// GGX ~0.06), the lacquer-like lobe that takes the screen-space reflection
// and the lamps' glints sharp; absorption of a clear laminated screen (about
// 75 % visible transmission) and of privacy glass (the material's own alpha).
const AG_CAR_GLASS_ROUGH: f32 = 0.06;
const AG_CAR_GLASS_COAT_ROUGH: f32 = 0.02;
const AG_CAR_GLASS_CLEAR: f32 = 0.25;
// A lamp cover: polycarbonate (F0 ~0.05 as glass), nearly clear; a red or
// amber cover passes little of what lies behind it untinted (it is seen in
// its own colour, `ag_car_lens`).
const AG_CAR_LENS_CLEAR: f32 = 0.08;
const AG_CAR_LENS_TINTED: f32 = 0.6;
// A lit lamp's cover: the share of the emitter's luminance its optic spreads
// across the cover (a red or amber cover; a clear headlamp cover over its
// projector or bowl); by day what a red or amber cover over its bowl sends
// back (the cover's transmittance in its colour twice, x the bowl's ~0.6).
// Low, since this share is the same all over the cover: a real cover glows beside
// its light guide and is nearly dark 2 cm away (the record names the photograph).
const AG_CAR_LENS_FILL: f32 = 0.02;
// A red cover lower than this share of the body's mid-height is a bumper's
// passive reflector (the tail lamps sit at 0.55-0.75 of the body's height).
const AG_CAR_LAMP_LOWEST: f32 = 0.9;
const AG_CAR_REFLECTOR_BACK: f32 = 0.35;
const AG_CAR_LENS_FILL_CLEAR: f32 = 0.05;
// (the clear cover's glow round its headlamp) half-width of the bright patch, a
// projector's own face (the sedan's projector discs are 6 cm across), and the
// share left far from it: estimates, judged in the hour 21 pictures
const AG_CAR_LENS_SPOT_M: f32 = 0.08;
const AG_CAR_LENS_SPOT_FLOOR: f32 = 0.15;
const AG_CAR_LENS_RED_BACK: vec3<f32> = vec3<f32>(0.36, 0.006, 0.004);
const AG_CAR_LENS_AMBER_BACK: vec3<f32> = vec3<f32>(0.42, 0.12, 0.004);
// The cabin's share of the sky and the ambient light (roof, pillars, the
// body round it: a car interior sees about a third of the open sky).
const AG_CAR_CABIN_AO: f32 = 0.3;
// Saturated LED emission (red ~625 nm, amber ~590 nm in linear sRGB, clipped
// to the gamut): a lamp's core keeps its hue through the tone curve instead
// of whitening on the green the display colours carry.
const AG_CAR_LED_RED: vec3<f32> = vec3<f32>(1.0, 0.012, 0.004);
const AG_CAR_LED_AMBER: vec3<f32> = vec3<f32>(1.0, 0.32, 0.0);
// LEDs and reflector facets on a 12 mm pitch.
const AG_CAR_LED_PITCH: f32 = 0.012;
// (`--car-lamps`) A red or amber lamp's emitter (its light guide or LED row)
// held under this many times the exposure's white, where its cover keeps
// `AG_CAR_LAMP_WHITE`: a lamp's emitter is far brighter than its cover (a
// tail lamp's 8 cd from a few square centimetres of light guide is tens of
// times a lit street's white at night, a stop lamp's hundreds), so its core
// runs past the camera's red and the crosstalk (eo-look
// `tone::SENSOR_CROSSTALK`) turns it orange-white, as a photograph shows a
// lamp, while the cover round it stays a deep red.
const AG_CAR_LAMP_CORE_WHITE: f32 = 24.0;
// (`--car-lamps`) A lamp housing's pillow optics: its chrome facets (18 mm)
// each throw the emitter's light (at night) or the sky's (by day) through the
// cover as a spot (a Gaussian of 0.15 of a facet), the cover between them
// dimmer.
const AG_CAR_FACET_M: f32 = 0.018;
// Carbon-black rubber (albedo ~0.03), road dust on it, raised lettering faded grey.
const AG_CAR_RUBBER: vec3<f32> = vec3<f32>(0.028, 0.028, 0.03);
const AG_CAR_ROAD_DUST: vec3<f32> = vec3<f32>(0.11, 0.095, 0.08);
const AG_CAR_LETTERING: vec3<f32> = vec3<f32>(0.075, 0.075, 0.075);
const AG_CAR_BRAKE_DUST: vec3<f32> = vec3<f32>(0.05, 0.042, 0.034);
// California plate: retroreflective white sheeting, the red script, navy characters (a 5 x 7 face, `ag_car_font`).
const AG_CAR_PLATE_WHITE: vec3<f32> = vec3<f32>(0.62, 0.62, 0.6);
const AG_CAR_PLATE_RED: vec3<f32> = vec3<f32>(0.42, 0.02, 0.02);
const AG_CAR_PLATE_NAVY: vec3<f32> = vec3<f32>(0.012, 0.02, 0.09);
// The rear plate's lamp: the plate's luminance a share of the tail lamps' intensity.
const AG_CAR_PLATE_LAMP: f32 = 0.025;
// sf:CAR_LAMP_MASTER+
// (`--car-lamp-master`, CM6) The lamps from their records (eo-agents data/car-lamps.json,
// eo-render car_records sets each from its record): FMVSS 108 design intensities on the
// lamp's axis (cd), the rear lamps' lit lens (m^2) and the plate lamp's illuminance (lx).
const AG_CAR_TAIL_CD: f32 = 8.0;
const AG_CAR_STOP_CD: f32 = 100.0;
const AG_CAR_HIGH_STOP_CD: f32 = 50.0;
const AG_CAR_TURN_FRONT_CD: f32 = 500.0;
const AG_CAR_TURN_REAR_CD: f32 = 260.0;
const AG_CAR_MARKER_FRONT_CD: f32 = 1.24;
const AG_CAR_MARKER_REAR_CD: f32 = 0.5;
const AG_CAR_REVERSE_CD: f32 = 160.0;
const AG_CAR_PARKING_CD: f32 = 8.0;
const AG_CAR_LOW_BEAM_CD: f32 = 20000.0;
const AG_CAR_HIGH_BEAM_CD: f32 = 50000.0;
const AG_CAR_REAR_LENS_M2: f32 = 0.0125;
const AG_CAR_PLATE_LX: f32 = 16.0;
// FMVSS 108's least effective projected luminous lens per lamp (m^2; Tables IV-a and IV-b):
// stop, high-mounted stop, front and rear turn. A body's measured lens is never taken under
// its lamp's (`ag_lm_emit`): a mesh lens smaller than any lamp the table allows draws the
// lens short, and I / A over it over-draws the luminance by that ratio.
const AG_CAR_STOP_LENS_MIN_M2: f32 = 0.005;
const AG_CAR_HIGH_STOP_LENS_MIN_M2: f32 = 0.002903;
const AG_CAR_TURN_FRONT_LENS_MIN_M2: f32 = 0.0022;
const AG_CAR_TURN_REAR_LENS_MIN_M2: f32 = 0.005;

// (plan 7.1 item 6) The signal lamps (tail, stop, turn, reverse) photometric: a lens's
// luminance toward the eye is its table's intensity there (`ag_lm_cd`, car_lamp_master.rs
// `wgsl`) over its lit lens seen from there, `I(h, v) / (A cos)`, in the frame's radiance
// units (`ag_lm_units`, the street signals' day-to-night scale), in its record's colour as
// drawn. `A` is the body's own lens (`ag_lm_area`, measured from its mesh at load, group 2
// binding 17 with `--car-materials`), else the records' rear lens. Headlamps and running
// lamps keep `ag_lamp`'s.
const AG_LM_SIGNAL: u32 = AG_M_TAIL | AG_M_BRAKE | AG_M_INDICATOR | AG_M_REVERSE;
// sf:CAR_LAMP_AREAS+
@group(2) @binding(17) var ag_lm_areas: texture_2d<f32>;
// The model's lit lens per lamp (m^2, 0 where its mesh has none): texel 0 tail, stop, rear
// turn, reverse; texel 1 front turn and the high-mounted stop's; texel 2 the warning lamps'.
fn ag_lm_area(model: u32, k: u32) -> vec4<f32> {
    let t = model * AG_LM_AREAS_TEXELS + k;
    return textureLoad(ag_lm_areas, vec2<i32>(i32(t % AG_LM_AREAS_WIDE), i32(t / AG_LM_AREAS_WIDE)), 0);
}
// sf:CAR_LAMP_MASTER&!CAR_LAMP_AREAS+
fn ag_lm_area(model: u32, k: u32) -> vec4<f32> {
    return vec4<f32>(0.0);
}
// sf:CAR_LAMP_MASTER+

// Radiance units per cd/m^2: the day's, rising to the night rig's (props_draw.wgsl `pr_sl_units`).
fn ag_lm_units() -> f32 {
    let w = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
    return AG_LM_DAY_UNITS * pow(max(skyu.bloom_w2.z / AG_LM_DAY_UNITS, 1.0), w);
}

// The LEDs' structure (`ag_car_led`) at unit mean, so the lens keeps its luminance.
fn ag_lm_led(p: vec2<f32>, px: f32) -> f32 {
    let keep = 1.0 - smoothstep(0.3, 0.7, px / AG_CAR_LED_PITCH);
    return ag_car_led(p, px) / mix(1.0, AG_LM_LED_MEAN, keep);
}

// How far each signal is lit (0 to 1) as `ag_lamp` works them: x the tail lamps (with the
// night), y the stop, z this side's indicator, w the reversing lamps; none on a parked car.
fn ag_lm_state(a: AgAgent, local_x: f32) -> vec4<f32> {
    if ((SF_CAR_LAMPS && ag_lamps_off) || ag_car_empty(a.flags)) {
        return vec4<f32>(0.0);
    }
    let left = local_x > 0.0; // +x is the body's left flank
    let side = (left && (a.flags & AG_FLAG_TURN_LEFT) != 0u) || (!left && (a.flags & AG_FLAG_TURN_RIGHT) != 0u);
    var st = vec4<f32>(
        ag_lamp_night(),
        select(0.0, 1.0, (a.flags & AG_FLAG_BRAKING) != 0u),
        select(0.0, 1.0, (a.flags & AG_BLINK_ON) != 0u && side),
        select(0.0, 1.0, (a.flags & AG_FLAG_REVERSE) != 0u),
    );
    // car-beam-site: st.x = ag_car_side_on(ag_lamp_input(a), st.x);
    return st;
}

// (item 10) A headlamp cover's light through, against a new cover's, by its build year's
// cohort (car/lamp-cover/headlamp-age); clear past the last cohort's years.
fn ag_lm_cohort(year: f32) -> vec3<f32> {
    if (year > AG_LM_COVER_LAST.z) {
        return vec3<f32>(1.0);
    }
    return AG_LM_COVER[select(select(2u, 1u, year <= AG_LM_COVER_LAST.y), 0u, year <= AG_LM_COVER_LAST.x)];
}

// (item 10) A car's headlamp covers' light through. CM3 draws the cover's own look.
fn ag_lm_cover(a: AgAgent) -> vec3<f32> {
// sf:CAR_LAMP_AGE+
    // (`--car-wear`) the build year and the lens's haze level from the car's state
    // (car_age.wgsl `ag_wear_state`, CM3), so the light through follows the look CM3 gives it
    let st = ag_wear_state(a);
    return mix(vec3<f32>(1.0), ag_lm_cohort(st.model_year), st.lv2.y);
// sf:CAR_LAMP_MASTER&!CAR_LAMP_AGE+
    // without it a stand-in build year, 1990 to 2025 by the car's paint and model, clear until
    // the cover yellows (AAA's onset)
    let year = 1990.0 + f32(((a.color * 2654435761u) ^ (a.model * 40503u)) >> 16u) % 36.0;
    if (year > AG_LM_YEAR_NOW - AG_LM_COVER_ONSET) {
        return vec3<f32>(1.0);
    }
    return ag_lm_cohort(year);
// sf:CAR_LAMP_MASTER+
}

// A signal lens's emission toward the eye `v` (world): its lamps lit by `st` (`ag_lm_state`),
// each its table's intensity toward the eye over the lit lens seen from there.
fn ag_lm_emit(a: AgAgent, mflags: u32, local: vec3<f32>, v: vec3<f32>, st: vec4<f32>) -> vec3<f32> {
    let md = ag_models[a.model];
    let front = local.z > md.center.z;
    let e = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), v); // the eye's direction in the body's frame
    let along = select(-e.z, e.z, front); // the cosine off the lamp's axis (rear -z, front +z)
    let h = degrees(atan2(e.x, max(along, 1e-4)));
    let vd = degrees(asin(clamp(e.y, -1.0, 1.0)));
    let s2 = a.scale * a.scale;
    let r = ag_lm_area(a.model, 0u) * s2;
    // each lens never under its lamp's least (`AG_CAR_STOP_LENS_MIN_M2` ..): the tail lens is
    // the stop lamp's too where the body has no stop lens of its own
    let tail_a = max(select(AG_CAR_REAR_LENS_M2, r.x, r.x > 0.0), select(0.0, AG_CAR_STOP_LENS_MIN_M2, r.y <= 0.0));
    // cd to radiance over 1 m^2 of lens seen from the eye (the lens never thinner than at 78 deg)
    let k = ag_lm_units() / max(along, 0.2);
    var out = vec3<f32>(0.0);
    // (item 7) the high-mounted stop lamp: a tail or stop lens on the centre line above the others
    // (car_lamp_master.rs `lamp_areas`), lit with the stop only
    let c = ag_lm_area(a.model, 1u);
    if (!front && (mflags & (AG_M_TAIL | AG_M_BRAKE)) != 0u && c.y > 0.0 && abs(local.x) <= c.w + 0.01 && local.y >= c.z - 0.01) {
        return AG_LM_RED * (st.y * ag_lm_cd(5u, h, vd) * k / max(c.y * s2, AG_CAR_HIGH_STOP_LENS_MIN_M2));
    }
    if (!front && (mflags & AG_M_TAIL) != 0u) {
        // the tail lens lights for the stop where the body has no stop lens of its own
        let stop = select(0.0, st.y * ag_lm_cd(1u, h, vd), r.y <= 0.0);
        out = max(out, AG_LM_RED * (max(st.x * ag_lm_cd(0u, h, vd), stop) * k / tail_a));
        // a stop lamp shares the tail lamp's light guide: the whole lamp comes up on braking
        // car-beam-site: out = max(out, AG_LM_RED * ((st.x * ag_lm_cd(0u, h, vd) + select(0.0, 0.3 * st.y * ag_lm_cd(1u, h, vd), r.y > 0.0)) * k / tail_a));
    }
    if (!front && (mflags & AG_M_BRAKE) != 0u) {
        out = max(out, AG_LM_RED * (st.y * ag_lm_cd(1u, h, vd) * k / max(select(tail_a, r.y, r.y > 0.0), AG_CAR_STOP_LENS_MIN_M2)));
    }
    if ((mflags & AG_M_INDICATOR) != 0u) {
        let fa = c.x * s2;
        let ind_a = select(max(select(tail_a, r.z, r.z > 0.0), AG_CAR_TURN_REAR_LENS_MIN_M2), max(select(AG_CAR_REAR_LENS_M2, fa, fa > 0.0), AG_CAR_TURN_FRONT_LENS_MIN_M2), front);
        out = max(out, AG_LM_AMBER * (st.z * ag_lm_cd(select(3u, 2u, front), h, vd) * k / ind_a));
    }
    if (!front && (mflags & AG_M_REVERSE) != 0u) {
        out = max(out, AG_LM_WHITE * (st.w * ag_lm_cd(4u, h, vd) * k / select(tail_a, r.w, r.w > 0.0)));
    }
    // car-beam-site: out = out * ag_car_lamp_whole(ag_lamp_input(a), front, local.x);
    return out;
}
// sf:CAR_SIGNALS&CAR_LAMP_MASTER+

// `ag_lm_state` as `--car-signals` works the lamps (`ag_sig_lamp_eval`'s rules): parked cars
// dark but for the hazards, the tail lamps with the automatic headlamps, the flasher's blink.
fn ag_lm_state_signals(agent_idx: u32, local_x: f32) -> vec4<f32> {
    let a = ag_agents[agent_idx];
    let parked = ag_sig_parked(a.flags, a.speed, a.anim);
    let hazards = (a.flags & (AG_FLAG_TURN_LEFT | AG_FLAG_TURN_RIGHT)) == (AG_FLAG_TURN_LEFT | AG_FLAG_TURN_RIGHT);
    let rain_head = sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.15;
    let auto_head = !parked && (((a.flags & AG_FLAG_HEADLAMPS) != 0u) || (skyu.night.w > 0.0) || (a.flags & AG_IN_BORE) != 0u || rain_head);
    let left = local_x > 0.0;
    let ind_on = hazards || (!parked && ((left && (a.flags & AG_FLAG_TURN_LEFT) != 0u) || (!left && (a.flags & AG_FLAG_TURN_RIGHT) != 0u)));
    return vec4<f32>(
        select(0.0, 1.0, auto_head),
        select(0.0, 1.0, !parked && (a.flags & AG_FLAG_BRAKING) != 0u),
        select(0.0, ag_sig_blink(a.flags, a.color, a.model), ind_on),
        select(0.0, 1.0, !parked && (a.flags & AG_FLAG_REVERSE) != 0u),
    );
}
// sf:end

// A light bar module's flash (car/lamp/warning): 13 CCR 813(a) 120 flashes a minute, each side lit
// half the time; 818: a police bar red on the left and blue on the right. Red is the record's
// chromaticity_xy_rec709, blue its chromaticity_xy_blue with the least white that brings it into
// Rec. 709, amber the turn lamps'. The white modules stay unlit: 818 names no white warning lamp.
// Held at a lamp lens's white (`AG_CAR_LAMP_WHITE`) so it keeps its hue, by day and night.
const AG_CAR_WARN_HZ: f32 = 2.0;
fn ag_warn_emit(agent_idx: u32, mflags: u32, local_x: f32) -> vec3<f32> {
    let a = ag_agents[agent_idx];
    if ((a.flags & AG_FLAG_EMERGENCY_STROBE) == 0u || ((mflags >> AG_ROLE_SHIFT) & 15u) != AG_ROLE_EMERGENCY) {
        return vec3<f32>(0.0);
    }
    let stagger = fract(f32(a.color & 0xffffu) * 0.000173 + f32(a.model) * 0.137 + f32((a.color >> 16u) & 255u) * 0.00391);
    var right_on = (a.flags & AG_FLAG_STROBE_PHASE) != 0u;
    if (ag.lamp_misc.z > 0.01) {
        right_on = fract(ag.lamp_misc.z * AG_CAR_WARN_HZ + stagger) >= 0.5;
    }
    let right = local_x <= 0.0; // +x is the body's left flank
    if (right != right_on) {
        return vec3<f32>(0.0);
    }
    let kind = (a.flags >> AG_FLAG_STROBE_KIND_SHIFT) & 3u; // 0 police, 1 ambulance, 2 tow, 3 fire
    var col = vec3<f32>(1.0, 0.0, 0.0015);
    if (kind == 2u || (kind == 3u && right)) {
        col = vec3<f32>(1.0, 0.27, 0.0);
    } else if (kind == 0u && right) {
        col = vec3<f32>(0.0, 0.122, 1.0);
    }
    return col * (AG_CAR_LAMP_WHITE / max(look.key.w, 1e-4));
}

struct AgCarD {
    // the normal's squared change across the pixel (specular anti-aliasing)
    dn: f32,
    // the pixel's footprint on the surface, m
    px: f32,
    // the texture coordinates' change across the pixel (the plates)
    duv: vec2<f32>,
};

// What `ag_car_finish` needs: the role, whether the surface is thin glass
// (its reflection over its opacity), its own glow (a lit lamp cover), and
// (`--car-reflections`) which layer mirrors the street's far lights: 0 none,
// 1 the lacquer or the glass (sky_coat), 2 bare metal (chrome, a reflector
// bowl, a wheel), and the lacquer's lobe for them (paint: widened further
// where the body's normals bend fast, so a lamp's mirror image does not
// break into glitter on a dimpled panel).
struct AgCar {
    role: u32,
    glass: bool,
    emit: vec3<f32>,
    far: u32,
    far_rough: f32,
    // (`--car-finish`, `ag_car_finish_*`) x the metallic flake's glint weight, y 1 on the
    // cabin (seen through the glass), z the glass's dust haze, w the rain's speckle on the far lights
    fx: vec4<f32>,
// sf:CAR_GLASS+
    // (`--car-glass-master`, `ag_cg_pane`) what `ag_shade` scales the lit colour by at the
    // end (1: as it was): a window's reflection (its second face's), the cabin's light
    // (come in through the glass); below 0 a pane gone (CM11)
    cg: f32,
// sf:end
};

// Whether the cars' materials draw (agents.rs `AgParams::misc.y`).
fn ag_car_on() -> bool {
    return SF_CAR_MATERIALS && ag.misc.y != 0u && ag_pipe_cars();
}

// The derivatives, taken in uniform control flow before any discard.
fn ag_car_derivs(in: AgOut) -> AgCarD {
    var d = AgCarD(0.0, 0.0, vec2<f32>(0.0));
    if (!SF_CAR_MATERIALS) {
        return d;
    }
    let nx = dpdx(in.normal);
    let ny = dpdy(in.normal);
    let wx = dpdx(in.local); // (exact, as `ag_step`)
    let wy = dpdy(in.local);
    d.dn = dot(nx, nx) + dot(ny, ny);
    d.px = sqrt(max(dot(wx, wx), dot(wy, wy)));
    d.duv = abs(dpdx(in.uv)) + abs(dpdy(in.uv));
    return d;
}

fn ag_car_aa(rough: f32, dn: f32) -> f32 {
    let a = rough * rough;
    let a2 = clamp(a * a + min(2.0 * AG_CAR_AA_VARIANCE * dn, AG_CAR_AA_CLAMP), 0.0, 1.0);
    return sqrt(sqrt(a2));
}

// A parked car (eo-app props: stopped, speed 0, wheels never turned; as sky_lights.wgsl `lights_agents`).
// Whether a person sits in a car: an occupant, or the player's own driver (clip 3, the seated
// poses, which boats and saddles share; eo-app marks the one in a car).
fn ag_in_car(a: AgAgent) -> bool {
    return (a.clip == AG_CABIN_CLIP) | ((a.clip == 3u) & ((a.flags & AG_CABIN_WIDE) != 0u));
}

// How far inside a car a person is, 0 to 1: one seated is; one getting in or out carries the
// share in `steer` (eo-agents occupants.rs `Posture::within`), which nobody else on those poses uses.
fn ag_within(a: AgAgent) -> f32 {
    return select(select(0.0, clamp(a.steer, 0.0, 1.0), a.clip == 3u), 1.0, ag_in_car(a));
}

// How far inside a car the arm at `local` (the bind pose's metres) of someone standing outside is:
// theirs who take a driver out (eo-agents pull_out.rs `reaching_in`), carried below 0 in `steer`. The
// traced light finds a sealed box in there, which left a sleeve beside a lit driver black.
fn ag_reaching(a: AgAgent, local: vec3<f32>) -> f32 {
    if (a.clip != 3u || a.steer >= 0.0 || a.steer <= -1.0) {
        return 0.0;
    }
    return -a.steer * smoothstep(0.16, 0.34, abs(local.x));
}

fn ag_car_parked(a: AgAgent) -> bool {
    return ag_car_empty(a.flags) || (a.flags == 2u && a.speed == 0.0 && a.anim == 0.0);
}

// LEDs (or a reflector's facets) on a pitch, their mean where the pixel is wider.
fn ag_car_led(p: vec2<f32>, px: f32) -> f32 {
    let c = fract(p / AG_CAR_LED_PITCH) - 0.5;
    let led = 1.0 - smoothstep(0.2, 0.38, length(c));
    let keep = 1.0 - smoothstep(0.3, 0.7, px / AG_CAR_LED_PITCH);
    return mix(1.0, 0.25 + 2.4 * led, keep);
}

// The local coupe has continuous diffusers and recessed projector faces.
// UV0 spans the dark margin too, so a pixel crossing an edge sees partial
// coverage even on a long shallow diagonal. Keep the fleet's lamp switching.
fn ag_coupe_optic(s: ptr<function, Surface>, lamp: u32, cell: bool, uv: vec2f, fw: vec2f, light: vec3f) -> vec3f {
    let p = uv * 2. - 1.;
    let intensity = max(light.r, max(light.g, light.b));
    if ((lamp & AG_M_HEAD) != 0u) {
        let r = length(p);
        let aa = max(0.012, max(fw.x, fw.y));
        let glass = 1. - smoothstep(0.70-aa, 0.70+aa, r);
        let core = 1. - smoothstep(0.27-aa, 0.32+aa, r);
        let ring = 1. - smoothstep(0.008, 0.022+aa, abs(r-0.58));
        let lip = 1. - smoothstep(0.035, 0.061+aa, abs(r-0.88));
        (*s).albedo = mix(vec3f(0.043,0.069,0.11),vec3f(0.46,0.48,0.52),lip);
        (*s).metal = 0.95 * lip;
        (*s).rough = mix(0.20, 0.09, glass);
        let flute = 0.5 + 0.5*cos(atan2(p.y,p.x+1e-6)*18.);
        let facets = mix(0.5,flute,1.-smoothstep(0.015,0.10,aa));
        let glint = smoothstep(0.1,0.7,abs(p.y+0.28*p.x));
        let optic = core + (0.011 + 0.026*facets + 0.080*ring)*glass + (0.001+0.014*glint)*lip;
        return vec3f(0.68,0.83,1.0) * (intensity * optic);
    }
    let red = (lamp & (AG_M_TAIL | AG_M_BRAKE)) != 0u;
    let dist = select(abs(p.y), max(abs(p.x),abs(p.y)*0.62), cell);
    let aa = clamp(select(fw.y,max(fw.x,fw.y),cell),0.014,0.52);
    let face = 1. - smoothstep(0.48-aa,0.48+aa,dist);
    let edge = 1. - smoothstep(0.34,1.0,dist);
    let tint = select(vec3f(0.74,0.87,1.),vec3f(1.,0.003,0.013),red);
    (*s).albedo = mix(vec3f(0.04,0.043,0.053),tint*0.55,face);
    if (red) {
        // The brake state lights the extra bank. Keep the ruby running
        // strip below the shoulder of the tone curve in both states.
        let hold = min(1., 0.96 / max(ag.lamp_tail.w * look.key.w, 0.0001));
        let spine = 1. - smoothstep(0.05,0.40+aa,dist);
        return tint * (intensity * hold * (0.39*face + 0.55*spine + 0.06*edge));
    }
    return tint * (intensity * (0.28*face + 0.024*edge));
}

// (`--car-lamps`) The pillow optics' glints at a point of the cover (`p` in
// the body's frame across the cover, m): mean 1, a spot of up to five times
// the mean at each facet's centre over a third of it between, where a pixel
// spans a third of a facet or less; the mean where it spans a sixth or more.
fn ag_car_facets(p: vec2<f32>, px: f32) -> f32 {
    let c = fract(p / AG_CAR_FACET_M) - 0.5;
    // a Gaussian spot of sigma 0.15 has a mean of 2 pi 0.15^2 over the facet
    let spot = exp(-dot(c, c) / (2.0 * 0.15 * 0.15)) / (6.2831853 * 0.15 * 0.15);
    return mix(1.0, 0.35 + 0.65 * spot, 1.0 - smoothstep(AG_CAR_FACET_M * 0.16, AG_CAR_FACET_M * 0.33, px));
}

// A seven-segment code (bits a..g) for a tyre sidewall character: digits, then letters.
fn ag_car_glyph(k: u32) -> u32 {
    switch k {
        case 0u: { return 63u; }
        case 1u: { return 6u; }
        case 2u: { return 91u; }
        case 3u: { return 79u; }
        case 4u: { return 102u; }
        case 5u: { return 109u; }
        case 6u: { return 125u; }
        case 7u: { return 7u; }
        case 8u: { return 127u; }
        case 9u: { return 111u; }
        case 10u: { return 119u; }
        case 11u: { return 124u; }
        case 12u: { return 57u; }
        case 13u: { return 94u; }
        case 14u: { return 121u; }
        case 15u: { return 113u; }
        case 16u: { return 118u; }
        case 17u: { return 30u; }
        case 18u: { return 56u; }
        case 19u: { return 115u; }
        default: { return 62u; }
    }
}

// A plate character's 5 x 7 bitmap (rows top to bottom, five bits each,
// the leftmost the highest; rows 0-3 in x, 4-6 in y): the digits, then the
// letters a plate uses (no I, O or Q).
fn ag_car_font(k: u32) -> vec2<u32> {
    switch k {
        case 0u: { return vec2<u32>(708142u, 14905u); } // 0
        case 1u: { return vec2<u32>(135556u, 14468u); } // 1
        case 2u: { return vec2<u32>(67118u, 32004u); } // 2
        case 3u: { return vec2<u32>(69727u, 14881u); } // 3
        case 4u: { return vec2<u32>(600258u, 2143u); } // 4
        case 5u: { return vec2<u32>(64031u, 14881u); } // 5
        case 6u: { return vec2<u32>(999686u, 14897u); } // 6
        case 7u: { return vec2<u32>(133183u, 8456u); } // 7
        case 8u: { return vec2<u32>(476718u, 14897u); } // 8
        case 9u: { return vec2<u32>(509486u, 12353u); } // 9
        case 10u: { return vec2<u32>(1033774u, 17969u); } // A
        case 11u: { return vec2<u32>(1001022u, 31281u); } // B
        case 12u: { return vec2<u32>(541230u, 14896u); } // C
        case 13u: { return vec2<u32>(575068u, 29265u); } // D
        case 14u: { return vec2<u32>(999967u, 32272u); } // E
        case 15u: { return vec2<u32>(999967u, 16912u); } // F
        case 16u: { return vec2<u32>(770606u, 15921u); } // G
        case 17u: { return vec2<u32>(1033777u, 17969u); } // H
        case 18u: { return vec2<u32>(67655u, 12866u); } // J
        case 19u: { return vec2<u32>(807505u, 18004u); } // K
        case 20u: { return vec2<u32>(541200u, 32272u); } // L
        case 21u: { return vec2<u32>(710513u, 17969u); } // M
        case 22u: { return vec2<u32>(714289u, 17971u); } // N
        case 23u: { return vec2<u32>(1001022u, 16912u); } // P
        case 24u: { return vec2<u32>(1001022u, 18004u); } // R
        case 25u: { return vec2<u32>(475663u, 30753u); } // S
        case 26u: { return vec2<u32>(135327u, 4228u); } // T
        case 27u: { return vec2<u32>(575025u, 14897u); } // U
        case 28u: { return vec2<u32>(575025u, 4433u); } // V
        case 29u: { return vec2<u32>(706097u, 10933u); } // W
        case 30u: { return vec2<u32>(141873u, 17962u); } // X
        case 31u: { return vec2<u32>(141873u, 4228u); } // Y
        default: { return vec2<u32>(133183u, 32264u); } // Z
    }
}

fn ag_car_font_bit(b: vec2<u32>, c: i32, r: i32) -> f32 {
    if (c < 0 || c > 4 || r < 0 || r > 6) {
        return 0.0;
    }
    let w = select(b.y, b.x, r < 4);
    let row = (w >> (5u * u32(r % 4))) & 31u;
    return f32((row >> u32(4 - c)) & 1u);
}

// A character's ink at gp (0..1 across, 0..1 up its box): its bitmap read
// bilinearly and cut at half (rounded strokes a cell wide), the cut's width
// the pixel's footprint `f` in cells.
fn ag_car_font_ink(b: vec2<u32>, gp: vec2<f32>, f: vec2<f32>) -> f32 {
    let q = vec2<f32>(gp.x * 5.0, (1.0 - gp.y) * 7.0) - 0.5;
    let i = vec2<i32>(floor(q));
    let t = q - floor(q);
    let v = mix(mix(ag_car_font_bit(b, i.x, i.y), ag_car_font_bit(b, i.x + 1, i.y), t.x), mix(ag_car_font_bit(b, i.x, i.y + 1), ag_car_font_bit(b, i.x + 1, i.y + 1), t.x), t.y);
    let w = clamp(max(f.x * 5.0, f.y * 7.0) * 0.5, 0.05, 0.5);
    return smoothstep(0.5 - w, 0.5 + w, v);
}

// The cover of a box (centre c, half size h) at p, filtered over `f`.
fn ag_car_box(p: vec2<f32>, c: vec2<f32>, h: vec2<f32>, f: vec2<f32>) -> f32 {
    let q = (h - abs(p - c)) / max(f, vec2<f32>(1e-5));
    return clamp(min(q.x, q.y) + 0.5, 0.0, 1.0);
}

// (`--plate-blur`, plate_blur.rs) no plate reads at any distance.
const AG_PLATE_BLUR: bool = false;

// (`--plate-blur`) the ink of a character's place: two characters on top of
// each other (glyphs a and b), each smeared by four taps more than a stroke
// apart, the paint unevenly worn. A dark mark of a character's size and tone
// that is no character.
fn ag_car_plate_smear(a: u32, b: u32, gp: vec2<f32>, f: vec2<f32>, seed: f32) -> f32 {
    let wide = max(f, vec2<f32>(0.2, 0.14));
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        let at = gp + vec2<f32>(select(-0.17, 0.17, (i & 1) == 1), select(-0.11, 0.11, (i & 2) == 2));
        sum += ag_car_font_ink(ag_car_font(a), at, wide) + ag_car_font_ink(ag_car_font(b), at, wide);
    }
    let worn = 0.75 + 0.25 * st_hash(floor(gp * vec2<f32>(4.0, 6.0)) + vec2<f32>(seed * 41.0, 7.0));
    return smoothstep(0.05, 0.8, sum / 8.0) * worn * 0.85;
}

// A California plate at its own coordinates `uv` (0..1 across as read, 0..1
// up): rgb albedo, a its roughness. `h` the car's hash, `dirt` its grime.
fn ag_car_plate(uv: vec2<f32>, duv: vec2<f32>, h: f32, dirt: f32, rear: bool) -> vec4<f32> {
    var c = AG_CAR_PLATE_WHITE;
    var r = 0.45;
    // The characters: seven in a row (a digit, three letters, three digits), embossed.
    let x0 = 0.085;
    let cw = (1.0 - 2.0 * x0) / 7.0;
    let k = floor((uv.x - x0) / cw);
    var ink = 0.0;
    if (k >= 0.0 && k < 7.0 && uv.y > 0.2 && uv.y < 0.7) {
        let gp = vec2<f32>((fract((uv.x - x0) / cw) - 0.12) / 0.76, (uv.y - 0.22) / 0.44);
        let f = vec2<f32>(duv.x / (cw * 0.76), duv.y / 0.44);
        let hk = st_hash(vec2<f32>(h * 97.0 + k * 13.1, k + 5.3));
        let letter = k >= 1.0 && k <= 3.0;
        let glyph = select(u32(hk * 9.99), 10u + u32(hk * 22.99), letter);
        ink = ag_car_font_ink(ag_car_font(glyph), gp, f);
        if (AG_PLATE_BLUR) {
            ink = ag_car_plate_smear(glyph, u32(fract(hk * 57.0) * 32.99), gp, f, hk);
        }
        // under a few pixels a character: its mean ink (no shimmer, the same tone).
        let keep = 1.0 - smoothstep(0.12, 0.35, max(f.x, f.y) * 0.5);
        ink = mix(0.3, ink, keep);
    }
    c = mix(c, AG_CAR_PLATE_NAVY, ink);
    // "California" in red script across the top (strokes, no letters).
    let sx = (uv.x - 0.3) / 0.4;
    if (sx > 0.0 && sx < 1.0 && uv.y > 0.76 && uv.y < 0.9) {
        let wave = 0.5 + 0.5 * sin(sx * 70.0 + 3.0 * sin(sx * 23.0 + h * 6.0));
        let keep = 1.0 - smoothstep(0.004, 0.012, duv.x);
        c = mix(c, AG_CAR_PLATE_RED, mix(0.45, smoothstep(0.45, 0.7, wave), keep) * smoothstep(0.76, 0.79, uv.y) * (1.0 - smoothstep(0.87, 0.9, uv.y)));
    }
    // The registration sticker on the rear plate's top right corner (the year's colour).
    // (`--car-decals`: its stickers in place of this box, car_decals.wgsl `ag_decal_plate`)
    if (rear /* CAR_DECALS_YEAR_BOX */ && uv.x > 0.8 && uv.x < 0.93 && uv.y > 0.74 && uv.y < 0.92) {
        let yc = floor(h * 5.0);
        c = select(select(select(vec3<f32>(0.6, 0.25, 0.02), vec3<f32>(0.02, 0.18, 0.5), yc < 1.0), vec3<f32>(0.5, 0.42, 0.02), yc > 3.0), vec3<f32>(0.03, 0.3, 0.06), yc == 2.0);
        r = 0.35;
    }
    // Bolts near the top corners.
    let bl = length((vec2<f32>(abs(uv.x - 0.5), uv.y) - vec2<f32>(0.33, 0.86)) * vec2<f32>(2.0, 1.0));
    if (bl < 0.035) {
        c = vec3<f32>(0.22, 0.22, 0.21);
        r = 0.4;
    }
    // A frame round it (a dealer's plastic surround, deeper at the foot).
    if (uv.x < 0.035 || uv.x > 0.965 || uv.y < 0.1 || uv.y > 0.95) {
        c = vec3<f32>(0.02, 0.02, 0.022);
        r = 0.5;
    }
    // Road dirt from the foot and the edges, spotted.
    let edge = min(min(uv.x, 1.0 - uv.x) * 2.0, uv.y);
    let spots = st_noise(uv * vec2<f32>(40.0, 20.0) + h * 31.0);
    let film = clamp(dirt * (0.35 + 0.65 * (1.0 - smoothstep(0.0, 0.6, edge))) * (0.6 + 0.8 * spots), 0.0, 0.85);
    c = mix(c, AG_CAR_ROAD_DUST * 0.8, film);
    r = mix(r, 0.75, film);
    return vec4<f32>(c, r);
}

// Project the shared scan in vehicle metres. The derivatives are taken before
// any discard. All three projections share a mip footprint on a curved piece.
fn ag_vehicle_scan(s: ptr<function, Surface>, a: AgAgent, p: vec3f, n: vec3f, layer: i32, strength: f32) {
    if (layer < 0 || strength < 0.001 || !cc0_on(CC0_RUN_ON)) { return; }
    let scale = cc0_linv(layer);
    let weights = n*n*n*n;
    let w = weights / max(dot(weights,vec3f(1.)),0.0001);
    var lum = 0.;
    var relief = vec3f(0.);
    var rough = 0.;
    var occlusion = 0.;
    for (var axis=0u;axis<3u;axis++) {
        if (w[axis] < 0.002) { continue; }
        let tx = select(vec3f(1.,0.,0.), vec3f(0.,0.,1.),axis==0u);
        let ty = select(vec3f(0.,1.,0.), vec3f(0.,0.,1.),axis==1u);
        let uv = vec2f(dot(p,tx),dot(p,ty))*scale;
        let dx = vec2f(dot(ag_body_dx,tx),dot(ag_body_dx,ty))*scale;
        let dy = vec2f(dot(ag_body_dy,tx),dot(ag_body_dy,ty))*scale;
        let tap = cc0_tap(uv,dx,dy,layer);
        lum += w[axis]*dot(tap.alb.rgb,CC0_LUMA);
        rough += w[axis]*tap.rough;
        occlusion += w[axis]*tap.ao;
        relief += w[axis]*(tx*tap.n.x + ty*tap.n.y);
    }
    (*s).albedo *= mix(1.,clamp(lum/max(cc0_lmean(layer).w,0.025),0.35,1.8),strength);
    (*s).rough = clamp((*s).rough+(rough-cc0_lmisc(layer).x)*strength,0.08,1.);
    (*s).ao *= mix(1.,occlusion,strength);
    (*s).n = normalize((*s).n + ag_rotate(a.rot,relief-n*dot(n,relief))*strength);
}

// sf:CAR_SURFACES+
// (`--car-surfaces`) The surface library (eo-agents automotive/surfaces.rs): one
// layer a surface, RG the tangent normal (y up), B the height, A the roughness
// factor minus 0.5. `ag_sf_per_m` (tiles a metre, by layer) is generated.
@group(2) @binding(27) var ag_sf_tiles: texture_2d_array<f32>;
@group(2) @binding(28) var ag_sf_sampler: sampler;
var<private> ag_sf_layer: u32; // this fragment's material's, from 1; 0 none
var<private> ag_rest_dx: vec3f;
var<private> ag_rest_dy: vec3f;
var<private> ag_world_dx: vec3f;
var<private> ag_world_dy: vec3f;
// One sample on the plane of the part's own axis the face lies most in, true to
// scale; the slope bends the normal by the surface gradient (Mikkelsen 2010), so
// no tangents are needed and a moved part needs no rotation. Gone where a pixel
// covers 6 mm.
fn ag_car_surface(g: ptr<function,AgSurf>, p: vec3f, px: f32) {
    // (x how much the scan's slopes are raised, y its creases, z the least the material
    // reflects, w the roughness its dark stock is held under: black hide has a sheen)
    let lift = ag_sf_relief(ag_sf_layer);
    if (ag_sf_layer != 0u) {
        (*g).s.albedo = max((*g).s.albedo, vec3f(lift.z));
        if (lift.w > 0. && dot((*g).s.albedo, vec3f(0.2126, 0.7152, 0.0722)) < 0.06) {
            (*g).s.rough = min((*g).s.rough, lift.w);
        }
    }
    let fade = 1. - smoothstep(0.002, 0.006, px);
    if (ag_sf_layer == 0u || fade <= 0.) { return; }
    let dx = ag_rest_dx;
    let dy = ag_rest_dy;
    let face = abs(cross(dx, dy));
    let along_x = face.x > face.y && face.x > face.z;
    let flat_y = !along_x && face.y > face.z;
    let tu = select(vec3f(1., 0., 0.), vec3f(0., 0., 1.), along_x);
    let tv = select(vec3f(0., 1., 0.), vec3f(0., 0., 1.), flat_y);
    let s = ag_sf_per_m(ag_sf_layer);
    let at = vec2f(dot(p, tu), -dot(p, tv));
    let ax = vec2f(dot(dx, tu), -dot(dx, tv));
    let ay = vec2f(dot(dy, tu), -dot(dy, tv));
    let t = textureSampleGrad(ag_sf_tiles, ag_sf_sampler, at * s, i32(ag_sf_layer) - 1, ax * s, ay * s);
    // (hide folds in wrinkles some six grains wide, which still read at a seat's distance
    // where the grain is a pixel)
    var xy = (t.xy * 2. - 1.) * lift.x;
    var fold = 1.;
    if (lift.y > 0.) {
        let q = s * 0.17;
        let c = textureSampleGrad(ag_sf_tiles, ag_sf_sampler, at.yx * q + 0.37, i32(ag_sf_layer) - 1, ax.yx * q, ay.yx * q);
        xy += (c.yx * 2. - 1.) * lift.y;
        fold = 1. - 0.16 * lift.y * (1. - c.b);
    }
    xy = clamp(xy, vec2f(-0.7), vec2f(0.7));
    let n = (*g).s.n;
    let grad = (xy.x * tu + xy.y * tv) * (-fade / sqrt(max(1. - dot(xy, xy), 0.1)));
    let r1 = cross(ag_world_dy, n);
    let r2 = cross(n, ag_world_dx);
    let det = dot(ag_world_dx, r1);
    let bent = abs(det) * n - sign(det) * (dot(grad, dx) * r1 + dot(grad, dy) * r2);
    // (the light's normal only: the shadow lookup keeps the smooth one, or each grain moves it
    // in and out of the car's own shadow where the sun rakes the trim)
    if (dot(bent, bent) > 0.) {
        (*g).s.n = normalize(bent);
    }
    (*g).s.rough = clamp((*g).s.rough * (1. + (t.a - 0.5) * fade), 0.04, 1.);
    let tone = ag_sf_tone(ag_sf_layer);
    (*g).s.albedo *= mix(1., (1. - tone.x * (1. - t.b)) * tone.y * fold, fade);
}
// sf:end

// Highlights on leather, pile, carbon and tool marks stay attached to the
// piece. Fade detail into its mean before repeated features become subpixel.
fn ag_trim_surface(g: ptr<function,AgSurf>, a: AgAgent, p: vec3f, n: vec3f, q: vec2f, uv: vec2f, px: f32, family: f32) {
    let kind = ag_treatment;
    let grazing = 1.-saturate(dot((*g).s.n,(*g).v));
    let close = 1.-smoothstep(0.001,0.008,px);
    let fabric = family == 6.;
// sf:CAR_SURFACES+
    if (fabric) {
        // (`--car-surfaces`) cloth's sheen at grazing angles: the Charlie sheen (Estevez and Kulla 2017,
        // `pp_charlie`) lit from the eye's side, the fabric's own colour as the people's cloth has it
        (*g).s.albedo += sqrt(max((*g).s.albedo, vec3f(0.))) * (LK_PI * PP_CLOTH_SHEEN * pp_charlie((*g).s.n, (*g).v, (*g).v, PP_CLOTH_SHEEN_ROUGH));
    }
// sf:CAR_SURFACES-
    if (fabric) {
        let pile = select(0.14,0.42,kind==4u);
        (*g).s.albedo *= 1.-0.22*pile + pile*grazing*grazing;
    }
// sf:end
    if (close <= 0.) { return; }
// sf:CAR_SURFACES-
    if (fabric || kind == 7u || kind == 6u) {
// sf:CAR_SURFACES+
    if (ag_sf_layer == 0u && (fabric || kind == 7u || kind == 6u)) {
// sf:end
        let layer = select(select(VEHICLE_BRUSHED,RAIL_RUBBER004,kind==7u),CC0_L_FABRIC030,fabric);
        // Pass a function-scope variable to the shader helper. SPIR-V
        // cannot take a pointer to a subobject as an ordinary argument.
        var surface = (*g).s;
        ag_vehicle_scan(&surface,a,p,n,layer,close*select(0.34,0.55,fabric));
        (*g).s = surface;
    }
    if (kind >= 1u && kind <= 3u) {
// sf:CAR_SURFACES-
        let cell = q/0.0035;
        let creases = abs(st_noise(cell)*2.-1.);
        let wrinkle = smoothstep(0.03,0.19,creases);
        (*g).s.rough = clamp((*g).s.rough+(0.75-wrinkle)*0.14*close,0.2,0.94);
        (*g).s.albedo *= 1.-0.14*close*(1.-wrinkle);
        if (kind == 3u) {
            let hole = length(fract(q/0.006)-0.5);
            let cut = 1.-smoothstep(0.10,0.18+px*70.,hole);
            (*g).s.ao *= 1.-0.8*cut*close;
            (*g).s.albedo *= 1.-0.66*cut*close;
        }
// sf:end
        if (kind == 2u && any(uv > vec2f(0.))) {
            let edge = min(uv.x,1.-uv.x);
            let line = 1.-smoothstep(0.001,0.004+px,abs(edge-0.036));
            let stitch = 1.-smoothstep(0.31,0.4,abs(fract(uv.y*52.)-0.5));
            (*g).s.albedo = mix((*g).s.albedo,vec3f(0.56,0.46,0.34),line*stitch*close);
        }
    } else if (kind == 5u) {
        let tow = vec2f(q.x+q.y,q.x-q.y)*129.;
        let over = fract((floor(tow.x)+floor(tow.y))*0.25) < 0.5;
        let strand = select(tow.x,tow.y,over);
        let roll = sin(fract(strand)*3.14159);
        let v = ag_rotate(vec4f(-a.rot.xyz,a.rot.w),(*g).v);
        let flash = abs(select(v.x,v.z,over));
        (*g).s.albedo *= mix(1.,0.48+roll*(0.54+flash*0.78),close);
        (*g).s.rough = 0.36+0.1*(1.-roll)*close;
        sky_coat = 0.92;
        sky_coat_rough = 0.105;
    } else if (kind == 6u) {
        let grain = st_noise(vec2f(q.x*24.,q.y*1650.));
        (*g).s.rough = clamp((*g).s.rough+close*0.1*(grain-0.5),0.15,0.45);
// sf:BRUSHED_METAL+
        let axis = select(vec3f(1.,0.,0.),vec3f(0.,0.,1.),abs(n.x)>abs(n.z));
        var surface = (*g).s;
        brushed_finish(&surface,q,px,ag_rotate(a.rot,axis));
        (*g).s = surface;
// sf:end
    }
}

// Work in metres and resolution against the surface footprint. The ripple
// affects the clear film; grain belongs to the pigment below it.
fn ag_topcoat(g: ptr<function, AgSurf>, a: AgAgent, p: vec3f, n: vec3f, d: AgCarD, flake: f32) {
    let resolution = 1.-smoothstep(0.0006,0.004,d.px);
    let ripple = ag_controls.params.z;
    let wear = ag_controls.params.w;
    let thickness = ag_controls.params.x;
    sky_coat *= clamp(thickness,0.,1.);
    sky_coat_rough = clamp(sky_coat_rough + 0.012*ripple - 0.036*(thickness-1.),0.035,0.7);
    if (d.px > 0.009) { return; }
    let uv = select(p.xy,p.zy,abs(n.x)>abs(n.z));
    let q = select(uv,p.xz,abs(n.y)>max(abs(n.x),abs(n.z)));
    if (resolution > 0.) {
        let r = vec2f(st_noise(q*247.),st_noise(q*253.+vec2f(29.,6.)))-0.5;
        let slope = ag_rotate(a.rot,vec3f(r.x,r.y,r.x-r.y))*0.018*ripple*resolution;
        (*g).n = normalize((*g).n+slope);
        let fine = 1.-smoothstep(0.00032,0.0014,d.px);
        let grain = (st_noise(q*1230.)-0.5)*fine*flake;
        (*g).s.metal = saturate((*g).s.metal+grain*0.19);
        (*g).s.rough = clamp((*g).s.rough-grain*0.045,0.16,0.7);
    }
    if (wear>0.) {
        let field = st_noise(q*vec2f(6.,32.));
        let arcs = length(fract(q*4.5)-vec2f(0.44,0.17));
        let lines = smoothstep(0.93,1.,sin(arcs*512.+field*3.))*smoothstep(0.66,0.89,field);
        let film = smoothstep(0.52,0.8,st_noise(q*16.))*wear;
        // Sparse fingertip ridges and a broader oil print in the film.
        let finger = (fract(q*5.)-vec2f(0.37,0.48))*vec2f(1.,0.65);
        let patch_weight = (1.-smoothstep(0.018,0.055,length(finger)))*smoothstep(0.55,0.82,field);
        let ridges = cos(length(finger)*2300.)*(1.-smoothstep(0.00013,0.00035,d.px));
        let print_mask = patch_weight*wear*(0.55+0.45*ridges);
        sky_coat_rough += film*0.067+lines*wear*resolution*0.14+print_mask*0.15;
        (*g).s.albedo *= 1.-film*0.056;
    }
}

// The wheel and the rotor share an axle. Undo steering before deriving radius,
// so the turned finish stays circular even at full lock. No additional draw.
fn ag_wheel_finish(g: ptr<function, AgSurf>, a: AgAgent, local: vec3f, pivot: vec3f,
                   r: f32, front: bool, role: u32, d: AgCarD) -> AgCar {
// sf:CAR_GLASS-
    var k = AgCar(role, false, vec3f(0.), 0u, 0., vec4f(0.));
// sf:CAR_GLASS+
    var k = AgCar(role, false, vec3f(0.), 0u, 0., vec4f(0.), 1.);
// sf:end
    let mat = ag_selected;
    let atlas = mat.layer == -2;
    let angle = select(0., a.steer, front);
    let axis = vec3f(cos(angle), 0., -sin(angle));
    let side = select(-1., 1., pivot.x > 0.);
    let outwards = axis * side;
    let z = vec3f(-axis.z, 0., axis.x);
    let delta = local - pivot;
    let p = vec2f(delta.y, dot(delta, z));
    let radius = max(length(p), 0.0001);
    let rr = radius / r;
    let dir = p / radius;
    let radial = vec3f(0., dir.x, 0.) + z * dir.y;
    let depth = dot(delta, outwards) / r;
    let axle = ag_rotate(a.rot, outwards);
    let spoke = ag_rotate(a.rot, radial);
    let facing = dot((*g).n, axle);
    let px = max(d.px, 0.00003);
    let aa = min(px / r, 0.032);
    let wear = saturate(ag_controls.params.w);
    let close = 1. - smoothstep(0.004, 0.015, px);

    if (role == AG_ROLE_BRAKE && mat.params.w == -4.) {
        // The private atlas bakes dark, blurred pits into an uneven casting.
        // Derive the swept band from the measured outer radius of each disc.
        // Fleet rotors retain their shape, UV artwork and selected finish.
        let rim = select(0.46, 0.475, atlas && !front);
        let band = smoothstep(0.235-aa, 0.25+aa, rr) * (1.-smoothstep(rim-0.03-aa, rim+aa, rr));
        let polar = (ag.misc.z & 16384u) != 0u;
        var track = band * select(smoothstep(0.25, 0.85, facing), 1., atlas);
        var texel = vec4f(0.5,0.5,0.,0.5);
        if (polar) {
            let angle_uv = atan2(dir.y,dir.x) - a.anim;
            let uv = vec2f(fract(angle_uv/6.2831853),clamp(rr/rim,0.002,0.998));
            // Analytic derivatives avoid a mip seam across the polar wrap.
            let tang = z*dir.x - vec3f(0.,dir.y,0.);
            let du = tang / (6.2831853 * radius);
            let dv = radial / (r*rim);
            let dx = vec2f(dot(du,ag_body_dx),dot(dv,ag_body_dx));
            let dy = vec2f(dot(du,ag_body_dy),dot(dv,ag_body_dy));
            texel = textureSampleGrad(ag_coupe,kit_sampler,uv,i32(textureNumLayers(ag_coupe))-1,dx,dy);
            track = smoothstep(0.51-aa,0.535+aa,rr/rim)*(1.-smoothstep(0.964-aa,0.988+aa,rr/rim))
                * select(smoothstep(0.18,0.75,abs(facing)),1.,atlas);
// sf:CAR_WHEEL_MASTER+
            // (`--car-wheel-master`) the records' swept track per axle (car/brake/rotor-texture
            // track_inner, track_outer; the bake's B raw, so this clears it)
            let t_in = select(AG_CM7_ROTOR_TRACK_IN.y, AG_CM7_ROTOR_TRACK_IN.x, front);
            track = smoothstep(t_in-0.0125-aa,t_in+0.0125+aa,rr/rim)*(1.-smoothstep(AG_CM7_ROTOR_TRACK_OUT-0.02-aa,AG_CM7_ROTOR_TRACK_OUT+0.004+aa,rr/rim))
                * select(smoothstep(0.18,0.75,abs(facing)),1.,atlas);
// sf:end
        }
        let strength = abs(mat.rough_flatten);
        var steel = (*g).s.albedo;
        if (atlas) {
            steel = saturate(vec3f(0.485,0.50,0.515) * mat.base.rgb);
            (*g).s.ao = mix(1.,0.45,smoothstep(0.05,0.83,delta.y/r));
        }
        let cut = radius * 1710.;
        let machining = strength * (0.42*sin(cut)*ag_cf_keep(0.00367,px)
            + 0.63*sin(radius*513.)*ag_cf_keep(0.01225,px)
            + 0.38*sin(radius*338.)*ag_cf_keep(0.01859,px));
        let edge = 1.-smoothstep(0., 0.007+aa, abs(rr-0.249));
        var recess = 0.;
        var bevel = 0.;
        var lip = vec3f(0.);
        if (atlas && band > 0. && close > 0.) {
            // Reconstruct the countersunk perforations in three swept rows.
            // The rim bevel changes the lit normal, the bore only occludes.
            let pitch = 6.2831853/16.;
            let row = clamp(round((rr-0.289)/0.058),0.,2.);
            let theta = atan2(dir.y,dir.x) - a.anim - row*0.089*side;
            let cell = theta - pitch*round(theta/pitch);
            let q = vec2f(rr - (0.289+0.058*row), rr*cell);
            let dist = length(q);
            let filter_width = max(aa*0.55,0.0004);
            recess = (1.-smoothstep(0.010-filter_width,0.010+filter_width,dist))*close;
            bevel = (1.-smoothstep(0.001,0.004+filter_width,abs(dist-0.0115)))*close;
            let tangent = ag_rotate(a.rot, z*dir.x - vec3f(0.,dir.y,0.));
            lip = -(spoke*q.x + tangent*q.y) / max(dist, 0.0001);
        }
// sf:CAR_WHEEL_MASTER-
        let corrosion = select(wear * wear * (1.-track*0.94),
            texel.b * (0.12 + wear*0.88),polar);
        let hat = mix(steel * 0.32, vec3f(0.125,0.056,0.024),corrosion);
// sf:end
// sf:CAR_WHEEL_MASTER+
        // (`--car-wheel-master`) the raw oxide, cleared on the swept track to the bake's share
        // (oxide_on_track 0.07); a car parked wet rusts its ring like the hat (parked_wet_oxide)
        // until its first stops, so never while it drives; the records' rust colour
        let wet_now = select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
        let parked_wet = select(0., saturate(wet_now), ag_car_parked(a)) * AG_CM7_ROTOR_PARKED_WET;
        let ring = mix(1.-0.93*track, 1., parked_wet);
        let corrosion = select(wear * wear * (1.-track*0.94),
            texel.b * ring * (0.12 + wear*0.88),polar);
        let hat = mix(steel * 0.32, AG_CM7_ROTOR_RUST,corrosion);
// sf:end
        let grain = select(machining*0.145,(texel.a-0.5)*strength*0.92,polar);
// sf:CAR_WHEEL_MASTER-
        let swept = steel * (1.+grain) * select(1.,1.14,polar);
// sf:end
// sf:CAR_WHEEL_MASTER+
        // the swept face the records' iron (iron_f0; an atlas disc keeps its own), rusting with its ring
        let swept = mix(select(steel * select(1.,1.14,polar), AG_CM7_ROTOR_IRON, polar && !atlas) * (1.+grain), AG_CM7_ROTOR_RUST, corrosion);
// sf:end
        (*g).s.albedo = mix(hat,swept,track)*(1.-0.91*recess);
        (*g).s.ao *= (0.52 + 0.32*track) * (1.-0.88*recess);
        (*g).s.metal = mat.params.y * (1.-corrosion) * (1.-recess);
        let relief = select(machining*0.038, (texel.g-0.5)*0.40*strength-0.055,polar);
// sf:CAR_WHEEL_MASTER-
        let rough = mix(0.49,mat.params.x+0.015+relief,track);
        (*g).s.rough = ag_car_aa(clamp(rough + 0.32*recess - 0.08*bevel,0.17,0.92),d.dn*(1.-track));
// sf:end
// sf:CAR_WHEEL_MASTER+
        // rust at the records' roughness (rust_rough), on the hat and on a rusted ring
        let rough = mix(mix(0.49,mat.params.x+0.015+relief,track), AG_CM7_ROTOR_RUST_ROUGH, corrosion);
        (*g).s.rough = ag_car_aa(clamp(rough + 0.32*recess - 0.08*bevel,0.17,1.),d.dn*(1.-track));
// sf:end
        // Tangential machining broadens the reflected highlight across the
        // grain. Project the view into the radial plane of the turning tool.
        let lobe = dot((*g).v,spoke)*strength*select(0.22,0.58,polar)*track;
        let slope = select(0.012*machining,(texel.r-0.5)*0.14*strength,polar);
        let turned = normalize(axle + spoke*(lobe + slope + 0.12*edge) + 0.4*lip*bevel);
        let old = (*g).s.n;
        let face = select(track, smoothstep(0.14,0.21,rr), atlas);
        let w = face * smoothstep(0.04,0.2,dot(axle,(*g).v));
        let normal = mix(old, turned, w);
        (*g).s.n = select(turned, normal * inverseSqrt(max(dot(normal,normal),0.00001)), dot(normal,normal)>0.00001);
        (*g).n = (*g).s.n;
        (*g).s.env = ENV_PAINTED_METAL;
        k.far = 2u;
        return k;
    }
    if (role == AG_ROLE_BRAKE) {
        if ((ag.misc.z & 32768u) != 0u && mat.params.w == -5.) {
            // Project in metres in the steered frame. Unlike the swept disc,
            // the casting stays still when the tyre spins. Project the sides
            // along their dominant normal so the grain never stretches.
            let up = vec3f(0.,1.,0.);
            let n = (*g).n;
            let ny = abs(dot(n,ag_rotate(a.rot,up)));
            let nz = abs(dot(n,ag_rotate(a.rot,z)));
            let tx = select(z, outwards, nz > max(abs(facing),ny));
            let ty = select(up, outwards, ny > abs(facing) && ny >= nz);
            let uv = vec2f(dot(delta,tx),dot(delta,ty)) / 0.256 + 0.5;
            let dx = vec2f(dot(ag_body_dx,tx),dot(ag_body_dx,ty)) / 0.256;
            let dy = vec2f(dot(ag_body_dy,tx),dot(ag_body_dy,ty)) / 0.256;
            // The three optional body layers always precede enamel.
            let layer = select(0,3,textureNumLayers(ag_coupe) >= 4u);
            let coat = textureSampleGrad(ag_coupe,kit_sampler,fract(uv),layer,dx,dy);
            let slope = (coat.rg-0.5)*0.088;
            let grain = ag_rotate(a.rot,tx*slope.x + ty*slope.y);
            // Round the broad face of the casting into its shoulders.
            // Retain the modeled sidewalls, bolt recesses and artwork.
            let face = smoothstep(0.52,0.95,facing);
            let crown = clamp((rr-select(0.50,0.46,atlas))/select(0.13,0.083,atlas),-1.,1.);
            let roll = crown * (0.46 + 1.30*crown*crown);
            let tangent = ag_rotate(a.rot,z*dir.x-up*dir.y);
            let casting = spoke*roll - tangent*dir.x*dir.y*0.85;
            let normal = normalize((*g).s.n + face*casting + close*(grain - n*dot(n,grain)));
            (*g).s.n = normal;
            (*g).n = normal;
            // Opaque enamel hides the substrate. The outer lacquer reflects
            // the scene separately from the broader pigmented base lobe.
            let dust = saturate(0.07 + 0.38*wear + 0.28*(1.-face) + 0.44*crown*crown);
            let relief = (coat.b-0.40)*close;
// sf:CAR_WHEEL_MASTER+
            // (`--car-wheel-master`) a floating caliper: bare plated or black iron, the casting's grain kept
            if (ag_cm7_floating(a, front)) {
                k.far = ag_cm7_caliper(g, a, dust, coat.a - 0.8, relief, d.dn);
                k.far_rough = (*g).s.rough;
                return k;
            }
// sf:end
            (*g).s.albedo = saturate((*g).s.albedo * (1.+0.66*(coat.a-0.80)) * (1.27-0.96*dust));
            (*g).s.ao *= 0.93 - 0.38*dust;
            (*g).s.metal = mat.params.y;
            (*g).s.rough = ag_car_aa(clamp(mat.params.x + relief + 0.12*dust,0.35,0.55),d.dn);
            (*g).s.env = ENV_PAINTED_METAL;
            sky_coat = 1.-0.72*dust;
            sky_coat_env = ST_ENV_PAINTED_METAL;
            sky_coat_rough = ag_car_aa(0.10 + 0.11*dust + 0.30*relief,d.dn);
            // A screen-space ray through a gap in the spokes often misses
            // the inside lip. Intersect that ray with the wheel face and
            // filter the two annuli by the coat lobe and pixel footprint.
            lk_satin_wheel = true;
            let reflected = reflect(-(*g).v,normal);
            let axial = dot(reflected,axle);
            let reach = max(0.32-depth,0.065)/max(axial,0.10);
            let hit = length(vec2f(rr,0.) + reach*vec2f(dot(reflected,spoke),dot(reflected,tangent)));
            let width = 0.018 + 2.*aa + reach*sky_coat_rough*sky_coat_rough*3.;
            let rim = 1.-smoothstep(0.007,0.007+width,abs(hit-0.62));
            let hub = 1.-smoothstep(0.005,0.005+width,abs(hit-0.205));
            let nv = saturate(dot(normal,(*g).v));
            let fresnel = 0.04 + 0.96*pow(1.-nv,5.);
            ag_rim_weight = (rim + 0.42*hub)*smoothstep(0.10,0.32,axial)*face*close*sky_coat*fresnel;
            k.far = 1u;
            k.far_rough = sky_coat_rough;
            return k;
        }
// sf:CAR_WHEEL_MASTER+
        // (`--car-wheel-master`) a floating caliper here too (the play look draws its calipers
        // without `--caliper-pbr`'s texture): bare plated or black iron, no enamel, no coat
        if (mat.params.w == -5. && ag_cm7_floating(a, front)) {
            (*g).s.ao *= 0.79;
            k.far = ag_cm7_caliper(g, a, saturate(0.07 + 0.38*wear), 0., 0., d.dn);
            k.far_rough = (*g).s.rough;
            return k;
        }
// sf:end
        // The caliper sits inside the barrel, with its own enamel and clear coat.
        (*g).s.ao *= 0.79;
        (*g).s.rough = ag_car_aa(mat.params.x + 0.035*wear,d.dn);
        sky_coat = 0.85 * (1.-0.40*wear);
        sky_coat_rough = ag_car_aa(0.12 + 0.08*wear,d.dn);
        k.far = 1u;
        k.far_rough = sky_coat_rough;
        return k;
    }
    // Clear-coated alloy on the outer face. The barrel is recessed and
    // catches brake dust while the lip and the edges of spokes stay polished.
    let back = 1.-smoothstep(0.05,0.245,depth);
    let wall = smoothstep(0.51,0.68,rr) * (1.-smoothstep(0.19,0.285,depth));
    let cavity = max(back,wall);
    let polish = smoothstep(0.48,0.93,facing)*(1.-cavity);
    let dust = saturate(0.035 + wear*select(0.43,0.62,front) + cavity*0.23);
    var alloy = (*g).s.albedo;
    if (atlas) {
        // Retain relative tints and dark insets, without tinting twice.
        alloy = saturate(alloy * (1.23 + 0.17*polish));
    }
    (*g).s.albedo = mix(alloy,AG_CAR_BRAKE_DUST,dust)*(1.-0.38*cavity);
    (*g).s.metal = mat.params.y*(1.-0.94*dust);
    (*g).s.rough = clamp(mat.params.x + 0.028 + 0.15*cavity + dust*0.15,0.22,0.9);
    (*g).s.ao *= 1.-0.63*cavity;
    // A satin spoke samples a broad lobe. Retain its side bevel normals.
    let crown = normalize(axle + spoke*(0.13*(rr-0.42)));
    (*g).s.n = normalize(mix((*g).s.n,crown,0.65*polish));
    if (close > 0. && VEHICLE_BRUSHED >= 0 && cc0_on(CC0_RUN_ON)) {
        // Use the trim's brushed metal scan. Transform both texture axes
        // and pixel gradients with the wheel, never slide the grain at speed.
        let cs = cos(a.anim);
        let sn = sin(a.anim);
        let tx = vec3f(0.,cs,0.) + z*sn;
        let ty = z*cs - vec3f(0.,sn,0.);
        let scale = cc0_linv(VEHICLE_BRUSHED);
        let uv = vec2f(dot(tx,delta),dot(ty,delta))*scale;
        let dx = vec2f(dot(tx,ag_body_dx),dot(ty,ag_body_dx))*scale;
        let dy = vec2f(dot(tx,ag_body_dy),dot(ty,ag_body_dy))*scale;
        let tap = cc0_tap(uv,dx,dy,VEHICLE_BRUSHED);
        let weight = close*polish*0.13;
        (*g).s.rough += (tap.rough-cc0_lmisc(VEHICLE_BRUSHED).x)*weight;
        (*g).s.n = normalize((*g).s.n + ag_rotate(a.rot,tx*tap.n.x + ty*tap.n.y)*weight);
    }
    // A screen ray often lands on the road through a spoke gap. Use the
    // filtered environment for this thin metal and retain direct specular.
    lk_satin_wheel = true;
    (*g).s.rough = ag_car_aa(clamp((*g).s.rough,0.235,0.95),d.dn*0.5);
    (*g).s.env = ENV_PAINTED_METAL;
    sky_coat = (0.20+0.35*polish)*(1.-0.82*cavity)*(1.-dust);
    sky_coat_env = ST_ENV_PAINTED_METAL;
    sky_coat_rough = ag_car_aa(clamp((*g).s.rough*0.68,0.16,0.4),d.dn);
    k.far = 2u;
    return k;
}

// sf:CAR_FLEET_FINISH+
// ---- (`--car-fleet-finish`) The ordinary cars' paint as records an edit can change: which of them
// have flakes under the lacquer, and one car's own finish (car-paint.json car/paint/fleet-flakes;
// how strong the flakes are is AG_CAR_FLAKE_METAL).
const AG_CAR_FLAKE_CARS: f32 = 0.5;
const AG_CAR_FLAKE_LIGHT: f32 = 0.6;
const AG_CAR_FLAKE_GREY: vec2<f32> = vec2<f32>(0.08, 0.6);
const AG_CAR_FLAKE_BOUND: f32 = 1.0;
const AG_CAR_CHOSEN: vec2<f32> = vec2<f32>(0.39, 0.46);

// 1 for a car whose paint has flakes, by its own number `h`, its colour's lightness `pl` and
// whether that is a grey: a mid grey has them, a light colour has none, any other by the share.
// A share of 0 is no car at all and 1 every car, light colours and all.
fn ag_fleet_flake(h: f32, pl: f32, grey: bool) -> f32 {
    let mid_grey = grey & (pl > AG_CAR_FLAKE_GREY.x) & (pl < AG_CAR_FLAKE_GREY.y);
    let drawn = select(select(0.0, 1.0, h < AG_CAR_FLAKE_CARS), 0.0, pl >= AG_CAR_FLAKE_LIGHT);
    let flake = select(drawn, 1.0, mid_grey);
    return select(select(flake, 0.0, AG_CAR_FLAKE_CARS <= 0.0), 1.0, AG_CAR_FLAKE_CARS >= 1.0);
}

// A car that carries a finish (1 to 4: metallic, gloss, pearl, satin; the top byte of its clip) but
// whose paint is not bound to the master's records is drawn as if it were, in its own colour.
fn ag_fleet_choice(g: ptr<function, AgSurf>, a: AgAgent) {
    let code = a.clip >> 24u;
    // (selects, no branch: `ag_cp_settle`)
    let chosen = (ag_selected.params.w == 0.0) & ((ag_selected.flags & AG_M_PAINT) != 0u) & (code >= 1u) & (code <= 4u) & !lk_coupe_lacquer;
    ag_paint_finish = select(ag_paint_finish, code, chosen);
    ag_selected.params = select(ag_selected.params, vec4<f32>(AG_CAR_CHOSEN, ag_selected.params.z, -1.0), chosen);
    (*g).m.params.w = select((*g).m.params.w, -1.0, chosen);
    // the master's own coat (`ag_vehicle_instance`)
    ag_controls.params = select(ag_controls.params, vec4<f32>(1.0, 1.0, 0.65, 0.12), chosen);
    ag_controls.thin_absorption = select(ag_controls.thin_absorption, 0.38, chosen);
    ag_controls.rough_flatten = select(ag_controls.rough_flatten, 1.0, chosen);
}

// sf:BUS_LIVERY+
// (`--bus-livery`) The city bus's paint scheme at a point of its body (eo-agents bus_livery.rs):
// whether it has one, the paint there and the share of it with flake, and the window frames'
// paint (a 0: bare metal). Without a scheme, the instance's own colour, flake and all.
struct AgLivery {
    on: bool,
    coat: vec4<f32>,
    frame: vec4<f32>,
};

// The share of a pixel `w` wide at `x` that lies between `lo` and `hi`.
fn ag_livery_span(x: f32, lo: f32, hi: f32, w: f32) -> f32 {
    // Measured from x, so that it is exactly 1 inside, however narrow the pixel is.
    return saturate((min(hi - x, 0.5 * w) + min(x - lo, 0.5 * w)) / w);
}

// The share of a pixel `px` wide (m) at `p` that the zone's row covers: its limits along the body
// lean with the height, its height limits with the length and the bow across it.
fn ag_livery_zone(z: Material, p: vec3<f32>, px: f32) -> f32 {
    let along = p.z - z.params.y * (p.y - z.base.z);
    let up = p.y - z.params.x * p.z - z.params.z * p.x * p.x;
    let w = max(px, 1e-4);
    return ag_livery_span(along, z.base.x, z.base.y, w * length(vec2<f32>(1.0, z.params.y)))
        * ag_livery_span(up, z.base.z, z.base.w, w * length(vec3<f32>(1.0, z.params.x, 2.0 * z.params.z * p.x)));
}

// The scheme's number is in the lowest bits of the instance's colour (0: none), the schemes' rows
// in `materials` from the model's `joints` - 1 (0: none), nine to a scheme.
fn ag_livery(color: u32, table: u32, p: vec3<f32>, px: f32) -> AgLivery {
    let own = ag_unpack_srgb(color);
    let id = (color & 1u) | ((color >> 7u) & 2u) | ((color >> 14u) & 12u);
    let on = (table != 0u) & (id != 0u);
    let head = select(0u, table + id * 9u - 10u, on);
    // From the last zone, which wins, back to the first: each takes what is left of the pixel, so
    // two zones that meet show none of the base between them.
    var left = 1.0;
    var coat = vec4<f32>(0.0);
    // Without a scheme the loop has no turns: a car of another model runs none of it.
    for (var i = select(0u, 8u, on); i > 0u; i = i - 1u) {
        let z = materials[head + i];
        let share = min(ag_livery_zone(z, p, px), left);
        coat += share * vec4<f32>(select(z.emissive.rgb, own, z.params.w > 0.5), z.emissive.a);
        left -= share;
    }
    let h = materials[head];
    coat += left * vec4<f32>(own, h.params.x);
    let frame = vec4<f32>(select(h.base.rgb, own, h.base.a > 1.5), min(h.base.a, 1.0));
    return AgLivery(on, select(vec4<f32>(own, 1.0), coat, on), select(vec4<f32>(0.0), frame, on));
}

// sf:end
// The surface and material of a car's fragment by its role, and the lacquer
// (sky_coat) for look_light; what `ag_car_finish` needs after it.
fn ag_car_prepare(g: ptr<function, AgSurf>, in: AgOut, d: AgCarD) -> AgCar {
// sf:CAR_GLASS-
    var k = AgCar(0u, false, vec3<f32>(0.0), 0u, 0.0, vec4<f32>(0.0));
// sf:CAR_GLASS+
    var k = AgCar(0u, false, vec3<f32>(0.0), 0u, 0.0, vec4<f32>(0.0), 1.0);
// sf:end
    let a = ag_agents[in.agent];
    let md = ag_models[a.model];
    if (md.model_class != AG_VEHICLE) {
        return k;
    }
// sf:CAR_FLEET_FINISH+
    ag_fleet_choice(g, a); // (`--car-fleet-finish`) a finish chosen for this one car
// sf:end
    let base = ag_selected;
    let role = (base.flags >> AG_ROLE_SHIFT) & 15u;
    k.role = role;
    let local = in.local;
    let parked = ag_car_parked(a);
    // the car's own numbers (as ag_weather keys them): age, grime.
    let hs = vec2<f32>(f32(a.color & 0xfffu), f32(a.model) + f32((a.color >> 12u) & 0xfffu) * 0.37);
    let h = st_hash(hs + vec2<f32>(11.7, 4.3));
    // The private paint already has an authored finish. Leave traffic's
    // age and paint lottery out of the layer beneath this lacquer.
    let coupe_paint = lk_coupe_lacquer;
    // Negative params.w identifies a bound vehicle master. The high clip
    // byte belongs to player finishes. Traffic retains its own paint color.
    let family = -base.params.w;
    let body_vinyl = family == 8. && base.rough_flatten < 0. && (a.clip >> 24u) != 0u;
    // (car-paint.json car/paint/commercial) a working vehicle's single-stage enamel: its colour
    // itself under an older, peeled gloss, no flakes, and no finish of its own
    let works = (base.flags & AG_M_COMMERCIAL) != 0u;
    let custom_paint = !works && ((family == 1. && (base.flags & AG_M_PAINT) != 0u) || body_vinyl);
// sf:CAR_FLEET_FINISH+
    // (`--car-fleet-finish`) traffic whose paint is bound to the master's records
    // (`--vehicle-materials`): the records' share of it keeps the flakes, the rest is a solid gloss
    ag_paint_finish = select(ag_paint_finish, 2u, (base.params.w == -1.0) & ((base.flags & AG_M_PAINT) != 0u)
        & ((a.clip >> 24u) == 0u) & (base.layer != -2) & (base.layer != -6) & !(h < AG_CAR_FLAKE_BOUND));
// sf:end
// sf:BUS_LIVERY+
    // (`--bus-livery`) the scheme's paint here, on the window frames (eo-agents `M_WINDOW_FRAME`)
    // a satin one over their bare metal; the scheme says where there is flake, not the fleet's share
    let lv = ag_livery(a.color, md.joints, local, d.px);
    let lv_frame = lv.frame.a * f32((base.flags >> 17u) & 1u);
    (*g).s.albedo = mix((*g).s.albedo, lv.frame.rgb * AG_CAR_BASE_COAT, lv_frame);
    (*g).s.metal *= 1.0 - lv_frame;
    (*g).s.rough = mix((*g).s.rough, 0.42, lv_frame);
    ag_treatment = select(ag_treatment, 0u, lv_frame > 0.0);
    ag_paint_finish = select(ag_paint_finish, 1u, lv.on & ((a.clip >> 24u) == 0u));
// sf:end
    let finish = max(1u, ag_paint_finish);
    let age = select(smoothstep(0.25, 1.0, st_hash(hs + vec2<f32>(7.7, 2.1))), 0., coupe_paint);
    let hd = st_hash(hs + vec2<f32>(3.3, 1.7));
    let dirt = select(0.2, select(select(WX_CAR_SOME, WX_CAR_FILTHY, hd > 1.0 - WX_CAR_FILTHY_SHARE), WX_CAR_CLEAN, hd < WX_CAR_CLEAN_SHARE), wx_level() != 0u);
    // the normal in the body's frame.
    let nb = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), (*g).n);
    let lamp = base.flags & (AG_M_MARKER | AG_M_TAIL | AG_M_BRAKE | AG_M_INDICATOR | AG_M_HEAD | AG_M_DRL | AG_M_REVERSE);
    let wet = select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
    // The body's own shade: the wheel arches (inside the arch round each
    // wheel, inboard of the tyre's face) and the underside (facing down, over
    // the shaded road under the car).
    var piv = md.wheel[0].xyz;
    var wi = 0u;
    for (var i = 1u; i < 4u; i = i + 1u) {
        if (distance(local, md.wheel[i].xyz) < distance(local, piv)) {
            piv = md.wheel[i].xyz;
            wi = i;
        }
    }
    let r = max(md.wheel_radius, 0.2);
    let arch = length(local.yz - piv.yz) / r;
    var occ = 1.0;
    if (role != AG_ROLE_TYRE && role != AG_ROLE_WHEEL && role != AG_ROLE_BRAKE) {
        occ = mix(0.14, 1.0, smoothstep(1.0, 1.48, arch) + smoothstep(0.0, 0.14, abs(local.x) - abs(piv.x) + 0.1));
    } else {
        // Shade the upper half of wheels/tyres tucked inside the wheel well.
        occ = mix(1.0, 0.36, smoothstep(0.15, 0.85, (local.y - piv.y) / r));
    }
    occ = min(occ, mix(1.0, select(0.16, 0.10, SF_REF_LOOKDEV), smoothstep(select(0.05, -0.02, SF_REF_LOOKDEV), select(0.65, 0.52, SF_REF_LOOKDEV), -nb.y)));
    if (SF_REF_LOOKDEV) {
        // (`--ref-lookdev`) Grounded lower-body cavity & under-bumper self-occlusion so parked and
        // moving cars anchor into dark contact shadows instead of glowing uniformly at the rocker line.
        let ground_h = local.y - (piv.y - r);
        occ = occ * mix(0.42, 1.0, smoothstep(0.08, 0.52, ground_h));
    }
// sf:CAR_DAY_GLASS+
    // (`--car-day-glass`) the arches' and the underside's shade is the street side's: a cabin's
    // surfaces are lit by its windows' share alone (`ag_dg_cabin`), not shaded a second time
    occ = select(occ, 1.0, (role == AG_ROLE_INTERIOR) | (in.glass_pane == 8u));
// sf:end
    (*g).s.ao = (*g).s.ao * clamp(occ, 0.0, 1.0);
    if (AG_FAM_LAMP && lamp != 0u) {
        if (base.layer == -3 || base.layer == -4) {
            return k; // smooth diffusers already filtered in ag_surface
        }
        // Lamps (lit as ag_lamp lights them): LED colours, the LEDs' structure.
        let i = max(max((*g).m.emissive.r, (*g).m.emissive.g), (*g).m.emissive.b);
        var col = base.emissive.rgb / max(max(max(base.emissive.r, base.emissive.g), base.emissive.b), 1e-4);
        if (family == 7. || family == 10.) {
            // Only the intensity comes from the signal controller.
            col = base.emissive.rgb / max(max(max(base.emissive.r, base.emissive.g), base.emissive.b), 1e-4);
        } else if ((base.flags & (AG_M_TAIL | AG_M_BRAKE)) != 0u) {
            col = AG_CAR_LED_RED;
        } else if ((base.flags & AG_M_INDICATOR) != 0u) {
            col = AG_CAR_LED_AMBER;
        }
// sf:CAR_SIGNALS+
        if (SF_CAR_SIGNALS && ag_car_signals_on() && (base.flags & AG_M_REVERSE) != 0u) {
            col = vec3<f32>(0.93, 0.97, 1.08);
        }
// sf:end
        var hold = 1.0;
        if ((base.flags & (AG_M_TAIL | AG_M_BRAKE | AG_M_INDICATOR | AG_M_MARKER)) != 0u) {
            // (`--car-lamps`: the emitter itself, a light guide or an LED row, at
            // its core's hold; the cover round it keeps the lamp's)
            let white = select(AG_CAR_LAMP_WHITE, AG_CAR_LAMP_CORE_WHITE, ag_car_lamps_on());
            hold = min(1.0, white / max(ag.lamp_tail.w * look.key.w, 1e-4));
        }
        let face = select(local.zy, local.xy, abs(nb.z) > 0.5);
// sf:CAR_LAMP_MASTER+
        if ((base.flags & AG_LM_SIGNAL) != 0u && (base.flags & (AG_M_HEAD | AG_M_DRL)) == 0u) {
            // (`--car-lamp-master`) the tables' colour and luminance, the LEDs' structure at unit mean
            (*g).m.emissive = vec4<f32>((*g).m.emissive.rgb * ag_lm_led(face, d.px), 0.0);
            return k;
        }
        if ((base.flags & AG_M_HEAD) != 0u) {
            // (item 10) the aged cover's hue kept through the LEDs' colour (its loss is in `i` already)
            let cover = ag_lm_cover(a);
            (*g).m.emissive = vec4<f32>(col * i * hold * ag_car_led(face, d.px) * (cover / max(max(cover.r, cover.g), cover.b)), 0.0);
            return k;
        }
// sf:end
        (*g).m.emissive = vec4<f32>(col * i * hold * ag_car_led(face, d.px), 0.0);
        return k;
    }
    // (`--bus-sign`) The front destination sign's board and its LEDs (not its
    // glass, seal or the paint round it): the dot matrix, the board dark between.
    if (ag_bus_sign_on(a.model) && (base.flags & (F_GLASS | AG_M_PAINT)) == 0u && role != AG_ROLE_TRIM
        && local.z > 5.50 && local.y > 2.43 && local.y < 2.86 && abs(local.x) < 1.19 && nb.z > 0.5) {
        (*g).s.albedo = AG_SIGN_BOARD; // the model's own board (VehicleSign); its lettering's amber with it
        (*g).m.emissive = vec4<f32>(ag_bus_sign(local.xy, d.px, in.agent & 1u) * (1.0 - look.sources.x), 0.0);
        return k;
    }
    // The base coat under the lacquer: the paint's colour as its pigment
    // gives it back through the lacquer both ways (the lacquer's own
    // reflection is the coat's), older paint chalked toward a warm grey.
    let muni = AG_FAM_PAINT && ag_muni_bus(a.model) && (base.flags & AG_M_PAINT) != 0u && !(custom_paint && (a.clip >> 24u) != 0u);
    let muni_red = muni && ag_muni_red(local, nb);
    if (muni) {
        (*g).s.albedo = ag_muni_albedo(muni_red); // (`--muni-livery`) the livery in place of the instance's paint
    }
// sf:BUS_LIVERY+
    (*g).s.albedo = select((*g).s.albedo, lv.coat.rgb, lv.on & ((base.flags & AG_M_PAINT) != 0u));
// sf:end
    (*g).s.albedo = select((*g).s.albedo, base.base.rgb, (base.flags & AG_M_OWN_PAINT) != 0u); // the cargo box's white
    // Use only scalar variation from an authored atlas. Its original
    // pigment must not tint the instance, even at grazing angles.
    var painted_fraction = 1.;
    if (custom_paint && !muni) {
// sf:BUS_LIVERY-
        let rgb = ag_unpack_srgb(a.color);
// sf:BUS_LIVERY+
        let rgb = lv.coat.rgb;
// sf:end
        let pigment = min(rgb * (0.85 / max(0.85, max(rgb.r, max(rgb.g, rgb.b)))) + 0.003, vec3f(0.86));
        let face = saturate(dot((*g).s.n, (*g).v));
        let coverage = select(0., clamp((*g).s.metal - 0.46, -0.20, 0.20), base.layer == -2);
        var metal = select(base.params.y, 0.46, body_vinyl);
        var rough = select(base.params.x, 0.39, body_vinyl);
        // Workshop glTF: carry the sampled binder and flake coverage
        // under the independently smoothed, neutral clear film.
        if (base.layer == -6) {
            let use_map = (ag.misc.z & 1024u) != 0u;
            rough = select(0.39, clamp((*g).s.rough, 0.20, 0.66), use_map);
            metal = select(0.46, saturate((*g).s.metal), use_map);
        }
        var tint = pigment;
        if (finish == 2u) {
            metal = 0.; rough = 0.38;
        } else if (finish == 3u) {
            metal = 0.24; rough = 0.37;
            // Translucent mica shifts a little toward the complement off-axis.
            tint = mix(pigment, pigment.brg * 0.72 + 0.07, 0.26 * (1. - face) * (1. - face));
        } else if (finish == 4u) {
            metal = 0.12; rough = 0.51;
        }
// sf:BUS_LIVERY+
        metal *= lv.coat.a; // a colour without flake is the plain gloss
        rough = select(rough, mix(0.38, rough, lv.coat.a), finish == 1u);
// sf:end
        // Panel joints and recessed handles share the coupe's atlas.
        // Its bare channels peak at 46/255 and its two pigment plates
        // start near 158/255. Keep the neutral recesses and mip transitions.
        if (base.layer == -2) {
            let plate = (*g).s.albedo;
            let value = max(plate.r, max(plate.g, plate.b));
            painted_fraction = smoothstep(0.028, 0.32, value);
            // Preserve the fine modulation of either input plate.
            let local_mean = mix(0.342, 0.658, smoothstep(0.38, 0.56, value));
            tint *= clamp(value / local_mean, 0.82, 1.12);
        }
        tint = mix(tint,ag_controls.base.rgb,ag_controls.base.a*pow(1.-face,1.6));
        // Two longitudinal stripes projected in vehicle space. The coverage
        // follows curved panels, leaving glass and fixed insignia untouched.
        if (ag_controls.emissive.a > 0. && nb.y > 0.02) {
            let band = abs(abs(local.x)-0.123);
            let aa = clamp(d.px,0.0005,0.05);
            let stripe = (1.-smoothstep(0.082-aa,0.082+aa,band))*smoothstep(0.02,0.19,nb.y);
            tint = mix(tint,ag_controls.emissive.rgb,stripe*ag_controls.emissive.a);
            metal *= 1.-stripe;
        }
        let flake = saturate(metal * ag_controls.params.y * (1. + coverage));
        let base_reflectance = flake * (2. - flake);
        // the flake's darkening off-axis, about n.v 0.7 (car-paint.json's typical view, where a
        // paint returns its own colour): from face-on it drew silver 1.4x under its colour
        let coat_tint = min(tint * mix(1. - metal, 1., face * face) / mix(1. - metal, 1., 0.49), vec3f(0.86));
        (*g).s.albedo = mix(vec3f(0.023), coat_tint, painted_fraction);
        (*g).s.metal = painted_fraction * base_reflectance;
        (*g).s.rough = mix(0.56, rough * (1. - 0.36 * flake), painted_fraction);
    }
    let paint_roughness = (*g).s.rough;
    if (coupe_paint && !custom_paint) {
        // Metallic paint darkens off-axis as the path through the tinted
        // binder grows. The clearcoat above it stays neutral at grazing angles.
        let nv = saturate(dot((*g).s.n, (*g).v));
        let face = nv * nv;
        (*g).s.albedo *= mix(vec3f(0.40, 0.28, 0.30), vec3f(1.), face);
    } else if (!custom_paint && (base.flags & AG_M_PAINT) != 0u) {
        // (`--car-wear`: CM3's layer chalks failed clear coat instead, car_age.wgsl)
        (*g).s.albedo = (*g).s.albedo * select(AG_CAR_BASE_COAT, 1.0, works) * mix(vec3<f32>(1.0), AG_CAR_CHALK, age /* CAR_WEAR_AGE */);
    }
    // Road grime (`--grime`) on the body, its trim and liveries (`--car-wear`: CM3's layer instead).
    let paint = (AG_FAM_PAINT && (base.flags & AG_M_PAINT) != 0u) || (ag_fam_role(AG_ROLE_LIVERY) && role == AG_ROLE_LIVERY);
    if (/* CAR_WEAR_GRIME */ wx_level() != 0u && (paint || role == 0u || role == AG_ROLE_TRIM)) {
        var surface = (*g).s;
        if (ag_car_finish_on()) {
            ag_cf_grime(&surface, local, nb, piv, r, arch, dirt, d.px, md); // (`--car-finish`) where the road and the weather put it
        } else {
            ag_car_grime(&surface, local, nb, piv, r, arch, dirt, d.px);
        }
        (*g).s = surface;
    }
    // (`--car-finish`) rain on the lacquer and the glass: one drop field (beads
    // on the paint, drops on the panes), its tilt for the branch below
    var drop = vec3<f32>(0.0);
    let glassy = role == AG_ROLE_GLASS || role == AG_ROLE_GLASS_TINT;
    let rain = select(0.0, wet, ag_car_finish_on() && skyu.wet.z > 0.05 && (paint || glassy));
    if (rain > 0.0) {
        drop = ag_cf_drop(local, nb, d.px, select(AG_CF_BEAD_M, AG_CF_DROP_M, glassy), select(AG_CF_BEAD_COVER, AG_CF_DROP_COVER, glassy) * rain);
        drop = ag_rotate(a.rot, drop);
    }
// sf:CAR_GLASS&!CAR_DAY_GLASS+
    // (`--car-glass-master`) the inside of the body's shell (its faces turned from the eye, seen
    // only through an opening, the windows; not round the wheel arches) sees the cabin, not the
    // sky: its light is scaled to the cabin's sky share through the cabin's glass (`ag_shade_all`)
    if (paint || role == 0u || role == AG_ROLE_TRIM) {
        let inside = smoothstep(0.05, 0.25, -dot(normalize(in.normal), (*g).v)) * smoothstep(1.3, 1.6, arch);
        k.cg = mix(1.0, AG_CAR_CABIN_AO * ag_cg_cabin(ag_cg_frame(a.model), hs, local.z), inside);
    }
// sf:CAR_DAY_GLASS+
    // (`--car-day-glass`) the same for the shell's and trim's parts inside the cabin, whichever way
    // they face, at every level of detail (eo-agents glass.rs `tag_cabin`)
    if (paint || role == 0u || role == AG_ROLE_TRIM) {
        let turned = smoothstep(0.05, 0.25, -dot(normalize(in.normal), (*g).v)) * smoothstep(1.3, 1.6, arch);
        let lit = ag_dg_panel(in.glass_pane == 8u, turned, paint, ag_cg_cabin(ag_cg_frame(a.model), hs, local.z));
        k.cg = lit.x;
        ag_dg_sun = lit.y;
        ag_dg_in = lit.z;
    }
    // A mirror in there keeps the street it shows: the traced passes would put the sealed box's dark in it.
    ag_dg_in = select(ag_dg_in, 1.0, in.glass_pane == 8u);
// sf:end
    if (paint) {
        // The base coat (flake in a binder) under the lacquer, at the environment's physical strength.
        if (wet > 0.02) {
            var surface = (*g).s;
            sky_wet_generic(&surface, (*g).n);
            (*g).s = surface;
        }
        let dry_rough = select(base.params.x, paint_roughness, coupe_paint || custom_paint);
        let grime = clamp(((*g).s.rough - dry_rough) / 0.4, 0.0, 1.0);
        let pc = ag_unpack_srgb(a.color);
        let pl = dot(pc, vec3<f32>(0.2126, 0.7152, 0.0722));
        let grey = max(max(pc.r, pc.g), pc.b) - min(min(pc.r, pc.g), pc.b) < 0.25 * max(max(pc.r, pc.g), pc.b);
// sf:CAR_FLEET_FINISH-
        var flake = select(0.0, 1.0, h < 0.5);
        if (grey && pl > 0.08 && pl < 0.6) {
            flake = 1.0;
        } else if (pl >= 0.6) {
            flake = 0.0;
        }
// sf:CAR_FLEET_FINISH+
        var flake = ag_fleet_flake(h, pl, grey);
// sf:end
        if (muni) {
            flake = select(1.0, 0.0, muni_red); // (`--muni-livery`) a metallic silver, a solid red
        }
        flake = select(flake, 0.0, works);
// sf:BUS_LIVERY+
        flake = select(flake, lv.coat.a, lv.on);
// sf:end
        if (custom_paint && !muni) {
            flake = (*g).s.metal;
        } else if (coupe_paint) {
            // The metallic particles add a directional, tinted reflection
            // beneath the smooth, colourless coat. Preserve the map's variation.
            let coverage = (*g).s.metal;
            (*g).s.metal = coverage * (2. - coverage);
            (*g).s.rough *= mix(1., 0.64, coverage);
            // Tiny variations stay in panel space. Fade the grain into its
            // mean as soon as the pixel footprint covers the pattern.
            let resolved = 1. - smoothstep(0.00035, 0.0015, d.px);
            if (resolved > 0.) {
                let uv = (local.xy + local.z * vec2f(0.73, -0.57)) / 0.0015;
                let grain = st_noise(uv) - 0.5;
                (*g).s.metal = saturate((*g).s.metal + 0.10 * grain * resolved);
            }
            flake = 0.; // subpixel flakes contribute through the filtered base lobe
        } else if (role != AG_ROLE_LIVERY) {
            (*g).s.metal = AG_CAR_FLAKE_METAL * flake;
        }
        (*g).s.rough = ag_car_aa(max((*g).s.rough, select(0.3, 0.22, SF_REF_LOOKDEV)), d.dn);
        // the base coat's diffuse at the facades' class (as the street round it
        // is lit), its reflections and the lacquer's at the painted-metal class.
        sky_coat_env = ST_ENV_PAINTED_METAL;
        // grime lies on the lacquer as a film of matte particles: where it
        // covers, the lacquer's reflection is gone (the film's own diffuse is
        // the base's); between the particles the lacquer stays a lacquer,
        // only a little hazier (not a glossy 0.35 lobe a lamp's highlight
        // would spread across the film).
        sky_coat = 1.0 - select(AG_CAR_FILM_COVER, 0.42, SF_REF_LOOKDEV) * grime;
        let coat = select(
            mix(mix(AG_CAR_COAT_NEW, AG_CAR_COAT_OLD, age), AG_CAR_COAT_FILMED, grime),
            mix(mix(0.026, 0.062, age), 0.11, grime),
            SF_REF_LOOKDEV || SF_AAA_BRDF,
        );
        sky_coat_rough = ag_car_aa(mix(coat, AG_CAR_GLASS_COAT_ROUGH, wet * smoothstep(0.3, 0.8, nb.y)), d.dn);
        k.far = 1u;
        k.far_rough = ag_car_aa(sky_coat_rough, AG_CAR_FAR_AA * d.dn);
        if (ag_car_finish_on()) {
            let fixed_art = role == AG_ROLE_LIVERY && !body_vinyl;
            ag_cf_paint(g, &k, local, nb, h, age, rain, drop, select(flake, 0., fixed_art), d, fixed_art);
        }
// sf:PHOTOREAL+
        // Applied AFTER `ag_cf_paint` so orange-peel/bead roughening never dulls wet car clearcoat,
        // driven off global `skyu.wet.x` even when `--car-wet` is off (card5 drizzle: `wet=0.47`).
        let wet_car = smoothstep(0.08, 0.45, wet);
        let dry_coat = clamp(sky_coat + 0.14 * (1.0 - grime), 0.0, 1.0);
        sky_coat = mix(dry_coat, 0.96, wet_car * 0.86);
        // Keep the paint lobe broader than the lacquer. Apply normal
        // variance once to the dry coat and keep the existing wet-film response.
        let dry_cr = select(min(sky_coat_rough * 0.80, 0.055),
            mix(AG_CAR_COAT_NEW + AG_CF_PEEL_ROUGH, AG_CAR_COAT_FILMED, grime), coupe_paint);
        let target_cr = mix(dry_cr, 0.024, wet_car);
        // The coupe uses continuous panel normals. Integrate the
        // subpixel variance of those normals over a one-pixel box filter.
        sky_coat_rough = ag_car_aa(target_cr, select(d.dn, d.dn / 12., coupe_paint));
        k.far_rough = ag_car_aa(sky_coat_rough, AG_CAR_FAR_AA * d.dn);
        if (wet_car > 0.01) {
            (*g).s.albedo = (*g).s.albedo * mix(1.0, 0.78, wet_car);
        }
// sf:end
        if (works) {
            // an old lacquer's roughness (car-finishes.json coat_rough_old) and its orange peel;
            // wet, the water's own gloss as above
            sky_coat_rough = mix(ag_car_aa(AG_CAR_COAT_OLD + AG_CF_PEEL_ROUGH, d.dn), sky_coat_rough, smoothstep(0.08, 0.45, wet));
            k.far_rough = ag_car_aa(sky_coat_rough, AG_CAR_FAR_AA * d.dn);
        }
        if (custom_paint && !muni) {
            let satin = finish == 4u;
            let gloss = select(0.085, 0.055, base.layer == -6 && (ag.misc.z & 1024u) != 0u);
            // (satin still mirrors: shapes show in it, soft-edged)
            let lacquer = select(select(gloss, 0.065, finish == 2u), 0.21, satin);
            sky_coat = mix(select(1., 0.88, satin), 1., wet) * (1. - 0.42 * grime) * painted_fraction;
            sky_coat_rough = ag_car_aa(mix(lacquer + 0.07 * grime, 0.04, wet), d.dn / 12.);
            ag_topcoat(g,a,local,nb,d,flake);
            k.far_rough = ag_car_aa(sky_coat_rough, AG_CAR_FAR_AA * d.dn);
        }
// sf:CAR_PAINT_DRAW-
        // black paint under lacquer: the binder reflects nothing of its own (the indices match,
        // car-paint.json car/paint/flake-layer), so its 4 % lobe goes and the pigment's colour
        // is all the base returns; the lacquer keeps the sky's reflection. In full at the fleet's
        // black (linear luminance 0.013), gone by 0.05, so no edge shows round a graphite body
        let dark = 1.0 - smoothstep(0.015, 0.05, dot((*g).s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)));
        (*g).s.metal = mix((*g).s.metal, 1.0, dark);
// sf:end
// sf:CAR_PAINT_DRAW+
        // (`--car-paint-master`) the base coat as pigment and flakes, under the layers to come
        // (`ag_cp_settle` ends it after them; the fleet's metallic
        // share is AG_CAR_FLAKE_METAL x its flakes; a custom, coupe or livery finish's is its coverage)
        ag_cp_paint(g, &k, a, local, nb, d, select((*g).s.metal / AG_CAR_FLAKE_METAL, (*g).s.metal, (custom_paint && !muni) || coupe_paint || role == AG_ROLE_LIVERY), grime, !works && !custom_paint && !coupe_paint && (base.flags & AG_M_PAINT) != 0u);
// sf:end
        return k;
    }
    // The same surface, lighting, and shadow paths serve all vehicle types.
    // Filter object-space detail away once the pattern is below a pixel.
    let amount = base.rough_flatten;
    let mapped = base.layer == -2;
    if (mapped && (family == 4. || family == 5. || family == 9.)) {
        // Mapped pieces carry a relative tint. Retain holes, wear and recesses.
        (*g).s.albedo = saturate((*g).s.albedo * base.base.rgb);
        (*g).s.rough = mix((*g).s.rough, base.params.x, 0.25);
        (*g).s.metal *= base.params.y;
    }
    if (ag_fam_role(AG_ROLE_BRAKE) && role == AG_ROLE_BRAKE && (((ag.misc.z & 16384u) != 0u && family == 4.)
            || ((ag.misc.z & 32768u) != 0u && family == 5.))) {
        return ag_wheel_finish(g,a,local,piv,r,wi < 2u,role,d);
    }
    // (`--car-split`) the wheels' finish only where a wheel or a brake is drawn
    if ((ag_fam_role(AG_ROLE_WHEEL) || ag_fam_role(AG_ROLE_BRAKE)) && (ag.misc.z & 8192u) != 0u && ((role == AG_ROLE_WHEEL && family == 5.)
            || (role == AG_ROLE_BRAKE && (family == 4. || family == 5.)))
        && dot(local-piv,local-piv) < 1.21*r*r) {
        return ag_wheel_finish(g,a,local,piv,r,wi < 2u,role,d);
    }
// sf:CAR_SURFACES+
    ag_car_surface(g, in.sf_rest, d.px);
// sf:end
    if (family == 4.) {
        let radius = length(local.yz - piv.yz);
        let visible = 1. - smoothstep(0.0006, 0.0024, d.px);
        let rings = sin(radius * 2617.994) * visible * amount;
        (*g).s.rough = clamp((*g).s.rough + 0.045 * rings, 0.04, 1.);
        (*g).s.albedo *= 1. + 0.08 * rings;
        if (d.px < 0.006 && ag_controls.params.w > 0.) {
            let rust_mask = smoothstep(0.64,0.93,st_noise((local.yz-piv.yz)*27.));
            let loss = rust_mask*ag_controls.params.w*(1.-smoothstep(0.002,0.006,d.px));
            let seam = abs(st_noise((local.yz-piv.yz)*61.)-0.5);
            let fissure = (1.-smoothstep(0.,0.035,seam))*loss*visible;
            (*g).s.albedo = mix((*g).s.albedo,vec3f(0.14,0.061,0.03),loss)*(1.-0.62*fissure);
            (*g).s.metal *= 1.-loss;
            (*g).s.rough = mix((*g).s.rough,0.82,loss);
        }
    } else if (family == 5. || family == 6. || family == 9.) {
        let uv = select(local.xy, local.zy, abs(nb.x) > abs(nb.z));
        let surface_uv = select(uv, local.xz, abs(nb.y) > max(abs(nb.x), abs(nb.z)));
        if (family != 9.) { ag_trim_surface(g,a,local,nb,surface_uv,in.uv,d.px,family); }
        let visible = 1. - smoothstep(0.0008, 0.003, d.px);
        var grain = 0.;
        if (family == 9. && !mapped) {
            let cell = fract(surface_uv / 0.014) - 0.5;
            if (dot(cell, cell) < amount * 0.31831 && d.px < 0.007) { ag_hole = true; }
            (*g).s.albedo *= mix(1., 1. - amount, smoothstep(0.005, 0.009, d.px));
// sf:CAR_SURFACES-
        } else if (family != 9. && visible > 0.) {
            if (family == 6.) {
                let weave = cos(surface_uv * 3141.593);
                grain = weave.x * weave.y;
            } else {
                grain = st_noise(surface_uv * 520.) - 0.5;
            }
            grain *= visible * amount;
            (*g).s.albedo *= 1. + 0.13 * grain;
            (*g).s.rough = clamp((*g).s.rough + 0.055 * grain, 0.04, 1.);
// sf:end
        }
    }
    switch role {
        case 1u, 2u, 6u: {
            if (!ag_fam_role(1u) && !ag_fam_role(2u) && !ag_fam_role(6u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            // Thin glass: a dielectric's reflection over what is behind it.
            var absorb = max(base.base.a, AG_CAR_GLASS_CLEAR);
            if (role == AG_ROLE_LENS) {
                let hi = max(max(base.base.r, base.base.g), base.base.b);
                let tinted = hi - min(min(base.base.r, base.base.g), base.base.b) > 0.5 * hi;
                absorb = select(AG_CAR_LENS_CLEAR, AG_CAR_LENS_TINTED, tinted);
                let red = base.base.r > 2.5 * base.base.g;
                let fill = ag_car_lens(tinted, red, local, md, a, in.agent);
                if (tinted) {
                    // A red or amber cover: a coloured translucent layer lit as
                    // a surface is (by day the light its bowl sends back through
                    // it, its colour twice), what lies behind it showing through
                    // the rest, the lacquer-like gloss over it, its lamp's fill
                    // (the blend takes the layer at its cover).
                    // (a bumper's passive reflector: no bowl behind it, a deeper red)
                    let reflector = red && local.y < AG_CAR_LAMP_LOWEST * md.center.y;
                    (*g).s.albedo = select(AG_CAR_LENS_AMBER_BACK, AG_CAR_LENS_RED_BACK, red) * select(1.0, AG_CAR_REFLECTOR_BACK, reflector);
                    // (`--car-lamps`) the housing's pillow optics through the cover
                    // (`ag_car_facets`): its lamp's fill and, by day, its bowl's
                    // return broken into a grid of glints of the same mean
                    var facets = 1.0;
                    if (SF_CAR_LAMPS && ag_car_lamps_on() && !reflector) {
                        facets = ag_car_facets(select(local.zy, local.xy, abs(nb.z) > 0.5), d.px);
                        (*g).s.albedo = (*g).s.albedo * mix(1.0, facets, 0.5);
                    }
                    (*g).s.metal = 0.0;
                    (*g).s.rough = ag_car_aa(0.35, d.dn);
                    (*g).s.alpha = absorb;
                    (*g).m.flags = (*g).m.flags | F_GLASS;
                    (*g).m.emissive = vec4<f32>(fill * facets / absorb * (1.0 - look.sources.x), 0.0);
                    sky_coat = 1.0;
                    sky_coat_rough = ag_car_aa(AG_CAR_GLASS_COAT_ROUGH + 0.04 * dirt * age, d.dn);
                    k.far = 1u;
                    k.far_rough = sky_coat_rough;
                    return k;
                }
                k.emit = fill;
            }
            (*g).s.albedo = vec3<f32>(0.0);
            (*g).s.metal = 0.0;
            (*g).s.rough = ag_car_aa(AG_CAR_GLASS_ROUGH + 0.05 * dirt * age, d.dn);
            (*g).m.flags = (*g).m.flags | F_GLASS | F_THIN_GLASS;
            (*g).m.thin_absorption = absorb;
            if (family == 2. || family == 3.) {
                (*g).s.rough = ag_car_aa(base.params.x, d.dn);
                (*g).m.thin_absorption = base.base.a;
            }
            sky_coat = 1.0;
            sky_coat_rough = ag_car_aa(AG_CAR_GLASS_COAT_ROUGH + 0.04 * dirt * age, d.dn);
            k.glass = true;
            k.far = 1u;
            k.far_rough = sky_coat_rough;
            if (ag_car_finish_on() && role != AG_ROLE_LENS) {
                ag_cf_glass(g, &k, local, nb, md, age, dirt, rain, drop, d);
            }
// sf:PHOTOREAL+
            // Deep automotive glass tint & rain-washed glossy rear windscreen clarity in drizzle (card5)
            let wet_g = smoothstep(0.08, 0.45, wet);
            (*g).m.thin_absorption = clamp(absorb * mix(1.18, 1.24, wet_g), absorb, 0.94);
            sky_coat_rough = ag_car_aa(mix(AG_CAR_GLASS_COAT_ROUGH + 0.02 * dirt * age, 0.020, wet_g), d.dn);
            k.far_rough = mix(k.far_rough, sky_coat_rough, 0.65 + 0.35 * wet_g);
            k.fx.z = k.fx.z * mix(1.0, 0.25, wet_g);
// sf:end
// sf:CAR_GLASS+
            if (role != AG_ROLE_LENS) {
                ag_cg_pane(g, &k, in, a, md, hs, d); // (`--car-glass-master`) light-through by position and body type
            }
// sf:end
        }
        case 3u: {
            if (!ag_fam_role(3u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            // Rubber: the sidewall's raised lettering on the outer face, road
            // dust on the tread and the lower sidewall. The wheel's own frame:
            // the steer and the spin undone.
            var q = local - piv;
            if (wi < 2u) {
                let cs = cos(a.steer);
                let sn = sin(a.steer);
                q = vec3<f32>(q.x * cs - q.z * sn, q.y, q.x * sn + q.z * cs);
            }
            let rr = length(q.yz) / r;
            let tw = atan2(q.z, q.y) - a.anim;
            let th = tw - floor(tw / 6.2831853) * 6.2831853;
            let outer = q.x * sign(piv.x) > 0.0;
            let side = abs(nb.x) > 0.55;
            var c = select(AG_CAR_RUBBER, (*g).s.albedo, family == 5.);
            var ro = select(0.72, (*g).s.rough, family == 5.);
// sf:CAR_WHEEL_MASTER+
            // (`--car-wheel-master`) the tyre's maps, and the records' rubber (car/tyre/rubber, not an
            // authored atlas's): the sidewall browned toward the bloom by the car's age (a plain
            // per-car input until CM3's car state lands), the tread's face new
            let cm7 = ag_cm7_tyre(g, a, in.wheel_lod, q, piv, wi, tw, distance(in.world, frame.cam_pos.xyz));
            let tread_face = select(!side, cm7.part == 1u, cm7.part != 0u);
            if (base.layer != -2) {
                c = mix(AG_CM7_RUBBER_NEW, AG_CM7_TYRE_BLOOM, select(age, 0., tread_face));
                ro = AG_CM7_RUBBER_ROUGH;
            }
            // the hao masks (build_treads.py: height, occlusion, void or lettering, wear bar or
            // rib), estimate, measured in CM7: the tread's void floor and groove walls (B and
            // the height's low relief) go to the carbon-black base rubber and a duller
            // roughness; the raised TWI bars (A on the selected tiles) keep new rubber and
            // its roughness; the sidewall's own-compound letters and ribs (B and A,
            // car/tyre/rubber lettering_same_compound) read a little darker and rougher (0.85,
            // the old lettering roughness) than the moulded surface
            // (each by its own weight, 0 off its part: no branch, `ag_cp_settle`)
            let void_m = select(0.0, saturate(max(cm7.ink, (1.0 - cm7.height) * 0.5)), cm7.part == 1u);
            let bar_m = select(0.0, cm7.rib, cm7.part == 1u);
            let ink_m = select(0.0, max(cm7.ink, cm7.rib), cm7.part == 2u);
            c = mix(c, AG_CAR_RUBBER, void_m * 0.6);
            ro = mix(ro, 0.9, void_m * 0.4);
            c = mix(c, AG_CM7_RUBBER_NEW, bar_m * 0.5);
            ro = mix(ro, AG_CM7_RUBBER_ROUGH, bar_m * 0.5);
            c = mix(c, AG_CAR_RUBBER, ink_m * 0.35);
            ro = mix(ro, 0.85, ink_m * 0.5);
            if (base.layer != -2) {
                // (`--car-wheel-master`) CM3's age layer (car_age.wgsl) blooms every tyre
                // surface toward AG_WEAR_TYRE_BLOOM; the wheels' records own the sidewall's
                // bloom and keep the tread new, so lend CM3 the brake role for its call (its
                // role weights equal the tyre's for every tell but sun fade, which is 0) and
                // give the tyre's role back after `CAR_WEAR_SURFACE`
                let role_bits = 15u << AG_ROLE_SHIFT;
                (*g).m.flags = ((*g).m.flags & ~role_bits) | (AG_ROLE_BRAKE << AG_ROLE_SHIFT);
                ag_cm7_bloom_guard = true;
            }
// sf:end
// sf:CAR_WHEEL_MASTER-
            if (side && outer && rr > 0.76 && rr < 0.9) {
// sf:end
// sf:CAR_WHEEL_MASTER+
            if (side && outer && rr > 0.76 && rr < 0.9 && !cm7.walled) {
// sf:end
                let cells = max(round(6.2831853 * r / 0.035), 8.0);
                let t = th / 6.2831853 * cells;
                let ci = floor(t);
                let blk = fract(ci / 46.0);
                let gp = vec2<f32>(fract(t), (rr - 0.78) / 0.1);
                let code = ag_car_glyph(u32(st_hash(vec2<f32>(ci, 3.1)) * 20.99));
                let f = vec2<f32>(d.px / (0.035), d.px / (0.1 * r));
                var ink = 0.0;
                if (blk < 0.32 || (blk > 0.5 && blk < 0.62)) {
                    let w = 0.12;
                    if ((code & 1u) != 0u) { ink = max(ink, ag_car_box(gp, vec2<f32>(0.5, 1.0 - w), vec2<f32>(0.32, w), f)); }
                    if ((code & 6u) != 0u) { ink = max(ink, ag_car_box(gp, vec2<f32>(0.8, 0.5), vec2<f32>(w, 0.42), f)); }
                    if ((code & 8u) != 0u) { ink = max(ink, ag_car_box(gp, vec2<f32>(0.5, w), vec2<f32>(0.32, w), f)); }
                    if ((code & 48u) != 0u) { ink = max(ink, ag_car_box(gp, vec2<f32>(0.2, 0.5), vec2<f32>(w, 0.42), f)); }
                    if ((code & 64u) != 0u) { ink = max(ink, ag_car_box(gp, vec2<f32>(0.5, 0.5), vec2<f32>(0.32, w), f)); }
                    ink = mix(0.25, ink, 1.0 - smoothstep(0.15, 0.4, max(f.x, f.y)));
                }
                c = mix(c, AG_CAR_LETTERING, ink * (0.5 + 0.5 * age));
                ro = mix(ro, 0.85, ink);
            }
            let low = 1.0 - smoothstep(-0.2, 0.6, q.y / r);
            let dust = clamp(select(0.25 + 0.55 * low, 0.65, !side) * (0.4 + 0.6 * dirt), 0.0, 1.0);
            (*g).s.albedo = mix(c, AG_CAR_ROAD_DUST, dust * 0.55);
            (*g).s.rough = mix(ro, 0.9, dust);
            (*g).s.metal = 0.0;
            if (ag_car_finish_on() && wet > 0.02) {
                // (`--car-finish`) wet rubber: the water darkens the dust and
                // smooths the tread's face to a sheen
                (*g).s.albedo = mix((*g).s.albedo, AG_CAR_RUBBER * 0.8, wet * 0.7);
                (*g).s.rough = mix((*g).s.rough, AG_CF_WET_RUBBER_ROUGH, wet);
            }
            (*g).s.ao = (*g).s.ao * mix(0.55, 1.0, smoothstep(0.55, 0.95, rr));
// sf:PHOTOREAL+
            // Deep carbon-black tire rubber & wheel-arch grounding (kills chalky grey tires in card3/card5)
            let wet_t = smoothstep(0.08, 0.45, wet);
            (*g).s.albedo = (*g).s.albedo * mix(0.72, 0.44, wet_t);
            (*g).s.rough = mix((*g).s.rough, min((*g).s.rough, 0.24), wet_t * 0.82);
            (*g).s.ao = (*g).s.ao * mix(0.60, 1.0, smoothstep(0.45, 0.92, rr));
// sf:end
        }
        case 4u: {
            if (!ag_fam_role(4u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            let rear = local.z < md.center.z;
            let p = ag_car_plate(in.uv, d.duv, h, dirt, rear);
            (*g).s.albedo = p.rgb;
            (*g).s.rough = p.a;
            (*g).s.metal = 0.0;
            if (TRUE_SOURCES) {
                sky_retro = vec4<f32>(p.rgb, 3.0); // (street_retro.rs) a plate's sheeting
            }
            if (rear && !parked) {
                // the plate lamp, lit with the tail lamps.
                let tail = mix(ag.lamp_tail.x, ag.lamp_tail.y, ag_lamp_night());
                (*g).m.emissive = vec4<f32>(p.rgb * tail * AG_CAR_PLATE_LAMP * select(1.0, ag_lamp_night(), TRUE_SOURCES) * (1.0 - look.sources.x), 0.0);
// sf:CAR_LAMP_MASTER+
                // (`--car-lamp-master`, item 8) the plate under its lamp's illuminance (the
                // record's design, `AG_CAR_PLATE_LX`: twice FMVSS 108 S7.7.13.2's 8 lx), a diffuse
                // face's luminance E rho / pi, lit with the tail lamps
                (*g).m.emissive = vec4<f32>(p.rgb * (ag_lamp_night() * AG_CAR_PLATE_LX / 3.14159265 * ag_lm_units() * (1.0 - look.sources.x)), 0.0);
                // car-beam-site: (*g).m.emissive = vec4<f32>(p.rgb * (ag_car_side_on(ag_lamp_input(a), ag_lamp_night()) * AG_CAR_PLATE_LX / 3.14159265 * ag_lm_units() * (1.0 - look.sources.x)), 0.0);
// sf:end
            }
        }
        case 5u, 10u: {
            if (!ag_fam_role(5u) && !ag_fam_role(10u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            // Chrome and the lamps' reflector bowls: mirrors at the
            // environment's strength; a bowl glows with its lit lamp.
            (*g).s.env = ENV_PAINTED_METAL;
            (*g).s.rough = ag_car_aa((*g).s.rough, d.dn);
            k.far = 2u;
// sf:CAR_DAY_GLASS+
            // A mirror shows the street dimly, never white: in the cabin through the rear window too.
            // (beside the cabin: chrome that faces back, ahead of the B-pillar, at window height)
            let mirror_fr = ag_cg_frame(a.model);
            let wing = (role == AG_ROLE_CHROME) & (nb.z < -0.8) & (local.z > mirror_fr.x) & (local.y > 0.55 * mirror_fr.y);
            if ((in.glass_pane == 8u) | wing) {
                k.cg = AG_CG_MIRROR_R * select(1.0, AG_CG_T_REAR, in.glass_pane == 8u);
            }
            // a mirror's glass: silvered, so the traced passes get its whole reflection to put
            // the street in (a sharp one for the exact rays, rt_mirror.rs ROUGH), in a cabin too
            let coded = materials[in.material];
            if (role == AG_ROLE_CHROME && ((u32(abs(coded.rough_flatten)) >> 11u) & 63u) == AG_SLOT_MIRROR) {
                (*g).s.rough = AG_MIRROR_ROUGH;
                k.cg = AG_MIRROR_R;
                // The glass record already gives total silver reflectance.
                // Keep the model's tint without applying its brightness twice.
                let pigment = (*g).s.albedo;
                let mirror_tint = pigment / max(max(pigment.r, max(pigment.g, pigment.b)), 1e-6);
                ag_silver = mirror_tint * k.cg;
                ag_dg_in = 0.0;
                ag_dg_sun = 0.0;
                // nor the far lamps' glints: on glass this smooth their widened lobe drew soft
                // white discs over the picture
                k.far = 0u;
            }
// sf:end
            if (role == AG_ROLE_REFLECTOR && !parked) {
                let front = local.z > md.center.z;
                // (`--car-lamps`: a front bowl glows with the headlamps alone, not the running lamps' strip)
                let i = ag_lamp(ag_lamp_input(a), select(AG_M_TAIL, select(AG_M_HEAD | AG_M_DRL, AG_M_HEAD, ag_car_lamps_on()), front), local.x);
                let col = select(AG_CAR_LED_RED, select(vec3<f32>(1.0, 0.97, 0.92), vec3<f32>(0.90, 0.97, 1.16), SF_AAA_BRDF), front);
                let ring = 0.6 + 0.4 * sin(length(local.xy - vec2<f32>(sign(local.x) * abs(piv.x) * 0.75, piv.y + 0.28)) / AG_CAR_LED_PITCH * 3.14159);
                (*g).m.emissive = vec4<f32>(col * i * 0.3 * mix(1.0, ring, 1.0 - smoothstep(0.004, 0.012, d.px)) * (1.0 - look.sources.x), 0.0);
            }
        }
        case 7u: {
            if (!ag_fam_role(7u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            // The cabin in its own shade; the screen dark in a parked car.
// sf:CAR_DAY_GLASS-
            (*g).s.ao = (*g).s.ao * AG_CAR_CABIN_AO;
// sf:end
            (*g).m.emissive = (*g).m.emissive * select(0.35, 0.0, parked);
            // a drawn dial's face: dark, white marks lit as the dash is, softly lit from
            // behind by night; past 4 mm a pixel (a few metres off) only the dark face
            if (ag_treatment == 13u) {
                let par = materials[in.material].base;
                var marks = vec2f(0.);
                if (d.px < 0.004) {
                    marks = ag_dial_face(in.uv * 2. - 1., par, d.px / select(0.045, 0.025, par.x > 0.4));
                }
                let red = vec3f(0.45, 0.012, 0.008);
                (*g).s.albedo = mix(mix(vec3f(0.006), vec3f(0.72), marks.x), red, marks.y);
                (*g).s.metal = 0.;
                (*g).s.rough = 0.6;
                let lit = select(0.03, 0., parked);
                (*g).m.emissive = vec4f((vec3f(marks.x) + red * 2. * marks.y) * lit, 0.);
            }
            // a screen's picture in the glow its finish would have had
            if (ag_treatment == 12u && !parked) {
                let y = vec3f(0.2126, 0.7152, 0.0722);
                let day = dot(look.hemi_sky.xyz + look.ambient.xyz + 0.25 * look.key.xyz, y) / LK_PI;
                // (the picture's white is 0.95 x 2.5 of `glow`; by night the finish's own level)
                let glow = max(dot((*g).m.emissive.rgb, y), AG_SCREEN_DAY * day / 2.4);
                let f = d.px / 0.1;
                (*g).s.albedo = vec3f(0.01);
                (*g).m.emissive = vec4f(ag_cockpit_screen(in.uv, a, f, smoothstep(-0.05, 0.12, look.sun.y)) * glow * 2.5, 0.);
            }
            if (ag_car_finish_on()) {
                // (`--car-finish`) matte plastics and cloth in the model's own colours (no
                // sun-lit sheen of a metallic trim), seen through the glass (`ag_car_finish`)
                let screen = base.params.x < 0.1 || family == 5. || family == 6.;
                (*g).s.metal = 0.0;
                (*g).s.rough = select(max((*g).s.rough, AG_CF_CABIN_ROUGH), (*g).s.rough, screen);
                k.fx.y = 1.0;
                ag_cf_cabin = AG_CF_CABIN;
            }
// sf:CAR_GLASS+
            // (`--car-glass-master`) the cabin's light comes in through the glass: the
            // front glass's ahead of the B-pillar, the glass behind's (privacy, film or
            // clear) behind it (`ag_shade` scales the lit colour); with `--car-finish` the
            // cabin's colour (`AG_CF_CABIN`) already holds float glass's light-through once
            k.cg = ag_cg_cabin(ag_cg_frame(a.model), hs, local.z) / select(1.0, dot(AG_CF_GLASS_T, vec3<f32>(0.2126, 0.7152, 0.0722)), k.fx.y > 0.0);
            // (from a seat the street has no pane's colour on it either: the glass's dimming alone)
            ag_cf_cabin = select(AG_CF_CABIN, vec3<f32>(dot(AG_CF_GLASS_T, vec3<f32>(0.2126, 0.7152, 0.0722))), ag_cg_eye_inside(a));
// sf:CAR_DAY_GLASS+
            // (`--car-day-glass`) and of all of it but the sun's, only what the windows leave open
            let inside = ag_dg_panel(true, 0.0, false, k.cg);
            k.cg = inside.x;
            ag_dg_sun = inside.y;
            ag_dg_in = inside.z;
// sf:end
        }
        case 8u: {
            if (!ag_fam_role(8u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            // Wheels: brake dust (dielectric, brown-black) toward the rim and on the front axle.
            let rr = length(local.yz - piv.yz) / r;
            let bd = clamp((0.2 + 0.5 * dirt + select(0.0, 0.2, wi < 2u)) * (0.5 + 0.5 * smoothstep(0.3, 0.75, rr)), 0.0, 0.9);
            (*g).s.albedo = mix((*g).s.albedo, AG_CAR_BRAKE_DUST, bd);
            (*g).s.metal = mix((*g).s.metal, 0.15, bd * 0.8);
            (*g).s.rough = ag_car_aa(mix((*g).s.rough, 0.6, bd), d.dn);
            (*g).s.env = ENV_PAINTED_METAL;
            k.far = 2u;
        }
        case 9u: {
            if (!ag_fam_role(9u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            // Black plastics, sun-faded to a chalky grey on older cars.
            (*g).s.albedo = mix((*g).s.albedo, vec3<f32>(0.055, 0.055, 0.058), age * 0.8);
            (*g).s.rough = ag_car_aa(mix((*g).s.rough, 0.7, age), d.dn);
        }
        case 11u: {
            if (!ag_fam_role(11u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            // A light bar lit only on a moving unit answering a call (a third of
            // them), its halves alternating; dark and clear-red or blue otherwise.
            let answering = !parked && a.speed > 0.5 && h < 0.33;
            let on = answering && ((fract(ag.lamp_misc.z * 1.5) < 0.5) == (local.x > 0.0));
            (*g).s.albedo = (*g).s.albedo * 0.4;
            (*g).m.emissive = vec4<f32>(select(vec3<f32>(0.0), base.emissive.rgb * 6.0 * (1.0 - look.sources.x), on), 0.0);
        }
        case 14u: {
            if (!ag_fam_role(14u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            // (`--car-panels`) a badge: a pressed chrome emblem (`ag_car_badge`)
            if (SF_CAR_PANELS) {
                ag_car_badge(g, in.uv, d, nb, a);
                k.far = 2u;
            } else {
                (*g).s.rough = ag_car_aa((*g).s.rough, d.dn);
            }
        }
        case 12u: {
            if (!ag_fam_role(12u)) {
                return k; // (`--car-split`) no material of this role in the pipeline's draws
            }
            if (family == 5.) {
                // The caliper stays painted, separate from the rotor's wear rings.
                (*g).s.rough = ag_car_aa(base.params.x, d.dn);
                sky_coat = 0.72;
                sky_coat_rough = ag_car_aa(0.13, d.dn);
                return k;
            }
            // (`--car-finish`) a caliper (the painted part of the brake) as street
            // cars carry them: most bare cast iron, some black, a few red, the
            // body's own colour on the rest
            let bh = max(max(base.base.r, base.base.g), base.base.b);
            if (ag_car_finish_on() && bh - min(min(base.base.r, base.base.g), base.base.b) > 0.3 * bh) {
                let hc = st_hash(hs + vec2<f32>(5.1, 8.3));
                let finish = select(select(select((*g).s.albedo, AG_CF_CALIPER_RED, hc < AG_CF_CALIPER_SHARE.z), AG_CF_CALIPER_BLACK, hc < AG_CF_CALIPER_SHARE.y), AG_CF_CALIPER_IRON, hc < AG_CF_CALIPER_SHARE.x);
                (*g).s.albedo = mix(finish, AG_CAR_BRAKE_DUST, 0.3 + 0.4 * dirt);
                (*g).s.metal = select(0.0, 0.4, hc < AG_CF_CALIPER_SHARE.x);
                (*g).s.rough = max((*g).s.rough, 0.55);
            }
            // Discs and calipers: rust on an old or parked car's discs.
            let rust = age * select(0.3, 0.7, parked);
            (*g).s.albedo = mix((*g).s.albedo, vec3<f32>(0.1, 0.045, 0.02), rust);
            (*g).s.rough = ag_car_aa(mix((*g).s.rough, 0.85, rust), d.dn);
            (*g).s.metal = (*g).s.metal * (1.0 - rust);
        }
        default: {
            (*g).s.rough = ag_car_aa((*g).s.rough, d.dn);
        }
    }
    return k;
}

// A car's normal from its refined packing (eo-agents `vehicles::pack_normal_fine`,
// `unpack_normal_fine`; a spare byte of 0, a person's, is never read here):
// the two smaller 8-bit components (by magnitude, the lowest axis on a tie)
// corrected by fourteenths of a step from the spare byte's code, the largest
// from unit length with its 8-bit sign.
fn ag_car_normal(p: vec4<f32>) -> vec3<f32> {
    let q = round(p.xyz * 127.0);
    let b = i32(round(p.w * 127.0));
    let c = b + select(111, 112, b < 0);
    let e1 = f32(c % 15 - 7) / 14.0;
    let e2 = f32(c / 15 - 7) / 14.0;
    let a = abs(q);
    if (a.x >= a.y && a.x >= a.z) {
        let y = (q.y + e1) / 127.0;
        let z = (q.z + e2) / 127.0;
        return vec3<f32>(sign(q.x) * sqrt(max(1.0 - y * y - z * z, 0.0)), y, z);
    }
    if (a.y >= a.z) {
        let x = (q.x + e1) / 127.0;
        let z = (q.z + e2) / 127.0;
        return vec3<f32>(x, sign(q.y) * sqrt(max(1.0 - x * x - z * z, 0.0)), z);
    }
    let x = (q.x + e1) / 127.0;
    let y = (q.y + e2) / 127.0;
    return vec3<f32>(x, y, sign(q.z) * sqrt(max(1.0 - x * x - y * y, 0.0)));
}

// ---- (`--car-panels`; SF_CAR_PANELS, agents.rs `car_wgsl`: compiled out
// without it) A badge (eo-agents `ROLE_BADGE`: a `Badge_*` chrome emblem, its
// vertices' uv its own disc coordinates, 0..1 across and up): a pressed chrome
// emblem, flat across its face with a bevelled rim turning to the side, a
// raised polished ring and a polished bar on a satin field inside it, the
// patterns' mean where a pixel does not resolve them. The mesh is a thin lens
// of a few vertices whose interpolated normals sweep across the whole face, so
// it shaded as a chrome ball mirroring the whole sky round it (a glowing white
// sphere in the low sun); its face now mirrors what stands before it. ----
// The face is flat to this share of the radius; the rim's tilt at the edge
// (radians, 60 degrees); the polished and the satin chrome's roughness.
const AG_CAR_BADGE_FLAT: f32 = 0.86;
const AG_CAR_BADGE_BEVEL: f32 = 1.05;
const AG_CAR_BADGE_POLISH: f32 = 0.06;
const AG_CAR_BADGE_SATIN: f32 = 0.3;
fn ag_car_badge(g: ptr<function, AgSurf>, uv: vec2<f32>, d: AgCarD, nb: vec3<f32>, a: AgAgent) {
    let q = uv * 2.0 - 1.0;
    let r = length(q);
    // the pixel's footprint across the disc (q spans 2 where uv spans 1)
    let f = max(2.0 * max(d.duv.x, d.duv.y), 1e-4);
    // the face's axis (the body's nose or tail) and the way out from its
    // centre (the lens's own normal leans outward from it)
    let axis = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, nb.z >= 0.0));
    let out = normalize(vec3<f32>(nb.x, nb.y, 0.0) + vec3<f32>(0.0, 1e-4, 0.0));
    let bevel = smoothstep(AG_CAR_BADGE_FLAT, 1.0, r);
    let tilt = AG_CAR_BADGE_BEVEL * bevel;
    let n = ag_rotate(a.rot, normalize(axis * cos(tilt) + out * sin(tilt)));
    (*g).s.n = n;
    (*g).n = n;
    // the ring and the bar polished, the field satin, the rim polished
    let ring = smoothstep(0.66 - f, 0.66 + f, r) * (1.0 - smoothstep(0.82 - f, 0.82 + f, r));
    let bar = ag_car_box(q, vec2<f32>(0.0), vec2<f32>(0.42, 0.1), vec2<f32>(f));
    let polish = clamp(max(max(ring, bar), smoothstep(0.84, 0.88, r)), 0.0, 1.0);
    let p = mix(0.45, polish, 1.0 - smoothstep(0.15, 0.4, f));
    // specular anti-aliasing from the bevel's own turn across the pixel (the face does not turn)
    let turn = AG_CAR_BADGE_BEVEL / (1.0 - AG_CAR_BADGE_FLAT) * f;
    (*g).s.rough = ag_car_aa(mix(AG_CAR_BADGE_SATIN, AG_CAR_BADGE_POLISH, p), turn * turn * smoothstep(AG_CAR_BADGE_FLAT - f, AG_CAR_BADGE_FLAT, r));
    (*g).s.metal = 1.0;
    (*g).s.env = ENV_PAINTED_METAL;
}

// A lit lamp's cover: its lamp fills it (the light the lamp's optic and bowl
// spread across it, its colour round the brighter LEDs or bulb, instead of
// lit edges round a dark cover). A red or amber cover is its tail, brake or
// indicator lamp's, a clear one the headlamp's in front, the reversing
// lamp's behind.
fn ag_car_lens(tinted: bool, red: bool, local: vec3<f32>, md: AgModel, a: AgAgent, agent_idx: u32) -> vec3<f32> {
    // a clear front cover glows round its own lamp and is nearly dark a few cm away
    // (the light guide note at AG_CAR_LENS_FILL), not one flat patch
    var spot = 1.0;
    let w = bitcast<u32>(md.wheel[3].w);
    if (!tinted && local.z > md.center.z && (w >> 28u) == 1u) {
        let lamp = vec2<f32>(f32(w & 255u), f32((w >> 8u) & 511u)) / 100.0;
        let d = (vec2<f32>(abs(local.x), local.y) - lamp) / AG_CAR_LENS_SPOT_M;
        spot = mix(AG_CAR_LENS_SPOT_FLOOR, 1.0, exp(-dot(d, d)));
    }
    return spot * ag_car_lens_flat(tinted, red, local, md, a, agent_idx);
}

fn ag_car_lens_flat(tinted: bool, red: bool, local: vec3<f32>, md: AgModel, a: AgAgent, agent_idx: u32) -> vec3<f32> {
    // (`--garage-enclosure`) Parked vehicles inside covered parking garages keep taillight covers dark at night.
    if (look.lx[17].w > 0.0 && ((a.flags & AG_FLAG_PARKED) != 0u || ag_car_parked(a))) {
        return vec3<f32>(0.0);
    }
// sf:CAR_SIGNALS+
    if (SF_CAR_SIGNALS && ag_car_signals_on() && !ag_driven_lamps(a)) {
        return ag_sig_lens(tinted, red, local, md.center, agent_idx);
    }
// sf:end
    var lf = AG_M_REVERSE;
    var col = select(vec3<f32>(1.0, 0.97, 0.92), vec3<f32>(0.90, 0.97, 1.16), SF_AAA_BRDF);
    var hold = 1.0;
    if (tinted) {
        lf = select(AG_M_INDICATOR, AG_M_TAIL, red);
        col = select(AG_CAR_LED_AMBER, AG_CAR_LED_RED, red);
        hold = min(1.0, AG_CAR_LAMP_WHITE / max(ag.lamp_tail.w * look.key.w, 1e-4));
        if (local.y < AG_CAR_LAMP_LOWEST * md.center.y) {
            return vec3<f32>(0.0); // a red reflector in the bumper: no lamp behind it
        }
    } else if (local.z > md.center.z) {
        if (ag_car_parked(a)) {
            return vec3<f32>(0.0); // a parked car's headlamps are off
        }
        // (`--car-lamps`: a clear cover is filled by its headlamps, not the running lamps' strip under it)
        lf = select(AG_M_HEAD | AG_M_DRL, AG_M_HEAD, ag_car_lamps_on());
    }
    // (`--car-lights`) a clear front cover is glass, not a lit panel: its own optics and LEDs show the lamp
    // car-beam-site: if (!tinted && local.z > md.center.z) { return col * ag_lamp(ag_lamp_input(a), lf, local.x) * hold * car_cover_fill(); }
    return col * ag_lamp(ag_lamp_input(a), lf, local.x) * hold * select(AG_CAR_LENS_FILL_CLEAR, AG_CAR_LENS_FILL, tinted);
}

// After look_light: thin glass's reflection (with the lamps' glints the
// coat's gather found, which the thin-glass path leaves out) over its
// opacity, so the blend gives the reflection plus the cabin seen through it
// (look_light's alpha is 1 - the transmittance, (1 - F)(1 - absorption)).
// look_light's range fog (f toward F) stays where it was: what the blend
// adds behind the glass is already fogged, so out = (c - f F + (1 - f) x the
// glints) / alpha + f F gives mix(reflection + T x behind, F, f).
// (`--car-reflections`) the far lights' reflection `far` joins the glints
// (fogged as look_light fogged the rest); a tinted cover's (blended at its
// alpha) over its alpha, so the blend keeps it whole.
fn ag_car_finish(c_in: vec4<f32>, k: AgCar, world: vec3<f32>, g: AgSurf, local: vec3<f32>, px: f32) -> vec4<f32> {
    var c = c_in;
    if (SF_CAR_FINISH && ag_car_finish_on()) {
        c = ag_cf_light(c, k, world, local, g, px); // (`--car-finish`) the cabin's colour, the glass's haze, the flakes' glints
    }
    var far = vec3<f32>(0.0);
    if (SF_CAR_REFLECTIONS && k.far != 0u) {
        let far_occ = g.s.ao * smoothstep(-0.28, 0.08, g.s.n.y);
        if (k.far == 1u) {
// sf:CAR_PAINT_DRAW-
            far = sky_coat * far_occ * ag_car_far_lights(world, g.n, g.v, vec3<f32>(0.04), k.far_rough);
// sf:CAR_PAINT_DRAW+
            far = sky_coat * far_occ * ag_car_far_lights(world, lk_cp_tilt(g.n), g.v, vec3<f32>(0.04), k.far_rough); // (`--car-paint-master`) the lacquer's orange peel
// sf:end
        } else {
            far = far_occ * ag_car_far_lights(world, g.s.n, g.v, mix(vec3<f32>(0.04), g.s.albedo, g.s.metal), g.s.rough);
        }
        if (SF_CAR_FINISH && k.fx.w > 0.0 && px < AG_CF_GLINT_PX) {
            // (`--car-finish`) drops too small for their lens: the lamps they mirror
            // break into a speckle (a fifth of the pixels' drops face the lamp; the
            // mean kept), only where a pixel resolves a glint (`ag_cf_resolved`);
            // further out a frame shows the mean (the lobe `ag_cf_paint` widened)
            let u = ag_cf_cell_hash(local, px, 11.0);
            far = far * mix(1.0, select(0.25, 4.0, u < 0.2), k.fx.w * ag_cf_resolved(px));
        }
// sf:GARAGE_LIGHTS+
        if (SF_REF_LOOKDEV) {
            // (`--ref-lookdev`) Attenuate far outdoor streetlamp reflections on parked cars inside covered garages.
            far = far * gl_e_last;
        }
// sf:end
    }
    if (k.glass) {
        let a = max(c.a, 0.02);
        let f = ag_car_fog(world, g.m);
        let ff = look.fog_color.xyz * f;
        // `look_light` already divided `(indirect_s + direct_s)` by `alpha` on conserved blended
        // `F_THIN_GLASS`; avoid double-dividing `c.rgb - ff` while still dividing the added coat/lamp terms.
        let base_div = select(1.0 / a, 1.0, (SF_GLASS_RT || SF_AAA_BRDF) && ag_fam_blend(g.m.flags));
        return vec4<f32>((c.rgb - ff) * base_div + ((1.0 - f) * (sky_coat_lights + k.emit + far)) / a + ff, a);
    }
    if (SF_CAR_REFLECTIONS && k.far != 0u) {
        let over = select(1.0, 1.0 / max(c.a, 0.02), ag_fam_glass(g.m.flags));
        return vec4<f32>(c.rgb + far * (1.0 - ag_car_fog(world, g.m)) * over, c.a);
    }
    return c;
}

// look_light's range fog at a car's point (its share toward the fog colour).
fn ag_car_fog(world: vec3<f32>, m: Material) -> f32 {
// sf:ENCLOSED_LIGHT+
    // Undo exactly the fog that look_light applied before alpha compensation.
    return lk_fog_out;
// sf:ENCLOSED_LIGHT-
    var vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    if (skyu.flags.x != 0u) {
        let u = max(abs(world.y - look.cam_pos.y) - 20.0, 0.0) / 400.0;
        if (u > 1e-2) {
            vd = vd * (1.0 - exp(-u)) / u;
        }
    }
    return lk_smooth(look.fog.x, look.fog.y, lm_fog_depth(m, vd));
// sf:end
}

// ---- (`--car-reflections`; SF_CAR_REFLECTIONS, look.rs `ShaderFeatures`:
// compiled out without it) The street's brightest lights mirrored in a car
// at any distance. A smooth layer (the lacquer at GGX ~0.04-0.12, glass at
// 0.02, chrome) shows a street lamp, a headlamp or a lit shop window as a
// sharp highlight wherever its reflection finds one, however far the lamp
// is: a mirror's reflection keeps its source's luminance (it shrinks with
// distance, it does not dim), so the clusters' reach, which windows a
// light's irradiance, has no place in it. The lights are the frame's
// brightest toward the eye (the streak list, sky_streaks.wgsl, the wet
// street's), each a sphere of its luminaire's size: the GGX lobe widened by
// the source's angle (as the clusters' specular), the reflected radiance
// never over the lens's luminance (a mirror's bound), the lens's emission
// toward the point at least the share the eye sees of it (as the streaks).
// What the clusters' loop already gave inside a light's reach (its window
// squared) is left out, so nothing counts twice; a lamp with a shadow map
// is hidden where its map says the point does not see it (read 15 cm off
// the body, `AG_CAR_FAR_MAP_OFFSET`).
const AG_CAR_FAR_MAP_OFFSET: f32 = 0.15;
// A light's reflection under this share of the exposure's white skips its map.
const AG_CAR_FAR_MAP_MIN: f32 = 0.002;
// The specular anti-aliasing's variance for the far lights' lobe on paint, x AG_CAR_AA_VARIANCE.
const AG_CAR_FAR_AA: f32 = 4.0;
// A light whose half vector lies where the widened GGX lobe is under 1e-5 of
// its peak leaves the layer nothing a pixel shows: D falls as
// a2^2 / (1 - nh^2 (1 - a2))^2, so past 1 - nh^2 (1 - a2) > sqrt(1e5) a2 its
// shape, map and BRDF are not evaluated (most of the 32 lights, on most of a
// car: the term's cost was the loop over them all).
const AG_CAR_FAR_TAIL: f32 = 316.0;
fn ag_car_far_lights(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    if (!SF_CAR_REFLECTIONS || !SKY_CINE_FULL || !sky_on(skyu.flags.x, SKY_LIGHTS) || !sky_on(skyu.flags.x, SKY_CINEMATIC) || skyu.lights.x == 0u || frame.copy_step.z > 0.5) {
        return vec3<f32>(0.0);
    }
    let g = skyu.lights.yzw;
    let base = g.x * g.y * g.z * (1u + SKY_CLUSTER_CAP);
    let count = min(sky_clusters[base], SKY_STREAK_CAP);
// sf:INTERIOR_VOLUMES_AGENTS+
    let receiver = iv_light_receiver(iv_air(world, n), TRUE_SOURCES && count > 0u);
// sf:end
    var out = vec3<f32>(0.0);
    for (var k = 0u; k < count; k = k + 1u) {
        let li = sky_lights[sky_clusters[base + 1u + k]];
        if (li.pad < -500. && world.y < li.pad + 1000.) { continue; }
        let d = li.pos - world;
        let d2_raw = dot(d, d);
        let d2 = max(d2_raw, 0.04);
        let dist = sqrt(select(d2, max(d2_raw, 1e-8), SF_SOURCE_LIGHTING));
        let l = d / dist;
        let nl = dot(n, l);
        let w = clamp(1.0 - pow(dist / max(li.range, 1e-3), 4.0), 0.0, 1.0);
        let rest = 1.0 - w * w;
        if (nl <= 0.0 || rest <= 0.0) {
            continue;
        }
        var src = SKY_CINE_SRC_STREET;
        if (li.kind == 1u) {
            src = SKY_CINE_SRC_HEADLAMP;
        } else if (li.kind >= 4u) {
            src = 0.5 * sqrt(max(li.size, 0.0));
        }
        src = max(src, 0.02);
        let rc2 = min(rough * rough + src / (2.0 * dist), 1.0);
        let a2 = rc2 * rc2;
        let nh = dot(n, normalize(l + v));
        if (1.0 - nh * nh * (1.0 - a2) > AG_CAR_FAR_TAIL * a2) {
            continue; // past the lobe's tail
        }
        let ca = dot(-l, li.dir);
        var shape = 1.0;
        if (li.kind == 0u) {
            shape = max(sky_cine_cobra(l, li.dir), SKY_CINE_STREAK_LENS);
        } else if (li.kind == 2u || li.kind == 3u) {
            shape = sky_streak_cone(li, ca);
        } else if (li.kind == 1u) {
            let dep = asin(clamp(l.y, -1.0, 1.0)) * 57.29578;
            let hl = normalize(vec2<f32>(-l.x, -l.z) + vec2<f32>(1e-6, 0.0));
            let ha = normalize(vec2<f32>(li.dir.x, li.dir.z) + vec2<f32>(1e-6, 0.0));
            let hr = vec2<f32>(-ha.y, ha.x);
            let side = smoothstep(li.cos_outer, li.cos_inner, dot(hl, ha));
            shape = max(sky_cine_low_beam(dep, atan2(dot(hl, hr), dot(hl, ha)) * 57.29578) * side, SKY_CINE_STREAK_HEAD_LENS * smoothstep(-0.2, 0.2, dot(hl, ha)));
            // car-beam-site: shape = max(car_beam_toward(l, li.dir, li.cos_outer, li.cos_inner, li.size, 100.0), SKY_CINE_STREAK_HEAD_LENS * smoothstep(-0.2, 0.2, dot(hl, ha)));
            if (TRUE_SOURCES && li.size < 0.5) {
                shape = sf_head_lamp_shape(l, li.dir); // (head_lamp.rs) the rule's beam
            }
        } else if (li.kind >= 4u) {
            shape = smoothstep(li.cos_outer, li.cos_inner, ca);
            if (SF_CAR_LAMPS && li.kind == SF_REAR_LAMP_KIND) {
                shape = sf_rear_lamp_shape(-l, li.dir); // (`--car-lamps`) a car's rear lamp's field
            }
        }
        let e = li.intensity * shape * rest / d2 * nl;
        if (e <= 0.0) {
            continue;
        }
// sf:INTERIOR_VOLUMES_AGENTS+
        if (!iv_receives_lamp(receiver, li.pos, (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.)) { continue; }
// sf:end
        let rc = sqrt(rc2);
        var bound = d2 / (LK_PI * src * src * nl);
        if (SF_CAR_LAMPS && li.kind == SF_REAR_LAMP_KIND) {
            // (`--car-lamps`) a rear lamp's mirror image no brighter than the lamp
            // is drawn (its luminance held under AG_CAR_LAMP_WHITE x the
            // exposure's white, `ag_car_prepare`): a chrome badge or a bumper
            // shows a lamp behind the eye as the lamp itself looks, not as a
            // spark over it
            bound = min(bound, AG_CAR_LAMP_WHITE / max(look.key.w * e, 1e-12));
        }
        var c = li.color * e * min(lk_ggx(n, v, l, f0, rc), vec3<f32>(bound));
        // the lamp's map only where its highlight shows (most lights leave a
        // sharp lacquer nothing: four compares a light were the term's cost),
        // looked up off the body: the car is in the map, and its own depth
        // there (a 10 cm texel) would speckle a sharp highlight
        if (LS_SHADER && li.pad >= 1.0 && lk_luma(c) * look.key.w > AG_CAR_FAR_MAP_MIN) {
            c = c * ls_light_visibility(u32(li.pad) - 1u, world + n * AG_CAR_FAR_MAP_OFFSET, n);
        }
        out = out + c;
    }
    return out;
}

// Road grime on a car (`--grime`; in ag_weather's place under the cars'
// materials, at its per-car levels and colours), where the road and the
// weather put it: the tyres' spray as a road film (asphalt fines, tyre and
// brake dust: a dark grey-brown, darker than the airborne dust) densest at
// the sill and fading up the lower body to about the wheels' tops, highest
// just behind each wheel, its top rising and falling slowly along the body
// and broken into run-off drips (3.5 cm across, only where a pixel resolves
// them; the mean otherwise); the grime round each arch; on a dusty car a
// fine film of dust on the roof, bonnet and boot (the surfaces facing up).
// The paint between stays as it is: no blotches, no noise across a panel.
const AG_CAR_ROAD_FILM: vec3<f32> = vec3<f32>(0.12, 0.11, 0.095);
fn ag_car_grime(s: ptr<function, Surface>, local: vec3<f32>, nb: vec3<f32>, piv: vec3<f32>, r: f32, arch: f32, dirt: f32, px: f32) {
    let y = local.y - (piv.y - r);
    let wave = st_noise(vec2<f32>(local.z / 0.45 + local.x * 3.1, dirt * 13.0)) - 0.5;
    let drip = mix(0.5, st_noise(vec2<f32>(local.z / 0.035 + local.x * 7.3, y / 0.5) + dirt * 17.0), wx_keep(0.035, px)) - 0.5;
    let spray = 1.0 - smoothstep(0.0, r * 2.2, abs(local.z - (piv.z - r * 1.3)));
    let top = r * (1.35 + 0.35 * wave + 0.7 * spray);
    let band = (1.0 - smoothstep(top * 0.3, top * (1.0 + 0.3 * drip), y)) * dirt;
    let ring = (1.0 - smoothstep(1.02, 1.5, arch)) * (0.35 + 0.65 * dirt);
    let film = dirt * 0.35 * smoothstep(0.55, 0.9, nb.y);
    (*s).albedo = mix((*s).albedo, AG_CAR_ROAD_FILM, clamp(band * WX_CAR_DUST_COVER, 0.0, 1.0));
    (*s).albedo = mix((*s).albedo, WX_CAR_DUST, clamp(film * 0.45, 0.0, 1.0));
    (*s).albedo = mix((*s).albedo, WX_CAR_GRIME, clamp(ring * WX_CAR_GRIME_COVER, 0.0, 1.0));
    // the film's haze on the lacquer follows the band without its drips: a
    // roughness changing from one pixel to the next sparkles under a lamp.
    let haze = (1.0 - smoothstep(top * 0.3, top, y)) * dirt;
    (*s).rough = clamp(mix((*s).rough, 0.85, max(haze, ring) * 0.8 + film * 0.5), 0.03, 1.0);
}

// ---- (`--car-finish`; SF_CAR_FINISH, look.rs `ShaderFeatures`: compiled out
// without it, `ag.misc.z` bit 2 at run time) The cars' finish as the street
// wears it. Paint: the base coat's metallic flakes glint one by one in the sun
// where a pixel resolves them (a 2 mm pixel holds a few hundred flakes, of
// which only those turned within the sun's quarter-degree of the half vector
// send it to the eye: a count of a mean of a few, a field of sparks over the
// highlight's smooth mean); further out the camera's reconstruction filter and
// its history average a pixel's few glints with its neighbours', so a frame
// shows their mean, the flake lobe, and nothing crawls; the lacquer's orange
// peel (a 4 mm ripple of half a degree, under a pixel at the cards'
// distances) as a slightly wider lobe; road grime where the road and the
// weather put it (`ag_cf_grime`: the tyres' spray, the tail's wake, run-off
// streaks from the glass's foot, settled dust); on old cars the lacquer failed in patches on the
// surfaces facing the sun (chalky, matte, no reflection). Glass: automotive
// float glass is green-grey (iron oxide; ~75 % visible transmission), so the
// cabin behind it, lit through it and seen through it, is dim and green-grey
// rather than the sky's blue; a dust film on the outer face (heaviest on the
// rear glass, light where the wipers sweep) scatters the light round it as a
// haze; the cabin's trim is matte. Rain: beads on the paint (a waxed
// lacquer's 90 degree contact angle) and drops on the glass, running into
// trails on the vertical panes, as lenses of their own normals where a pixel
// resolves them; where it does not, the lamps they mirror break into a speckle
// and the lacquer's lobe widens; wet tyres take a sheen. ----

// The finish's level at run time (agents.rs `AgParams::misc.z` bit 2).
fn ag_car_finish_on() -> bool {
    return SF_CAR_FINISH && SF_CAR_MATERIALS && (ag.misc.z & 4u) != 0u;
}

// Float glass's visible transmittance by colour (soda-lime with ~0.1 % Fe2O3,
// a 4-5 mm pane: ~75 % visible, green); the cabin as the eye sees it: lit
// through the glass (its colour once) and seen through it (its colour again
// over its luminance: the blend takes the scalar transmittance).
const AG_CF_GLASS_T: vec3<f32> = vec3<f32>(0.70, 0.80, 0.74);
const AG_CF_CABIN: vec3<f32> = vec3<f32>(0.633, 0.827, 0.707);
// The cabin's colour for this eye (set with `AgCar::fx` y): from a seat no pane is between, so the
// glass's colour once.
var<private> ag_cf_cabin: vec3<f32>;
// Cabin plastics and cloth: matte (the screen keeps its gloss).
const AG_CF_CABIN_ROUGH: f32 = 0.6;
// The road film: dried asphalt fines, tyre and brake dust (a grey-brown
// lighter than the wet film), its cover at full dirt (densest in each
// wheel's wake, thinner between: its deposit is uneven, `AG_CF_FILM_PATCH_M`),
// and how high it reaches in wheel radii; the tail's wake (the surfaces facing
// back below the rear glass) at this share of the film's cover; the settled
// dust's cover on the surfaces facing up.
const AG_CF_ROAD_FILM: vec3<f32> = vec3<f32>(0.16, 0.145, 0.12);
const AG_CF_FILM_COVER: f32 = 0.85;
const AG_CF_FILM_REACH: f32 = 1.9;
const AG_CF_FILM_PATCH_M: f32 = 0.3;
const AG_CF_WAKE: f32 = 0.7;
const AG_CF_DUST_COVER: f32 = 0.45;
// Run-off: rain off the glass's foot carries the dust down the doors and the
// tail in streaks: one may start in each run of this length along the
// beltline (m), a streak this wide (m), reaching down at most this share of
// the beltline's height, at this share of the film's cover.
const AG_CF_RUN_M: f32 = 0.07;
const AG_CF_RUN_W: f32 = 0.012;
const AG_CF_RUN_REACH: f32 = 0.6;
const AG_CF_RUN_COVER: f32 = 0.55;
// A flake's glint is drawn one by one only where a pixel's footprint is
// under this (m: ~2.5 m from the 1080-line camera); half of it and under in full.
const AG_CF_GLINT_PX: f32 = 0.002;
// Failed lacquer: the share of old cars showing it, the patches' size (m),
// the chalked base under it.
const AG_CF_FAIL_SHARE: f32 = 0.35;
const AG_CF_FAIL_PATCH_M: f32 = 0.22;
const AG_CF_CHALK: vec3<f32> = vec3<f32>(0.62, 0.6, 0.57);
// Metallic flake: flakes a square metre of the base coat (~30 um flakes at
// a third of its area) times a quarter of the sun's solid angle (6.8e-5 sr):
// the expected count of flakes glinting a square metre of footprint per unit
// of the flakes' normal distribution; that distribution a Beckmann (Gaussian)
// one of slope 0.2 (flakes lie within ~11 degrees of the panel: no long tail,
// so the sparks keep to the highlight).
const AG_CF_FLAKE_RATE: f32 = 5100.0;
const AG_CF_FLAKE_SLOPE: f32 = 0.2;
// Orange peel (a ripple of ~4 mm and half a degree: under a pixel at the
// cards' distances): the lacquer's lobe widened by it.
const AG_CF_PEEL_ROUGH: f32 = 0.015;
// The glass's dust film: its scattering albedo at full dirt, its phase
// function's asymmetry (fine dust scatters forward).
const AG_CF_HAZE: f32 = 0.05;
const AG_CF_HAZE_G: f32 = 0.5;
// Rain: beads on the lacquer and drops on the glass (cells, m), the share of
// cells holding one, a drop's radius in cells; wet rubber's roughness.
const AG_CF_BEAD_M: f32 = 0.007;
const AG_CF_DROP_M: f32 = 0.011;
const AG_CF_BEAD_COVER: f32 = 0.65;
const AG_CF_DROP_COVER: f32 = 0.5;
const AG_CF_WET_RUBBER_ROUGH: f32 = 0.32;
// Calipers: the shares of the fleet with bare cast iron, black, red (cumulative;
// the rest keep the body's own painted caliper) and their colours (iron a dull
// grey-brown under brake dust).
const AG_CF_CALIPER_SHARE: vec3<f32> = vec3<f32>(0.65, 0.85, 0.93);
const AG_CF_CALIPER_IRON: vec3<f32> = vec3<f32>(0.11, 0.1, 0.09);
const AG_CF_CALIPER_BLACK: vec3<f32> = vec3<f32>(0.02, 0.02, 0.021);
const AG_CF_CALIPER_RED: vec3<f32> = vec3<f32>(0.3, 0.02, 0.02);

// How much of a glint a pixel of footprint `px` (m) shows one by one (`AG_CF_GLINT_PX`): 1 where it
// resolves the flakes' sparks, 0 where the camera's filter and history show their mean.
fn ag_cf_resolved(px: f32) -> f32 {
    return 1.0 - smoothstep(AG_CF_GLINT_PX * 0.5, AG_CF_GLINT_PX, px);
}

// A pattern of `scale` (m) drawn where it spans three pixels and more, its
// mean where it spans under a pixel and a half (stricter than `wx_keep`: a
// pattern of two or three pixels reads as grain on a car's smooth paint).
fn ag_cf_keep(scale: f32, px: f32) -> f32 {
    return 1.0 - smoothstep(scale * 0.16, scale * 0.33, px);
}

// (`--car-finish`, in `ag_car_grime`'s place) Road grime where the road and the
// weather put it on a car a few weeks from a wash (`dirt` its level, `md` its
// body): the tyres' spray as a grey-brown film densest at the sill, up the
// lower body to about the wheels' tops, highest in each wheel's wake (the
// rear of its arch and the panel behind it) and uneven along the body, its
// upper edge run down in drips; the tail's wake (a hatch, a tailgate, a van's
// doors: the surfaces facing back below the rear glass) dusted by the
// low-pressure air behind the car; run-off streaks from the glass's foot down
// the doors and the tail (each a narrow streak of the film fading downward,
// drawn where a pixel resolves it, its mean cover where not); the dust
// settled on the roof, bonnet and boot, uneven over half a metre; the grime
// round each arch. Every pattern is under the pixel's resolve (`ag_cf_keep`):
// no grain across a panel.
fn ag_cf_grime(s: ptr<function, Surface>, local: vec3<f32>, nb: vec3<f32>, piv: vec3<f32>, r: f32, arch: f32, dirt: f32, px: f32, md: AgModel) {
    let y = local.y - (piv.y - r);
    // the beltline: the glass's foot (the occluder boxes' `belt`, eo-agents `contact_words`), else above the body's middle
    var belt = md.center.y * 1.25;
    if (md.pad.z != 0u) {
        belt = unpack2x16snorm(md.pad.z).x * 32.767;
    }
    let wave = st_noise(vec2<f32>(local.z / 0.45 + local.x * 3.1, dirt * 13.0)) - 0.5;
    let drip = mix(0.5, st_noise(vec2<f32>(local.z / 0.035 + local.x * 7.3, y / 0.5) + dirt * 17.0), ag_cf_keep(0.035, px)) - 0.5;
    let spray = 1.0 - smoothstep(0.0, r * 2.2, abs(local.z - (piv.z - r * 1.3)));
    let lay = st_noise(vec2<f32>(local.z, local.y + local.x * 0.7) / AG_CF_FILM_PATCH_M + vec2<f32>(dirt * 5.3, 1.7));
    let top = r * AG_CF_FILM_REACH * (1.0 + 0.25 * wave + 0.45 * spray);
    // the spray: dense to about half its height, thinning above
    let band = (1.0 - smoothstep(top * 0.45, top * (1.1 + 0.3 * drip), y)) * min(dirt * 1.6, 1.0) * mix(0.65, 1.0, spray) * (0.75 + 0.5 * lay);
    // the wake on the surfaces facing back, below the rear glass, heavier toward the bumper
    let back = smoothstep(0.35, 0.75, -nb.z) * (1.0 - smoothstep(belt * 0.9, belt * 1.02, local.y));
    let wake = back * AG_CF_WAKE * dirt * (0.7 + 0.3 * (1.0 - smoothstep(0.0, belt, local.y))) * (0.8 + 0.4 * lay);
    // run-off streaks on the panels standing up (the side along z, the tail along x)
    var run = 0.0;
    let upright = 1.0 - smoothstep(0.35, 0.6, abs(nb.y));
    if (upright > 0.0 && local.y < belt) {
        let side = abs(nb.x) > abs(nb.z);
        let along = select(local.x, local.z, side);
        let ci = floor(along / AG_CF_RUN_M);
        let salt = select(2.3, 7.9, side) + select(0.0, 3.1, select(nb.z, nb.x, side) < 0.0);
        let hr = st_hash(vec2<f32>(ci + floor(dirt * 61.0), salt));
        let hx = st_hash(vec2<f32>(ci * 1.7 + salt, 4.4));
        let reach = belt * AG_CF_RUN_REACH * (0.3 + 0.7 * hr);
        // down from the beltline, fading toward its foot
        let fall = smoothstep(belt - reach, belt - reach * 0.4, local.y) * (1.0 - smoothstep(belt - 0.015, belt, local.y));
        let w = AG_CF_RUN_W * (0.6 + 0.8 * hx);
        let dx = abs((fract(along / AG_CF_RUN_M) - 0.2 - 0.6 * hx) * AG_CF_RUN_M);
        let line = 1.0 - smoothstep(w * 0.5, w * 0.5 + px, dx);
        let starts = select(0.0, 1.0, hr > 0.5);
        // the mean cover of the streaks where a pixel does not resolve them
        let mean = 0.5 * (w / AG_CF_RUN_M) * 0.7;
        run = mix(mean, line * starts, ag_cf_keep(w * 3.0, px)) * fall * upright * dirt * AG_CF_RUN_COVER;
    }
    let ring = (1.0 - smoothstep(1.02, 1.5, arch)) * (0.35 + 0.65 * dirt);
    // the dust settled on the surfaces facing up, uneven over half a metre
    let lie = st_noise(local.xz / 0.5 + vec2<f32>(dirt * 7.0, 3.1));
    let film = dirt * AG_CF_DUST_COVER * smoothstep(0.5, 0.85, nb.y) * (0.6 + 0.8 * lie);
    let cover = clamp(max(max(band, wake), run) * AG_CF_FILM_COVER, 0.0, 1.0);
    let film_col = select(AG_CF_ROAD_FILM, AG_CF_ROAD_FILM * 0.32, SF_REF_LOOKDEV);
    (*s).albedo = mix((*s).albedo, film_col, cover);
    (*s).albedo = mix((*s).albedo, WX_CAR_DUST, clamp(film, 0.0, 1.0));
    (*s).albedo = mix((*s).albedo, WX_CAR_GRIME, clamp(ring * WX_CAR_GRIME_COVER, 0.0, 1.0));
    // the film's haze on the lacquer follows the cover without its drips and streaks
    // (a roughness changing from one pixel to the next sparkles under a lamp)
    let haze = max((1.0 - smoothstep(top * 0.3, top, y)) * dirt * mix(0.65, 1.0, spray), wake);
    (*s).rough = clamp(mix((*s).rough, 0.85, max(haze, ring) * 0.8 + film * 0.5), 0.03, 1.0);
}

// A drop's lens at a point of the body (its frame `local`, normal `nb`):
// the tilt it gives the normal, in the body's frame (0 off a drop or where a
// pixel `px` does not resolve the cells). Cells on the plane the normal faces
// most, stretched down the vertical panes into running trails.
fn ag_cf_drop(local: vec3<f32>, nb: vec3<f32>, px: f32, cell: f32, cover: f32) -> vec3<f32> {
    let keep = ag_cf_keep(cell, px);
    if (keep <= 0.0) {
        return vec3<f32>(0.0);
    }
    let an = abs(nb);
    var uv = local.xz;
    var tu = vec3<f32>(1.0, 0.0, 0.0);
    var tv = vec3<f32>(0.0, 0.0, 1.0);
    if (an.x > an.y && an.x >= an.z) {
        uv = local.zy;
        tu = vec3<f32>(0.0, 0.0, 1.0);
        tv = vec3<f32>(0.0, 1.0, 0.0);
    } else if (an.z > an.y) {
        uv = local.xy;
        tu = vec3<f32>(1.0, 0.0, 0.0);
        tv = vec3<f32>(0.0, 1.0, 0.0);
    }
    let vert = 1.0 - smoothstep(0.5, 0.8, an.y);
    let q = uv / cell * vec2<f32>(1.0, mix(1.0, 0.35, vert));
    let ci = floor(q);
    if (st_hash(ci + vec2<f32>(7.1, 3.3)) > cover) {
        return vec3<f32>(0.0);
    }
    let c = (vec2<f32>(st_hash(ci + vec2<f32>(1.3, 9.2)), st_hash(ci + vec2<f32>(2.9, 4.4))) - 0.5) * 0.36;
    let rr = 0.18 + 0.2 * st_hash(ci + vec2<f32>(5.7, 0.6));
    let o = (fract(q) - 0.5 - c) * vec2<f32>(1.0, mix(1.0, 2.2, vert));
    let t = length(o) / rr;
    if (t >= 1.0) {
        return vec3<f32>(0.0);
    }
    // a spherical cap: the slope rises to the contact angle at its rim
    let sn = t * 0.85;
    let tilt = (o / max(length(o), 1e-5)) * (sn / sqrt(1.0 - sn * sn)) * keep;
    return tu * tilt.x + tv * tilt.y;
}

// The paint's finish (after the paint's own terms): the failed lacquer on old
// cars, orange peel's lobe, rain beads (`rain` the wet share while it rains,
// `drop` a bead's tilt of the normal where a pixel resolves it); `flake` the
// base coat's metallic share for the sun's glints (`ag_car_finish`).
fn ag_cf_paint(g: ptr<function, AgSurf>, k: ptr<function, AgCar>, local: vec3<f32>, nb: vec3<f32>, h: f32, age: f32, rain: f32, drop: vec3<f32>, flake: f32, d: AgCarD, livery: bool) {
    // the lacquer failed in patches on the surfaces facing the sun (old cars only)
    let fail_car = /* CAR_WEAR_FAIL */ select(0.0, 1.0, st_hash(vec2<f32>(h * 41.0, 2.7)) < AG_CF_FAIL_SHARE) * smoothstep(0.55, 0.9, age);
    if (fail_car > 0.0 && !livery) {
        let blot = st_noise(local.xz / AG_CF_FAIL_PATCH_M + vec2<f32>(h * 13.0, 1.9));
        let failed = smoothstep(0.35, 0.8, nb.y) * fail_car * smoothstep(0.45, 0.6, blot);
        (*g).s.albedo = mix((*g).s.albedo, (*g).s.albedo * 0.55 + AG_CF_CHALK * dot((*g).s.albedo, vec3<f32>(0.3333)) * 0.6 + vec3<f32>(0.03), failed);
        (*g).s.rough = mix((*g).s.rough, 0.7, failed);
        (*g).s.metal = (*g).s.metal * (1.0 - failed);
        sky_coat = sky_coat * (1.0 - 0.9 * failed);
    }
    // orange peel (a 4 mm ripple: under a pixel at the cards' distances) as the lacquer's wider lobe
    sky_coat_rough = sky_coat_rough + select(AG_CF_PEEL_ROUGH, AG_CF_PEEL_ROUGH * 0.40, SF_REF_LOOKDEV || SF_AAA_BRDF);
    if (rain > 0.0) {
        // beads: their lenses where a pixel resolves them; a wider lobe and the lamps' speckle where not
        let unres = 1.0 - ag_cf_keep(AG_CF_BEAD_M, d.px);
        sky_coat_rough = sky_coat_rough + 0.05 * unres * rain;
        (*k).far_rough = mix((*k).far_rough, max((*k).far_rough, 0.12), unres * rain);
        (*k).fx.w = unres * rain;
        (*g).n = normalize((*g).n + drop - (*g).n * dot((*g).n, drop));
    }
    // Unresolved flakes are represented by the metallic base coat.
    (*k).fx.x = select(flake, 0., lk_coupe_finish);
}

// The glass's finish: its dust film (`k.fx.z`, the haze `ag_car_finish` lights)
// and, in rain, its drops (`drop` as `ag_cf_paint`'s); `md` the body.
fn ag_cf_glass(g: ptr<function, AgSurf>, k: ptr<function, AgCar>, local: vec3<f32>, nb: vec3<f32>, md: AgModel, age: f32, dirt: f32, rain: f32, drop: vec3<f32>, d: AgCarD) {
    // the film: heaviest on the rear glass (the wake's spray), lightest on a
    // windscreen the wipers keep, thicker toward each pane's foot, dried spots in it
    let rear = smoothstep(0.2, 0.6, -nb.z);
    let screen = smoothstep(0.3, 0.7, nb.z);
    let foot = 1.0 - smoothstep(md.center.y, md.center.y + 0.5 * md.radius, local.y);
    let spots = mix(0.5, st_noise(local.xy / 0.012 + local.zz * 37.0), ag_cf_keep(0.012, d.px));
    var haze = AG_CF_HAZE * dirt * (0.35 + 0.65 * age) * (1.0 + 1.5 * rear - 0.6 * screen) * (0.6 + 0.6 * foot) * (0.75 + 0.5 * spots);
    // the glass's outer face reflects the street as its base does: by the sky
    // the ambient volume sees along it (look_light's coat takes the occlusion
    // only with a class set; the glass's own, so its strength is unchanged)
    sky_coat_env = look.env_class.y;
    if (rain > 0.0) {
        let unres = 1.0 - ag_cf_keep(AG_CF_DROP_M, d.px);
        (*k).far_rough = mix((*k).far_rough, 0.15, unres * rain);
        (*k).fx.w = unres * rain;
        (*g).n = normalize((*g).n + drop - (*g).n * dot((*g).n, drop));
        haze = haze * (1.0 - 0.6 * rain); // the rain washes the film off
    }
    (*k).fx.z = haze;
}
// sf:CAR_PAINT_DRAW+

// (`--car-paint-master`, CM4 of Docs/CAR-MATERIALS-PLAN.md; eo-render
// agents_car_paint.rs) The paint as layers, every value from car-paint.json: the base
// coat's flakes take AG_CP_FLAKE_SHARE of a metallic colour's reflectance in a lobe of
// their own (roughness AG_CP_FLAKE_ROUGH, AG_CP_FLAKE_ALBEDO its directional albedo per
// unit F0), the pigment the rest; a solid colour is all pigment. The flakes glint in
// look_light (`lk_cp_sparkle`) from AG_CP_FLAKE_DENSITY of them per m^2, their normals'
// GGX alpha AG_CP_FLAKE_SLOPE, each sending a light into AG_CP_FLAKE_CONE (sr) but for
// AG_CP_FLAKE_MIRROR of them, mirrors (the sparks), out to a footprint of
// AG_CP_GLINT_PX. The lacquer's
// orange peel (AG_CP_PEEL_M across, AG_CP_PEEL_SLOPE its rms tilt) is drawn where a
// pixel resolves it; further out the lacquer's wider lobe (`ag_cf_paint`) is its mean.
const AG_CP_FLAKE_SHARE: f32 = 0.9;
const AG_CP_FLAKE_ALBEDO: f32 = 0.85;
const AG_CP_FLAKE_ROUGH: f32 = 0.25;
const AG_CP_FLAKE_PALE: f32 = 0.06;
const AG_CP_FLAKE_SLOPE: f32 = 0.0625;
const AG_CP_FLAKE_DENSITY: f32 = 2.2e9;
const AG_CP_FLAKE_CONE: f32 = 0.1;
const AG_CP_FLAKE_MIRROR: f32 = 0.0033;
const AG_CP_GLINT_PX: f32 = 0.006;
const AG_CP_GLINT_GAIN: f32 = 16.0;
const AG_CP_PEEL_M: f32 = 0.004;
const AG_CP_PEEL_SLOPE: f32 = 0.001;
const AG_CP_BARE_F0: f32 = 0.04;

// The paint's layers for look_light (`lk_cp_*`): `cov` the flakes' coverage of the
// base coat (0 a solid colour, 1 a metallic), `local` the point in the body's frame,
// `nb` its normal there. The sun's glints are the lobes' own (look_light), so
// `ag_cf_light`'s are off (`fx.x`). The paint's metalness is spent on its flakes, so
// `s.metal` holds the paint's share of the surface from here (1: all paint) until
// `ag_cp_settle`: each layer over the paint (CM3's dirt and wear, CM9's stickers, CM11's
// marks) already takes its own cover out of it.
fn ag_cp_paint(g: ptr<function, AgSurf>, k: ptr<function, AgCar>, a: AgAgent, local: vec3<f32>, nb: vec3<f32>, d: AgCarD, cov: f32, film: f32, coated: bool) {
    let c = saturate(cov);
    let share = c * AG_CP_FLAKE_SHARE;
    lk_cp_on = true;
    // car-paint.json: the flakes return the paint's colour, and the lacquer takes its own
    // share (agents_car_paint.rs COAT). AG_CAR_BASE_COAT (car-finishes.json) also stands for
    // that lacquer, so give it back on flake paint that had it (`coated`).
    let back = select(1.0, 1.0 / mix(1.0, AG_CAR_BASE_COAT, c), coated);
    lk_cp_flake = vec2<f32>(share / AG_CP_FLAKE_ALBEDO, 1.0 - share) * back;
    (*g).s.metal = 1.0;
    // the flakes' own lobe: only the film of grime over them (`film`) and a solid colour keep the finish's roughness
    let flaked = ag_car_aa(AG_CP_FLAKE_ROUGH, d.dn);
    (*g).s.rough = mix(flaked, max((*g).s.rough, flaked), max(film, 1.0 - c));
    lk_cp_spark = vec4<f32>(d.px, AG_CP_FLAKE_DENSITY * c, AG_CP_FLAKE_SLOPE, AG_CP_GLINT_PX);
    lk_cp_pos = local;
    lk_cp_gain = AG_CP_GLINT_GAIN;
    lk_cp_cone = AG_CP_FLAKE_CONE;
    lk_cp_mirror = AG_CP_FLAKE_MIRROR;
    // Orange peel is a wave AG_CP_PEEL_M across: keep its normal ripple until a pixel
    // spans most of a wave (fading 35 % to 85 % of it), wider than the generic 2-3 px
    // pattern fade; past it the lacquer's wider lobe (ag_cf_paint) carries its mean.
    let keep = 1.0 - smoothstep(AG_CP_PEEL_M * 0.35, AG_CP_PEEL_M * 0.85, d.px);
    // two value noises across the panel (st_noise's rms about its mean, 0.18 each); no branch
    // (`ag_cp_settle`)
    let uv = select(local.xy, local.zy, abs(nb.x) > abs(nb.z));
    let q = select(uv, local.xz, abs(nb.y) > max(abs(nb.x), abs(nb.z))) / AG_CP_PEEL_M;
    let r = vec2<f32>(st_noise(q), st_noise(q + vec2<f32>(29.0, 6.0))) - 0.5;
    let t = ag_rotate(a.rot, vec3<f32>(r.x, r.y, r.x - r.y));
    lk_cp_peel = (t - (*g).n * dot(t, (*g).n)) * (AG_CP_PEEL_SLOPE / 0.25 * keep);
    (*k).fx.x = 0.0;
}

// After every layer over the paint, before the light: the flakes keep the paint's share
// of the surface that is left, and what covers or replaces it (dust, film, vinyl, primer,
// plastic, another car's paint) reflects off its own face, a dielectric's AG_CP_BARE_F0,
// over its whole diffuse. A surface all paint is left as `ag_cp_paint` set it, to the bit.
// Both sides are computed and selected: a branch few pixels take, deep in a shader this long,
// loses values kept since its start (Apple's compiler; look_common.wgsl `lk_sky_sample_flat`).
fn ag_cp_settle(g: ptr<function, AgSurf>) {
    if (!(AG_FAM_PAINT || ag_fam_role(AG_ROLE_LIVERY))) {
        return; // (`--car-split`: a constant)
    }
    let left = select(1.0, saturate((*g).s.metal), lk_cp_on);
    let part = left < 1.0;
    (*g).s.metal = select((*g).s.metal, 0.0, lk_cp_on);
    lk_cp_flake = select(lk_cp_flake, vec2<f32>(lk_cp_flake.x * left, 1.0 - (1.0 - lk_cp_flake.y) * left), part);
    lk_cp_spark.y = lk_cp_spark.y * left;
    lk_cp_bare = AG_CP_BARE_F0 * (1.0 - left);
    // the flakes nearest the lacquer show their metal's own grey (AG_CP_FLAKE_PALE of the lobe), the rest the paint's colour
    let pale = AG_CP_FLAKE_PALE * max((*g).s.albedo.x, max((*g).s.albedo.y, (*g).s.albedo.z)) * lk_cp_flake.x;
    lk_cp_flake.x = lk_cp_flake.x * (1.0 - AG_CP_FLAKE_PALE);
    // the flakes' part of the base's F0: what the glints scale
    let y = dot((*g).s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)) * lk_cp_flake.x + pale;
    lk_cp_part = y / max(y + lk_cp_bare, 1e-6);
    lk_cp_bare = lk_cp_bare + pale;
}
// sf:end

// sf:CAR_DAY_GLASS|SEATED_LIGHT+
// ---- (`--car-day-glass`, `--seated-light`) The light in a cabin, one source for its parts and for
// those seated in it. Nothing here reads the cars' own data: the people's module keeps it.
// A cabin's surfaces see this share of the street and sky (car-glass.json car-glass/cabin/light),
// each part of it through a pane, and look the same at every level of detail.
const AG_CG_OPEN_SHARE: f32 = 0.23;
// The mean reflectance of a cabin's surfaces (car-glass.json car-glass/cabin/bounce), and of the
// glass seen from inside: its two faces' 0.04 each with what bounces between, 2 x 0.04 / 1.04.
const AG_CG_CABIN_RHO: f32 = 0.14;
const AG_CG_GLASS_INNER: f32 = 0.077;
// A driver's hands' and chest's own open share, under the windscreen (a sedan's wheel).
const AG_CG_SEAT_OPEN: f32 = 0.3;
// How many times its bounced light a cabin shows to one seated in it (car-glass/cabin/light seat_fill).
const AG_CG_SEAT_FILL: f32 = 16.0;
// How much of what the windows give a cabin's surfaces it shows at least (car-glass/cabin/light seat_sky).
const AG_CG_SEAT_SKY: f32 = 1.0;
// How many times its other light, the sun's own aside, by day (car-glass/cabin/light seat_lift).
const AG_CG_SEAT_LIFT: f32 = 2.2;
// The isotropic share of the cabin's bounce on one seated, in bounced lights (`ag_dg_bounce`): the
// light that has a direction is `ag_dg_openings`'.
const AG_DG_PERSON_FILL: f32 = 3.0;
// How many times the sky's and street's light on one seated by day, as `AG_CG_SEAT_LIFT` for the
// cabin round them: hands about 100 of 255 beside a sunlit road on the same press picture.
const AG_DG_PERSON_LIFT: f32 = 1.7;
// The sun's roof over one seated, above the car's ground, m.
const AG_DG_SEAT_ROOF: f32 = 1.8;
// The light-through of the glass the seated one's light comes in by: the front's (`AG_CG_T_FRONT`,
// the cars' own, which the people's module does not have).
const AG_DG_SEAT_T: f32 = 0.75;

// The light on a part of a car by a window, for `t` the light-through of the glass there: x what
// all of its light is scaled by, y the share `ag_dg_direct` adds back, z how much of it is in the
// cabin. Sky, street and lamps alike
// reach a cabin only through the share of its view the windows leave open (the lamps' light has no
// roof in its way otherwise), so nothing here knows whether it is day, night or a garage.
// `marked`: inside the cabin. The back of an outer panel (`turned`) is lit by its street side's
// normal, and lacquer (`lacquered`) mirrors a sky no shadow holds back: neither gets the sun back.
fn ag_dg_cabin_share(marked: bool, turned: f32, lacquered: bool, t: f32, open: f32) -> vec3<f32> {
    let part = select(0.0, 1.0, marked);
    let shell = max(turned, select(0.0, part, lacquered));
    let within = max(part, shell);
    return vec3<f32>(mix(1.0, open * t, within), (1.0 - open) * t * part * (1.0 - shell), within);
}

// The bore has no window geometry and uses the live fleet mean.
fn ag_dg_cabin(marked: bool, turned: f32, lacquered: bool, t: f32) -> vec3<f32> {
    return ag_dg_cabin_share(marked, turned, lacquered, t, AG_CG_OPEN_SHARE);
}

// ag_dg_windows measures the local opening directly. Its angular blend
// for a half-turned shell was calibrated to the measured fleet mean of
// 0.23. Keep that normalization fixed when editing the mean for bounce.
const AG_DG_WINDOW_MEAN: f32 = 0.23;
fn ag_dg_panel(marked: bool, turned: f32, lacquered: bool, t: f32) -> vec3<f32> {
    return ag_dg_cabin_share(marked, turned, lacquered, t, AG_DG_WINDOW_MEAN);
}

fn ag_dg_at(lit: vec2<f32>, within: f32, open: f32) -> vec2<f32> {
    return vec2<f32>(lit.x * mix(1.0, open / AG_DG_WINDOW_MEAN, within), lit.y * (1.0 - open) / (1.0 - AG_DG_WINDOW_MEAN));
}

// The seat has its own opening. Window and direct sun shares sum to
// the glass transmission, even at either limit of the fleet mean.
fn ag_dg_seat() -> vec2<f32> {
    return vec2<f32>(AG_CG_SEAT_OPEN, 1.0 - AG_CG_SEAT_OPEN) * AG_DG_SEAT_T;
}

// Only the opaque DI receiver reads this. The material later scales the
// whole forward colour by total. Reserve just the sheltered fraction of
// an eligible lamp here, before that scale. An opaque tint admits nothing.
var<private> ag_dg_lamp: f32;
fn ag_dg_lamp_fraction(total: f32, sheltered: f32) -> f32 {
    if (total <= 0.0) { return 0.0; }
    return sheltered / total;
}

fn ag_dg_seat_day() -> f32 {
    return smoothstep(-0.05, 0.12, look.sun.y);
}

fn ag_dg_seat_lamp(within: f32, window: f32, day: f32) -> f32 {
    let sheltered = within * window * (1.0 - day);
    return ag_dg_lamp_fraction(1.0 - within + sheltered, sheltered);
}

// The sun's own light on a surface after `look_light` (its shadow as found there), and the
// surface's own glow, of `lit`, all of its light; `kept` what is left of both on the way out.
fn ag_dg_direct(g: AgSurf, lit: vec3<f32>, kept: vec3<f32>) -> vec3<f32> {
    // (the surface itself turned to the sun: grain on one that is not, or that it only grazes, took
    // stray texels of the shadow as white specks)
    let faces = smoothstep(0.02, 0.28, dot(g.ng, look.key_dir.xyz));
    let sun = g.s.albedo * (1.0 - g.s.metal) / LK_PI * look.key.xyz * (lk_key_vis * faces * max(dot(g.s.n, look.key_dir.xyz), 0.0));
    return min((sun + g.m.emissive.rgb) * kept, max(lit, vec3<f32>(0.0)));
}

// The light that bounced at least once inside the cabin, spread over all of it as an average: the
// split flux method for daylight in rooms (Hopkinson, Petherbridge and Longmore, Daylighting, 1966),
// E = flux let in x rho / (surface area x (1 - mean reflectance)). The windows are the share
// AG_CG_OPEN_SHARE of the surface, so the flux over the area is `mine` (that share times the glass)
// times the light on the windows: the sky and street on a standing pane, and a quarter of the sun
// (a convex body shows any direction a quarter of its surface on average, Cauchy), where the sun
// reaches the point `roof` over the car. One shadow read, no ray. Night keeps only the night's own
// sky and moon.
fn ag_dg_bounce(g: AgSurf, roof: vec3<f32>, mine: f32) -> vec3<f32> {
    var sky = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 0.5) + look.ambient.xyz + lk_sh(vec3<f32>(1.0, 0.0, 0.0)) * mix(look.ambient.w, 1.0, lk_phys());
// sf:CAR_DAY_GLASS&ENCLOSED_LIGHT|SEATED_LIGHT&ENCLOSED_LIGHT+
    sky = sky * lk_outdoor_visibility;
// sf:CAR_DAY_GLASS|SEATED_LIGHT+
    let sun = look.key.xyz * (0.25 * lk_shadow_tent(roof, vec3<f32>(0.0, 1.0, 0.0)));
    let mean = (1.0 - AG_CG_OPEN_SHARE) * AG_CG_CABIN_RHO + AG_CG_OPEN_SHARE * AG_CG_GLASS_INNER;
    let e = (max(sky, vec3<f32>(0.0)) + sun) * (mine * AG_CG_CABIN_RHO / (1.0 - mean));
    return g.s.albedo * (1.0 - g.s.metal) / LK_PI * e * g.s.ao;
}

// How many times its bounced light a surface of open share `open` shows from the seat: more on what
// faces up and lies under the windows, less in the footwells and on the lining.
fn ag_dg_seat_fill(g: AgSurf, open: f32) -> f32 {
    return 1.0 + AG_CG_SEAT_FILL * (0.75 + 0.25 * g.n.y) * clamp(open / 0.16, 0.35, 1.4);
}

// What one opening of the cabin gives a surface facing `n` (car space): the sky and street seen
// through it, toward `d` (car space, unit), taking `share` of the view from the driver's place.
fn ag_dg_opening(rot: vec4<f32>, n: vec3<f32>, d: vec3<f32>, share: f32) -> vec3<f32> {
    let w = ag_rotate(rot, d);
    let seen = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, smoothstep(-0.25, 0.35, w.y)) + look.ambient.xyz + lk_sh(w) * mix(look.ambient.w, 1.0, lk_phys());
    return max(seen, vec3<f32>(0.0)) * (share * clamp((dot(n, d) + 0.15) / 1.15, 0.0, 1.0));
}

// The sky and street on someone seated, by where they come from (car space: +x the driver's
// window, +z the windscreen): windscreen, the side window at hand, the far one, the rear, and
// what bounces up off lap, seat and dash, warm and dim. The roof and the doors under the glass
// give nothing, so a hand has a lit side and a shaded one.
fn ag_dg_openings(g: AgSurf, rot: vec4<f32>) -> vec3<f32> {
    let n = ag_rotate(vec4<f32>(-rot.xyz, rot.w), g.s.n);
    var e = ag_dg_opening(rot, n, vec3<f32>(0.0, 0.447, 0.894), 0.30);
    e += ag_dg_opening(rot, n, vec3<f32>(0.958, 0.287, 0.0), 0.16);
    e += ag_dg_opening(rot, n, vec3<f32>(-0.920, 0.380, 0.092), 0.05);
    e += ag_dg_opening(rot, n, vec3<f32>(0.0, 0.341, -0.940), 0.03);
    e += max(look.hemi_ground.xyz + look.ambient.xyz, vec3<f32>(0.0)) * vec3<f32>(1.15, 1.0, 0.85) * (0.04 * (0.5 - 0.5 * n.y));
// sf:CAR_DAY_GLASS&ENCLOSED_LIGHT|SEATED_LIGHT&ENCLOSED_LIGHT+
    e = e * lk_outdoor_visibility;
// sf:CAR_DAY_GLASS|SEATED_LIGHT+
    return g.s.albedo * (1.0 - g.s.metal) / LK_PI * e * g.s.ao;
}

// Cloth and skin on someone seated, seen near: the outfit's own colour and normal map stay. Cloth
// gets a weave (3 mm), creases (4 cm) with their shade and a little dye unevenness; skin gets
// pores (2 mm), the blotches of blood under it (2 cm) and a broken shine. All from the bind
// pose's place (metres), so it rides the body and never swims. `px` the pixel's size on it (m):
// the fine part fades out before it would shimmer.
fn ag_dg_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let k = vec3<f32>(127.1, 311.7, 74.7);
    let at = dot(i, k);
    let a = fract(sin(vec4<f32>(at, at + k.x, at + k.y, at + k.x + k.y)) * 43758.547);
    let b = fract(sin(vec4<f32>(at, at + k.x, at + k.y, at + k.x + k.y) + vec4<f32>(k.z)) * 43758.547);
    let c = mix(a, b, u.z);
    return mix(mix(c.x, c.y, u.x), mix(c.z, c.w, u.x), u.y);
}

// `n` tilted by the slope of the noise at `q`, `height` strong.
fn ag_dg_bumped(n: vec3<f32>, q: vec3<f32>, height: f32) -> vec3<f32> {
    let h = ag_dg_noise(q);
    let slope = vec2<f32>(ag_dg_noise(q + vec3<f32>(0.25, 0.0, 0.25)) - h, ag_dg_noise(q + vec3<f32>(0.0, 0.25, 0.0)) - h);
    let t = normalize(cross(n, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-4, 0.0, 0.0));
    return normalize(n - (t * slope.x + cross(n, t) * slope.y) * height);
}

fn ag_dg_cloth(g: AgSurf, local: vec3<f32>, px: f32) -> AgSurf {
    var out = g;
    let fine = 1.0 - smoothstep(0.0006, 0.0015, px);
    let m = vec2<f32>(local.x + 0.7 * local.z, local.y) * (6.2831853 / 0.003);
    let w = sin(m);
    let weave = cos(m) * (0.18 * fine);
    // creases lie across the sleeve more than along it
    let q = local * vec3<f32>(24.0, 36.0, 24.0);
    let n = ag_dg_bumped(g.s.n, q, 1.4);
    let t = normalize(cross(n, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-4, 0.0, 0.0));
    out.s.n = normalize(n - t * weave.x - cross(n, t) * weave.y);
    out.s.albedo = g.s.albedo * (1.0 + 0.09 * w.x * w.y * fine + 0.14 * (ag_dg_noise(local * 210.0) - 0.5) * fine);
    out.s.ao = g.s.ao * mix(0.72, 1.0, smoothstep(0.15, 0.65, ag_dg_noise(q)));
    return out;
}

fn ag_dg_skin(g: AgSurf, local: vec3<f32>, px: f32) -> AgSurf {
    var out = g;
    let fine = 1.0 - smoothstep(0.0008, 0.002, px);
    let pore = ag_dg_noise(local * 520.0) - 0.5;
    let blotch = ag_dg_noise(local * 55.0) - 0.5;
    let mottle = ag_dg_noise(local * 160.0) - 0.5;
    // the same every way: a stretched noise here reads as knitting
    out.s.n = ag_dg_bumped(ag_dg_bumped(g.s.n, local * 520.0, 0.35 * fine), local * 230.0, 0.12 * fine);
    out.s.albedo = g.s.albedo * (vec3<f32>(1.0) + blotch * vec3<f32>(0.16, -0.06, -0.08) + mottle * vec3<f32>(0.05, -0.04, -0.03) + vec3<f32>(0.08 * pore * fine));
    out.s.rough = clamp(g.s.rough - 0.1 + pore * 0.18 * fine + blotch * 0.08, 0.3, 0.9);
    out.s.ao = g.s.ao * (1.0 + 0.16 * min(pore, 0.0) * fine);
    return out;
}

// The hand's own marks, carried as a vertex's place in its swatch (hand_marks.rs): a nail with
// its darker edge, else the redder skin in the folds and the paler, drier skin on the knuckles.
fn ag_dg_hand(g: AgSurf, skin: AgSurf, uv: vec2<f32>) -> AgSurf {
    let at = clamp((fract(uv * 64.0) * 4.0 - vec2<f32>(1.0)) * 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
    // (the plate is smoother than any skin: no pores on it)
    if (g.s.rough < 0.45) {
        var nail = g;
        nail.s.albedo = g.s.albedo * mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.47, 0.45), smoothstep(0.4, 1.0, at.y));
        return nail;
    }
    var out = skin;
    out.s.albedo = skin.s.albedo * mix(vec3<f32>(1.0), vec3<f32>(0.85, 0.68, 0.66), at.x) * mix(vec3<f32>(1.0), vec3<f32>(1.1, 1.05, 1.02), at.y);
    out.s.rough = clamp(skin.s.rough + 0.14 * at.y, 0.3, 0.9);
    out.s.ao = skin.s.ao * (1.0 - 0.18 * at.x);
    return out;
}

// What someone seated gives back, `c` their light as `look_light` left it, `share` (`ag_dg_seat`)
// the windows' and `rot` the car's. By day their light from the sky and street comes through the
// openings by direction (`ag_dg_openings`), by night it is what the city's lamps gave through the
// windows; then the sun where its shadow lets it in and a little of the bounce inside.
fn ag_dg_person(g: AgSurf, c: vec3<f32>, roof: vec3<f32>, share: vec2<f32>, rot: vec4<f32>) -> vec3<f32> {
    let fog = look.fog_color.xyz * lk_fog_out;
    let kept = vec3<f32>(1.0 - lk_fog_out);
    let lit = c - fog;
    // The directional weights were calibrated at the wheel with a 0.30
    // opening and 0.75 transmission. Only the seated share is affected.
    let daylight = ag_dg_openings(g, rot) * kept * AG_DG_PERSON_LIFT * (share.x / (0.30f * 0.75f));
    let windows = mix(lit * share.x, daylight, ag_dg_seat_day());
    // Reflected light comes from the whole cabin, even if this surface
    // faces away from every window.
    let bounce = ag_dg_bounce(g, roof, AG_DG_SEAT_T * AG_CG_OPEN_SHARE) * kept * AG_DG_PERSON_FILL;
    let direct = ag_dg_direct(g, lit, vec3<f32>(1.0 - lk_fog_out));
    // cl:proof if (share.y > 0.0 && any((cl_base * cl_scale > vec3f(0.)) & (lit - cl_base * cl_scale < direct))) { cl_submitted = false; }
    return fog + direct * share.y + windows + bounce;
}
// sf:end

// sf:CAR_GLASS+
// ---- (`--car-glass-master`, CM5 of Docs/CAR-MATERIALS-PLAN.md) The windows' glass: how
// much light each window passes by its position and the body's type, its optics over the
// angle it is seen at, and the film and water spots of the days since the car's wash. The
// numbers are eo-agents/data/car-glass.json (car_records sets the constants below). A
// window passes T0 at normal incidence (the law's and the meters' figure: both faces and the
// glass between): the windscreen (laminated), the front side windows, and the glass behind
// the front doors, where a multipurpose vehicle may carry privacy glass and any car film.
// Each model's frame (eo-agents automotive/glass.rs `frames`): x the B-pillar's z (the
// front doors' glass from there forward), y the glass's top (the body's type), z 1 where
// the body draws each pane as two faces, w left for CM11.
@group(2) @binding(21) var ag_cg_frames: texture_2d<f32>;
const AG_CG_N: f32 = 1.5;
const AG_CG_T_WINDSCREEN: f32 = 0.73;
const AG_CG_T_FRONT: f32 = 0.75;
const AG_CG_T_REAR: f32 = 0.75;
const AG_CG_PRIVACY_SHARE: f32 = 0.65;
const AG_CG_T_PRIVACY: vec2<f32> = vec2<f32>(0.16, 0.29);
const AG_CG_FILM_SHARE: f32 = 0.12;
const AG_CG_T_FILM: f32 = 0.32;
const AG_CG_T_BUS: f32 = 0.55;
const AG_CG_MPV_TOP: f32 = 1.5;
const AG_CG_BUS_TOP: f32 = 2.5;
const AG_CG_SIDE_NX: f32 = 0.6;
const AG_CG_WASH_DAYS: f32 = 30.0;
const AG_CG_FILM_DAYS: f32 = 60.0;
const AG_CG_FILM_ROUGH: f32 = 0.04;
const AG_CG_SPOT_DAYS: f32 = 20.0;
const AG_CG_SPOT_HAZE: f32 = 0.02;

fn ag_cg_frame(model: u32) -> vec4<f32> {
    return textureLoad(ag_cg_frames, vec2<u32>(model % 256u, model / 256u), 0);
}

// Whether the camera is in this car: between its wheels, under the top of its glass, behind the
// windscreen's foot and ahead of the rear axle (a bus's rear seats: as far back as its front).
fn ag_cg_eye_inside(a: AgAgent) -> bool {
    let md = ag_models[a.model];
    let fr = ag_cg_frame(a.model);
    let e = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), look.cam_pos.xyz - a.pos) / a.scale;
    return (abs(e.x) < 0.5 * abs(md.wheel[0].x - md.wheel[1].x)) & (e.y > 0.0) & (e.y < fr.y)
        & (e.z < fr.w) & (e.z > min(2.0 * md.center.z - fr.w, md.wheel[2].z));
}

// How near the camera is to this car's cabin: 1 in it and within 0.7 m of it, 0 from 1.5 m.
fn ag_cg_eye_near(a: AgAgent) -> f32 {
    let md = ag_models[a.model];
    let fr = ag_cg_frame(a.model);
    let e = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), look.cam_pos.xyz - a.pos) / a.scale;
    let lo = vec3<f32>(-0.5 * abs(md.wheel[0].x - md.wheel[1].x), 0.0, min(2.0 * md.center.z - fr.w, md.wheel[2].z));
    let hi = vec3<f32>(-lo.x, fr.y, fr.w);
    return 1.0 - smoothstep(0.7, 1.5, length(max(max(lo - e, e - hi), vec3<f32>(0.0))));
}

// The car's glass behind its front doors, head-on: privacy glass on a multipurpose vehicle
// by the records' share (each such car its own value between the meters' two), a bus's own
// tint, else film by its share, else clear. `hs`: the car's own numbers (`ag_car_prepare`).
fn ag_cg_behind(fr: vec4<f32>, hs: vec2<f32>) -> f32 {
    let mpv = fr.y > AG_CG_MPV_TOP && fr.y <= AG_CG_BUS_TOP;
    // (selects, no branch: `ag_cp_settle`)
    let private_glass = mpv & (st_hash(hs + vec2<f32>(23.1, 7.9)) < AG_CG_PRIVACY_SHARE);
    let filmed = (fr.y <= AG_CG_BUS_TOP) & (st_hash(hs + vec2<f32>(5.7, 31.3)) < AG_CG_FILM_SHARE);
    let film = select(select(AG_CG_T_REAR, AG_CG_T_FILM, filmed), AG_CG_T_BUS, fr.y > AG_CG_BUS_TOP);
    return select(film, mix(AG_CG_T_PRIVACY.x, AG_CG_T_PRIVACY.y, st_hash(hs + vec2<f32>(17.3, 2.9))), private_glass);
}

// The light-through of the glass the cabin's light comes in by at `z` along the body: the
// front glass's ahead of the B-pillar, the glass behind's aft of it.
fn ag_cg_cabin(fr: vec4<f32>, hs: vec2<f32>, z: f32) -> f32 {
    return mix(ag_cg_behind(fr, hs), AG_CG_T_FRONT, smoothstep(fr.x - 0.3, fr.x + 0.3, z));
}

// (CM11) A pane's damage from the car's damage record: x a laminated windscreen's cracks (it
// cracks in place: its gloss broken, still there), y where a tempered side or rear pane has
// fallen out (gone: `ag_shade` writes nothing for it, a blend of zero, no hole). Damage
// photographs 39-43. None here: `--car-damage` splices agents_marks.wgsl's `ag_mk_glass` in.
fn ag_cg_damage(a: AgAgent, local: vec3<f32>, screen: bool) -> vec2<f32> {
    return vec2<f32>(0.0);
}

// A window's light-through and reflection (after `ag_cf_glass`): its T0 by position, seen
// at the eye's angle (each face's Fresnel, the path through the glass 1 / cos of the
// refracted angle; glass.rs `seen`). look_light's thin glass passes (1 - F)(1 - absorption)
// a face and reflects F: one face standing for the whole pane takes both faces' Fresnel and
// the glass in its absorption and its second face's reflection, seen through the pane, in
// the gain `cg` (`ag_shade`); of a pane drawn as two faces the one toward the eye takes the
// glass, the other is the second face (no absorption; its reflection seen through the
// glass; CM3's haze, on the outer face, drawn once). Then the film and the dried water
// spots of the days since the wash, on the face toward the eye.
fn ag_cg_pane(g: ptr<function, AgSurf>, k: ptr<function, AgCar>, in: AgOut, a: AgAgent, md: AgModel, hs: vec2<f32>, d: AgCarD) {
    let fr = ag_cg_frame(a.model);
    let local = in.local;
    // the face's own normal in the body's frame, turned out of the body
    let nraw = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), normalize(in.normal));
    let nout = select(-nraw, nraw, dot(nraw, local - vec3<f32>(0.0, md.center.y, md.center.z)) >= 0.0);
    var side = abs(nout.x) > AG_CG_SIDE_NX;
    var front = select(nout.z > 0.0, local.z >= fr.x, side);
    // (`--car-glass-master`) the pane's class (1 to 4) from the body's glass components: every
    // fragment of a wrapped edge, quarter pane or stretched driver's window stays in it.
    let classed = (in.glass_pane >= 1u) & (in.glass_pane <= 4u);
    side = select(side, (in.glass_pane == 2u) | (in.glass_pane == 3u), classed);
    front = select(front, in.glass_pane <= 2u, classed);
// sf:CAR_DAY_GLASS+
    // (`--car-day-glass`) 9 to 12: the same classes on a level that draws one face a pane where
    // the body's finest level draws two (eo-agents glass.rs `ONE_FACE`)
    let one_face = in.glass_pane > 8u;
    let pane_class = in.glass_pane & 7u;
    side = select(side, (pane_class == 2u) | (pane_class == 3u), one_face);
    front = select(front, pane_class <= 2u, one_face);
// sf:end
// sf:CAR_GLASS+
    // Keep the same side/axle fallback as the pane itself on untagged LODs.
    if (OP_ON) {
        let end = select(5u, 4u, front);
        let door = select(8u, 6u, front) + select(1u, 0u, local.x >= 0.);
        op_uv = in.uv;
        op_car = vec2u(in.agent + 1u, select(end, door, side));
        op_front = dot(ag_rotate(a.rot, nout), (*g).v) >= 0.;
    }
    let screen = front && !side;
    let t0 = select(ag_cg_behind(fr, hs), select(AG_CG_T_FRONT, AG_CG_T_WINDSCREEN, screen), front);
    let nv = saturate(dot((*g).n, (*g).v));
    let f0 = (AG_CG_N - 1.0) * (AG_CG_N - 1.0) / ((AG_CG_N + 1.0) * (AG_CG_N + 1.0));
    let ti = min(t0 / ((1.0 - f0) * (1.0 - f0)), 1.0);
    let fv = glass_schlick(f0, nv, 5.0);
    let ct = sqrt(max(1.0 - (1.0 - nv * nv) / (AG_CG_N * AG_CG_N), 1e-4));
    let tv = pow(ti, 1.0 / ct);
    let near = dot(in.normal, (*g).v) >= 0.0;
    // (selects, no branch: `ag_cp_settle`)
    let faces2 = fr.z > 0.5;
    let absorb = select(1.0 - (1.0 - fv) * tv, select(0.0, 1.0 - tv, near), faces2);
    let cg = select(1.0 + (1.0 - fv) * tv * (1.0 - fv) * tv, select((1.0 - fv) * tv, 1.0, near), faces2);
    (*k).fx.z = select((*k).fx.z, 0.0, faces2 & !near);
    // the days since the wash (a plain per-car draw until CM3's wear layer gives each car its own)
    let days = -AG_CG_WASH_DAYS * log(max(1.0 - st_hash(hs + vec2<f32>(41.3, 13.7)), 1e-4));
    let facing = (fr.z < 0.5) | near;
    let film = AG_CG_FILM_ROUGH * (1.0 - exp(-days / AG_CG_FILM_DAYS));
    sky_coat_rough = select(sky_coat_rough, sqrt(sky_coat_rough * sky_coat_rough + film * film), facing);
    (*k).far_rough = select((*k).far_rough, sqrt((*k).far_rough * (*k).far_rough + film * film), facing);
    (*k).fx.z = (*k).fx.z + select(0.0, AG_CG_SPOT_HAZE * (1.0 - exp(-days / AG_CG_SPOT_DAYS)), facing);
    let dmg = ag_cg_damage(a, local, screen);
    sky_coat_rough = max(sky_coat_rough, dmg.x); // (0 whole: as it was)
    (*g).s.rough = max((*g).s.rough, dmg.x);
    (*g).m.thin_absorption = absorb;
    (*k).cg = select(cg, -1.0, dmg.y > 0.5);
// sf:CAR_DAY_GLASS+
    // (`--car-day-glass`) both faces' reflection and the light-through exactly, so clear glass
    // mirrors more than tinted: `look_light` draws a face as Schlick's `fv` over (1 - fv)(1 -
    // absorption), so each is written as its ratio to that. Of two drawn faces the far one is
    // seen through the near.
    let whole = !faces2 | one_face;
    let o = ag_dg_optics(t0, nv);
    let through = o.z / ((1.0 - fv) * select(1.0 - fv, 1.0, whole));
    (*g).m.thin_absorption = select(max(1.0 - through, 0.0), 0.0, !whole & !near);
    let mirrored = select(select(o.y * (1.0 - fv) / (fv * o.z), o.x / fv, near), (o.x + o.y) / fv, whole);
    (*k).cg = select(mirrored, -1.0, dmg.y > 0.5);
// sf:end
// sf:CAR_GLASS+
}

// sf:end
// sf:CAR_DAY_GLASS+
// ---- (`--car-day-glass`) The windows by day. A cabin is lit only by what comes in through its
// glass, and is seen through the glass again: that is why a car's windows look dark, not black
// glass (its share of the street and sky: `AG_CG_OPEN_SHARE`, above).

// How much of a window's daylight open-sky mix (`ag_shade_all`) is left: 1 where no ray was
// traced for this pixel or it met nothing, 0 where its colour is what the ray saw
// (agents_rt_glass.wgsl `ag_rt_pane`).
var<private> ag_dg_open: f32 = 1.0;

// A mirror's glass (`VehicleMirror`): its place in automotive.rs `SLOTS`, plus one as
// `surface_code` packs it; car mirrors give back some 80 % (silvered, estimate; US FMVSS 111
// asks 35 % at least).
const AG_SLOT_MIRROR: u32 = 20u;
const AG_MIRROR_R: f32 = 0.8;
const AG_MIRROR_ROUGH: f32 = 0.02;
// A cabin mirror: the least a car's mirror may reflect (car-glass/cabin/mirror).
const AG_CG_MIRROR_R: f32 = 0.35;

// The share of the sun's own light, and of a part's own glow, that a surface in a cabin gets back
// after its light was scaled (`ag_dg_cabin` y): the sun's shadow already says where it reaches in.
var<private> ag_dg_sun: f32 = 0.0;
// This cabin surface's own open share (`ag_dg_windows`), and a driver's hands' and chest's, under
// the windscreen (the same windows at a sedan's wheel).
// (0: none was measured for this pixel, the record's share holds; a live record cannot start a variable)
var<private> ag_dg_vis: f32 = 0.0;
// How much of this surface is in a cabin (`ag_dg_cabin` z): there the traced passes change nothing.
var<private> ag_dg_in: f32 = 0.0;
// What a mirror's silvered glass gives back (0: not one). The traced passes get all of it: the
// raster's guess at what stands in the way took three quarters, and the ray itself finds that.
var<private> ag_silver: vec3<f32> = vec3<f32>(0.0);

// (`--car-day-glass`) What one window gives a cabin point: a patch of area `area` at `c`, facing
// `w` out of the car, as a disk's form factor (cos at both ends over pi d^2 + area: 1 up against
// it), times the light seen through it, the sky above the eye line and the street below.
fn ag_dg_pane_light(p: vec3<f32>, n: vec3<f32>, c: vec3<f32>, w: vec3<f32>, area: f32, sky: f32, ground: f32) -> f32 {
    let d = c - p;
    let l = d * inverseSqrt(max(dot(d, d), 1e-6));
    return area * max(dot(n, l), 0.0) * max(dot(w, l), 0.0) / (3.14159 * dot(d, d) + area) * mix(ground, sky, smoothstep(-0.2, 0.3, l.y));
}

// The light a part of a cabin takes through the windows from where it is and the way it faces, as
// a share of what it would take outdoors (in place of the one AG_CG_OPEN_SHARE for all of the
// cabin: the dash top under the windscreen sees about twice it, a footwell a tenth). The body's
// windows from its glass's frame (`fr` y top, w windscreen foot), its track and its middle: the
// windscreen raked 60 degrees, the side and rear windows upright, from a belt line at half the
// glass's top and 0.26 m (cars 0.95 m); under the belt the dash and the doors hide most of them.
fn ag_dg_windows(p: vec3<f32>, n: vec3<f32>, model: u32) -> f32 {
    let md = ag_models[model];
    let fr = ag_cg_frame(model);
    let hw = 0.5 * abs(md.wheel[0].x - md.wheel[1].x);
    // (a bus: its frame's top is its signs' glass; the passengers' windows run from 0.48 to 0.8 of it,
    // one long row, over an open floor)
    let bus = fr.y > AG_CG_BUS_TOP;
    let belt = select(0.5 * fr.y + 0.26, 0.48 * fr.y, bus);
    let h = max(select(fr.y, 0.8 * fr.y, bus) - belt, 0.2);
    let row = select(1.2, 3.0, bus);
    let rear = min(2.0 * md.center.z - fr.w, md.wheel[2].z);
    let sky_c = look.hemi_sky.xyz + look.ambient.xyz;
    let ground_c = look.hemi_ground.xyz + look.ambient.xyz;
    let sky = max(dot(sky_c, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5);
    let ground = max(dot(ground_c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    let cx = clamp(p.x, -0.5 * hw, 0.5 * hw);
    var e = ag_dg_pane_light(p, n, vec3<f32>(cx, belt + 0.5 * h, fr.w - 0.87 * h), vec3<f32>(0.0, 0.866, 0.5), 3.4 * hw * h, sky, ground);
    let z = clamp(p.z, rear + 0.3, max(fr.w - 1.5 * h, rear + 0.3));
    let y = belt + 0.45 * h;
    e += ag_dg_pane_light(p, n, vec3<f32>(0.93 * hw, y, z), vec3<f32>(0.95, 0.31, 0.0), row * h, sky, ground);
    e += ag_dg_pane_light(p, n, vec3<f32>(-0.93 * hw, y, z), vec3<f32>(-0.95, 0.31, 0.0), row * h, sky, ground);
    e += ag_dg_pane_light(p, n, vec3<f32>(cx, belt + 0.6 * h, rear + 0.3), vec3<f32>(0.0, 0.6, -0.8), 1.8 * hw * h, sky, ground);
    let low = mix(select(0.15, 0.55, bus), 1.0, smoothstep(belt - 0.6, belt - 0.05, p.y));
    // (0.8: the patches' overlap and the seats and pillars left out; with it the mean over the dash,
    // wheel, door, seat, headliner and footwell is the 0.23 the rays measured over the fleet)
    return clamp(0.8 * e * low / max(mix(ground, sky, 0.5 * n.y + 0.5), 1e-5), 0.02, 0.55);
}

// sf:CAR_DAY_GLASS&SEATED_LIGHT+
// How much of what a point of the cabin mirrors toward `r` (car space, unit) leaves by the
// windscreen or a side window, over the width of its roughness's lobe: the windows of
// `ag_dg_windows`, as planes.
fn ag_dg_leaves(p: vec3<f32>, r: vec3<f32>, rough: f32, model: u32) -> f32 {
    let md = ag_models[model];
    let fr = ag_cg_frame(model);
    let hw = 0.5 * abs(md.wheel[0].x - md.wheel[1].x);
    let belt = select(0.5 * fr.y + 0.26, 0.48 * fr.y, fr.y > AG_CG_BUS_TOP);
    let h = max(select(fr.y, 0.8 * fr.y, fr.y > AG_CG_BUS_TOP) - belt, 0.2);
    let rear = min(2.0 * md.center.z - fr.w, md.wheel[2].z);
    // the windscreen, raked 60 degrees from its foot
    let w = vec3<f32>(0.0, 0.866, 0.5);
    let t = max(dot(vec3<f32>(0.0, belt, fr.w) - p, w), 0.0) / max(dot(r, w), 0.02);
    let q = p + r * t;
    let s = 0.04 + 0.5 * rough * t;
    let front = smoothstep(-s, s, 0.9 * hw - abs(q.x)) * smoothstep(-s, s, q.y - belt + 0.04) * smoothstep(-s, s, belt + h - q.y) * step(0.02, dot(r, w));
    // the window on the side it goes to
    let ts = max(0.93 * hw - p.x * sign(r.x), 0.0) / max(abs(r.x), 0.02);
    let qs = p + r * ts;
    let ss = 0.04 + 0.5 * rough * ts;
    let side = smoothstep(-ss, ss, qs.y - belt) * smoothstep(-ss, ss, belt + 0.9 * h - qs.y) * smoothstep(-ss, ss, qs.z - rear) * smoothstep(-ss, ss, fr.w - 0.5 * h - qs.z) * step(0.02, abs(r.x));
    // (under the belt the dash and the doors stand in the way, as in `ag_dg_windows`)
    return min(front + side, 1.0) * mix(0.15, 1.0, smoothstep(belt - 0.6, belt - 0.05, p.y));
}

// (car-glass/cabin/light seat_sky) What the windows give a surface of the cabin at `p` (car space),
// from the windows themselves. `look_light` holds the car's roof against it as occlusion and
// `ag_dg_cabin` once more, which left a dash in a tree's shade a tenth of any photographed. Matte:
// the light outdoors on a face turned so, over its share `vis` (`ag_dg_windows`). Sheen: what it
// mirrors where that leaves through glass, most of what a black dash shows at a driver's low angle.
fn ag_dg_through(g: AgSurf, p: vec3<f32>, vis: f32, a: AgAgent) -> vec3<f32> {
    let sh = mix(look.ambient.w, 1.0, lk_phys());
    let on = max(mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 0.5 * g.s.n.y + 0.5) + look.ambient.xyz + lk_sh(g.s.n) * sh, vec3<f32>(0.0));
    let r = reflect(-g.v, g.s.n);
    let seen = max(mix(look.hemi_ground.xyz, look.hemi_sky.xyz, smoothstep(-0.25, 0.35, r.y)) + look.ambient.xyz + lk_sh(r) * sh, vec3<f32>(0.0));
    let out = ag_dg_leaves(p, ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), r), g.s.rough, a.model);
    let f = lk_dfg(max(dot(g.s.n, g.v), 0.05), g.s.rough);
    let sheen = (mix(vec3<f32>(0.04), g.s.albedo, g.s.metal) * f.x + f.y) * out;
    var e = (g.s.albedo * (1.0 - g.s.metal) * on * vis + sheen * seen) * (AG_DG_SEAT_T * g.s.ao / LK_PI);
// sf:CAR_DAY_GLASS&SEATED_LIGHT&ENCLOSED_LIGHT+
    e = e * lk_outdoor_visibility;
// sf:CAR_DAY_GLASS&SEATED_LIGHT+
    return e;
}

// sf:CAR_DAY_GLASS+
// The dials' and screens' own light at night on what is round them, frame units: a cluster
// behind the wheel and a centre screen (their levels below), over the square of the way (`skyu.spare`: units per lux, lamps lit).
// Something of this car stands open (eo-agents occupants/openings.rs: the clip's top bits).
fn ag_leaf_open(a: AgAgent) -> bool {
    return (a.clip >> 28u) != 0u;
}

// In the engine bay ahead of the windscreen's foot or in the boot behind the rear one, between
// the floor pan and the lids.
fn ag_under_lid(p: vec3<f32>, model: u32) -> bool {
    let md = ag_models[model];
    let fr = ag_cg_frame(model);
    let hw = 0.5 * abs(md.wheel[0].x - md.wheel[1].x);
    let rear = min(2.0 * md.center.z - fr.w, md.wheel[2].z);
    return (abs(p.x) < hw) & (p.y > 0.3) & (p.y < 0.5 * fr.y + 0.3) & ((p.z > fr.w - 0.15) | (p.z < rear));
}

// What an open door adds to the share of the sky and street a part near the body's side takes:
// a doorway is about as wide again as the window over it, seen from the sill and the seats.
fn ag_dg_doorway(p: vec3<f32>, model: u32) -> f32 {
    let md = ag_models[model];
    let hw = 0.5 * abs(md.wheel[0].x - md.wheel[1].x);
    return 0.2 * smoothstep(0.35, 0.95, abs(p.x) / max(hw, 0.1));
}

fn ag_dg_dials(p: vec3<f32>, model: u32) -> vec3<f32> {
    let fr = ag_cg_frame(model);
    let belt = 0.5 * fr.y + 0.26;
    let a = p - vec3<f32>(0.37, belt - 0.08, fr.w - 0.45);
    let b = p - vec3<f32>(0.0, belt - 0.12, fr.w - 0.5);
    // (the displays' own night levels, car_screen.wgsl: numerals 30 cd/m2 over 0.003 m2 of
    // ink, about 0.075 cd; the screen 20 cd/m2 over 0.03 m2, 0.6 cd)
    let lux = 0.075 / (dot(a, a) + 0.03) + 0.6 / (dot(b, b) + 0.06);
    return vec3<f32>(0.85, 0.97, 1.15) * (lux * dot(skyu.spare.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

// A partly turned panel can see so little sky that even its outside
// share exceeds the total transmitted light. Keep both shares nonnegative.
fn ag_dg_kept(cg: f32) -> f32 {
    return select(0.0, max(cg - (1.0 - ag_dg_in), 0.0), ag_dg_in > 0.0);
}

fn ag_dg_lift(seat_day: f32) -> f32 {
    return (AG_CG_SEAT_LIFT - 1.0) * seat_day;
}

// Only partly turned panels trade diffuse light with the composite
// while the eye adapts. The trade is linear unless a minimum or a cap
// can intervene. Zero keeps both diffuse terms in the forward colour.
fn ag_dg_panel_gain(cg: f32, held: f32, seat_day: f32, under_lid: bool, compact: bool) -> f32 {
    if (under_lid || seat_day <= 0.0 || held <= 0.0 || held >= cg) {
        return 1.0;
    }
// sf:CAR_DAY_GLASS&SEATED_LIGHT+
    if (ag_dg_vis > 0.0 && AG_CG_SEAT_SKY > 0.0) { return 0.0; }
// sf:CAR_DAY_GLASS+
    if (AG_CG_SEAT_LIFT == 1.0) { return 1.0; }
    // The compact B attachment stores 3x gain in UNORM8 and can clip.
    if (SF_AAA_BRDF || compact) { return 0.0; }
    return 1.0 + ag_dg_lift(seat_day);
}

fn ag_dg_car_lamp(cg: f32, forward: bool) -> f32 {
    return ag_dg_lamp_fraction(cg, select(ag_dg_kept(cg), cg, forward));
}

// Keep the sun and screen outside the eye's adjustment. Apply the
// window minimum once to the adapted light, before the cabin bounce.
fn ag_dg_adapt(lit: vec3f, own: vec3f, through: vec3f, seat_day: f32) -> vec3f {
    let lifted = lit + max(lit - own, vec3f(0.0)) * ag_dg_lift(seat_day);
    let window = through * (AG_CG_SEAT_SKY * seat_day);
    // If removing the lamp would hit the minimum, a single gain does
    // not describe this sample. Keep a genuine zero lamp measurable.
    // cl:proof let cl_unlit = max(lit - own - cl_base * cl_scale, vec3f(0.)) * (1.0 + ag_dg_lift(seat_day));
    // cl:proof if (any((cl_base * cl_scale > vec3f(0.)) & (cl_unlit < window))) { cl_submitted = false; }
    // cl:proof cl_base *= 1.0 + ag_dg_lift(seat_day);
    return lifted + max(window - max(lifted - own, vec3f(0.0)), vec3f(0.0));
}

// What the traced passes may take out of a surface scaled by `cg`, and put theirs in for: nothing
// of what is in a cabin. The windows are solid to their rays, which find a sealed box in there and
// would put its dark in place of what the windows let in. The sun's own share stays whole.
fn ag_dg_traced(cg: f32) -> f32 {
    let mine = ag_dg_kept(cg);
    ag_dg_sun = ag_dg_sun + mine;
    return cg - mine;
}

// How much of the open sky the daylight glass still mixes in, for `day` the day's share.
fn ag_dg_sky(day: f32) -> f32 {
    return 0.55 * day * ag_dg_open;
}

// A pane that passes `t0` head-on, seen at cosine `nv`: x its first face's reflection, y its
// second's through the glass both ways, with what bounces between them, z the light it passes;
// Fresnel's own equations for the two polarisations, their mean (eo-agents glass.rs `pane`).
fn ag_dg_optics(t0: f32, nv_in: f32) -> vec3<f32> {
    let nv = max(nv_in, 0.02);
    let f0 = (AG_CG_N - 1.0) * (AG_CG_N - 1.0) / ((AG_CG_N + 1.0) * (AG_CG_N + 1.0));
    let ct = sqrt(max(1.0 - (1.0 - nv * nv) / (AG_CG_N * AG_CG_N), 1e-4));
    let t = pow(min(t0 / ((1.0 - f0) * (1.0 - f0)), 1.0), 1.0 / ct);
    let r = vec2<f32>((nv - AG_CG_N * ct) / (nv + AG_CG_N * ct), (AG_CG_N * nv - ct) / (AG_CG_N * nv + ct));
    let f = r * r;
    let once = (1.0 - f) * (1.0 - f) / (1.0 - f * f * (t * t));
    return vec3<f32>(0.5 * (f.x + f.y), 0.5 * dot(once, f) * t * t, 0.5 * (once.x + once.y) * t);
}

// (`--car-day-glass`) A car or its driver in a tunnel, before `ag_shade_bore_all` lights it (by the
// bore's lamps and the portal's daylight; the cars' own materials are not drawn there): a window
// passes and mirrors as in the street. Returns what the light is scaled by: the cabin's, through
// its windows; a window's mirror over its blend; else 1.
fn ag_dg_bore(g: ptr<function, AgSurf>, in: AgOut) -> f32 {
    let a = ag_agents[in.agent];
    let kind = ag_models[a.model].model_class;
    let car = ag_car_on() & (kind == AG_VEHICLE);
    let role = ((*g).m.flags >> AG_ROLE_SHIFT) & 15u;
    let fr = ag_cg_frame(a.model);
    let hs = vec2<f32>(f32(a.color & 0xfffu), f32(a.model) + f32((a.color >> 12u) & 0xfffu) * 0.37); // (`ag_car_prepare`'s)
    let away = dot(normalize(in.normal), (*g).v) < 0.0;
    // the pane, one face for both: of two drawn faces the far one draws nothing
    let pane = in.glass_pane & 7u;
    let t0 = select(ag_cg_behind(fr, hs), select(AG_CG_T_FRONT, AG_CG_T_WINDSCREEN, pane == 1u), (pane == 1u) | (pane == 2u));
    let nv = saturate(dot((*g).n, (*g).v));
    let o = ag_dg_optics(t0, nv);
    let window = car & ((role == AG_ROLE_GLASS) | (role == AG_ROLE_GLASS_TINT));
    let hidden = (fr.z > 0.5) & (in.glass_pane <= 8u) & away;
    let alpha = select(max(1.0 - o.z, 0.02), 0.0, hidden);
    (*g).s.albedo = select((*g).s.albedo, vec3<f32>(0.0), window);
    (*g).s.metal = select((*g).s.metal, 0.0, window);
    (*g).s.alpha = select((*g).s.alpha, alpha, window);
    let mirrored = select((o.x + o.y) / (glass_schlick(0.04, nv, 5.0) * max(alpha, 0.02)), 0.0, hidden);
    // the cabin and the shell's inside
    let paint = ((*g).m.flags & AG_M_PAINT) != 0u;
    let interior = role == AG_ROLE_INTERIOR;
    let shell = paint | (role == AG_ROLE_LIVERY) | (role == 0u) | (role == AG_ROLE_TRIM);
    let inside = ag_dg_cabin(interior | (shell & (in.glass_pane == 8u)), 0.0, false, ag_cg_cabin(fr, hs, in.local.z)).x;
    let seated = (kind == AG_PERSON) & ag_in_car(a);
    return select(select(select(1.0, inside, car), AG_CG_OPEN_SHARE * AG_CG_T_FRONT, seated), mirrored, window);
}

// sf:end
// A count of mean `lam` from a uniform `u`: under a mean of one, one or none
// (a Poisson count's first two terms, its mean kept); over it, the mean and
// its spread (sqrt lam) as a uniform of unit variance.
fn ag_cf_count(lam: f32, u: f32) -> f32 {
    return select(select(0.0, 1.0, u < lam), max(lam + sqrt(lam) * (u - 0.5) * 3.4641, 0.0), lam >= 1.0);
}

// A cell of the body no wider than the pixel (its footprint snapped down to an
// octave, so a car's sparks hold as it nears or recedes within it).
fn ag_cf_cell(px: f32) -> f32 {
    return exp2(floor(log2(max(px, 1e-4))));
}

// A uniform hash of a point of the body in its `ag_cf_cell`.
fn ag_cf_cell_hash(local: vec3<f32>, px: f32, salt: f32) -> f32 {
    let cell = ag_cf_cell(px);
    let ci = floor(local / cell);
    return st_hash(vec2<f32>(ci.x + ci.y * 37.13 + salt, ci.z - ci.y * 17.31 + salt * 0.37));
}

// After look_light, the finish's own light: the cabin's colour seen through the
// glass, the glass's haze, the flakes' glints (the sun's share of the base
// coat's lobe redrawn as its count of glinting flakes over their mean).
fn ag_cf_light(c: vec4<f32>, k: AgCar, world: vec3<f32>, local: vec3<f32>, g: AgSurf, px: f32) -> vec4<f32> {
    var o = c;
    if (k.fx.y > 0.0) {
        let ff = look.fog_color.xyz * ag_car_fog(world, g.m);
        o = vec4<f32>((o.rgb - ff) * ag_cf_cabin + ff, o.a);
        // cl:proof cl_base *= ag_cf_cabin;
    }
    let l = look.key_dir.xyz;
    if (k.fx.z > 0.0) {
        // the dust film: single scattering of the sky round it and the sun (its visibility as look_light found it)
        var hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, g.n.y * 0.5 + 0.5) + look.ambient.xyz;
// sf:ENCLOSED_LIGHT+
        hemi = hemi * lk_outdoor_visibility;
// sf:end
        let ct = dot(-l, g.v);
        let gg = AG_CF_HAZE_G;
        let hb = max(1.0 + gg * gg - 2.0 * gg * ct, 1e-4);
        let hg = (1.0 - gg * gg) / (hb * sqrt(hb));
        var sun = look.key.xyz * lk_key_vis * max(dot(g.n, l), 0.0) * hg;
// sf:GARAGE_LIGHTS+
        if (SF_REF_LOOKDEV) {
            hemi = hemi * gl_e_last;
            sun = sun * gl_e_last;
        }
// sf:end
        let veil = k.fx.z * (hemi * g.s.ao + sun) / LK_PI * (1.0 - ag_car_fog(world, g.m));
        o = vec4<f32>(o.rgb + veil, o.a); // (the glass's blend keeps it whole: `ag_car_finish` divides by the alpha)
    }
    if (k.fx.x > 0.0 && lk_key_vis > 0.0) {
        let nl = dot(g.s.n, l);
        if (nl > 0.0) {
            let hv = normalize(l + g.v);
            let nh = max(dot(g.s.n, hv), 1e-3);
            // the flakes' normals (Beckmann, AG_CF_FLAKE_SLOPE) about the half vector
            let c2 = nh * nh;
            let m2 = AG_CF_FLAKE_SLOPE * AG_CF_FLAKE_SLOPE;
            let dgx = exp((c2 - 1.0) / (c2 * m2)) / (LK_PI * m2 * c2 * c2);
            let cell = ag_cf_cell(px);
            let lam = AG_CF_FLAKE_RATE * cell * cell * dgx;
            let resolved = ag_cf_resolved(px);
            if (lam > 1e-3 && resolved > 0.0) {
                // the flakes' lobe from the sun (that D, Kelemen's visibility, the base coat's F0)
                let f0 = mix(vec3<f32>(0.04), g.s.albedo, g.s.metal);
                let lh = max(dot(l, hv), 0.05);
                let mean = look.key.xyz * (lk_key_vis * nl * dgx / (4.0 * lh * lh) * k.fx.x) * f0;
                let n = ag_cf_count(lam, ag_cf_cell_hash(local, px, 3.0));
                let fcc = 0.04 + 0.96 * pow(1.0 - max(dot(g.n, g.v), 0.0), 5.0);
                let under = (1.0 - sky_coat * fcc) * (1.0 - ag_car_fog(world, g.m));
                o = vec4<f32>(max(o.rgb + mean * (n / lam - 1.0) * under * resolved, vec3<f32>(0.0)), o.a);
            }
        }
    }
    return o;
}

// A car (or the player) in a tunnel's bore (`--tunnels`; the feed's
// AGENT_IN_BORE), in pipelines of its own (agents.rs `bore`: agent-opaque
// stands at the edge of what Apple's compiler takes, and a second light loop
// beside look_light's did not compile): lit as the bore's own surfaces are
// (structures.wgsl `sx_bore_light_at`: the clustered lights, the lined bore's
// interreflection, the threshold zone and the portal's daylight by its depth
// in; no sun, sky, rim or environment), its lamps' own glow added.
fn ag_shade_bore(in: AgOut) -> vec4<f32> {
    let c = ag_shade_bore_all(in);
    if (ag_hole) {
        discard;
    }
// sf:SHARED_CITY_VT+
    // Blended glass can sample the atlas, but never requests a page.
    if ((ag_selected.flags & F_BLEND) == 0u) { vt_commit(); }
// sf:end
    return c;
}

fn ag_shade_bore_all(in: AgOut) -> vec4<f32> {
    var g = ag_surface(in, true);
    // No ground-contact patch in a bore: `ag_contact` weighs the city rig's
    // sun, rim and sky, none of which reach in here (the patch would draw
    // black). The body itself is lit by the bore as any agent in one.
    if (SF_PLAYER_CONTACT && (g.m.flags & AG_M_CONTACT) != 0u) {
        ag_hole = true;
    }
// sf:CAR_SIGNALS+
    if (SF_CAR_SIGNALS && ag_car_signals_on() && ag_pipe_cars()) {
        let m_sig = ag_models[ag_agents[in.agent].model];
        if (m_sig.model_class == AG_VEHICLE) {
            g.m.emissive = vec4<f32>(g.m.emissive.rgb + ag_sig_emissive(g.n, in.local, in.agent), 0.0);
// sf:CAR_SIGNALS&CAR_LAMP_MASTER+
            g.m.emissive = vec4<f32>(g.m.emissive.rgb + ag_lm_warn(in.agent, materials[in.material].flags, in.local, g.v), 0.0);
// sf:CAR_SIGNALS+
            let inc = ag_sig_incident(g.s.albedo, g.s.rough, g.n, in.local, in.agent, ag_fam_glass(g.m.flags));
            g.s.albedo = inc.rgb;
            g.s.rough = inc.a;
        }
    }
// sf:end
// sf:!CAR_SIGNALS|!CAR_LAMP_MASTER+
    if (ag_pipe_cars()) {
        g.m.emissive = vec4<f32>(g.m.emissive.rgb + ag_warn_emit(in.agent, materials[in.material].flags, in.local.x), g.m.emissive.w);
    }
// sf:end
    let d = f32(ag_agents[in.agent].flags >> AG_BORE_DEPTH_SHIFT) / AG_BORE_DEPTH_QUANT;
// sf:CAR_DAY_GLASS-
    let c = sx_bore_light_at(g.s, g.m, g.v, in.world, 0u, d);
// sf:CAR_DAY_GLASS+
    let through = ag_dg_bore(&g, in); // (`--car-day-glass`) a cabin and its windows, by the bore's own light
    let bore_lit = sx_bore_light_at(g.s, g.m, g.v, in.world, 0u, d);
    let c = vec4<f32>(bore_lit.rgb * through, bore_lit.a);
// sf:end
// sf:BORE_PROBE+
    let channel = i32(round(look.ao_params.z));
    if (channel == 22) { return vec4f(c.rgb + vec3f(0., 0., lk_luma(g.m.emissive.rgb)), c.a); }
    if (channel == 24) { return vec4f(c.rgb + vec3f(0., lk_luma(g.m.emissive.rgb), 0.), c.a); }
    if (channel >= 18 && channel <= 25) { return c; }
// sf:end
    // (`lights_out`) lamps and lit signs are sources
    return vec4<f32>(c.rgb + g.m.emissive.rgb * (1.0 - look.sources.x), c.a);
}

@fragment
fn agent_fs(in: AgOut /* CAR_WEAR_IN */) -> @location(0) vec4<f32> {
    // CAR_WEAR_FS
    return ag_shade(in);
}

// sf:SHARED_CITY_VT-
// The glass list is grouped by mesh. Only completely covered fragments
// can occlude other meshes before the transparent colour pass. Reuse the
// colour shader's coverage, including cutouts, pane identities and UVs.
@fragment
fn agent_film_depth(in: AgOut /* CAR_WEAR_IN */) -> @location(0) vec4f {
    // CAR_WEAR_FS
    let c = ag_shade(in);
    if (op_pane_row == 0u || ((u32(op_load(op_pane_row + 1u).w) >> 3u) & 255u) != 255u) {
        discard;
    }
    return c;
}
// sf:end

// (`agent_solid`) The depth of the solid part (its colour is not written).
@fragment
fn agent_fs_depth() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}

struct AgIdsOut {
    @location(0) color: vec4<f32>,
    @location(1) ids: vec2<u32>,
};

@fragment
fn agent_fs_ids(in: AgOut /* CAR_WEAR_IN */) -> AgIdsOut {
    // CAR_WEAR_FS
    var out: AgIdsOut;
    out.color = ag_shade(in);
    out.ids = vec2<u32>(0xfffffffeu, in.material);
    return out;
}

@fragment
fn agent_bore_fs(in: AgOut) -> @location(0) vec4<f32> {
    return ag_shade_bore(in);
}

@fragment
fn agent_bore_fs_ids(in: AgOut) -> AgIdsOut {
    var out: AgIdsOut;
    out.color = ag_shade_bore(in);
    out.ids = vec2<u32>(0xfffffffeu, in.material);
    return out;
}

const AG_HAS_RAIL: bool = true;

fn ag_rail_lit() -> bool {
    return (ag.misc.z & 128u) != 0u;
}

// (`--interior-light`) The rail path lights itself, at about 1 of the renderer's
// units, while the station round it is lit at a fifth of that: white paint stood
// at 0.87 beside a floor at 0.05, the track wall burnt out. Inside a station
// (`hall`, 0 in the bore, ramping over 16 m at each platform end) what it lights
// itself is brought to the station's level; a car's saloon, behind its own
// lamps, stays somewhat brighter. Lamps and signs keep their own glow.
const AG_RAIL_HALL_LEVEL: f32 = 0.2;
const AG_RAIL_CABIN_LEVEL: f32 = 0.32;

fn ag_rail_interior(flags: u32) -> bool {
    return (flags & 131072u) != 0u;
}

fn ag_rail_covered(hall: f32, cabin: bool) -> f32 {
    if (!ag_rail_interior(ag.misc.z)) {
        return 1.;
    }
    return mix(1., select(AG_RAIL_HALL_LEVEL, AG_RAIL_CABIN_LEVEL, cabin), saturate(hall));
}

fn ag_rail_layered() -> bool {
    return (ag.misc.z & 256u) != 0u;
}

// Three rows per record, four words per row, twelve two-bit samples per word.
fn ag_rail_mask(base: u32, pixel: vec2u) -> f32 {
    let row = materials[base + pixel.y/3u];
    let bits = select(select(row.base,row.emissive,pixel.y%3u == 1u),row.params,pixel.y%3u == 2u);
    return f32((u32(bits[pixel.x/12u]) >> ((pixel.x%12u)*2u)) & 3u)/3.;
}

// The name shares a single proportional Overpass alphabet across all stops.
// At most six comparisons find the glyph. Preserve letter proportions on
// short plates and shrink long names in both axes before condensing them.
fn ag_rail_print(uv: vec2f, header: vec3f) -> f32 {
    let extent = max(392.,header.z+32.);
    let p = (uv-0.5)*vec2f(extent,min(72.,extent/8.55))+vec2f(header.z*0.5,22.);
    return ag_rail_coverage(p,header);
}

fn ag_rail_coverage(p: vec2f, header: vec3f) -> f32 {
    if (p.x < 0. || p.x >= header.z || p.y < 0. || p.y >= 47.) {
        return 0.;
    }
    var lo = u32(header.x);
    var hi = lo + u32(header.y);
    for (var i = 0; i < 6 && hi-lo > 1u; i++) {
        let mid = (lo+hi)/2u;
        if (p.x < materials[mid].base.x) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let letter = materials[lo].base;
    let q = vec2f(min(46.99,p.x-letter.x),p.y);
    let f = fract(q);
    let o = vec2u(q);
    let g = u32(letter.z);
    let x = vec2u(1,0);
    let y = vec2u(0,1);
    return mix(mix(ag_rail_mask(g,o),ag_rail_mask(g,o+x),f.x),
               mix(ag_rail_mask(g,o+y),ag_rail_mask(g,o+x+y),f.x),f.y);
}

// Rail destination boards share their mesh. Each row in rail_geometry::legend
// packs four five-bit characters exactly in one f32. UV starts at top left.
fn ag_rail_legend(uv: vec2<f32>, color: u32) -> f32 {
    let start = color & 0x00ffffffu;
    let header = materials[start].params.xyz;
    if (ag_rail_lit() && header.y > 0.) {
        return ag_rail_print(uv,header);
    }
    return ag_rail_matrix(uv,start,76.,false);
}

fn ag_rail_matrix(uv: vec2f, start: u32, min_width: f32, lamps: bool) -> f32 {
    let count = materials[start].emissive.w;
    let cols = count * 6.0 - 1.0;
    let p = (uv - 0.5) * vec2<f32>(max(min_width, cols + 4.0), 9.0) + vec2<f32>(cols, 7.0) * 0.5;
    if (p.x < 0.0 || p.x >= cols || p.y < 0.0 || p.y >= 7.0) {
        return 0.0;
    }
    let cell = vec2<u32>(p);
    if (cell.x % 6u == 5u) {
        return 0.0;
    }
    let word = materials[start + cell.x / 24u];
    let row = select(word.base, word.emissive, cell.y >= 4u)[cell.y & 3u];
    let bit = (cell.x / 6u % 4u) * 5u + (4u - cell.x % 6u);
    let corner = abs(fract(p) - 0.5);
    let dots = select(1.0 - smoothstep(0.53, 0.71, length(corner)),
                      1.0 - smoothstep(0.31, 0.56, length(corner)),lamps);
    return f32((u32(row) >> bit) & 1u)*dots;
}

// Fixed-size printed areas use the same coverage buffer as the station
// names. Without the optional face, use the in-house matrix alphabet.
fn ag_rail_words(uv: vec2f, source: f32) -> f32 {
    if (any(uv < vec2f(0.)) || any(uv > vec2f(1.))) { return 0.; }
    let i = u32(source);
    let h = materials[i].params.xyz;
    if (h.y < 1.) { return ag_rail_matrix(uv,i,0.,false); }
    return ag_rail_coverage(vec2f(uv.x*h.z,uv.y*47.),h);
}

const AG_MAP_COLORS = array<vec3f,11>(
    vec3f(.024,.040,.060), vec3f(.075,.126,.196), vec3f(.076,.554,1.24),
    vec3f(.036,.39,.21), vec3f(.64,.06,.06), vec3f(.85,.60,.045),
    vec3f(.87,.25,.06), vec3f(.33,.48,.61), vec3f(.88,.94,1.0),
    vec3f(.006,.009,.015), vec3f(.052,.088,.13)
);
// Original map from rail/passenger_map.rs. No per-car texture upload.
fn ag_map_color(index: u32) -> vec3f {
    return AG_MAP_COLORS[min(10u,index)];
}

fn ag_map_pixel(origin: u32, xy: vec2u) -> vec3f {
    let i = xy.x + xy.y*720u;
    let record = materials[origin + i/72u];
    let channel = (i/24u)%3u;
    let row = select(select(record.base,record.emissive,channel==1u),record.params,channel==2u);
    let word = u32(row[(i/6u)%4u]);
    return ag_map_color((word >> ((i%6u)*4u)) & 15u);
}

// Display behind a reflective perspex face. Train motion is encoded by
// Line::display_position. The fraction reaches zero at each actual dwell.
fn ag_passenger_display(uv: vec2f, dest: u32, header: u32, position: u32, pixel: f32) -> vec3f {
    let words = materials[header].base;
    let routeInfo = materials[header].params;
    let stepIndex = min(position/32u, u32(routeInfo.y)-1u);
    let fraction = f32(position%32u)/32.;
    let here = materials[header+1u+stepIndex].base;
    let ahead = materials[header+1u+min(stepIndex+1u,u32(routeInfo.y)-1u)].base;
    let travelling = fraction > 0.;
    let white = vec3f(.75,.84,.94);
    let ink = vec3f(.006,.018,.034);
    let cyan = vec3f(.016,.39,.66);
    var face = white;
    if (uv.x < .625) {
        let p = clamp(uv * vec2f(1152.,648.)-0.5, vec2f(0.),vec2f(718.99,646.99));
        let a = vec2u(p);
        let m = u32(routeInfo.x);
        let f = fract(p);
        face = mix(mix(ag_map_pixel(m,a),ag_map_pixel(m,a+vec2u(1,0)),f.x),
                   mix(ag_map_pixel(m,a+vec2u(0,1)),ag_map_pixel(m,a+vec2u(1,1)),f.x),f.y);
        // A pixel cannot resolve the fine labels beyond the next aisle.
        face = mix(face,vec3f(.058,.091,.14),smoothstep(.0016,.006,pixel)*.82);
        let d = length(p - mix(here.yz,ahead.yz,fraction));
        face = mix(face, vec3f(1.,.55,.055), .51*(1.-smoothstep(10.,19.,d)));
        face = mix(face, white, 1.-smoothstep(8.5,10.,d));
        face = mix(face, vec3f(.008,.32,.82), 1.-smoothstep(5.,6.5,d));
    } else {
        let q = vec2f((uv.x-.625)/.375, uv.y);
        if (q.y < .288) {
            let caption = select(words.x,words.y,travelling);
            face = mix(face,vec3f(.015,.25,.43),ag_rail_words((q-vec2f(.055,.039))/vec2f(.43,.074),caption));
            let station = select(here.x,ahead.x,travelling);
            let width = min(.91,materials[u32(station)].emissive.w*.071);
            face = mix(face,ink,ag_rail_words((q-vec2f(.052,.109))/vec2f(width,.106),station));
            face *= 1.-.12*smoothstep(.263,.288,q.y);
        } else if (q.y < .442) {
            face = mix(cyan,white,ag_rail_words((q-vec2f(.055,.331))/vec2f(.53,.092),words.w));
        } else {
            // Blue-line colour chip and a front elevation of the car.
            let icon = (q-vec2f(.155,.577))*vec2f(1.,1.5);
            if (max(abs(icon.x),abs(icon.y)) < .106) {
                face = vec3f(.01,.126,.57);
                let h = abs(icon);
                let outline = max(h.x-.058,h.y-.062);
                if (abs(outline)<.007 || (h.x<.053 && icon.y>0.01 && icon.y<.04) ||
                    length(vec2f(h.x-.037,icon.y-.047)) < .011) {face = white;}
            }
            face = mix(face,ink,ag_rail_words((q-vec2f(.305,.494))/vec2f(.57,.067),words.z));
            face = mix(face,ink,ag_rail_words((q-vec2f(.30,.549))/vec2f(.635,.096),f32(dest)));
            let hint = abs(fract((q.x-.08)*5.)-.5);
            if (q.x>.062 && q.x<.94 && (abs(q.y-.799)<.003 || (hint<.041 && abs(q.y-.799)<.017))) {
                face = cyan;
            }
            face = mix(face,ink,ag_rail_words((q-vec2f(.064,.863))/vec2f(.47,.064),materials[header].emissive.z));
        }
    }
    let dots = .025*(1.-smoothstep(.00019,.00079,pixel))*cos(uv.y*4071.5);
    return face*(.93+dots);
}

fn ag_door_notice(uv: vec2f, labels: vec4f) -> vec3f {
    let paper = vec3f(.79,.77,.69);
    let ink = vec3f(.009,.012,.017);
    let red = vec3f(.63,.018,.007);
    let p = (uv-vec2f(.145,.5))*vec2f(3.48,1.);
    if (uv.x<.28) {
        // A leaning figure, jamb, prohibition ring and diagonal.
        let r = length(p);
        let body = abs(p.x + .34*p.y) < .057 && abs(p.y-.036)<.19;
        let head = length(p-vec2f(.09,-.20))<.067;
        let jamb = abs(p.x-.196)<.022 && abs(p.y)<.244;
        let stroke = abs(r-.358)<.038 || (r<.36 && abs(p.y-p.x)<.053);
        return select(select(paper,ink,body||head||jamb),red,stroke);
    }
    if (uv.x>.968 || uv.y<.048 || uv.y>.952) {return paper;}
    if (uv.y<.44) {
        return mix(red,paper,ag_rail_words((uv-vec2f(.386,.066))/vec2f(.473,.358),labels.x));
    }
    return mix(paper,ink,ag_rail_words((uv-vec2f(.287,.526))/vec2f(.669,.298),labels.y));
}

/// (`--muni-lrv4`) What the textured car's named materials are made of: one row
/// for each name of eo_agents::rail::lrv4 `LOOKS`, in its order. The model's
/// file supplies no look. A part with a map (the sign sheet) takes its colour
/// from the map, and no scan. Edit a row and reload this file to tune it in the
/// running game. A row ends with its colour: the three numbers are sRGB 0 to
/// 255, turned linear when the shader is built (exact from 11 up). The traced
/// copy of the car reads lrv4 `PAINT`, which must say the same.
struct AgRailLook {
    family: f32, // the branch below: 3 metal (tool marks from metal 0.3 up), 7 paint under lacquer, 10 floor, 11 seat, 12 cabin panel, 0 plain
    rough: f32,
    metal: f32,
    scan: i32,   // the engine's scanned surface laid over it, -1 for none
    amount: f32, // how much of the scan shows
    flecks: f32, // contrast of the floor's chips
    colour: vec3f, // linear
}
const AG_RAIL_LOOKS: array<AgRailLook, 38> = array<AgRailLook, 38>(
    AgRailLook(7., 0.34, 0., CC0_L_BLUE_METAL_PLATE, 0.105, 0., pow((vec3f(198., 201., 204.)+14.025)/269.025, vec3f(2.4))), // shell: body paint under lacquer
    AgRailLook(7., 0.3, 0., CC0_L_BLUE_METAL_PLATE, 0.105, 0., pow((vec3f(196., 24., 34.)+14.025)/269.025, vec3f(2.4))), // red
    AgRailLook(7., 0.4, 0., CC0_L_BLUE_METAL_PLATE, 0.105, 0., pow((vec3f(124., 130., 136.)+14.025)/269.025, vec3f(2.4))), // skirt
    AgRailLook(7., 0.22, 0., CC0_L_BLUE_METAL_PLATE, 0.055, 0., pow((vec3f(18., 18., 20.)+14.025)/269.025, vec3f(2.4))), // mask: black gloss
    AgRailLook(7., 0.35, 0., -1, 0., 0., pow((vec3f(132., 60., 38.)+14.025)/269.025, vec3f(2.4))), // insulator: glazed ceramic
    AgRailLook(7., 0.3, 0., -1, 0., 0., pow((vec3f(232., 140., 24.)+14.025)/269.025, vec3f(2.4))), // amber: clear reflector plastic
    AgRailLook(3., 0.38, 1., RAIL_METAL009, 0.21, 0., pow((vec3f(150., 148., 144.)+14.025)/269.025, vec3f(2.4))), // steel: bare metal with tool marks
    AgRailLook(3., 0.22, 1., RAIL_METAL009, 0.1, 0., pow((vec3f(178., 176., 172.)+14.025)/269.025, vec3f(2.4))), // tread: polished by the rail
    AgRailLook(3., 0.4, 1., RAIL_METAL009, 0.21, 0., pow((vec3f(170., 104., 66.)+14.025)/269.025, vec3f(2.4))), // copper
    AgRailLook(3., 0.56, 0.5, RAIL_METAL009, 0.21, 0., pow((vec3f(148., 126., 88.)+14.025)/269.025, vec3f(2.4))), // brass
    AgRailLook(3., 0.3, 1., RAIL_METAL009, 0.21, 0., pow((vec3f(188., 188., 186.)+14.025)/269.025, vec3f(2.4))), // stainless
    AgRailLook(3., 0.32, 1., RAIL_METAL009, 0.15, 0., pow((vec3f(172., 173., 172.)+14.025)/269.025, vec3f(2.4))), // seatframe
    AgRailLook(3., 0.6, 0.35, RAIL_METAL009, 0.21, 0., pow((vec3f(52., 54., 57.)+14.025)/269.025, vec3f(2.4))), // gear: anodised roof boxes
    AgRailLook(3., 0.55, 0.45, RAIL_METAL009, 0.21, 0., pow((vec3f(150., 154., 158.)+14.025)/269.025, vec3f(2.4))), // gearlight: anodised covers and grilles
    AgRailLook(3., 0.65, 0.35, RAIL_CONCRETE042A, 0.3, 0., pow((vec3f(128., 123., 116.)+14.025)/269.025, vec3f(2.4))), // resistor: heat-stained cage
    AgRailLook(3., 0.62, 0., RAIL_CONCRETE042A, 0.3, 0., pow((vec3f(66., 66., 66.)+14.025)/269.025, vec3f(2.4))), // truck: painted cast steel
    AgRailLook(3., 0.75, 0., RAIL_CONCRETE042A, 0.3, 0., pow((vec3f(48., 46., 44.)+14.025)/269.025, vec3f(2.4))), // underframe
    AgRailLook(3., 0.5, 0., CC0_L_BLUE_METAL_PLATE, 0.21, 0., pow((vec3f(34., 34., 36.)+14.025)/269.025, vec3f(2.4))), // spring: enamelled bar
    AgRailLook(0., 0.85, 0.2, RAIL_CONCRETE042A, 0.55, 0., pow((vec3f(98., 68., 48.)+14.025)/269.025, vec3f(2.4))), // rust
    AgRailLook(0., 0.9, 0., RAIL_CONCRETE042A, 0.4, 0., pow((vec3f(104., 98., 88.)+14.025)/269.025, vec3f(2.4))), // dust
    AgRailLook(0., 0.8, 0., RAIL_CONCRETE042A, 0.45, 0., pow((vec3f(66., 68., 70.)+14.025)/269.025, vec3f(2.4))), // roof: non-slip coating
    AgRailLook(0., 0.8, 0., RAIL_RUBBER004, 0.32, 0., pow((vec3f(20., 20., 21.)+14.025)/269.025, vec3f(2.4))), // rubber
    AgRailLook(0., 0.55, 0., RAIL_RUBBER004, 0.12, 0., pow((vec3f(24., 24., 26.)+14.025)/269.025, vec3f(2.4))), // blacktrim: moulded plastic
    AgRailLook(0., 0.75, 0., CC0_L_FABRIC030, 0.58, 0., pow((vec3f(26., 26., 28.)+14.025)/269.025, vec3f(2.4))), // bellows: coated fabric
    AgRailLook(10., 0.7, 0., RAIL_RUBBER004, 0.21, 0.45, pow((vec3f(58., 62., 68.)+14.025)/269.025, vec3f(2.4))), // floor: speckled sheet
    AgRailLook(11., 0.42, 0., -1, 0., 0., pow((vec3f(28., 72., 132.)+14.025)/269.025, vec3f(2.4))), // seat: moulded plastic
    AgRailLook(11., 0.42, 0., -1, 0., 0., pow((vec3f(176., 30., 38.)+14.025)/269.025, vec3f(2.4))), // priority
    AgRailLook(12., 0.45, 0., -1, 0., 0., pow((vec3f(206., 207., 204.)+14.025)/269.025, vec3f(2.4))), // lining: wall panels
    AgRailLook(12., 0.55, 0., -1, 0., 0., pow((vec3f(222., 223., 220.)+14.025)/269.025, vec3f(2.4))), // ceiling
    AgRailLook(12., 0.38, 0., -1, 0., 0., pow((vec3f(232., 178., 24.)+14.025)/269.025, vec3f(2.4))), // grip: powder-coated poles
    AgRailLook(0., 0.75, 0., CC0_L_FABRIC030, 0.58, 0., pow((vec3f(38., 40., 44.)+14.025)/269.025, vec3f(2.4))), // driverseat: cloth
    AgRailLook(0., 0.6, 0., RAIL_RUBBER004, 0.12, 0., pow((vec3f(52., 55., 60.)+14.025)/269.025, vec3f(2.4))), // desk: grained plastic
    AgRailLook(0., 0.82, 0., RAIL_RUBBER004, 0.12, 0., pow((vec3f(103., 106., 108.)+14.025)/269.025, vec3f(2.4))), // dash
    AgRailLook(0., 0.45, 0., -1, 0., 0., pow((vec3f(40., 42., 44.)+14.025)/269.025, vec3f(2.4))), // button
    AgRailLook(0., 0.5, 0., -1, 0., 0., pow((vec3f(236., 196., 30.)+14.025)/269.025, vec3f(2.4))), // hazard
    AgRailLook(0., 0.5, 0., -1, 0., 0., pow((vec3f(228., 228., 226.)+14.025)/269.025, vec3f(2.4))), // white
    AgRailLook(0., 0.42, 0., -1, 0., 0., pow((vec3f(255., 255., 255.)+14.025)/269.025, vec3f(2.4))), // decal: printed film, its colour from the sheet
    AgRailLook(0., 0.12, 1., -1, 0., 0., pow((vec3f(214., 214., 214.)+14.025)/269.025, vec3f(2.4))), // reflector: mirror of a lamp
);

// The moving shell takes its texture coordinates from body space so the
// brushed metal stays on the train. On fixed modules the scan is continuous
// across bay boundaries. Gradients supplied by ag_surface before divergence.
fn ag_rail_finish(g: ptr<function, Surface>, m: ptr<function, Material>, a: AgAgent,
                  point: vec3f, uv: vec2f, dx: vec3f, dy: vec3f, normal: vec3f) {
    var family = (*m).params.w;
    let moving = (a.clip & 255u) == 1u;
    let wear = (a.clip & 256u) != 0u;
    let lit = ag_rail_lit();
    let glass = ((*m).flags & F_GLASS) != 0u;
    let layered = moving && ag_rail_layered();
    let cabin_finish = layered && (a.clip & 512u) != 0u;
    let glazing = layered && (a.clip & 1048576u) != 0u;
    // Where a part of the textured car has maps, its grime and wear are in them.
    // Add no pattern. Cabin visibility, lamps, signs and glass still apply.
// sf:PBR_MAPS+
    let mapped = pbr_record != 0u;
// sf:PBR_MAPS-
    let mapped = false;
// sf:end
    // Materials of the textured car name their row from 100 up.
    let named = family >= 100.;
    var own_look = AgRailLook(0., 0., 0., -1, 0., 0., vec3f(0.));
    if (named) {
        own_look = AG_RAIL_LOOKS[min(u32(family) - 100u, 37u)];
        // The scans and tool marks lie in the car's axes. Keep them off a
        // turning wheel (`TURNING`).
        if ((*m).params.z == 7.) { own_look.family = 0.; own_look.amount = 0.; }
        family = own_look.family;
        (*m).params.w = family;
        if (!mapped) {
            (*g).albedo = own_look.colour;
            (*g).rough = own_look.rough;
            (*g).metal = own_look.metal;
        }
    }
    if (!moving && (family == 17. || family == 18.)) {
        let title = a.color & 0x00ffffffu;
        let address = u32(materials[title].params.w);
        var light = vec3f(.74,.83,.89)*ag_rail_legend(uv,title);
        if (address != 0u) {
            let guide = materials[address];
            let direction = min(1u,u32(a.clip_phase));
            if (family == 17.) {
                // Transverse wayfinding above the island, one legend for
                // each direction. Keep the edge stripe visible at distance.
                let x = select(uv.x,1.-uv.x,direction==1u);
                let text = select(.76,.49,direction==1u);
                let plate = (uv-vec2f(select(.159,.15,direction==1u),.069))/vec2f(text,.858);
                let number = (uv-vec2f(select(.035,.872,direction==1u),.09))/vec2f(.075,.82);
                let mark = max(ag_rail_words(plate,guide.params[direction]),
                    ag_rail_words(number,guide.base[direction+2u]));
                light = mix(vec3f(.003,.009,.015),vec3f(.98,1.02,1.06),mark);
                if (x>.125 && x<.134) { light=vec3f(.084,.24,.38); }
            } else {
                // The digital board on each core is sized for these two
                // cells. A zero wait is a boarding train on this track.
                let minutes = min(3u,u32(a.speed));
                let train = ag_rail_matrix((uv-vec2f(.021,.156))/vec2f(.506,.688),
                                           u32(guide.base[direction]),54.,true);
                let status = ag_rail_matrix((uv-vec2f(.556,.156))/vec2f(.415,.688),
                                            u32(guide.emissive[minutes]),46.,true);
                light = vec3f(1.5,.66,.084)*train + select(vec3f(1.43,.66,.083),vec3f(.10,1.18,.48),minutes==0u)*status;
            }
        }
        (*g).albedo=vec3f(.006,.010,.017);
        (*g).rough=.25;
        (*m).emissive=vec4f(light,0.);
        return;
    }
    if (moving && (family == 15. || family == 16.)) {
        let dest = a.color & 0xffffffu;
        let header = u32(materials[dest].params.w);
        if (header != 0u) {
            if (family == 15.) {
                (*g).albedo = vec3f(.006,.009,.012);
                (*g).rough = .105;
                (*m).emissive = vec4f(ag_passenger_display(uv,dest,header,(a.clip>>12u)&255u,
                    max(length(dx),length(dy))),0.);
            } else {
                let margin = min(uv,1.-uv)*vec2f(3.48,1.);
                let spot = st_noise(uv*vec2f(103.,37.));
                let wearEdge = (1.-smoothstep(.003,.043,min(margin.x,margin.y)))*spot;
                let patina = select(0.,wearEdge+.043*spot,wear);
                (*g).albedo = mix(ag_door_notice(uv,materials[header].emissive),vec3f(.26,.19,.122),patina);
                (*g).rough = .31+.29*patina;
            }
        }
        return;
    }
    if (moving && family == 13.) {
        let row = a.color & 0x00ffffffu;
        var board = uv;
        if ((*m).params.z == 6.) {
            // The box beside the front headsign: its first letter, the route,
            // on eleven lamps (eo_agents::rail::lrv4 `ROUTE`).
            let cols = materials[row].emissive.w * 6. - 1.;
            let x = clamp((uv.x-0.5)*11. + 2.5, -1., 5.5);
            board.x = 0.5 + (x-0.5*cols)/max(54.,cols+4.);
        }
        let mask = ag_rail_matrix(board, row, 54., true);
        (*m).emissive = vec4f(vec3f(3.9,1.53,0.185)*mask,0.);
        (*g).rough = 0.25;
        return;
    }
    var pos = point;
    let leaf = (*m).params.z;
    if (layered && leaf != 0. && point.x*a.clip_phase > 0.) {
        let tag = (u32(13. + 2.*abs(leaf)) + u32(leaf < 0.)) << 16u;
        pos -= ag_rail_door(point,tag,a.clip_phase)-point;
    }
    if (family == 6.0) {
        let lead = pos.z * a.steer > 0.0;
        // A compact emitter inside the lens gives the camera meter a
        // contrast peak. The post pass determines streaks and occlusion.
        let offset = uv - vec2f(0.5);
        let core = exp(-65.0 * dot(offset,offset));
        // Let just the LED die cross the shared anamorphic pass threshold.
        // Grazing views of the reflector housing have much lower luminance.
        let lens = smoothstep(0.025,0.15,abs(dot(normal,vec3f(0.,0.,1.))));
        let led = 3.0 + 34.*core + 274.*core*core*lens;
        let emitter = vec3f(0.90,0.96,1.0) * select(7.5 + 165.0*core,led,lit);
        var front = emitter;
        var rear = vec3f(4.2,0.035,0.012);
        // The textured car has its white and red lamps apart, and marker
        // lamps with their own amber (eo_agents::rail::lrv4 `LEADING` ...).
        if (leaf == 4.) { rear = vec3f(0.); }
        if (leaf == -4.) { front = vec3f(0.); }
        // (eo_agents::rail `LEAD`) behind the leading cab no headlamp is on
        if ((a.clip & 8388608u) == 0u) { front = vec3f(0.); }
        if (leaf == 5.) { front = (*m).emissive.rgb; }
        (*m).emissive = vec4f(select(rear,front,lead),0.0);
    }
    let paint = family == 7.0 && !mapped;
    let plated = !mapped && (family == 3.0 || paint || family == 5.0 || family == 14.0);
    let n = abs(normal);
    let top = n.y > max(n.x, n.z);
    let tx = select(vec3f(1,0,0),vec3f(0,0,1),n.x>n.z && !top);
    let ty = select(vec3f(0,1,0),vec3f(0,0,1),top);
    let p = vec2f(dot(pos,tx),dot(pos,ty));
    let fired = family == 9.0;
    // The back of a stair tread and the soffit between Caltrain decks
    // share the floor mesh. Only the walking surface carries rubber.
    let tread = family == 10. && (!cabin_finish || normal.y > 0.9);
    let floor_mat = lit && tread && RAIL_RUBBER004 >= 0;
    let cushion = lit && family == 11. && CC0_L_FABRIC030 >= 0;
    let scanned = select(plated || fired || floor_mat || cushion || family == 8.0 || (family > 0.0 && family < 5.0),
                         own_look.amount > 0. && own_look.scan >= 0, named);
    if (cc0_on(CC0_RUN_ON) && !mapped && scanned) {
        var layer = select(CC0_L_CONCRETE_WALL_008, RAIL_CONCRETE042A, RAIL_CONCRETE042A >= 0);
        if (family == 2.0) {
            layer = select(CC0_L_GRANITE_WALL, RAIL_MARBLE012, RAIL_MARBLE012 >= 0);
        } else if (plated) {
            layer = select(CC0_L_BLUE_METAL_PLATE, RAIL_METAL009, RAIL_METAL009 >= 0);
        } else if (floor_mat) {
            layer = RAIL_RUBBER004;
        } else if (cushion) {
            layer = CC0_L_FABRIC030;
        } else if (fired) {
            layer = CC0_L_HERRINGBONE_PAVEMENT;
        } else if (family == 8.0) {
            layer = CC0_L_GRAVEL_FLOOR_03;
        } else if (family == 4.0 && RAIL_TACTILEPAVING003 >= 0) {
            layer = RAIL_TACTILEPAVING003;
        }
        if (named) { layer = own_look.scan; }
        let scale = cc0_linv(layer);
        let tap = cc0_tap(p*scale,vec2f(dot(dx,tx),dot(dx,ty))*scale,vec2f(dot(dy,tx),dot(dy,ty))*scale,layer);
        var strength = select(select(0.72,0.36,family==2.0),select(0.21,0.055,paint),plated);
        if (lit) {
            // Preserve the rail crown's longitudinal polish and reduce
            // the street paver relief for the glazed platform tiles.
            if (fired) { strength = 0.5; }
            if (floor_mat || cushion) { strength = select(0.32,select(0.58,0.21,floor_mat),cabin_finish); }
            if (paint) { strength = 0.105; }
            if (family == 8.) { strength = 1.12; }
        }
        if (named) { strength = own_look.amount; }
        let lum = dot(tap.alb.rgb,CC0_LUMA) / max(cc0_lmean(layer).w,0.025);
        (*g).albedo *= 1.0 + (clamp(lum,0.24,2.2)-1.0)*strength;
        (*g).rough += (tap.rough-cc0_lmisc(layer).x)*min(0.85,strength*1.8);
        (*g).ao *= mix(1.0,tap.ao,strength);
        let detail = (tx*tap.n.x + ty*tap.n.y)*strength*select(1.,0.52,fired);
        let bump = select(detail,ag_rotate(a.rot,detail),moving);
        (*g).n = normalize((*g).n+bump);
        if (lit && fired) {
            let grout = 1.-smoothstep(0.55,0.94,lum);
            (*g).rough = clamp(0.245+0.17*(tap.rough-0.5)+0.39*grout,0.16,0.69);
            (*g).ao *= 1.-0.23*grout;
        }
    }
    let footprint = max(length(dx),length(dy));
    if (own_look.flecks > 0. && tread && !mapped) {
        // Light and dark chips a few millimetres wide, gone before they alias.
        let chips = smoothstep(0.66,0.78,st_noise(p*290.))-smoothstep(0.66,0.78,st_noise(p*230.+37.));
        (*g).albedo *= 1.+own_look.flecks*chips*(1.-smoothstep(0.0012,0.0045,footprint));
    }
    if (!moving && family == 2. && (*m).params.z <= -2.) {
        // The recessed Mission wall bays have their own fluorescent strips.
        // Light falls away before reaching the sill. Grout cuts across both
        // the dielectric glaze and its reflected highlight.
        if ((*m).params.z == -2.) {
            let d = min(uv,1.-uv);
            let edge = 1.-smoothstep(.006,.066,min(d.x,d.y));
            (*g).rough = clamp((*g).rough+.065+.23*edge,.25,.77);
            (*g).albedo *= 1.-.19*edge;
            (*g).ao *= 1.-.28*edge;
        } else {
            let bay = smoothstep(.0,.14,uv.x)*(1.-smoothstep(.86,1.,uv.x));
            let lift = exp(-3.7*uv.y);
            (*m).emissive=vec4f(vec3f(.73,.86,.96)*bay*(.058+.61*lift),0.);
        }
    }
    if (cabin_finish && family >= 10. && family <= 12. && leaf == 0.) {
        // CabinVisibility in UV0 is the cosine-weighted local visibility
        // and the unblocked fraction of the twin light strips. Neither
        // changes when the car crosses into a new station light volume.
        let ambient = saturate(uv.x);
        let baked = (0.28+0.72*ambient*ambient)*(0.62+0.38*uv.y);
        let soffit = normal.y < -0.9 && family != 11. && pos.y > 2.45;
        if (soffit && family == 10. && !mapped) {
            (*g).albedo = vec3f(0.65,0.64,0.61);
            (*g).rough = 0.43;
        }
        // A continuous floor or ceiling panel has vertices only along
        // its edges. The wall occlusion there falls off towards the aisle.
        let margin = smoothstep(0.22,1.28,abs(pos.x));
        let edge_weight = select(1.,0.16+0.84*margin,soffit || tread);
        (*g).ao *= mix(1.,baked,edge_weight);
        if (wear && tread && !mapped) {
            // Scuff the rubber in the walking lane, keeping the recessed
            // margins under the benches duller than the foot-polished aisle.
            let walk = 1.-smoothstep(0.26,0.79,abs(pos.x));
            let marks = st_noise(p*vec2f(19.,4.));
            (*g).rough = clamp((*g).rough+0.08-walk*(0.09+0.043*marks),0.47,0.78);
            (*g).albedo *= 0.94+0.12*marks*walk;
        }
    }
    if (family == 14.) {
        // Chinatown's curved acoustic panels. Match the punched sheet
        // to its own UV rectangle. Beyond the resolved pitch, integrate
        // the open area to avoid sparkling lines on the barrel vault.
        let grid = (fract(uv*vec2f(35.,6.))-0.5)*vec2f(0.056,0.068);
        let aa = clamp(footprint*0.52,0.0005,0.025);
        let aperture = 1.-smoothstep(0.015-aa,0.015+aa,length(grid));
        let opening = mix(aperture,0.186,smoothstep(0.014,0.047,footprint));
        (*g).albedo *= 1.-0.968*opening;
        (*g).rough = mix((*g).rough,0.85,opening);
        (*g).metal *= 1.-opening;
        (*g).ao *= 1.-0.52*opening;
    }
    if (family == 5.0) {
        let ink = ag_rail_legend(uv,a.color);
        (*g).albedo = mix((*g).albedo,vec3f(0.90,0.93,0.94),ink);
        (*m).emissive = vec4f(ink*vec3f(0.93,0.97,1.0),0.);
        if (lit) {
            // Painted type, not an LED board. Return a little light in
            // recessed bays, keeping the material's specular over the ink.
            (*m).emissive *= 0.23;
            (*g).rough = mix(0.25,0.37,ink);
        }
        if (wear) {
            // A chipped enamel edge, fine fractures radiating from one
            // mounting corner, and rain streaks collecting at the lower lip.
            let seed = f32(a.color & 127u);
            let q = vec2f(uv.x*8.55,uv.y);
            let grain = st_noise(q*92.0+seed);
            let edge = min(min(q.x,8.55-q.x),min(q.y,1.0-q.y));
            let chip = (1.0-smoothstep(0.003,0.035,edge))*smoothstep(0.48,0.74,grain);
            let dirt = smoothstep(0.51,1.0,q.y)*st_noise(vec2f(q.x*23.+seed,q.y*1.4));
            let a0 = q - vec2f(0.10+0.05*fract(seed*0.31),0.11);
            let jag = (st_noise(q*27.+seed)-0.5)*0.031;
            let split = min(abs(a0.y-0.37*a0.x+jag),abs(a0.y-1.35*a0.x+jag));
            let crack = (1.-smoothstep(0.001,0.004+footprint,split))*(1.-smoothstep(0.06,0.46,length(a0)))*(1.-smoothstep(0.002,0.012,footprint));
            (*g).albedo = mix((*g).albedo,vec3f(0.32,0.31,0.27),chip)*(1.-0.25*dirt-0.74*crack);
            (*g).rough += 0.26*chip+0.24*dirt+0.32*crack;
            (*m).emissive *= 1.0-0.8*crack-0.12*dirt;
            if (lit) {
                // Both pairs of fixings gather rust and shed vertical runs.
                let bolt = min(q,vec2f(8.55,1.)-q)-vec2f(0.12,0.115);
                let radius = length(bolt);
                let head = 1.-smoothstep(0.014,0.023,radius);
                let weep = (1.-smoothstep(0.006,0.053,abs(bolt.x+jag)))*
                    (1.-smoothstep(0.03,0.37,q.y))*smoothstep(0.10,0.16,q.y);
                let rust = saturate((1.-smoothstep(0.016,0.066,radius)+weep)*grain);
                let split2 = abs(abs(bolt.y)-0.6*bolt.x-jag*1.9);
                let flake = (1.-smoothstep(0.002,0.006+footprint,split2))*
                    (1.-smoothstep(0.05,0.36,radius))*(1.-smoothstep(0.006,0.027,footprint));
                (*g).albedo = mix((*g).albedo,vec3f(0.27,0.12,0.044),rust);
                (*g).albedo = mix((*g).albedo,vec3f(0.27,0.26,0.22),saturate(head+flake));
                (*g).rough += 0.25*rust + 0.14*flake - 0.17*head;
                (*g).metal = 0.84*head;
            }
        }
    }
    if (layered && glass) {
        // Two laminated interfaces and a black ceramic frit at the seal.
        // Transmission through the leaf stays independent of the reflected
        // radiance. The clear centre preserves sight of the driver and seats.
        let border = min(uv,1.-uv);
        let edge = min(border.x,border.y);
        let cab = (*g).alpha > 0.45;
        // A windscreen, a lamp cover or a saloon screen (under a quarter)
        // stays as clear as it was made. The last two have no printed edge.
        let clear = (*g).alpha < 0.25;
        let through = select(select(0.49,0.39,cab),(*g).alpha,clear);
        let bare = (*g).alpha < 0.2;
        let aa = clamp(footprint,0.001,0.017);
        var frit = 1.-smoothstep(0.009-aa,0.014+aa,edge);
        if (glazing) {
            // Fade the ceramic screen print over the last three rows of
            // dots. Their mean area replaces unresolved individual points.
            let band = 1.-smoothstep(.014,.034,edge);
            let grid = fract(p*178.)-.5;
            let radius = .08+.35*band;
            let dotMask = 1.-smoothstep(radius-.072,radius+.072,length(grid));
            let area = mix(dotMask,3.14159*radius*radius,smoothstep(.0012,.004,footprint));
            frit = max(frit,area*band);
        }
        if (bare) { frit = 0.; }
        let bow = (uv-0.5)*vec2f(0.011,0.005);
        (*g).n = normalize((*g).n+ag_rotate(a.rot,tx*bow.x+ty*bow.y));
        (*g).metal = 0.;
        (*g).rough = mix(select(0.065,0.048,cab),0.23,frit);
        (*g).albedo *= mix(0.53,0.10,frit);
        (*g).alpha = mix(through,0.985,frit);
        if (wear) {
            let rim = 1.-smoothstep(0.008,0.081,edge);
            let scale_fade = 1.-smoothstep(0.008,0.035,footprint);
            let wash = st_noise(p*vec2f(35.,1.7));
            let film = smoothstep(0.46,0.91,st_noise(p*vec2f(6.7,4.1))+0.24*wash);
            let dried = smoothstep(0.60,0.89,st_noise(p*128.))*scale_fade;
            let deposit = saturate(0.09*film+0.22*rim*wash+dried*(0.095*film+0.27*rim));
            (*g).alpha = mix((*g).alpha,0.85,deposit*(1.-frit));
            (*g).rough += 0.29*deposit;
            (*g).albedo += vec3f(0.125,0.111,0.085)*deposit;
        }
        if (glazing) {
            // A short highlight follows the raised rubber seal. Avoid
            // blacking out the view through the clean centre of the pane.
            let seal = exp(-abs(edge-.014)*390.)*(1.-smoothstep(.002,.019,footprint));
            (*g).albedo += vec3f(.024,.029,.032)*seal;
            (*g).alpha = mix((*g).alpha*.79,(*g).alpha,max(frit,1.-smoothstep(.015,.09,edge)));
        }
        (*m).thin_absorption = (*g).alpha;
    } else if (layered && plated) {
        // Brushed panels have horizontal tool marks. Fade them before
        // the projected pitch falls below a pixel. Preserve the painted
        // colours under the dielectric coat and expose metal in scuffs.
        let close = 1.-smoothstep(0.0015,0.0055,footprint);
        let steel = !paint && (*g).metal > 0.29;
        if (steel) {
// sf:BRUSHED_METAL+
            // The local projection already removes the door slide. Horizontal
            // tool marks spread the highlight along the panel's vertical axis.
            (*g).rough = clamp((*g).rough*0.81,0.11,0.64);
            brushed_finish(g,p.yx,footprint,ag_rotate(a.rot,ty));
// sf:BRUSHED_METAL-
            let brush = (st_noise(p*vec2f(6.5,183.))-0.5)*close;
            (*g).albedo *= 1.+0.095*brush;
            (*g).rough = clamp((*g).rough*0.81 + 0.044*brush,0.11,0.64);
            (*g).n = normalize((*g).n+ag_rotate(a.rot,ty*(brush*0.012)));
// sf:end
        }
        if (paint) {
            (*g).rough = clamp((*g).rough*0.87,0.15,0.45);
        }
        if (wear) {
            // Wheel spray collects low on the skirt. Water carries grit
            // down in narrow tails, with abrasion concentrated at steps.
            let belt = 1.-smoothstep(0.45,1.88,pos.y);
            let grain = st_noise(p*vec2f(6.1,3.6));
            let flow = st_noise(p*vec2f(31.,2.6)+grain*0.21);
            let pin = smoothstep(0.65,0.86,st_noise(p*vec2f(92.,5.8)))*(1.-smoothstep(0.004,0.015,footprint));
            let tail = smoothstep(0.51,0.85,flow)*(0.56*grain+0.34*pin);
            let dust = saturate((0.09+0.23*belt)*tail + belt*(0.12+0.27*grain) + 0.026*pin);
            let scrape = smoothstep(0.76,0.93,st_noise(p*vec2f(8.,120.)))*close*
                saturate(belt+0.43*abs(leaf))*smoothstep(0.35,0.71,grain);
            let chipped = select(0.,scrape,paint);
            (*g).metal = mix((*g).metal*(1.-dust),0.81,chipped);
            (*g).albedo = mix(mix((*g).albedo,vec3f(0.083,0.064,0.044),dust),
                              vec3f(0.34,0.33,0.31),chipped);
            (*g).rough += dust*0.24+pin*0.032+scrape*0.13;
            (*g).ao *= 1.-0.16*dust;
        }
    } else if (wear && moving && (paint || plated || glass)) {
        let wash = st_noise(vec2f(p.x*14.,p.y*0.71));
        let splash = (1.-smoothstep(0.3,1.43,pos.y))*wash;
        (*g).rough += wash*0.035+splash*0.16;
        (*g).albedo = mix((*g).albedo, vec3f(0.115,0.082,0.052),splash*0.22);
        if (lit) {
            let run = smoothstep(0.54,0.89,st_noise(p*vec2f(58.,1.35)))*(1.-smoothstep(0.01,0.055,footprint));
            let sill = (1.-smoothstep(1.13,1.93,pos.y))*smoothstep(0.15,0.75,pos.y);
            let runoff = run*sill*wash;
            (*g).rough += 0.13*runoff+0.048*run;
            (*g).albedo *= 1.-0.16*runoff;
        }
    }
    if (lit && wear && !moving && !glass && (fired || family == 2. || family == 1.)) {
        // Road grit is carried along the walking line. Water leaches down
        // vertical joints. World coordinates join both across bay seams.
        let flow = st_noise(p*select(vec2f(3.5,0.46),vec2f(1.6),top));
        let stain = smoothstep(0.49,0.94,flow)*st_noise(p*vec2f(15.,3.));
        (*g).albedo *= 1.-stain*vec3f(0.19,0.22,0.25);
        (*g).rough += 0.13*stain;
    }
}

// The station ceiling reflected in a polished panel. Intersect the reflected
// ray in track coordinates with each bank of lamps. The reflected width
// expands with roughness and distance, conserving the integrated highlight.
fn ag_rail_fixture(x: f32, radius: f32, half_width: f32) -> f32 {
    let w = radius+half_width;
    return (1.-smoothstep(0.33*w,w,abs(x)))*half_width/w;
}

// The camera switches from the outdoor meter to a fixed exposure at the
// Embarcadero stair. Keep lit interiors in the same range at that handoff,
// letting the eye retain some adaptation. Leave the dark bore uncorrected.
fn ag_rail_exposure() -> f32 {
    return clamp(0.42/max(look.key.w,0.32),0.16,1.05);
}

// Unpolarized Schlick term for the pair of glass-air boundaries, with
// the internal reflection series summed. Absorption is handled by alpha.
fn ag_rail_fresnel(nv: f32) -> f32 {
    let f = 0.043+0.957*pow(1.-nv,5.);
    return 2.*f/(1.+f);
}

// Reflection sources are the same ones used by the stationary glass.
// The analytic lamp banks cover off-screen rays and unmapped interiors.
fn ag_rail_scene(world: vec3f, n: vec3f, v: vec3f, rough: f32, fallback: vec3f) -> vec3f {
    if (frame.copy_step.z > 0.5 || rough > 0.42 || distance(world,frame.cam_pos.xyz)>32.) {
        return fallback;
    }
    var env = fallback;
// sf:INTERIOR_VOLUMES_AGENTS+
    if (ag_iv_active()) {
        let iv = iv_eval(world);
        if (iv.weight > 0.05 && (iv_flags_of(iv,world.y) & IV_PARALLAX_PROBE) != 0u) {
            let a = iv_probe_min_of(iv,world.y);
            let b = iv_probe_max_of(iv,world.y);
            let sample = pg_sample_interior(world,reflect(-v,n),rough,a.xyz,b.xyz,select(a.w,-2.,a.w<0.));
            env = mix(env,sample.rgb,saturate(sample.w*iv.weight)*0.88);
        }
    }
    iv_ssr_allow = true;
    iv_ssr_interior = true;
// sf:end
    sky_sr_glass = true;
    let trace = sky_ssr(world,n,v,rough);
    sky_sr_glass = false;
// sf:INTERIOR_VOLUMES_AGENTS+
    iv_ssr_allow = false;
    iv_ssr_interior = false;
// sf:end
    let fade = (1.-smoothstep(18.,32.,distance(world,frame.cam_pos.xyz)))*(1.-smoothstep(0.19,0.42,rough));
    return mix(fallback,mix(env,trace.rgb,saturate(trace.a)*0.84),fade);
}

fn ag_rail_platform(g: AgSurf, a: AgAgent, local: vec3f, world: vec3f, variance: f32) -> vec4f {
    let car = (a.clip & 255u) == 1u;
    let hall = saturate(a.anim-1.);
    let inv = vec4f(-a.rot.xyz,a.rot.w);
    let n = ag_rotate(inv,g.s.n);
    let v = ag_rotate(inv,g.v);
    let rough = clamp(sqrt(g.s.rough*g.s.rough+min(0.14*variance,0.18)),0.055,1.);
    let r = reflect(-v,n);
    let glass = ag_fam_glass(g.m.flags);
    let paint = g.m.params.w == 7.;
    let nv = saturate(dot(n,v));
    let f0 = mix(vec3f(0.04),g.s.albedo,g.s.metal);
    let fresnel = f0+(max(vec3f(1.-0.47*rough),f0)-f0)*pow(1.-nv,5.);
    let along = dot(world.xz,ag_rotate(a.rot,vec3f(0.,0.,1.)).xz);
    // An observer inside the car sees its own ceiling in the windows,
    // even between stations. The platform side reflects the hall lamps.
    let cabinGlass = glass && (a.clip & 1048576u)!=0u && ag_rail_layered() &&
        ((abs(n.x)>.64 && v.x*local.x<0.) || (abs(n.z)>.64 && v.z*local.z<0.));
    let cabin = car && g.m.params.w != 13. && (cabinGlass || g.m.params.w >= 10. ||
        (!paint && !glass && abs(local.x)<1.27 && local.y>0.77 && local.y<3.5));
    let fitted = cabin && ag_rail_layered() && (a.clip & 512u) != 0u;
    let fleet = (a.clip >> 10u) & 3u;
    let bankX = select(0.84,select(select(0.9795,0.689,fleet==1u),0.872,fleet==2u),fitted);
    let stripY = select(select(3.2481,3.0531,fleet==1u),select(2.5665,4.6165,local.y>2.60),fleet==2u);
    let ceiling = select(4.78,select(3.11,stripY,fitted),cabin);
    let height = max(0.05,ceiling-local.y);
    let dist = height/max(r.y,0.035);
    let hit = local.xz + r.xz*dist;
    let cone = min(3.,0.025+dist*mix(rough*rough,0.012,select(0.,0.72,paint)));
    let gap = abs(fract((along+r.z*dist)*0.125+0.5)-0.5)*8.;
    let panel = select(mix(0.18,1.,smoothstep(0.04,0.13+min(cone,0.15),gap)),1.,cabinGlass);
    let strips = ag_rail_fixture(hit.x+1.78,cone,0.085)+ag_rail_fixture(hit.x-2.,cone,0.115)
        +ag_rail_fixture(hit.x-5.3,cone,0.105);
    let inside = ag_rail_fixture(abs(hit.x)-bankX,cone,0.075);
    let tube = smoothstep(0.035,0.17,r.y)*select(strips,inside,cabin)*panel;
    let ceilingLight = vec3f(1.0,0.957,0.894);
    let diffuseSky = vec3f(0.77,0.89,1.0);
    let pool = 0.5+0.5*cos(0.785398*along);
    // Broadside windows reflect the band under the opposite platform
    // lights. The dark skirting and the floor pick up a warm edge.
    // The platform wall contracts with the island fit in ag_pose.
    let hinge = f32((a.clip >> 9u) & 4095u)*0.001;
    let scale = select(1.,f32(a.clip >> 21u)/2047.,a.clip >> 21u != 0u);
    let back = hinge+(6.4-hinge)*scale;
    let plane = select(select(2.3,back,r.x>0.),1.43,cabin);
    let lateral = (plane-sign(r.x)*local.x)/max(abs(r.x),0.05);
    let wallY = local.y + r.y*lateral;
    let wall = step(0.,lateral)*smoothstep(0.,0.22,abs(r.x))*smoothstep(0.6,1.45,wallY)*(1.-smoothstep(4.1,4.85,wallY));
    let trim = ag_rail_fixture(wallY-2.05,rough*0.83,0.1)*wall;
    let backdrop = mix(vec3f(0.043,0.047,0.059),vec3f(0.46,0.43,0.37),wall)*(1.-0.72*trim);
    let lights = select(mix(0.055+0.21*pool,0.86+0.14*pool,hall),0.87,cabin);
    let env = backdrop + ceilingLight*(tube*9.4+smoothstep(0.12,0.55,r.y)*0.21);
    // Raking light from the nearest row plus a broad, cooler cross fill.
    let platform_bank = select(select(-1.78,2.,local.x>0.),5.30,local.x>3.65);
    let bank = select(platform_bank,select(-bankX,bankX,local.x>0.),fitted);
    let l = normalize(vec3f(bank-local.x,height,0.54));
    let nl = saturate(dot(l,n));
    let fill = diffuseSky*(0.21+0.11*n.y);
    let key = ceilingLight*(0.55+0.25*pool)*(0.13+0.87*nl);
    let kick = vec3f(0.084,0.069,0.045)*(1.-n.y);
    let base = g.s.albedo*(1.-g.s.metal);
    let shade = select(mix(0.22,1.,smoothstep(-0.1,1.36,local.y)),1.,fitted);
    var spec: vec3f;
// sf:BRUSHED_METAL+
    if (brushed_lobe.w > 0.) {
        spec = pbr_aniso(n,v,l,max(rough,0.22),f0,ag_rotate(inv,brushed_lobe.xyz),brushed_lobe.w)*nl*0.19;
    } else
// sf:end
    {
        spec = lk_ggx(n,v,l,f0,max(rough,0.22))*nl*0.19;
    }
    var diffuse = base*(fill+key+kick);
    if (fitted) {
        // The second row fills the side of the seat facing the aisle.
        // Soft normals on the shells catch a rim from the opposite bank.
        let across = normalize(vec3f(-bank-local.x,height,-0.44));
        let other = saturate(dot(n,across));
        let top = smoothstep(0.0,0.65,height);
        let cool = diffuseSky*(0.13+0.09*n.y);
        let lamps = ceilingLight*(0.11+0.53*nl+0.36*other)*mix(0.69,1.,top);
        diffuse = base*(cool+lamps+kick*0.73);
        let overhead = (1.-smoothstep(0.09,0.51,height))*saturate(-n.y);
        diffuse += base*vec3f(0.25,0.295,0.34)*overhead;
        if (a.anim <= 0.) {
            let daylight = smoothstep(-0.03,0.18,look.sun.y);
            let side = saturate(0.43+0.32*abs(n.x)+0.25*n.y);
            diffuse += base*diffuseSky*side*daylight*0.49;
        }
        if (g.m.params.w == 11.) {
            if (fleet == 2u) {
                diffuse += sqrt(base)*vec3f(0.09,0.11,0.14);
            }
            diffuse += ceilingLight*(lk_ggx(n,v,across,f0,max(rough,0.32))*other*0.25);
            diffuse += sqrt(base)*(0.024*pow(1.-nv,3.));
        }
    }
    let ao = g.s.ao*shade;
    let opaque = (diffuse+spec+env*fresnel)*ao*lights;
    let cover = mix(min(0.78,g.s.alpha+0.11),0.96,fresnel.x);
    // Standard alpha blending multiplies the glass colour again. Compensate
    // the reflection, leaving absorption on the underlying cabin only.
    let pane = (env*fresnel/max(cover,0.08)+base*0.4)*lights*ao;
    let exposure = mix(1.,ag_rail_exposure(),select(hall,1.,cabin));
    let emission = select(g.m.emissive.rgb*sqrt(exposure),g.m.emissive.rgb,g.m.params.w==6.);
    var rgb = select(opaque,pane,glass)*exposure+emission;
    var alpha = select(1.,cover,glass);
    if (ag_rail_layered() && (glass || paint || g.s.metal>0.29 || g.m.params.w == 10. || g.m.params.w == 15.)) {
        // A reflected ray reaching the far wall crosses lit tiles, dark
        // signs and columns. Use world chainage so their reflections move
        // past the coach during arrival and hold still when it stops.
        let wallZ = along+r.z*lateral;
        let bay = abs(fract(wallZ/8.+0.5)-0.5)*8.;
        let spread = min(0.82,rough*rough*max(lateral,0.));
        let pier = ag_rail_fixture(bay,spread,0.23);
        let header = ag_rail_fixture(wallY-2.61,spread,0.22)*(1.-smoothstep(1.3,1.55+spread,abs(bay-2.)));
        let cornice = ag_rail_fixture(wallY-3.68,spread,0.084);
        let kickplate = ag_rail_fixture(wallY-1.15,spread,0.14);
        let wallLight = wall*((1.-pier*0.9)*(1.-header*0.94)*(1.-kickplate*0.86));
        let tiles = mix(vec3f(0.025,0.039,0.061),vec3f(0.54,0.62,0.69),wallLight);
        let floorLight = vec3f(0.29,0.247,0.181)*smoothstep(0.05,0.43,-r.y);
        let fixt = (tiles+floorLight+ceilingLight*(wall*cornice*2.6+smoothstep(0.14,0.67,r.y)*0.22));
        let localEnv = select(fixt,env-ceilingLight*tube*9.4,cabin);
        let coat = select(rough,max(0.07,rough*0.55),paint);
        let scene = ag_rail_scene(world,g.s.n,g.v,coat,localEnv*lights*exposure);
        let bankRad = ceilingLight*tube*lights*exposure;
        if (glass) {
            let f = ag_rail_fresnel(nv);
            alpha = 1.-(1.-g.s.alpha)*(1.-f);
            // The inner and outer faces of laminated glazing produce a
            // close pair of reflections. Offset grows at grazing angles.
            var rear = bankRad;
            if (car && (a.clip & 1048576u)!=0u) {
                let offset = .014*length(v.yz)/max(.16,nv);
                let ghost = select(
                    ag_rail_fixture(hit.x+1.78-offset,cone,.085)+ag_rail_fixture(hit.x-2.+offset,cone,.115)
                    +ag_rail_fixture(hit.x-5.3+offset,cone,.105),
                    ag_rail_fixture(abs(hit.x)-bankX+offset,cone,.075),cabin);
                rear = ceilingLight*ghost*smoothstep(.035,.17,r.y)*panel*lights*exposure;
            }
            let reflected = (scene+bankRad*4.35+rear*2.45)*f;
            // (`--interior-light`) a pane has no colour of its own to speak of:
            // its albedo lit as paint veiled the cab and the riders in milk
            let veil = select(1., 0.05, ag_rail_interior(ag.misc.z));
            rgb = reflected/max(alpha,0.04)+g.s.albedo*exposure*lights*veil+emission;
        } else {
            let reflected = (scene+bankRad*mix(8.2,4.7,g.s.metal))*fresnel;
            let gloss = select(0.,0.041+0.959*pow(1.-nv,5.),paint);
            let body = (diffuse+spec)*lights*exposure+reflected;
            rgb = (body*(1.-gloss)+(scene+bankRad*5.3)*gloss)*ao+emission;
        }
    }
    let covered = ag_rail_covered(hall, cabin);
    rgb = (rgb - emission) * covered + emission;
    if (ag_rail_layered() && cabin) {
        // Both rows of seats occlude the side spill near the floor. The
        // white overhead diffusers pick up warmer bounce at their edges.
        let side = smoothstep(0.40,1.39,abs(local.x));
        let under = select(1.-smoothstep(1.04,1.71,local.y),smoothstep(1.32,1.99,height),fitted);
        let bounce = mix(vec3f(0.98,0.99,1.),vec3f(1.,0.958,0.905),side);
        let floorShade = 1.-side*under*0.5;
        rgb *= bounce*floorShade;
        if (g.m.params.w == 12. && n.y < -0.7) {
            rgb *= 0.76+0.24*exp(-6.*abs(abs(local.x)-bankX));
        }
    }
    let haze = min(0.13,length(world-frame.cam_pos.xyz)*0.0012);
    return vec4f(mix(rgb,vec3f(0.084,0.096,0.112)*lights*covered,haze),alpha);
}

fn ag_rail_rider(g: AgSurf, a: AgAgent, world: vec3f, cls: u32) -> vec4f {
    let cabin = a.steer > -3.5;
    let h = max(0.,world.y-a.pos.y);
    let contact = mix(0.33,1.,smoothstep(0.,0.21,h));
    let n = g.s.n;
    let l = normalize(vec3f(0.39,1.,-0.27));
    let nl = saturate(dot(n,l));
    let overhead = vec3f(1.,0.945,0.87)*(0.14+nl*0.84);
    let fill = vec3f(0.27,0.3,0.36)+vec3f(0.07,0.042,0.022)*(1.-n.y);
    let f0 = mix(vec3f(0.036),g.s.albedo,g.s.metal);
    let sheen = lk_ggx(n,g.v,l,f0,clamp(g.s.rough,0.28,0.96))*nl*0.33;
    var radiance = g.s.albedo*(overhead+fill)*(1.-g.s.metal)+sheen;
    if (ag_rail_layered() && SF_PEOPLE_SHADING && (g.m.flags & AG_M_ATLAS) != 0u) {
        // Apply the same skin diffusion, hair and cloth lobes used on the
        // street, with the indoor key replacing direct sunlight.
        if (cls != PP_NONE && (nl > 0. || cls == PP_SKIN)) {
            let source = vec3f(0.89,0.92,1.)*1.65;
            radiance += pp_lobes(g,cls,l,dot(n,l),source);
        }
        if (cls == PP_SKIN) {
            radiance = mix(radiance,vec3f(lk_luma(radiance)),0.14);
        }
        // Keep detail where the direct and scattered lobes overlap.
        radiance /= 1.+max(0.,lk_luma(radiance)-0.29)*0.68;
    }
    let rgb = radiance*g.s.ao*contact;
    // (riders exist in stations and between them alike: below ground, their station's level)
    let covered = ag_rail_covered(select(0., 1., world.y < -2.5), cabin);
    return vec4f(rgb*select(1.,0.91,cabin)*ag_rail_exposure()*covered+g.m.emissive.rgb,g.s.alpha);
}

// The original, uniform ceiling approximation for --no-rail-lighting.
// The tube liner and cabin provide a dimmer environment between stations.
fn ag_rail_indoor(g: AgSurf, a: AgAgent, local: vec3f, world: vec3f, variance: f32) -> vec4f {
    let car = (a.clip & 255u) == 1u;
    let hall = saturate(a.anim-1.);
    let inv = vec4f(-a.rot.xyz,a.rot.w);
    let n = ag_rotate(inv,g.s.n);
    let v = ag_rotate(inv,g.v);
    let r = reflect(-v,n);
    let rough = sqrt(min(1.,g.s.rough*g.s.rough+min(variance*0.16,0.12)));
    let f0 = mix(vec3f(0.04),g.s.albedo,g.s.metal);
    let fresnel = f0+(1.-f0)*pow(1.-saturate(dot(n,v)),5.);
    let height = max(0.12,4.76-local.y);
    let hit = local.x + r.x * height / max(r.y,0.01);
    let across = abs(fract((hit+1.78)/3.76+0.5)-0.5)*3.76;
    let width = 0.105+rough*rough*height*1.85;
    let strip = (1.-smoothstep(width*0.35,width,across))*smoothstep(0.,0.21,r.y)*0.105/width;
    let wall = smoothstep(0.03,0.27,r.y)*(1.-smoothstep(0.31,0.77,r.y));
    let lamps = vec3f(1.0,0.955,0.86);
    let light = normalize(vec3f(select(0.4,-0.45,local.x>0.),1.,0.15));
    let nl = saturate(dot(n,light));
    let cabin = car && abs(local.x)<1.36 && local.y>0.8 && local.y<3.5;
    let pool = 0.5+0.5*cos(0.7854*dot(world.xz,ag_rotate(a.rot,vec3f(0,0,1)).xz));
    let level = mix(0.07+0.14*pool,1.0,hall);
    let bounce = vec3f(0.49,0.55,0.65)*(0.72+0.28*n.y);
    let base = g.s.albedo*(1.-g.s.metal);
    let env = (vec3f(0.105,0.13,0.17)+lamps*(4.6*strip+0.32*wall))*level;
    let diffuse = base*(bounce+lamps*nl*0.89)*max(level,select(0.,0.68,cabin));
    let sheen = lk_ggx(n,v,light,f0,max(rough,0.20))*nl*level*0.28;
    let shade = mix(0.40,1.,smoothstep(-0.20,0.94,local.y));
    let rgb = (diffuse+sheen+env*fresnel)*g.s.ao*shade*ag_rail_covered(hall, cabin)+g.m.emissive.rgb;
    let glass = ag_fam_glass(g.m.flags);
    let opacity = select(1.0,mix(g.s.alpha,0.92,fresnel.x),glass);
    return vec4f(rgb,opacity);
}
