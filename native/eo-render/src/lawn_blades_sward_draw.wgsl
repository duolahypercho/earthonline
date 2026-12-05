// (`--turf-sward`) The lawn sward's blades in the city pass (appended to
// `look::city_shader_source_variant_probes(Plane, Near, false)`, which carries
// turf_sward.wgsl and the presets with the switch; lawn_blades_sward.rs).
//
// Group 0: the minimal draw.wgsl frame + stand-in object/probe bindings for look_light.
// Group 1: the look's main bind group (`look_light`, shadows, sky, AO, fog).
// Group 2: the clump instances the cull wrote, and the wind.
//
// An instance draws 78 vertices: its clump's thatch floor quad (6, the first group
// only) and 4 blades of 3 segments (4 x 18). Blades are 3-5 mm wide (a preset's
// width, widened where the cull thinned them), arched, with a rounded cross-section
// normal and a torn mown tip; each takes the clump's field (cure, wear, clover,
// vigour: turf_sward.wgsl, the ground's own) and is lit as a canopy: the sun and the
// sky through the leaves above it (`ts_canopy_light`), the shadow map at the blade,
// the light through the leaf from the sun behind it, a GGX sheen on its own normal.

struct SwClump {
    pos_h: vec4<f32>,
    lod: vec4<f32>,
    n_xz: u32,
    field: u32,
    group: u32,
    moist: f32,
};

struct SwDraw {
    // x, y the wind's direction (x, z), z the sway at a blade tip (m), w storm 0..1
    wind: vec4<f32>,
    // x the clock (s), y the clump pitch (m), z the crown radius (m), w the thatch floor's reach (m)
    clock: vec4<f32>,
};

@group(2) @binding(0) var<storage, read> sw_clumps: array<SwClump>;
@group(2) @binding(1) var<uniform> sw_draw: SwDraw;

struct SwOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) n_terr: vec3<f32>,
    @location(2) n_blade: vec3<f32>,
    @location(3) albedo: vec3<f32>,
    // x height fraction (0 root .. 1 tip; -1 the floor), y where the torn tip starts, z preset,
    // w (the floor) the canopy height its light is taken at
    @location(4) blade: vec4<f32>,
};

fn sw_hb(seed: f32, i: u32, salt: u32) -> f32 {
    return ts_hash_i(vec2<i32>(i32(seed * 16777216.0), i32(i)), salt);
}

fn sw_off() -> SwOut {
    var out: SwOut;
    out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.world = vec3<f32>(0.0);
    out.n_terr = vec3<f32>(0.0, 1.0, 0.0);
    out.n_blade = vec3<f32>(0.0, 1.0, 0.0);
    out.albedo = vec3<f32>(0.0);
    out.blade = vec4<f32>(0.0);
    return out;
}

// The weather's travelling gust field at `p` (props_types.wgsl `pr_wind`'s gust front
// and cross-wind sway, on the clock the props get): the tip's sway (x, z), metres.
fn sw_wind(p: vec2<f32>, phase: f32) -> vec2<f32> {
    let t = sw_draw.clock.x;
    let wd = sw_draw.wind.xy;
    let perp = vec2<f32>(-wd.y, wd.x);
    let ws = sw_draw.wind.w;
    let adv = dot(p, wd) * 0.042;
    let cross_p = dot(p, perp) * 0.029;
    let wave_spd = 1.15 + 2.35 * ws;
    let squall = 0.5 + 0.5 * sin(adv * 0.45 - t * (0.42 + 0.65 * ws) + cross_p * 0.7);
    let g1 = sin(adv - t * wave_spd + phase * 0.35);
    let g2 = sin(adv * 1.75 - t * (wave_spd * 1.95) + phase * 1.15);
    let along = (0.30 + 0.58 * squall) * (0.55 * ws) + (g1 * 0.62 + g2 * 0.34) * (0.55 + 0.55 * squall);
    let across = (sin(t * (1.05 + 1.45 * ws) + phase * 1.7) * 0.36) * (0.35 + 0.65 * ws);
    return (wd * along + perp * across) * sw_draw.wind.z;
}

@vertex
fn sward_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SwOut {
    if (ii >= arrayLength(&sw_clumps)) {
        return sw_off();
    }
    let c = sw_clumps[ii];
    let root = c.pos_h.xyz;
    let h_clump = c.pos_h.w;
    let n_f = c.lod.x;
    let width = c.lod.y;
    let seed = c.lod.w;
    let group = c.group & 0xffu;
    let preset = (c.group >> 8u) & 0xffu;
    let floor_on = (c.group & 0x10000u) != 0u;
    let fld = unpack4x8unorm(c.field);
    let cure = fld.x;
    let clover = fld.z;
    let vig = fld.w * 2.0 - 1.0;
    let pr = ts_preset(preset);
    let nxz = unpack2x16snorm(c.n_xz);
    let n_terr = normalize(vec3<f32>(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 0.01)), nxz.y));
    let up = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n_terr, 0.3));
    let ref_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(up.x) > 0.85);
    let t1 = normalize(cross(ref_axis, up));
    let t2 = cross(up, t1);
    let green = ts_green(pr, vig, clover);

    var out: SwOut;
    if (vi < 6u) {
        // the thatch floor under the clump: dead leaves and stems at the canopy floor's light
        if (!floor_on) {
            return sw_off();
        }
        var q = vec2<f32>(-1.0, -1.0);
        switch vi {
            case 1u: { q = vec2<f32>(1.0, -1.0); }
            case 2u: { q = vec2<f32>(-1.0, 1.0); }
            case 3u: { q = vec2<f32>(1.0, -1.0); }
            case 4u: { q = vec2<f32>(1.0, 1.0); }
            case 5u: { q = vec2<f32>(-1.0, 1.0); }
            default: {}
        }
        // world-aligned squares 1.9 pitches wide on the ground's plane: neighbours overlap at any jitter
        let reach = sw_draw.clock.w;
        let dcam = distance(root, frame.cam_pos.xyz);
        let qr = q * (sw_draw.clock.y * 0.95);
        let dy = -(n_terr.x * qr.x + n_terr.y * 0.0 + n_terr.z * qr.y) / max(n_terr.y, 0.3);
        let world = root + vec3<f32>(qr.x, dy + 0.012, qr.y);
        out.clip = frame.view_proj * vec4<f32>(world, 1.0);
        out.world = world;
        out.n_terr = n_terr;
        out.n_blade = n_terr;
        out.albedo = vec3<f32>(0.0);
        // its light: the canopy floor's (opener where the edge and the wear thin the canopy),
        // rising to the open lawn's toward its reach so it meets the ground's material there
        let open = clamp(max(c.lod.z * (1.0 - pr.edge_d), fld.y * 0.5), 0.0, 1.0);
        let to_ground = smoothstep(2.0, reach - 0.4, dcam);
        out.blade = vec4<f32>(-1.0 - to_ground, fld.y, f32(preset), mix(mix(0.15, 0.9, open), 1.0, to_ground));
        return out;
    }

    let bl = (vi - 6u) / 18u;
    let local = (vi - 6u) % 18u;
    let i = group * 4u + bl;
    let grow = clamp(n_f - f32(i), 0.0, 1.0);
    if (grow <= 0.0) {
        return sw_off();
    }
    let seg = local / 6u;
    let corner = local % 6u;
    var tseg = array<f32, 4>(0.0, 0.4, 0.75, 1.0);
    var top = false;
    var side = -1.0;
    switch corner {
        case 1u: { side = 1.0; }
        case 2u: { top = true; }
        case 3u: { side = 1.0; }
        case 4u: { top = true; side = 1.0; }
        case 5u: { top = true; }
        default: {}
    }
    let t = select(tseg[seg], tseg[seg + 1u], top);

    // the blade from the clump's crown
    let a = 6.2831853 * sw_hb(seed, i, 0x11u);
    let rr = sw_draw.clock.z * sqrt(sw_hb(seed, i, 0x12u));
    let out_dir = t1 * cos(a) + t2 * sin(a);
    let base = root + out_dir * rr - n_terr * 0.008;
    let bh = h_clump * mix(0.74, 1.12, sw_hb(seed, i, 0x13u)) * sqrt(grow);
    let lean_az = a + (sw_hb(seed, i, 0x14u) - 0.5) * 2.4;
    let lean_dir = t1 * cos(lean_az) + t2 * sin(lean_az);
    let lh = sw_hb(seed, i, 0x15u);
    let lean = mix(0.10, 0.62, lh * lh);
    let wv2 = sw_wind(root.xz, seed * 6.2831853 + f32(i) * 0.37);
    let wv = vec3<f32>(wv2.x, 0.0, wv2.y);
    let pos = base + up * bh * (t - 0.14 * lean * t * t) + lean_dir * (bh * lean * t * t) + wv * (t * t);
    let tang = normalize(up * bh * (1.0 - 0.28 * lean * t) + lean_dir * (2.0 * bh * lean * t) + wv * (2.0 * t));
    var width_dir = normalize(cross(up, lean_dir));
    // a blade seen edge-on turns part way toward the eye (no razor-thin shimmer)
    let to_cam = normalize(frame.cam_pos.xyz - base);
    let ch = to_cam - up * dot(to_cam, up);
    let ch_len = length(ch);
    if (ch_len > 1e-4) {
        let chn = ch / ch_len;
        let edge_on = 1.0 - smoothstep(0.0, 0.5, abs(dot(normalize(cross(width_dir, up)), chn)));
        let bill = normalize(cross(up, chn));
        let sgn = select(-1.0, 1.0, dot(width_dir, bill) >= 0.0);
        width_dir = normalize(mix(width_dir, bill * sgn, edge_on * 0.5));
    }
    let hw = 0.5 * width * sqrt(grow) * mix(1.0, 0.7, t);
    let world = pos + width_dir * (side * hw);
    let n_face = normalize(cross(width_dir, tang));
    // the leaf's rounded cross-section: +-30 degrees across its width
    let n_round = normalize(n_face + width_dir * (side * 0.55));

    // the blade's colour from the clump's field: cured blades straw, the rest green
    let bj = sw_hb(seed, i, 0x16u);
    var alb = green * mix(0.82, 1.16, sw_hb(seed, i, 0x17u));
    alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.8, 0.92, 0.82), c.moist * 0.6);
    if (bj < cure) {
        alb = mix(pr.straw, pr.soil, 0.3 * sw_hb(seed, i, 0x18u)) * mix(0.78, 1.15, sw_hb(seed, i, 0x19u));
    }
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.n_terr = n_terr;
    out.n_blade = n_round;
    out.albedo = alb;
    // the torn mown tip: its last 1-3 mm paler
    let tip_m = mix(0.001, 0.003, sw_hb(seed, i, 0x1au));
    out.blade = vec4<f32>(t, 1.0 - tip_m / max(bh, 0.005), f32(preset), 0.0);
    return out;
}

fn sw_shade(in: SwOut, front: bool) -> vec4<f32> {
    let v = normalize(frame.cam_pos.xyz - in.world);
    let n_terr = normalize(in.n_terr);
    let is_floor = in.blade.x < -0.5; // the floor: -1 - its blend to the ground
    var nb = normalize(in.n_blade);
    if (!front && !is_floor) {
        nb = -nb;
    }
    let preset = u32(in.blade.z + 0.5);
    let pr = ts_preset(preset);
    let tp = TsPatch(preset, 0.0, 1.0e4);
    let t = select(clamp(in.blade.x, 0.0, 1.0), in.blade.w, is_floor);
    var alb = in.albedo;
    if (is_floor) {
        // the floor's colour from the field at the point (world-locked: no seam between quads),
        // dead thatch near the eye, the ground's own colour toward the floor's reach
        let f = ts_field(in.world.xz, TsPatch(preset, in.blade.y, 1.0e4));
        let ground = ts_albedo(f, TsPatch(preset, in.blade.y, 1.0e4));
        let thatch = mix(pr.straw * 0.8, pr.soil, 0.35);
        alb = mix(mix(ground * 1.1, thatch, 0.35 + 0.3 * f.cure), ground, clamp(-in.blade.x - 1.0, 0.0, 1.0));
    } else if (in.blade.x > in.blade.y) {
        alb = mix(alb, pr.straw * 0.95, 0.5);
    }
    let l = look.key_dir.xyz;
    let c = ts_canopy_light(select(alb * pr.leaf_gain, alb, is_floor), nb, v, l, t, tp);

    var s_vis = 0.0;
    if (l.y > 0.02 && !is_floor && c.trans.g > 1e-5) {
        s_vis = lk_shadow(in.world, n_terr) * sky_cloud_transmittance(in.world);
    }
    // the blade's own leaf albedo (the preset's colours are the canopy's aggregate)
    let leaf = select(alb * pr.leaf_gain, alb, is_floor);
    var s: Surface;
    s.albedo = leaf;
    s.rough = select(mix(0.62, 0.42, t), 0.92, is_floor);
    s.metal = 0.0;
    s.ao = c.sky;
    // the leaf's normal leant toward the sky: inside a canopy a blade's light comes from above
    s.n = select(normalize(mix(nb, n_terr, 0.4)), n_terr, is_floor);
    s.alpha = 1.0;
    s.env = 0;

    // the light through the leaf from the sun behind it (the canopy's own shade on it in `c`)
    let trans = look.key.xyz * (s_vis / LK_PI) * c.trans;

    var m: Material;
    m.base = vec4<f32>(1.0);
    m.emissive = vec4<f32>(trans / max(lk_practical_gain(), 1e-4), 0.0);
    m.params = vec4<f32>(s.rough, 0.0, 1.0, 0.0);
    m.layer = 0;
    m.flags = 0u;
    m.rough_flatten = 0.0;
    m.thin_absorption = 0.0;

    // the canopy above the point shades its sun (look_light multiplies its key by this)
    lm_key_vis = c.sun;
    let col = look_light(s, m, v, in.world, n_terr, 0u);
    lm_key_vis = 1.0;
    return col;
}

@fragment
fn sward_fs(in: SwOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return sw_shade(in, front);
}

struct SwIdsOut {
    @location(0) color: vec4<f32>,
    @location(1) ids: vec2<u32>,
};

@fragment
fn sward_fs_ids(in: SwOut, @builtin(front_facing) front: bool) -> SwIdsOut {
    var out: SwIdsOut;
    out.color = sw_shade(in, front);
    out.ids = vec2<u32>(0xfffffffbu, 0u);
    return out;
}
