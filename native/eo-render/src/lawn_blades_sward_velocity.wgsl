// Standalone dynamic motion-vector shader for `--turf-sward` mown sward blades
// (composed in lawn_blades_sward.rs::velocity_wgsl() with look_common_source()
// and sward_feature_consts() — zero look_light, zero preset tables, zero discard).
//
// Drawn inside `sky-velocity` (Rg16Float, read-only depth, GreaterEqual,
// depth bias { constant: 4, slope_scale: 1.0, clamp: 0.0 }). Collapses static
// thatch floor quads (`vi < 6u`), culled blades (`grow <= 0.0`), and frozen
// frames in the vertex stage so VEL_NONE stays untouched.

struct SwVelFrame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    probe_info: vec4<f32>,
    copy_step: vec4<f32>,
};

struct SwClump {
    pos_h: vec4<f32>,
    lod: vec4<f32>,
    n_xz: u32,
    field: u32,
    group: u32,
    moist: f32,
};

struct SwDraw {
    wind: vec4<f32>,
    clock: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: SwVelFrame;
@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(6) var<uniform> skyu: Sky;
@group(2) @binding(0) var<storage, read> sw_clumps: array<SwClump>;
@group(2) @binding(1) var<uniform> sw_draw: SwDraw;

// Exact mirror of turf_sward.wgsl `ts_pcg` / `ts_hash_i` / `ts_noise`.
fn ts_pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn ts_hash_i(c: vec2<i32>, salt: u32) -> f32 {
    let h = ts_pcg(bitcast<u32>(c.x) ^ ts_pcg(bitcast<u32>(c.y) ^ ts_pcg(salt)));
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn ts_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec2<i32>(i);
    let a = ts_hash_i(c, 0x51u);
    let b = ts_hash_i(c + vec2<i32>(1, 0), 0x51u);
    let d = ts_hash_i(c + vec2<i32>(0, 1), 0x51u);
    let e = ts_hash_i(c + vec2<i32>(1, 1), 0x51u);
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}

fn sw_hb(seed: f32, i: u32, salt: u32) -> f32 {
    return ts_hash_i(vec2<i32>(i32(seed * 16777216.0), i32(i)), salt);
}

fn sw_wind_at(p: vec2<f32>, phase: f32, t: f32) -> vec2<f32> {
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

struct SwVelOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) cur: vec4<f32>,
    @location(1) prev: vec4<f32>,
};

fn sw_vel_dead() -> SwVelOut {
    var out: SwVelOut;
    out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.cur = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.prev = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return out;
}

@vertex
fn sward_vel_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SwVelOut {
    let dt_s = select(0.0, skyu.taa.w, skyu.taa.y >= 0.5 && skyu.taa.w > 0.0005);
    // Collapse static thatch floor quads (`vi < 6u`), out-of-range instances, and frozen frames.
    if (ii >= arrayLength(&sw_clumps) || vi < 6u || dt_s <= 0.0) {
        return sw_vel_dead();
    }
    let c = sw_clumps[ii];
    let root = c.pos_h.xyz;
    let h_clump = c.pos_h.w;
    let n_f = c.lod.x;
    let width = c.lod.y;
    let seed = c.lod.w;
    let group = c.group & 0xffu;

    let bl = (vi - 6u) / 18u;
    let local = (vi - 6u) % 18u;
    let i = group * 4u + bl;
    let grow = clamp(n_f - f32(i), 0.0, 1.0);
    if (grow <= 0.0) {
        return sw_vel_dead();
    }

    let phase = seed * 6.2831853 + f32(i) * 0.37;
    let wv2_cur = sw_wind_at(root.xz, phase, sw_draw.clock.x);
    let wv2_prev = sw_wind_at(root.xz, phase, sw_draw.clock.x - dt_s);
    if (length(wv2_cur - wv2_prev) < 1e-7) {
        return sw_vel_dead();
    }

    let fld = unpack4x8unorm(c.field);
    let cure = fld.x;
    let clover = fld.z;
    let vig = fld.w * 2.0 - 1.0;
    let nxz = unpack2x16snorm(c.n_xz);
    let n_terr = normalize(vec3<f32>(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 0.01)), nxz.y));
    let up = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n_terr, 0.3));
    let ref_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(up.x) > 0.85);
    let t1 = normalize(cross(ref_axis, up));
    let t2 = cross(up, t1);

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

    let a = 6.2831853 * sw_hb(seed, i, 0x11u);
    let r_norm = sqrt(sw_hb(seed, i, 0x12u));
    let rr = sw_draw.clock.z * r_norm * select(1.0, 0.78, TS_LAWN_PHOTOREAL);
    let out_dir = t1 * cos(a) + t2 * sin(a);
    let base = root + out_dir * rr - n_terr * 0.008;
    var bh = h_clump * mix(0.74, 1.12, sw_hb(seed, i, 0x13u)) * sqrt(grow);
    var lean_az = a + (sw_hb(seed, i, 0x14u) - 0.5) * 2.4;
    let lh = sw_hb(seed, i, 0x15u);
    var lean = mix(0.10, 0.62, lh * lh);
    var kind_w_mul = 1.0;
    var kind_id = 0u;
    let bj = sw_hb(seed, i, 0x16u);
// sf:NATURAL_GRASS-
    let tuft_sp = ts_noise(root.xz / 0.68 + vec2<f32>(3.4, 7.1));
// sf:end
// sf:NATURAL_GRASS+
    let tuft_sp = f32(c.group >> 27u) / 31.0;
// sf:end
    if (TS_LAWN_PHOTOREAL) {
        let h_macro = tuft_sp * 0.56 + ts_noise(root.xz / 2.6 + vec2<f32>(9.2, 1.8)) * 0.44;
        let h_var = mix(0.62, 1.48, clamp(h_macro * 0.84 + vig * 0.22 + 0.08, 0.0, 1.0));
        let crown_h = mix(1.20, 0.74, r_norm * r_norm);
        bh = h_clump * h_var * crown_h * mix(0.86, 1.16, sw_hb(seed, i, 0x13u)) * sqrt(grow);
        lean_az = a + (sw_hb(seed, i, 0x14u) - 0.5) * mix(1.10, 0.48, r_norm);
        lean = mix(0.22, 0.86, lh * 0.55 + r_norm * 0.45) * mix(0.48, 1.45, r_norm);
        kind_w_mul = mix(1.12, 1.42, sw_hb(seed, i, 0x24u));
    }
// sf:NATURAL_GRASS-
    let lean_dir = t1 * cos(lean_az) + t2 * sin(lean_az);
// sf:end
// sf:NATURAL_GRASS+
    let grain_z = f32((c.group >> 17u) & 31u) / 31.0;
    let lay = f32((c.group >> 22u) & 31u) * (2.0 / 31.0) - 1.0;
    let grain = vec3<f32>(sqrt(max(1.0 - grain_z * grain_z, 0.0)), 0.0, grain_z);
    let lean_dir = normalize(t1 * cos(lean_az) + t2 * sin(lean_az) + (grain - up * dot(up, grain)) * (0.38 * lay));
// sf:end
    if (TS_LAWN_KINDS || TS_LAWN_PHOTOREAL) {
        let bk = sw_hb(seed, i, 0x21u);
        let weed_patch = smoothstep(0.64, 0.86, ts_noise(root.xz / 4.2 + vec2<f32>(8.1, 2.7)));
        let straw_cut = select(clamp(cure + 0.16, 0.18, 0.62), clamp(cure * 0.55 + 0.08, 0.10, 0.24), TS_LAWN_PHOTOREAL);
        if (TS_LAWN_PHOTOREAL && clover > 0.22 && bk < 0.14 * clover) {
            kind_id = 4u;
            bh = bh * mix(0.46, 0.66, lh);
            lean = mix(0.85, 1.50, r_norm);
            kind_w_mul = kind_w_mul * 1.45;
        } else if (bk < 0.045 * weed_patch) {
            kind_id = 3u;
            bh = bh * 0.38;
            lean = mix(1.2, 2.0, lh);
            kind_w_mul = kind_w_mul * 1.55;
        } else if (bk < select(0.15, 0.11, TS_LAWN_PHOTOREAL)) {
            kind_id = 2u;
            bh = select(bh * mix(0.36, 0.52, lh), clamp(bh * mix(0.24, 0.38, lh), 0.010, 0.024), TS_LAWN_PHOTOREAL);
            lean = mix(1.20, 1.95, sw_hb(seed, i, 0x22u));
            kind_w_mul = kind_w_mul * 0.78;
        } else if (bj < straw_cut) {
            kind_id = 1u;
            bh = bh * 0.90;
            lean = lean * 1.32;
            kind_w_mul = kind_w_mul * 0.82;
        }
    }

    let w_scale = select(1.0, 0.35, kind_id >= 2u);
    let wv_cur = vec3<f32>(wv2_cur.x, 0.0, wv2_cur.y) * w_scale;
    let wv_prev = vec3<f32>(wv2_prev.x, 0.0, wv2_prev.y) * w_scale;
    var cur_pos: vec3<f32>;
    var prev_pos: vec3<f32>;
    if (TS_LAWN_PHOTOREAL) {
        let drop_k = select(0.24, 0.42, kind_id >= 2u);
        let p1_base = up * (bh * 0.56) + lean_dir * (bh * lean * 0.24);
        let p2_base = up * (bh * max(1.0 - drop_k * lean, 0.22)) + lean_dir * (bh * lean);
        let omt = 1.0 - t;
        let k1 = 2.0 * omt * t;
        let k2 = t * t;
        cur_pos = base + (p1_base + wv_cur * 0.25) * k1 + (p2_base + wv_cur) * k2;
        prev_pos = base + (p1_base + wv_prev * 0.25) * k1 + (p2_base + wv_prev) * k2;
    } else {
        let pos_base = base + up * bh * (t - select(0.14, 0.28, kind_id >= 2u) * lean * t * t) + lean_dir * (bh * lean * t * t);
        let t2 = t * t;
        cur_pos = pos_base + wv_cur * t2;
        prev_pos = pos_base + wv_prev * t2;
    }

    var width_dir = normalize(cross(up, lean_dir));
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
    let tip_taper = select(select(0.7, 0.55, kind_id == 3u), select(0.42, 0.66, kind_id >= 3u), TS_LAWN_PHOTOREAL);
    let hw = 0.5 * width * kind_w_mul * sqrt(grow) * mix(1.0, tip_taper, t * t);
    let w_off = width_dir * (side * hw);
    let cur_world = cur_pos + w_off;
    let prev_world = prev_pos + w_off;

    var out: SwVelOut;
    out.clip = frame.view_proj * vec4<f32>(cur_world, 1.0);
    out.cur = skyu.vp * vec4<f32>(cur_world, 1.0);
    out.prev = skyu.prev_vp * vec4<f32>(prev_world, 1.0);
    return out;
}

@fragment
fn sward_vel_fs(in: SwVelOut) -> @location(0) vec4<f32> {
    let cw = select(in.cur.w, 1.0, abs(in.cur.w) < 1e-6);
    let pw = select(in.prev.w, 1.0, abs(in.prev.w) < 1e-6);
    let c = in.cur.xy / cw;
    let p = in.prev.xy / pw;
    return vec4<f32>((c - p) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
