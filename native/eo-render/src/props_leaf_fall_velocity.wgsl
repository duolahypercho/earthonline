// Standalone dynamic motion-vector shader for `--leaf-fall` falling leaves
// (appended after look_common_source()). Mirrors props_leaf_fall.wgsl `lf_vs`
// and `lf_inside` cutout exactly while collapsing dead, resting-on-ground,
// newly-spawned, and frozen leaves so VEL_NONE stays untouched.

struct LfVelFrame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    copy_step: vec4<f32>,
};

struct LfPrParams {
    planes: array<vec4<f32>, 6>,
    cam: vec4<f32>,
    counts: vec4<u32>,
    mode: vec4<u32>,
    view_proj: mat4x4<f32>,
    lens: vec4<f32>,
    dome: vec4<f32>,
    wind: vec4<f32>,
    wire: vec4<f32>,
    extra: vec4<u32>,
};

struct LfTree {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
};

struct LfTrees {
    head: vec4<u32>,
    t: array<LfTree, 64>,
};

struct PrVelPrev {
    clock: vec4<f32>,
    wind: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: LfVelFrame;
@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(6) var<uniform> skyu: Sky;
@group(2) @binding(0) var<uniform> pr: LfPrParams;
@group(3) @binding(0) var<uniform> lf: LfTrees;
@group(3) @binding(1) var<uniform> pr_prev: PrVelPrev;

struct LfVelOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) cur: vec4<f32>,
    @location(1) prev: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) shape: vec2<f32>,
};

const LF_CYCLE_S: vec2<f32> = vec2<f32>(14.0, 26.0);
const LF_FALL_MS: vec2<f32> = vec2<f32>(0.8, 1.5);
const LF_DRIFT_MS: vec2<f32> = vec2<f32>(0.25, 2.6);
const LF_LOWEST_M: f32 = 2.4;
const LF_TAU: f32 = 6.2831853;
const LF_KIND_PLANE: u32 = 0u;

fn lf_hash(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

fn lf_u(h: u32, k: u32) -> f32 {
    return f32(lf_hash(h ^ (k * 0x9E3779B9u)) >> 8u) / 16777216.0;
}

fn lf_rot(v: vec3<f32>, k: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

fn lf_size(kind: u32, u: f32) -> vec2<f32> {
    var s = vec2<f32>(mix(0.07, 0.12, u), 0.45);
    switch kind {
        case 0u: { s = vec2<f32>(mix(0.15, 0.22, u), 1.05); }
        case 1u: { s = vec2<f32>(mix(0.08, 0.12, u), 0.38); }
        case 2u: { s = vec2<f32>(mix(0.06, 0.09, u), 0.45); }
        case 3u: { s = vec2<f32>(mix(0.06, 0.09, u), 0.48); }
        case 4u: { s = vec2<f32>(mix(0.09, 0.14, u), 0.42); }
        case 5u: { s = vec2<f32>(mix(0.14, 0.22, u), 0.42); }
        default: {}
    }
    return s;
}

fn lf_ground(tr: LfTree, x: f32, z: f32) -> f32 {
    return tr.a.y + tr.b.y * (x - tr.a.x) + tr.b.z * (z - tr.a.z) + 0.012;
}

fn lf_vel_dead() -> LfVelOut {
    var o: LfVelOut;
    o.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    o.cur = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.prev = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.uv = vec2<f32>(0.0);
    o.shape = vec2<f32>(0.0);
    return o;
}

// Evaluate one falling leaf corner in world space at `local_t` and wind `(wd_in, ws_in)`.
// Returns `vec4(world_xyz, land_t)`.
fn lf_pose_at(
    tr: LfTree,
    h: u32,
    p0: vec3<f32>,
    v: f32,
    mode: u32,
    amp: f32,
    om: f32,
    phi: f32,
    swing: vec3<f32>,
    psi: f32,
    size: vec2<f32>,
    c: vec2<f32>,
    local_t: f32,
    wd_in: vec2<f32>,
    ws_in: f32,
) -> vec4<f32> {
    var wd = wd_in;
    if (dot(wd, wd) < 1e-4) {
        let a = lf_u(h, 7u) * LF_TAU;
        wd = vec2<f32>(cos(a), sin(a));
    }
    let drift = normalize(wd) * mix(LF_DRIFT_MS.x, LF_DRIFT_MS.y, clamp(ws_in, 0.0, 1.0)) * mix(0.6, 1.3, lf_u(h, 8u));
    var land_t = (p0.y - lf_ground(tr, p0.x, p0.z)) / v;
    let lx = p0.x + drift.x * land_t;
    let lz = p0.z + drift.y * land_t;
    land_t = max((p0.y - lf_ground(tr, lx, lz)) / v, 0.2);

    let tt = min(local_t, land_t);
    let swing_k = select(0.3, 1.0, mode == 0u);
    var pos = p0 + vec3<f32>(drift.x, 0.0, drift.y) * tt + swing * (amp * swing_k * (sin(om * tt + phi) - sin(phi)));
    let sink = select(0.0, 0.5 * v / (2.0 * om) * (sin(2.0 * (om * tt + phi)) - sin(2.0 * phi)), mode == 0u);
    pos.y = p0.y - v * tt + sink;

    var nrm = vec3<f32>(0.0, 1.0, 0.0);
    var tip = vec3<f32>(cos(psi), 0.0, sin(psi));
    if (local_t >= land_t) {
        pos.y = lf_ground(tr, pos.x, pos.z);
        let gn = normalize(vec3<f32>(-tr.b.y, 1.0, -tr.b.z));
        let k = normalize(cross(gn, tip));
        nrm = lf_rot(gn, k, (lf_u(h, 17u) - 0.5) * 0.3);
        tip = normalize(tip - nrm * dot(tip, nrm));
    } else if (mode == 0u) {
        let k = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), swing));
        let tilt = 0.65 * cos(om * tt + phi);
        let yaw = 0.35 * tt;
        tip = lf_rot(tip, vec3<f32>(0.0, 1.0, 0.0), yaw);
        nrm = lf_rot(nrm, k, tilt);
        tip = lf_rot(tip, k, tilt);
    } else if (mode == 1u) {
        let rate = LF_TAU * mix(1.2, 3.0, lf_u(h, 18u));
        let k = normalize(vec3<f32>(-tip.z, 0.0, tip.x));
        nrm = lf_rot(nrm, k, rate * tt + phi);
        tip = lf_rot(tip, k, rate * tt + phi);
    } else {
        let rate = LF_TAU * mix(1.0, 2.5, lf_u(h, 18u));
        let k = normalize(vec3<f32>(-tip.z, 0.0, tip.x));
        nrm = lf_rot(nrm, k, 0.6);
        tip = lf_rot(tip, k, 0.6);
        nrm = lf_rot(nrm, vec3<f32>(0.0, 1.0, 0.0), rate * tt);
        tip = lf_rot(tip, vec3<f32>(0.0, 1.0, 0.0), rate * tt);
    }
    let across = normalize(cross(nrm, tip));
    let world = pos + across * (c.x * 0.5 * size.x * size.y) + tip * (c.y * 0.5 * size.x);
    return vec4<f32>(world, land_t);
}

@vertex
fn lf_vel_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LfVelOut {
    let n = min(lf.head.x, 64u);
    if (n == 0u || skyu.taa.y < 0.5 || pr_prev.clock.w < 0.5) {
        return lf_vel_dead();
    }
    let cur_t = pr.lens.z;
    let prev_t = pr_prev.clock.x;
    if (abs(cur_t - prev_t) < 1e-6 && length(pr.wind.xy - pr_prev.wind.xy) < 1e-6 && abs(pr.wire.w - pr_prev.clock.z) < 1e-6) {
        return lf_vel_dead();
    }
    let s0 = lf_hash(ii * 0x2545F491u + 0x68E31DA4u);
    let cycle_s = mix(LF_CYCLE_S.x, LF_CYCLE_S.y, lf_u(s0, 1u));
    let ph_off = lf_u(s0, 2u);
    let ph = cur_t / cycle_s + ph_off;
    let cycle_f = floor(ph);
    let local = fract(ph) * cycle_s;
    let prev_ph = prev_t / cycle_s + ph_off;
    let prev_cycle_f = floor(prev_ph);
    let prev_local = fract(prev_ph) * cycle_s;
    if (abs(prev_cycle_f - cycle_f) > 0.5 || prev_local < 0.0) {
        return lf_vel_dead();
    }
    let cycle = u32(max(cycle_f, 0.0));
    let h = lf_hash(s0 ^ (cycle * 0x85EBCA6Bu));
    let pick = lf_u(h, 20u);
    let i = min(u32(f32(n) * pick * pick), n - 1u);
    let odds = sqrt(f32(i + 1u) / f32(n)) - sqrt(f32(i) / f32(n));
    let tr = lf.t[i];
    let share = tr.b.w * cycle_s / (f32(max(lf.head.y, 1u)) * max(odds, 1e-4));
    if (lf_u(h, 3u) >= share) {
        return lf_vel_dead();
    }
    let height = tr.a.w;
    let cr = max(tr.b.x, 0.5);
    let az = lf_u(h, 4u) * LF_TAU;
    let el = mix(-0.75, 0.45, lf_u(h, 5u));
    let rr = cr * mix(0.55, 1.0, sqrt(lf_u(h, 6u)));
    let centre_y = tr.a.y + 0.66 * height;
    let half_h = max(0.3 * height, 0.8);
    var p0 = vec3<f32>(tr.a.x + cos(az) * cos(el) * rr, centre_y + sin(el) * half_h, tr.a.z + sin(az) * cos(el) * rr);
    p0.y = max(p0.y, lf_ground(tr, p0.x, p0.z) + LF_LOWEST_M);

    let v = mix(LF_FALL_MS.x, LF_FALL_MS.y, lf_u(h, 9u));
    let mu = lf_u(h, 10u);
    var mode = 0u;
    if (mu > 0.55) {
        mode = 1u;
    }
    if (mu > 0.85) {
        mode = 2u;
    }
    let amp = mix(0.15, 0.5, lf_u(h, 11u));
    let om = LF_TAU / mix(1.1, 2.2, lf_u(h, 12u));
    let phi = lf_u(h, 13u) * LF_TAU;
    let beta = lf_u(h, 14u) * LF_TAU;
    let swing = vec3<f32>(cos(beta), 0.0, sin(beta));
    let psi = lf_u(h, 16u) * LF_TAU;
    let kind = u32(tr.c.x + 0.5);
    let size = lf_size(kind, lf_u(h, 19u));
    let corner = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let c = corner[vi % 6u];

    let cur_pose = lf_pose_at(tr, h, p0, v, mode, amp, om, phi, swing, psi, size, c, local, pr.wind.xy, pr.wire.w);
    // Resting on the ground (or expired): leave VEL_NONE untouched for static camera reprojection.
    if (local >= cur_pose.w) {
        return lf_vel_dead();
    }
    let fade = smoothstep(0.0, 0.35, local);
    if (fade <= 0.0) {
        return lf_vel_dead();
    }
    let prev_pose = lf_pose_at(tr, h, p0, v, mode, amp, om, phi, swing, psi, size, c, prev_local, pr_prev.wind.xy, pr_prev.clock.z);
    let cur_world = cur_pose.xyz;
    let prev_world = prev_pose.xyz;
    let delta = cur_world - prev_world;
    if (dot(delta, delta) < 1e-12) {
        return lf_vel_dead();
    }

    var o: LfVelOut;
    o.clip = frame.view_proj * vec4<f32>(cur_world, 1.0);
    o.cur = skyu.vp * vec4<f32>(cur_world, 1.0);
    o.prev = skyu.prev_vp * vec4<f32>(prev_world, 1.0);
    o.uv = c;
    o.shape = vec2<f32>(f32(kind), fade);
    return o;
}

fn lf_dither(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn lf_lobe(a: f32, at: f32, top: f32, w: f32) -> f32 {
    let t = max(0.0, 1.0 - abs(a - at) / w);
    return 0.40 + (top - 0.40) * pow(t, 1.15);
}

fn lf_inside(uv: vec2<f32>, kind: u32) -> f32 {
    let stalk = 0.05 - abs(uv.x);
    var blade: f32;
    if (kind == LF_KIND_PLANE) {
        let q = uv - vec2<f32>(0.0, -0.3);
        let r = length(q);
        let a = atan2(q.x, q.y);
        var reach = 0.40 * clamp(1.0 - (abs(a) - 2.3) / 0.6, 0.0, 1.0);
        reach = max(reach, lf_lobe(a, 0.0, 1.0, 0.62));
        reach = max(reach, lf_lobe(abs(a), 0.98, 0.92, 0.6));
        reach = max(reach, lf_lobe(abs(a), 1.95, 0.55, 0.5));
        blade = reach * (1.0 + 0.035 * sin(16.0 * a)) - r;
    } else {
        let y = clamp(uv.y, -1.0, 1.0);
        let s = (y + 1.0) * 0.5;
        let w = pow(max(sin(3.14159 * pow(s, 0.85)), 0.0), 0.75);
        blade = w - abs(uv.x);
        blade = min(blade, 0.98 - abs(uv.y));
    }
    let below = uv.y < select(-0.8, -0.6, kind == LF_KIND_PLANE);
    return select(blade, max(blade, select(-1.0, stalk, below)), below);
}

@fragment
fn lf_vel_fs(in: LfVelOut) -> @location(0) vec4<f32> {
    let kind = u32(in.shape.x + 0.5);
    let d = lf_inside(in.uv, kind);
    let cov = clamp(d / max(fwidth(d), 1e-4) + 0.5, 0.0, 1.0) * in.shape.y;
    if (cov <= lf_dither(floor(in.clip.xy) + vec2<f32>(5.588238 * look.post2.w))) {
        discard;
    }
    let cw = select(in.cur.w, 1.0, abs(in.cur.w) < 1e-6);
    let pw = select(in.prev.w, 1.0, abs(in.prev.w) < 1e-6);
    let c = in.cur.xy / cw;
    let p = in.prev.xy / pw;
    return vec4<f32>((c - p) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
