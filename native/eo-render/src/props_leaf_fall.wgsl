// (`--leaf-fall`, off by default) Leaves falling now and then from the street trees near the
// camera: appended to the leaf pipeline's module (props.rs `leaf_fall_source`), so a falling leaf
// is lit as the crowns' leaves are (`pr_lp_through`, `look_light`: the sun and its cascades, the
// sky, the light through the blade) and drawn in the props' colour pass after them.
//
// No state on the GPU or the CPU: each instance is a slot that, once per cycle of its own length
// (`LF_CYCLE_S`), draws one of the trees the game lists near the camera (`lf`, eo-app props.rs
// `fall_trees`: at most 64, nearest first; the nearer the likelier) and carries one of its leaves
// with the share the tree's rate asks of it (its leaves a second, the season's and the tree's
// size in it), so the trees shed at their rates whatever the slots. A leaf lets go in the outer, lower crown,
// falls at a leaf's speed (`LF_FALL_MS`; Vogel, Life in Moving Fluids: a broad leaf's terminal
// speed about 1-2 m/s), drifts with the wind, and falls one of three ways (Field, Klaus, Moore and
// Nori 1997: a falling plate flutters, tumbles or, between, spins):
//   * flutters, swinging side to side as it glides down, tipped into each swing and sinking
//     fastest at its bottom;
//   * tumbles end over end about a level axis;
//   * spins about the upright, tipped from it.
// It lies on the ground (the tree's ground plane, `LfTree::b.yz`) a few seconds and fades. The
// clock is the props' (`pr.lens.z`: the bench's path clock, a capture's fixed time, play's
// seconds), so a frame is the same at the same time.
//
// The blade is drawn, not sampled: a plane's palmate leaf (five lobes), the others' elliptic to
// lanceolate ones, a midrib, a petiole; its colour from its kind's shed leaves (`lf_colour`:
// green torn off by the wind, yellowing, brown), each leaf its own.

struct LfTree {
    // x, ground y, z (m) of the trunk's foot; the tree's height (m)
    a: vec4<f32>,
    // the crown's radius (m), the ground's gradient along x and z (m/m), the leaves it sheds a second
    b: vec4<f32>,
    // its kind (`LF_KIND_*`), its tint jitter (-1..1), unused, unused
    c: vec4<f32>,
};

struct LfTrees {
    // x trees listed, y slots drawn, zw unused
    head: vec4<u32>,
    t: array<LfTree, 64>,
};

@group(3) @binding(0) var<uniform> lf: LfTrees;

struct LfOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // across the blade -1..1, from its base (-1) to its tip (1)
    @location(2) uv: vec2<f32>,
    // the blade's albedo (linear)
    @location(3) @interpolate(flat) color: vec3<f32>,
    // x its kind, y its fade (1 seen, 0 gone)
    @location(4) @interpolate(flat) shape: vec2<f32>,
};

// a slot's cycle (s): the fall, the rest and the wait for its next leaf
const LF_CYCLE_S: vec2<f32> = vec2<f32>(14.0, 26.0);
// the leaves' mean speed down (m/s)
const LF_FALL_MS: vec2<f32> = vec2<f32>(0.8, 1.5);
// how long a leaf lies on the ground (s), its last LF_FADE_S fading
const LF_REST_S: vec2<f32> = vec2<f32>(6.0, 14.0);
const LF_FADE_S: f32 = 2.0;
// the drift with the wind (m/s): still air, a full gale (props' normalised wind speed, `pr.wire.w`)
const LF_DRIFT_MS: vec2<f32> = vec2<f32>(0.25, 2.6);
// no leaf lets go under this height above the ground (m): the walk's clearance under the crowns
const LF_LOWEST_M: f32 = 2.4;
// the light through a blade, against its reflectance (a leaf's ~0.5 in the green)
const LF_T_OVER_R: f32 = 0.55;
const LF_TAU: f32 = 6.2831853;

const LF_KIND_PLANE: u32 = 0u;
const LF_KIND_WATER_GUM: u32 = 1u;
const LF_KIND_NZ_CHRISTMAS: u32 = 2u;
const LF_KIND_LAUREL_FIG: u32 = 3u;
const LF_KIND_BOX: u32 = 4u;
const LF_KIND_MAGNOLIA: u32 = 5u;
const LF_KIND_OTHER: u32 = 6u;

fn lf_hash(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

// the leaf's `k`th uniform number in 0..1
fn lf_u(h: u32, k: u32) -> f32 {
    return f32(lf_hash(h ^ (k * 0x9E3779B9u)) >> 8u) / 16777216.0;
}

// `v` turned by `a` radians about the unit axis `k` (Rodrigues)
fn lf_rot(v: vec3<f32>, k: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

// the blade's length (m) and its width against its length, by kind
fn lf_size(kind: u32, u: f32) -> vec2<f32> {
    var s = vec2<f32>(mix(0.07, 0.12, u), 0.45);
    switch kind {
        case 0u: { s = vec2<f32>(mix(0.15, 0.22, u), 1.05); } // plane: as wide as long
        case 1u: { s = vec2<f32>(mix(0.08, 0.12, u), 0.38); } // water gum
        case 2u: { s = vec2<f32>(mix(0.06, 0.09, u), 0.45); } // NZ christmas tree
        case 3u: { s = vec2<f32>(mix(0.06, 0.09, u), 0.48); } // laurel fig
        case 4u: { s = vec2<f32>(mix(0.09, 0.14, u), 0.42); } // Brisbane box
        case 5u: { s = vec2<f32>(mix(0.14, 0.22, u), 0.42); } // southern magnolia
        default: {}
    }
    return s;
}

// a shed leaf's colour (sRGB albedo, decoded below): torn off green, yellowing, or brown and dry
fn lf_colour(kind: u32, u0: f32, u1: f32) -> vec3<f32> {
    var green = vec3<f32>(0.33, 0.39, 0.17);
    var yellow = vec3<f32>(0.62, 0.52, 0.20);
    var brown = vec3<f32>(0.42, 0.29, 0.16);
    var w = vec3<f32>(0.25, 0.35, 0.40); // shares: green, yellow, brown
    switch kind {
        case 0u: { yellow = vec3<f32>(0.60, 0.50, 0.22); brown = vec3<f32>(0.47, 0.34, 0.19); w = vec3<f32>(0.2, 0.3, 0.5); }
        case 1u: { yellow = vec3<f32>(0.66, 0.36, 0.16); w = vec3<f32>(0.25, 0.45, 0.3); } // the gums' old leaves redden
        case 4u: { yellow = vec3<f32>(0.68, 0.40, 0.18); w = vec3<f32>(0.25, 0.45, 0.3); }
        case 5u: { green = vec3<f32>(0.24, 0.30, 0.13); brown = vec3<f32>(0.40, 0.27, 0.15); w = vec3<f32>(0.15, 0.25, 0.6); }
        default: {}
    }
    var c = brown;
    if (u0 < w.x) {
        c = green;
    } else if (u0 < w.x + w.y) {
        c = yellow;
    }
    // each leaf a little lighter or darker, a little toward the next colour
    return c * mix(0.82, 1.12, u1);
}

fn lf_dead() -> LfOut {
    var o: LfOut;
    o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.world = vec3<f32>(0.0);
    o.normal = vec3<f32>(0.0, 1.0, 0.0);
    o.uv = vec2<f32>(0.0);
    o.color = vec3<f32>(0.0);
    o.shape = vec2<f32>(0.0);
    return o;
}

// the ground under (x, z) by the tree's plane (a little above it, so the blade is not in it)
fn lf_ground(tr: LfTree, x: f32, z: f32) -> f32 {
    return tr.a.y + tr.b.y * (x - tr.a.x) + tr.b.z * (z - tr.a.z) + 0.012;
}

@vertex
fn lf_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LfOut {
    let n = min(lf.head.x, 64u);
    if (n == 0u) {
        return lf_dead();
    }
    let t = pr.lens.z;
    // the slot's cycle and where in it the clock is
    let s0 = lf_hash(ii * 0x2545F491u + 0x68E31DA4u);
    let cycle_s = mix(LF_CYCLE_S.x, LF_CYCLE_S.y, lf_u(s0, 1u));
    let ph = t / cycle_s + lf_u(s0, 2u);
    let cycle = u32(floor(ph));
    let local = fract(ph) * cycle_s;
    let h = lf_hash(s0 ^ (cycle * 0x85EBCA6Bu));
    // the tree: the nearer the likelier (the list is nearest first; the i-th of n is drawn with
    // odds sqrt((i + 1) / n) - sqrt(i / n), the nearest 1 / sqrt(n)), so the trees in view have
    // the slots to shed at their rates: drawn evenly, the nearest of 64 had 1/64 of the slots and
    // shed at most about 0.8 leaves a second whatever its rate
    let pick = lf_u(h, 20u);
    let i = min(u32(f32(n) * pick * pick), n - 1u);
    let odds = sqrt(f32(i + 1u) / f32(n)) - sqrt(f32(i) / f32(n));
    let tr = lf.t[i];
    // carried with the share of the tree's slot cycles its rate asks for
    let share = tr.b.w * cycle_s / (f32(max(lf.head.y, 1u)) * max(odds, 1e-4));
    if (lf_u(h, 3u) >= share) {
        return lf_dead();
    }
    // where it lets go: the crown's outer, lower part
    let height = tr.a.w;
    let cr = max(tr.b.x, 0.5);
    let az = lf_u(h, 4u) * LF_TAU;
    let el = mix(-0.75, 0.45, lf_u(h, 5u));
    let rr = cr * mix(0.55, 1.0, sqrt(lf_u(h, 6u)));
    let centre_y = tr.a.y + 0.66 * height;
    let half_h = max(0.3 * height, 0.8);
    var p0 = vec3<f32>(tr.a.x + cos(az) * cos(el) * rr, centre_y + sin(el) * half_h, tr.a.z + sin(az) * cos(el) * rr);
    p0.y = max(p0.y, lf_ground(tr, p0.x, p0.z) + LF_LOWEST_M);
    // the drift: the wind's, else a breath of its own
    var wd = pr.wind.xy;
    if (dot(wd, wd) < 1e-4) {
        let a = lf_u(h, 7u) * LF_TAU;
        wd = vec2<f32>(cos(a), sin(a));
    }
    let drift = normalize(wd) * mix(LF_DRIFT_MS.x, LF_DRIFT_MS.y, clamp(pr.wire.w, 0.0, 1.0)) * mix(0.6, 1.3, lf_u(h, 8u));
    let v = mix(LF_FALL_MS.x, LF_FALL_MS.y, lf_u(h, 9u));
    // how it falls: 0 flutter, 1 tumble, 2 spin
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
    // the fall's length: to the ground where the drift brings it (once corrected for the drift)
    var land_t = (p0.y - lf_ground(tr, p0.x, p0.z)) / v;
    let lx = p0.x + drift.x * land_t;
    let lz = p0.z + drift.y * land_t;
    land_t = max((p0.y - lf_ground(tr, lx, lz)) / v, 0.2);
    let rest = mix(LF_REST_S.x, LF_REST_S.y, lf_u(h, 15u));
    if (local > land_t + rest) {
        return lf_dead();
    }
    let tt = min(local, land_t);
    let swing_k = select(0.3, 1.0, mode == 0u);
    var pos = p0 + vec3<f32>(drift.x, 0.0, drift.y) * tt + swing * (amp * swing_k * (sin(om * tt + phi) - sin(phi)));
    // a flutter sinks fastest at the bottom of each swing (its descent v (1 - 0.5 cos 2(wt + phi)))
    let sink = select(0.0, 0.5 * v / (2.0 * om) * (sin(2.0 * (om * tt + phi)) - sin(2.0 * phi)), mode == 0u);
    pos.y = p0.y - v * tt + sink;
    // the blade's frame: its normal and the direction of its tip
    let psi = lf_u(h, 16u) * LF_TAU;
    var nrm = vec3<f32>(0.0, 1.0, 0.0);
    var tip = vec3<f32>(cos(psi), 0.0, sin(psi));
    var fade = 1.0;
    if (local >= land_t) {
        // on the ground: flat on its plane, a little cupped up or down
        pos.y = lf_ground(tr, pos.x, pos.z);
        let gn = normalize(vec3<f32>(-tr.b.y, 1.0, -tr.b.z));
        let k = normalize(cross(gn, tip));
        nrm = lf_rot(gn, k, (lf_u(h, 17u) - 0.5) * 0.3);
        tip = normalize(tip - nrm * dot(tip, nrm));
        fade = 1.0 - smoothstep(land_t + rest - LF_FADE_S, land_t + rest, local);
    } else if (mode == 0u) {
        // tipped into its swing, turning slowly
        let k = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), swing));
        let tilt = 0.65 * cos(om * tt + phi);
        let yaw = 0.35 * tt;
        tip = lf_rot(tip, vec3<f32>(0.0, 1.0, 0.0), yaw);
        nrm = lf_rot(nrm, k, tilt);
        tip = lf_rot(tip, k, tilt);
    } else if (mode == 1u) {
        // end over end about a level axis
        let rate = LF_TAU * mix(1.2, 3.0, lf_u(h, 18u));
        let k = normalize(vec3<f32>(-tip.z, 0.0, tip.x));
        nrm = lf_rot(nrm, k, rate * tt + phi);
        tip = lf_rot(tip, k, rate * tt + phi);
    } else {
        // spinning about the upright, tipped from it
        let rate = LF_TAU * mix(1.0, 2.5, lf_u(h, 18u));
        let k = normalize(vec3<f32>(-tip.z, 0.0, tip.x));
        nrm = lf_rot(nrm, k, 0.6);
        tip = lf_rot(tip, k, 0.6);
        nrm = lf_rot(nrm, vec3<f32>(0.0, 1.0, 0.0), rate * tt);
        tip = lf_rot(tip, vec3<f32>(0.0, 1.0, 0.0), rate * tt);
    }
    // it shows as it leaves the foliage
    fade = fade * smoothstep(0.0, 0.35, local);
    let kind = u32(tr.c.x + 0.5);
    let size = lf_size(kind, lf_u(h, 19u));
    let across = normalize(cross(nrm, tip));
    let corner = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = corner[vi % 6u];
    let world = pos + across * (c.x * 0.5 * size.x * size.y) + tip * (c.y * 0.5 * size.x);
    var o: LfOut;
    o.clip = frame.view_proj * vec4<f32>(world, 1.0);
    o.world = world;
    o.normal = nrm;
    o.uv = c;
    o.color = srgb_decode(clamp(lf_colour(kind, lf_u(h, 20u), lf_u(h, 21u)) * (1.0 + 0.06 * tr.c.y), vec3<f32>(0.0), vec3<f32>(1.0)));
    o.shape = vec2<f32>(f32(kind), fade);
    return o;
}

// a pointed lobe's reach at angle `a` (its own at `at`, `top` long, `w` wide each side)
fn lf_lobe(a: f32, at: f32, top: f32, w: f32) -> f32 {
    let t = max(0.0, 1.0 - abs(a - at) / w);
    return 0.40 + (top - 0.40) * pow(t, 1.15);
}

// How far inside the blade's outline a point is (>0 inside), in the blade's uv (-1..1 across,
// base -1 to tip 1).
fn lf_inside(uv: vec2<f32>, kind: u32) -> f32 {
    // the petiole: a stalk off the base
    let stalk = 0.05 - abs(uv.x);
    var blade: f32;
    if (kind == LF_KIND_PLANE) {
        // palmate: a middle lobe and two pairs either side, pointed, about a point near the base,
        // their sinuses at 0.4 of the blade's half length; coarse teeth along the edge
        let q = uv - vec2<f32>(0.0, -0.3);
        let r = length(q);
        let a = atan2(q.x, q.y);
        var reach = 0.40 * clamp(1.0 - (abs(a) - 2.3) / 0.6, 0.0, 1.0);
        reach = max(reach, lf_lobe(a, 0.0, 1.0, 0.62));
        reach = max(reach, lf_lobe(abs(a), 0.98, 0.92, 0.6));
        reach = max(reach, lf_lobe(abs(a), 1.95, 0.55, 0.5));
        blade = reach * (1.0 + 0.035 * sin(16.0 * a)) - r;
    } else {
        // elliptic to lanceolate: widest a little below the middle, pointed at the tip
        let y = clamp(uv.y, -1.0, 1.0);
        let s = (y + 1.0) * 0.5;
        let w = pow(max(sin(3.14159 * pow(s, 0.85)), 0.0), 0.75);
        blade = w - abs(uv.x);
        blade = min(blade, 0.98 - abs(uv.y));
    }
    // the stalk below the blade's base
    let below = uv.y < select(-0.8, -0.6, kind == LF_KIND_PLANE);
    return select(blade, max(blade, select(-1.0, stalk, below)), below);
}

fn lf_shade(in: LfOut) -> vec4<f32> {
    let kind = u32(in.shape.x + 0.5);
    let d = lf_inside(in.uv, kind);
    let cov = clamp(d / max(fwidth(d), 1e-4) + 0.5, 0.0, 1.0) * in.shape.y;
    if (cov <= pr_dither(floor(in.clip.xy) + vec2<f32>(5.588238 * look.post2.w))) {
        discard;
    }
    let v = normalize(frame.cam_pos.xyz - in.world);
    var n = normalize(in.normal);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    // This leaf has no normal map or diffuse wrap. Only one face receives
    // the key. Keep the original bias normal for that face and share the
    // lookup between direct light (+n) and transmission (-n).
    let backlit = dot(-n, look.key_dir.xyz) > 0.0;
    lk_sun_pre = lk_shadow(in.world, select(n, -n, backlit));
    // the midrib (and on a plane its five main veins) a little paler, the edge a little darker
    var vein = abs(in.uv.x);
    if (kind == LF_KIND_PLANE) {
        // the five main veins out to the lobes' points
        let q = in.uv - vec2<f32>(0.0, -0.3);
        let a = abs(atan2(q.x, q.y));
        vein = min(min(abs(a), abs(a - 0.98)), abs(a - 1.95)) * length(q);
    }
    var albedo = in.color * (1.0 + 0.18 * (1.0 - smoothstep(0.0, 0.05, vein))) * mix(0.85, 1.0, smoothstep(0.0, 0.12, d));
    var s: Surface;
    s.albedo = albedo;
    s.rough = 0.55;
    s.metal = 0.0;
    s.ao = 1.0;
    s.n = n;
    s.alpha = 1.0;
    s.env = 0;
    var m: Material;
    m.base = vec4<f32>(albedo, 1.0);
    m.params = vec4<f32>(0.55, 0.0, 0.0, 0.0);
    m.layer = 0;
    m.flags = 0u;
    let through = pr_lp_through(albedo * LF_T_OVER_R, n, v, in.world, lk_sun_pre, 1.0);
    m.emissive = vec4<f32>(through / lk_practical_gain(), 0.0);
    m.rough_flatten = 0.0;
    m.thin_absorption = 0.0;
    return look_light(s, m, v, in.world, n, 0u);
}

@fragment
fn lf_fs(in: LfOut) -> @location(0) vec4<f32> {
    return lf_shade(in);
}

@fragment
fn lf_fs_ids(in: LfOut) -> PrIdsOut {
    var out: PrIdsOut;
    out.color = lf_shade(in);
    out.ids = vec2<u32>(0xfffffffdu, 0u);
    return out;
}
