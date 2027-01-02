// (`--one-light-cache` bit 128; sky_visibility.rs) The irradiance at a cell's point along six
// axes, in two grids round the eye, from what its rays meet: the hit cache's cells, the sun
// on a hit no cell holds, the sky on a miss. In the light field's feed it stands where the
// world probes' answer stood.
struct SvWindow {
    // xyz a window's origin in cells; level 0's w is the number of cells to cast
    origin: array<vec4i, 2>,
    // xyz the eye (the cells' lookup widens with distance from it)
    eye: vec4f,
}

const SV_CELL = array<f32, 2>(2., 8.);
const SV_DIMS = array<vec3i, 2>(vec3i(64, 16, 64), vec3i(64, 8, 64));
const SV_BASE = array<u32, 2>(0u, 65536u);
const SV_VALID: u32 = 0x40000000u;
const SV_FILLED: u32 = 0x80000000u;

fn sv_slot(level: u32, c: vec3i) -> u32 {
    let d = SV_DIMS[level];
    let w = ((c % d) + d) % d;
    return SV_BASE[level] + u32((w.y * d.z + w.z) * d.x + w.x);
}

// Which cell a slot holds: enough of its place that a neighbouring turn of the ring differs.
fn sv_tag(level: u32, c: vec3i) -> u32 {
    let w = vec3u(c);
    return (w.x & 0x3ffu) | ((w.z & 0x3ffu) << 10u) | ((w.y & 0xffu) << 20u) | (level << 28u);
}

// Six rgb irradiances (+x -x +y -y +z -z) as 18 half floats, and which cell they are.
struct SvCell { e: array<u32, 9>, tag: u32 }

// sv:fill
@group(2) @binding(0) var<uniform> sv: SvWindow;
@group(2) @binding(1) var<storage, read_write> sv_cells: array<SvCell>;
@group(2) @binding(2) var<storage, read> sv_asks: array<vec4i>;

const SV_RAYS: u32 = 128u;
const SV_REACH: f32 = 60.;
const SV_STEPS: u32 = 6u;

// What each ray brought: rgb its radiance, w 1 where it began inside something.
var<workgroup> sv_ray: array<vec4f, SV_RAYS>;

// Fixed directions over the whole sphere: no random term.
fn sv_dir(i: u32) -> vec3f {
    let y = 1. - (2. * f32(i) + 1.) / f32(SV_RAYS);
    let r = sqrt(max(1. - y * y, 0.));
    let phi = f32(i) * 2.3999632;
    return vec3f(r * cos(phi), y, r * sin(phi));
}

// A hit that no cell holds: the sun on it with its one shadow ray, its own glow, and the sky
// that one more ray from it meets, so a shaded wall out of the gather's sight is not black.
// The ray's direction is cosine-weighted about the face, one of a fixed low-discrepancy set by
// the thread (no random term): over a cell's rays the hits' share of the sky comes out.
fn sv_sun(h: RtHit, p: vec3f, lane: u32) -> vec3f {
    var e = vec3f(0.);
    let l = look.key_dir.xyz;
    let nl = max(dot(h.n, l), 0.);
    if (nl > 0. && look.sun.y > -.04 && look.key_dir.w > 0.) {
        e = look.key.xyz * (nl * rt_sun_visible(p + h.n * .004, l, SV_REACH) * rt_solar_transmission());
    }
    var sky = vec3f(0.);
    let u = fract(f32(lane) * .7548777 + .5);
    let phi = 6.2831853 * fract(f32(lane) * .5698403 + .5);
    let side = normalize(cross(h.n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(h.n.x) > .9)));
    let up = h.n * sqrt(1. - u) + sqrt(u) * (side * cos(phi) + cross(h.n, side) * sin(phi));
    if (up.y > 0.) { sky = rt_sky_radiance(up) * rt_sun_visible(p + h.n * .01, up, SV_REACH); }
    return clamp(h.albedo, vec3f(0.), vec3f(.92)) * (e / LK_PI + sky) + rt_emitted(h);
}

// The light one ray brings to `p`.
fn sv_light(p: vec3f, d: vec3f, lane: u32) -> vec4f {
    var h: RtHit;
    var start = 1e-3;
    var first = true;
    // people, cars and panes of glass are passed: the screen's term has the movers, and the
    // sky comes in at a window
    for (var k = 0u; k < SV_STEPS; k++) {
        h = rt_hit_ex(p, d, start, SV_REACH, false, 0.);
        if (!h.hit || (h.flags & (RT_HF_PERSON | RT_HF_CAR_PAINT | RT_F_GLASS)) == 0u) { break; }
        // If the skip uses the last step or the remaining reach, neither
        // the light nor the wall table may reuse this excluded surface.
        h.hit = false;
        start = h.t + .05;
        if (start >= SV_REACH) { break; }
        first = false;
    }
    if (!h.hit || (h.flags & RT_HF_WATER) != 0u) {
        return vec4f(rt_sky_radiance(vec3f(d.x, abs(d.y), d.z)), 0.);
    }
    if ((h.flags & RT_HF_BACKFACE) != 0u && first) { return vec4f(0., 0., 0., 1.); }
    let q = p + d * h.t;
    let slot = br_hit(q, d, h.t);
    if (slot != LH_NONE) { return vec4f(lh_cells[slot].light, 0.); }
    return vec4f(sv_sun(h, q, lane), 0.);
}

// One group a cell, one thread a ray: rays traced one after another in one thread are a
// long chain of waits that all later work of the frame stands behind.
@compute @workgroup_size(128)
fn sv_fill(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let ask = sv_asks[group.x];
    let level = u32(ask.w);
    let p = (vec3f(ask.xyz) + .5) * SV_CELL[level];
    sv_ray[lane] = sv_light(p, sv_dir(lane), lane);
    workgroupBarrier();
    if (lane != 0u) { return; }
    var sum: array<vec3f, 6>;
    var held: array<f32, 6>;
    var backs = 0u;
    for (var i = 0u; i < SV_RAYS; i++) {
        let d = sv_dir(i);
        let got = sv_ray[i];
        backs += u32(got.w);
        for (var a = 0u; a < 6u; a++) {
            let w = max(select(d[a / 2u], -d[a / 2u], (a & 1u) == 1u), 0.);
            sum[a] += got.rgb * w;
            held[a] += w;
        }
    }
    var v: array<f32, 18>;
    for (var a = 0u; a < 6u; a++) {
        let e = min(sum[a] * (LK_PI / max(held[a], 1e-8)), vec3f(65000.));
        v[3u * a] = e.x; v[3u * a + 1u] = e.y; v[3u * a + 2u] = e.z;
    }
    var cell: SvCell;
    for (var i = 0u; i < 9u; i++) { cell.e[i] = pack2x16float(vec2f(v[2u * i], v[2u * i + 1u])); }
    // a point inside something solid is no neighbour for a point outside it
    let valid = select(SV_VALID, 0u, backs * 5u > SV_RAYS * 2u);
    cell.tag = sv_tag(level, ask.xyz) | valid | SV_FILLED;
    sv_cells[sv_slot(level, ask.xyz)] = cell;
}

// sv:read
@group(2) @binding(0) var<uniform> sv: SvWindow;
@group(2) @binding(3) var<storage, read> sv_cells: array<SvCell>;

// The irradiance on face `f` (0..6) of the cell in `slot`.
fn sv_face(slot: u32, f: u32) -> vec3f {
    var e: vec3f;
    for (var k = 0u; k < 3u; k++) {
        let j = 3u * f + k;
        e[k] = unpack2x16float(sv_cells[slot].e[j / 2u])[j & 1u];
    }
    return e;
}

// The irradiance at world point `p` for normal `n` from one grid, and the weight of the
// cells that hold it (0: none; fades out over the window's last four cells).
fn sv_level(level: u32, p: vec3f, n: vec3f) -> vec4f {
    let g = (p + n * (.4 * SV_CELL[level])) / SV_CELL[level] - .5;
    let base = vec3i(floor(g));
    let f = g - floor(g);
    let side = vec3u(select(1u, 0u, n.x >= 0.), select(3u, 2u, n.y >= 0.), select(5u, 4u, n.z >= 0.));
    let n2 = n * n;
    var sum = vec3f(0.);
    var held = 0.;
    for (var i = 0u; i < 8u; i++) {
        let q = vec3i(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u));
        let c = base + q;
        let slot = sv_slot(level, c);
        if (sv_cells[slot].tag != (sv_tag(level, c) | SV_VALID | SV_FILLED)) { continue; }
        let t = select(vec3f(1.) - f, f, q == vec3i(1));
        let w = t.x * t.y * t.z;
        sum += w * (n2.x * sv_face(slot, side.x) + n2.y * sv_face(slot, side.y) + n2.z * sv_face(slot, side.z));
        held += w;
    }
    let at = g - vec3f(sv.origin[level].xyz);
    let inside = min(at, vec3f(SV_DIMS[level] - 1) - at);
    let edge = saturate(min(inside.x, inside.z) / 4.) * saturate(inside.y);
    return vec4f(sum / max(held, 1e-6), saturate(held * 4.) * edge);
}

// rgb the irradiance at `p` for `n` (the probes' own units), w how far the grids cover it.
fn sv_room(p: vec3f, n: vec3f) -> vec4f {
    let fine = sv_level(0u, p, n);
    var e = fine.rgb;
    var cover = fine.a;
    if (cover < 1.) {
        let coarse = sv_level(1u, p, n);
        let w = (1. - cover) * coarse.a;
        e = (e * cover + coarse.rgb * w) / max(cover + w, 1e-6);
        cover = cover + w;
    }
    return vec4f(e, cover);
}
