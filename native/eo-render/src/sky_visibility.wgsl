// (`--one-light-cache` bit 128; sky_visibility.rs) The share of the open sky's irradiance a
// cell's point gets, as `a0 + a . n`, in two grids round the eye. Geometry alone.
struct SvWindow {
    // xyz a window's origin in cells; level 0's w is the number of cells to cast
    origin: array<vec4i, 2>,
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

// The coefficients from the sky's share of the irradiance facing up and on the horizontal
// (the ambient volume's form; open sky: 0.5, 0, 0.5, 0).
fn sv_fit(up: f32, px: f32, nx: f32, pz: f32, nz: f32) -> vec4f {
    let a0 = .25 * (px + nx + pz + nz);
    return vec4f(a0, .5 * (px - nx), up - a0, .5 * (pz - nz));
}

// sv:fill
struct SvCell { light: u32, tag: u32 }
@group(1) @binding(0) var<uniform> sv: SvWindow;
@group(1) @binding(1) var<storage, read_write> sv_cells: array<SvCell>;
@group(1) @binding(2) var<storage, read> sv_asks: array<vec4i>;

const SV_RAYS: u32 = 48u;
const SV_REACH: f32 = 60.;
// what a tree's crown, met as a solid, lets through (crowns pass 10 to 30 %)
const SV_CROWN: f32 = .15;
const SV_STEPS: u32 = 6u;

// What each ray met: x the sky's share, y 1 where it began inside something.
var<workgroup> sv_ray: array<vec2f, SV_RAYS>;

fn sv_dir(i: u32) -> vec3f {
    // even over the upper hemisphere
    let y = (f32(i) + .5) / f32(SV_RAYS);
    let r = sqrt(max(1. - y * y, 0.));
    let phi = f32(i) * 2.3999632;
    return vec3f(r * cos(phi), y, r * sin(phi));
}

// One group a cell, one thread a ray: rays traced one after another in one thread are a
// long chain of waits that all later work of the frame stands behind.
@compute @workgroup_size(48)
fn sv_fill(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let ask = sv_asks[group.x];
    let level = u32(ask.w);
    let p = (vec3f(ask.xyz) + .5) * SV_CELL[level];
    let d = sv_dir(lane);
    var sky = 1.;
    var back = 0.;
    var start = 1e-3;
    for (var k = 0u; k < SV_STEPS; k++) {
        let h = rt_hit_ex(p, d, start, SV_REACH, false, 0.);
        if (!h.hit) { break; }
        // people, cars and panes of glass are passed: the screen's term has the movers,
        // and the sky comes in at a window
        if ((h.flags & (RT_HF_PERSON | RT_HF_CAR_PAINT | RT_F_GLASS)) != 0u) {
            start = h.t + .05;
            continue;
        }
        if ((h.flags & RT_HF_BACKFACE) != 0u && k == 0u) { back = 1.; }
        sky = select(0., SV_CROWN, (h.flags & RT_HF_FOLIAGE) != 0u);
        break;
    }
    sv_ray[lane] = vec2f(sky, back);
    workgroupBarrier();
    if (lane != 0u) { return; }
    var up = 0.; var px = 0.; var nx = 0.; var pz = 0.; var nz = 0.;
    var backs = 0u;
    for (var i = 0u; i < SV_RAYS; i++) {
        let r = sv_dir(i);
        let got = sv_ray[i];
        up += got.x * r.y;
        px += got.x * max(r.x, 0.);
        nx += got.x * max(-r.x, 0.);
        pz += got.x * max(r.z, 0.);
        nz += got.x * max(-r.z, 0.);
        backs += u32(got.y);
    }
    let w = 2. / f32(SV_RAYS);
    // a point inside something solid is no neighbour for a point outside it
    let valid = select(SV_VALID, 0u, backs * 5u > SV_RAYS * 2u);
    sv_cells[sv_slot(level, ask.xyz)] = SvCell(
        pack4x8snorm(clamp(sv_fit(up * w, px * w, nx * w, pz * w, nz * w), vec4f(-1.), vec4f(1.))),
        sv_tag(level, ask.xyz) | valid | SV_FILLED);
}

// sv:read
struct SvCell { light: u32, tag: u32 }
@group(2) @binding(0) var<uniform> sv: SvWindow;
@group(2) @binding(3) var<storage, read> sv_cells: array<SvCell>;

// The sky's share at world point `p` for normal `n` from one grid, and the weight of the
// cells that hold it (0: none; fades out over the window's last four cells).
fn sv_level(level: u32, p: vec3f, n: vec3f) -> vec2f {
    let g = (p + n * (.4 * SV_CELL[level])) / SV_CELL[level] - .5;
    let base = vec3i(floor(g));
    let f = g - floor(g);
    var sum = 0.;
    var held = 0.;
    for (var i = 0u; i < 8u; i++) {
        let q = vec3i(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u));
        let c = base + q;
        let cell = sv_cells[sv_slot(level, c)];
        if (cell.tag != (sv_tag(level, c) | SV_VALID | SV_FILLED)) { continue; }
        let t = select(vec3f(1.) - f, f, q == vec3i(1));
        let w = t.x * t.y * t.z;
        let a = unpack4x8snorm(cell.light);
        sum += w * clamp(a.x + dot(a.yzw, n), 0., 1.);
        held += w;
    }
    let at = g - vec3f(sv.origin[level].xyz);
    let inside = min(at, vec3f(SV_DIMS[level] - 1) - at);
    let edge = saturate(min(inside.x, inside.z) / 4.) * saturate(inside.y);
    return vec2f(sum / max(held, 1e-6), saturate(held * 4.) * edge);
}

// (share of the open sky at `n`, how far the grids cover the point). A downward face asks
// as a wall does: of the sky, its open share is nothing to divide by.
fn sv_sky(p: vec3f, n: vec3f) -> vec2f {
    let m = normalize(vec3f(n.x, max(n.y, 0.), n.z) + vec3f(1e-5, 0., 0.));
    let fine = sv_level(0u, p, m);
    var share = fine.x;
    var cover = fine.y;
    if (cover < 1.) {
        let coarse = sv_level(1u, p, m);
        let w = (1. - cover) * coarse.y;
        share = (share * cover + coarse.x * w) / max(cover + w, 1e-6);
        cover = cover + w;
    }
    return vec2f(saturate(share / (.5 + .5 * m.y)), cover);
}
