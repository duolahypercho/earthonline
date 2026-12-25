// (`--lumen-haze`; sky_visibility.rs) What stands round each cell, so that a reader can ask whether
// the cell sees a point: for each of SV_WALL_SIDE² directions (an octahedral map, y the pole) the
// plane of the surface met by the fill's ray nearest to it. A point behind that plane is behind a
// wall. Exact for a flat wall whatever the direction; at a wall's edge as fine as the rays.
// One word: the plane's normal away from the cell (2 x 10 bits, octahedral), and its distance from
// the cell's point in steps of 1 / SV_WALL_STEPS_PER_M (12 bits; SV_WALL_NONE: nothing met).
const SV_WALL_SIDE: u32 = 10u;
const SV_WALL_TEXELS: u32 = 100u;
const SV_WALL_NONE: u32 = 4095u;
const SV_WALL_STEPS_PER_M: f32 = 64.;

fn sv_oct_enc(d: vec3f) -> vec2f {
    let a = d / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    var q = a.xz;
    if (a.y < 0.) { q = (1. - abs(a.zx)) * select(vec2f(-1.), vec2f(1.), a.xz >= vec2f(0.)); }
    return q * .5 + .5;
}

fn sv_oct_dec(u: vec2f) -> vec3f {
    var q = u * 2. - 1.;
    let y = 1. - abs(q.x) - abs(q.y);
    if (y < 0.) { q = (1. - abs(q.yx)) * select(vec2f(-1.), vec2f(1.), q >= vec2f(0.)); }
    return normalize(vec3f(q.x, y, q.y));
}

// sv:walls-fill
@group(2) @binding(4) var<storage, read_write> sv_walls: array<u32>;

// This thread's ray's plane: xyz the normal away from the cell, w the distance (under 0: none).
var<private> sv_hit_plane: vec4f;
var<workgroup> sv_planes: array<vec4f, SV_RAYS>;

fn sv_note(met: bool, n: vec3f, d: vec3f, t: f32) {
    sv_hit_plane = vec4f(0., 0., 0., -1.);
    if (!met) { return; }
    let m = normalize(n) * select(-1., 1., dot(n, d) >= 0.);
    sv_hit_plane = vec4f(m, dot(m, d) * t);
}

fn sv_wall_pack(plane: vec4f) -> u32 {
    if (plane.w < 0.) { return SV_WALL_NONE << 20u; }
    let q = vec2u(sv_oct_enc(plane.xyz) * 1023. + .5);
    return q.x | (q.y << 10u) | (min(u32(plane.w * SV_WALL_STEPS_PER_M + .5), SV_WALL_NONE - 1u) << 20u);
}

// Thread `texel` writes one direction of the cell in `slot`, after all the rays are back.
fn sv_wall_texel(texel: u32, slot: u32) {
    if (texel >= SV_WALL_TEXELS) { return; }
    let dir = sv_oct_dec((vec2f(vec2u(texel % SV_WALL_SIDE, texel / SV_WALL_SIDE)) + .5) / f32(SV_WALL_SIDE));
    var best = 0u;
    var nearest = -2.;
    for (var i = 0u; i < SV_RAYS; i++) {
        let c = dot(sv_dir(i), dir);
        if (c > nearest) {
            nearest = c;
            best = i;
        }
    }
    sv_walls[slot * SV_WALL_TEXELS + texel] = sv_wall_pack(sv_planes[best]);
}
