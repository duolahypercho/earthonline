//! `--room-sun-patch` (off; on with `--interior-light`; lab toggle `room_sun_patch`, read when the
//! passes are built; works on `--bounce-by-ray`): a room's hit cells look for the sun's patch, and
//! do not only meet it by chance.
//!
//! A cell takes one cosine-weighted bounce ray a sample. The patch the sun throws through a window
//! fills a small part of what a wall sees and is far brighter than the rest, so neighbouring cells
//! differ by much of their own light: soft stains that no screen history can average, the cell
//! being what stays. With the switch each sample also takes a place on the open side of the room's
//! box that faces the sun, follows the sunlight inward from it, and where that lands on a sunlit
//! face in the room connects the cell to it with a shadow ray. The two ways are weighted against
//! each other by their chances (multiple importance sampling), so nothing is counted twice and the
//! mean is the one the cosine rays alone have. No opening list is needed: a ray from a side that
//! meets the wall and not a window lands outside the box and gives nothing.
//!
//! In rooms whose volume takes the sun away from hits (`IV_SEAL_SUN`) the rays carry no patch and
//! this adds none. Up to four rays more a sample in a sunlit room; not measured.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-sun-patch", "--no-room-sun-patch"];
const TOGGLE: &str = "room_sun_patch";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) The switch for this thread alone, inside `body`.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.set(self.0);
        }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let asked = crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    crate::lab::toggle_bool(TOGGLE, asked)
}

const HEAD: &str = "fn br_incoming(at: u32, p0: vec3f, n: vec3f, t0: f32) -> vec3f {\n";
/// Up to the cell's key, which `--ray-turf-tone` adds to.
const FACED: &str = "        if (dot(nf, dir) > 0.) { nf = -nf; }\n        let slot = br_cell(o + dir * t, nf, dir, t, face.what";

/// The hit cells' lighting kernel, once `br_incoming` (lumen/bounce_by_ray.wgsl) is in it.
pub(crate) fn light(s: &mut String) {
    if !(on() && s.contains(HEAD) && s.contains("fn rt_iv_eval(")) {
        return;
    }
    swap(s, HEAD, &HEAD.replace("br_incoming(", "br_incoming_ray("));
    swap(s, FACED, &FACED.replace("nf = -nf; }\n", "nf = -nf; }\n        rsp_take(q, o, dir, p0, n, nf, t);\n"));
    s.push_str(WGSL);
}

/// The chance per square metre, the light and the two weights are mirrored in the model of the test.
const WGSL: &str = "
// (`--room-sun-patch`; room_sun_patch.rs)
var<private> rsp_sub: vec3f;
var<private> rsp_count: u32;
// A point, and a direction, in a volume's own axes: across, up, back.
fn rsp_local(v: InteriorVolume, p: vec3f) -> vec3f {
    let at = p.xz - v.origin_extent.xy;
    return vec3f(dot(at, v.inv_basis.xy), p.y, dot(at, v.inv_basis.zw));
}
fn rsp_turn(v: InteriorVolume, d: vec3f) -> vec3f { return vec3f(dot(d.xz, v.inv_basis.xy), d.y, dot(d.xz, v.inv_basis.zw)); }
fn rsp_in(v: InteriorVolume, q: vec3f) -> bool {
    return q.x > -.05 && q.x < v.origin_extent.z + .05 && q.z > -.05 && q.z < v.origin_extent.w + .05
        && q.y > v.y_bounds_flags.x - .05 && q.y < v.y_bounds_flags.y + .05;
}
// The out-face of side `k`: front, back, left, right (the portal bits' order).
fn rsp_out(k: u32) -> vec3f {
    if (k < 2u) { return vec3f(0., 0., select(-1., 1., k == 1u)); }
    return vec3f(select(-1., 1., k == 3u), 0., 0.);
}
// The open sides that look toward the sun.
fn rsp_sides(v: InteriorVolume) -> u32 {
    let s = rsp_turn(v, look.key_dir.xyz);
    var mask = 0u;
    for (var k = 0u; k < 4u; k++) {
        if ((u32(max(v.portal_rect.z, 0.) + .5) & (1u << k)) != 0u && dot(rsp_out(k), s) > .05) { mask |= 1u << k; }
    }
    return mask;
}
fn rsp_room(p: vec3f) -> u32 {
    if (!(look.lx[21].w > .5 && look.sun.y > 0. && look.key_dir.w > 0.)) { return 99u; }
    for (var i = 0u; i < min(u32(look.lx[20].w + .5), 32u); i++) {
        let v = rt_fetch_interior(i);
        if (rsp_in(v, rsp_local(v, p)) && rsp_sides(v) != 0u) { return i; }
    }
    return 99u;
}
// Where on side `k` the sample is taken: from, to along the side, from, to up. The volume's
// declared opening span where it has one, else the whole side; the heights windows stand at. A
// point lit from outside this is left to the cosine ray alone, so the choice moves no light.
fn rsp_span(c: f32) -> vec2f {
    let n = u32(c + .5);
    return vec2f(f32(n >> 12u), f32(n & 4095u)) / 4095.;
}
fn rsp_rect(v: InteriorVolume, k: u32) -> vec4f {
    let along = select(v.origin_extent.w, v.origin_extent.z, k < 2u);
    var span = vec2f(max(v.portal_rect.x, 0.), min(v.portal_rect.y, along));
    if (!(span.y - span.x > .2)) { span = vec2f(0., along); }
    let low = v.y_bounds_flags.x;
    let high = min(low + 2.4, v.y_bounds_flags.y);
    // a volume of `--interior-light`'s base carries each side's span and the heights, from the
    // openings its walls are cut with (room_base.rs `sample_rect` is this on the processor)
    if ((u32(v.y_bounds_flags.z + .5) & 64u) != 0u) {
        var own = vec2f(0., along);
        if (v.haze_params[k] > 0.) { own = rsp_span(v.haze_params[k]) * along; }
        var up = vec2f(min(low + .4, high - .2), high);
        if (v.probe_box_max.w > 0.) { up = low + rsp_span(v.probe_box_max.w) * (v.y_bounds_flags.y - low); }
        return vec4f(own, up);
    }
    return vec4f(span, min(low + .4, high - .2), high);
}
// The chance per square metre that the sample through the sides lands on `x` (world) with normal `nx`.
fn rsp_density(v: InteriorVolume, x: vec3f, nx: vec3f) -> f32 {
    let q = rsp_local(v, x);
    if (!rsp_in(v, q)) { return 0.; }
    let s = rsp_turn(v, look.key_dir.xyz);
    let lo = vec3f(0., v.y_bounds_flags.x, 0.);
    let hi = vec3f(v.origin_extent.z, v.y_bounds_flags.y, v.origin_extent.w);
    let to = select(lo - q, hi - q, s > vec3f(0.));
    let t = to / select(s, vec3f(1e-6), abs(s) < vec3f(1e-6));
    if (t.y < min(t.x, t.z)) { return 0.; }
    var k = select(0u, 1u, s.z > 0.);
    if (t.x < t.z) { k = select(2u, 3u, s.x > 0.); }
    let mask = rsp_sides(v);
    if ((mask & (1u << k)) == 0u) { return 0.; }
    let out_at = q + s * min(min(t.x, t.y), t.z);
    let along = select(out_at.z, out_at.x, k < 2u);
    let r = rsp_rect(v, k);
    if (along < r.x || along > r.y || out_at.y < r.z || out_at.y > r.w) { return 0.; }
    return max(dot(rsp_turn(v, nx), s), 0.) / (abs(dot(rsp_out(k), s)) * (r.y - r.x) * (r.w - r.z) * f32(countOneBits(mask)));
}
// What the sun alone makes a face at `x` send, as the hit's own light has it (rt_scene.wgsl `rt_hit_light_ex`).
fn rsp_sun(x: vec3f, nx: vec3f, albedo: vec3f) -> vec3f {
    let lit = max(dot(nx, look.key_dir.xyz), 0.) * rt_solar_transmission() * (1. - rt_iv_eval(x).seal_sun);
    return clamp(albedo, vec3f(0.), vec3f(.92)) * look.key.xyz * (lit / LK_PI);
}
// The chance per square metre that the cosine ray from `p0` (face `n`) lands on `x`.
fn rsp_cosine(p0: vec3f, n: vec3f, x: vec3f, nx: vec3f) -> f32 {
    let to = x - p0;
    let r2 = max(dot(to, to), .01);
    let d = to / sqrt(r2);
    return max(dot(n, d), 0.) * max(-dot(nx, d), 0.) / (LK_PI * r2);
}
// Of a cosine ray that met a sunlit face: the share the other way carries.
fn rsp_take(q: RayIntersection, o: vec3f, dir: vec3f, p0: vec3f, n: vec3f, nx: vec3f, t: f32) {
    let room = rsp_room(p0);
    if (room == 99u) { return; }
    let x = o + dir * t;
    let pa = rsp_density(rt_fetch_interior(room), x, nx);
    if (!(pa > 0.) || rt_sun_visible(x + nx * .004, look.key_dir.xyz, rt.fwd.w) < .5) { return; }
    let albedo = rt_hit_shade(q, o, dir, 0., rt.fwd.w, false, 0.).albedo;
    rsp_sub = rsp_sun(x, nx, albedo) * (pa / (pa + rsp_cosine(o, n, x, nx)));
}
fn rsp_patch(at: u32, o: vec3f, n: vec3f) -> vec3f {
    let room = rsp_room(o);
    if (room == 99u) { return vec3f(0.); }
    let v = rt_fetch_interior(room);
    let mask = rsp_sides(v);
    rsp_count += 1u;
    let who = vec2u(at, bitcast<u32>(o.x + o.y * 7. + o.z * 13.));
    // places in the rectangle from the R2 sequence over the frames, shifted by the cell's own two
    // numbers: a sum of samples then holds the window's share of the rectangle nearly exactly,
    // where independent places left it to chance
    let n2 = lh_frame() * 4u + rsp_count;
    let xi = fract(rt_rand2(who, 0u, 0x5a7u) + vec2f(vec2u(n2 * 3242174889u, n2 * 2447445414u) >> vec2u(8u)) / 16777216.);
    var pick = u32(rt_rand2(who, lh_frame() * 16u + rsp_count, 0x5a8u).x * f32(countOneBits(mask)));
    var k = 0u;
    for (; k < 3u; k++) {
        if ((mask & (1u << k)) != 0u) {
            if (pick == 0u) { break; }
            pick -= 1u;
        }
    }
    let size = v.origin_extent.zw;
    let r_side = rsp_rect(v, k);
    let along = mix(r_side.x, r_side.y, xi.x);
    var at_side = vec2f(along, select(0., size.y, k == 1u));
    if (k >= 2u) { at_side = vec2f(select(0., size.x, k == 3u), along); }
    // (the axes are orthonormal, so this turns local back to world)
    let across = v.origin_extent.xy + v.inv_basis.xy * at_side.x + v.inv_basis.zw * at_side.y;
    let l = look.key_dir.xyz;
    let start = vec3f(across.x, mix(r_side.z, r_side.w, xi.y), across.y) + l * .6;
    let found = rt_hit_trace(start, -l, 0., length(vec3f(size.x, v.y_bounds_flags.y - v.y_bounds_flags.x, size.y)) + 1.);
    if (found.kind == RAY_QUERY_INTERSECTION_NONE) { return vec3f(0.); }
    let x = start - l * found.t;
    if (!rsp_in(v, rsp_local(v, x))) { return vec3f(0.); }
    let hit = rt_hit_shade(found, start, -l, 0., rt.fwd.w, false, 0.);
    let nx = select(hit.n, -hit.n, dot(hit.n, l) < 0.);
    let pa = rsp_density(v, x, nx);
    let to = x - o;
    let r = length(to);
    let pc = rsp_cosine(o, n, x, nx);
    if (!(pa > 0. && pc > 0. && r > .02) || rt_sun_visible(x + nx * .004, l, rt.fwd.w) < .5 || rt_blocked(o, to / r, 0., r - .01)) {
        return vec3f(0.);
    }
    return rsp_sun(x, nx, hit.albedo) * (pc / (pa + pc));
}
fn br_incoming(at: u32, p0: vec3f, n: vec3f, t0: f32) -> vec3f {
    rsp_sub = vec3f(0.);
    let met = br_incoming_ray(at, p0, n, t0);
    return max(met - rsp_sub, vec3f(0.)) + rsp_patch(at, p0 + n * clamp(t0 * .0005, .0015, .02), n);
}
";

#[cfg(test)]
mod tests;
