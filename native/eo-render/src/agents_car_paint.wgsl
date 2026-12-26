// (`--car-paint-master`, CM4 of Docs/CAR-MATERIALS-PLAN.md) The paint's lobes: their
// state and functions, joined to the cars' copy of look_light.wgsl and sky_light.wgsl
// alone (agents_car_paint.rs `splice`, which also puts the six calls into
// `look_light` and the clustered lamps' loop). The city's, the props' and the people's
// modules never hold it. SU1 (the shared surface light) would own these lobes; it does
// not exist yet, so CM4 lands them here.

// The paint's layers as agents_draw.wgsl `ag_cp_paint` sets them (zero elsewhere:
// every other surface as before). `lk_cp_flake`: the flakes' F0 per unit of the paint's
// colour (x) and the pigment's share of the base's diffuse (y); `lk_cp_peel`: the
// lacquer's orange-peel tilt (world, across the panel); `lk_cp_spark`: the pixel's
// footprint (m), the flakes per m^2 that can glint, their normals' rms slope
// (Beckmann), the footprint past which a glint shows its mean; `lk_cp_pos`: the point
// in the body's own frame (the flakes ride with the car); `lk_cp_gain`: the most a
// glint shows over the paint's mean; `lk_cp_cone`: the solid angle (sr) a flake sends
// a light into (its own spread: most flakes are no perfect mirror), added to the
// light's own; `lk_cp_mirror`: the share of the flakes (and of their light) that are
// mirrors, sending a light into its own solid angle alone (the sparks).
var<private> lk_cp_on: bool;
var<private> lk_cp_flake: vec2<f32>;
var<private> lk_cp_peel: vec3<f32>;
var<private> lk_cp_spark: vec4<f32>;
var<private> lk_cp_pos: vec3<f32>;
var<private> lk_cp_gain: f32;
var<private> lk_cp_cone: f32;
var<private> lk_cp_mirror: f32;
// Where a layer covers part of the paint (agents_draw.wgsl `ag_cp_settle`; 0 on a clean
// car): the F0 of what covers it, times its share (`lk_cp_bare`), and the flakes' part of
// the whole base's F0 (`lk_cp_part`, read with `lk_cp_bare` over 0 only).
var<private> lk_cp_bare: f32;
var<private> lk_cp_part: f32;

// The sun's solid angle (sr): its mean angular radius, 0.2666 degrees (IAU 2015
// nominal solar radius over 1 au), as pi r^2.
const LK_CP_SUN_SR: f32 = 6.8e-5;

// A uniform in [0, 1) for a cell of the body (integer coordinates) and a salt.
fn lk_cp_hash(c: vec3<f32>, salt: u32) -> f32 {
    var h = bitcast<vec3<u32>>(vec3<i32>(c)) * 1664525u + vec3<u32>(1013904223u + salt, 2654435769u ^ salt, 40503u + salt * 7u);
    h.x = h.x + h.y * h.z;
    h.y = h.y + h.z * h.x;
    h.z = h.z + h.x * h.y;
    h = h ^ (h >> vec3<u32>(16u));
    h.x = h.x + h.y * h.z;
    h.y = h.y + h.z * h.x;
    h.z = h.z + h.x * h.y;
    return f32(h.x >> 8u) * (1.0 / 16777216.0);
}

// A count of mean `lam` from a uniform `u` (as agents_draw.wgsl `ag_cf_count`): under a
// mean of one, one or none (a Poisson count's first two terms, its mean kept); over
// it, the mean and its spread (sqrt lam, narrowed under a mean of 3 so no count falls
// under 0 and the mean holds exactly) as a uniform of unit variance.
fn lk_cp_count(lam: f32, u: f32) -> f32 {
    return select(select(0.0, 1.0, u < lam), lam + min(sqrt(lam), lam * 0.57735) * (u - 0.5) * 3.4641, lam >= 1.0);
}

// Glinting flakes over their mean count `lam`. Under a mean of one, a glint or none
// (as often as a flake is there); where that glint would outshine the mean by more
// than `most`, only a share `w` of the mean glints and the rest is smooth, so the glint
// shows `most`: no glint passes it, the mean holds, and the glints fade into the mean
// as `lam` falls, with no edge where the cap starts to hold.
fn lk_cp_ratio(lam: f32, u: f32, most: f32) -> f32 {
    // (a select, no branch: agents_draw.wgsl `ag_cp_settle`)
    let w = min(lam * (most - 1.0) / max(1.0 - lam, 1e-30), 1.0);
    let few = 1.0 - w + select(0.0, w / max(lam, 1e-30), u < lam);
    return select(few, lk_cp_count(lam, u) / max(lam, 1.0), lam >= 1.0);
}

// A cell's glints over the flakes' mean light, from one draw `u`: the flakes (`lam.x`
// in the cell, each through its own cone; `u`'s low bits) and the mirrors among them
// (`lam.y`, `lk_cp_mirror` of the light; `u`'s high bits). A mirror's spark lifts the
// cell to `lk_cp_gain` at most; a cell where both glint at once is held to it.
fn lk_cp_cell(lam: vec2<f32>, u: f32) -> f32 {
    let g = lk_cp_mirror;
    let fine = lk_cp_ratio(lam.x, fract(u * 4096.0), lk_cp_gain);
    let spark = lk_cp_ratio(lam.y, u, (lk_cp_gain - 1.0 + g) / max(g, 1e-6));
    return min(mix(fine, spark, g), lk_cp_gain);
}

// The glints of `rate` flakes per m^2 that send a light to the eye (x through their own
// cones, y the mirrors), over their mean, in the body's cells no wider than the pixel:
// the footprint's octave and the next blended by where it lies between them (each
// octave keeps its own draw, so a car's sparks hold as it nears or recedes), and the
// mean (1) past `lk_cp_spark.w`, where the camera's filter and history show it.
fn lk_cp_glint(rate: vec2<f32>, salt: u32) -> f32 {
    let px = lk_cp_spark.x;
    let resolved = 1.0 - smoothstep(lk_cp_spark.w * 0.5, lk_cp_spark.w, px);
    let o = log2(max(px, 1e-5));
    let k = floor(o);
    let c0 = exp2(k);
    let ok = u32(i32(k) + 64);
    let r0 = lk_cp_cell(rate * (c0 * c0), lk_cp_hash(floor(lk_cp_pos / c0), salt * 131u + ok));
    let r1 = lk_cp_cell(rate * (4.0 * c0 * c0), lk_cp_hash(floor(lk_cp_pos / (2.0 * c0)), salt * 131u + ok + 1u));
    // (a select, no branch: agents_draw.wgsl `ag_cp_settle`)
    return select(1.0, mix(1.0, mix(r0, r1, o - k), resolved), lk_cp_on & (resolved > 0.0) & (rate.x > 0.0));
}

// A light of solid angle `sr` (sr) along `l`: the flakes whose normals (GGX of alpha
// `lk_cp_spark.z`, as the lobe they share out: `lk_ggx`'s at the flakes' roughness) send
// it to the eye, D(h) (n.h) (sr + the flake's own cone) / (4 l.h) of them per flake,
// and of the mirrors D(h) (n.h) sr / (4 l.h); their glints over the mean (1 off the
// paint, on a solid colour and far off).
fn lk_cp_sparkle(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, sr: f32, salt: u32) -> f32 {
    if (!lk_cp_on || lk_cp_spark.y <= 0.0) {
        return 1.0;
    }
    // Past the footprint where a glint shows its mean, lk_cp_glint returns 1: skip
    // the lobe's normal, dot and GGX work first (the lamp loop pays it per light). This branch
    // and the one above are kept for that; a whole panel or car takes one side of them.
    let resolved = 1.0 - smoothstep(lk_cp_spark.w * 0.5, lk_cp_spark.w, lk_cp_spark.x);
    if (resolved <= 0.0) {
        return 1.0;
    }
    let h = normalize(l + v);
    let nh = max(dot(n, h), 1e-3);
    let lh = max(dot(l, h), 0.05);
    let a2 = max(lk_cp_spark.z * lk_cp_spark.z, 1e-4);
    let t = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / (LK_PI * t * t);
    return lk_cp_among(lk_cp_glint(lk_cp_spark.y * d * nh / (4.0 * lh) * vec2<f32>(sr + lk_cp_cone, sr * lk_cp_mirror), salt));
}

// The flakes' glints `x` as they scale the whole base's lobe: the part of it that is no
// flake keeps its mean (a clean car's: `x` itself).
fn lk_cp_among(x: f32) -> f32 {
    return select(x, mix(1.0, x, lk_cp_part), lk_cp_bare > 0.0);
}

// The lacquer's normal `n0` tilted by its orange peel (`n0` off the paint).
fn lk_cp_tilt(n0: vec3<f32>) -> vec3<f32> {
    return select(n0, normalize(n0 + lk_cp_peel), lk_cp_on);
}
