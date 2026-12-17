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
// glint shows over its mean (a fainter one shows the mean).
var<private> lk_cp_on: bool;
var<private> lk_cp_flake: vec2<f32>;
var<private> lk_cp_peel: vec3<f32>;
var<private> lk_cp_spark: vec4<f32>;
var<private> lk_cp_pos: vec3<f32>;
var<private> lk_cp_gain: f32;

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

// The glinting flakes of a cell over their mean: 1 where a cell's mean is under
// 1 / `lk_cp_gain` (so no glint outshines its mean by more than the gain).
fn lk_cp_ratio(lam: f32, u: f32) -> f32 {
    if (lam * lk_cp_gain < 1.0) {
        return 1.0;
    }
    return lk_cp_count(lam, u) / lam;
}

// The glints of `rate` flakes per m^2 that send a light to the eye, over their mean,
// in the body's cells no wider than the pixel: the footprint's octave and the next
// blended by where it lies between them (each octave keeps its own draw, so a car's
// sparks hold as it nears or recedes), and the mean (1) past `lk_cp_spark.w`, where
// the camera's filter and history show it.
fn lk_cp_glint(rate: f32, salt: u32) -> f32 {
    let px = lk_cp_spark.x;
    let resolved = 1.0 - smoothstep(lk_cp_spark.w * 0.5, lk_cp_spark.w, px);
    if (!lk_cp_on || resolved <= 0.0 || rate <= 0.0) {
        return 1.0;
    }
    let o = log2(max(px, 1e-5));
    let k = floor(o);
    let c0 = exp2(k);
    let ok = u32(i32(k) + 64);
    let r0 = lk_cp_ratio(rate * c0 * c0, lk_cp_hash(floor(lk_cp_pos / c0), salt * 131u + ok));
    let r1 = lk_cp_ratio(rate * 4.0 * c0 * c0, lk_cp_hash(floor(lk_cp_pos / (2.0 * c0)), salt * 131u + ok + 1u));
    return mix(1.0, mix(r0, r1, o - k), resolved);
}

// A light of solid angle `sr` (sr) along `l`: the flakes whose normals (Beckmann,
// rms slope `lk_cp_spark.z`) send it to the eye, D(h) (n.h) sr / (4 l.h) of them per
// flake, their count over its mean (1 off the paint, on a solid colour and far off).
fn lk_cp_sparkle(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, sr: f32, salt: u32) -> f32 {
    if (!lk_cp_on || lk_cp_spark.y <= 0.0) {
        return 1.0;
    }
    let h = normalize(l + v);
    let nh = max(dot(n, h), 1e-3);
    let lh = max(dot(l, h), 0.05);
    let c2 = nh * nh;
    let m2 = max(lk_cp_spark.z * lk_cp_spark.z, 1e-4);
    let d = exp((c2 - 1.0) / (c2 * m2)) / (LK_PI * m2 * c2 * c2);
    return lk_cp_glint(lk_cp_spark.y * d * nh * sr / (4.0 * lh), salt);
}

// The lacquer's normal `n0` tilted by its orange peel (`n0` off the paint).
fn lk_cp_tilt(n0: vec3<f32>) -> vec3<f32> {
    return select(n0, normalize(n0 + lk_cp_peel), lk_cp_on);
}
