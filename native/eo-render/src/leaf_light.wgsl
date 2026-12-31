// (`--leaf-light`) What a leaf does with light, one rule for the near leaves and the distant
// trees' pictures (props_draw.wgsl, tree_impostors.wgsl). No tint and no gain: the leaf's own
// reflectance, what it passes, and how much of the sky and ground its place in the crown leaves it
// (eo-props crown_light.rs).

// Transmittance over reflectance in each display primary's band, fresh broadleaf leaves (LOPEX93).
const LL_T_OVER_R: vec3<f32> = vec3<f32>(0.8, 0.95, 0.35);

// A leaf cannot pass on more than it takes in: R + T <= 1 in every band.
fn ll_transmittance(r: vec3<f32>) -> vec3<f32> {
    let a = clamp(r, vec3<f32>(0.0), vec3<f32>(1.0));
    return min(a * LL_T_OVER_R, vec3<f32>(1.0) - a);
}

// Approximate the first diffuse bounce of intercepted sunlight. Two
// randomly oriented surfaces each scatter half their two-sided albedo.
// The path to a neighbouring sunlit leaf crosses about half the canopy's
// optical thickness. No light is borrowed from a fully closed or open sky.
fn ll_bounce(sky: f32, r: vec3f, t: vec3f, incident: vec3f) -> vec3f {
    let a = clamp(r + t, vec3f(0.), vec3f(1.));
    let path = (1. - sky) * sqrt(max(sky, 0.));
    return max(incident, vec3f(0.)) * a * a * (.25 * path);
}

// Light met by `seen` of the way through the crown, with what the leaves on the way pass on:
// their absorptance's square root thins the depth (Goudriaan 1977). `r`, `t` the leaf's own.
fn ll_passed(seen: f32, r: vec3<f32>, t: vec3<f32>) -> vec3<f32> {
    let absorbed = clamp(vec3<f32>(1.0) - r - t, vec3<f32>(0.0), vec3<f32>(1.0));
// volume:off+
    return pow(vec3<f32>(max(seen, 1e-4)), sqrt(absorbed));
// volume:on+
    // The blocked solid angle also sees light reflected by the surrounding
    // foliage. One diffuse return, bounded by the blocked share. No lift in
    // enclosed darkness and no change to sun, cast shadows or open sky.
    let passed = pow(vec3<f32>(max(seen, 1e-4)), sqrt(absorbed));
    return passed + (vec3f(1.0) - passed) * r * seen;
// volume:end
}

// `look_light` multiplies the crown's shade by the screen's (`ao_fetch`), and both hold this tree's
// own leaves: the crown's share over this makes their product the darker of the two, so no leaf is
// counted twice. A wall or a car close by still darkens a leaf the crown leaves open.
fn ll_beside(crown: f32, screen: f32) -> f32 {
    return crown / max(max(crown, screen), 1e-3);
}

// A card printed with many leaves has one normal, where the leaves on it face many ways: as one
// mirror the whole spray flashed white in the sun. Their spread of slopes joins the facets' own
// (alpha^2 grows by twice the slopes' variance along an axis), as it does for the drawn leaves
// too small to see. The variance is the drawn leaves' (props_leaf_shapes.wgsl: pitch +-0.25, roll
// +-0.45, fold 0.25, droop 0.35), the mean of the two axes: JUDGED there, not measured.
const LL_CARD_SPREAD: f32 = 0.16;
fn ll_spread(rough: f32, spread: f32) -> f32 {
    let a2 = rough * rough;
    return sqrt(min(sqrt(a2 * a2 + spread), 1.0));
}

// The share a face sees: `seen` x of the sky, y of the ground, `up` its normal's height.
fn ll_face(seen: vec2<f32>, up: f32) -> f32 {
    return mix(seen.y, seen.x, clamp(up * 0.5 + 0.5, 0.0, 1.0));
}

// The light a leaf passes, by the angle between the way it goes on (to the eye) and the way it came
// (`cs` its cosine), over an even spread's: mostly even, part of it on along the beam
// (Henyey-Greenstein, g 0.5, a share of 0.3: the direct light through thin blades and edges).
fn ll_forward(cs: f32) -> f32 {
    let g = 0.5;
    let hg = (1.0 - g * g) / (4.0 * LK_PI * pow(max(1.0 + g * g - 2.0 * g * cs, 1e-4), 1.5));
    return 0.7 + 0.3 * hg * LK_PI;
}
