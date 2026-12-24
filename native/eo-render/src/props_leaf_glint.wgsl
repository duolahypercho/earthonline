
// ---- (`--leaf-glint`) the sun's highlight on a printed leaf card ----
// Appended to the look's text in the prop modules only with the switch (props_leaf_glint.rs).
// A card is many small leaves, not one surface: the leaves that show the sun to the eye are those
// whose normal is the half vector, as many as the leaf angle distribution holds there, about the
// world's vertical and whatever way the card faces.
//   BRDF = F(v.h) p(h) / (4 (G(l) n.v + G(v) n.l)): single scattering off the leaves of a deep
//   layer (Ross 1981; Knyazikhin et al., the area scattering phase function of leaf surfaces).
// p: the ellipsoidal distribution (Campbell 1986, 1990) at a mean inclination of 26.8 degrees,
// de Wit's planophile, which Pisek et al. 2013 found to fit broadleaf trees where a sphere does
// not; G: Campbell's projection for it. F: the leaf cuticle, a rough dielectric of index 1.2 to
// 1.7 (Bousquet et al. 2005), so F0 is the look's own 0.04. The cuticle's own roughness (slopes
// 0.08 to 0.5) is not added to the leaves' spread.

// 1 while a printed card is being lit
var<private> lk_leaf_glint: f32 = 0.0;

const LL_GLINT_CHI: f32 = 3.26;
// makes p integrate to 1 over the upper hemisphere (props_leaf_glint.rs holds it to the integral)
const LL_GLINT_NORM: f32 = 2.8597;

fn ll_glint_g(y: f32) -> f32 {
    let c = LL_GLINT_CHI;
    return sqrt(c * c * y * y + 1.0 - y * y) / (c + 1.774 * pow(c + 1.182, -0.733));
}

fn ll_card_glint(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>) -> vec3<f32> {
    let h = normalize(v + l);
    let d = h.y * h.y + LL_GLINT_CHI * LL_GLINT_CHI * (1.0 - h.y * h.y);
    let p = LL_GLINT_NORM / (d * d);
    let over = 4.0 * (ll_glint_g(abs(l.y)) * max(dot(n, v), 1e-4) + ll_glint_g(abs(v.y)) * max(dot(n, l), 1e-3));
    return brdf_f_schlick(max(dot(v, h), 0.0), f0) * (p / over);
}
