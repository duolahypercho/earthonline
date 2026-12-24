// ---- (`--sward-light`) the sward's light by canopy extinction (lawn_blades_sward_light.rs) ----
// Appended to the sward's draw shader only with the switch, after the constants that file
// generates (GC_X, GC_DEN, GC_SKY_K, GC_SUN_MU_MIN). Nothing here is a colour: it says how
// the light the engine already has is shared over the height of a blade.

// Campbell's beam extinction for ellipsoidal leaf angles at zenith cosine `mu`.
fn gc_k(mu: f32) -> f32 {
    let m = clamp(mu, 0.05, 1.0);
    return sqrt(GC_X * GC_X + (1.0 - m * m) / (m * m)) / GC_DEN;
}

// A blade's light at leaf area `above` for extinction `k`, over its mean across the blades the
// eye sees (random leaves: visible depth falls as kv exp(-kv L) down to `lai`). Its mean over
// those blades is 1, so the stand's mean is the ground's, seen between blades and past them.
fn gc_share(k: f32, kv: f32, lai: f32, above: f32) -> f32 {
    let mean = kv / (kv + k) * (1.0 - exp(-(kv + k) * lai)) / (1.0 - exp(-kv * lai));
    return exp(-k * above) / mean;
}

// x the sun's factor, y the sky's and the bounce's, at height fraction `t` of a tapering
// blade (leaf area above it: lai (1 - t)^2).
fn gc_light(t: f32, mu_view: f32, mu_sun: f32, lai_m: f32) -> vec2<f32> {
    let lai = max(lai_m, 0.01);
    let above = lai * (1.0 - t) * (1.0 - t);
    let kv = gc_k(mu_view);
    let sun = gc_share(gc_k(max(mu_sun, GC_SUN_MU_MIN)), kv, lai, above);
    // the sky: the uniform sky's integral of the beam's law, three Gauss points over mu^2
    let sky = 0.27777778 * (gc_share(GC_SKY_K.x, kv, lai, above) + gc_share(GC_SKY_K.z, kv, lai, above))
        + 0.44444444 * gc_share(GC_SKY_K.y, kv, lai, above);
    return vec2<f32>(sun, sky);
}
