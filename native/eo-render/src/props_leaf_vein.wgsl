
// ---- (`--no-leaf-venation` turns it off) the leaves' venation programs ----
// Appended to props_draw.wgsl by props_leaf_vein.rs only with the switch on (with it off the
// `lv:` blocks and this text are left out, so the shader is the one before, byte for byte).
// Each leafy model carries a program word (`pr_leaf_prog`, generated from the models' rows):
// its venation class. The classes are the leaf-architecture
// ones (Ellis et al. 2009, Manual of Leaf Architecture, Cornell UP: the primary veins' course):
//   parallel  the monocots' blades and Plantago's ribs;
//   pinnate   one midrib, secondaries leaving it toward the tip and running to the margin;
//   palmate   several primaries from the blade's base, one to each lobe (Hedera's five), on a
//             blade's UVs (u across, 0.5 the midrib; v along, 0 the base);
//   palmate fan  the same on a fan's UVs (eo-props ground_plants `Gen::fan`: v the radius, u
//             0.5 + 0.5 v cos of the angle from the tip), whose UVs cannot carry the across
//             direction on the axis, so its veins are drawn in the albedo only.
// A vein is a groove in the upper face and paler than the blade between (the ivy photograph,
// vegetation-fix-evidence refs/: the green leaf pixels' luminance over their 9 px median, the
// glints left out, is 1.40 at the 90th percentile, so PR_LV_PALE 0.4 at a primary's centre;
// 57 % of the frame's pixels measured). Every term fades by `near`
// and by the UVs' footprint `fp` (UV units per pixel) before a vein is thinner than a pixel.
// On the blade material a pinnate leaf also keeps the blade's V fold at the midrib
// (props_draw.wgsl), without the blade's parallel ribs.
// No gloss: a glossy cuticle (roughness 0.34 on the ivy) was tried in w2r1 and drew the shaded
// ground ivy white-blue, the sky's reflection with nothing under the canopy occluding it; the
// cuticle keeps the leaf-BRDF roughness of props_draw.wgsl until the props' reflections are
// occluded there (the light stream, 2026-12-10).

const PR_LV_PARALLEL: u32 = 1u;
const PR_LV_PINNATE: u32 = 2u;
const PR_LV_PALMATE: u32 = 3u;
const PR_LV_PALMATE_FAN: u32 = 4u;
// a primary vein's paleness at its centre (the ivy photograph, above)
const PR_LV_PALE: f32 = 0.4;
// a pinnate midrib's paleness (the blades' midrib before: props_draw.wgsl `0.2 * exp(..)`)
const PR_LV_MIDRIB_PALE: f32 = 0.2;
// secondaries per side along the blade (INFERRED: the count is set as the leaf is laid down, so
// it does not grow with the leaf: Sack et al. 2012, Nat. Commun. 3:837)
const PR_LV_PAIRS: f32 = 9.0;
// how far toward the tip a secondary rises from the midrib to the margin (share of the length; INFERRED)
const PR_LV_RISE: f32 = 0.22;
// the groove's slope at a vein's flank (INFERRED)
const PR_LV_GROOVE: f32 = 0.25;

// one primary from the base at `a0` (rad from the blade's axis), the point at `x` across and `y`
// along: x its weight, yz the groove's height gradient in (x, y), its peak slope about 0.86.
fn pr_lv_ray(x: f32, y: f32, a0: f32, w: f32) -> vec3<f32> {
    let c = cos(a0);
    let sn = sin(a0);
    let off = x * c - y * sn;
    let k = exp(-off * off / (w * w)) * step(0.0, x * sn + y * c);
    let sl = 2.0 * off / w * k;
    return vec3<f32>(k, sl * c, -sl * sn);
}

// `kind` a model's program (`pr_leaf_prog`); x the albedo's gain, y and z the groove's height
// gradient along u and v (`pr_uv_bump`).
fn pr_leaf_vein(kind: u32, uv: vec2<f32>, near: f32, fp: f32) -> vec3<f32> {
    let u = uv.x - 0.5;
    let su = select(-1.0, 1.0, u >= 0.0);
    let h = min(abs(u) * 2.0, 1.0);
    let v = clamp(uv.y, 0.0, 1.0);
    var pale = 0.0;
    var g = vec2<f32>(0.0);
    if (kind == PR_LV_PARALLEL) {
        // the ribs along the blade, the midrib the strongest
        let q = 0.5 + 0.5 * cos(h * 18.849556);
        let rib = pow(q, 10.0) * (1.0 - smoothstep(0.85, 1.0, h)) * (1.0 - smoothstep(0.004, 0.012, fp));
        let mid = exp(-h * h * 120.0);
        pale = max(mid * PR_LV_MIDRIB_PALE, rib * 0.06);
        g = vec2<f32>(su * (2.0 * h * 11.0 * mid + rib * 0.5 * sin(h * 18.849556)), 0.0);
    } else if (kind == PR_LV_PINNATE) {
        let tip_f = 1.0 - smoothstep(0.86, 1.0, v);
        let mid = exp(-h * h * 260.0) * tip_f * (1.0 - smoothstep(0.03, 0.08, fp));
        // the secondaries: a phase along the blade that rises toward the tip away from the midrib
        let ph = (v - PR_LV_RISE * pow(h, 0.8)) * PR_LV_PAIRS;
        let q = 0.5 + 0.5 * cos(ph * 6.2831853);
        let band = smoothstep(0.05, 0.14, h) * (1.0 - smoothstep(0.72, 0.96, h)) * smoothstep(0.03, 0.12, v) * tip_f * (1.0 - smoothstep(0.004, 0.012, fp));
        let q15 = pow(q, 15.0);
        pale = max(mid, q15 * q * band * 0.6) * PR_LV_MIDRIB_PALE;
        let dir = normalize(vec2<f32>(-PR_LV_RISE * 0.8 * pow(max(h, 0.01), -0.2), 1.0));
        let s = 4.0 * q15 * sin(ph * 6.2831853) * band * 0.6;
        g = vec2<f32>(su * (2.0 * h * 16.0 * mid + s * dir.x), s * dir.y);
    } else if (kind == PR_LV_PALMATE || kind == PR_LV_PALMATE_FAN) {
        // the point across and along the axis from the blade's base; the primaries to the lobes
        // (eo-render verge_life `ivy_leaf`'s points at 22 and 49 deg in its UVs, or eo-props
        // ground_plants `vine`'s lobe centres 0.95 rad apart on the fan)
        let fan = kind == PR_LV_PALMATE_FAN;
        let y = select(v, 2.0 * u, fan);
        let x = select(abs(u), sqrt(max(v * v - 4.0 * u * u, 0.0)), fan);
        let a1 = select(0.389, 0.95, fan);
        let a2 = select(0.855, 1.9, fan);
        let r = select(length(vec2<f32>(u, v)), v, fan);
        let w = 0.035 * (1.0 - 0.55 * r);
        let k0 = pr_lv_ray(x, y, 0.0, w);
        let k1 = pr_lv_ray(x, y, a1, w * 0.85);
        let k2 = pr_lv_ray(x, y, a2, w * 0.7);
        let f = (1.0 - smoothstep(0.8, 1.0, r)) * (1.0 - smoothstep(0.02, 0.06, fp));
        pale = max(k0.x, max(k1.x, k2.x)) * f * PR_LV_PALE;
        g = select((k0.yz + k1.yz + k2.yz) * f * vec2<f32>(su, 1.0), vec2<f32>(0.0), fan);
    }
    return vec3<f32>(1.0 + near * pale, g * (near * PR_LV_GROOVE));
}
