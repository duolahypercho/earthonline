// ---- the lawn sward's material (`--turf-sward`; lawn_blades_sward.rs) ----
// Appended to the city shader (look.rs, beside far_box.wgsl) only with the switch,
// with the presets (data/turf-presets.json) generated after it; with the switch off
// none of this is in any shader, so every caller sits inside a `// sf:TURF_SWARD`
// block (landmarks_surface.wgsl `nt_turf`, `nt_lawn_keep`; a kit lawn's call on the
// 1:1 base must too).
//
// Generic: these functions take a world position, a normal, the screen derivatives
// and a `TsPatch` (a preset, a wear 0-1 and the distance to the lawn's edge, m)
// that the caller makes from its own data. They read no city data, no texture and
// no place: the terrain, the blades (lawn_blades_sward_*.wgsl) and any flat lawn
// piece get one field, so blades and ground agree.
//
// The part above `ts:surface` is self-contained (the blades' cull compute shader
// composes it alone); the part below uses the city shader's `Surface`.

struct TsPatch {
    // the preset (`TS_PRESET_*`, generated from data/turf-presets.json)
    preset: u32,
    // worn share 0-1 the caller knows (the aerial survey's dry and worn ground)
    wear: f32,
    // distance to the lawn's edge (paths, kerbs, beds), metres (large: none known)
    edge_m: f32,
};

struct TsPreset {
    height_m: f32,
    height_jitter: f32,
    blade_w_m: f32,
    density: f32,
    clover: f32,
    cure: f32,
    wear_resp: f32,
    edge_band_m: f32,
    edge_h: f32,
    edge_d: f32,
    lai: f32,
    k_sun: f32,
    k_sky: f32,
    // a leaf's own albedo over the canopy's aggregate (the blades are lit as leaves)
    leaf_gain: f32,
    green_luma: f32,
    green: vec3<f32>,
    straw: vec3<f32>,
    soil: vec3<f32>,
};

// The lawn's state at a point: cured (straw) share, worn share, dead thatch,
// clover, vigour (-1 thin .. 1 lush) and bare soil, and the edge band's weight.
struct TsField {
    cure: f32,
    wear: f32,
    thatch: f32,
    clover: f32,
    vigour: f32,
    soil: f32,
    edge: f32,
};

// A green leaf transmits green: the renderer's leaf ratio of transmitted to
// reflected light (props_draw.wgsl `PR_LEAF_T_OVER_R`, the same measurement).
const TS_T_OVER_R: vec3<f32> = vec3<f32>(0.55, 0.85, 0.3);

fn ts_pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn ts_hash_i(c: vec2<i32>, salt: u32) -> f32 {
    let h = ts_pcg(bitcast<u32>(c.x) ^ ts_pcg(bitcast<u32>(c.y) ^ ts_pcg(salt)));
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

// value noise on an integer lattice (world-locked: exact far from the origin)
fn ts_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec2<i32>(i);
    let a = ts_hash_i(c, 0x51u);
    let b = ts_hash_i(c + vec2<i32>(1, 0), 0x51u);
    let d = ts_hash_i(c + vec2<i32>(0, 1), 0x51u);
    let e = ts_hash_i(c + vec2<i32>(1, 1), 0x51u);
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}

fn ts_turn(q: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(q.x * c - q.y * s, q.x * s + q.y * c);
}

fn ts_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The field at `xz`, a pixel spanning `fw` metres (finer octaves fade to their mean).
// Shares: the octave sums' spread is about 0.137 (cure) and 0.152 (clover), so
// the thresholds put the preset's share of the lawn past them.
fn ts_field_fw(xz: vec2<f32>, p: TsPatch, fw: f32) -> TsField {
    let pr = ts_preset(p.preset);
    // the slow warp every field rides on (no edge runs straight)
    let wp = ts_turn(xz / 31.0, 0.5);
    let q = xz + (vec2<f32>(ts_noise(wp + vec2<f32>(1.7, 9.2)), ts_noise(wp + vec2<f32>(6.3, 2.8))) - 0.5) * 12.0;
    let k2 = 1.0 - smoothstep(0.5, 1.6, fw);
    let k3 = 1.0 - smoothstep(0.15, 0.5, fw);
    // keep low-frequency ragged breakup active beyond 15 m grazing angles (fixes GGP hard tan block)
    let k2_rag = 1.0 - smoothstep(0.8, 2.8, fw);
    // irrigation and soil vigour (37 m and 11 m)
    let vig = (ts_noise(ts_turn(q / 37.0, 0.3)) * 0.62 + ts_noise(ts_turn(q / 11.0, 1.1) + vec2<f32>(3.7, 0.4)) * 0.38 - 0.5) * 2.0;
    // the lawn's own dry patches (5.5 m, 2.1 m, 0.7 m), drier where the vigour is low
    let cn = ts_noise(ts_turn(q / 5.5, 0.9) + vec2<f32>(11.3, 2.0)) * 0.62
        + mix(0.5, ts_noise(ts_turn(q / 2.1, 2.0) + vec2<f32>(5.1, 8.8)), k2) * 0.26
        + mix(0.5, ts_noise(ts_turn(xz / 0.7, 0.4) + vec2<f32>(7.7, 1.3)), k3) * 0.12;
    let mix_on = TS_LAWN_MIX || TS_LAWN_PHOTOREAL;
    let cure_share = select(pr.cure, clamp(pr.cure + select(0.12, 0.04, TS_LAWN_PHOTOREAL), 0.0, 0.85), mix_on);
    let thr = 0.715 - 0.41 * cure_share;
    let base_cure = smoothstep(thr - 0.11, thr + 0.11, cn - select(0.08, 0.14, mix_on) * vig);
    // the worn band along the lawn's edge, ragged
    let rag = mix(0.5, ts_noise(ts_turn(xz / 0.55, 1.3) + vec2<f32>(2.2, 4.9)), k3) - 0.5;
    let edge = 1.0 - smoothstep(0.0, pr.edge_band_m, p.edge_m + rag * 0.4 * pr.edge_band_m);
    let wear = clamp(max(p.wear * pr.wear_resp, edge * 0.45), 0.0, 1.0);
    // worn ground cures in a ragged mottle of straw and green, never a flat sheet or hard block
    let wrag_lo = mix(0.5, ts_noise(ts_turn(q / 3.2, 1.4) + vec2<f32>(1.9, 6.2)), k2_rag) - 0.5;
    let wrag_hi = mix(0.5, ts_noise(ts_turn(xz / 0.9, 0.7) + vec2<f32>(4.4, 3.1)), k3) - 0.5;
    let wrag = wrag_lo * 0.65 + wrag_hi * 0.35;
    let worn_cure = smoothstep(0.24, 0.92, wear + wrag * 0.55) * 0.52;
    let cure = clamp(max(base_cure, worn_cure), 0.0, 1.0);
    let soil_n = wrag_lo * 0.5 + (mix(0.5, ts_noise(xz / 0.45 + vec2<f32>(9.9, 0.3)), k3) - 0.5) * 0.5;
    let soil = smoothstep(0.68, 1.02, wear + soil_n * 0.5) * 0.45;
    let thatch_n = mix(0.5, ts_noise(ts_turn(xz / 1.4, 2.1) + vec2<f32>(3.3, 7.1)), k2);
    let thatch = clamp(cure * 0.55 + wear * 0.35 + select(0.0, smoothstep(0.45, 0.85, thatch_n - 0.15 * vig) * 0.30, mix_on), 0.0, 1.0);
    // clover in patches 0.3-2 m across, not in the worn or cured ground
    let cl = ts_noise(ts_turn(xz / 1.3, 2.4) + vec2<f32>(13.1, 6.0)) * 0.7 + mix(0.5, ts_noise(ts_turn(xz / 0.42, 0.2) + vec2<f32>(6.6, 2.2)), k3) * 0.3;
    let cthr = 0.80 - 1.05 * pr.clover;
    let clover = smoothstep(cthr - 0.03, cthr + 0.03, cl) * (1.0 - cure) * (1.0 - edge);
    return TsField(cure, wear, thatch, clover, vig, soil, edge);
}

// `ts_field_fw` at full detail (deterministic, world-locked).
fn ts_field(xz: vec2<f32>, p: TsPatch) -> TsField {
    return ts_field_fw(xz, p, 0.0);
}

// The live green's albedo for vigour `vig` and clover `clover` (linear).
fn ts_green(pr: TsPreset, vig: f32, clover: f32) -> vec3<f32> {
    var base = pr.green;
    if (TS_LAWN_MIX || TS_LAWN_PHOTOREAL) {
        // Warm California late-summer olive-green (~116-120 deg Oklab) instead of cold emerald.
        base = base * vec3<f32>(1.08, 0.99, 0.92);
    }
    var g = base * (1.0 + 0.14 * vig);
    g = g * mix(vec3<f32>(1.0), select(vec3<f32>(1.10, 1.0, 0.80), vec3<f32>(0.94, 1.0, 0.98), vig > 0.0), abs(vig) * 0.6);
    // white clover's leaves: slightly deeper warm-olive green
    let cl_tint = select(vec3<f32>(0.74, 0.9, 1.0), vec3<f32>(0.82, 0.92, 0.84), TS_LAWN_MIX || TS_LAWN_PHOTOREAL);
    return mix(g, base * cl_tint, clover);
}

// The sward's mean albedo where the field is `f` (linear).
fn ts_albedo(f: TsField, p: TsPatch) -> vec3<f32> {
    let pr = ts_preset(p.preset);
    var a = mix(ts_green(pr, f.vigour, f.clover), pr.straw, f.cure);
    if (TS_LAWN_MIX || TS_LAWN_PHOTOREAL) {
        let earth_thatch = mix(pr.soil, pr.straw * 0.72, 0.35);
        a = mix(a, earth_thatch, f.thatch * select(0.24, 0.30, TS_LAWN_PHOTOREAL));
    }
    return mix(a, pr.soil, f.soil);
}

// A ground photograph's colour read as worn or cured lawn (0 green turf .. 1 straw,
// soil or paving): its red over its green. For a caller with a ground image (the
// terrain's aerial survey); the image's colour itself is never drawn.
fn ts_cover_wear(c: vec3<f32>) -> f32 {
    let rg = c.r / max(c.g, 1e-4);
    return smoothstep(0.80, 1.18, rg) * 0.65;
}

// The canopy's light at height fraction `t` (0 the floor, 1 the top), for the
// mown sward of patch `p`: the sun's and the sky's share reaching it through the
// leaves above (Beer-Lambert, exp(-k L (1 - t)^2): Monsi and Saeki 1953, Campbell
// and Norman 1998; props_lib2/vegetation_models.rs), and the light a blade of
// albedo `alb` passes through to the eye from the sun on its far side (its
// transmission ratio TS_T_OVER_R, a forward lobe), per unit of the key's irradiance.
struct TsCanopy {
    sun: f32,
    sky: f32,
    trans: vec3<f32>,
};

fn ts_canopy_light(alb: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, t: f32, p: TsPatch) -> TsCanopy {
    let pr = ts_preset(p.preset);
    let depth = (1.0 - t) * (1.0 - t);
    // Relaxed Beer-Lambert floor so lower canopy / floor quads keep warm bounced energy
    // and near sward luminance matches the far ground seamlessly across FADE_START_M..FADE_END_M.
    let sun = mix(0.58, 1.0, exp(-pr.k_sun * pr.lai * depth));
    let sky = mix(0.68, 1.0, exp(-pr.k_sky * pr.lai * depth));
    // the sun on the blade's far side (n faces the eye): light through the leaf, strongest toward the sun
    let back = clamp(-dot(n, l), 0.0, 1.0);
    let fwd = pow(clamp(dot(-v, l) * 0.5 + 0.5, 0.0, 1.0), 3.0);
    let trans = alb * TS_T_OVER_R * (back * 0.7 + fwd * 0.9) * sun;
    return TsCanopy(sun, sky, trans);
}

// ts:surface (below: the city shader's `Surface`; the blades' cull leaves it out)

// (the terrain caller's inputs, set by landmarks_surface.wgsl `nt_lawn_keep` from the
// pre-aerial tone and the aerial survey; 0 where it did not run)
var<private> ts_lawn_w: f32 = 0.0;
var<private> ts_aerial_wear: f32 = 0.0;

// The lawn's surface past the blades' reach, from the field the blades use:
// its albedo (the field's colours over the incoming albedo's luminance, which
// keeps a scan's detail: pass the preset's `green_luma` grey for a flat
// surface), a matte roughness, and the incoming normal and AO kept.
fn ts_surface(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, p: TsPatch) {
    _ = n;
    let pr = ts_preset(p.preset);
    let fw = max(length(dpx), length(dpy));
    let f = ts_field_fw(world.xz, p, fw);
    let det = clamp(ts_luma((*s).albedo) / max(pr.green_luma, 1e-4), 0.45, 2.0);
    var alb = ts_albedo(f, p) * det;
    if (TS_LAWN_PHOTOREAL) {
        // Mirror organic tuft clumping & soft inter-tuft crevices directly on the terrain surface
        // using domain-warped, incommensurate rotated multi-octave noise (zero grid/checkerboard).
        let mk = 1.0 - smoothstep(0.03, 0.22, fw);
        let mk_fine = 1.0 - smoothstep(0.015, 0.09, fw);
        let tk = 1.0 - smoothstep(0.14, 0.55, fw);
        let tuft_sp = ts_noise(ts_turn(world.xz / 0.68, 0.41) + vec2<f32>(3.4, 7.1));
        alb = alb * mix(vec3<f32>(1.0), mix(vec3<f32>(0.91, 0.98, 0.93), vec3<f32>(1.07, 1.01, 0.82), tuft_sp), tk * 0.55);
        if (mk > 0.001) {
            let w0 = vec2<f32>(
                ts_noise(ts_turn(world.xz / 0.83, 0.37) + vec2<f32>(4.1, 1.3)),
                ts_noise(ts_turn(world.xz / 0.83, 1.94) + vec2<f32>(9.2, 5.7)),
            ) - 0.5;
            let pw = world.xz + w0 * 0.24;
            let n1 = ts_noise(ts_turn(pw / 0.43, 0.52) + vec2<f32>(2.1, 6.4));
            let n2 = ts_noise(ts_turn(pw / 0.19, 1.87) + vec2<f32>(7.4, 3.1));
            let n3 = mix(0.5, ts_noise(ts_turn(pw / 0.085, 2.91) + vec2<f32>(8.3, 1.9)), mk_fine);
            let org = n1 * 0.48 + n2 * 0.34 + n3 * 0.18;
            let crevice = smoothstep(0.38, 0.74, 1.0 - org);
            let dark_spot = smoothstep(0.58, 0.86, 1.0 - org);
            let earth_thatch = mix(pr.soil, pr.straw * 0.72, 0.36) * det;
            alb = mix(alb, earth_thatch, crevice * mk * 0.26);
            // Gentle, organic micro-relief (soft dark pockets without tiling or waffle patterns).
            let crown_mod = mix(1.04, 0.92, crevice) * mix(1.0, 0.86, dark_spot);
            alb = alb * mix(1.0, crown_mod, mk);
            let cavity_ao = mix(1.03, 0.84, crevice) * mix(1.0, 0.82, dark_spot);
            (*s).ao = (*s).ao * mix(1.0, cavity_ao, mk);
        }
    }
    (*s).albedo = alb;
    (*s).rough = max((*s).rough, mix(0.86, 0.95, f.cure));
}

// The flat lawn's canopy optics as an albedo tint (the terrain's `nt_turf`): toward the
// sun the blades' transmitted green and a sun-coloured sheen as highlights, in place of
// a gold glow over the whole lawn; no blue tint in the shade (the sky's own light is blue).
// `share`: the sun's share of the light, `graz` 1 - n.v, `fwd` toward the sun 0-1.
fn ts_canopy_tint(alb: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, share: f32, p: TsPatch) -> vec3<f32> {
    _ = alb;
    let pr = ts_preset(p.preset);
    let graz = 1.0 - clamp(dot(n, v), 0.0, 1.0);
    let fwd = smoothstep(-0.2, 0.85, dot(-v, l));
    // the visible canopy's mean depth: the top seen from above, deeper layers at grazing
    let t_vis = mix(0.82, 0.95, graz);
    let c = ts_canopy_light(alb, normalize(n + v), v, l, t_vis, p);
    // transmitted light over reflected (per albedo): green, toward the sun
    let trans = TS_T_OVER_R * (fwd * 0.55) * c.sun;
    // GGX sheen on the blades' mean normal (rough 0.42, F0 0.04), as an albedo share
    let h = normalize(l + v);
    let ndh = clamp(dot(n, h), 0.0, 1.0);
    var ggx: f32;
    if (SF_ONE_BRDF) {
        ggx = brdf_d_ggx(ndh, 0.42);
    } else {
        let a2 = 0.42 * 0.42 * 0.42 * 0.42;
        let dd = ndh * ndh * (a2 - 1.0) + 1.0;
        ggx = a2 / max(3.14159265 * dd * dd, 1e-4);
    }
    let sheen = 0.04 * ggx * pow(graz, 1.5) / max(pr.green_luma * 12.0, 1e-3);
    var tint = vec3<f32>(1.0) + share * (trans + vec3<f32>(min(sheen, 0.6)));
    if (TS_LAWN_PHOTOREAL) {
        // Subtle waxy cuticle sky sheen in shadow & overcast, rolled off at extreme glancing
        // hill-crest angles so overcast ridges stay completely smooth and natural.
        let crest_tame = smoothstep(0.04, 0.28, clamp(dot(n, v), 0.0, 1.0));
        let sky_sheen = (1.0 - share) * pow(graz, 3.6) * crest_tame * 0.06;
        tint = tint + vec3<f32>(0.92, 1.02, 1.10) * sky_sheen;
        // Crisp sunlit tip sheen contrast on mid-ground turf.
        tint = tint + vec3<f32>(1.04, 1.08, 0.72) * (share * (0.05 + 0.07 * fwd));
    }
    return tint;
}
