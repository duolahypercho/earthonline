// sf:AGE_MODEL+
// (`--age-model`, Priority 4 / SU4) Unified physical weathering, curvature-driven edge wear,
// cavity grime, damp/moss accumulation, and height-based 3-layer material blending.

fn age_hash2(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn age_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = age_hash2(i);
    let b = age_hash2(i + vec2<f32>(1.0, 0.0));
    let c = age_hash2(i + vec2<f32>(0.0, 1.0));
    let d = age_hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn age_fbm(p: vec2<f32>) -> f32 {
    return age_noise2(p) * 0.56 + age_noise2(p * 2.13 + vec2<f32>(7.4, 3.1)) * 0.29 + age_noise2(p * 4.71 + vec2<f32>(1.9, 11.3)) * 0.15;
}

// Smooth C1-continuous height-based 3-layer material blend: returns normalized weights
// (substrate, coating, age/moss) modulated by `w` so zero hard binary contour cliffs ever appear.
fn age_height_blend3(w: vec3<f32>, h: vec3<f32>, soft: f32) -> vec3<f32> {
    let a = h + w * 1.45;
    let top = max(a.x, max(a.y, a.z)) - max(soft, 0.05);
    let b = max(a - vec3<f32>(top), vec3<f32>(0.0)) * max(w, vec3<f32>(0.0));
    return b / max(b.x + b.y + b.z, 1e-6);
}

// Screen-space geometric curvature + height-map relief convexity.
// Positive = convex corner/edge/bevel (wear & chipping); Negative = concave cavity/joint (grime & AO).
fn age_curvature(ng: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, h: f32, mean_h: f32) -> f32 {
    let dnx = dpdx(ng);
    let dny = dpdy(ng);
    let lx2 = max(dot(dpx, dpx), 1e-6);
    let ly2 = max(dot(dpy, dpy), 1e-6);
    let geom_k = clamp((dot(dnx, dpx) / lx2 + dot(dny, dpy) / ly2) * 0.16, -1.0, 1.0);
    let relief_k = clamp((h - mean_h) * 2.2, -0.65, 0.65);
    return clamp(geom_k * 0.72 + relief_k * 0.45, -1.0, 1.0);
}

// Apply unified height-blended weathering + curvature edge wear + damp moss/grime to a Surface.
fn age_moss_falloff(clearance: f32) -> f32 {
    return exp(-clearance * 2.4);
}

fn age_wall_heights(y: f32, levels: vec2f) -> vec2f {
    return max(vec2f(y) - levels, vec2f(0.));
}

fn age_apply(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    ng: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    h: f32,
    mean_h: f32,
    levels: vec2f,
    seed: f32,
    is_painted: bool,
) {
    let fw = max(length(dpx), length(dpy));
    let keep = 1.0 - smoothstep(0.18, 0.75, fw);
    if (keep <= 0.01) {
        return;
    }
    // 1. Hemispheric sun exposure & generic upward sky-facing accumulation mask (`up_mask`).
    let eq_dir = vec2<f32>(0.18, 0.9836);
    let sun_dose = clamp(dot(ng.xz, eq_dir) * 0.5 + 0.5, 0.0, 1.0);
    let shade_damp = 1.0 - sun_dose;
    let up_mask = smoothstep(0.42, 0.90, ng.y);
    let wall_mask = 1.0 - abs(ng.y);
    let heights = age_wall_heights(world.y, levels);
    let local_y = heights.y;

    // 2. Geometric curvature (dpdx(ng)) for true architectural corners/bevels;
    //    texture height `h` ONLY modulates fine micro-variation inside physical weather zones
    //    (never spawns standalone blotches across dry mid-wall faces!).
    let dnx = dpdx(ng);
    let dny = dpdy(ng);
    let lx2 = max(dot(dpx, dpx), 1e-6);
    let ly2 = max(dot(dpy, dpy), 1e-6);
    let geom_k = clamp((dot(dnx, dpx) / lx2 + dot(dny, dpy) / ly2) * 0.18, -1.0, 1.0);
    let edge_wear_raw = smoothstep(0.06, 0.42, geom_k);
    let micro_crevice = clamp((mean_h - h) * 1.4, 0.0, 0.65);

    // 3. Physically grounded gravity weathering (strictly architectural — zero round camo spots!):
    //    - Fine vertical combed rainwater runoff streaks below every storey sill/cornice (3.65 m)
    //    - Grounded sidewalk splash & rising damp gradient strictly along 0..2.2 m base
    //    - Coastal SF olive-moss strictly in damp lower base crevices (< 0.85 m) and upward ledges
    //    - Broad vertical soot-to-sunlit height gradient (slightly warmer/weathered lower storeys)
    let wall_u = select(world.x, world.z, abs(ng.x) > abs(ng.z));
    let broad_var = age_noise2(vec2<f32>(wall_u * 0.07, world.y * 0.05) + vec2<f32>(seed * 5.3, seed * 2.7));
    let storey_idx = floor(heights.x / 3.65);
    let storey_v = fract(heights.x / 3.65);
    // High-frequency vertical streak channels (stretched 14:1 vertically so they read strictly as gravity water drips)
    let st_a = age_noise2(vec2<f32>(wall_u * 4.8 + seed * 11.1, storey_idx * 3.7 + world.y * 0.12));
    let st_b = age_noise2(vec2<f32>(wall_u * 14.5 + seed * 4.3, storey_idx * 7.1 + world.y * 0.22));
    let st_c = age_noise2(vec2<f32>(wall_u * 32.0 + seed * 9.7, storey_idx * 11.3 + world.y * 0.35));
    let streak_ch = st_a * 0.45 + st_b * 0.35 + st_c * 0.20;
    // Soft exponential gravity falloff downward from each storey cornice (`storey_v` near 1.0 -> 0.0)
    let sill_drop = exp(-max(1.0 - storey_v, 0.0) * 2.8) * (1.0 - smoothstep(0.95, 1.0, storey_v));
// sf:AGE_MODEL&!RUNS_FROM_SILLS+
    let rain_streak = smoothstep(0.38, 0.86, streak_ch) * sill_drop * wall_mask * (0.55 + 0.45 * broad_var);
// sf:AGE_MODEL&RUNS_FROM_SILLS+
    let rain_streak = 0.0; // (sill_runs.rs) no storey line sheds water: the runs hang from the sills (`fw_apply`)
// sf:AGE_MODEL+
    // Smooth sidewalk rising-damp & street splash gradient (strongest 0..1.2 m, tapering smoothly to 2.6 m)
// sf:AGE_MODEL&!ONE_FOOT_DIRT+
    let splash = exp(-local_y * 0.88) * (0.72 + 0.28 * st_b) * wall_mask;
// sf:AGE_MODEL&ONE_FOOT_DIRT+
    let foot_here = select(1.0, 0.0, foot_own); // (facade_age.wgsl `foot_dirt`)
    let splash = exp(-local_y * 0.88) * (0.72 + 0.28 * st_b) * wall_mask * foot_here;
// sf:AGE_MODEL+
    // Lower-storey street pollution patina gradient (subtle overall warmth/aging near street level)
    let street_patina = exp(-local_y * 0.14) * wall_mask * (0.65 + 0.35 * broad_var);
    // Authentic SF coastal moss strictly at damp shaded sidewalk base (< 0.85 m) & upward ledges
// sf:AGE_MODEL&!ONE_FOOT_DIRT+
    let base_moss = age_moss_falloff(local_y) * smoothstep(0.36, 0.82, st_b * 0.55 + st_c * 0.45) * (0.40 + 0.60 * shade_damp) * wall_mask;
// sf:AGE_MODEL&ONE_FOOT_DIRT+
    let base_moss = age_moss_falloff(local_y) * smoothstep(0.36, 0.82, st_b * 0.55 + st_c * 0.45) * (0.40 + 0.60 * shade_damp) * wall_mask * foot_here;
// sf:AGE_MODEL+
    let ledge_moss = up_mask * smoothstep(0.35, 0.82, broad_var * 0.55 + st_b * 0.45) * (0.40 + 0.60 * shade_damp);

    // 4. Smooth height-modulated 3-layer material blend (substrate <-> sun-weathered coat <-> runoff/splash/moss).
    //    `h` gently biases blend at relief transitions without creating standalone mid-wall patches.
// sf:AGE_MODEL&!ONE_FOOT_DIRT+
    let w_substrate = clamp((edge_wear_raw * select(0.55, 0.78, is_painted) + (1.0 - smoothstep(0.0, 0.55, local_y)) * 0.18 * st_b) * keep, 0.0, 0.75);
// sf:AGE_MODEL&ONE_FOOT_DIRT+
    let w_substrate = clamp((edge_wear_raw * select(0.55, 0.78, is_painted) + (1.0 - smoothstep(0.0, 0.55, local_y)) * 0.18 * st_b * foot_here) * keep, 0.0, 0.75);
// sf:AGE_MODEL+
    let w_age = clamp((rain_streak * 0.78 + splash * 0.88 + street_patina * 0.32 + (base_moss + ledge_moss) * 0.85) * keep, 0.0, 0.92);
    let w_coat = max(1.0 - w_substrate * 0.55 - w_age * 0.65, 0.18);

    let h_substrate = clamp(0.45 + h * 0.35 + edge_wear_raw * 0.25, 0.0, 1.0);
    let h_coat = clamp(0.45 + h * 0.30, 0.0, 1.0);
    let h_age = clamp(0.42 + (1.0 - h) * 0.32 + rain_streak * 0.28 + splash * 0.30, 0.0, 1.0);
    let bw = age_height_blend3(vec3<f32>(w_substrate, w_coat, w_age), vec3<f32>(h_substrate, h_coat, h_age), 0.45);

    // Layer 0 (exposed substrate): softly abraded warm limestone/mortar or burnished bare metal at corners.
    let base_luma = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sub_alb = select(
        mix((*s).albedo, vec3<f32>(clamp(base_luma * 1.24 + 0.06, 0.12, 0.74)) * vec3<f32>(1.06, 0.99, 0.88), 0.72),
        clamp((*s).albedo * 1.28 + vec3<f32>(0.06), vec3<f32>(0.20), vec3<f32>(0.90)),
        (*s).metal > 0.45
    );
    let sub_rough = select(clamp((*s).rough + 0.14, 0.50, 0.98), clamp((*s).rough - 0.18, 0.12, 0.58), (*s).metal > 0.45);

    // Layer 1 (primary finish: warm golden California sun weathering on south/west faces vs cool coastal shade).
    let sun_warm = mix(vec3<f32>(0.88, 0.93, 1.04), vec3<f32>(1.10, 1.02, 0.86), sun_dose);
    let bleach = sun_dose * 0.14 * wall_mask * keep;
    let coat_alb = mix((*s).albedo * mix(vec3<f32>(1.0), sun_warm, 0.72 * keep), vec3<f32>(clamp(base_luma * 1.08 + 0.03, 0.06, 0.84)), bleach);
    let coat_rough = clamp((*s).rough + (broad_var - 0.5) * 0.18 * keep + bleach * 0.32, 0.06, 0.98);

    // Layer 2 (rainwater mineral runoff soot + grounded sidewalk damp + coastal olive moss strictly at damp bases/ledges).
    let moss_share = clamp((base_moss + ledge_moss) * 1.65, 0.0, 1.0) * select(1.0, 0.0, (*s).metal > 0.45);
    let grime_alb = (*s).albedo * vec3<f32>(0.48, 0.45, 0.40);
    let moss_alb = mix((*s).albedo * vec3<f32>(0.32, 0.42, 0.22), vec3<f32>(0.075, 0.135, 0.045), 0.65);
    let age_alb = mix(grime_alb, moss_alb, moss_share * 0.82);
    let age_rough = clamp(mix(0.86, 0.96, moss_share) - splash * 0.22 * (1.0 - moss_share), 0.54, 0.98);

    (*s).albedo = sub_alb * bw.x + coat_alb * bw.y + age_alb * bw.z;
    (*s).rough = clamp(sub_rough * bw.x + coat_rough * bw.y + age_rough * bw.z, 0.04, 0.98);
    (*s).ao = clamp((*s).ao * (1.0 - bw.z * 0.36 - micro_crevice * 0.16 * keep), 0.18, 1.0);
}
// sf:end
