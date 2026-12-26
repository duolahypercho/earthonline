// Project screen-space position derivatives onto the smooth shading tangent
// plane so pixel footprints and aerial mip selection stay continuous across
// 2 m terrain triangles instead of jumping in 2x2-pixel quad steps.
fn park_smooth_deriv(p: vec3<f32>, n: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let v = normalize(frame.cam_pos.xyz - p);
    let perp = d - v * dot(d, v);
    let nv = dot(v, n);
    let denom = select(-max(-nv, 0.35), max(nv, 0.35), nv >= 0.0);
    return (perp - v * (dot(perp, n) / denom)).xz;
}

fn park_iso_footprint(p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> f32 {
    let v = normalize(frame.cam_pos.xyz - p);
    let px = dx - v * dot(dx, v);
    let py = dy - v * dot(dy, v);
    return max(length(px), length(py));
}

// Value noise (x) and its analytic gradient (yz) in a single 4-corner lookup.
fn park_noise_vg(q: vec2<f32>) -> vec3<f32> {
    let cell = floor(q);
    let f = fract(q);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = st_hash(cell);
    let b = st_hash(cell + vec2<f32>(1.0, 0.0));
    let c = st_hash(cell + vec2<f32>(0.0, 1.0));
    let d = st_hash(cell + vec2<f32>(1.0, 1.0));
    let val = mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
    let grad = du * vec2<f32>(mix(b - a, d - c, u.y), mix(c - a, d - b, u.x));
    return vec3<f32>(val, grad);
}

fn park_perturb_normal(n: vec3<f32>, grad_xz: vec2<f32>, strength: f32) -> vec3<f32> {
    let t = clamp(grad_xz * strength, vec2<f32>(-0.55), vec2<f32>(0.55));
    return normalize(n - vec3<f32>(t.x, 0.0, t.y));
}

// Procedural micro-grain, tonal breakup, and analytic bump when optional CC0
// ground scans are not installed. Every octave is footprint-filtered.
fn park_turf_procedural(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, px: f32, amount: f32, litter: f32) {
    if (amount <= 0.001) { return; }
    let q1 = vec2<f32>(p.x * 0.80 - p.z * 0.60, p.x * 0.60 + p.z * 0.80);
    let q2 = vec2<f32>(p.x * 0.52 + p.z * 0.85, -p.x * 0.85 + p.z * 0.52);
    let w1 = (1.0 - smoothstep(0.18, 0.65, px)) * amount;
    let w2 = (1.0 - smoothstep(0.038, 0.16, px)) * amount;
    let w3 = (1.0 - smoothstep(0.010, 0.044, px)) * amount;
    let w4 = (1.0 - smoothstep(0.003, 0.014, px)) * amount;
    var tint = vec3<f32>(1.0);
    var grad = vec2<f32>(0.0);
    var rough_d = 0.0;
    if (w1 > 0.0) {
        let m1 = st_noise(q1 * 1.35 + vec2<f32>(2.4, 7.1));
        let turf_patch = mix(vec3<f32>(0.91, 0.96, 0.87), vec3<f32>(1.11, 1.04, 0.88), m1);
        let leaf_patch = mix(vec3<f32>(0.86, 0.82, 0.76), vec3<f32>(1.16, 1.08, 0.92), m1);
        tint *= mix(vec3<f32>(1.0), mix(turf_patch, leaf_patch, litter), w1);
    }
    if (w2 > 0.0) {
        let g2 = park_noise_vg(q1 * 6.4 + vec2<f32>(3.7, 11.2));
        let clump = 1.0 + (g2.x - 0.5) * 0.15 * w2;
        let warm_trough = mix(vec3<f32>(1.04, 0.99, 0.91), vec3<f32>(0.97, 1.01, 0.96), smoothstep(0.25, 0.75, g2.x));
        tint *= clump * mix(vec3<f32>(1.0), warm_trough, 0.45 * w2);
        let g2_w = vec2<f32>(g2.y * 0.80 + g2.z * 0.60, -g2.y * 0.60 + g2.z * 0.80);
        grad += g2_w * (0.07 * w2);
        rough_d += (0.5 - g2.x) * 0.06 * w2;
    }
    if (w3 > 0.0) {
        let g3 = park_noise_vg(q2 * 22.0 + vec2<f32>(17.4, 6.1));
        let micro_ao = 1.0 - 0.14 * (1.0 - g3.x) * w3;
        tint *= (1.0 + (g3.x - 0.5) * 0.32 * w3) * micro_ao;
        let g3_w = vec2<f32>(g3.y * 0.52 - g3.z * 0.85, g3.y * 0.85 + g3.z * 0.52);
        grad += g3_w * (0.18 * w3);
        rough_d -= (g3.x - 0.5) * 0.05 * w3;
    }
    if (w4 > 0.0) {
        let g4 = park_noise_vg(p.xz * 54.0 + vec2<f32>(9.2, 27.5));
        tint *= 1.0 + (g4.x - 0.5) * 0.28 * w4;
        grad += g4.yz * (0.18 * w4);
    }
    (*s).albedo *= tint;
    (*s).rough = clamp((*s).rough + rough_d, 0.80, 0.98);
    if (dot(grad, grad) > 1e-6) {
        (*s).n = park_perturb_normal(n, grad, 1.0);
    }
}

fn park_asphalt_procedural(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, px: f32, amount: f32) {
    if (amount <= 0.001) { return; }
    let q1 = vec2<f32>(p.x * 0.80 - p.z * 0.60, p.x * 0.60 + p.z * 0.80);
    let q2 = vec2<f32>(p.x * 0.52 + p.z * 0.85, -p.x * 0.85 + p.z * 0.52);
    let w1 = (1.0 - smoothstep(0.16, 0.65, px)) * amount;
    let w2 = (1.0 - smoothstep(0.020, 0.085, px)) * amount;
    let w3 = (1.0 - smoothstep(0.005, 0.024, px)) * amount;
    var tint = vec3<f32>(1.0);
    var grad = vec2<f32>(0.0);
    var rough_d = 0.0;
    if (w1 > 0.0) {
        let m1 = st_noise(q1 * 0.62 + vec2<f32>(5.3, 1.9));
        let m2 = st_noise(q2 * 2.1 + vec2<f32>(14.2, 8.7));
        let patch_v = (m1 - 0.5) * 0.14 + (m2 - 0.5) * 0.11;
        tint *= (1.0 + patch_v * w1) * mix(vec3<f32>(1.0), mix(vec3<f32>(0.97, 0.97, 0.99), vec3<f32>(1.03, 1.01, 0.98), m2), w1);
        rough_d += (0.5 - m1) * 0.10 * w1;
    }
    if (w2 > 0.0) {
        let g2 = park_noise_vg(q1 * 15.0 + vec2<f32>(4.1, 13.7));
        let mineral = mix(vec3<f32>(0.94, 0.95, 0.96), vec3<f32>(1.06, 1.04, 1.01), g2.x);
        tint *= mix(vec3<f32>(1.0), mineral, w2);
        let g2_w = vec2<f32>(g2.y * 0.80 + g2.z * 0.60, -g2.y * 0.60 + g2.z * 0.80);
        grad += g2_w * (0.07 * w2);
        rough_d += (0.5 - g2.x) * 0.05 * w2;
    }
    if (w3 > 0.0) {
        let g3 = park_noise_vg(q2 * 44.0 + vec2<f32>(19.3, 8.4));
        let grit = park_grit(p.xz, px, 0.022);
        tint *= 1.0 + (g3.x - 0.5) * 0.30 * w3 + grit.x * 0.38 * amount;
        let g3_w = vec2<f32>(g3.y * 0.52 - g3.z * 0.85, g3.y * 0.85 + g3.z * 0.52);
        grad += g3_w * (0.18 * w3);
        rough_d -= (g3.x - 0.5) * 0.07 * w3;
    }
    (*s).albedo *= tint;
    (*s).rough = clamp((*s).rough + rough_d, 0.72, 0.96);
    if (dot(grad, grad) > 1e-6) {
        (*s).n = park_perturb_normal(n, grad, 1.0);
    }
}

fn park_dirt_procedural(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, px: f32, amount: f32) {
    if (amount <= 0.001) { return; }
    let q1 = vec2<f32>(p.x * 0.80 - p.z * 0.60, p.x * 0.60 + p.z * 0.80);
    let q2 = vec2<f32>(p.x * 0.52 + p.z * 0.85, -p.x * 0.85 + p.z * 0.52);
    let w1 = (1.0 - smoothstep(0.18, 0.75, px)) * amount;
    let w2 = (1.0 - smoothstep(0.026, 0.12, px)) * amount;
    let w3 = (1.0 - smoothstep(0.007, 0.032, px)) * amount;
    var tint = vec3<f32>(1.0);
    var grad = vec2<f32>(0.0);
    var rough_d = 0.0;
    if (w1 > 0.0) {
        let m1 = st_noise(q1 * 1.45 + vec2<f32>(6.4, 3.2));
        tint *= mix(vec3<f32>(1.0), mix(vec3<f32>(0.90, 0.87, 0.82), vec3<f32>(1.11, 1.07, 1.00), m1), w1);
        rough_d += (0.5 - m1) * 0.06 * w1;
    }
    if (w2 > 0.0) {
        let g2 = park_noise_vg(q1 * 7.2 + vec2<f32>(8.3, 2.9));
        tint *= 1.0 + (g2.x - 0.5) * 0.24 * w2;
        let g2_w = vec2<f32>(g2.y * 0.80 + g2.z * 0.60, -g2.y * 0.60 + g2.z * 0.80);
        grad += g2_w * (0.14 * w2);
        rough_d += (0.5 - g2.x) * 0.05 * w2;
    }
    if (w3 > 0.0) {
        let g3 = park_noise_vg(q2 * 28.0 + vec2<f32>(14.6, 21.1));
        let sparkle = mix(vec3<f32>(0.88, 0.85, 0.80), vec3<f32>(1.14, 1.10, 1.02), g3.x);
        tint *= mix(vec3<f32>(1.0), sparkle, w3);
        let g3_w = vec2<f32>(g3.y * 0.52 - g3.z * 0.85, g3.y * 0.85 + g3.z * 0.52);
        grad += g3_w * (0.19 * w3);
    }
    (*s).albedo *= tint;
    (*s).rough = clamp((*s).rough + rough_d, 0.84, 0.98);
    if (dot(grad, grad) > 1e-6) {
        (*s).n = park_perturb_normal(n, grad, 1.0);
    }
}

// Rich San Francisco woodland floor (dark moist humus, reddish-brown eucalyptus
// bark & needle duff, dappled coastal moss/ivy, and organic clod relief).
// Returns the woodland blend factor in [0, 1] so callers can keep flat open
// lawns crisp while transforming shaded stands and wooded hillsides.
fn park_woodland_floor(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, px: f32, canopy: f32) -> f32 {
    let slope = clamp(1.0 - n.y, 0.0, 1.0);
    let warp = vec2<f32>(
        st_noise(p.xz * 0.16 + vec2<f32>(4.2, 9.1)),
        st_noise(p.xz * 0.16 + vec2<f32>(15.7, 2.8)),
    ) - 0.5;
    let wp = p.xz + warp * 2.8;
    let q1 = vec2<f32>(p.x * 0.80 - p.z * 0.60, p.x * 0.60 + p.z * 0.80);
    let q2 = vec2<f32>(p.x * 0.52 + p.z * 0.85, -p.x * 0.85 + p.z * 0.52);
    let macro_wood = 0.55 * st_noise(wp * 0.24 + vec2<f32>(1.3, 6.4))
                   + 0.45 * st_noise(wp * 0.78 + vec2<f32>(8.9, 3.7));
    let fine_break = st_noise(q1 * 3.2 + warp * 1.8);
    let micro_dapple = st_noise(q2 * 8.6 + vec2<f32>(5.4, 12.1)) * (1.0 - smoothstep(0.04, 0.24, px));
    let canopy_wood = smoothstep(0.08, 0.52, canopy + 0.30 * (macro_wood - 0.5));
    // Steep wooded slopes (e.g. Strawberry Hill) carry humus/duff/moss even in
    // semi-open canopy gaps, while manicured open or gently terraced lawns stay clean.
    let hill_wood = smoothstep(0.055, 0.16, slope)
                  * smoothstep(0.08, 0.28, canopy + 0.08 * smoothstep(0.09, 0.22, slope));
    let woodland = clamp(max(canopy_wood, hill_wood * 0.94), 0.0, 1.0);
    if (woodland <= 0.002) { return 0.0; }

    // Deep damp chocolate-umber humus and dark loamy forest soil.
    let humus = mix(vec3<f32>(0.016, 0.011, 0.007), vec3<f32>(0.039, 0.026, 0.015), macro_wood);
    // Warm reddish-brown eucalyptus bark strips and cypress/pine needle duff.
    let duff_field = 0.46 * st_noise(wp * 0.38 + vec2<f32>(21.4, 5.1))
                   + 0.34 * st_noise(q1 * 1.45 + vec2<f32>(3.2, 17.8))
                   + 0.20 * fine_break;
    let duff_patch = smoothstep(0.32, 0.68, duff_field);
    let duff_tone = 0.55 * st_noise(q2 * 2.7 + vec2<f32>(11.0, 4.3)) + 0.45 * fine_break;
    let duff_col = mix(vec3<f32>(0.046, 0.023, 0.010), vec3<f32>(0.088, 0.046, 0.020), duff_tone);
    var floor_col = mix(humus, duff_col, duff_patch * 0.76);

    // Dappled deep coastal forest moss and dark emerald ivy groundcover with
    // broken organic tuft edges (avoiding smooth airbrushed blobs).
    let moss_n = 0.44 * st_noise(wp * 0.48 + vec2<f32>(31.2, 14.6))
               + 0.34 * st_noise(q2 * 1.95 + vec2<f32>(7.4, 23.1))
               + 0.22 * fine_break;
    let cool_bias = clamp(0.11 * max(-n.z, 0.0) + 0.12 * slope + 0.09 * canopy, 0.0, 0.22);
    let moss_mask = smoothstep(0.50, 0.68, moss_n + cool_bias + 0.10 * (micro_dapple - 0.5))
                  * smoothstep(0.16, 0.72, woodland);
    let moss_tone = 0.60 * st_noise(q1 * 3.8 + vec2<f32>(5.1, 19.3)) + 0.40 * fine_break;
    let moss_col = mix(vec3<f32>(0.013, 0.034, 0.010), vec3<f32>(0.031, 0.062, 0.015), moss_tone);
    floor_col = mix(floor_col, moss_col, moss_mask * 0.84);

    // Scattered fallen bark/leaf litter flecks breaking up both moss and humus.
    let fleck_vis = 1.0 - smoothstep(0.05, 0.26, px);
    if (fleck_vis > 0.0) {
        let fleck_n = st_noise(q2 * 5.6 + warp * 2.2) * st_noise(q1 * 11.4 + vec2<f32>(2.9, 14.3));
        let fleck = smoothstep(0.46, 0.74, fleck_n) * fleck_vis;
        let bark_bit = mix(vec3<f32>(0.058, 0.032, 0.015), vec3<f32>(0.102, 0.062, 0.028), fine_break);
        floor_col = mix(floor_col, bark_bit, fleck * 0.62);
    }

    // Footprint-filtered mid-slope earth swells, clod undulation, and litter relief.
    let w_swell = (1.0 - smoothstep(0.14, 0.58, px)) * woodland;
    let w_clod = (1.0 - smoothstep(0.055, 0.28, px)) * woodland;
    let w_twig = (1.0 - smoothstep(0.012, 0.072, px)) * woodland;
    var detail_mul = 1.0;
    var grad = vec2<f32>(0.0);
    var clod_ao = 1.0;
    if (w_swell > 0.0) {
        let gs = park_noise_vg(q2 * 0.92 + vec2<f32>(4.4, 18.2));
        detail_mul *= 1.0 + (gs.x - 0.5) * 0.26 * w_swell;
        clod_ao *= 0.84 + 0.16 * gs.x;
        let gs_w = vec2<f32>(gs.y * 0.52 - gs.z * 0.85, gs.y * 0.85 + gs.z * 0.52);
        grad += gs_w * (0.16 * w_swell);
    }
    if (w_clod > 0.0) {
        let gc = park_noise_vg(q1 * 3.1 + vec2<f32>(13.1, 7.7));
        detail_mul *= 1.0 + (gc.x - 0.5) * 0.34 * w_clod;
        clod_ao *= 0.78 + 0.22 * gc.x;
        let gc_w = vec2<f32>(gc.y * 0.80 + gc.z * 0.60, -gc.y * 0.60 + gc.z * 0.80);
        grad += gc_w * (0.24 * w_clod);
    }
    if (w_twig > 0.0) {
        let gt = park_noise_vg(p.xz * vec2<f32>(15.0, 24.0) + warp * 3.5);
        detail_mul *= 1.0 + (gt.x - 0.5) * 0.28 * w_twig;
        grad += gt.yz * (0.19 * w_twig);
    }
    // Deep damp crown shadows darken the soil naturally beneath dense stands.
    let damp_shade = 1.0 - 0.28 * smoothstep(0.25, 0.88, canopy) * (1.0 - 0.40 * macro_wood);
    (*s).albedo = mix((*s).albedo, floor_col * detail_mul * damp_shade, woodland * 0.94);
    let target_rough = mix(mix(0.84, 0.97, duff_patch), 0.76, moss_mask);
    (*s).rough = mix((*s).rough, target_rough, woodland * 0.88);
    (*s).ao *= mix(1.0, clod_ao * (0.82 + 0.18 * (1.0 - canopy)), woodland * 0.84);
    if (dot(grad, grad) > 1e-6) {
        (*s).n = park_perturb_normal((*s).n, grad, 1.0);
    }
    return woodland;
}

// Velvety open-lawn realism: subtle sward species/chlorophyll breakup, soft
// organic mowing-pass directionality, and grazing-angle sunlit blade-tip sheen.
fn park_lawn_velvet(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, px: f32, woodland: f32, strength: f32) {
    let slope = clamp(1.0 - n.y, 0.0, 1.0);
    // Keep terraced manicured lawns (e.g. Conservatory slope) velvety while
    // excluding steep unmown wooded hillsides.
    let lawn_open = (1.0 - woodland) * (1.0 - smoothstep(0.08, 0.18, slope)) * strength;
    if (lawn_open <= 0.002) { return; }

    let lw_warp = vec2<f32>(
        st_noise(p.xz * 0.085 + vec2<f32>(6.1, 2.3)),
        st_noise(p.xz * 0.085 + vec2<f32>(14.4, 9.8)),
    ) - 0.5;
    let lp = p.xz + lw_warp * 4.2;
    let sward_macro = 0.56 * st_noise(lp * 0.14 + vec2<f32>(3.4, 8.2))
                    + 0.44 * st_noise(lp * 0.46 + vec2<f32>(11.7, 1.9));
    let sward_mid = 0.60 * st_noise(p.xz * 1.75 + lw_warp * 1.4)
                  + 0.40 * st_noise(p.xz * 4.8 + vec2<f32>(9.3, 4.1));
    let sward_fade = 1.0 - smoothstep(0.24, 1.25, px);
    let lush_tint = mix(vec3<f32>(0.83, 0.95, 0.79), vec3<f32>(1.16, 1.07, 0.84), sward_macro);
    let mid_tint = mix(vec3<f32>(0.91, 0.97, 0.89), vec3<f32>(1.09, 1.04, 0.90), sward_mid);
    (*s).albedo *= mix(vec3<f32>(1.0), lush_tint * mix(vec3<f32>(1.0), mid_tint, 0.68 * sward_fade), lawn_open * 0.78);

    // Subtle organic gang-mower bands that shift gently with viewing azimuth
    // and vanish cleanly in overhead aerial views.
    let v = normalize(frame.cam_pos.xyz - p);
    let stripe_axis = vec2<f32>(0.174, 0.985);
    let stripe_coord = (dot(p.xz, stripe_axis) + lw_warp.x * 0.65) * (3.14159265 / 3.2);
    let stripe_vis = (1.0 - smoothstep(0.30, 1.25, px)) * smoothstep(0.12, 0.48, 1.0 - abs(v.y));
    let stripe_mod = 0.60 + 0.40 * st_noise(p.xz * 0.055 + vec2<f32>(2.7, 11.4));
    let v_xz_len = length(v.xz);
    let v_xz = select(stripe_axis, v.xz / v_xz_len, v_xz_len > 1e-4);
    let align = dot(v_xz, stripe_axis);
    let stripe_dir = select(-1.0, 1.0, align >= 0.0) * mix(0.45, 1.0, abs(align));
    let stripe = sin(stripe_coord) * stripe_dir * stripe_mod * stripe_vis * lawn_open;
    (*s).albedo *= vec3<f32>(1.0 + 0.082 * stripe, 1.0 + 0.092 * stripe, 1.0 + 0.048 * stripe);

    // Grazing-angle sunlit blade-tip velvet sheen & backscatter; deeper root AO at nadir.
    let nv = clamp(dot(n, v), 0.0, 1.0);
    let sun_len = length(frame.sun_dir.xyz);
    let sun_dir = select(vec3<f32>(0.0, 1.0, 0.0), frame.sun_dir.xyz / sun_len, sun_len > 1e-4);
    let sun_up = smoothstep(0.05, 0.30, sun_dir.y);
    let graze = pow(1.0 - nv, 2.15);
    let back_scatter = smoothstep(-0.35, 0.90, dot(-v, sun_dir));
    let velvet = graze * (0.46 + 0.54 * back_scatter) * sun_up * (0.72 + 0.56 * sward_mid) * lawn_open;
    let tip_glow = (*s).albedo * vec3<f32>(1.28, 1.32, 0.85) + vec3<f32>(0.012, 0.016, 0.003);
    (*s).albedo = mix((*s).albedo, tip_glow, clamp(velvet * 0.60, 0.0, 0.44));
    (*s).ao *= 1.0 - 0.12 * smoothstep(0.42, 0.92, nv) * (1.0 - 0.45 * sward_mid) * lawn_open;

    let w_sward_n = (1.0 - smoothstep(0.04, 0.48, px)) * lawn_open;
    if (w_sward_n > 0.0) {
        let gs = park_noise_vg(p.xz * 2.1 + vec2<f32>(7.2, 13.5));
        let gt = park_noise_vg(p.xz * 6.4 + vec2<f32>(19.1, 3.7));
        let w_fine = 1.0 - smoothstep(0.02, 0.16, px);
        (*s).n = park_perturb_normal((*s).n, gs.yz * 0.11 + gt.yz * (0.09 * w_fine), w_sward_n);
        (*s).rough = clamp((*s).rough + (0.5 - gs.x) * 0.08 * w_sward_n - velvet * 0.09, 0.76, 0.98);
    }
}

// Survey-classified park turf, meadow and forest litter. The mask is carried
// by ordinary inland terrain vertices only. Noise coordinates are game metres.
fn park_soil(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, cover: f32) {
    let field = 0.65 * st_noise(p.xz / 17.0) + 0.35 * st_noise(p.xz / 3.8 + 5.2);
    let forest = smoothstep(0.65, 0.93, cover);
    let meadow = smoothstep(0.27, 0.57, cover) * (1.0 - forest);
    let dry = clamp(meadow * 0.65 + (field - 0.37) * 1.25 + (1.0 - n.y) * 0.4, 0.0, 1.0);
    // Mix in linear reflectance. Keep existing mapped lawn colour at the edge.
    let lawn = (*s).albedo * vec3<f32>(0.83, 0.78, 0.64);
    let grass = mix(lawn, vec3<f32>(0.19, 0.145, 0.064), dry);
    let floor = mix(vec3<f32>(0.052, 0.038, 0.021), vec3<f32>(0.088, 0.103, 0.041), smoothstep(0.36, 0.66, field));
    let mask = smoothstep(0.0, 0.23, cover);
    (*s).albedo = mix((*s).albedo, mix(grass, floor, forest) * (0.77 + 0.46 * field), mask);
    (*s).rough = 0.94;
    let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
    let woodland = park_woodland_floor(s, p, n, px, max(forest, cover * 0.75));
    park_lawn_velvet(s, p, n, px, woodland, mask);
    let cam_dist = distance(frame.cam_pos.xyz, p);
    let near = 1.0 - smoothstep(65.0, 165.0, cam_dist);
    if (near <= 0.0) { return; }
    let use_4k = SF_PARK_PBR4K && park_pbr4k_on();
    let near4k = 1.0 - smoothstep(36.0, 74.0, cam_dist);
    let wood_w = clamp(max(forest, woodland) * mask * near4k, 0.0, 1.0);
    if (use_4k && wood_w > 0.04) {
        // Real 4K photogrammetry woodland floor & leaf litter (`brown_mud_leaves_01`) on Strawberry Hill
        // and shaded tree stands (triplanar-safe on steep wooded slopes), keeping manicured open lawns crisp.
        let p4 = park_pbr4k_triplanar(
            p, (*s).n, dx, dy,
            PARK_4K_WOODLAND_FLOOR, vec2<f32>(1.0, 1.0),
            0.012, 4.0, 14.0, 0.45, 0.88,
        );
        let shade_m = 0.62 + 0.36 * st_noise(p.xz * 0.28 + vec2<f32>(3.1, 7.4));
        let forest_alb = p4.alb * vec3<f32>(0.84, 0.88, 0.82) * shade_m * mix(1.0, p4.self_sh, 0.55);
        (*s).albedo = mix((*s).albedo, forest_alb, wood_w * 0.86);
        (*s).n = normalize(mix((*s).n, p4.n, wood_w * 0.88));
        (*s).rough = mix((*s).rough, clamp(p4.rough, 0.78, 0.98), wood_w * 0.85);
        (*s).ao = clamp((*s).ao * mix(1.0, mix(0.55, 1.0, p4.ao) * mix(1.0, p4.self_sh, 0.40), wood_w * 0.80), 0.22, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, mix(0.55, 1.0, p4.ao), wood_w * 0.80)); // (`--micro-shadow`)
// sf:end
        if (wood_w > 0.85) { return; }
    }
    if (!cc0_on(CC0_RUN_GROUND)) {
        park_turf_procedural(s, p, (*s).n, px, near * mask * select(1.0, 1.0 - wood_w * 0.85, use_4k), max(forest, woodland));
        return;
    }
    let turf = select(CC0_L_LEAFY_GRASS, CC0_L_WITHERED_GRASS, dry > 0.58);
    let layer = select(turf, CC0_L_FOREST_FLOOR, max(forest, woodland) > 0.45 && (!use_4k || near4k < 0.25));
    let tap = cc0_ground_tap(p, dx, dy, layer, 0.27, true);
    let cc0_w = near * mask * select(1.0, 1.0 - wood_w * 0.85, use_4k);
    cc0_ground_apply(s, (*s).n, tap.alb.rgb, tap.rough, tap.ao, tap.n * cc0_w, cc0_w);
}

// Open-ground colour is derived from the local relative vegetation index.
// A crown margin gradually changes the texture from turf to fallen leaves.
fn park_observed_soil(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, canopy: f32) {
    let field = 0.60 * st_noise(p.xz / 5.7) + 0.40 * st_noise(p.xz / 1.3 + 4.8);
    let litter = smoothstep(0.20, 0.87, canopy + 0.48 * (field - 0.5));
    let floor = mix(vec3<f32>(0.058, 0.042, 0.026), vec3<f32>(0.083, 0.099, 0.043),
                    smoothstep(0.33, 0.69, field));
    (*s).albedo = mix((*s).albedo, floor, 0.84 * litter) * (0.82 + 0.36 * field);
    (*s).rough = 0.94;
    let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
    let woodland = park_woodland_floor(s, p, n, px, canopy);
    park_lawn_velvet(s, p, n, px, woodland, 1.0);
    let cam_dist = distance(frame.cam_pos.xyz, p);
    let near = 1.0 - smoothstep(65.0, 165.0, cam_dist);
    if (near <= 0.0) { return; }
    let use_4k = SF_PARK_PBR4K && park_pbr4k_on();
    let near4k = 1.0 - smoothstep(36.0, 74.0, cam_dist);
    let forest_mix = max(litter, woodland * 0.95);
    let wood4k_w = clamp(forest_mix * near4k, 0.0, 1.0);
    if (use_4k && wood4k_w > 0.04) {
        let p4 = park_pbr4k_triplanar(
            p, (*s).n, dx, dy,
            PARK_4K_WOODLAND_FLOOR, vec2<f32>(1.0, 1.0),
            0.012, 4.0, 14.0, 0.45, 0.88,
        );
        let shade_m = 0.60 + 0.36 * st_noise(p.xz * 0.28 + vec2<f32>(5.4, 2.9));
        let forest_alb = p4.alb * vec3<f32>(0.84, 0.88, 0.82) * shade_m * mix(1.0, p4.self_sh, 0.55);
        (*s).albedo = mix((*s).albedo, forest_alb, wood4k_w * 0.86);
        (*s).n = normalize(mix((*s).n, p4.n, wood4k_w * 0.88));
        (*s).rough = mix((*s).rough, clamp(p4.rough, 0.78, 0.98), wood4k_w * 0.85);
        (*s).ao = clamp((*s).ao * mix(1.0, mix(0.55, 1.0, p4.ao) * mix(1.0, p4.self_sh, 0.40), wood4k_w * 0.80), 0.22, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, mix(0.55, 1.0, p4.ao), wood4k_w * 0.80)); // (`--micro-shadow`)
// sf:end
        if (wood4k_w > 0.85) { return; }
    }
    if (!cc0_on(CC0_RUN_GROUND)) {
        park_turf_procedural(s, p, (*s).n, px, near * select(1.0, 1.0 - wood4k_w * 0.85, use_4k), forest_mix);
        return;
    }
    let green = (*s).albedo.g / max((*s).albedo.r, 0.001);
    let live = smoothstep(0.84, 1.44, green);
    let ground_layer = select(CC0_L_WITHERED_GRASS, CC0_L_LEAFY_GRASS, live >= 0.5);
    // No extra scan in a closed stand. Two scans only where materials meet.
    let use_4k_here = use_4k && near4k >= 0.25;
    let first = select(ground_layer, CC0_L_FOREST_FLOOR, forest_mix > 0.96 && !use_4k_here);
    var tap = cc0_ground_tap(p, dx, dy, first, 0.27, true);
    if (!use_4k_here && forest_mix > 0.02 && forest_mix <= 0.96) {
        let other = cc0_ground_tap(p, dx, dy, CC0_L_FOREST_FLOOR, 0.27, true);
        tap.alb = mix(tap.alb, other.alb, forest_mix);
        tap.n = mix(tap.n, other.n, forest_mix);
        tap.rough = mix(tap.rough, other.rough, forest_mix);
        tap.ao = mix(tap.ao, other.ao, forest_mix);
    } else if (forest_mix <= 0.02 && live > 0.02 && live < 0.98) {
        let second = select(CC0_L_LEAFY_GRASS, CC0_L_WITHERED_GRASS, live >= 0.5);
        let other = cc0_ground_tap(p, dx, dy, second, 0.27, true);
        let blend = min(live, 1.0 - live);
        tap.alb = mix(tap.alb, other.alb, blend);
        tap.n = mix(tap.n, other.n, blend);
        tap.rough = mix(tap.rough, other.rough, blend);
        tap.ao = mix(tap.ao, other.ao, blend);
    }
    let cc0_w = near * select(1.0, 1.0 - wood4k_w * 0.85, use_4k);
    let n_strength = mix(1.0, 1.38, woodland);
    cc0_ground_apply(s, (*s).n, tap.alb.rgb, tap.rough, tap.ao, tap.n * cc0_w * n_strength, cc0_w);
}

// At aerial footprints a single pixel integrates many blades and stones.
// Use the observed ground response at that footprint. A shaded forest floor
// takes its colour from the mapped cover and terrain aspect where views from
// above cannot observe the soil. Shadows still come from the scene lighting.
fn park_aerial_soil(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, cover: f32) {
    let sdx = park_smooth_deriv(p, n, dx);
    let sdy = park_smooth_deriv(p, n, dy);
    let px = max(length(sdx), length(sdy));
    let px_iso = park_iso_footprint(p, dx, dy);
    let slope = clamp(1.0 - n.y, 0.0, 1.0);
    // Preserve local woodland duff/moss floor on eye-level hillsides and under
    // wooded tree stands until the camera pulls up to true aerial scale.
    let wood_eye = max(smoothstep(0.055, 0.16, slope), smoothstep(0.22, 0.68, cover));
    let eye_keep = 1.0 - 0.94 * wood_eye * (1.0 - smoothstep(0.11, 0.27, px_iso));
    let weight = smoothstep(0.034, 0.155, px) * eye_keep;
    if (weight <= 0.0) { return; }
    let field = park_observation(p.xz, sdx, sdy);
    let interleave = (st_noise(vec2<f32>(p.x*0.29 + p.z*0.12, p.z*0.52 - p.x*0.21)) - 0.5)
                   * (1.0 - smoothstep(0.7, 2.3, px));
    let wood = smoothstep(0.24, 0.87, cover);
    let aspect = clamp(0.5 + 0.70*n.z - 0.45*n.x + interleave*0.18, 0.0, 1.0);
    let floor = mix(vec3<f32>(0.052,0.038,0.024), vec3<f32>(0.064,0.082,0.036), aspect);
    let background = mix(mix((*s).albedo, vec3<f32>(0.115,0.147,0.075), 0.76), floor, wood);
    let live = smoothstep(-0.06, 0.88, field.r);
    let straw = vec3<f32>(0.211,0.207,0.127);
    let soil = vec3<f32>(0.159,0.107,0.060);
    let thin = mix(straw, soil, smoothstep(0.62,0.94,field.b));
    let turf = mix(thin,vec3<f32>(0.086,0.186,0.076),live);
    let density = clamp(1.0 + (field.g-0.5)*0.69 + interleave*0.06,0.60,1.43);
    // Keep eye-level tree-shaded slopes on their local soil tint until the
    // isotropic camera footprint reaches true aerial scale.
    let bg_blend = mix((*s).albedo, background, smoothstep(0.10, 0.28, px_iso));
    (*s).albedo = mix((*s).albedo, mix(bg_blend, turf*density, smoothstep(0.02,0.88,field.a)), weight);
    // Keep mid-distance grazing lawns softly velvety where aerial turf blends in.
    let aerial_velvet_w = weight * (1.0 - smoothstep(0.20, 0.40, px_iso));
    if (aerial_velvet_w > 0.002) {
        park_lawn_velvet(s, p, n, px, wood, aerial_velvet_w * 0.92);
    }
}

fn park_aerial_tread(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, finish: i32, canopy: f32) {
    let sdx = park_smooth_deriv(p, (*s).n, dx);
    let sdy = park_smooth_deriv(p, (*s).n, dy);
    let px = max(length(sdx), length(sdy));
    let weight = smoothstep(0.034, 0.15, px);
    if (weight <= 0.0) { return; }
    let field = park_observation(p.xz, sdx, sdy);
    let grains = (st_noise(p.xz*0.31)-0.5) * (1.0-smoothstep(1.2,3.0,px));
    let minerals = (finish == 2 || finish == 3 || finish == 4);
    let deposit = mix(grains*0.37 - clamp(canopy,0.0,1.0)*0.12,(field.g-0.5)*0.78,field.a);
    (*s).albedo *= 1.0 + weight * select(0.22,1.0,minerals) * deposit;
}

// The distance is measured on the trail mesh; 1 is 48 cm inland.
// Bare grit breaks up a mown edge. Organic deposits gather at wooded edges.
// Footprint filtering removes leaf shapes smaller than the pixel.
fn park_verge(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, distance: f32, canopy: f32) {
    let patches = st_noise(p.xz*2.1) * 0.67 + st_noise(p.xz*8.7)*0.33;
    let reach = (0.14 + 0.82*canopy) * smoothstep(0.20,0.78,patches);
    let deposit = 1.0 - smoothstep(0.0,max(reach,0.012),distance);
    let humus = mix(vec3<f32>(0.105,0.085,0.055),vec3<f32>(0.045,0.034,0.021),canopy);
    (*s).albedo = mix((*s).albedo,humus * (0.75+0.5*patches), deposit * (0.25+0.47*canopy));
    (*s).rough = mix((*s).rough,0.95,deposit*0.8);
    let footprint=max(length(dx.xz),length(dy.xz));
    if (canopy < 0.13 || distance > reach + 0.12 || footprint > 0.045) { return; }
    let grid=p.xz/0.092;
    let cell=floor(grid);
    let seed=st_hash(cell);
    let probability=canopy*(0.22+0.66*patches)*(1.0-smoothstep(0.0,reach+0.12,distance));
    if (seed > probability) {return;}
    let angle=6.2831853*st_hash(cell+vec2<f32>(1.3,9.7));
    let axis=vec2<f32>(cos(angle),sin(angle));
    let centre=vec2<f32>(st_hash(cell+7.1),st_hash(cell+23.4))*0.44+0.28;
    let delta=fract(grid)-centre;
    let leaf=vec2<f32>(dot(delta,axis),dot(delta,vec2<f32>(-axis.y,axis.x)));
    let length=0.16+0.17*st_hash(cell+41.0);
    let width=0.025+0.08*st_hash(cell+59.1);
    let along=leaf.x/length;
    let edge=max(abs(along)-1.0,abs(leaf.y)/width + along*along - 1.0);
    let aa=clamp(footprint/(0.092*width),0.06,1.0);
    let cover=(1.0-smoothstep(-aa,aa,edge))*(1.0-smoothstep(0.015,0.045,footprint));
    let leaf_tone=mix(vec3<f32>(0.085,0.047,0.019),vec3<f32>(0.27,0.165,0.069),st_hash(cell-3.4));
    (*s).albedo=mix((*s).albedo,leaf_tone,cover);
}

// All six restored footways and track segments are tagged asphalt in sf-city.
const PARK_CYCLE_ASPHALT: i32 = 6;
fn park_path(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, finish: i32) {
    let age = st_noise(p.xz / 6.3 + 31.0);
    (*s).albedo = mix(vec3<f32>(0.061, 0.058, 0.053), vec3<f32>(0.111, 0.104, 0.091), age);
    if (finish == PARK_CYCLE_ASPHALT) {
        // Sun-weathered neutral asphalt on the open Polo Fields cycling oval.
        (*s).albedo = vec3<f32>(0.172, 0.170, 0.165) * mix(0.92, 1.08, age);
    }
    (*s).rough = 0.86;
    let near = 1.0 - smoothstep(65.0, 140.0, distance(frame.cam_pos.xyz, p));
    if (near <= 0.0) { return; }
    if (cc0_on(CC0_RUN_GROUND)) {
        let tap = cc0_ground_tap(p, dx, dy, CC0_L_WORN_ASPHALT, 0.11, true);
        cc0_ground_apply(s, n, tap.alb.rgb, tap.rough, tap.ao, tap.n * near, near);
    } else {
        let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
        park_asphalt_procedural(s, p, n, px, near);
    }
}

const PARK_FINISH_LAYERS = array<i32, 6>(
    CC0_L_WORN_ASPHALT, CC0_L_CONCRETE_FLOOR_WORN_001, CC0_L_PARK_DIRT,
    CC0_L_GRAVEL_FLOOR_03, CC0_L_FOREST_FLOOR, CC0_L_PATTERNED_CONCRETE_PAVERS
);
// Shipped OSM finishes on the restored trail network. Vertex reflectance also
// identifies the surface when the optional scans have not been installed.
fn park_trail(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, finish: i32) {
    if (finish == 0 || finish == PARK_CYCLE_ASPHALT) { park_path(s, p, n, dx, dy, finish); return; }
    let near = 1.0 - smoothstep(65.0, 140.0, distance(frame.cam_pos.xyz, p));
    (*s).rough = 0.89;
    if (near <= 0.0) { return; }
    if (SF_PARK_PBR4K && park_pbr4k_on() && (finish == 1 || finish == 4 || finish == 5)) {
        let lay4 = select(select(PARK_4K_BRIDGE_COBBLE, PARK_4K_WOODLAND_FLOOR, finish == 4), PARK_4K_AGED_CONCRETE, finish == 1);
        let d4 = select(select(0.016, 0.012, finish == 4), 0.008, finish == 1);
        let p4 = park_pbr4k_triplanar(
            p, n, dx, dy,
            lay4, vec2<f32>(1.0, 1.0),
            d4, 4.5, 16.0, 0.52, 0.90,
        );
        let macro_t = 0.88 + 0.22 * st_noise(p.xz * 0.34 + vec2<f32>(2.7, 8.1));
        var t_alb = p4.alb * macro_t;
        if (finish == 1) {
            let rel_c = clamp(p4.alb / vec3<f32>(0.267, 0.238, 0.161), vec3<f32>(0.45), vec3<f32>(1.50));
            t_alb = (*s).albedo * rel_c * macro_t;
        } else if (finish == 4) {
            t_alb = p4.alb * vec3<f32>(0.82, 0.86, 0.80) * macro_t;
        }
        (*s).albedo = mix((*s).albedo, t_alb * mix(1.0, p4.self_sh, 0.60), near * 0.92);
        (*s).n = normalize(mix(n, p4.n, near * 0.90));
        (*s).rough = mix((*s).rough, clamp(p4.rough, 0.58, 0.98), near * 0.88);
        (*s).ao = clamp((*s).ao * mix(1.0, mix(0.48, 1.0, p4.ao) * mix(1.0, p4.self_sh, 0.45), near * 0.85), 0.20, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, mix(0.48, 1.0, p4.ao), near * 0.85)); // (`--micro-shadow`)
// sf:end
        return;
    }
    if (!cc0_on(CC0_RUN_GROUND)) {
        let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
        if (finish == 1 || finish == 5) {
            park_asphalt_procedural(s, p, n, px, near * 0.85);
        } else {
            park_dirt_procedural(s, p, n, px, near);
        }
        return;
    }
    let tap = cc0_ground_tap(p, dx, dy, PARK_FINISH_LAYERS[clamp(finish, 0, 5)], 0.17, true);
    cc0_ground_apply(s, n, tap.alb.rgb, tap.rough, tap.ao, tap.n * near, near);
}

// Delicate lacy wake/splash crest foam for inland lakes (`park_lake` and `park_littoral`):
// replaces coarse milky white clouds with tight, footprint-filtered frothy filaments strictly
// along steep turbulent wave crests, returning `vec2(lacy_foam, wake_steepness)`.
fn park_lq_foam_lacy(
    p: vec2<f32>,
    along: vec2<f32>,
    t: f32,
    grad: vec2<f32>,
    st: vec4<f32>,
    ph: vec4<f32>,
    lq_w: f32,
    px: f32,
) -> vec2<f32> {
    let steep = length(grad) * lq_w;
    let turb_src = max(st.w * 0.45, ph.b * 0.60);
    let crest_e = clamp(
        smoothstep(0.055, 0.34, steep) * 0.78 + smoothstep(0.22, 0.82, turb_src) * 0.62,
        0.0,
        1.0,
    ) * lq_w;
    if (crest_e <= 0.02) {
        return vec2<f32>(0.0, steep);
    }
    let f_vis = 1.0 - smoothstep(0.015, 0.16, px);
    let p_drift = p - along * (t * 0.18);
    let n_foam = 0.56 * st_noise(p_drift * 5.8 + vec2<f32>(3.1, 8.7))
               + 0.44 * mix(0.5, st_noise(p_drift * 16.5 + vec2<f32>(11.4, 2.9)), f_vis);
    let lacy = smoothstep(0.46, 0.84, n_foam + 0.30 * crest_e - 0.16) * smoothstep(0.10, 0.58, crest_e);
    return vec2<f32>(lacy, steep);
}

// Multi-directional finite-crest wind wave bands for basic inland lakes (`--no-park-lake-optics`).
// Uses isotropic warped wavelets (`park_wave_band`) so sun glint stays smooth without parallel
// corduroy stripes, and couples crisp `LiquidGpu` wave slopes + lacy wake crests.
fn park_lake(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) {
    let wind = skyu.wind.xy;
    let along = select(vec2<f32>(0.8, 0.6), wind / max(length(wind), 0.001), length(wind) > 0.01);
    let side = vec2<f32>(-along.y, along.x);
    let t = skyu.wet.w;
    let px = max(length(dx.xz), length(dy.xz));
    let wind_field = 0.48 + 0.78 * st_noise(p.xz * 0.095 - along * t * 0.042 + vec2<f32>(4.3, 1.9));
    let strength = wind_field * clamp(0.42 + 0.18 * length(wind), 0.42, 1.55);
    // Four widely angled finite-crest wave bands prevent parallel corduroy sun-glint bars.
    let h = 0.088 * park_wave_band(p.xz, along, 1.10, t, px, vec2<f32>(2.8, 41.4))
          + 0.064 * park_wave_band(p.xz, 0.7547 * along + 0.6561 * side, 0.46, t, px, vec2<f32>(12.6, 3.5))
          + 0.044 * park_wave_band(p.xz, 0.6018 * along - 0.7986 * side, 0.21, t, px, vec2<f32>(23.9, 5.6))
          + 0.026 * park_wave_band(p.xz, -0.3256 * along + 0.9455 * side, 0.095, t, px, vec2<f32>(31.4, 17.2));
    var v = h * strength;
    var lake_albedo = vec3<f32>(0.011, 0.031, 0.024);
    var lake_rough = sqrt(
        0.010 + strength * strength * (
            0.0022 * smoothstep(0.020, 0.060, px)
            + 0.0045 * smoothstep(0.058, 0.175, px)
            + 0.0085 * smoothstep(0.165, 0.480, px)
        ),
    );
    // (`--liquid-physics`) Couple real 2D propagating ripples, rain rings, and wading/boat wakes
    // from the shared liquid solver into park lakes and ponds without milky white cloud smears.
    if (lq_active()) {
        let lq_w = lq_window_w(p.xz);
        if (lq_w > 0.01) {
            let grad = lq_grad_h(p.xz);
            let st = lq_state(p.xz);
            let ph = lq_phase(p.xz);
            let lq_slope = clamp(grad * (1.40 * lq_w), vec2<f32>(-0.26), vec2<f32>(0.26));
            v = v + lq_slope;
            let fm = park_lq_foam_lacy(p.xz, along, t, grad, st, ph, lq_w, px);
            let lacy = fm.x;
            let steep = fm.y;
            if (lacy > 0.005 || steep > 0.01) {
                let cosine = max(0.02, normalize(frame.cam_pos.xyz - p).y);
                let fres_keep = 1.0 - 0.58 * pow(1.0 - cosine, 4.0);
                lake_albedo = mix(lake_albedo, vec3<f32>(0.24, 0.31, 0.30), lacy * fres_keep * 0.32);
                lake_rough = clamp(mix(lake_rough, 0.22, lacy * 0.40) + min(steep * 0.045, 0.04), 0.03, 0.42);
            }
        }
    }
    (*s).n = normalize(vec3<f32>(-v.x, 1.0, -v.y));
    (*s).albedo = lake_albedo;
    (*s).rough = lake_rough;
    (*s).metal = 0.0;
    (*s).env = ENV_PARK_LAKE;
}

// Staggered, rough-dressed weathered Franciscan stone ashlar in the rustic stone bridge.
// Returns vec4(height_m, stone_mask, block_value_hash, block_hue_hash).
fn park_blocks(uv: vec2<f32>) -> vec4<f32> {
    let warped = uv + (vec2<f32>(st_noise(uv * 3.8 + vec2<f32>(1.3, 4.7)), st_noise(uv.yx * 3.4 + vec2<f32>(7.1, 2.2))) - 0.5) * 0.14;
    let row = floor(warped.y * 2.55);
    let q = vec2<f32>(warped.x * 1.48 + st_hash(vec2<f32>(row, 5.0)) * 2.7, warped.y * 2.55);
    let cell = floor(q);
    let f = fract(q);
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    let stone = smoothstep(0.032, 0.135, edge);
    let chisel = st_noise(uv * 13.8 + vec2<f32>(2.4, 8.1));
    let pore = st_noise(uv * 34.0 + vec2<f32>(9.1, 4.3));
    let bh = st_hash(cell + vec2<f32>(11.3, 3.7));
    let bw = st_hash(cell + vec2<f32>(27.1, 19.4));
    let bevel = smoothstep(0.03, 0.24, edge);
    let height = stone * (0.022 * bevel + 0.014 * chisel + 0.005 * pore) - (1.0 - stone) * 0.012;
    return vec4<f32>(height, stone, bh, bw);
}

// Normalized [0, 1] relief heightfield for `park_blocks` POM & self-shadowing on the Rustic Stone Bridge.
fn park_blocks_pom_h(uv: vec2<f32>) -> f32 {
    return clamp((park_blocks(uv).x + 0.012) / 0.053, 0.0, 1.0);
}

fn park_masonry(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    // True 4K photogrammetry unhewn fieldstone (`rock_wall_15`) with seamless 3D triplanar POM,
    // sun self-shadowing, real-crevice moss & lake waterline darkening — ZERO synthetic `park_blocks` grid.
    if (SF_PARK_PBR4K && park_pbr4k_on()) {
        let p4 = park_pbr4k_triplanar(
            world, n, dpx, dpy,
            PARK_4K_BRIDGE_RUSTIC, vec2<f32>(1.0, 1.0),
            0.026, 5.5, 18.0, 0.64, 0.94,
        );
        let wp = p4.world_p;
        let v_lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let v_shade = clamp(v_lum / 0.24, 0.68, 1.28);
        let macro_p = st_noise(wp.xz * 0.36 + vec2<f32>(wp.y * 0.45, 3.1));
        let moss_n = 0.58 * st_noise(wp.xz * 1.45 + vec2<f32>(wp.y * 1.1, 7.3))
                   + 0.42 * st_noise(wp.xz * 5.4 + vec2<f32>(2.1, 13.4));
        let crevice = 1.0 - smoothstep(0.10, 0.44, p4.h);

        var alb = p4.alb * vec3<f32>(1.04, 0.98, 0.93) * v_shade * (0.88 + 0.22 * macro_p);
        var rough = clamp(p4.rough + (0.5 - macro_p) * 0.06, 0.54, 0.98);
        var ao = (*s).ao * mix(0.46, 1.0, p4.ao);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.46, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

        let moss_col = mix(vec3<f32>(0.028, 0.064, 0.019), vec3<f32>(0.062, 0.112, 0.028), macro_p);
        let crevice_moss = smoothstep(0.42, 0.76, moss_n + 0.30 * crevice + select(0.0, 0.16, n.y > 0.65)) * (0.28 + 0.56 * crevice);
        alb = mix(alb, moss_col, crevice_moss * 0.60);

        if (SF_PARK_MARGINS) {
            let margin = park_margin_sample(wp.xz);
            if (margin.y < 8.5) {
                let h_water = wp.y - margin.z;
                let wet_band = 1.0 - smoothstep(-0.08, 0.48 + 0.24 * moss_n, h_water);
                let water_moss = (1.0 - smoothstep(0.05, 1.35 + 0.45 * moss_n, h_water)) * smoothstep(0.32, 0.74, moss_n + 0.25 * crevice);
                alb = alb * mix(1.0, 0.50, wet_band);
                alb = mix(alb, moss_col * 0.85, water_moss * 0.66);
                rough = clamp(mix(rough, 0.26, wet_band * 0.78), 0.24, 0.98);
                ao = ao * (1.0 - 0.24 * wet_band);
            }
        }

        (*s).albedo = alb * mix(1.0, p4.self_sh, 0.66);
        (*s).n = p4.n;
        (*s).rough = rough;
        (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.50), 0.18, 1.0);
        (*s).metal = 0.0;
        return;
    }
    if (SF_PARK_PBR4K) {
        (*s).rough = 0.86;
        (*s).metal = 0.0;
        return;
    }

    let fr = fa_frame(n);
    let p0 = vec2<f32>(dot(world, fr.t), dot(world, fr.b));
    let dx = vec2<f32>(dot(dpx, fr.t), dot(dpx, fr.b));
    let dy = vec2<f32>(dot(dpy, fr.t), dot(dpy, fr.b));
    let fp = max(length(dx), length(dy));
    let amount = 1.0 - smoothstep(0.055, 0.30, fp);
    let keep_fine = 1.0 - smoothstep(0.012, 0.095, fp);
    let keep_4k = 1.0 - smoothstep(0.0014, 0.014, fp);

    // Distance-, footprint-, and grazing-angle-gated adaptive 6/10-step POM on rough-dressed Franciscan stone ashlar.
    let v_vec = frame.cam_pos.xyz - world;
    let cam_dist = length(v_vec);
    let v_dir = v_vec / max(cam_dist, 1e-4);
    let nv = max(dot(v_dir, n), 0.0);
    let pom_w = (1.0 - smoothstep(5.0, 16.0, cam_dist))
        * (1.0 - smoothstep(0.010, 0.044, fp))
        * smoothstep(0.14, 0.44, nv);
    let depth_m = 0.022 * pom_w;
    var p = p0;
    var hit_h = 0.85;
    if (pom_w > 0.01) {
        let n_steps = select(6, 10, fp < 0.0045);
        let inv_st = 1.0 / f32(n_steps);
        let duv_max = -vec2<f32>(dot(v_dir, fr.t), dot(v_dir, fr.b)) * (depth_m / max(nv, 0.36));
        let step_uv = duv_max * inv_st;
        var cur_l = 1.0;
        var cur_uv = p0;
        var cur_h = park_blocks_pom_h(cur_uv);
        var prev_l = 1.0;
        var prev_h = cur_h;
        var prev_uv = cur_uv;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_l = cur_l;
            prev_h = cur_h;
            prev_uv = cur_uv;
            cur_l = cur_l - inv_st;
            cur_uv = cur_uv + step_uv;
            cur_h = park_blocks_pom_h(cur_uv);
        }
        let after_d = cur_h - cur_l;
        let before_d = prev_l - prev_h;
        let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
        p = mix(prev_uv, cur_uv, t_ref);
        hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
    } else {
        hit_h = park_blocks_pom_h(p);
    }
    let d_off = p - p0;
    let world_p = world + fr.t * d_off.x + fr.b * d_off.y;

    let blk = park_blocks(p);
    let stone = blk.y;
    let mortar = (1.0 - stone) * amount;
    let grain = st_noise(p * 16.5 + vec2<f32>(4.2, 11.8)) * keep_fine;
    let quartz_4k = (st_noise(p * 94.0 + vec2<f32>(8.7, 3.3)) - 0.5) * 2.0 * keep_4k;
    let macro_patina = st_noise(world_p.xz * 0.48 + vec2<f32>(world_p.y * 0.65, 3.1));

    // 2-tap directional sun self-shadowing across deep mortar joints & rough-dressed stone bevels.
    var self_sh = 1.0;
    let l_dir = look.key_dir.xyz;
    let nl_g = dot(l_dir, n);
    if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.94) {
        let l_duv = vec2<f32>(dot(l_dir, fr.t), dot(l_dir, fr.b)) * (depth_m / max(nl_g, 0.30));
        let climb = 1.0 - hit_h;
        let s1 = park_blocks_pom_h(p + l_duv * (climb * 0.42)) - (hit_h + climb * 0.42);
        let s2 = park_blocks_pom_h(p + l_duv * (climb * 0.86)) - (hit_h + climb * 0.86);
        let occ = clamp(max(s1 * 2.8, s2 * 2.1), 0.0, 1.0) * pom_w * smoothstep(0.06, 0.24, nl_g);
        self_sh = 1.0 - occ * 0.64;
    }

    // Dressed Franciscan greywacke/sandstone mineral diversity + 4K sub-cm quartz/mica sparkle.
    let warm_stone = vec3<f32>(1.10, 1.02, 0.90);
    let cool_stone = vec3<f32>(0.88, 0.92, 0.95);
    let olive_stone = vec3<f32>(0.94, 0.98, 0.85);
    var blk_tint = mix(cool_stone, warm_stone, blk.w);
    blk_tint = mix(blk_tint, olive_stone, smoothstep(0.55, 0.95, blk.z) * 0.45);
    let blk_val = 0.78 + 0.36 * blk.z + 0.14 * (grain - 0.5) + 0.12 * (macro_patina - 0.5) + 0.065 * quartz_4k;

    // Bridge deck tread vs vertical walls & parapet cap stones.
    let is_top = n.y > 0.74;
    let mortar_col = vec3<f32>(0.052, 0.049, 0.042) * (0.82 + 0.32 * grain + 0.14 * quartz_4k);
    var alb = (*s).albedo * mix(vec3<f32>(1.0), blk_tint * blk_val, amount * select(1.0, 0.72, is_top));
    alb = mix(alb, mortar_col, mortar * select(0.86, 0.58, is_top)) * mix(1.0, self_sh, 0.66);
    var rough = clamp(0.84 + 0.08 * (0.5 - blk.z) + 0.11 * mortar + 0.05 * (grain - 0.5) + 0.05 * quartz_4k, 0.58, 0.98);
    var ao = (*s).ao * (1.0 - 0.48 * mortar) * mix(1.0, self_sh, 0.52);

    // Coastal moss & damp waterline darkening near Blue Heron Lake and in damp mortar crevices.
    let moss_n = 0.58 * st_noise(world_p.xz * 1.45 + vec2<f32>(world_p.y * 1.1, 7.3))
               + 0.42 * st_noise(p * 6.8 + vec2<f32>(2.1, 13.4));
    let crevice_moss = smoothstep(0.44, 0.76, moss_n + 0.24 * mortar + select(0.0, 0.14, is_top)) * (0.30 + 0.54 * mortar);
    let moss_col = mix(vec3<f32>(0.028, 0.064, 0.019), vec3<f32>(0.062, 0.112, 0.028), grain);
    alb = mix(alb, moss_col, crevice_moss * 0.58 * amount);

    if (SF_PARK_MARGINS) {
        let margin = park_margin_sample(world_p.xz);
        if (margin.y < 8.5) {
            let h_water = world_p.y - margin.z;
            let wet_band = 1.0 - smoothstep(-0.08, 0.48 + 0.25 * moss_n, h_water);
            let water_moss = (1.0 - smoothstep(0.05, 1.35 + 0.45 * moss_n, h_water)) * smoothstep(0.32, 0.74, moss_n);
            alb = alb * mix(1.0, 0.52, wet_band);
            alb = mix(alb, moss_col * 0.85, water_moss * 0.68);
            rough = clamp(mix(rough, 0.32, wet_band * 0.74), 0.28, 0.98);
            ao = ao * (1.0 - 0.25 * wet_band);
        }
    }

    var bn = n;
    if (amount > 0.01) {
        let eps = clamp(fp * 0.65, 0.00060, 0.026);
        let h_c = blk.x * amount + 0.00075 * quartz_4k;
        let qu = (st_noise((p + vec2<f32>(eps, 0.0)) * 94.0 + vec2<f32>(8.7, 3.3)) - 0.5) * 2.0 * keep_4k;
        let qv = (st_noise((p + vec2<f32>(0.0, eps)) * 94.0 + vec2<f32>(8.7, 3.3)) - 0.5) * 2.0 * keep_4k;
        let h_u = park_blocks(p + vec2<f32>(eps, 0.0)).x * amount + 0.00075 * qu;
        let h_v = park_blocks(p + vec2<f32>(0.0, eps)).x * amount + 0.00075 * qv;
        let du_h = clamp((h_u - h_c) / eps, -1.25, 1.25);
        let dv_h = clamp((h_v - h_c) / eps, -1.25, 1.25);
        bn = normalize(n - fr.t * du_h - fr.b * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(p, dx, dy, CC0_L_GRANITE_WALL, vec2<f32>(1.2, 1.2), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.42 * amount);
        rough = clamp(rough * mix(1.0, tap.rough, 0.34 * amount), 0.28, 0.98);
        ao = clamp(ao * mix(1.0, tap.ao, 0.36 * amount), 0.18, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, tap.ao, 0.36 * amount)); // (`--micro-shadow`)
// sf:end
        bn = lm_blend_cc0_normal(bn, fr.t, fr.b, tap.n, 0.48 * amount);
    }

    (*s).albedo = alb;
    (*s).n = bn;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.18, 1.0);
    (*s).metal = 0.0;
}

// Weathered Franciscan shoreline boulders around park lakes (`lake-stone`):
// CC0 rock scan + full procedural multi-octave fracture/grain fallback, plus
// glossy wet lake waterline darkening and mossy crowns.
fn park_lake_stone(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    // True 4K photogrammetry mossy boulder rock (`mossy_rock`) with seamless 3D triplanar POM,
    // sun self-shadowing, natural coastal lichen/moss crowns, and glossy wet lake waterline rim.
    if (SF_PARK_PBR4K && park_pbr4k_on()) {
        let p4 = park_pbr4k_triplanar(
            world, n, dpx, dpy,
            PARK_4K_MOSSY_ROCK, vec2<f32>(1.0, 1.0),
            0.026, 5.0, 18.0, 0.62, 0.96,
        );
        let wp = p4.world_p;
        let macro_r = lm_noise(wp * 0.65 + vec3<f32>(2.4, 7.1, 5.3)) * 0.5 + 0.5;
        let lichen = smoothstep(0.48, 0.84, lm_noise(wp * 4.2 + vec3<f32>(3.1, 9.4, 1.8))) * smoothstep(0.28, 0.78, p4.n.y);
        let crevice = 1.0 - smoothstep(0.12, 0.46, p4.h);

        var alb = p4.alb * (0.84 + 0.30 * macro_r);
        alb = mix(alb, vec3<f32>(0.13, 0.145, 0.082), lichen * 0.22);
        var rough = clamp(p4.rough + (0.5 - macro_r) * 0.06, 0.52, 0.98);
        var ao = (*s).ao * mix(0.45, 1.0, p4.ao);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.45, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

        if (SF_PARK_MARGINS) {
            let margin = park_margin_sample(wp.xz);
            if (margin.y < 8.5) {
                let h_water = wp.y - margin.z;
                let wet = 1.0 - smoothstep(-0.04, 0.30 + 0.14 * macro_r, h_water);
                let moss = (1.0 - smoothstep(0.08, 0.78, h_water)) * smoothstep(0.14, 0.68, p4.n.y + 0.35 * (macro_r - 0.5) + 0.25 * crevice);
                alb = alb * mix(1.0, 0.45, wet);
                alb = mix(alb, vec3<f32>(0.024, 0.058, 0.017), moss * 0.58);
                rough = clamp(mix(rough, 0.22, wet * 0.86), 0.18, 0.98);
                ao = ao * (1.0 - 0.22 * wet);
            }
        }

        (*s).albedo = alb * mix(1.0, p4.self_sh, 0.64);
        (*s).n = p4.n;
        (*s).rough = rough;
        (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.48), 0.20, 1.0);
        (*s).metal = 0.0;
        return;
    }
    if (SF_PARK_PBR4K) {
        (*s).rough = 0.86;
        (*s).metal = 0.0;
        return;
    }

    let frame = fa_frame(n);
    let p = vec2<f32>(dot(world, frame.t), dot(world, frame.b));
    let dx = vec2<f32>(dot(dpx, frame.t), dot(dpx, frame.b));
    let dy = vec2<f32>(dot(dpy, frame.t), dot(dpy, frame.b));
    let fp = max(length(dx), length(dy));
    let keep_med = 1.0 - smoothstep(0.025, 0.22, fp);
    let keep_fine = 1.0 - smoothstep(0.006, 0.065, fp);

    let r_macro = lm_noise(world * 3.6 + vec3<f32>(2.4, 7.1, 5.3));
    let r_mid = lm_noise(world * 12.5 + vec3<f32>(8.2, 1.9, 4.6)) * keep_med;
    let r_fine = lm_noise(world * 34.0 + vec3<f32>(14.7, 5.2, 9.1)) * keep_fine;
    let lichen = smoothstep(0.45, 0.82, lm_noise(world * 6.4 + vec3<f32>(3.1, 9.4, 1.8))) * smoothstep(0.25, 0.75, n.y);

    var alb = (*s).albedo * (0.86 + 0.24 * r_macro + 0.14 * r_mid + 0.08 * r_fine);
    alb = mix(alb, vec3<f32>(0.14, 0.15, 0.09), lichen * 0.26);
    var rough = clamp(0.86 + 0.08 * r_mid + 0.05 * r_fine, 0.65, 0.98);
    var ao = (*s).ao * (0.88 + 0.12 * (r_mid * 0.5 + 0.5));
    var bn = n;

    if (keep_med > 0.01) {
        let h0 = (0.016 * r_macro + 0.007 * r_mid + 0.0025 * r_fine) * keep_med;
        let hx = (0.016 * lm_noise((world + dpx) * 3.6 + vec3<f32>(2.4, 7.1, 5.3))
            + 0.007 * lm_noise((world + dpx) * 12.5 + vec3<f32>(8.2, 1.9, 4.6)) * keep_med) * keep_med;
        let hy = (0.016 * lm_noise((world + dpy) * 3.6 + vec3<f32>(2.4, 7.1, 5.3))
            + 0.007 * lm_noise((world + dpy) * 12.5 + vec3<f32>(8.2, 1.9, 4.6)) * keep_med) * keep_med;
        bn = lm_bump(n, dpx, dpy, h0, hx, hy);
    }
    if (cc0_on(CC0_RUN_GROUND)) {
        let mineral = gg3_rock_tap(world, n, dpx, dpy);
        alb = alb * clamp(mineral.alb.rgb, vec3<f32>(0.42), vec3<f32>(2.0));
        rough = clamp(rough * mix(1.0, clamp(mineral.rough, 0.6, 1.3), 0.55), 0.55, 0.98);
        ao = clamp(ao * mix(1.0, clamp(mineral.ao, 0.45, 1.0), 0.55), 0.22, 1.0);
        bn = lm_blend_cc0_normal(bn, frame.t, frame.b, mineral.n, 0.52 * keep_med);
    }

    if (SF_PARK_MARGINS) {
        let margin = park_margin_sample(world.xz);
        if (margin.y < 8.5) {
            let h_water = world.y - margin.z;
            let wet = 1.0 - smoothstep(-0.04, 0.28 + 0.12 * (r_macro * 0.5 + 0.5), h_water);
            let moss = (1.0 - smoothstep(0.08, 0.72, h_water)) * smoothstep(0.15, 0.68, n.y + 0.35 * r_macro);
            alb = alb * mix(1.0, 0.46, wet);
            alb = mix(alb, vec3<f32>(0.022, 0.056, 0.016), moss * 0.62);
            rough = clamp(mix(rough, 0.24, wet * 0.85), 0.20, 0.98);
        }
    }

    (*s).albedo = alb;
    (*s).n = bn;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.22, 1.0);
    (*s).metal = 0.0;
}

// Gradient of a bicubic value-noise height band. The analytic slope stays
// continuous as a wave packet crosses a lattice boundary.
fn park_wave_gradient(q: vec2<f32>) -> vec2<f32> {
    let cell = floor(q);
    let f = fract(q);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = st_hash(cell);
    let b = st_hash(cell + vec2<f32>(1.0, 0.0));
    let c = st_hash(cell + vec2<f32>(0.0, 1.0));
    let d = st_hash(cell + vec2<f32>(1.0, 1.0));
    return du * vec2<f32>(mix(b - a, d - c, u.y), mix(c - a, d - b, u.x));
}

// Gravity-capillary dispersion in fresh water, omega² = gk + (sigma/rho)k³.
// Each band has its own orientation, wavelength and group of finite crests.
fn park_wave_band(p: vec2<f32>, dir: vec2<f32>, wavelength: f32, t: f32, px: f32, offset: vec2<f32>) -> vec2<f32> {
    let across = vec2<f32>(-dir.y, dir.x);
    let k = 6.2831853 / wavelength;
    let phase_speed = sqrt(9.80665 / k + 0.0000728 * k);
    let q = vec2<f32>(dot(p, dir) - phase_speed * t, dot(p, across) * 0.53) / wavelength + offset;
    let slope = park_wave_gradient(q);
    let visible = 1.0 - smoothstep(0.20, 0.55, px / wavelength);
    return (dir * slope.x + across * (0.53 * slope.y)) * visible;
}

// Sparse, organically warped submerged river cobbles and gravel (returns
// linear albedo in rgb and soft antialiased stone coverage in a).
fn park_bed_stones(p: vec2<f32>, px: f32, spacing: f32, occupancy: f32, seed: f32) -> vec4<f32> {
    let detail = 1.0 - smoothstep(spacing * 0.22, spacing * 0.95, px);
    if (detail <= 0.0) { return vec4<f32>(0.0); }
    let warp = vec2<f32>(
        st_noise(p / (spacing * 1.7) + vec2<f32>(seed, 3.1)),
        st_noise(p / (spacing * 1.7) + vec2<f32>(7.4, seed + 5.2)),
    ) - 0.5;
    let grid = (p + warp * (spacing * 0.24)) / spacing;
    let cell = floor(grid);
    if (st_hash(cell + vec2<f32>(seed, seed * 1.37)) > occupancy) {
        return vec4<f32>(0.0);
    }
    let centre = vec2<f32>(st_hash(cell + vec2<f32>(seed + 1.9, 13.7)),
                           st_hash(cell + vec2<f32>(29.3, seed + 4.1))) * 0.44 + 0.28;
    let q = fract(grid) - centre;
    let spin = 6.2831853 * st_hash(cell + vec2<f32>(5.3, seed + 9.2));
    let cs = vec2<f32>(cos(spin), sin(spin));
    let local = vec2<f32>(dot(q, cs), dot(q, vec2<f32>(-cs.y, cs.x)));
    let aspect = mix(1.05, 1.55, st_hash(cell + vec2<f32>(19.1, seed)));
    let radius = mix(0.14, 0.30, st_hash(cell + vec2<f32>(7.1, seed + 2.3)));
    let d = length(local * vec2<f32>(1.0, aspect)) / radius;
    let aa = clamp(px / (spacing * radius) + 0.14, 0.14, 0.65);
    let mask = (1.0 - smoothstep(1.0 - aa, 1.0 + aa, d)) * detail;
    if (mask <= 0.001) { return vec4<f32>(0.0); }
    let hue = st_hash(cell + vec2<f32>(seed + 14.7, 2.9));
    let shade = 0.72 + 0.52 * st_hash(cell + vec2<f32>(3.3, seed + 21.4));
    let rock_a = vec3<f32>(0.036, 0.034, 0.028);
    let rock_b = vec3<f32>(0.084, 0.070, 0.048);
    let rock_c = vec3<f32>(0.045, 0.052, 0.030);
    let col = mix(mix(rock_a, rock_b, smoothstep(0.15, 0.85, hue)), rock_c, smoothstep(0.65, 1.0, hue)) * shade;
    let dome = clamp(1.0 - 0.35 * d * d + 0.14 * (-local.y / radius), 0.55, 1.15);
    return vec4<f32>(col * dome, mask);
}

// sf:PALACE_LAGOON+
// At low eye heights a pixel spans much more water along the sight line
// than across it. The wave packet's cross-wind frequency is only 0.53 of
// its forward frequency, so filter along the actual direction of each band.
fn lagoon_wave_px(dir: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, px: f32) -> f32 {
    let projected = max(abs(dot(dir, dx)), abs(dot(dir, dy)));
    return max(px * 0.53, projected);
}
// sf:end
// sf:WATER_PROFILES+
// The surveyed bank provides an inferred bed, not a water-quality reading.
// Use a sheltered organic pond to exposed clear lake continuum as a prior.
// Disturbing shallow sediment increases mineral backscatter locally. Weight
// the coefficients first so the optical solve runs only once per fragment.
fn wp_inland_albedo(openness: f32, sediment: f32, depth: f32, ray_length: f32, bottom: vec3f) -> vec3f {
// sf:WATER_WAVES+
    // Basin size is a proxy for wind exposure, not proof of clear water.
    // Keep some dissolved colour and suspended matter even at full fetch.
    // This is an inferred mix in the absence of local samples.
    let lake = 0.57 * smoothstep(0.08, 0.85, openness);
// sf:WATER_PROFILES&!WATER_WAVES+
    let lake = smoothstep(0.08, 0.85, openness);
// sf:WATER_PROFILES+
    let silt = clamp(sediment, 0.0, 1.0);
    let profile = wp_resolve(
        mix(mix(WP_POND.a, WP_LAKE.a, lake), WP_SILT.a, silt),
        mix(mix(WP_POND.b, WP_LAKE.b, lake), WP_SILT.b, silt),
        mix(mix(WP_POND.bb, WP_LAKE.bb, lake), WP_SILT.bb, silt),
    );
    // Diffuse downward light reaches the bed, then its image loses contrast
    // along the refracted return ray. Convert Rrs to the lighting pass's
    // Lambertian equivalent before fading in the scattered radiance.
    let through = wp_bottom_transmission(profile, depth, ray_length);
    return mix(3.14159265 * profile.rrs, bottom, through);
}
// sf:end
// Soft limit of a pond's surface slope by its openness (the basin-size proxy
// in the vertex colour). A sheltered basin keeps its banks' reflections whole;
// an open lake may carry wind waves.
const STILL_SLOPE_SHELTERED: f32 = 0.015;
const STILL_SLOPE_OPEN: f32 = 0.08;
fn still_water_slope(slope: vec2<f32>, openness: f32) -> vec2<f32> {
    let limit = mix(STILL_SLOPE_SHELTERED, STILL_SLOPE_OPEN, smoothstep(0.1, 0.8, openness));
    return slope * (limit / sqrt(limit * limit + dot(slope, slope)));
}

fn park_littoral(s: ptr<function, Surface>, world: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, bank_fraction: f32) {
    let p = world.xz;
    let wind = skyu.wind.xy;
    let along = select(vec2<f32>(0.8, 0.6), wind / max(0.001, length(wind)), length(wind) > 0.01);
    let side = vec2<f32>(-along.y, along.x);
    let t = skyu.wet.w;
    let px = max(length(dx.xz), length(dy.xz));
    let bank_m = 15.0 * bank_fraction;
    let shelter = mix(0.50, 1.0, smoothstep(0.0, 12.0, bank_m));
    let gust = 0.45 + 0.85 * st_noise(p * 0.085 - along * t * 0.045);
// sf:PALACE_LAGOON+
    // The enclosed Palace lagoon has little fetch. Keep the short wind
    // ripples but suppress long swells that break up the reflected columns.
    let palace_lagoon = (*s).albedo.b > 0.5;
    var amplitudes = select(vec4<f32>(0.094, 0.067, 0.040, 0.022),
                            vec4<f32>(0.031, 0.056, 0.050, 0.036), palace_lagoon);
    let dir2 = 0.82 * along + 0.57236 * side;
    let dir3 = 0.67 * along - 0.74236 * side;
    let dir4 = -0.34 * along + 0.9404 * side;
    var widths = vec4<f32>(px);
    if (palace_lagoon) {
        widths = vec4<f32>(lagoon_wave_px(along, dx.xz, dy.xz, px), lagoon_wave_px(dir2, dx.xz, dy.xz, px),
                           lagoon_wave_px(dir3, dx.xz, dy.xz, px), lagoon_wave_px(dir4, dx.xz, dy.xz, px));
    }
    let swell = park_wave_band(p, along, select(0.96, 1.36, palace_lagoon), t, widths.x, vec2<f32>(2.8, 41.4));
    var packet = p;
    var crossed = vec2<f32>(0.0);
    var cross_width = 0.0;
    var chop = 1.0;
    if (palace_lagoon) {
        // The swell bends the short crests. Resolve centimetre ripples at
        // the bank and a faint crossing swell in the distant reflection.
        packet += 0.055 * vec2<f32>(swell.y, -swell.x);
        let cross_dir = -0.94 * along + 0.34117 * side;
        let width = lagoon_wave_px(cross_dir, dx.xz, dy.xz, px);
        if (CINEMATIC_SURFACES) {
            // Short waves grow in streaks on exposed, wind-facing slopes.
            // Reuse the moving swell and gust field so sheltered patches
            // retain long reflections even as the fine crests die away.
            let exposed = smoothstep(0.32, 0.96, shelter * gust + 0.20 * dot(swell, along));
            chop = mix(0.34, 1.28, exposed);
            amplitudes.z *= chop;
            amplitudes.w *= chop;
            cross_width = width;
        }
        if (width < 0.04) {
            crossed = (0.031 * chop) * park_wave_band(packet, cross_dir, 0.055, t, width, vec2<f32>(8.7, 26.5));
        } else if (width > 0.18) {
            crossed = 0.018 * smoothstep(0.18, 0.60, width)
                    * park_wave_band(p, cross_dir, 4.1, t, width, vec2<f32>(7.1, 14.5));
        }
    }
    let h = amplitudes.x * swell
          + amplitudes.y * park_wave_band(packet, dir2, 0.38, t, widths.y, vec2<f32>(12.6, 3.5))
          + amplitudes.z * park_wave_band(packet, dir3, 0.14, t, widths.z, vec2<f32>(23.9, 5.6))
          + amplitudes.w * park_wave_band(packet, dir4, 0.085, t, widths.w, vec2<f32>(31.4, 17.2))
          + crossed;
// sf:PALACE_LAGOON-
    let h = 0.094 * park_wave_band(p, along, 0.96, t, px, vec2<f32>(2.8, 41.4))
          + 0.067 * park_wave_band(p, 0.82 * along + 0.57236 * side, 0.38, t, px, vec2<f32>(12.6, 3.5))
          + 0.040 * park_wave_band(p, 0.67 * along - 0.74236 * side, 0.14, t, px, vec2<f32>(23.9, 5.6))
          + 0.022 * park_wave_band(p, -0.34 * along + 0.9404 * side, 0.085, t, px, vec2<f32>(31.4, 17.2));
// sf:end
// sf:WATER_PROFILES+
    // The basin attenuates the wind sea, while local wakes remain independent.
    let openness = clamp((*s).albedo.g, 0.0, 1.0);
    let strength = shelter * gust * mix(0.36, 1.08, openness) * clamp(0.12 + 0.23 * length(wind), 0.12, 1.6);
// sf:WATER_PROFILES-
    let strength = shelter * gust * clamp(0.38 + 0.20 * length(wind), 0.38, 1.6);
// sf:end

    // (`--liquid-physics`) Couple live 2D propagating ripples, duck/boat wakes, and rain
    // disturbances from `LiquidGpu` directly into optical littoral lakes so `--park-lake-optics`
    // preserves crisp wake distortion, subtle translucent crest foam, and live caustic modulation.
    var lq_slope = vec2<f32>(0.0);
    var lq_lacy = 0.0;
    var lq_steep = 0.0;
    if (lq_active()) {
        let lq_w = lq_window_w(p);
        if (lq_w > 0.01) {
            let lq_g = lq_grad_h(p);
            let lq_st = lq_state(p);
            let lq_ph = lq_phase(p);
            lq_slope = clamp(lq_g * (1.40 * lq_w), vec2<f32>(-0.26), vec2<f32>(0.26));
            let fm = park_lq_foam_lacy(p, along, t, lq_g, lq_st, lq_ph, lq_w, px);
            lq_lacy = fm.x;
            lq_steep = fm.y;
        }
    }
// sf:WATER_WAVES+
    let breeze = vec2f(look.sh[0].w, look.sh[1].w);
    let waves = lake_waves(p, dx.xz, dy.xz, t, breeze, openness, bank_m);
// sf:WATER_WAVES&!PALACE_LAGOON+
    let wind_slope = waves;
// sf:WATER_WAVES&PALACE_LAGOON+
    let wind_slope = select(waves, h * strength, palace_lagoon);
// sf:WATER_WAVES-
    let wind_slope = h * strength;
// sf:end
    let v_dir = normalize(frame.cam_pos.xyz - world);
// sf:WATER_WAVES&WAVE_OPTICS+
    let raw_slope = lake_visible_slope(wind_slope + lq_slope, v_dir);
// sf:WATER_WAVES&WAVE_OPTICS-
    let raw_slope = wind_slope + lq_slope;
// sf:end
    // (`--still-water`) Enclosed water holds only small slopes, and no surf foam.
    var total_slope = raw_slope;
    if (SF_STILL_WATER) {
        total_slope = still_water_slope(raw_slope, clamp((*s).albedo.g, 0.0, 1.0));
        lq_lacy = 0.0;
    }
    (*s).n = normalize(vec3<f32>(-total_slope.x, 1.0, -total_slope.y));

// sf:WATER_PROFILES&WATER_WAVES&WAVE_OPTICS+
    // Match the view cosine used by look_light for the reflected share.
    // A larger transmission floor leaks bed light through grazing rays.
    let cosine = clamp(dot(v_dir, (*s).n), 1e-4, 1.0);
// sf:WATER_PROFILES&!WATER_WAVES+
    let cosine = clamp(dot(v_dir, (*s).n), 0.02, 1.0);
// sf:WATER_PROFILES&WATER_WAVES&!WAVE_OPTICS+
    let cosine = clamp(dot(v_dir, (*s).n), 0.02, 1.0);
// sf:PALACE_LAGOON&!WATER_PROFILES+
    // Use the same ripple normal as the traced reflection for transmission.
    let cosine = select(max(0.02, v_dir.y), clamp(dot(v_dir, (*s).n), 0.02, 1.0), palace_lagoon);
// sf:PALACE_LAGOON|WATER_PROFILES-
    let cosine = max(0.02, v_dir.y);
// sf:WATER_PROFILES-
    let transmitted_cosine = sqrt(1.0 - (1.0 - cosine * cosine) / (1.333 * 1.333));
// sf:end
// sf:WATER_WAVES&!PALACE_LAGOON+
    let fres_lake = lake_fresnel(cosine);
// sf:WATER_WAVES&PALACE_LAGOON+
    let fres_lake = select(lake_fresnel(cosine), lk_lagoon_fresnel(cosine), palace_lagoon);
// sf:PALACE_LAGOON&!WATER_WAVES+
    let fres_lake = select(0.0204 + 0.9796 * pow(1.0 - cosine, 5.0), lk_lagoon_fresnel(cosine), palace_lagoon);
// sf:PALACE_LAGOON|WATER_WAVES-
    let fres_lake = 0.0204 + 0.9796 * pow(1.0 - cosine, 5.0);
// sf:end
    let trans_view = 1.0 - fres_lake;

    // Resolve shore distance seamlessly for both GGP (`SF_PARK_MARGINS`) and citywide inland
    // lakes/lagoons/reservoirs outside GGP's margin atlas (falling back cleanly to `bank_m`).
    var bank_d = bank_m;
    var elev_ok = 1.0;
    if (SF_PARK_MARGINS && bank_m < 10.5) {
        let margin = park_margin_sample(p);
        if (margin.y < 8.8 && margin.z > -100.0) {
            bank_d = min(bank_m, margin.y);
            elev_ok = 1.0 - smoothstep(0.10, 0.72, abs(world.y - margin.z));
        }
    }
// sf:PALACE_LAGOON+
    let depth_m = select(min(bank_d * 0.24, 3.8), min(bank_d * 0.25, 1.8), palace_lagoon);
// sf:PALACE_LAGOON-
    let depth_m = min(bank_d * 0.24, 3.8);
// sf:end
    // Snell-refracted bed coordinates warped gently by live wind + `LiquidGpu` wave slopes.
// sf:WATER_PROFILES+
    let bed_ray = refract(-v_dir, (*s).n, 1.0 / 1.333);
    // The bank slope alone extrapolates a lake bed into even the smallest
    // garden pond. Bound the inferred depth by the basin's available fetch.
    let basin_depth = min(depth_m, mix(0.65, 3.8, smoothstep(0.04, 0.50, openness)));
    let ray_length = basin_depth / max(0.35, -bed_ray.y);
    let p_bed = p + bed_ray.xz * ray_length;
// sf:WATER_PROFILES-
    let p_bed = p - v_dir.xz * (depth_m * 0.52 / max(transmitted_cosine, 0.35)) + total_slope * (depth_m * 0.36);
// sf:end

    // Natural multi-scale freshwater lakebed: domain-warped silt bars, sunken organic detritus,
    // and crisp refracted Franciscan cobbles/pebbles near shallow banks.
    let bw = vec2<f32>(
        st_noise(p_bed * 0.37 + vec2<f32>(2.1, 8.4)),
        st_noise(p_bed * 0.37 + vec2<f32>(13.5, 4.9)),
    ) - 0.5;
    let bp = p_bed + bw * 1.4;
    let silt_macro = 0.62 * st_noise(bp * 0.65 + vec2<f32>(5.2, 1.7))
                   + 0.38 * st_noise(bp * 2.4 + vec2<f32>(9.3, 6.1));
    let silt_fine = 0.58 * st_noise(p_bed * 7.5 + bw * 2.1)
                  + 0.42 * st_noise(p_bed * 21.0 + vec2<f32>(4.7, 12.8));
    var bottom = mix(vec3<f32>(0.036, 0.038, 0.022), vec3<f32>(0.132, 0.108, 0.062), silt_macro)
               * (0.80 + 0.40 * silt_fine);
    var meniscus = 0.0;
    let shallow_zone = (1.0 - smoothstep(0.05, 2.2 + 2.6 * silt_macro, bank_d)) * elev_ok;
    if (shallow_zone > 0.002) {
        meniscus = (1.0 - smoothstep(0.0, 0.35 + 0.45 * silt_macro, bank_d)) * shallow_zone;
        // Submerged dark peat/silt and sunken leaf detritus gathering near shore.
        let detritus_n = 0.55 * st_noise(bp * 1.35 + vec2<f32>(17.2, 3.8))
                       + 0.45 * st_noise(p_bed * 5.8 + bw * 1.6);
        let detritus_m = smoothstep(0.36, 0.78, detritus_n) * shallow_zone;
        let peat = mix(vec3<f32>(0.017, 0.015, 0.010), vec3<f32>(0.052, 0.039, 0.020), silt_fine);
        bottom = mix(bottom, peat * (0.76 + 0.48 * silt_fine), detritus_m * 0.74);
        // Organically shaped submerged river cobbles and gravel reading crisply in littoral shallows.
        let cobble = park_bed_stones(p_bed, px, 0.22, 0.32, 11.3);
        let q_rot = vec2<f32>(p_bed.x * 0.78 - p_bed.y * 0.62, p_bed.x * 0.62 + p_bed.y * 0.78);
        let pebble = park_bed_stones(q_rot + vec2<f32>(3.7, 9.1), px, 0.082, 0.38, 47.9);
        let stone_vis = shallow_zone * exp(-bank_d * 0.24);
        bottom = mix(bottom, pebble.rgb * 1.38, pebble.a * stone_vis * 0.78);
        bottom = mix(bottom, cobble.rgb * 1.48, cobble.a * stone_vis * 0.90);
        // Darken very shallow submerged silt right against the wet shore edge.
        let shore_ao = 1.0 - 0.34 * (1.0 - smoothstep(0.0, 0.58, bank_d)) * shallow_zone;
        bottom *= shore_ao;
    }

    // Animated dual-layer sunlit caustics modulated by both wind wavelets and live `LiquidGpu` waves.
    let c_p = p_bed * 2.35 + total_slope * 1.65;
    let c_n1 = abs(st_noise(c_p + vec2<f32>(t * 0.25, -t * 0.18)) - 0.5) * 2.0;
    let c_n2 = abs(st_noise(c_p * 1.68 + vec2<f32>(-t * 0.20, t * 0.29) + vec2<f32>(5.7, 2.3)) - 0.5) * 2.0;
    let c_web = pow(1.0 - min(c_n1, c_n2), 3.4);
    let sun_up = smoothstep(0.05, 0.35, look.key_dir.y);
    let shallow_c = (1.0 - smoothstep(0.35, 4.6, bank_d)) * elev_ok;
// sf:WATER_WAVES+
    let wave_caustic = (wind_slope.x + wind_slope.y) * 1.4 + (lq_slope.x + lq_slope.y) * 3.2;
// sf:WATER_WAVES-
    let wave_caustic = (h.x + h.y) * 2.4 + (lq_slope.x + lq_slope.y) * 3.2;
// sf:end
    let caustic = clamp(1.0 + wave_caustic * shallow_c + (c_web * 0.64 - 0.08) * shallow_c * sun_up, 0.78, 1.58);
    bottom *= caustic;

    // Beer-Lambert littoral clarity at steep-to-mid view angles weighted by Fresnel transmission
    // `(1 - F)` so grazing mirror reflections of overhanging trees and bridges stay deeply saturated.
// sf:WATER_PROFILES+
    let stirred = smoothstep(0.02, 0.24, lq_steep);
// sf:WATER_WAVES+
    // Wind waves stir fine sediment in the littoral zone. Reuse the
    // mineral profile and let its scattering determine the return path.
    let suspension = smoothstep(0.0, 6.0, length(breeze)) * openness;
// sf:WATER_WAVES&WAVE_OPTICS+
    // Resuspension is strongest where orbiting water reaches the bed. A
    // smooth falloff avoids a visible ring at the edge of the shallow mesh.
    // The inferred mineral fraction stays independent of the viewing angle.
    let mobilized = suspension * exp(-basin_depth * 0.78);
    let sediment = shallow_zone * (0.03 * silt_macro + 0.16 * stirred)
                 + 0.24 * mobilized;
// sf:WATER_WAVES&!WAVE_OPTICS+
    let sediment = shallow_zone * (0.03 * silt_macro + 0.16 * stirred)
                 + 0.105 * suspension * (1.0 - smoothstep(0.5, 3.0, basin_depth));
// sf:WATER_PROFILES&!WATER_WAVES+
    let sediment = shallow_zone * (0.03 * silt_macro + 0.16 * stirred);
// sf:WATER_PROFILES+
    var lake_alb = wp_inland_albedo(openness, sediment, basin_depth, ray_length, bottom) * trans_view;
// sf:PALACE_LAGOON&!WATER_PROFILES+
    // Suspended silt absorbs blue over the longer path across the basin.
    // Colour only the submerged light, leaving reflected sky and stone neutral.
    let body = select(vec3<f32>(0.010, 0.030, 0.021), vec3<f32>(0.037, 0.042, 0.023), palace_lagoon);
    let extinction = select(vec3<f32>(1.42, 0.82, 1.06), vec3<f32>(2.10, 2.22, 3.25), palace_lagoon);
    let transmission = exp(-depth_m * extinction / transmitted_cosine) * trans_view;
// sf:PALACE_LAGOON|WATER_PROFILES-
    let body = vec3<f32>(0.010, 0.030, 0.021);
    let transmission = exp(-depth_m * vec3<f32>(1.42, 0.82, 1.06) / transmitted_cosine) * trans_view;
// sf:WATER_PROFILES-
    var lake_alb = mix(body * (0.65 + 0.35 * trans_view), bottom, transmission);
// sf:end
    if (lq_lacy > 0.005) {
        let fres_foam = 1.0 - 0.58 * pow(1.0 - cosine, 4.0);
        lake_alb = mix(lake_alb, vec3<f32>(0.25, 0.33, 0.31), lq_lacy * fres_foam * 0.34);
    }
    (*s).albedo = lake_alb;

    // Unresolved slope variance broadens the reflection without flicker.
// sf:LAKE_REFLECTIONS+
    // Resolved ripples already bend the ray. Keep the calm GGX floor below
    // RR_MIRROR so those ripples do not also get a random microfacet ray.
    let calm_alpha = 0.04 * 0.04;
// sf:LAKE_REFLECTIONS-
    let calm_alpha = 0.008;
// sf:end
// sf:WATER_WAVES+
    // The resolved slope is already in the normal. Integrate progressively
    // smaller bands spatially in rr_lake_lobe, retaining a coherent ray.
// sf:WATER_WAVES&WAVE_OPTICS+
    // Roughness encodes unresolved slope, separate from resolved wave
    // direction. Calm water retains a narrow lobe even at a distance.
    let stress = clamp(length(breeze) / 5.0, 0.0, 1.0) * mix(0.35, 1.0, openness);
    var r_lake = sqrt(0.00040 + stress * (0.00045 + 0.00175 * smoothstep(0.018, 0.36, px)));
// sf:WATER_WAVES&!WAVE_OPTICS+
    var r_lake = mix(0.026, 0.056, smoothstep(0.018, 0.36, px));
// sf:WATER_WAVES-
    var r_lake = sqrt(calm_alpha + strength * strength * (0.002 * smoothstep(0.028, 0.077, px)
                   + 0.005 * smoothstep(0.076, 0.209, px) + 0.009 * smoothstep(0.192, 0.528, px)));
// sf:end
// sf:PALACE_LAGOON+
    if (palace_lagoon) {
        // The weaker bands leave less unresolved variance.
        r_lake = sqrt(min(0.0040, calm_alpha) + strength * strength * (0.0016 * smoothstep(0.028, 0.077, widths.z)
                     + 0.0012 * smoothstep(0.076, 0.209, widths.y) + 0.0006 * smoothstep(0.272, 0.748, widths.x)));
        if (CINEMATIC_SURFACES) {
            // Carry the filtered short bands into the reflection lobe.
            // The slope variance follows the square of the amplitude.
            let fine = 0.0016 * smoothstep(0.028, 0.077, widths.z);
            let capillary = 0.00064 * smoothstep(0.017, 0.04675, widths.w)
                          + 0.00048 * smoothstep(0.011, 0.03025, cross_width);
            let delta = (fine + capillary) * chop * chop - fine;
            r_lake = sqrt(max(0.0, r_lake * r_lake + strength * strength * delta));
        }
    }
// sf:end
    r_lake = mix(r_lake, 0.115, meniscus * 0.72);
    if (lq_lacy > 0.005 || lq_steep > 0.01) {
        r_lake = clamp(mix(r_lake, 0.23, lq_lacy * 0.42) + min(lq_steep * 0.045, 0.04), 0.025, 0.42);
    }
    (*s).rough = r_lake;
    (*s).metal = 0.0;
    (*s).env = ENV_PARK_LAKE;
// sf:PALACE_LAGOON+
    if (palace_lagoon) { (*s).env = ENV_PALACE_LAGOON; }
// sf:end
}

// Loose grains in a compacted tread. The texture footprint removes relief before
// individual pebbles become subpixel. Scattered coarse stones remain at the edge.
fn park_grit(p: vec2<f32>, px: f32, spacing: f32) -> vec2<f32> {
    let detail = 1.0-smoothstep(spacing*0.18,spacing*0.8,px);
    if (detail <= 0.0) { return vec2<f32>(0.0); }
    let grid = p/spacing;
    let cell = floor(grid);
    let centre = vec2<f32>(st_hash(cell+0.7),st_hash(cell+31.0))*0.36+0.32;
    let q = fract(grid)-centre;
    let spin = 6.2831853*st_hash(cell+5.3);
    let cs = vec2<f32>(cos(spin),sin(spin));
    let local = vec2<f32>(dot(q,cs),dot(q,vec2<f32>(-cs.y,cs.x)));
    let radius = mix(0.14,0.37,st_hash(cell+7.1));
    let d = length(local*vec2<f32>(1.0,1.56))/radius;
    let aa = clamp(px/(spacing*radius),0.07,0.65);
    let stone = (1.0-smoothstep(1.0-aa,1.0+aa,d))*detail;
    return vec2<f32>(stone*(st_hash(cell+14.7)-0.44),stone*clamp(-local.y/radius,-1.0,1.0));
}

fn park_tread(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, finish: i32, canopy: f32, edge: f32) {
    let px=max(length(dx.xz),length(dy.xz));
    if (finish == 2 || finish == 3 || finish == 4) {
        let wear=0.70*st_noise(p.xz*0.44)+0.30*st_noise(p.xz*2.4+9.1);
        var base=mix(vec3<f32>(0.135,0.100,0.064),vec3<f32>(0.25,0.206,0.145),wear);
        if (finish == 2) { base *= vec3<f32>(0.80,0.76,0.70); }
        if (finish == 4) { base *= vec3<f32>(0.65,0.54,0.43); }
        (*s).albedo = base*(1.0-0.13*canopy);
        park_trail(s,p,n,dx,dy,finish);
        if (finish == 3) {
            let grit=park_grit(p.xz,px,0.037);
            (*s).albedo *= 1.0+1.05*grit.x+0.19*grit.y;
        }
    } else { park_trail(s,p,n,dx,dy,finish); }
    if (SF_PARK_AERIAL_GROUND) { park_aerial_tread(s,p,dx,dy,finish,canopy); }
    let grit=park_grit(p.xz+1.7,px,0.069);
    let reach=mix(0.30,0.97,st_noise(p.xz*0.86)+0.13*canopy);
    let transition=1.0-smoothstep(0.0,reach,edge + 0.13*(st_noise(p.xz*8.1)-0.5));
    let loam=mix(vec3<f32>(0.112,0.088,0.060),vec3<f32>(0.072,0.055,0.036),canopy);
    (*s).albedo=mix((*s).albedo,loam*(0.68+0.58*st_noise(p.xz*3.3)+grit.x+0.18*grit.y),transition);
    park_verge(s,p,dx,dy,edge/0.85,canopy);
}

// The cycling oval meets cut athletic turf. Keep the turf scan and asphalt
// aggregate visible through intermittent straw and dust. The aerial constrains
// the mean response; the centimetre-scale wear within its pixels is inferred.
fn park_mown_contact(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, signed_edge: f32, lawn: bool) {
    let distance_to_edge = abs(signed_edge);
    if (distance_to_edge > 0.52) { return; }
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let sdx = park_smooth_deriv(p, up, dx);
    let sdy = park_smooth_deriv(p, up, dy);
    let pixel = max(length(sdx), length(sdy));
    let wear = smoothstep(0.42, 0.78, st_noise(p.xz * 0.93));
    let tuft = (st_noise(p.xz * 19.0) - 0.5) * (1.0 - smoothstep(0.018, 0.09, pixel));
    let reach = select(0.045 + 0.11 * wear, 0.045 + 0.26 * wear, lawn);
    let footprint = min(0.16, pixel * 0.5);
    let cover = (1.0 - smoothstep(0.0, reach + footprint, max(0.0, distance_to_edge + 0.036 * tuft)))
              * reach / (reach + footprint);
    if (!lawn) {
        // Cancel the shallow bevel quad's geometric tilt across the seated lip
        // while preserving surface micro-bump, erasing the crease at left_top.
        let raw_face = cross(dx, dy);
        let face_len = length(raw_face);
        if (face_len > 1e-8) {
            let fn_up = raw_face * (select(-1.0, 1.0, raw_face.y >= 0.0) / face_len);
            let bevel_fix = 1.0 - smoothstep(0.42, 0.52, distance_to_edge);
            (*s).n = normalize(vec3<f32>(
                (*s).n.x - fn_up.x * bevel_fix,
                max((*s).n.y, 0.85),
                (*s).n.z - fn_up.z * bevel_fix,
            ));
        }
    }
    if (lawn) {
        // Sun-bleached blades retain their lighting, grain and contact shadows.
        let straw = (*s).albedo * vec3<f32>(1.24, 1.04, 0.86);
        let dry_soil = vec3<f32>(0.148, 0.118, 0.074) * (0.90 + 0.20 * st_noise(p.xz * 4.8));
        (*s).albedo = mix((*s).albedo, mix(straw, dry_soil, wear * 0.55), cover * (0.30 + 0.52 * wear));
    } else {
        let grains = park_grit(p.xz + 1.7, pixel, 0.037);
        let dust = vec3<f32>(0.168, 0.144, 0.104) * (1.0 + grains.x + 0.15 * grains.y);
        (*s).albedo = mix((*s).albedo, dust, cover * (0.20 + 0.48 * wear));
    }
    (*s).rough = mix((*s).rough, 0.93, cover * (0.35 + 0.65 * wear));

    // Break the straight raster edge organically without stamping bare asphalt
    // puddles out into the lawn: clipped sod and root-zone soil creep gently
    // onto the outermost rim of the pavement bevel while the lawn side keeps
    // only a narrow, dust-cushioned root margin right at the lip.
    let close = 1.0 - smoothstep(0.055, 0.18, pixel);
    if (close <= 0.0 || distance_to_edge > 0.28) { return; }
    let sod_growth = st_noise(p.xz * 2.6 + 7.5) - 0.5;
    let tuft_shape = st_noise(p.xz * 8.9 + vec2<f32>(5.7, 1.8)) - 0.5;
    let tips = (st_noise(p.xz * vec2<f32>(46.0, 68.0) + tuft_shape * 2.4) - 0.5)
             * (1.0 - smoothstep(0.009, 0.040, pixel));
    let broken_edge = signed_edge + 0.082 + 0.115 * sod_growth + 0.058 * tuft_shape + 0.034 * tips;
    let aa = 0.026 + min(pixel * 0.72, 0.075);
    let grass = smoothstep(-aa, aa, broken_edge);
    let opposite = select(
        close * grass,
        close * (1.0 - grass) * 0.35 * (1.0 - smoothstep(0.0, 0.06, max(signed_edge, 0.0))),
        lawn,
    );
    let fray = SF_PARK_TURF_FIBRES && distance_to_edge < 0.26;
    if (!fray && opposite <= 0.002) { return; }

    if (opposite > 0.002) {
        var other = *s;
        other.n = up;
        other.ao = 1.0;
        if (lawn) {
            park_path(&other, p, up, dx, dy, PARK_CYCLE_ASPHALT);
            let lip_dust = vec3<f32>(0.152, 0.128, 0.088) * (0.90 + 0.20 * st_noise(p.xz * 7.4));
            other.albedo = mix(other.albedo, lip_dust, 0.55);
        } else {
            other.albedo = mix(LM_LAWN_0, LM_LAWN_1, st_noise(p.xz * 0.23));
            park_observed_soil(&other, p, up, dx, dy, 0.0);
            if (SF_PARK_AERIAL_GROUND) {
                park_aerial_soil(&other, p, up, dx, dy, 0.0);
            }
        }
        (*s).albedo = mix((*s).albedo, other.albedo, opposite);
        (*s).n = normalize(mix((*s).n, other.n, opposite));
        (*s).rough = mix((*s).rough, other.rough, opposite);
        (*s).ao = mix((*s).ao, other.ao, opposite);
    }
    if (fray) {
        let ground_side = smoothstep(-0.08, 0.04, signed_edge);
        let width = mix(0.048, 0.082 + 0.095 * wear, ground_side);
        let locus = (1.0 - smoothstep(0.012, width + aa, abs(broken_edge))) * close;
        let obs = park_observation(p.xz, sdx, sdy);
        let stress = mix(wear, 1.0 - smoothstep(0.22, 0.82, obs.r), obs.a);
        let exposed = smoothstep(0.24, 0.72, 0.48 * wear + 0.32 * stress + 0.20 * (tuft_shape + 0.5));
        let contact = locus * exposed;
        let grains = park_grit(p.xz + 1.7, pixel, 0.037);
        let earth = vec3<f32>(0.148, 0.118, 0.077) * (0.85 + 0.23 * grains.x + 0.18 * st_noise(p.xz * 16.0));
        let luminance = vec3<f32>(0.2126, 0.7152, 0.0722);
        let brightness = mix(0.94, mix(0.88, 1.00, obs.g), obs.a);
        let local_earth = earth * brightness * dot((*s).albedo, luminance) / max(dot(earth, luminance), 0.001);
        (*s).albedo = mix((*s).albedo, local_earth, contact * (0.42 + 0.30 * ground_side));
        let straw = park_turf_fibres(p.xz, pixel) * contact;
        (*s).albedo = mix((*s).albedo, vec3<f32>(0.238, 0.202, 0.130), straw * 0.70);
        (*s).rough = mix((*s).rough, 0.93, contact * 0.65);
    }
}

fn park_grass_margin(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, margin: vec4<f32>, canopy: f32) {
    let px=max(length(dx.xz),length(dy.xz));
    let shoulder=margin.x;
    if (margin.w > 0.5) {
        park_mown_contact(s,p,dx,dy,shoulder,true);
    } else if (abs(shoulder)<2.25) {
        let broken=0.65*st_noise(p.xz*1.8)+0.35*st_noise(p.xz*9.3);
        let width=0.19+0.83*broken+0.17*canopy;
        let influence=1.0-smoothstep(0.02,width,max(0.0,shoulder)+0.16*(0.50-broken));
        let grit=park_grit(p.xz+1.7,px,0.069);
        let loam=mix(vec3<f32>(0.112,0.088,0.060),vec3<f32>(0.072,0.055,0.036),canopy);
        (*s).albedo=mix((*s).albedo,loam*(0.68+0.58*st_noise(p.xz*3.3)+grit.x+0.18*grit.y),influence);
        (*s).rough=mix((*s).rough,0.90,influence);
    }
    // Elevation above the local lake limits saturation on steep banks.
    if (margin.y < 6.75) {
        let h_above = p.y - margin.z;
        let wrack = 0.64 * st_noise(p.xz * 0.72 + vec2<f32>(1.4, 3.7))
                  + 0.36 * st_noise(p.xz * 4.4 + vec2<f32>(6.2, 2.1));
        let wick = st_noise(p.xz * 2.9 + vec2<f32>(11.3, 4.8));
        let fine_mud = st_noise(p.xz * 12.5 + vec2<f32>(3.1, 8.7));
        let shore_d = margin.y;
        // Rich damp lakeside earth/silt margin transitioning cleanly into bank soil.
        let fringe = (1.0 - smoothstep(0.15, 1.55 + 2.2 * wrack, shore_d))
                   * (1.0 - smoothstep(0.06, 0.92 + 0.48 * wrack, h_above));
        let silt = mix(vec3<f32>(0.024, 0.020, 0.013), vec3<f32>(0.068, 0.052, 0.030), wrack)
                 * (1.0 - 0.22 * canopy);
        (*s).albedo = mix((*s).albedo, silt * (0.72 + 0.50 * fine_mud), fringe);
        (*s).rough = mix((*s).rough, 0.54 + 0.24 * wrack, fringe);
        // Darkened glossy wet-shore capillary rim right above the waterline
        // (bank profile crosses water level around shore_d ~= 0.29 m).
        let cap_h = 0.24 + 0.22 * (0.60 * wrack + 0.40 * wick);
        let wet_rim = (1.0 - smoothstep(0.20, 1.05 + 1.00 * wrack, shore_d))
                    * (1.0 - smoothstep(-0.04, cap_h, h_above));
        let wet_mud = mix(vec3<f32>(0.009, 0.008, 0.006), vec3<f32>(0.022, 0.017, 0.011), fine_mud);
        (*s).albedo = mix((*s).albedo, wet_mud, wet_rim * 0.92);
        (*s).rough = mix((*s).rough, 0.34 + 0.14 * fine_mud, wet_rim * 0.86);
        // Damp earthy transition just above the wet capillary rim.
        let damp_band = (1.0 - smoothstep(0.18, 2.25 + 1.35 * wrack, shore_d))
                      * smoothstep(0.04, 0.24, h_above)
                      * (1.0 - smoothstep(0.28, 0.80 + 0.32 * wrack, h_above));
        (*s).albedo *= 1.0 - 0.36 * damp_band;
        (*s).rough = mix((*s).rough, 0.54 + 0.18 * wrack, damp_band * 0.65);
        let w_mud = (1.0 - smoothstep(0.02, 0.16, px)) * max(wet_rim, damp_band * 0.65);
        if (w_mud > 0.0) {
            let gm = park_noise_vg(p.xz * 7.8 + vec2<f32>(5.9, 13.2));
            (*s).n = park_perturb_normal((*s).n, gm.yz, 0.14 * w_mud);
        }
    }
}

// Loam in the Conservatory carpet beds. The clipped sod beside the cutting
// line exposes finer roots and drier crumbs. All grain sizes are in metres.
fn park_garden_soil(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, rim: f32) {
    let px=max(length(dx.xz),length(dy.xz));
    let normal=(*s).n;
    let mottle=(*s).albedo.g;
    let distance_to_turf=0.45*rim;
    let patches=st_noise(p.xz*1.45)+0.36*st_noise(p.xz*5.7+9.3);
    let humus=mix(vec3<f32>(0.052,0.037,0.024),vec3<f32>(0.112,0.080,0.048),smoothstep(0.22,0.96,patches));
    let crumbs=park_grit(p.xz,px,0.026);
    let near=1.0-smoothstep(65.0,165.0,length(p-frame.cam_pos.xyz));
    (*s).albedo=humus*(1.0+0.40*crumbs.x);
    (*s).rough=0.94;
    (*s).metal=0.0;
    if (near>0.0 && cc0_on(CC0_RUN_GROUND)) {
        let soil=cc0_ground_tap(p,dx,dy,CC0_L_PARK_DIRT,0.0,true);
        cc0_ground_apply(s,normal,soil.alb.rgb,soil.rough,soil.ao,soil.n*near,near);
    }
    if (distance_to_turf >= 0.17) { return; }
    // Remnant grass fingers have a direction and a finite reach. At large
    // pixel sizes the fine fingers give way to their mean coverage.
    let broad=st_noise(p.xz*8.1+5.7);
    let fine=st_noise(p.xz*vec2<f32>(62.0,32.0)+broad*1.7);
    let reach=0.057+(broad-0.5)*0.094+(fine-0.5)*0.085*(1.0-smoothstep(0.008,0.048,px));
    let band=0.009+min(px,0.038);
    let turf=1.0-smoothstep(reach-band,reach+band,distance_to_turf);
    if (turf<=0.0) {return;}
    var lawn=*s;
    lawn.albedo=mix(LM_LAWN_0,LM_LAWN_1,clamp(mottle,0.0,1.0));
    lawn.n=normal;
    lawn.ao=1.0;
    // Sample the lawn's own scan, normal and roughness with its world-space
    // coordinates. A blade entering the bed keeps its registration to the turf.
    park_observed_soil(&lawn,p,normal,dx,dy,0.0);
    (*s).albedo=mix((*s).albedo,lawn.albedo,turf);
    (*s).n=normalize(mix((*s).n,lawn.n,turf));
    (*s).rough=mix((*s).rough,lawn.rough,turf);
    (*s).ao=mix((*s).ao,lawn.ao,turf);
}

// The elevated running and riding track is compacted mineral soil. Local
// metre-scale variation comes from unshadowed cells of the public survey.
// Sand grain and scattered fine aggregate are inferred below that footprint.
// The worn shoulder has a third component. Crushed blades and exposed root
// mat show through the thin grass and trap fines at individual tuft bases.
fn park_turf_fibres(p: vec2<f32>, px: f32) -> f32 {
    let q = p * 16.0;
    let cell = floor(q);
    let offset = fract(q) - vec2<f32>(0.5) - (vec2<f32>(st_hash(cell+1.3),st_hash(cell+5.8))-0.5)*0.28;
    let angle = st_hash(cell+12.7)*6.2831853;
    let axis = vec2<f32>(cos(angle),sin(angle));
    let along = dot(offset,axis);
    let across = dot(offset,vec2<f32>(-axis.y,axis.x)) + 0.31*along*along;
    let width = max(0.0,1.0-abs(along)*2.75)*(0.018+0.037*st_hash(cell+23.1));
    let aa = max(px*12.0,0.007);
    return (1.0-smoothstep(width-aa,width+aa,abs(across))) *
        (1.0-smoothstep(0.28,0.37,abs(along))) * (1.0-smoothstep(0.007,0.024,px));
}

fn park_upper_track(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, margin: vec4<f32>) {
    let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
    let edge = -margin.w;
    let disturbance = (st_noise(p.xz*3.3)-0.5)*0.23 + (st_noise(p.xz*14.7)-0.5)*0.12;
    let fine_edge = smoothstep(0.32,0.68,edge + disturbance);
    var coverage = mix(fine_edge,edge,smoothstep(0.05,0.65,px));
    if (SF_PARK_UPPER_WEAR) {
        // A survey cell with 25% soil still contains live turf. Preserve its
        // fractional mixture from above and resolve clusters at walking scale.
        let aerial_taper = smoothstep(0.08, 0.94, edge);
        coverage = mix(edge, aerial_taper, smoothstep(0.06, 0.28, px));
        if (edge > 0.002 && edge < 0.998 && px < 0.19) {
            let bend = vec2<f32>(st_noise(p.xz*1.19),st_noise(p.zx*1.43+2.7));
            let tufts = st_noise(p.xz*4.7+bend*2.3);
            let blades = st_noise(p.xz*vec2<f32>(27.0,44.0)+bend);
            let rank = clamp(0.5+(tufts-0.5)*1.31+(blades-0.5)*0.58,0.0,1.0);
            let threshold = 0.043+0.914*smoothstep(0.05,0.95,rank);
            let detail = smoothstep(threshold-0.068,threshold+0.068,edge);
            coverage = mix(coverage,detail,0.90*(1.0-smoothstep(0.032,0.19,px)));
        }
    }
    if (coverage < 0.002 && !(SF_PARK_TURF_FIBRES && edge > 0.008)) { return; }
    var soil = *s;
    let tone = 0.84 + 0.30*margin.z;
    // Warm compacted decomposed granite (buff-tan earth) on the tread, easing
    // to darker root-zone loam in partial-coverage grass wear margins so slopes
    // never show a pale grey halo.
    let macro_var = 0.62 * st_noise(p.xz * 0.22 + vec2<f32>(3.1, 7.4))
                  + 0.38 * st_noise(p.xz * 0.85 + vec2<f32>(11.2, 2.6));
    let warm_dg = mix(vec3<f32>(0.172, 0.141, 0.098), vec3<f32>(0.214, 0.181, 0.132), macro_var);
    let worn_loam = vec3<f32>(0.124, 0.100, 0.068) * (0.86 + 0.28 * macro_var);
    soil.albedo = mix(worn_loam, warm_dg * tone, smoothstep(0.18, 0.86, edge));
    soil.n = n;
    soil.ao = 1.0;
    soil.rough = 0.92;
    let near = 1.0-smoothstep(32.0,135.0,distance(frame.cam_pos.xyz,p));
    if (near > 0.0) {
        let grit = park_grit(p.xz,px,0.027);
        soil.albedo *= 1.0 + near*(grit.x*0.48+grit.y*0.08);
        if (cc0_on(CC0_RUN_GROUND)) {
            let sand = cc0_ground_tap(p,dx,dy,CC0_L_PARK_DIRT,0.13,true);
            cc0_ground_apply(&soil,n,sand.alb.rgb,sand.rough,sand.ao,sand.n*0.58*near,0.66*near);
        } else {
            park_dirt_procedural(&soil, p, n, px, near);
        }
    }
    if (SF_PARK_TURF_FIBRES && edge > 0.008 && edge < 0.995 && near > 0.0) {
        // Resolve three nested surfaces. The broad survey fraction stays
        // continuous as grass clusters break up. Only their margins carry duff.
        let mixed = 4.0*edge*(1.0-edge);
        let resolve = near*(1.0-smoothstep(0.025,0.13,px));
        let fine = st_noise(p.xz*21.0);
        let mat = resolve*mixed*(0.52+0.32*fine);
        let dry = vec3<f32>(0.148,0.114,0.068)*(0.73+0.43*fine);
        (*s).albedo = mix((*s).albedo,dry,mat*0.73);
        soil.albedo = mix(soil.albedo,dry,mat*0.60);
        coverage = mix(coverage,edge,resolve*0.41);
        let fibre = park_turf_fibres(p.xz,px)*mixed*resolve;
        let straw = vec3<f32>(0.235,0.195,0.120);
        soil.albedo = mix(soil.albedo,straw,fibre*0.81);
        (*s).albedo = mix((*s).albedo,straw,fibre*0.59);
    }
    (*s).albedo = mix((*s).albedo,soil.albedo,coverage);
    (*s).n = normalize(mix((*s).n,soil.n,coverage));
    (*s).rough = mix((*s).rough,soil.rough,coverage);
    (*s).ao = mix((*s).ao,soil.ao,coverage);
}
