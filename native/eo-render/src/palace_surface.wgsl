
// sf:PALACE_LAGOON+
// One scan per fragment. Use the authored coordinate across curved flutes
// and the site datum vertically, never a projection on a rotating normal.
// Explicit gradients keep mip choice continuous on the doubled seam.
fn palace_skin(s: ptr<function, Surface>, m: Material, mi: u32, world: vec3<f32>,
               n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, tag: f32) {
    if (!cc0_on(CC0_RUN_GROUND)) { return; }
    let material = cc0_mats[mi * 4u];
    if (material.x < 0.0) { return; }
    let layer = i32(material.x);
    let inv = material.zw;
    let p = world - vec3<f32>(m.params.z, m.thin_absorption, m.params.w);
    let weight = 1.0 - smoothstep(150.0, 220.0, length(world - frame.cam_pos.xyz));
    if (weight <= 0.0) { return; }
    var fr = fa_frame(n);
    var uv = vec2<f32>(dot(p, fr.t), -dot(p, fr.b)) * inv;
    var gx = vec2<f32>(dot(dx, fr.t), -dot(dx, fr.b)) * inv;
    var gy = vec2<f32>(dot(dy, fr.t), -dot(dy, fr.b)) * inv;
    if (tag < -0.004 && m.rough_flatten == -62.0) {
        // One cycle per circumference times an integral number of repeats.
        // The rotunda columns are wider than those on the garden walks.
        let span = select(6.9, 5.1, dot(p.xz, p.xz) > 900.0);
        let scale = max(1.0, round(span * inv.x)) / 72.0;
        uv = vec2<f32>((tag * 127.0 + 2.0) * scale, -p.y * inv.y);
        gx = vec2<f32>(cc0_daux.x * 127.0 * scale, -dx.y * inv.y);
        gy = vec2<f32>(cc0_daux.y * 127.0 * scale, -dy.y * inv.y);
    } else if (m.rough_flatten == -63.0 && abs(n.y) > 0.30) {
        // Continuous tangents over the spherical cap, including the pole.
        let t = normalize(vec3<f32>(n.y, -n.x, 0.0));
        fr = FaFrame(t, cross(n, t), n);
        uv = p.xz * inv;
        gx = dx.xz * inv;
        gy = dy.xz * inv;
    }
    let tap = cc0_tap(uv, gx, gy, layer);
    let mean = cc0_lmean(layer);
    let misc = cc0_lmisc(layer);
    let pigment = clamp(tap.alb.rgb / max(mean.rgb, vec3<f32>(0.001)), vec3<f32>(0.55), vec3<f32>(1.48));
    // The shared precast scan has paint loss. The Palace base is solid
    // aggregate. Retain the scan's grain and relief without borrowing the
    // paint colour or a second, oversized weathering pattern.
    let aggregate = PALACE_GARDEN_INV > 0.0 && m.rough_flatten == -61.0;
    let sand = dot(pigment, vec3<f32>(0.24, 0.65, 0.11));
    let albedo = select(pigment, vec3<f32>(1.0 + 0.28 * (sand - 1.0)), aggregate);
    (*s).albedo *= mix(vec3<f32>(1.0), albedo, 0.86 * weight);
    (*s).rough = clamp((*s).rough + (tap.rough - misc.x) * weight, 0.40, 0.96);
    (*s).ao *= mix(1.0, clamp(tap.ao / max(misc.y, 0.05), 0.45, 1.0), weight);
    (*s).n = cc0_frame_normal(fr, tap.n, 0.93 * weight);
    cc0_wall_hit = true;
}

// At the opposite bank a pixel covers many pores. Skip all eight corner
// hashes of a noise octave once its footprint filter is fully closed.
fn palace_detail(p: vec3<f32>, px: f32, pitch: f32) -> f32 {
    let weight = lm_fade(px, pitch);
    if (weight <= 0.0) { return 0.0; }
    return lm_noise(p) * weight;
}

// Masonry joints are already built into the cap and staggered courses.
// Generate the stone finish from a continuous 2 m mineral scan. Using
// brickwork here would project a second set of joints across each stone.
fn palace_coping(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>,
                 dx: vec3<f32>, dy: vec3<f32>) {
    let l = select(CC0_L_GRAVEL_FLOOR_03, CC0_L_SEASIDE_ROCK, GG3_MATERIALS);
    let k = cc0_linv(l);
    let fr = fa_frame(n);
    let uv = vec2<f32>(dot(world, fr.t), -dot(world, fr.b)) * k;
    let gx = vec2<f32>(dot(dx, fr.t), -dot(dx, fr.b)) * k;
    let gy = vec2<f32>(dot(dy, fr.t), -dot(dy, fr.b)) * k;
    let stone = cc0_tap(uv, gx, gy, l);
    let grain = clamp(stone.alb.rgb / max(cc0_lmean(l).rgb, vec3<f32>(0.001)), vec3<f32>(0.32), vec3<f32>(1.8));
    let pit = smoothstep(0.03, 0.30, cc0_lmisc(l).z - stone.h);
    (*s).albedo *= (0.71 - 0.16 * pit) * mix(vec3<f32>(1.0), grain, 0.64);
    (*s).rough = clamp(stone.rough + 0.07 * pit, 0.51, 0.95);
    (*s).ao *= stone.ao;
    (*s).n = cc0_frame_normal(fr, stone.n, 0.66);
}

// Surface detail in metres. The site anchor keeps the smallest features
// stable across tiles. The 4K scans supply the normal field and aggregate.
fn palace_finish(s: ptr<function, Surface>, m: Material, world: vec3<f32>,
                 n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, tag: f32) {
    let part = -m.rough_flatten;
    let p = world - vec3<f32>(m.params.z, m.thin_absorption, m.params.w);
    let px = max(length(dx), length(dy));
    if (part == 66.0) {
        if (PALACE_GARDEN_INV > 0.0 && p.y < 1.85) {
            // Emergent sedges have thin, folded blades. Both sides receive
            // sky irradiance. The damp sheath is darker and smoother than
            // the matte, partly cured upper blade. Do not recolour flowers.
            let a = (*s).albedo;
            let leaf = smoothstep(0.04, 0.44, (a.g - a.b) / max(0.005, a.g));
            let bank = leaf * (1.0 - smoothstep(1.08, 1.85, p.y));
            let tip = smoothstep(-0.55, 0.35, p.y);
            let light = clamp(dot(a, vec3<f32>(0.23, 0.67, 0.10)) * 6.0, 0.0, 1.8);
            let olive = mix(vec3<f32>(0.061, 0.067, 0.021), vec3<f32>(0.221, 0.213, 0.084), tip);
            let blade = vec3<f32>(0.63, 0.5, 0.7) * a + olive * (0.41 + 0.65 * light);
            (*s).albedo = mix(a, blade * vec3<f32>(1.05, 0.97, 0.81), bank);
            (*s).rough = mix((*s).rough, 0.39 + 0.24 * tip + 0.08 * (1.0 - light), bank);
            (*s).ao = mix((*s).ao, 1.0, 0.30 * bank * tip);
            let bend = (*s).n;
            (*s).n = normalize(vec3<f32>(bend.x, mix(bend.y, abs(bend.y), bank) + 0.35, bend.z));
            return;
        }
        // Thin leaf blades catch skylight on both faces. Preserve the
        // authored variation from sheath through yellowed tips.
        (*s).n = normalize((*s).n + vec3<f32>(0.0, 0.32, 0.0));
        (*s).rough = clamp((*s).rough, 0.48, 0.76);
        (*s).albedo *= vec3<f32>(0.93, 0.90, 1.00);
        return;
    }
    if (part == 65.0) {
        let bark = palace_detail(p * vec3<f32>(15.0, 1.7, 15.0), px, 0.17);
        (*s).albedo *= 0.95 + 0.32 * bark;
        (*s).rough = clamp(0.85 + 0.1 * bark, 0.72, 0.97);
        return;
    }
    let mottling = lm_noise(p * 1.23);
    let grit = palace_detail(p * 14.6, px, 0.17);
    if (part == 64.0) {
        // Wicking between stones leaves a narrow, smoother wet band.
        let damp = 1.0 - smoothstep(0.015, 0.175, p.y + 0.055 * grit + 0.035 * mottling);
        (*s).rough = mix((*s).rough, 0.30, damp);
        (*s).albedo *= 1.0 + 0.17 * grit - 0.13 * damp;
        if (PALACE_GARDEN_INV > 0.0) {
            (*s).albedo = (*s).albedo * 1.22 + vec3<f32>(0.024, 0.021, 0.017) * (1.0 + 0.28 * grit);
        }
        return;
    }
    if (PALACE_HALL_INV > 0.0 && palace_hall_floor(world.xz)) {
        // Under cover there is no facade runoff or dome oxidation.
        let grit_fine = palace_detail(p * 32.0, px, 0.075);
        (*s).albedo *= 0.96 + 0.036 * mottling + 0.06 * grit + 0.09 * grit_fine;
        (*s).rough = clamp((*s).rough + 0.055 * grit_fine, 0.43, 0.94);
        return;
    }
    if (part == 63.0) {
        // Unevenly faded dome panels. Retain the patinated red pigment.
        let oxide = 0.5 + 0.5 * mottling;
        (*s).albedo *= mix(vec3<f32>(0.90, 0.84, 0.79), vec3<f32>(1.20, 1.32, 1.28), oxide);
        // A pale, chalked crown above the darker runoff at the eaves.
        let crown = smoothstep(39.2, 46.8, p.y);
        (*s).albedo = mix((*s).albedo, vec3<f32>(0.77, 0.69, 0.61) * (0.90 + 0.19 * oxide), crown * 0.94);
        (*s).rough = mix(0.40, 0.68, oxide);
        return;
    }

    // Fluted colonnade drums were cast in six-foot lengths. Restrict
    // their beds to the shafts, off the square piers and curved arches.
    let vertical = 1.0 - smoothstep(0.10, 0.52, abs(n.y));
    let outer = dot(p.xz, p.xz) > 30.0 * 30.0;
    let height = p.y + select(0.0, 0.19, outer);
    let line_px = max(abs(dx.y), abs(dy.y));
    let bed = lm_line(height - 0.85, 1.8288);
    let width = 0.010 + line_px;
    let fluted = tag < -0.004 && part == 62.0;
    let shaft = fluted && outer && height > 1.2 && height < 12.25;
    let groove = select(0.0, 1.0 - smoothstep(0.06, 0.5, abs(fract((-127.0 * tag - 2.0) / 3.0) - 0.5)), fluted);
    let flute = groove * lm_fade(px, 0.41);
    let joint = select(0.0, (1.0 - smoothstep(0.0, width, bed)) * 0.010 / width, shaft) * vertical;

    // Vertical runnels below projecting stone. Deposits split into fine
    // streaks on close inspection, gradually merging into broad stains.
    let flow = lm_noise(p * vec3<f32>(3.4, 0.31, 3.4));
    let thread = palace_detail(p * vec3<f32>(23.0, 0.79, 23.0), px, 0.13);
    let lip = select(22.67, 12.25, outer);
    let base = select(6.10, 0.0, outer);
    let streak = smoothstep(-0.04, 0.84, flow + 0.46 * thread + 0.18 * grit);
    let under = 1.0 - smoothstep(0.0, 3.6, abs(height - lip));
    let foot = 1.0 - smoothstep(0.13, 1.58, abs(height - base) + 0.34 * mottling);
    let soak = 1.0 - smoothstep(0.04, 1.12, height + 0.24 * grit + 0.32 * mottling);
    let dirt = clamp(vertical * (0.35 + 0.46 * under + 0.28 * foot) * streak + 0.44 * joint, 0.0, 0.90);
    let tooth = palace_detail(p * 64.0, px, 0.047);
    let pits = smoothstep(0.34, 0.75, tooth + 0.18 * grit);
    let lichen = smoothstep(0.19, 0.90, 0.6 * mottling + 0.45 * grit + 0.37 * tooth) * (0.64 * soak + 0.28 * foot);
    let patina = mix(vec3<f32>(1.0), vec3<f32>(0.36, 0.31, 0.26), dirt);
    let mineral = mix(vec3<f32>(1.0), vec3<f32>(0.40, 0.49, 0.27), min(lichen, 1.0));
    let grains = 1.0 + 0.08 * mottling + 0.063 * grit + 0.10 * tooth - 0.27 * pits;
    let contact = 1.0 - 0.16 * soak - 0.18 * flute - 0.14 * joint;
    let sand = select(vec3<f32>(1.02, 0.96, 0.89), vec3<f32>(1.18, 1.02, 0.93), fluted);
    // Keep the red pigment of the outer order through the bright shoulder.
    let marble = fluted && !outer && dot(p.xz, p.xz) > 310.0;
    let pigment = select(sand, vec3<f32>(0.72, 0.54, 0.46), marble);
    let cornice = select(29.2, 14.3, outer);
    let drip = 1.0 - smoothstep(0.0, 0.63, abs(height - cornice + 0.28));
    let deposits = 1.0 - vertical * (0.12 + 0.24 * streak) * drip;
    if (PALACE_GARDEN_INV > 0.0) {
        // Small inclusions and washed pores, without wide lichen patches
        // on a base course or parallel dark trails on each drum.
        let tuff = palace_detail(p * 118.3, px, 0.029);
        let pits_fine = smoothstep(0.45, 0.8, tuff + 0.29 * tooth);
        let grain = 1.0 + 0.09 * tuff - 0.29 * pits_fine;
        let softness = select(0.68, 0.43, part == 61.0 && height < 1.4);
        let sand_tint = select(vec3<f32>(1.0), vec3<f32>(1.16, 0.965, 0.74), fluted && outer);
        (*s).albedo *= mix(vec3<f32>(1.0), patina * mineral, softness) * grains * contact * pigment * deposits * grain * sand_tint;
    } else {
        (*s).albedo *= patina * mineral * grains * contact * pigment * deposits;
    }
    (*s).rough = clamp((*s).rough + 0.11 * dirt + 0.12 * grit + 0.09 * pits - 0.20 * soak, 0.39, 0.96);
    if (PALACE_GARDEN_INV > 0.0 && (part == 61.0 || part == 62.0)) {
        // Capillary moisture darkens the porous cast stone. It does not
        // form a specular film. Roll off the grit before the reflection
        // cutoff so dry footing and trim retain continuous diffuse light.
        let r = (*s).rough;
        (*s).rough = 0.65 + max(0.0, r - 0.65) * smoothstep(0.65, 0.77, r);
    }
    if (CINEMATIC_SURFACES) {
        // A shallow recessed bed changes light across opposite lips.
        // Use the same surveyed pitch and pixel coverage as the joint.
        // Filter out the bevel before it shrinks below a pixel.
        let signed_bed = fract((height - 0.85) / 1.8288 + 0.5) - 0.5;
        let bevel = joint * lm_fade(line_px, 0.075) * smoothstep(0.0, 0.003, bed);
        let up = vec3<f32>(0.0, 1.0, 0.0) - n * n.y;
        (*s).n = normalize((*s).n - up * (sign(signed_bed) * bevel * 0.51));
        // Mineral deposits dry pale at the top of the damp zone. Finer
        // grains collect in the lower flutes and below projecting trim.
        let rim = 4.0 * soak * (1.0 - soak) * vertical * smoothstep(-0.3, 0.54, grit + thread);
        let caught = vertical * clamp(0.58 * flute + 0.69 * foot + 0.46 * under, 0.0, 1.0);
        let crust = caught * smoothstep(0.22, 0.93, streak + 0.28 * thread + 0.25 * pits);
        (*s).albedo *= vec3<f32>(1.0) - vec3<f32>(0.11, 0.10, 0.08) * crust;
        (*s).albedo = mix((*s).albedo, vec3<f32>(0.50, 0.41, 0.30), rim * 0.10);
        // Keep porous footings above the glossy-reflection cutoff. Damp
        // pockets darken the base without reflecting the adjacent lawn.
        (*s).rough = clamp((*s).rough + 0.07 * crust + 0.05 * rim - 0.04 * soak, 0.65, 0.96);
        (*s).ao *= 1.0 - 0.07 * crust;
        // Short shrinkage fissures on weathered precast faces only. Leave
        // the granite courses, fluted drum joints and sheltered floors intact.
        let aged = smoothstep(0.09, 0.48, dirt + rim + crust) * vertical * lm_fade(px, 0.052);
        if (part == 61.0 && aged > 0.0) {
            // Anchor a tapered segment in a 76 x 56 cm patch. Bend it with
            // the existing aggregate so the fracture tracks the same pits.
            let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.x) > abs(n.z));
            let span = vec2<f32>(0.76, 0.56);
            let q = vec2<f32>(dot(p, axis), p.y) / span;
            let seed = lm_cell_hash(vec3<f32>(floor(q), axis.x));
            let local = (fract(q) - 0.5) * span;
            let end = abs(local.y + 0.14 * (seed - 0.5));
            let taper = 1.0 - smoothstep(0.04, 0.19, end);
            let slope = 1.36 * (fract(seed * 17.0) - 0.5);
            let across = axis + vec3<f32>(0.0, slope, 0.0);
            let tangent = across - n * dot(n, across);
            let d = (local.x + slope * local.y + 0.32 * (seed - 0.5) + 0.011 * grit + 0.0025 * tooth)
                / max(0.25, length(tangent));
            // Integrate the opening over the pixel. Opposing edges of the
            // groove lose their normal contrast sooner than the dark core.
            if (taper > 0.0 && abs(d) < 0.0006 + 0.5 * px) {
                let cut = aged * lm_lines(d, px, 2.0, 0.0012 * taper);
                let lip_weight = cut * lm_fade(px, 0.009) * clamp(d / 0.00055, -1.0, 1.0);
                (*s).n = normalize((*s).n - 0.32 * lip_weight * tangent);
                (*s).albedo *= 1.0 - 0.37 * cut;
                (*s).ao *= 1.0 - 0.29 * cut;
                (*s).rough = clamp((*s).rough + (0.10 - 0.14 * soak) * cut, 0.65, 0.96);
            }
        }
    }
    (*s).ao *= 1.0 - 0.32 * joint - 0.14 * pits - 0.18 * flute;
}
// sf:end
