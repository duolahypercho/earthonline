// Dedicated LOD0 Hero AAA Digital Human Skin, Anatomical Wrinkles, Living Imperfections,
// Teeth & Micro-Weave Cloth Shader (`people_hero.rs`).
//
// Prepended with `look_common.wgsl`, `sky_common.wgsl`, feature constants
// (`HF_HD_HEAD`, `HF_SSS`, `HF_EYES`, `HF_HAIR_HQ`, `HF_HERO_CAST`, `HF_WRINKLES`, `HF_FUR`),
// and `people_hero_common.wgsl`.
//
// v3 Micro-Detail Realism Layer (`--people-wrinkles` / `HF_WRINKLES`):
//  - True Diffuse-Only Separable SSSS + Unblurred 2-RT MRT Specular Split
//  - Universal 3D Bind-Space Head-Local Anatomical Wrinkle System projected onto
//    UV-seam-free world-space `(head_right, head_up)` basis:
//      1. Arched forehead horizontal expression creases (`age_wrinkle` + brow furrow)
//      2. Glabella ("11") frown furrows between brows
//      3. Periorbital crow's feet radial fan + fine under-eye lower-lid creases
//      4. Nasolabial folds & mature corner-mouth marionette lines (trough + pillow ridge)
//      5. High-frequency vertical lip micro-creases breaking moist lip gloss into wet ridges
//      6. Fine horizontal neck creases
//  - Living Skin Imperfections:
//      * Subtle 2-octave organic melanin mottling & pink dermal capillary grain (pre-SSSS)
//      * Sun-freckles scattered organically across nose bridge & upper cheeks (`HERO_IFLAG_FRECKLES`)
//      * Razor-sharp 2-octave pore micro-normal & pit-roughness sparkle (< 1.5 m, mip-faded > 2.5 m)
//  - Native 2K `h_hd_body_albedo` (`A` = 5-tap feathered exposed body-skin mask) +
//    `h_hd_body_normal` + 4-fabric `h_cloth_weave` (cotton, knit, denim, wool)

const HSKIN_MFP_MM: vec3<f32> = vec3<f32>(3.67, 1.37, 0.68);
const HSKIN_FEATURE_MM: f32 = 14.0;
const HSKIN_F0: f32 = 0.028;

@vertex
fn hero_skin_vs(
    @location(0) world_thick: vec4<f32>,
    @location(1) normal_root: vec4<f32>,
    @location(2) tangent_sign: vec4<f32>,
    @location(3) head_local_ao: vec4<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) packed_tag: u32,
    @location(6) hero_aux: u32,
) -> HeroVertOut {
    var out: HeroVertOut;
    out.clip = zstab_project(world_thick.xyz, hframe.view_proj, look.view_proj_rel, hframe.cam_pos.xyz, false, 8u, 0u);
    out.world_thick = world_thick;
    out.normal_root = normal_root;
    // The final byte also carries unclamped vertex AO on authored garments.
    // Interpolate it after skinning rather than reading a flat triangle value.
    if (hero_role_id(packed_tag) == HERO_ROLE_CLOTH) {
        out.normal_root.w = hero_strand_id(packed_tag);
    }
    out.tangent_sign = tangent_sign;
    out.head_local_ao = head_local_ao;
    out.uv = uv;
    out.packed_tag = packed_tag;
    out.hero_aux = hero_aux;
    return out;
}

// Smooth value noise for organic skin melanin/capillary mottling & non-uniform wrinkle drift.
fn hskin_vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hero_hash21(i);
    let b = hero_hash21(i + vec2<f32>(1.0, 0.0));
    let c = hero_hash21(i + vec2<f32>(0.0, 1.0));
    let d = hero_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Organic sun-freckle cellular density (returns [0..1] soft round freckle fleck intensity).
fn hskin_freckle_layer(p: vec2<f32>, radius: f32, prob: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let rx = hero_hash21(i + vec2<f32>(13.7, 5.3));
    let ry = hero_hash21(i + vec2<f32>(29.1, 41.9));
    let keep = hero_hash21(i + vec2<f32>(71.3, 19.7));
    if (keep > prob) {
        return 0.0;
    }
    let center = vec2<f32>(0.18 + 0.64 * rx, 0.18 + 0.64 * ry);
    let d = length(f - center);
    let sz = radius * (0.65 + 0.70 * hero_hash21(i + vec2<f32>(97.1, 3.1)));
    let dot_v = 1.0 - smoothstep(sz * 0.35, sz, d);
    return dot_v * (0.45 + 0.55 * hero_hash21(i + vec2<f32>(53.9, 88.1)));
}

// Single Gaussian skin-crease trough: returns (slope dH/dd, trough_depth [0..1]).
fn hskin_crease(d: f32, half_w: f32) -> vec2<f32> {
    let u = d / max(half_w, 1e-4);
    let g = exp(-u * u);
    // Trough H = -g -> derivative dH/dd = +2*u*g / half_w (normalized to unit peak slope ~0.858)
    let slope = clamp(1.16 * u * g, -1.0, 1.0);
    return vec2<f32>(slope, g);
}

// Jensen skin1 Gaussian wrap across the shadow terminator, its sigma narrowed with melanin.
fn hskin_terminator(nl: f32, sigma: vec3<f32>, melanin: f32) -> vec3<f32> {
    let sig = sigma * mix(1.0, 0.64, melanin);
    let d = asin(clamp(nl, -1.0, 1.0));
    let z = vec3<f32>(d) / sig;
    let cdf = 0.5 * (vec3<f32>(1.0) + tanh(0.7978846 * (z + 0.044715 * z * z * z)));
    let pdf = exp(-0.5 * z * z) * 0.3989423;
    // The blurred terminator alone, as the crowd's skin has it (agents_draw.wgsl `pp_terminator`):
    // a fixed red band on top of it (0.36 of the key in red at n.l ~ 0) burnt sunlit faces and
    // lamp-lit hands orange-red.
    return max(vec3<f32>(d) * cdf + sig * pdf - vec3<f32>(max(d, 0.0)), vec3<f32>(0.0));
}

// Warm subsurface-tinted anatomical cavity AO (nostrils, ear concha, under-lip, neck/collar):
// living flesh cavities bounce crimson-amber dermal scatter instead of dead muddy grey-black!
fn hskin_cavity_tint(ao: f32, melanin: f32) -> vec3<f32> {
    let a = clamp(ao, 0.08, 1.0);
    // A warm cast, not a red one (0.76 / 1.06 / 1.24 turned a 0.4 occlusion into a dark red ring).
    let exp_rgb = mix(vec3<f32>(0.90, 1.02, 1.08), vec3<f32>(0.93, 1.01, 1.05), melanin);
    return pow(vec3<f32>(a), exp_rgb);
}

// Cloth's grazing sheen for one light (before n.l and its strength): the Charlie sheen at
// roughness `alpha` with the Neubelt-Pettineo visibility, the eye's n.v held at 0.12 or more, as
// the crowd's cloth has it (agents_draw.wgsl `pp_charlie`). With the roughness squared and no
// floor on n.v, the lobe peaked hard at a jacket's silhouette and lit dark cloth grey.
fn hskin_cloth_sheen(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, alpha: f32) -> f32 {
    let h = normalize(l + v);
    let nh = clamp(dot(n, h), 0.0, 1.0);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 0.12);
    let sin2 = max(1.0 - nh * nh, 0.0);
    let inv = 1.0 / max(alpha, 0.05);
    let d = (2.0 + inv) * pow(sin2, 0.5 * inv) / (2.0 * HERO_PI);
    let vis = 1.0 / max(4.0 * (nl + nv - nl * nv), 1e-4);
    return d * vis;
}

// Beer-Lambert thin-feature backlit subsurface transmission (ears, nostrils, lips).
fn hskin_backlit(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, thickness: f32, albedo: vec3<f32>, melanin: f32) -> vec3<f32> {
    let thin = pow(clamp(1.0 - thickness, 0.0, 1.0), 1.40);
    if (thin <= 0.005) {
        return vec3<f32>(0.0);
    }
    let scatter_dir = normalize(l + n * 0.32);
    let forward = pow(clamp(dot(v, -scatter_dir), 0.0, 1.0), 2.6);
    let wrap_back = clamp(dot(-n, l) * 0.5 + 0.5, 0.0, 1.0);
    let atten = exp(-vec3<f32>(0.44, 2.05, 4.30) * (0.30 + 1.35 * thickness) * mix(1.0, 1.28, melanin));
    let lobe = (0.78 * forward + 0.22 * wrap_back * wrap_back) * thin;
    return atten * max(albedo, vec3<f32>(0.28, 0.10, 0.06)) * (lobe * 1.42);
}

fn hskin_sq(x: f32) -> f32 { return x * x; }

// Universal 3D head-local anatomical wrinkle system (`--people-wrinkles` / `HF_WRINKLES`).
// Returns vec3(grad_right, grad_up, cavity_ao) in head-aligned `(head_right, head_up)` basis
// (zero UV seams across nose/forehead/lips on all 115 Rocketbox avatars!).
fn hskin_anatomical_wrinkles(
    hl: vec3<f32>,
    age_scale: f32,
    brow_w: f32,
    smile_w: f32,
    scream_w: f32,
    lip_zone: f32,
    fade: f32,
    lip_fade: f32,
) -> vec3<f32> {
    let live_expr = max(brow_w, max(smile_w, scream_w));
    let wrk_on = HF_WRINKLES || (HF_NPC_REALISM && live_expr > 0.05);
    if (!wrk_on || fade <= 0.005) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let eff_age = select(0.0, age_scale, HF_WRINKLES);
    var g_xy = vec2<f32>(0.0); // x along +head_right (avatar left +X), y along +head_up (+Y)
    var cav = 1.0;

    let ax = abs(hl.x);
    let sx = select(-1.0, 1.0, hl.x >= 0.0);
    let hy = hl.y;
    let hz = hl.z;
    let front = smoothstep(-0.16, 0.06, hz);
    let drift = (hskin_vnoise2(hl.xy * 12.0 + vec2<f32>(3.1, 7.4)) - 0.5) * 0.014;

    // 1. Forehead Horizontal Expression Creases (4 organic arched frontalis lines)
    let fh_env = exp(-hskin_sq(ax / 0.30) - hskin_sq((hy - 0.265) / 0.135)) * front;
    let fh_drive = select(0.24 * eff_age + 0.68 * brow_w, 0.24 * eff_age + 0.74 * brow_w + 0.28 * scream_w, HF_NPC_REALISM);
    let fh_amp = clamp(fh_drive, 0.0, select(1.15, 1.32, HF_NPC_REALISM)) * fh_env * fade;
    if (fh_amp > 0.005) {
        let arch = 0.020 * exp(-hskin_sq((ax - 0.145) / 0.11));
        let y_a = hy - arch + drift;
        let c0 = hskin_crease(y_a - 0.178, 0.0085);
        let c1 = hskin_crease(y_a - 0.226, 0.0090);
        let c2 = hskin_crease(y_a - 0.276, 0.0092);
        let c3 = hskin_crease(y_a - 0.326, 0.0088);
        let s_y = c0.x * 0.78 + c1.x + c2.x * 0.96 + c3.x * 0.72;
        let d_y = clamp(c0.y * 0.78 + c1.y + c2.y * 0.96 + c3.y * 0.72, 0.0, 1.0);
        g_xy.y = g_xy.y + s_y * (0.42 * fh_amp);
        cav = cav * mix(1.0, 0.80, d_y * clamp(fh_amp * 0.85, 0.0, 1.0));
    }

    // 2. Glabella ("11") Vertical Frown Furrows between Eyebrows
    let glab_env = exp(-hskin_sq(ax / 0.088) - hskin_sq((hy - 0.095) / 0.068)) * smoothstep(0.0, 0.12, hz);
    let glab_drive = select(0.26 * eff_age + 0.90 * brow_w, 0.26 * eff_age + 0.96 * brow_w + 0.42 * scream_w, HF_NPC_REALISM);
    let glab_amp = clamp(glab_drive, 0.0, select(1.25, 1.42, HF_NPC_REALISM)) * glab_env * fade;
    if (glab_amp > 0.005) {
        let xc = ax - 0.11 * (hy - 0.095) + drift * 0.4;
        let g0 = hskin_crease(xc - 0.036, 0.0075);
        let g1 = hskin_crease(xc - 0.066, 0.0070);
        let s_x = (g0.x + g1.x * 0.65) * sx;
        let d_x = clamp(g0.y + g1.y * 0.65, 0.0, 1.0);
        g_xy.x = g_xy.x + s_x * (0.48 * glab_amp);
        cav = cav * mix(1.0, 0.76, d_x * clamp(glab_amp * 0.90, 0.0, 1.0));
    }

    // 3. Periorbital Crow's Feet Radial Fan + Fine Under-Eye Lower-Lid Creases
    let eye_outer_x = ax - 0.215;
    let eye_outer_y = hy - 0.004;
    let crow_env = smoothstep(-0.005, 0.025, eye_outer_x) * smoothstep(0.125, 0.075, eye_outer_x)
        * exp(-hskin_sq(eye_outer_y / 0.062)) * smoothstep(-0.14, 0.05, hz);
    let crow_drive = select(0.32 * eff_age + 0.66 * smile_w, 0.32 * eff_age + 0.72 * smile_w + 0.34 * scream_w, HF_NPC_REALISM);
    let crow_amp = clamp(crow_drive, 0.0, select(1.15, 1.28, HF_NPC_REALISM)) * crow_env * fade;
    if (crow_amp > 0.005) {
        let ang = atan2(eye_outer_y, max(eye_outer_x, 0.015));
        let f0 = hskin_crease(ang + 0.36 + drift * 2.5, 0.115);
        let f1 = hskin_crease(ang - 0.02 + drift * 2.5, 0.110);
        let f2 = hskin_crease(ang - 0.40 + drift * 2.5, 0.115);
        let fs = f0.x * 0.85 + f1.x + f2.x * 0.85;
        let fd = clamp(f0.y * 0.85 + f1.y + f2.y * 0.85, 0.0, 1.0);
        let t_dir = normalize(vec2<f32>(-eye_outer_y * sx, max(eye_outer_x, 0.005)));
        g_xy = g_xy + t_dir * (fs * 0.36 * crow_amp);
        cav = cav * mix(1.0, 0.82, fd * clamp(crow_amp * 0.80, 0.0, 1.0));
    }

    // Fine lower-eyelid / orbital-rim under-eye creases
    let ueye_env = exp(-hskin_sq((ax - 0.145) / 0.088)) * smoothstep(-0.025, -0.048, hy)
        * smoothstep(-0.125, -0.075, hy) * smoothstep(0.0, 0.12, hz);
    let ueye_amp = clamp(0.28 * eff_age + 0.38 * smile_w, 0.0, 1.0) * ueye_env * fade;
    if (ueye_amp > 0.005) {
        let r_u = length(vec2<f32>((ax - 0.145) * 0.78, (hy + 0.022) * 1.45)) + drift * 0.35;
        let u0 = hskin_crease(r_u - 0.068, 0.0095);
        let u1 = hskin_crease(r_u - 0.098, 0.0105);
        let us = u0.x + u1.x * 0.72;
        let ud = clamp(u0.y + u1.y * 0.72, 0.0, 1.0);
        g_xy.y = g_xy.y - us * (0.30 * ueye_amp);
        cav = cav * mix(1.0, 0.84, ud * clamp(ueye_amp * 0.80, 0.0, 1.0));
    }

    // 4. Nasolabial Folds & Mature Corner-Mouth Marionette Lines (trough + outer cheek pillow catch!)
    let nl_t = clamp((-0.148 - hy) / 0.175, 0.0, 1.0);
    let nl_env = smoothstep(-0.132, -0.168, hy) * smoothstep(-0.355, -0.295, hy) * smoothstep(0.0, 0.12, hz);
    let nl_drive = select(0.40 * eff_age + 0.56 * smile_w, 0.40 * eff_age + max(0.62 * smile_w, 0.78 * scream_w), HF_NPC_REALISM);
    let nl_amp = clamp(nl_drive, 0.0, select(1.20, 1.38, HF_NPC_REALISM)) * nl_env * fade;
    if (nl_amp > 0.005) {
        let x_fold = mix(0.078, 0.156, pow(max(nl_t, 1e-4), 0.86)) + drift * 0.5;
        let d_nl = ax - x_fold;
        let c_nl = hskin_crease(d_nl, 0.0165);
        let nl_dir = normalize(vec2<f32>(0.90 * sx, 0.44));
        g_xy = g_xy + nl_dir * (c_nl.x * 0.52 * nl_amp);
        cav = cav * mix(1.0, 0.76, c_nl.y * clamp(nl_amp * 0.85, 0.0, 1.0));
    }

    // (`--npc-realism`) Dynamic nose-bridge bunny creases during brawl snarl / fear grimace / scream.
    if (HF_NPC_REALISM && scream_w > 0.10) {
        let bn_env = exp(-hskin_sq(ax / 0.075) - hskin_sq((hy + 0.045) / 0.055)) * smoothstep(0.02, 0.14, hz);
        let bn_amp = clamp(scream_w * 0.85, 0.0, 1.0) * bn_env * fade;
        if (bn_amp > 0.005) {
            let y_b = hy - 0.18 * ax + drift * 0.4;
            let b0 = hskin_crease(y_b + 0.028, 0.0072);
            let b1 = hskin_crease(y_b + 0.056, 0.0075);
            g_xy.y = g_xy.y + (b0.x + b1.x * 0.82) * (0.34 * bn_amp);
            cav = cav * mix(1.0, 0.82, clamp(b0.y + b1.y * 0.82, 0.0, 1.0) * bn_amp);
        }
    }

    // Mature corner-mouth marionette fold (subtle, primarily age_scale > 0.5)
    let mar_env = smoothstep(-0.290, -0.325, hy) * smoothstep(-0.455, -0.390, hy) * smoothstep(-0.02, 0.10, hz);
    let mar_amp = clamp((eff_age - 0.35) * 0.65, 0.0, 0.80) * mar_env * fade;
    if (mar_amp > 0.005) {
        let d_mar = ax - (0.142 + (-0.31 - hy) * 0.12) + drift * 0.4;
        let c_mar = hskin_crease(d_mar, 0.015);
        g_xy.x = g_xy.x + c_mar.x * sx * (0.34 * mar_amp);
        cav = cav * mix(1.0, 0.82, c_mar.y * mar_amp);
    }

    // 5. Delicate Vertical Lip Micro-Creases (strictly confined inside vermilion lips — ZERO chin/philtrum bleed!)
    if (HF_WRINKLES && lip_zone > 0.01 && lip_fade > 0.01) {
        let l_phase = hl.x * 480.0 + sin(hl.y * 130.0 + hl.x * 58.0) * 0.70;
        let l_sub = hl.x * 820.0 - cos(hl.y * 95.0) * 0.55;
        let l_slope = cos(l_phase) * 0.65 + cos(l_sub) * 0.35;
        let l_trough = clamp(0.5 - 0.32 * sin(l_phase) - 0.18 * sin(l_sub), 0.0, 1.0);
        let l_str = lip_zone * lip_fade;
        g_xy.x = g_xy.x + l_slope * (0.16 * l_str);
        cav = cav * mix(1.0, 0.92, l_trough * l_str * 0.72);
    }

    // 6. Fine Horizontal Neck Creases (below jaw/chin)
    let neck_env = smoothstep(-0.46, -0.56, hy) * smoothstep(-1.05, -0.82, hy)
        * exp(-hskin_sq(ax / 0.28)) * smoothstep(-0.22, 0.04, hz);
    let neck_amp = clamp(0.30 * eff_age, 0.0, 0.85) * neck_env * fade;
    if (neck_amp > 0.005) {
        let y_n = hy + 0.024 * ax * ax + drift * 0.6;
        let n0 = hskin_crease(y_n + 0.59, 0.011);
        let n1 = hskin_crease(y_n + 0.72, 0.012);
        let n2 = hskin_crease(y_n + 0.86, 0.012);
        let ns = n0.x + n1.x * 0.90 + n2.x * 0.75;
        let nd = clamp(n0.y + n1.y * 0.90 + n2.y * 0.75, 0.0, 1.0);
        g_xy.y = g_xy.y + ns * (0.34 * neck_amp);
        cav = cav * mix(1.0, 0.84, nd * neck_amp);
    }

    return vec3<f32>(g_xy, cav);
}

// The street round a hero's feet lighting them from below (precomputed once per active hero
// in `people_hero_ground_bounce.wgsl` -> `h_ground_bounce[slot]`, bit-identical to the 6-tap
// 0.9 m ring around `inst.pos_scale.xyz`), scaled per pixel by `(0.5 - 0.5 * n.y)`.
fn hskin_ground_bounce(slot: u32, n: vec3<f32>) -> vec3<f32> {
    if (look.ao_params.x < 0.5) {
        return vec3<f32>(0.0);
    }
    let lower = 0.5 - 0.5 * n.y;
    if (lower <= 0.02 || slot >= arrayLength(&h_ground_bounce)) {
        return vec3<f32>(0.0);
    }
    return h_ground_bounce[slot].rgb * lower;
}

// Resolved surface material state shared between diffuse, specular, and SSSS mask passes.
struct HeroSkinSample {
    profile_skin: bool,
    portrait_folds: vec2<f32>,
    profile_transmission: vec3<f32>,
    skin_f0: f32,
    albedo: vec3<f32>,
    n_diff: vec3<f32>,
    n_spec: vec3<f32>,
    ng_world: vec3<f32>,
    rough_broad: f32,
    rough_sharp: f32,
    sharp_w: f32,
    metal: f32,
    ao: f32,
    pore_cav: f32,
    ridge_mask: f32,
    melanin: f32,
    mouth_spec_damp: f32,
    mouth_env_damp: f32,
    role: u32,
    is_skin: bool,
    generated_eye: bool,
    is_cloth: bool,
    collection_surface: bool,
    is_dna: bool,
    thickness: f32,
    vellus_mask: f32,
    sheen_str: f32,
    sheen_rough: f32,
    cloth_trans: f32,
    rain_droplet: f32,
    sss_strength: f32,
    body_skin_mask: f32,
    alpha: f32,
    flush_scatter: f32,
    sole_env_damp: f32,
};

fn hskin_resolve(in: HeroVertOut, duvx: vec2<f32>, duvy: vec2<f32>, is_front: bool, for_sss_mask: bool, sky_seal: f32) -> HeroSkinSample {
    let pixel_span = vec2<f32>(length(dpdx(in.world_thick.xyz)), length(dpdy(in.world_thick.xyz)));
    let mat = h_materials[hero_mat_id(in.packed_tag)];
    let vflags = hero_vflags(in.packed_tag);
    let hd_layer = hero_hd_layer(in.hero_aux);
    let slot = hero_slot(in.hero_aux);
    let inst = h_instances[slot];
    let iflags = inst.rig_info.w;

    var out: HeroSkinSample;
    out.albedo = mat.base.rgb;
    out.skin_f0 = HSKIN_F0;
    out.rough_broad = clamp(mat.params.x, 0.06, 1.0);
    out.rough_sharp = 0.28;
    out.sharp_w = 0.0;
    out.metal = clamp(mat.params.y, 0.0, 1.0);
    out.ao = 1.0;
    out.pore_cav = 1.0;
    out.ridge_mask = 1.0;
    out.melanin = 0.25;
    out.mouth_spec_damp = 1.0;
    out.mouth_env_damp = 1.0;
    out.alpha = mat.base.a;
    out.vellus_mask = 0.0;
    out.sheen_str = 0.0;
    out.sheen_rough = 0.72;
    out.cloth_trans = 0.0;
    out.rain_droplet = 0.0;
    out.sss_strength = 0.0;
    out.body_skin_mask = 1.0;
    out.is_dna = false;
    out.flush_scatter = 0.0;
    out.sole_env_damp = 1.0;

    let generated = HF_PORTRAIT && (inst.rig_info.y & HERO_JOB_CLOSEUP) != 0u;
    out.generated_eye = false;
    var surface_diffusion = 1.0;
    var generated_oil = 0.0;
    var generated_roughness = 0.0;
    let local = in.head_local_ao.xyz * 0.22 + vec3f(0.0, 1.60, 0.04);
    let local_dx = dpdx(local);
    let local_dy = dpdy(local);
    let world_dx = dpdx(in.world_thick.xyz);
    let world_dy = dpdy(in.world_thick.xyz);
    let generated_footprint = max(length(local_dx), length(local_dy));
    var role = hero_role_id(in.packed_tag);
    if (role == HERO_ROLE_UNKNOWN) {
        role = (mat.flags >> HERO_M_ROLE_SHIFT) & 15u;
    }

    let v = normalize(hframe.cam_pos.xyz - in.world_thick.xyz);
    var ng = normalize(in.normal_root.xyz);
    // Only invert geometric normal on genuinely back-facing double-sided triangles (e.g. inner collar flap);
    // on front-facing grazing silhouettes (jawline, rolled collar rim, curved shoulder), smooth vertex
    // normals dipping slightly past 90° MUST clamp toward `v` rather than flipping 180° into the mesh!
    if (!is_front) {
        ng = -ng;
    }
    let ng_v = dot(ng, v);
    if (ng_v < 0.05) {
        ng = normalize(ng + v * (0.05 - ng_v));
    }
    out.ng_world = ng;
    let curvature = max(length(dpdx(ng)), length(dpdy(ng)));

    // Smooth orthonormal vertex-tangent TBN from compute skinning (zero dpdx face seams).
    var t_vec = in.tangent_sign.xyz - ng * dot(in.tangent_sign.xyz, ng);
    if (dot(t_vec, t_vec) > 1e-8) {
        t_vec = normalize(t_vec);
    } else {
        let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(ng.y) > 0.92);
        t_vec = normalize(cross(up, ng));
    }
    let b_vec = cross(ng, t_vec) * in.tangent_sign.w;

    // World-space anatomical head-aligned tangent basis `(head_right, head_up)` for UV-seam-free wrinkles!
    let up_proj = vec3<f32>(0.0, 1.0, 0.0) - ng * ng.y;
    let head_up = select(vec3<f32>(0.0, 0.0, 1.0), normalize(up_proj), dot(up_proj, up_proj) > 1e-4);
    let head_right = normalize(cross(head_up, ng));

    let is_human_dna = HF_HUMAN_DNA && (iflags & HERO_IFLAG_HUMAN_DNA) != 0u;
    var nt = vec3<f32>(0.0, 0.0, 1.0);
    let use_hd_body = (HF_HD_HEAD || HF_HUMAN_DNA) && (vflags & HERO_VF_HD_BODY) != 0u
        && hd_layer < textureNumLayers(h_hd_body_albedo)
        && textureDimensions(h_hd_body_albedo).x > 1u;
    // Skip `h_hd_albedo` (4K face skin!) on Unified DNA teeth (`prim 5`) so incisors stay clean ivory enamel!
    let use_hd_head = (HF_HD_HEAD || HF_HUMAN_DNA) && !use_hd_body
        && !(is_human_dna && role == HERO_ROLE_TEETH)
        && (vflags & HERO_VF_HD_UV) != 0u
        && hd_layer < textureNumLayers(h_hd_albedo)
        && textureDimensions(h_hd_albedo).x > 1u;

    // A matched face shares pore and optical charts with its source.
    // Its original albedo still occupies a 1K tile of the full-size page.
    let reference = inst.rig_info.z >> 16u;
    let resident_skin = use_hd_head && hero_is_portrait(inst.rig_info.y) && role == HERO_ROLE_FACE_SKIN
        && reference != 0u && reference <= textureNumLayers(h_hd_normal)
        && abs(in.world_thick.w * 255.0 - 158.0) < 0.5;
    let surface_uv = select(in.uv, fract(in.uv * 4.0), resident_skin);
    let surface_layer = select(i32(hd_layer), i32(reference) - 1, resident_skin);
    let surface_dx = duvx * select(1.0, 4.0, resident_skin);
    let surface_dy = duvy * select(1.0, 4.0, resident_skin);
    var collar_ao = 1.0;
    var head_alpha = 0.0;

    // Collection cloth (EOH1 0x59) occupies the lower row of the eye/body
    // page. The two halves retain separate source UVs and tangent bases.
    let collection_page = use_hd_body && (vflags & HERO_VF_HD_UV) != 0u
        && (mat.flags & HERO_M_ATLAS) != 0u && ((mat.flags >> 27u) & 15u) != 0u;
    let cloth_page = collection_page && role == HERO_ROLE_CLOTH;
    let oral_page = collection_page && role == HERO_ROLE_TEETH;
    let shorts = in.world_thick.w >= 0.5; // attrs.x = 127 shirt, 128 shorts
    var oral_mask = vec4<f32>(0.0);
    var enamel = 0.0;
    if (collection_page && role == HERO_ROLE_BODY_SKIN) {
        // Body chart 1002 remapped to [0,1] by the cooker.
        let pad = 0.5 / f32(textureDimensions(h_hd_body_albedo).x);
        let uv = vec2<f32>(0.0, 0.25) + clamp(in.uv * 0.25, vec2<f32>(pad), vec2<f32>(0.25 - pad));
        let dx = duvx * 0.25;
        let dy = duvy * 0.25;
        let alb = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv, i32(hd_layer), dx, dy);
        let xy = textureSampleGrad(h_hd_body_normal, h_samp_clamp, uv, i32(hd_layer), dx, dy).xy * 2.0 - 1.0;
        nt = vec3<f32>(xy, sqrt(max(1.0 - dot(xy, xy), 0.0)));
        out.albedo = alb.rgb;
        out.rough_broad = clamp(alb.a, 0.20, 0.92);
        out.alpha = 1.0;
    } else if (oral_page) {
        // Source dental UVs. The upper tile holds pigment and enamel mask,
        // the lower holds roughness, tissue, incisal edge and cavity.
        let pad = 0.5 / f32(textureDimensions(h_hd_body_albedo).x);
        let uv = vec2<f32>(0.25, 0.0) + clamp(in.uv * 0.25, vec2<f32>(pad), vec2<f32>(0.25 - pad));
        let dx = duvx * 0.25;
        let dy = duvy * 0.25;
        let alb = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv, i32(hd_layer), dx, dy);
        oral_mask = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv + vec2<f32>(0.0, 0.25), i32(hd_layer), dx, dy);
        let xy = textureSampleGrad(h_hd_body_normal, h_samp_clamp, uv, i32(hd_layer), dx, dy).xy * 2.0 - 1.0;
        nt = vec3<f32>(xy, sqrt(max(1.0 - dot(xy, xy), 0.0)));
        enamel = alb.a;
        out.body_skin_mask = 0.0;
        out.albedo = alb.rgb;
        out.alpha = 1.0;
        out.metal = 0.0;
    } else if (cloth_page) {
        if (for_sss_mask) {
            out.is_skin = false;
            return out;
        }
        let size = f32(textureDimensions(h_hd_body_albedo).x);
        let grad_x = duvx * 0.5;
        let grad_y = duvy * 0.5;
        let footprint = max(length(grad_x), length(grad_y));
        let pad = min(0.25, max(0.5 / size, footprint));
        let origin = vec2<f32>(select(0.0, 0.5, shorts), 0.5);
        let uv = origin + clamp(0.5 * in.uv, vec2<f32>(pad), vec2<f32>(0.5 - pad));
        let alb = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv, i32(hd_layer), grad_x, grad_y);
        let xy = textureSampleGrad(h_hd_body_normal, h_samp_clamp, uv, i32(hd_layer), grad_x, grad_y).xy * 2.0 - 1.0;
        nt = vec3<f32>(xy, sqrt(max(1.0 - dot(xy, xy), 0.0)));
        out.body_skin_mask = 0.0;
        out.albedo = alb.rgb;
        out.rough_broad = clamp(alb.a, 0.06, 1.0);
        out.alpha = 1.0;
        out.metal = 0.0;
    } else if (use_hd_body) {
        let alb = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy);
        let skin_mask = clamp(alb.a, 0.0, 1.0);
        if (for_sss_mask && skin_mask <= 0.50) {
            out.is_skin = false;
            return out;
        }
        out.body_skin_mask = skin_mask;
        // Soften normal-map & dark-border albedo spikes strictly along the collar-to-neck transition band
        // so pink/light shirt collars meet neck skin seamlessly with ZERO 2-px jagged black stair-step edge!
        let seam_band = smoothstep(0.18, 0.50, skin_mask) * (1.0 - smoothstep(0.50, 0.86, skin_mask));
        let nxy_raw = textureSampleGrad(h_hd_body_normal, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy).xy * 2.0 - 1.0;
        let nxy = nxy_raw * mix(1.0, 0.35, seam_band);
        nt = vec3<f32>(nxy, sqrt(max(1.0 - dot(nxy, nxy), 0.04)));
        let seam_floor = mix(vec3<f32>(0.08, 0.055, 0.05), vec3<f32>(0.14, 0.09, 0.075), skin_mask);
        out.albedo = mix(alb.rgb, max(alb.rgb, seam_floor), seam_band * 0.85);
        out.alpha = 1.0;
        let under_hem = smoothstep(0.70, 0.90, skin_mask) * (1.0 - smoothstep(0.90, 0.99, skin_mask));
        collar_ao = mix(1.0, 0.92, under_hem);
        if (skin_mask > 0.50) {
            role = HERO_ROLE_BODY_SKIN;
            out.rough_broad = 0.52;
        } else {
            if (role == HERO_ROLE_BODY_SKIN || role == HERO_ROLE_UNKNOWN) {
                role = HERO_ROLE_CLOTH;
            }
            out.rough_broad = 0.84;
        }
    } else if (use_hd_head) {
        let alb = textureSampleGrad(h_hd_albedo, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy);
        head_alpha = alb.a;
        let nxy = textureSampleGrad(h_hd_normal, h_samp_clamp, surface_uv, surface_layer, surface_dx, surface_dy).xy * 2.0 - 1.0;
        nt = vec3<f32>(nxy, sqrt(max(1.0 - dot(nxy, nxy), 0.04)));
        out.albedo = alb.rgb;
        if (resident_skin) {
            // Reuse local detail from the measured chart while keeping the
            // undertone and value of each fitted face's own albedo.
            let fine = textureSampleGrad(h_hd_albedo, h_samp_clamp, surface_uv, surface_layer, surface_dx, surface_dy);
            let broad = textureSampleLevel(h_hd_albedo, h_samp_clamp, surface_uv, surface_layer, 6.0);
            // Limit the denominator only near black. Adding a constant to
            // both signals suppresses the measured contrast of the darker
            // source chart, especially in the green and blue channels.
            let delta = (fine.rgb - broad.rgb) / max(broad.rgb, vec3f(0.035));
            let modulation = clamp(delta, vec3f(-0.55), vec3f(0.73));
            let weight = 1.0 - smoothstep(0.005, 0.018, max(length(surface_dx), length(surface_dy)));
            out.albedo = min(out.albedo * (1.0 + modulation * weight), vec3f(1.0));
            head_alpha = fine.a;
        }
        out.alpha = 1.0;
        out.rough_broad = mix(0.38, 0.56, clamp(alb.a, 0.0, 1.0));
        if (role == HERO_ROLE_UNKNOWN) {
            role = HERO_ROLE_FACE_SKIN;
        }
    } else if ((mat.flags & HERO_M_ATLAS) != 0u) {
        let layer = max(mat.layer, 0);
        let alb = textureSampleGrad(h_atlas_albedo, h_samp_clamp, in.uv, layer, duvx, duvy);
        let orm = textureSampleGrad(h_atlas_orm, h_samp_clamp, in.uv, layer, duvx, duvy);
        let nxy = textureSampleGrad(h_atlas_normal, h_samp_clamp, in.uv, layer, duvx, duvy).xy * 2.0 - 1.0;
        nt = vec3<f32>(nxy, sqrt(max(1.0 - dot(nxy, nxy), 0.04)));
        out.albedo = alb.rgb;
        if (role == HERO_ROLE_CLOTH) {
            out.albedo = hero_cloth_color(alb.rgb, slot, in.uv,
                in.head_local_ao.xyz, distance(in.world_thick.xyz, hframe.cam_pos.xyz), mat.flags);
        }
        out.alpha = alb.a;
        out.ao = orm.r;
        out.rough_broad = orm.g;
        out.metal = orm.b;
        if (generated && role == HERO_ROLE_FACE_SKIN) {
            let start = i32(mat.params.w);
            if (generated_atlas(in.uv)) {
                let tile = generated_head_tile(in.uv, start + i32(mat.params.z), duvx, duvy);
                out.albedo = textureSampleLevel(h_atlas_albedo, h_samp_clamp, tile.uv, tile.layer, tile.lod).rgb;
                let xy = textureSampleLevel(h_atlas_normal, h_samp_clamp, tile.uv, tile.layer, tile.lod).xy * 2.0 - 1.0;
                nt = vec3f(xy, sqrt(max(0.04, 1.0 - dot(xy, xy))));
                generated_roughness = textureSampleLevel(h_atlas_orm, h_samp_clamp, tile.uv, tile.layer, tile.lod).g;
            } else if (generated_face(in.uv) || generated_lips(in.uv)) {
                let pigment = complexion(local, out.albedo, start, generated_footprint, true, mat.params.y);
                if (generated_face(in.uv)) {
                    out.albedo = pigment * face_tone(local, generated_footprint, 0u, true, true);
                } else {
                    out.albedo = pigment;
                }
                let relief = face_relief(local, start, generated_footprint, ng, v, world_dx, world_dy, local_dx, local_dy);
                nt = vec3f(dot(relief.xyz, t_vec), -dot(relief.xyz, b_vec), dot(relief.xyz, ng));
                generated_oil = relief.w;
            } else if (local.y < 1.42) {
                // Hands and arms share the original face swatch but carry body skin.
                role = HERO_ROLE_BODY_SKIN;
            }
        }
        if (generated && HF_EYES && role == HERO_ROLE_GEAR) {
            let tissue = in.uv.x > 0.25 && in.uv.x < 0.5 && in.uv.y > 0.25 && in.uv.y < 0.5;
            let iris = in.uv.x > 0.5 && in.uv.y > 0.5 && in.uv.y < 0.75;
            if (tissue || iris) {
                // These vertices carry a swatch per connected piece. Rebuild
                // the opening in bind space so the shadow crosses those seams.
                out.generated_eye = true;
                out.skin_f0 = 0.020;
                let side = sign(local.x);
                let u = clamp((abs(local.x) - mat.base.x) / mat.base.y, -1.0, 1.0);
                let lid = fitted_lids(u, side, mat.base.w);
                let blink = select(0.0, saturate(hero_morph_w(slot, select(24u, 23u, side > 0.0))), HF_MORPHS);
                let seam = lid.x - vec2f(0.00109, 0.00081) * lid.w;
                let margins = mix(lid.yz, seam, blink);
                let upper = 1.0 - smoothstep(0.0, 0.0055, margins.x - local.y);
                let lower = 1.0 - smoothstep(0.0, 0.0030, local.y - margins.y);
                let corner = smoothstep(0.52, 0.96, abs(u));
                let exposure = 1.0 - 0.55 * upper - 0.18 * lower - 0.15 * corner;
                out.mouth_spec_damp = exposure;
                out.mouth_env_damp = exposure;
                if (iris) {
                    // The eye joint rotates this whole cap. Recover the continuous
                    // coordinates used by iris_uv from the neutral position. The
                    // 64 px tile spans 16 mm with a 5.75 mm limbus.
                    let span = select(14.85, 15.15, mat.base.w > 1.0);
                    let xy = vec2f((local.x - side * mat.base.x) * span / mat.base.y + side * 0.60,
                                   (local.y - 1.65824) * 1000.0);
                    let radius = length(xy);
                    let dilation = saturate(inst.physiology.y);
                    let pupil = mix(1.38, 2.30, dilation);
                    // Stretch the stroma between the live pupil and the fixed
                    // limbus. Keep the inner ring and its pigment on the iris.
                    let t = saturate((radius - pupil) / (5.75 - pupil));
                    let sample_r = mix(1.85, 5.75, t);
                    let uv = vec2f(select(0.625, 0.875, side > 0.0), 0.625)
                        + xy * (sample_r / (64.0 * max(radius, 0.001)));
                    let pixel = max(0.12, 1000.0 * generated_footprint);
                    let lod = clamp(log2(pixel * 4.0), 0.0, 3.0);
                    let pigment = textureSampleLevel(h_atlas_albedo, h_samp_clamp, uv, layer, lod).rgb;
                    let stroma = smoothstep(0.0, 0.14, t) * (1.0 - smoothstep(0.76, 1.0, t));
                    let edge = smoothstep(pupil - 0.5 * pixel, pupil + 0.5 * pixel, radius);
                    out.albedo = mix(vec3f(0.003, 0.0025, 0.002), pigment * (1.0 + 0.32 * stroma), edge);
                    out.albedo *= 1.0 - 0.46 * upper - 0.08 * lower;
                    // Filter the wet interface over the projected 8.5 mm
                    // spherical cap. GGX takes perceptual roughness.
                    let slope = pixel / 8.5;
                    out.rough_broad = clamp(sqrt(sqrt(0.000024 + slope * slope / 12.0)), 0.07, 0.30);
                } else if (orm.g > 0.37) {
                    // The original white uses nine constant swatches. Integrate
                    // the same scleral pigment continuously beneath the lids.
                    let white = vec3f(0.342, 0.316, 0.275);
                    let rose = vec3f(0.264, 0.079, 0.059);
                    let blush = pow(max(-u, 0.0), 5.0);
                    out.albedo = mix(white, rose, blush);
                    // The orbital rim blocks the direct, clustered and indirect
                    // terms. The ambient channel also reaches the separate sky fill.
                    out.pore_cav = 1.0 - 0.62 * upper - 0.23 * lower - 0.14 * corner;
                    out.ao = exposure;
                    out.rough_broad = 0.29 + 0.05 * corner;
                } else {
                    // Keep the red caruncle separate from the thin tear line.
                    out.rough_broad = clamp(orm.g + 0.08, 0.16, 0.30);
                }
            }
        }
        if (role == HERO_ROLE_UNKNOWN) {
            role = hero_fallback_role(orm.g);
        }
    }

    let is_face_or_lip = role == HERO_ROLE_FACE_SKIN || role == HERO_ROLE_LIPS;
    let baked_cav = hskin_fill_visibility(in.head_local_ao.w, is_face_or_lip);
    out.ao = clamp(out.ao * baked_cav * collar_ao, select(0.42, 0.36, is_face_or_lip), 1.0);

    if (cloth_page) {
        out.ao = in.normal_root.w;
    }
    let dist = length(in.world_thick.xyz - hframe.cam_pos.xyz);
    let local_h = in.world_thick.y - inst.pos_scale.y;
    let rain_wet = hero_effective_wetness(inst, sky_seal);
    let sweat_exert = hero_sweat_exertion(inst);
    let up_expo = smoothstep(-0.15, 0.55, ng.y);
    let mouth_open = hero_mouth_open_weight(slot, iflags);

    let is_face = role == HERO_ROLE_FACE_SKIN;
    let is_lips = role == HERO_ROLE_LIPS;
    let is_body = role == HERO_ROLE_BODY_SKIN;
    let is_skin = is_face || is_lips || is_body;
    out.role = role;
    out.is_skin = is_skin;
    if (for_sss_mask && !is_skin) {
        return out;
    }
    out.is_cloth = role == HERO_ROLE_CLOTH;
    out.is_dna = is_human_dna;
    out.profile_skin = false;
    out.portrait_folds = vec2<f32>(0.0);
    out.profile_transmission = vec3<f32>(0.0);
    out.thickness = clamp(in.world_thick.w, 0.04, 1.0);

    // A dedicated head with an explicit skin role can use the same three
    // skin channels without requiring a separate DNA skeleton or body.
    let mapped_skin = use_hd_head && (mat.flags & HERO_M_ATLAS) != 0u && ((mat.flags >> 27u) & 15u) != 0u;
    let mapped_body = is_body && (mat.flags & HERO_M_ATLAS) != 0u && ((mat.flags >> HERO_M_ROLE_SHIFT) & 15u) == HERO_ROLE_BODY_SKIN;
    out.collection_surface = cloth_page || (is_skin && mapped_skin) || mapped_body;
    if (hero_is_portrait(inst.rig_info.y) && (mapped_body || (mapped_skin && is_skin))) {
        // Keep the same pigment on both sides of the neck. The neutral
        // component retains luminance and prevents the red transmission
        // lobe and blood perfusion from saturating sunlit skin together.
        out.albedo = mix(out.albedo, vec3<f32>(lk_luma(out.albedo)), 0.159);
    }
    if (mapped_body) {
        // No tiled face pores on a hand or leg. Filter the authored normal
        // for diffuse light, retaining its higher frequencies for specular.
        let detail = t_vec * nt.x - b_vec * nt.y;
        out.n_diff = normalize(ng + detail * 0.52);
        out.n_spec = normalize(ng * max(nt.z, 0.18) + detail);
        out.melanin = hero_skin_melanin(iflags, out.albedo);
        out.thickness = max(out.thickness, 0.86);
        let body_rain_w = select(
            rain_wet * mix(0.30, 0.75, up_expo),
            hero_rain_height_grade(rain_wet, local_h, inst.pos_scale.w, ng.y, out.ao),
            HF_NPC_REALISM,
        );
        out.rough_broad = mix(out.rough_broad, 0.28, body_rain_w);
        if (hero_is_portrait(inst.rig_info.y)) {
            out.rough_broad = mix(max(out.rough_broad, 0.588), out.rough_broad, rain_wet);
        }
        out.rough_sharp = 0.62 * out.rough_broad;
        out.sharp_w = 0.07;
        if (hero_is_portrait(inst.rig_info.y)) {
            // Glabrous limbs and hands lack the face's oily central zone.
            // Stable pigment variation breaks up long uniform highlights.
            let p = in.head_local_ao.xyz;
            let plane = p.xy + vec2<f32>(0.59, 0.73) * p.z;
            let mottling = hskin_vnoise2(plane * 14.0) - 0.5;
            let fine = hskin_vnoise2(plane * 46.0) - 0.5;
            let dry = 1.0 - rain_wet;
            out.albedo *= 1.0 + mottling * vec3<f32>(0.21, 0.146, 0.11) + 0.117 * fine;
            out.rough_broad = mix(out.rough_broad, clamp(0.679 + 0.14 * mottling + 0.15 * fine, 0.52, 0.84), dry);
            out.rough_sharp = mix(out.rough_sharp, 0.49, dry);
            out.sharp_w = mix(0.024, out.sharp_w, rain_wet);
            out.skin_f0 = mix(0.019, out.skin_f0, rain_wet);
        }
        if (HF_NPC_REALISM && sweat_exert > 0.01) {
            out.rough_broad = mix(out.rough_broad, max(out.rough_broad * 0.72, 0.26), sweat_exert * 0.35);
            out.sharp_w = clamp(out.sharp_w + sweat_exert * 0.10, 0.0, 0.32);
        }
        out.sss_strength = 0.76 * mix(1.0, 0.66, out.melanin);
    } else if (is_skin && (is_human_dna || mapped_skin)) {
        // ---- Unified Digital-Human DNA 4K Photographic Skin Path (`--human-dna`) ----
        // Preserves non-repeating 4K photographic albedo/normal/roughness/cavity/SSS maps cleanly
        // (zero Rocketbox tiled pore stamping & zero procedural studio orange-peach wash!),
        // layered with live ARKit expression wrinkle-normal tension + SCM neck-tendon relief!
        let has_dna_aux = use_hd_head && hd_layer < textureNumLayers(h_dna_skin_aux)
            && textureDimensions(h_dna_skin_aux).x > 1u;
        let has_dna_wrk = use_hd_head && hd_layer < textureNumLayers(h_dna_wrinkle_normal)
            && textureDimensions(h_dna_wrinkle_normal).x > 1u;
        let dna_aux = select(
            vec4<f32>(0.54, 1.0, out.thickness, 0.50),
            textureSampleGrad(h_dna_skin_aux, h_samp_clamp, surface_uv, surface_layer, surface_dx, surface_dy),
            has_dna_aux,
        );

        out.melanin = hero_skin_melanin(iflags, out.albedo);
        let chrom_s = mix(1.0, 0.45, out.melanin);
        let hl = in.head_local_ao.xyz;
        let ax = abs(hl.x);
        let sx = select(-1.0, 1.0, hl.x >= 0.0);
        let hy = hl.y;
        let hz = hl.z;
        let head_env = smoothstep(1.38, 0.96, length(hl)) * select(0.0, 1.0, is_face || is_lips);
        let front = smoothstep(-0.16, 0.08, hz);

        let ear_m = smoothstep(0.26, 0.36, ax) * exp(-hskin_sq((hy + 0.02) / 0.16)) * exp(-hskin_sq((hz + 0.26) / 0.19)) * head_env;
        let nostril_m = exp(-hskin_sq((ax - 0.055) / 0.034) - hskin_sq((hy + 0.18) / 0.032)) * smoothstep(0.0, 0.12, hz) * head_env;
        let lip_geom = exp(-hskin_sq(ax / 0.092) - hskin_sq((hy + 0.285) / 0.018)) * smoothstep(0.04, 0.13, hz) * head_env;
        let lip_w = smoothstep(0.24, 0.72, lip_geom) * select(0.0, 1.0, is_face || is_lips);
        // Canonical Unified DNA already carries real 3D recessed oral cavity geometry + dark oral
        // maroon albedo; zero out Rocketbox's synthetic `mouth_slit` so it NEVER paints a dark
        // horizontal AO stripe across the side cheeks behind the lips (`hz < 0.045`), while
        // damping unoccluded blue-sky Fresnel glare strictly on upward-facing inner `is_lips`!
        let mouth_slit = 0.0;
        let socket_m = exp(-hskin_sq((ax - 0.145) / 0.078) - hskin_sq((hy - 0.015) / 0.068)) * smoothstep(-0.02, 0.10, hz) * head_env;
        out.mouth_spec_damp = 1.0;
        out.mouth_env_damp = 1.0;
        var inner_lip_ao = 1.0;
        if (is_lips) {
            let up_in = smoothstep(0.14, 0.52, ng.y);
            let graz_in = smoothstep(0.46, 0.10, dot(ng, v));
            let inner_lip_damp = clamp(up_in * 0.94 + graz_in * 0.68, 0.0, 0.96);
            out.mouth_env_damp = 1.0 - inner_lip_damp;
            out.mouth_spec_damp = 1.0 - inner_lip_damp * 0.80;
            inner_lip_ao = mix(1.0, 0.44, smoothstep(0.20, 0.58, ng.y));
        }
        // (`--npc-realism`) Dynamic oral-cavity occlusion when speaking, shouting, or gasping:
        // deepens recessed interior oral AO & damps flat specular/SSS inside an open mouth.
        var oral_cav_dna = 0.0;
        if (HF_NPC_REALISM && mouth_open > 0.02 && head_env > 0.01) {
            let oral_y = -0.286 - 0.018 * mouth_open;
            let oral_hy = mix(0.017, 0.052, mouth_open);
            oral_cav_dna = exp(-hskin_sq(ax / (0.094 + 0.024 * mouth_open)) - hskin_sq((hy - oral_y) / oral_hy))
                * smoothstep(0.118, 0.036, hz) * head_env;
            let cav_str = oral_cav_dna * mouth_open;
            inner_lip_ao = inner_lip_ao * (1.0 - 0.62 * cav_str);
            out.mouth_spec_damp = out.mouth_spec_damp * (1.0 - 0.82 * cav_str);
            out.mouth_env_damp = out.mouth_env_damp * (1.0 - 0.88 * cav_str);
        }

        // Ultra-subtle living 3-zone portrait chromophores & anatomical recess micro-AO
        // (gentle 3-5% cheek/nose warmth, 2-3% cooler olive jaw/under-eye, calm lower-lid margin,
        // soft 10-14% nostril/under-lip/socket micro-AO — zero orange wash!)
        var dna_micro_ao = inner_lip_ao;
        if (!mapped_skin && head_env > 0.01) {
            let cheek_c = exp(-hskin_sq((ax - 0.19) / 0.12) - hskin_sq((hy + 0.12) / 0.12)) * front * head_env;
            let nose_tip_c = exp(-hskin_sq(ax / 0.075) - hskin_sq((hy + 0.14) / 0.068)) * smoothstep(0.05, 0.18, hz) * head_env;
            let jaw_low_c = exp(-hskin_sq(ax / 0.24) - hskin_sq((hy + 0.37) / 0.14)) * smoothstep(-0.18, 0.06, hz) * head_env;
            let under_eye_c = exp(-hskin_sq((ax - 0.145) / 0.072) - hskin_sq((hy + 0.055) / 0.036)) * front * head_env;
            let under_lip_c = exp(-hskin_sq(ax / 0.098) - hskin_sq((hy + 0.342) / 0.026)) * smoothstep(0.0, 0.12, hz) * head_env;
            let lower_lid_m = exp(-hskin_sq((ax - 0.145) / 0.065) - hskin_sq((hy + 0.028) / 0.022)) * front * head_env;
            let warm_w = clamp(cheek_c * 0.52 + nose_tip_c * 0.62 + ear_m * 0.45, 0.0, 1.0) * chrom_s;
            out.albedo = mix(out.albedo, out.albedo * vec3<f32>(1.045, 0.962, 0.948), warm_w * 0.72);
            out.albedo = mix(out.albedo, out.albedo * vec3<f32>(0.976, 0.992, 1.020), clamp(jaw_low_c * 0.55 + under_eye_c * 0.45, 0.0, 1.0) * 0.58 * chrom_s);
            out.albedo = mix(out.albedo, out.albedo * vec3<f32>(0.955, 0.990, 1.025), lower_lid_m * 0.48 * chrom_s);
            dna_micro_ao = dna_micro_ao * (1.0 - 0.14 * nostril_m) * (1.0 - 0.10 * under_lip_c) * (1.0 - 0.10 * socket_m);
        }

        // Only a calibrated head has measured distances in alpha and
        // conservative opposing-surface validity in blue. Older maps use
        // blue as relative thickness and have no measured transmission.
        let aux_thick = clamp(dna_aux.b, 0.14, 1.0);
        let marker = in.world_thick.w * 255.0;
        let regions = abs(marker - 158.0) < 0.5;
        out.profile_skin = is_face && mapped_skin && has_dna_aux
            && (abs(marker - 154.0) < 0.5 || abs(marker - 157.0) < 0.5 || regions);
        if (out.profile_skin) {
            out.skin_f0 = mh_skin_f0(marker, head_alpha, HSKIN_F0);
            let depth_cm = clamp(dna_aux.a, 0.0, 1.0);
            let valid = smoothstep(0.5, 0.98, dna_aux.b) * (1.0 - smoothstep(0.95, 1.0, depth_cm));
            out.thickness = mix(1.0, max(depth_cm, 0.14), valid);
            out.profile_transmission = mh_profile_transmittance(depth_cm) * valid;
        } else if (is_body) {
            out.thickness = max(aux_thick, 0.90);
        } else {
            let thin_cart = clamp(ear_m + nostril_m * 0.35, 0.0, 1.0);
            out.thickness = mix(max(aux_thick, 0.86), clamp(min(aux_thick, 1.0 - 0.72 * thin_cart), 0.18, 0.92), thin_cart);
        }

        // Micro-cavity AO directly from 4K `skin_aux.g` (zero tiled pattern repetition!)
        let fade1 = 1.0 - smoothstep(1.25, 4.00, dist);
        out.pore_cav = mix(1.0, clamp(dna_aux.g, 0.44, 1.0), fade1);
        let ao_floor_dna = select(0.18, mix(0.18, 0.08, oral_cav_dna * mouth_open), HF_NPC_REALISM);
        out.ao = clamp(out.ao * mix(1.0, out.pore_cav, 0.50) * dna_micro_ao, ao_floor_dna, 1.0);
        out.ridge_mask = mix(1.0, clamp(0.32 + 0.78 * smoothstep(0.48, 0.90, out.pore_cav), 0.28, 1.08), fade1);

        // Live-only ARKit expression wrinkle normal blending (`h_dna_wrinkle_normal`):
        // Static age lines already live in `normal.png`, so neutral faces show ZERO vertical gouges
        // while active frowns, smiles, screams, and grimaces dynamically crease!
        var wrk_nxy = vec2<f32>(0.0);
        var dna_expr_world = vec3<f32>(0.0);
        if ((has_dna_wrk || HF_NPC_REALISM) && (HF_WRINKLES || !mapped_skin || HF_NPC_REALISM) && fade1 > 0.005) {
            let w_brow_up = clamp(max(hero_morph_w(slot, 17u), max(hero_morph_w(slot, 18u), hero_morph_w(slot, 19u))), 0.0, 1.0);
            let w_brow_dn = clamp(max(hero_morph_w(slot, 15u), hero_morph_w(slot, 16u)), 0.0, 1.0);
            let w_smile = clamp(max(max(hero_morph_w(slot, 58u), hero_morph_w(slot, 59u)), inst.physiology.w), 0.0, 1.0);
            let w_squint = clamp(max(max(hero_morph_w(slot, 21u), hero_morph_w(slot, 22u)), max(hero_morph_w(slot, 33u), hero_morph_w(slot, 34u))), 0.0, 1.0);
            let w_sneer = clamp(max(hero_morph_w(slot, 64u), hero_morph_w(slot, 65u)), 0.0, 1.0);
            var w_scream = 0.0;
            var w_grimace = 0.0;
            if (HF_NPC_REALISM && (iflags & HERO_IFLAG_MORPHS) != 0u) {
                let w_frown = clamp(max(hero_morph_w(slot, 44u), hero_morph_w(slot, 45u)), 0.0, 1.0);
                let w_stretch = clamp(max(hero_morph_w(slot, 60u), hero_morph_w(slot, 61u)), 0.0, 1.0);
                let w_upper_u = clamp(max(hero_morph_w(slot, 62u), hero_morph_w(slot, 63u)), 0.0, 1.0);
                w_scream = clamp(mouth_open * 0.72 + w_stretch * 0.55 + w_upper_u * 0.45 + w_frown * 0.35, 0.0, 1.0);
                w_grimace = clamp(max(w_scream * max(w_brow_dn, max(w_brow_up, inst.physiology.z)), max(w_sneer, w_frown) * 0.85), 0.0, 1.0);
            }

            if (has_dna_wrk && (HF_WRINKLES || !mapped_skin)) {
                let fh_m = exp(-hskin_sq(ax / 0.32) - hskin_sq((hy - 0.26) / 0.14)) * front * head_env;
                let glab_m = exp(-hskin_sq(ax / 0.095) - hskin_sq((hy - 0.09) / 0.07)) * front * head_env;
                let crow_m = smoothstep(0.18, 0.24, ax) * smoothstep(0.36, 0.28, ax) * exp(-hskin_sq(hy / 0.075)) * front * head_env;
                let nl_m = smoothstep(-0.12, -0.17, hy) * smoothstep(-0.37, -0.30, hy) * exp(-hskin_sq((ax - 0.12) / 0.085)) * front * head_env;
                let nose_m = exp(-hskin_sq(ax / 0.09) - hskin_sq((hy + 0.05) / 0.08)) * front * head_env;
                let under_eye_w = exp(-hskin_sq((ax - 0.145) / 0.068) - hskin_sq((hy + 0.048) / 0.028)) * front * head_env;
                // Subtle natural age micro-creasing on adult/mature crow's-feet, under-eye & nasolabial folds (zero forehead gouges!).
                let age_tier_d = f32((iflags >> HERO_AGE_SHIFT) & 3u);
                let age_soft = select(0.04, 0.11 + 0.15 * (age_tier_d - 1.0), age_tier_d >= 1.0)
                    * (crow_m + nl_m * 0.80 + under_eye_w * 0.65);
                let nl_drive = select(w_smile, max(w_smile, max(w_scream * 0.90, w_sneer * 0.85)), HF_NPC_REALISM);
                let brow_up_d = select(max(w_brow_up, inst.physiology.z * 0.45), max(max(w_brow_up, inst.physiology.z * 0.50), w_grimace * 0.55), HF_NPC_REALISM);
                let brow_dn_d = select(max(w_brow_dn, inst.physiology.z * 0.85), max(max(w_brow_dn, inst.physiology.z * 0.90), w_grimace * 0.85), HF_NPC_REALISM);
                let crow_d = select(max(w_squint, w_smile * 0.65), max(max(w_squint, w_smile * 0.70), w_scream * 0.45), HF_NPC_REALISM);
                let nose_d = select(w_sneer, max(w_sneer, w_grimace * 0.68), HF_NPC_REALISM);
                let wrk_w = clamp(
                    age_soft
                    + fh_m * brow_up_d * 0.85
                    + glab_m * brow_dn_d * 0.90
                    + crow_m * crow_d * 0.85
                    + nl_m * nl_drive * 0.82
                    + nose_m * nose_d * 0.75,
                    0.0,
                    1.0,
                ) * fade1;
                if (wrk_w > 0.01) {
                    let wn_map = textureSampleGrad(h_dna_wrinkle_normal, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy).xy * 2.0 - 1.0;
                    let expr_gain = select(
                        0.52,
                        mix(0.52, 0.86, clamp(max(w_scream, max(w_grimace, max(w_brow_dn, max(w_smile, inst.physiology.z)))), 0.0, 1.0)),
                        HF_NPC_REALISM,
                    );
                    wrk_nxy = wn_map * (wrk_w * expr_gain);
                    let crease_scale = select(0.28, mix(0.28, 0.38, max(w_scream, w_grimace)), HF_NPC_REALISM);
                    let crease_cap = select(0.18, 0.26, HF_NPC_REALISM);
                    let crease_d = clamp(length(wn_map) * wrk_w * crease_scale, 0.0, crease_cap);
                    out.ao = clamp(out.ao * (1.0 - crease_d), ao_floor_dna, 1.0);
                }
            } else if (HF_NPC_REALISM && !out.profile_skin) {
                let brow_fb = max(max(w_brow_dn, w_brow_up), inst.physiology.z);
                if (max(brow_fb, max(w_smile, w_scream)) > 0.10) {
                    let wrk_fb = hskin_anatomical_wrinkles(hl, 0.0, brow_fb, w_smile, w_scream, 0.0, fade1, 0.0);
                    dna_expr_world = head_right * wrk_fb.x + head_up * wrk_fb.y;
                    out.ao = clamp(out.ao * mix(1.0, wrk_fb.z, 0.50), ao_floor_dna, 1.0);
                }
            }
        }

        // Contralateral Sternocleidomastoid (SCM) neck-tendon relief driven by live head yaw (`slot 67`)!
        var scm_world = vec3<f32>(0.0);
        let scm_raw = clamp(hero_morph_w(slot, 67u), -1.0, 1.0);
        if (abs(scm_raw) > 0.06 && hy < -0.42 && hy > -1.08 && fade1 > 0.01) {
            // Turning head right (`scm_raw > 0`) tenses left SCM (`hl.x > 0`), and vice versa.
            let active_side = clamp(scm_raw * sx, 0.0, 1.0);
            if (active_side > 0.05) {
                let t_neck = clamp((-0.44 - hy) / 0.56, 0.0, 1.0);
                let x_ridge = mix(0.24, 0.075, t_neck);
                let d_scm = ax - x_ridge;
                let ridge_g = exp(-hskin_sq(d_scm / 0.036));
                let slope_scm = -(d_scm / 0.036) * ridge_g * 1.25;
                let neck_env = smoothstep(-0.42, -0.52, hy) * smoothstep(-1.08, -0.88, hy) * smoothstep(-0.20, 0.05, hz);
                let scm_str = active_side * neck_env * fade1;
                let tendon_dir = normalize(vec2<f32>(0.92 * sx, 0.38));
                scm_world = (head_right * tendon_dir.x + head_up * tendon_dir.y) * (slope_scm * 0.28 * scm_str);
                let hollow_d = exp(-hskin_sq((d_scm + 0.042) / 0.032)) * neck_env * active_side;
                out.ao = clamp(out.ao * (1.0 - 0.14 * hollow_d), 0.22, 1.0);
            }
        }

        // Dual-Normal Architecture (soft dermal diffuse vs razor-crisp 4K + macro micro-pore specular!)
        // Inject ultra-fine close-up dermal micro-pore relief (< 1.70 m) strictly into specular normal &
        // micro-roughness breakup so bright sunlit fair/tan 200% macro portraits match Panel 8's crisp pores!
        let fade_macro = 1.0 - smoothstep(0.75, 1.75, dist);
        var macro_pore_xy = vec2<f32>(0.0);
        var macro_r_var = 0.0;
        if (!mapped_skin && fade_macro > 0.01) {
            let p_uv = vec2<f32>(in.uv.x * 0.80 - in.uv.y * 0.60, in.uv.x * 0.60 + in.uv.y * 0.80) * 18.0;
            let p_duvx = vec2<f32>(duvx.x * 0.80 - duvx.y * 0.60, duvx.x * 0.60 + duvx.y * 0.80) * 14.0;
            let p_duvy = vec2<f32>(duvy.x * 0.80 - duvy.y * 0.60, duvy.x * 0.60 + duvy.y * 0.80) * 14.0;
            let mp = textureSampleGrad(h_pore_detail, h_samp_repeat, p_uv, p_duvx, p_duvy);
            macro_pore_xy = (mp.rg * 2.0 - 1.0) * (0.36 * fade_macro * select(0.72, 1.0, is_face));
            macro_r_var = (mp.a - 0.5) * 0.17 * fade_macro;
            out.pore_cav = out.pore_cav * mix(1.0, mix(0.80, 1.03, mp.b), fade_macro * 0.52);
        }
        var nt_diff = normalize(vec3<f32>(nt.xy * 0.68 + wrk_nxy * 0.48, max(nt.z, 0.22)));
        var nt_spec = normalize(vec3<f32>(nt.xy * 1.12 + wrk_nxy * 0.85 + macro_pore_xy, max(nt.z, 0.16)));
        if (out.profile_skin && marker > 156.5) {
            // Epic micro normals are already strength-adjusted in the bake.
            // Preserve their slopes for specular. Let the profile's green
            // mean free path (0.135624 mm × 3) set the minimum diffuse
            // footprint in metres, independent of UV scale or distance.
            let reach = 0.000135624 * 3.0;
            let scale = clamp(vec2<f32>(reach) / max(pixel_span, vec2<f32>(1e-6)), vec2<f32>(1.0), vec2<f32>(16.0));
            var diffuse_xy = nt.xy;
            if (any(scale > vec2<f32>(1.0))) {
                diffuse_xy = textureSampleGrad(h_hd_normal, h_samp_clamp, surface_uv, surface_layer,
                    surface_dx * scale.x, surface_dy * scale.y).xy * 2.0 - 1.0;
            }
            nt_diff = normalize(vec3<f32>(diffuse_xy + wrk_nxy * 0.48, sqrt(max(1.0 - dot(diffuse_xy, diffuse_xy), 0.04))));
            nt_spec = normalize(vec3<f32>(nt.xy + wrk_nxy * 0.85, nt.z));
        }
        let nw_d0 = normalize(t_vec * nt_diff.x - b_vec * nt_diff.y + ng * nt_diff.z + scm_world * 0.65 + dna_expr_world * 0.65);
        let nw_s0 = normalize(t_vec * nt_spec.x - b_vec * nt_spec.y + ng * nt_spec.z + scm_world + dna_expr_world);
        let g_soft = smoothstep(0.04, 0.28, dot(ng, v));
        var nw_d = normalize(mix(ng, nw_d0, mix(0.28, 1.0, g_soft)));
        var nw_s = normalize(mix(ng, nw_s0, mix(0.32, 1.0, g_soft)));
        let snv_d = dot(nw_d, v);
        if (snv_d < 0.12) { nw_d = normalize(nw_d + v * (0.12 - snv_d)); }
        let snv_s = dot(nw_s, v);
        if (snv_s < 0.10) { nw_s = normalize(nw_s + v * (0.10 - snv_s)); }
        out.n_diff = nw_d;
        out.n_spec = nw_s;

        // Matte photographic dual-lobe skin roughness (velvety cheeks 0.50..0.68, subtle T-zone 0.45..0.54,
        // hydrated vermilion lips 0.36, micro-pore specular breakup; on deep-melanin skin raise
        // roughness floor gently & damp sharp lobe so cheeks/forehead read velvety satin, NEVER plastic!)
        let high_mel = smoothstep(0.45, 0.80, out.melanin);
        let skin_r = clamp(max(select(0.56, dna_aux.r, has_dna_aux), select(0.45, 0.52, is_body)) + 0.07 * high_mel, 0.45, 0.78);
        // Authored roughness includes the actual vermilion boundaries.
        // Do not add a pigment-dependent roughness offset a second time.
        let base_r = select(mix(skin_r, 0.36, lip_w), clamp(dna_aux.r, 0.28, 0.84), mapped_skin && has_dna_aux);
        let pit_dull = (1.0 - out.pore_cav) * 0.22;
        let mel_spec_damp = mix(1.0, 0.68, high_mel);
        out.rough_broad = clamp(base_r + pit_dull + macro_r_var, 0.36, 0.84);
        out.rough_sharp = clamp(max(base_r * 0.62 + pit_dull * 0.28 + macro_r_var * 0.65, mix(0.22, 0.31, high_mel)), 0.22, 0.50);
        out.sharp_w = (mix(0.11, 0.05, smoothstep(0.45, 0.66, skin_r)) * mel_spec_damp + lip_w * 0.06);
        if (out.profile_skin) {
            // The authored wet lid edge is much smoother than the cheek.
            // Keep a finite GGX width even in a quantized zero texel.
            let lobes = mh_profile_lobes(select(base_r, max(dna_aux.r, 0.02), regions));
            out.rough_sharp = lobes.x;
            out.rough_broad = lobes.y;
            out.sharp_w = lobes.z;
        }

        // (`--npc-realism`) Wet vermilion lip-crest specular catchlight (strictly on outer exposed lips,
        // never inside the dark oral cavity and never overriding calibrated `profile_skin`).
        if (HF_NPC_REALISM && !out.profile_skin && lip_w > 0.02) {
            let outer_lip = lip_w * (1.0 - oral_cav_dna) * smoothstep(0.055, 0.130, hz);
            let lip_wet = clamp(0.28 + 0.52 * mouth_open + 0.25 * rain_wet, 0.0, 1.0) * outer_lip;
            if (lip_wet > 0.01) {
                out.rough_sharp = mix(out.rough_sharp, 0.14, lip_wet * 0.62);
                out.sharp_w = clamp(out.sharp_w + lip_wet * 0.13, 0.0, 0.42);
                out.skin_f0 = mix(out.skin_f0, 0.036, lip_wet * 0.45);
            }
        }

        if (rain_wet > 0.02) {
            let skin_wet = select(
                rain_wet * mix(0.35, 1.0, up_expo),
                hero_rain_height_grade(rain_wet, local_h, inst.pos_scale.w, ng.y, out.ao),
                HF_NPC_REALISM,
            );
            out.rain_droplet = skin_wet;
            out.rough_broad = mix(out.rough_broad, 0.26, skin_wet * 0.45);
            out.rough_sharp = mix(out.rough_sharp, 0.12, skin_wet * 0.65);
            out.sharp_w = clamp(out.sharp_w + skin_wet * 0.30, 0.0, 0.62);
        }

        // Bi-Directional Physiological Vascular Response: Anger/Brawl Flush vs Adrenaline Fear Pallor
        let flush = hero_vascular_tone(slot, inst);
        let cheek_m = exp(-hskin_sq((ax - 0.19) / 0.12) - hskin_sq((hy + 0.12) / 0.12)) * front * head_env;
        let forehead_dna = exp(-hskin_sq(ax / 0.29) - hskin_sq((hy - 0.27) / 0.14)) * front * head_env;
        let nose_dna = exp(-hskin_sq(ax / 0.080) - hskin_sq((hy + 0.11) / 0.12)) * smoothstep(0.02, 0.16, hz) * head_env;
        let temple_dna = exp(-hskin_sq((ax - 0.24) / 0.085) - hskin_sq((hy - 0.10) / 0.10)) * smoothstep(-0.12, 0.10, hz) * head_env;
        let neck_vasc_dna = smoothstep(-0.42, -0.56, hy) * smoothstep(-1.05, -0.78, hy) * smoothstep(-0.20, 0.08, hz) * head_env;
        let base_vasc = clamp(mix(0.35, 1.0, 1.0 - out.thickness * 0.65) * select(0.42, 1.0, is_face || is_lips), 0.0, 1.0);
        let real_vasc = clamp(mix(base_vasc * 0.65, 1.0, clamp(cheek_m * 0.95 + nose_dna * 0.85 + ear_m * 0.90 + neck_vasc_dna * 0.72, 0.0, 1.0)), 0.28, 1.0) * select(0.46, 1.0, is_face || is_lips);
        let vasc = select(base_vasc, real_vasc, HF_NPC_REALISM);
        if (flush > 0.0) {
            out.albedo = mix(out.albedo, out.albedo * vec3<f32>(1.08, 0.85, 0.80), flush * vasc * 0.40 * chrom_s);
            out.rough_broad = max(out.rough_broad - flush * vasc * 0.05, 0.20);
            if (HF_NPC_REALISM) {
                out.flush_scatter = clamp(flush * vasc * mix(1.0, 0.58, out.melanin), 0.0, 1.0);
            }
        } else if (flush < 0.0) {
            if (HF_NPC_REALISM) {
                let pallor = clamp(-flush, 0.0, 1.0);
                let pallor_vasc = clamp(mix(base_vasc * 0.58, 1.0, clamp(cheek_m * 0.95 + lip_w * 1.05 + nose_dna * 0.75, 0.0, 1.0)), 0.25, 1.0) * select(0.40, 1.0, is_face || is_lips);
                let lum_p = lk_luma(out.albedo);
                let pale_t = clamp(mix(out.albedo, vec3<f32>(lum_p), 0.34) * vec3<f32>(0.92, 0.99, 1.06), min(out.albedo, vec3<f32>(0.025)), max(out.albedo, vec3<f32>(0.85)));
                let drain_w = clamp(pallor * (pallor_vasc * 0.48 + lip_w * 0.35) * mix(1.0, 0.54, out.melanin), 0.0, 0.62);
                out.albedo = mix(out.albedo, pale_t, drain_w);
                out.rough_broad = min(out.rough_broad + pallor * pallor_vasc * 0.032, 0.86);
                out.flush_scatter = -clamp(pallor * pallor_vasc * mix(1.0, 0.58, out.melanin), 0.0, 1.0);
            } else {
                out.albedo = mix(out.albedo, out.albedo * vec3<f32>(0.94, 0.98, 1.05), (-flush) * vasc * 0.28 * chrom_s);
            }
        }

        // (`--npc-realism`) Exertion sweat micro-specular concentrated on forehead, temples, nose bridge & cheekbones.
        if (HF_NPC_REALISM && sweat_exert > 0.01 && !out.profile_skin) {
            let sweat_zone = select(
                0.38,
                clamp(forehead_dna * 1.0 + temple_dna * 0.85 + nose_dna * 0.78 + cheek_m * 0.52, 0.0, 1.0) * (1.0 - lip_w * 0.85),
                is_face || is_lips,
            );
            let sweat_eff = sweat_exert * sweat_zone;
            out.rough_broad = mix(out.rough_broad, max(out.rough_broad * 0.66, 0.24), sweat_eff * 0.55);
            out.rough_sharp = mix(out.rough_sharp, 0.11, sweat_eff * 0.72);
            out.sharp_w = clamp(out.sharp_w + sweat_eff * 0.26, 0.0, 0.58);
            out.skin_f0 = mix(out.skin_f0, 0.036, sweat_eff * 0.50);
        }

        // Vellus peach-fuzz & melanin-adaptive SSSS diffusion mask
        out.vellus_mask = select(0.24, clamp(cheek_m * 0.92 + ear_m * 0.78 + 0.24 * head_env, 0.0, 1.0), is_face)
            * smoothstep(0.28, 0.46, out.rough_broad);
        if (HF_NPC_REALISM && sweat_exert > 0.01) {
            out.vellus_mask = out.vellus_mask * (1.0 - clamp(sweat_exert * 0.65, 0.0, 0.65));
        }
        // MI_skin_unified_MH_preset_Baked has Fuzz Opacity 0. The
        // regional skin already supplies the authored split specular.
        if (regions && out.profile_skin) {
            out.vellus_mask = 0.0;
        }
        if (hero_is_portrait(inst.rig_info.y) && out.profile_skin) {
            // The mouth and orbital folds already have local shadowing.
            // Allow shallow dermal diffusion into the baked cavity.
            out.ao = mix(out.ao, sqrt(out.ao), 0.91);
            // The face channel includes both socket visibility and the
            // groom bake. At the lid fold it can be dark even where no
            // fibre reaches. Apply the shelter to the lighting alone.
            // Paired residents have a separate albedo tile for the lid.
            let edge = select(vec2f(0.022, 0.053), vec2f(-0.005, 0.018), resident_skin);
            let groom_band = smoothstep(edge.x, edge.y, hy) * (1.0 - smoothstep(0.105, 0.159, hy))
                * smoothstep(0.01, 0.054, ax) * (1.0 - smoothstep(0.22, 0.31, ax));
            let shelter = saturate(0.99 - in.head_local_ao.w) * groom_band * front;
            if (resident_skin) {
                out.albedo *= 1.0 - shelter * 0.34;
            }
            out.pore_cav *= 1.0 - shelter;
            // The fitted face uses a continuous skin material through
            // the vermilion. Account for the opposite lip occluding the
            // sky on the inward-facing part of this surface as well.
            let border = 1.0 - smoothstep(0.011, 0.028, abs(hy + 0.298 - 0.97 * ax * ax));
            let slit = border * (1.0 - smoothstep(0.097, 0.124, ax)) * smoothstep(0.008, 0.068, hz);
            let inside = slit * smoothstep(0.16, 0.52, max(abs(ng.y), 1.0 - abs(dot(v, ng))));
            // The opposing lip is visible to the outer vermilion across
            // the fold. Exclude the deep mouth and the corners.
            let lip = exp(-hskin_sq(ax / 0.104) - hskin_sq((hy + 0.280) / 0.042))
                * smoothstep(0.032, 0.069, hz) * smoothstep(0.25, 0.69, in.head_local_ao.w);
            out.portrait_folds = vec2<f32>(socket_m, lip);
            out.mouth_env_damp *= 1.0 - 0.98 * inside;
            out.mouth_spec_damp *= 1.0 - 0.92 * inside;
            let detail = 1.0 - smoothstep(0.00050, 0.0014, max(pixel_span.x, pixel_span.y));
            if (detail > 0.0 && front > 0.0) {
                // Fixed to the bind surface, including during a blink.
                // Offset the microvariation by the face tile. A wardrobe
                // change never moves a freckle or changes the pore slope.
                let tile = select(vec2f(0.0), floor(in.uv * 4.0), resident_skin);
                let p = hl.xy + hl.z * vec2<f32>(0.31, -0.19) + tile * vec2f(0.238, 0.371);
                let blood = hskin_vnoise2(p * 47.0) - 0.5;
                let pigment = hskin_vnoise2(p * 112.0) - 0.5;
                let nose = exp(-hskin_sq(ax / 0.087) - hskin_sq((hy + 0.133) / 0.069));
                let cheek = exp(-hskin_sq((ax - 0.171) / 0.097) - hskin_sq((hy + 0.108) / 0.084));
                let sun = max(cheek, 0.65 * nose) * front;
                let fine = hskin_freckle_layer(p * 65.0, 0.19, 0.47);
                let deep = hskin_freckle_layer(p * 39.0, 0.175, 0.27);
                let freckle = (0.88 * fine + 0.79 * deep) * (0.33 + 0.67 * sun) * front;
                // A calibrated regional chart already carries the lower lid pigment.
                let under_eye = select(0.0, exp(-hskin_sq((ax - 0.128) / 0.084)
                    - hskin_sq((hy + 0.059) / 0.029)), resident_skin || !regions);
                let upper_lip = exp(-hskin_sq(ax / 0.10) - hskin_sq((hy + 0.278) / 0.014));
                let lower_lip = exp(-hskin_sq(ax / 0.079) - hskin_sq((hy + 0.317) / 0.018));
                let film = max(upper_lip, lower_lip);
                let zone = mix(0.36, 1.0, sun) * front * detail;
                // Small changes in perfusion, pore slope and keratin at
                // the vermilion border, preserving the original pigment.
                out.albedo *= vec3<f32>(1.0) + (vec3<f32>(0.046, -0.158, -0.074) * film
                    - vec3<f32>(0.093, 0.158, 0.094) * under_eye) * front * detail;
                // Keep the measured normal relief visible across the dry
                // forehead and chin, including outside the oily patches.
                let relief = out.n_spec - ng;
                out.n_spec = normalize(out.n_spec + relief * (0.29 * zone + 0.18 * detail * front));
                out.n_diff = normalize(out.n_diff + relief * (0.23 * zone));
                out.sharp_w *= 1.0 - 0.40 * sun * detail;
                out.vellus_mask = 0.31 * (cheek_m + 0.55 * ear_m) * detail;
                let varied = vec3<f32>(0.194, -0.108, -0.073) * (blood + 0.43 * sun)
                          + vec3<f32>(0.206, 0.184, 0.115) * pigment;
                let dry = clamp(0.081 + 0.055 * blood + 0.063 * pigment - 0.022 * nose, 0.0, 0.148);
                let dry_skin = detail * (1.0 - rain_wet);
                out.rough_broad = clamp(out.rough_broad + (dry - 0.072 * film * front) * dry_skin, 0.14, 0.89);
                // The narrow lobe is sensitive to the oil film and to
                // the recessed pore walls that already attenuate it.
                let cuticle = 0.066 * pigment + 0.084 * (1.0 - out.pore_cav) + 0.035 * (1.0 - film);
                out.rough_sharp = clamp(out.rough_sharp + cuticle * dry_skin, 0.02, 1.0);
                out.albedo *= 1.0 + detail * (front * varied - freckle * vec3<f32>(0.72, 0.79, 0.82));
                let pigment_amount = f32((inst.rig_info.y >> 16u) & 255u) / 255.0;
                if (regions && pigment_amount > 0.0) {
                    // A translucent stain follows the existing oil film only
                    // where measured cavity visibility exposes the lip.
                    let tint = pigment_amount * film * smoothstep(0.12, 0.45, lip) * detail
                        * smoothstep(0.10, 0.62, film);
                    let upper = tint * smoothstep(0.10, 0.65, upper_lip);
                    // Retain the darker seam and give the downward-facing
                    // upper rim a little more reflected pigment.
                    out.albedo *= vec3f(1.0) + tint * vec3f(0.085, -0.255, 0.085)
                        + upper * vec3f(0.185, 0.180, 0.145);
                    let balm = tint * (1.0 - rain_wet);
                    out.rough_sharp *= 1.0 - 0.20 * balm;
                    out.rough_broad *= 1.0 - 0.11 * balm;
                }
                if (HF_WRINKLES) {
                    // The stored change of surface area follows the actual
                    // expressions, so even one-sided smiles gather one cheek.
                    let strain = in.normal_root.w;
                    let gather = smoothstep(0.022, 0.265, strain);
                    let stretch = smoothstep(0.04, 0.30, -strain);
                    let orbital = exp(-hskin_sq((ax - 0.136) / 0.074) - hskin_sq((hy + 0.048) / 0.038));
                    let crease = max(orbital, cheek) * front * detail;
                    // Lower eyelid bunches into the upper cheek. The
                    // folds terminate towards the tear duct, fan out at
                    // the outer canthus and flatten on release.
                    let lift = hero_morph_w(slot, select(59u, 58u, hl.x >= 0.0));
                    let dx = ax - 0.139;
                    let squint = clamp(1.05 * lift + 0.31 * gather, 0.0, 1.0);
                    let ridge = orbital * smoothstep(0.056, 0.12, ax) * squint * front * detail;
                    let line = hy + 0.051 - 3.1 * dx * dx - 0.16 * dx + 0.004 * pigment;
                    let roll = hskin_crease(line, 0.0055);
                    let fine_line = hskin_crease(line + 0.014 - 0.10 * dx, 0.0040);
                    let slope = head_up - head_right * (sx * (6.2 * dx + 0.16));
                    // The upper lid folds back under the brow, independently
                    // of the cheek lifting into the lower eyelid.
                    let lid = hskin_crease(hy - 0.036 + 3.6 * dx * dx + 0.042 * dx - 0.002 * pigment, 0.0068);
                    let lid_w = socket_m * detail * smoothstep(0.06, 0.12, ax);
                    let lid_slope = head_up + head_right * (sx * (7.2 * dx + 0.042));
                    out.ao *= 1.0 - 0.21 * lid.y * lid_w;
                    let perturb = slope * ((roll.x + 0.51 * fine_line.x) * 0.29 * ridge)
                        + lid_slope * (lid.x * 0.25 * lid_w);
                    out.n_spec = normalize(out.n_spec - perturb);
                    out.n_diff = normalize(out.n_diff - 0.77 * perturb);
                    out.albedo *= 1.0 - (roll.y + 0.53 * fine_line.y) * 0.28 * ridge;
                    // Compression along the mouth corner and the side
                    // of the nose rolls the upper cheek over a narrow fold.
                    let path = saturate((-hy - 0.145) / 0.17);
                    let groove = ax - (0.073 + path * (0.103 - 0.042 * path)) + 0.003 * blood;
                    let fold_w = smoothstep(0.0, 0.20, path) * (1.0 - smoothstep(0.61, 0.99, path))
                        * front * detail * (0.67 * lift + 0.33 * gather);
                    let valley = hskin_crease(groove, 0.0068);
                    let cushion = hskin_crease(groove - 0.014, 0.016);
                    let fold_n = head_right * sx + head_up * (0.60 - 0.49 * path);
                    let slope_n = fold_n * (0.47 * valley.x - 0.28 * cushion.x) * fold_w;
                    out.n_spec = normalize(out.n_spec - slope_n);
                    out.n_diff = normalize(out.n_diff - slope_n * 0.69);
                    out.albedo *= 1.0 - vec3<f32>(0.21,0.30,0.32) * (fold_w * valley.y);
                    let etched = (out.n_spec - ng) * ((0.57 * gather - 0.14 * stretch) * crease);
                    out.n_spec = normalize(out.n_spec + etched);
                    out.n_diff = normalize(out.n_diff + 0.41 * etched);
                    out.albedo *= vec3<f32>(1.0) - vec3<f32>(0.097, 0.195, 0.164) * gather * crease;
                    out.rough_broad = clamp(out.rough_broad + (0.066 * gather - 0.036 * stretch) * crease, 0.14, 0.89);
                }
                if (HF_WRINKLES && !has_dna_wrk) {
                    // Heads without a separate wrinkle tile reuse the
                    // anatomical strain response, including flush in folds.
                    let raise = max(hero_morph_w(slot, 17u), max(hero_morph_w(slot, 18u), hero_morph_w(slot, 19u)));
                    let smile = max(hero_morph_w(slot, 58u), hero_morph_w(slot, 59u));
                    let fold = hskin_anatomical_wrinkles(hl, 0.18, max(raise, inst.physiology.z),
                        max(smile, inst.physiology.w), select(0.0, mouth_open, HF_NPC_REALISM), 0.0, detail, detail);
                    let slope = (head_right * fold.x + head_up * fold.y) * 0.87;
                    out.n_diff = normalize(out.n_diff + 0.5 * slope);
                    out.n_spec = normalize(out.n_spec + slope);
                    out.albedo *= mix(vec3<f32>(1.0), vec3<f32>(0.96, 0.73, 0.67), 1.0 - fold.z);
                }
            }
        }
        let mel_sss = mix(1.0, 0.66, out.melanin);
        if (is_face || is_lips) {
            let tight_zone = max(max(socket_m, nostril_m), max(mouth_slit, select(0.0, oral_cav_dna * mouth_open, HF_NPC_REALISM)));
            out.sss_strength = mix(0.72, 1.0, 1.0 - out.thickness * 0.32) * mix(1.0, 0.48, tight_zone) * mel_sss;
            if (hero_is_portrait(inst.rig_info.y) && out.profile_skin) {
                // The measured diffuse normals are already filtered over
                // the epidermal path. Keep the wider dermal pass from
                // washing out the thinner tissue over the lid and lip.
                out.sss_strength *= 0.62 - 0.14 * max(out.portrait_folds.x, out.portrait_folds.y);
            }
            if (HF_NPC_REALISM) {
                if (out.flush_scatter > 0.01) {
                    out.sss_strength = min(out.sss_strength * mix(1.0, 1.12, out.flush_scatter), 1.0);
                } else if (out.flush_scatter < -0.01) {
                    out.sss_strength = out.sss_strength * mix(1.0, 0.86, clamp(-out.flush_scatter, 0.0, 1.0));
                }
            }
        } else {
            out.sss_strength = 0.76 * mel_sss * smoothstep(0.45, 0.82, out.body_skin_mask);
        }
    } else if (is_skin) {
        let swatch_roughness = out.rough_broad;
        out.melanin = hero_skin_melanin(iflags, out.albedo);
        let chrom_s = mix(1.0, 0.45, out.melanin);

        // ---- 1. 3D Bind-Space Head-Local Anatomical Coordinates ----
        let hl = in.head_local_ao.xyz;
        let ax = abs(hl.x);
        let hy = hl.y;
        let hz = hl.z;
        let head_env = smoothstep(1.38, 0.96, length(hl)) * select(0.0, 1.0, is_face || is_lips);
        let front = smoothstep(-0.16, 0.08, hz);

        let forehead_m = exp(-hskin_sq(ax / 0.29) - hskin_sq((hy - 0.27) / 0.14)) * front * head_env;
        let nose_bridge_m = exp(-hskin_sq(ax / 0.082) - hskin_sq((hy + 0.07) / 0.14)) * smoothstep(0.0, 0.14, hz) * head_env;
        let nose_tip_m = exp(-hskin_sq(ax / 0.075) - hskin_sq((hy + 0.138) / 0.068)) * smoothstep(0.05, 0.18, hz) * head_env;
        let chin_m = exp(-hskin_sq(ax / 0.13) - hskin_sq((hy + 0.42) / 0.085)) * smoothstep(-0.06, 0.10, hz) * head_env;
        // Broadly exclude philtrum & mustache corridor from T-zone oiliness (kills wet mustache/philtrum patch!)
        let philtrum_m = exp(-hskin_sq(ax / 0.165) - hskin_sq((hy + 0.228) / 0.058)) * smoothstep(0.0, 0.12, hz) * head_env;
        let t_zone = clamp((forehead_m * 0.70 + nose_bridge_m * 0.84 + nose_tip_m * 0.82 + chin_m * 0.36) * (1.0 - philtrum_m * 0.96), 0.0, 1.0);

        let cheek_m = exp(-hskin_sq((ax - 0.19) / 0.11) - hskin_sq((hy + 0.12) / 0.11)) * front * head_env;
        let ear_m = smoothstep(0.26, 0.36, ax) * exp(-hskin_sq((hy + 0.02) / 0.16)) * exp(-hskin_sq((hz + 0.26) / 0.19)) * head_env;
        let ear_concha_m = smoothstep(0.25, 0.33, ax) * smoothstep(0.42, 0.34, ax) * exp(-hskin_sq((hy + 0.03) / 0.09)) * exp(-hskin_sq((hz + 0.24) / 0.10)) * head_env;
        let jaw_lower_m = exp(-hskin_sq(ax / 0.24) - hskin_sq((hy + 0.37) / 0.14)) * smoothstep(-0.18, 0.06, hz) * head_env;

        // Strictly tight vermilion lip ellipse (NEVER unconditionally 1.0 for `is_lips`, because Rocketbox
        // assigns `M_ROLE_LIPS` to the entire perioral skin ring from nostrils to chin!)
        let lip_edge_n = (hskin_vnoise2(hl.xy * 46.0 + vec2<f32>(1.9, 5.3)) - 0.5) * 0.14;
        let lip_geom = exp(-hskin_sq(ax / 0.092) - hskin_sq((hy + 0.285) / 0.018)) * smoothstep(0.04, 0.13, hz) * head_env;
        let lip_zone = smoothstep(0.24, 0.72, lip_geom + lip_edge_n * lip_geom);
        let lip_inner = smoothstep(0.50, 0.90, lip_geom);
        let lip_crease_w = smoothstep(0.44, 0.82, lip_geom);
        let nostril_m = exp(-hskin_sq((ax - 0.055) / 0.034) - hskin_sq((hy + 0.18) / 0.032)) * smoothstep(0.0, 0.12, hz) * head_env;

        // Recessed parted mouth-cavity slit & grazing inner-lip sky-Fresnel damping (kills icy blue-grey lip seam!)
        let mouth_slit_base = exp(-hskin_sq(ax / 0.092) - hskin_sq((hy + 0.286) / 0.016)) * smoothstep(0.125, 0.045, hz) * head_env;
        var mouth_slit = mouth_slit_base;
        if (HF_NPC_REALISM && mouth_open > 0.02 && head_env > 0.01) {
            let oral_y_r = -0.286 - 0.018 * mouth_open;
            let oral_hy_r = mix(0.016, 0.052, mouth_open);
            let open_cav = exp(-hskin_sq(ax / (0.094 + 0.024 * mouth_open)) - hskin_sq((hy - oral_y_r) / oral_hy_r))
                * smoothstep(0.125, 0.042, hz) * head_env;
            mouth_slit = max(mouth_slit_base, open_cav * mouth_open);
        }
        let lip_parting = exp(-hskin_sq(ax / 0.105) - hskin_sq((hy + 0.285) / 0.020)) * smoothstep(0.0, 0.08, hz)
            * clamp(smoothstep(0.175, 0.055, hz) + smoothstep(0.42, 0.06, dot(ng, v)) * 0.92, 0.0, 1.0) * head_env;
        out.mouth_spec_damp = mix(1.0, 0.12, max(mouth_slit, lip_parting * 0.65));
        out.mouth_env_damp = mix(1.0, 0.08, clamp(max(mouth_slit, lip_parting), 0.0, 1.0));

        // Restrict thin backlit transmission STRICTLY to ear cartilage & nostril alae!
        // Solid chin, lips, cheeks, and brows stay >= 0.86 thick (kills neon-orange glowing chin/lips!).
        let thin_cartilage = clamp(ear_m + nostril_m * 0.65, 0.0, 1.0);
        out.thickness = mix(max(out.thickness, 0.86), clamp(1.0 - 0.82 * thin_cartilage, 0.14, 0.92), thin_cartilage);

        // ---- 2. Anatomical Facial Micro-AO (eye sockets, nostrils, ear concha, under-lip, mouth slit, collar/neck) ----
        let socket_m = exp(-hskin_sq((ax - 0.145) / 0.078) - hskin_sq((hy - 0.015) / 0.068)) * smoothstep(-0.02, 0.10, hz) * head_env;
        let under_lip_m = exp(-hskin_sq(ax / 0.102) - hskin_sq((hy + 0.342) / 0.026)) * smoothstep(0.0, 0.12, hz) * head_env;
        let hairline_m = smoothstep(0.34, 0.48, hy) * smoothstep(-0.20, 0.15, hz) * head_env;
        let neck_collar_m = smoothstep(-0.66, -0.96, hy) * head_env;
        let face_micro_ao = (1.0 - 0.20 * socket_m)
            * (1.0 - 0.34 * nostril_m)
            * (1.0 - 0.28 * ear_concha_m)
            * (1.0 - 0.18 * under_lip_m)
            * (1.0 - 0.20 * hairline_m)
            * (1.0 - 0.15 * neck_collar_m)
            * (1.0 - 0.78 * mouth_slit);
        let face_ao_floor = select(0.20, mix(0.20, 0.08, mouth_slit * mouth_open), HF_NPC_REALISM);
        out.ao = clamp(out.ao * face_micro_ao, face_ao_floor, 1.0);

        // ---- 3. Living 3-Zone Facial Chromophores + Sub-Dermal Melanin/Capillary/Freckle Breakup (Pre-SSSS!) ----
        let blush_w = clamp(cheek_m * 0.58 + nose_tip_m * 0.65 + ear_m * 0.54 + lip_geom * 0.22, 0.0, 1.0);
        out.albedo = mix(out.albedo, out.albedo * vec3<f32>(1.068, 0.935, 0.910), blush_w * 0.85 * chrom_s);
        out.albedo = mix(out.albedo, out.albedo * vec3<f32>(1.028, 1.006, 0.954), forehead_m * 0.48 * chrom_s);
        // Classic living portrait cooler olive-slate lower-jaw / perioral undertone
        out.albedo = mix(out.albedo, out.albedo * vec3<f32>(0.972, 0.994, 1.026), jaw_lower_m * 0.34 * chrom_s);

        let fade1 = 1.0 - smoothstep(1.25, 3.80, dist);
        let fade2 = 1.0 - smoothstep(0.85, 2.65, dist);

        if (HF_WRINKLES && head_env > 0.01 && fade1 > 0.005) {
            // 3-octave organic sub-dermal melanin mottling & pink dermal micro-capillary grain
            let m0 = hskin_vnoise2(hl.xy * 13.0 + vec2<f32>(hl.z * 7.0, 5.1));
            let m1 = hskin_vnoise2(hl.xy * 31.0 + vec2<f32>(hl.z * 13.0, 2.7));
            let m2 = hskin_vnoise2(hl.xy * 72.0 - vec2<f32>(hl.z * 21.0, 8.3));
            let mottle = (m0 * 0.45 + m1 * 0.35 + m2 * 0.20 - 0.5) * 2.0;
            out.albedo = out.albedo * (vec3<f32>(1.0) + vec3<f32>(0.044, 0.026, -0.022) * (mottle * head_env * fade1 * mix(1.0, 0.65, out.melanin)));
            // Fine pink capillary mottling on cheeks & nose wings
            let cap_w = clamp(cheek_m * 0.90 + nose_tip_m * 0.95 + nostril_m * 0.78, 0.0, 1.0) * fade2 * chrom_s;
            let cap_n = smoothstep(0.50, 0.84, m2) * cap_w;
            out.albedo = mix(out.albedo, out.albedo * vec3<f32>(1.08, 0.87, 0.85), cap_n * 0.62);

            // Organic sun-freckles scattered across nose bridge & upper cheekbones (`HERO_IFLAG_FRECKLES`)
            if ((iflags & HERO_IFLAG_FRECKLES) != 0u && fade2 > 0.01) {
                let freck_z = exp(-hskin_sq(ax / 0.255) - hskin_sq((hy + 0.092) / 0.096))
                    * smoothstep(-0.02, 0.14, hz) * (1.0 - socket_m * 0.85) * head_env * fade2;
                if (freck_z > 0.01) {
                    let f_p = hl.xy * vec2<f32>(92.0, 92.0) + vec2<f32>(hl.z * 14.0, 0.0);
                    let f_a = hskin_freckle_layer(f_p, 0.30, 0.26);
                    let f_b = hskin_freckle_layer(f_p * 1.58 + vec2<f32>(17.3, 9.1), 0.26, 0.22);
                    let freck = clamp((f_a + f_b * 0.78) * freck_z, 0.0, 0.88);
                    out.albedo = mix(out.albedo, out.albedo * vec3<f32>(0.72, 0.58, 0.48), freck * 0.74);
                }
            }
        }

        // ---- 4. Native 2K Langer-Sulci & Concave Pore Detail (`skin-pore-detail.png`, 2048x2048) ----
        // Calibrated below Nyquist (`scale1=6.5, scale2=14.5`) with subtle close-up mip sharpness (< 1.6 m);
        // gated strictly by `fade1 > 0.005` (`dist < 3.8 m`) to skip 2x 2K fetches at mid-distance!
        var micro_nxy = vec2<f32>(0.0);
        var p1_a = 0.5;
        var p2_a = 0.5;
        var p2_b = 1.0;
        var p2_rg = vec2<f32>(0.5);
        if (fade1 > 0.005) {
            let day_clarity = smoothstep(0.08, 0.45, lk_luma(look.key.xyz));
            let light_clarity = mix(select(0.84, 0.55, is_face || is_lips), 1.0, day_clarity);
            var scale1 = select(6.2, 6.5, is_face || is_lips);
            var scale2 = select(13.5, 14.5, is_face || is_lips);
            var mip_sharp = mix(1.0, 0.65, 1.0 - smoothstep(0.65, 1.65, dist));
            var pore_uv = in.uv;
            var pore_dx = duvx;
            var pore_dy = duvy;
            if (generated) {
                // Bind-space metres, not swatch UVs. Unroll a 0.5 m
                // circumference with explicit derivatives across the back
                // seam. Both the direct and rotated tiles wrap exactly.
                let radial = local.xz - vec2f(0.0, 0.012);
                let tangent = vec2f(radial.y, -radial.x) * (0.07957747 / max(dot(radial,radial), 0.0016));
                let angle = atan2(radial.x, select(radial.y, 0.001, dot(radial,radial) < 1e-8));
                pore_uv = vec2f(0.07957747 * angle, local.y);
                pore_dx = vec2f(dot(tangent, local_dx.xz), local_dx.y);
                pore_dy = vec2f(dot(tangent, local_dy.xz), local_dy.y);
                // 56 primary cells per tile give pitches of 1.12 and 0.60 mm.
                scale1 = 16.0;
                scale2 = 30.0;
                mip_sharp = 1.0;
            }
            let uv2 = vec2<f32>(pore_uv.x * 0.80 - pore_uv.y * 0.60, pore_uv.x * 0.60 + pore_uv.y * 0.80);
            let duvx2 = vec2<f32>(pore_dx.x * 0.80 - pore_dx.y * 0.60, pore_dx.x * 0.60 + pore_dx.y * 0.80);
            let duvy2 = vec2<f32>(pore_dy.x * 0.80 - pore_dy.y * 0.60, pore_dy.x * 0.60 + pore_dy.y * 0.80);
            let p1 = textureSampleGrad(h_pore_detail, h_samp_repeat, pore_uv * scale1, pore_dx * (scale1 * mip_sharp), pore_dy * (scale1 * mip_sharp));
            let p2 = textureSampleGrad(h_pore_detail, h_samp_repeat, uv2 * scale2 + vec2<f32>(0.37, 0.61), duvx2 * (scale2 * mip_sharp), duvy2 * (scale2 * mip_sharp));
            p1_a = p1.a;
            p2_a = p2.a;
            p2_b = p2.b;
            p2_rg = p2.rg;

            let pore_boost = select(1.0, 1.28, HF_WRINKLES) * light_clarity;
            let face_p_w = select(1.06, mix(1.08, 1.45, clamp(t_zone + cheek_m * 0.90, 0.0, 1.0)), is_face || is_lips) * pore_boost;
            let p1_n = (p1.rg * 2.0 - 1.0) * (1.18 * face_p_w * fade1);
            let p2_n = (p2.rg * 2.0 - 1.0) * (0.62 * face_p_w * fade2);
            micro_nxy = p1_n + p2_n;
            if (generated) {
                // Rotate the second gradient back into the first chart,
                // then carry the height gradient through the deformed skin.
                let xy = p1_n + vec2f(dot(p2_n, vec2f(0.8, 0.6)), dot(p2_n, vec2f(-0.6, 0.8)));
                let rx = cross(world_dy, ng);
                let ry = cross(ng, world_dx);
                let det = dot(rx, world_dx);
                let slope = (rx * dot(xy, pore_dx) + ry * dot(xy, pore_dy))
                    * (sign(det) / max(abs(det), 1.0e-12));
                let visible = 1.0 - smoothstep(0.00025, 0.00085, generated_footprint);
                let bump = slope * (visible * min(0.36, 0.24 * inverseSqrt(max(dot(slope,slope), 1.0e-10))));
                micro_nxy = vec2f(dot(bump, t_vec), -dot(bump, b_vec));
            }

            // Deep concave pore & Langer-sulcus cavity AO (`B` in [0.40..1.00]) + epidermal micro-albedo relief
            let cav1 = mix(1.0, mix(0.42, 1.0, p1.b), fade1 * light_clarity * select(0.76, 0.98, is_face || is_lips));
            let cav2 = mix(1.0, mix(0.66, 1.0, p2.b), fade2 * light_clarity * select(0.56, 0.86, is_face || is_lips));
            out.pore_cav = cav1 * cav2;
            out.albedo = out.albedo * mix(1.0, mix(0.86, 1.02, out.pore_cav), fade1 * light_clarity * select(0.62, 0.78, is_face || is_lips));
            // Raised epidermal plateaus & pore rims (`high B, low A`) catch crisp sebum glints; pits stay matte!
            let micro_ridge = smoothstep(0.48, 0.88, out.pore_cav) * smoothstep(0.78, 0.28, p1.a * 0.68 + p2.a * 0.32);
            out.ridge_mask = mix(1.0, clamp(0.14 + 1.02 * micro_ridge, 0.12, 1.15), fade1 * light_clarity);
        }
        // Living dermal knuckle/palm warmth & organic skin mottling on close-up hands & neck (`is_body`)!
        if (is_body && !generated && fade1 > 0.005) {
            let hand_warm = hskin_vnoise2(in.uv * 24.0 + vec2<f32>(3.7, 1.9));
            let hand_fine = hskin_vnoise2(in.uv * 68.0 - vec2<f32>(5.1, 2.3));
            out.albedo = mix(out.albedo, out.albedo * vec3<f32>(1.065, 0.940, 0.915), hand_warm * 0.56 * chrom_s);
            out.albedo = out.albedo * (vec3<f32>(1.0) + vec3<f32>(0.035, 0.018, -0.015) * ((hand_fine - 0.5) * 2.0 * fade1));
        }

        // ---- 5. Male Jaw / Upper-Lip Dark Follicle Dots & Beard Undertone (`HERO_IFLAG_IS_MALE` / `HERO_IFLAG_STUBBLE`) ----
        // Grounded dark beard-follicle micro-dots directly underneath the 2,400 dense 3D slanted whiskers (`kind=4`)!
        var stub_matte = 0.0;
        let has_stubble = (iflags & (HERO_IFLAG_IS_MALE | HERO_IFLAG_STUBBLE)) != 0u;
        if (has_stubble && head_env > 0.01) {
            let jaw_m = exp(-hskin_sq(ax / 0.25) - hskin_sq((hy + 0.365) / 0.135)) * smoothstep(-0.18, 0.06, hz);
            let ulip_m = exp(-hskin_sq(ax / 0.112) - hskin_sq((hy + 0.224) / 0.036)) * smoothstep(0.02, 0.14, hz);
            let stub_z = clamp((jaw_m + ulip_m * 0.85) * (1.0 - lip_zone), 0.0, 1.0) * head_env;
            if (stub_z > 0.01) {
                let stub_mul = select(0.72, 1.12, (iflags & HERO_IFLAG_STUBBLE) != 0u);
                stub_matte = clamp(stub_z * stub_mul, 0.0, 1.0);
                out.albedo = mix(out.albedo, out.albedo * vec3<f32>(0.920, 0.952, 1.005), clamp(stub_matte * 0.42 * chrom_s, 0.0, 0.55));
                let stub_fade = stub_matte * fade2;
                if (stub_fade > 0.005) {
                    let follicle = smoothstep(0.48, 0.80, 1.0 - p2_b);
                    let fol_dot = hskin_freckle_layer(hl.xy * vec2<f32>(112.0, 112.0) + vec2<f32>(hl.z * 18.0, 4.1), 0.36, 0.62);
                    let fol_dark = clamp(follicle * 0.42 + fol_dot * 0.68, 0.0, 1.0);
                    out.albedo = out.albedo * mix(1.0, 0.58, clamp(fol_dark * stub_fade * 0.68, 0.0, 0.40));
                    micro_nxy = micro_nxy + (p2_rg * 2.0 - 1.0) * (0.42 * stub_fade);
                }
            }
        }

        // ---- 6. Universal 3D Anatomical Wrinkles, Lip Micro-Creases & Neck Lines (`HF_WRINKLES` + live `--npc-realism`) ----
        let age_tier = f32((iflags >> HERO_AGE_SHIFT) & 3u);
        let age_scale = 0.22 + 0.34 * age_tier;
        var brow_dyn = inst.physiology.z;
        var smile_dyn = inst.physiology.w;
        var scream_dyn = 0.0;
        if (HF_NPC_REALISM && (iflags & HERO_IFLAG_MORPHS) != 0u && fade1 > 0.005) {
            let m_brow_dn = clamp(max(hero_morph_w(slot, 15u), hero_morph_w(slot, 16u)), 0.0, 1.0);
            let m_brow_up = clamp(max(hero_morph_w(slot, 17u), max(hero_morph_w(slot, 18u), hero_morph_w(slot, 19u))), 0.0, 1.0);
            let m_smile = clamp(max(hero_morph_w(slot, 58u), hero_morph_w(slot, 59u)), 0.0, 1.0);
            let m_frown = clamp(max(hero_morph_w(slot, 44u), hero_morph_w(slot, 45u)), 0.0, 1.0);
            let m_stretch = clamp(max(hero_morph_w(slot, 60u), hero_morph_w(slot, 61u)), 0.0, 1.0);
            let m_sneer = clamp(max(hero_morph_w(slot, 64u), hero_morph_w(slot, 65u)), 0.0, 1.0);
            brow_dyn = clamp(max(brow_dyn, max(m_brow_dn, m_brow_up * 0.85)), 0.0, 1.0);
            smile_dyn = clamp(max(smile_dyn, m_smile), 0.0, 1.0);
            scream_dyn = clamp(mouth_open * 0.72 + m_stretch * 0.55 + m_frown * 0.40 + m_sneer * 0.45, 0.0, 1.0);
        }
        let wrk = hskin_anatomical_wrinkles(hl, age_scale, brow_dyn, smile_dyn, scream_dyn, lip_crease_w, fade1, fade2);
        let wrk_boost = select(
            1.0,
            mix(1.0, 1.48, clamp(max(scream_dyn, max(brow_dyn, smile_dyn) - 0.30), 0.0, 1.0)),
            HF_NPC_REALISM,
        );
        out.pore_cav = out.pore_cav * wrk.z;
        // Subtle crevice darkening directly into dermal AO so deep creases hold warm living shadow inside SSSS
        out.ao = clamp(out.ao * mix(1.0, wrk.z, select(0.58, min(0.58 * wrk_boost, 0.78), HF_NPC_REALISM)), select(0.18, face_ao_floor, HF_NPC_REALISM), 1.0);

        // ---- 7. Dual-Normal Architecture: Soft Dermal Diffuse vs Razor-Sharp Pore+Wrinkle Specular ----
        let n_str = select(max(mat.params.z, 0.88), 1.0, generated);
        let base_xy = nt.xy * n_str;
        let nt_diff = normalize(vec3<f32>(base_xy + micro_nxy * 0.45, max(nt.z, 0.18)));
        let nt_spec = normalize(vec3<f32>(base_xy + micro_nxy, max(nt.z, 0.14)));

        // Inject UV-seam-free anatomical wrinkles directly along world `(head_right, head_up)`!
        let wrk_world_d = head_right * (wrk.x * 0.65 * wrk_boost) + head_up * (wrk.y * 0.65 * wrk_boost);
        let wrk_world_s = head_right * (wrk.x * wrk_boost) + head_up * (wrk.y * wrk_boost);

        let nw_d0 = normalize(t_vec * nt_diff.x - b_vec * nt_diff.y + ng * nt_diff.z + wrk_world_d);
        let nw_s0 = normalize(t_vec * nt_spec.x - b_vec * nt_spec.y + ng * nt_spec.z + wrk_world_s);
        let g_soft = smoothstep(0.04, 0.28, dot(ng, v));
        var nw_d = normalize(mix(ng, nw_d0, mix(0.28, 1.0, g_soft)));
        var nw_s = normalize(mix(ng, nw_s0, mix(0.32, 1.0, g_soft)));
        let snv_d = dot(nw_d, v);
        if (snv_d < 0.12) {
            nw_d = normalize(nw_d + v * (0.12 - snv_d));
        }
        let snv_s = dot(nw_s, v);
        if (snv_s < 0.10) {
            nw_s = normalize(nw_s + v * (0.10 - snv_s));
        }
        out.n_diff = nw_d;
        out.n_spec = nw_s;

        // ---- 8. Anatomical Dual-Lobe Pore-Masked Specular Roughness & Rain-Wet Droplets ----
        // `is_face` and `is_lips` share the EXACT same unified perioral-safe roughness ramp so the
        // coarse Rocketbox `M_ROLE_LIPS` bone boundary NEVER creates a glossy patch on chin or philtrum!
        let micro_sebum = (p1_a - 0.5) * 0.24 * fade1 + (p2_a - 0.5) * 0.14 * fade2;
        let pit_dull = (1.0 - out.pore_cav) * 0.34;
        let lip_crease_r = (1.0 - wrk.z) * 0.28 * lip_crease_w;
        let mel_spec_boost = mix(1.0, 1.06, out.melanin);
        if (is_face || is_lips) {
            let matte_zone = clamp(philtrum_m * 0.92 + stub_matte * 0.75, 0.0, 1.0);
            let zone_r = mix(0.61, 0.49, t_zone) + matte_zone * 0.11;
            let lip_r = mix(0.46, 0.28, lip_inner) + lip_crease_r;
            let lip_blend_r = mix(zone_r, lip_r, lip_zone * 0.88);
            out.rough_broad = clamp(lip_blend_r + micro_sebum + pit_dull, 0.28, 0.80);
            let face_rs = mix(0.35, 0.25, t_zone) + matte_zone * 0.10;
            let lip_rs = mix(0.30, 0.20, lip_inner) + lip_crease_r * 0.65;
            out.rough_sharp = clamp(mix(face_rs, lip_rs, lip_zone * 0.88) + micro_sebum * 0.65 + pit_dull * 0.55, 0.18, 0.52);
            let base_sw = mix(0.11, 0.20, t_zone) * mix(1.0, 0.16, matte_zone);
            out.sharp_w = (base_sw + lip_inner * 0.18 * (1.0 - lip_crease_r)) * mel_spec_boost;
            if (generated && generated_atlas(in.uv)) {
                out.rough_broad = clamp(generated_roughness, 0.2, 0.9);
            }
        } else {
            // Living close-up hands & neck (`is_body`): natural epidermal sheen & warm knuckle/palm SSS
            out.rough_broad = clamp(0.52 + micro_sebum * 0.75 + pit_dull * 0.55, 0.42, 0.70);
            out.rough_sharp = clamp(0.29 + micro_sebum * 0.55, 0.20, 0.44);
            out.sharp_w = 0.15 * mel_spec_boost;
        }

        if (generated && !generated_atlas(in.uv)) {
            // A swatch is one colour for a whole connected patch. Vary the
            // pigment and oil in metres, independently of the swatch address.
            let plane = local.xy + local.z * vec2f(0.37, -0.24) + mat.base.xz;
            let blood = hskin_vnoise2(plane * 134.0) - 0.5;
            let fine = (hskin_vnoise2(plane * 365.0) - 0.5)
                * (1.0 - smoothstep(0.0009, 0.0028, generated_footprint));
            let detail = 1.0 - smoothstep(0.002, 0.006, generated_footprint);
            let pigment = (blood * vec3f(0.16, 0.24, 0.22) + fine * 0.21) * detail;
            out.albedo = mix(out.albedo, vec3f(lk_luma(out.albedo)), 0.13) * (1.0 + pigment);
            let dry = 0.10 * blood + 0.14 * fine;
            out.rough_broad = clamp(swatch_roughness + dry, 0.35, 0.84);
            out.rough_sharp = 0.68 * out.rough_broad;
            out.sharp_w = 0.032;
            out.skin_f0 = 0.021;

            if (generated_face(in.uv)) {
                // The forehead and nasal ridge carry more oil than the
                // cheek, temple and neck. The ORM tile stores a signed
                // variation around 0.5, sampled in the projected face.
                let nose = exp(-hskin_sq(local.x / (0.016 * mat.params.x))
                    - hskin_sq((local.y - 1.635) / 0.035));
                let forehead = exp(-hskin_sq(local.x / 0.041)
                    - hskin_sq((local.y - 1.700) / 0.024));
                let film = clamp(nose + 0.58 * forehead, 0.0, 1.0) * smoothstep(0.05, 0.09, local.z);
                out.rough_broad = clamp(swatch_roughness + 1.7 * generated_oil + dry - 0.076 * film, 0.47, 0.84);
                out.rough_sharp = 0.45 - 0.075 * film + 0.45 * dry;
                out.sharp_w += 0.050 * film;
                out.skin_f0 += 0.005 * film;

                // Match nasal_vaults in the neutral head. The wall turns in
                // at 1.11 radii and reaches the floor sooner above the sill.
                // Depth varies with the wing, so only gate out the rear skin.
                let n = (abs(local.x + 0.00064) / mat.params.x - 0.00995) / 0.00453;
                let h = (local.y - 1.61312 - 0.00145 * n + 0.00039 * n * n)
                    / max(0.00191 + 0.00025 * n, 0.001);
                let lining = (1.0 - smoothstep(0.58, 1.11, length(vec2f(n, h))))
                    * smoothstep(0.052, 0.100, local.z);
                out.albedo *= vec3f(1.0) - vec3f(0.68, 0.78, 0.77) * lining;
                out.rough_broad = min(out.rough_broad + 0.18 * lining, 1.0);
                // The opposite wall blocks reflected sky and the oil lobe.
                out.ao *= 1.0 - 0.80 * lining;
                out.pore_cav *= 1.0 - 0.92 * lining;
                out.mouth_spec_damp *= 1.0 - 0.94 * lining;
                out.mouth_env_damp *= 1.0 - 0.94 * lining;

                let u = (abs(local.x) - mat.base.x) / mat.base.y;
                let lid = fitted_lids(clamp(u, -1.0, 1.0), sign(local.x), mat.base.w);
                let edge = max(local.y - lid.y, lid.z - local.y);
                let orbit = (1.0 - smoothstep(0.82, 1.36, abs(u))) * smoothstep(0.052, 0.086, local.z);
                let crease = exp(-hskin_sq((edge - 0.0042) / 0.0022));
                let lash = 1.0 - smoothstep(0.00025, 0.0022, edge);
                let socket = orbit * exp(-hskin_sq((local.y - lid.x) / 0.014));
                let shelter = orbit * (0.23 * lash + 0.14 * crease);
                out.albedo *= vec3f(1.0) - socket * vec3f(0.08, 0.14, 0.13) - shelter;
                out.mouth_spec_damp *= 1.0 - 0.68 * socket;
                out.mouth_env_damp *= 1.0 - 0.64 * socket;
                surface_diffusion = (1.0 - 0.55 * socket) * (1.0 - 0.90 * lining);
            } else if (generated_lips(in.uv)) {
                // Follow the midline of the lip roll, including its
                // asymmetry, in the unposed mesh. Darken only the seal.
                let u = clamp(local.x / mat.base.z, -1.0, 1.0);
                let bow = (vec3f(u) - vec3f(-0.027, 0.338, -0.285)) / vec3f(0.21, 0.19, 0.21);
                let corners = (vec2f(u) - vec2f(0.74, -0.79)) / vec2f(0.18, 0.16);
                let seal = 1.58514 - 0.00120 * u * u + 0.00034 * u + 0.00027 * u * u * u
                    + dot(exp(-bow * bow), vec3f(-0.00042, 0.00022, 0.00016))
                    + dot(exp(-corners * corners), vec2f(-0.00014, 0.00010));
                let d = local.y - seal;
                let span = abs(d) / select(0.0105, 0.0088, d > 0.0) + u * u * (0.74 + 0.26 * u * u);
                let rim = smoothstep(0.43, 0.94, span);
                let contact = 1.0 - smoothstep(0.00008, 0.00086 + 0.5 * generated_footprint, abs(d));
                out.albedo *= mix(vec3f(1.09, 0.78, 0.78), vec3f(1.0), rim)
                    * (1.0 - 0.38 * (1.0 - 0.67 * u * u) * contact);
                out.rough_broad = clamp(mix(swatch_roughness + 0.022, 0.64, rim) + dry, 0.40, 0.75);
                out.rough_sharp = 0.33;
                out.sharp_w = 0.055;
                out.mouth_spec_damp *= 1.0 - 0.89 * contact;
                out.mouth_env_damp *= 1.0 - 0.94 * contact;
                surface_diffusion = mix(0.45, 0.9, rim);
            }
        }

        if (HF_NPC_REALISM && (is_face || is_lips) && lip_zone > 0.02) {
            let outer_lip_r = lip_zone * (1.0 - mouth_slit) * smoothstep(0.055, 0.130, hz);
            let lip_wet_r = clamp(0.28 + 0.52 * mouth_open + 0.25 * rain_wet, 0.0, 1.0) * outer_lip_r;
            if (lip_wet_r > 0.01) {
                out.rough_sharp = mix(out.rough_sharp, 0.14 + lip_crease_r * 0.35, lip_wet_r * 0.62);
                out.sharp_w = clamp(out.sharp_w + lip_wet_r * 0.13 * (1.0 - lip_crease_r), 0.0, 0.44);
                out.skin_f0 = mix(out.skin_f0, 0.036, lip_wet_r * 0.45);
            }
        }

        if (rain_wet > 0.02) {
            let skin_wet = select(
                rain_wet * mix(0.35, 1.0, up_expo),
                hero_rain_height_grade(rain_wet, local_h, inst.pos_scale.w, ng.y, out.ao),
                HF_NPC_REALISM,
            );
            let drop_p = smoothstep(0.62, 0.86, p1_a * 0.6 + p2_b * 0.4) * fade1;
            out.rain_droplet = skin_wet * (0.28 + 0.72 * drop_p);
            out.rough_broad = mix(out.rough_broad, 0.28, skin_wet * 0.45);
            out.rough_sharp = mix(out.rough_sharp, 0.12, out.rain_droplet * 0.75);
            out.sharp_w = clamp(out.sharp_w + out.rain_droplet * 0.35, 0.0, 0.65);
        }

        // ---- 9. Bi-Directional Physiological Vascular Response: Anger/Brawl Flush vs Adrenaline Fear Pallor ----
        let flush = hero_vascular_tone(slot, inst);
        let neck_vasc = smoothstep(-0.42, -0.56, hy) * smoothstep(-1.05, -0.78, hy) * smoothstep(-0.20, 0.08, hz) * head_env;
        let base_vasc = clamp(mix(0.35, 1.0, 1.0 - out.thickness * 0.65) * select(0.42, 1.0, is_face || is_lips), 0.0, 1.0);
        let real_vasc = clamp(mix(base_vasc * 0.65, 1.0, clamp(cheek_m * 0.95 + nose_tip_m * 0.90 + ear_m * 0.85 + neck_vasc * 0.72, 0.0, 1.0)), 0.28, 1.0) * select(0.46, 1.0, is_face || is_lips);
        let vasc = select(base_vasc, real_vasc, HF_NPC_REALISM);
        if (flush > 0.0) {
            out.albedo = mix(out.albedo, out.albedo * vec3<f32>(1.10, 0.82, 0.77), flush * vasc * 0.46 * chrom_s);
            out.rough_broad = max(out.rough_broad - flush * vasc * 0.055, 0.20);
            if (HF_NPC_REALISM) {
                out.flush_scatter = clamp(flush * vasc * mix(1.0, 0.58, out.melanin), 0.0, 1.0);
            }
        } else if (flush < 0.0) {
            if (HF_NPC_REALISM) {
                let pallor = clamp(-flush, 0.0, 1.0);
                let pallor_vasc = clamp(mix(base_vasc * 0.58, 1.0, clamp(cheek_m * 0.95 + lip_zone * 1.05 + nose_tip_m * 0.75, 0.0, 1.0)), 0.25, 1.0) * select(0.40, 1.0, is_face || is_lips);
                let lum_p = lk_luma(out.albedo);
                let pale_t = clamp(mix(out.albedo, vec3<f32>(lum_p), 0.34) * vec3<f32>(0.92, 0.99, 1.06), min(out.albedo, vec3<f32>(0.025)), max(out.albedo, vec3<f32>(0.85)));
                let drain_w = clamp(pallor * (pallor_vasc * 0.48 + lip_zone * 0.35) * mix(1.0, 0.54, out.melanin), 0.0, 0.62);
                out.albedo = mix(out.albedo, pale_t, drain_w);
                out.rough_broad = min(out.rough_broad + pallor * pallor_vasc * 0.032, 0.86);
                out.flush_scatter = -clamp(pallor * pallor_vasc * mix(1.0, 0.58, out.melanin), 0.0, 1.0);
            } else {
                out.albedo = mix(out.albedo, out.albedo * vec3<f32>(0.94, 0.98, 1.05), (-flush) * vasc * 0.30 * chrom_s);
            }
        }

        // (`--npc-realism`) Exertion sweat micro-specular on forehead, temples, nose bridge & cheekbones.
        if (HF_NPC_REALISM && sweat_exert > 0.01) {
            let temple_m = exp(-hskin_sq((ax - 0.24) / 0.085) - hskin_sq((hy - 0.10) / 0.10)) * smoothstep(-0.12, 0.10, hz) * head_env;
            let sweat_zone = select(
                0.38,
                clamp(forehead_m * 1.0 + temple_m * 0.85 + nose_bridge_m * 0.75 + cheek_m * 0.55, 0.0, 1.0) * (1.0 - lip_zone * 0.85) * (1.0 - philtrum_m * 0.75),
                is_face || is_lips,
            );
            let sweat_eff = sweat_exert * sweat_zone;
            let sweat_bead = mix(0.75, 1.20, p1_a * 0.6 + p2_b * 0.4);
            out.rough_broad = mix(out.rough_broad, max(out.rough_broad * 0.66, 0.24), sweat_eff * 0.55);
            out.rough_sharp = mix(out.rough_sharp, 0.11, sweat_eff * 0.72);
            out.sharp_w = clamp(out.sharp_w + sweat_eff * 0.26 * sweat_bead, 0.0, 0.58);
            out.skin_f0 = mix(out.skin_f0, 0.036, sweat_eff * 0.50);
        }

        // ---- 10. Vellus Peach-Fuzz Mask & Melanin-Adaptive SSSS Diffusion Weight ----
        let vellus_face = clamp(cheek_m * 0.95 + ear_m * 0.80 + (1.0 - t_zone) * 0.55, 0.0, 1.0) * (1.0 - lip_zone);
        out.vellus_mask = select(0.28, vellus_face, is_face) * smoothstep(0.26, 0.44, out.rough_broad);
        if (HF_NPC_REALISM && sweat_exert > 0.01) {
            out.vellus_mask = out.vellus_mask * (1.0 - clamp(sweat_exert * 0.65, 0.0, 0.65));
        }
        let mel_sss = mix(1.0, 0.66, out.melanin);
        if (is_face || is_lips) {
            let tight_zone = max(max(socket_m, nostril_m), mouth_slit);
            out.sss_strength = mix(0.72, 1.0, 1.0 - out.thickness * 0.32) * mix(1.0, 0.48, tight_zone) * mel_sss;
            if (HF_NPC_REALISM) {
                if (out.flush_scatter > 0.01) {
                    out.sss_strength = min(out.sss_strength * mix(1.0, 1.12, out.flush_scatter), 1.0);
                } else if (out.flush_scatter < -0.01) {
                    out.sss_strength = out.sss_strength * mix(1.0, 0.86, clamp(-out.flush_scatter, 0.0, 1.0));
                }
            }
        } else {
            // Smoothly feather SSSS radius across collar/wrist `body_skin_mask` (zero abrupt 1-px SSSS cliff!)
            let body_mask_w = smoothstep(0.45, 0.82, out.body_skin_mask);
            out.sss_strength = 0.74 * mel_sss * body_mask_w;
        }
    } else {
        // ---- Teeth, Micro-Weave Cloth, and Leather/Gear ----
        var comb_xy = nt.xy * select(max(mat.params.z, 0.85), 0.62, is_human_dna);
        if (generated) { comb_xy = nt.xy; }

        if (role == HERO_ROLE_TEETH) {
            if (oral_page) {
                comb_xy = nt.xy;
                let depth = 1.0 - smoothstep(0.01, 0.13, in.head_local_ao.z);
                var aperture = mix(0.28, 0.84, enamel) * (1.0 - 0.55 * depth);
                if (hero_is_portrait(inst.rig_info.y)) {
                    // Both rows share a bind-space seam. Their front crowns
                    // occupy separate bands on the dental chart. Use the jaw
                    // for lower-row exposure even without NPC realism.
                    let lower = smoothstep(0.14, 0.20, in.uv.y);
                    let jaw = saturate(hero_morph_w(slot, 39u));
                    let lift = saturate(max(hero_morph_w(slot, 62u), hero_morph_w(slot, 63u)));
                    let opening = smoothstep(0.015, 0.48, jaw + 0.5 * lift);
                    let side = smoothstep(0.038, 0.107, abs(in.head_local_ao.x));
                    let front = smoothstep(0.003, 0.086, in.head_local_ao.z);
                    let reach = (1.0 - 0.89 * side) * (0.23 + 0.77 * front);

                    // The upper lip shades the incisal edge. A dropped jaw
                    // exposes the lower row to a wider cone of overhead light.
                    let edge = oral_mask.b * enamel;
                    let clearance = 0.08 + 0.22 * edge + 0.18 * lift
                        + lower * (0.08 + 0.86 * jaw);
                    let sun = 1.0 - smoothstep(clearance - 0.12, clearance + 0.14, look.key_dir.y);
                    let exposed = reach * mix(0.32, 1.0, opening);
                    let crown = mix(0.35, 1.0, smoothstep(0.68, 0.97, oral_mask.a));
                    // Fitted enamel carries its local contact visibility in
                    // the spare oral byte. Tongue and unmarked charts stay open.
                    let contact = saturate(in.normal_root.w * (255.0 / 120.0));
                    out.pore_cav = mix(1.0, crown * contact, enamel);
                    let enamel_tint = mix(vec3f(0.95, 0.86, 0.78), vec3f(0.88, 0.94, 1.0), edge);
                    let bounced = mix(vec3f(0.76, 0.53, 0.48), vec3f(1.0), reach);
                    out.albedo *= mix(vec3f(1.16, 1.02, 1.0), enamel_tint * bounced, enamel);
                    let light = 0.25 + exposed * (0.30 + 0.24 * sun);
                    let soft = 0.68 + 0.63 * exposed;
                    aperture *= mix(soft, light, enamel);
                    // The tongue shares the dental chart, but the tissue channel
                    // identifies its wet surface. In bind space the lip seam is
                    // about 0.12 head heights forward of the eyes. The jaw opens
                    // by 0.12 head heights and retracts the tongue by another 0.05.
                    // Integrate the visible strip of sky from the middle of the gap.
                    let tissue = oral_mask.g * (1.0 - enamel);
                    let drop = saturate(max(hero_morph_w(slot, 48u), hero_morph_w(slot, 49u)));
                    let half_gap = 0.061 * jaw + 0.012 * (lift + drop);
                    let recess = max(0.012, 0.12 - in.head_local_ao.z + 0.024 * jaw);
                    let window = half_gap * inverseSqrt(half_gap * half_gap + recess * recess);
                    let visible = window * (1.0 - 0.89 * side);
                    // The opening admits diffuse light even when the lip blocks
                    // the sun. Keep the red return in shadow and the saliva
                    // highlight on the exposed part of the tongue.
                    let mucosa = 0.08 + 0.83 * visible;
                    aperture = mix(aperture, mucosa, tissue);
                    out.albedo *= mix(vec3f(1.0), vec3f(1.04, 1.18, 1.13), tissue);
                    // Retain the authored crown relief and interproximal grooves.
                    comb_xy *= 1.0 + 0.15 * enamel;
                }
                out.ao *= aperture * mix(0.65, 1.0, oral_mask.a);
                out.rough_broad = clamp(oral_mask.r, 0.16, 0.72);
                out.rough_sharp = max(0.12, 0.6 * out.rough_broad);
                out.sharp_w = mix(0.04, 0.08, enamel);
                out.mouth_spec_damp = aperture;
                out.mouth_env_damp = 0.12 * aperture;
                if (HF_NPC_REALISM) {
                    let deep_cav = depth * (0.45 + 0.55 * mouth_open);
                    out.ao = clamp(out.ao * (1.0 - 0.35 * deep_cav), 0.08, 1.0);
                    let front_enamel = enamel * (1.0 - depth) * smoothstep(0.10, 0.55, mouth_open);
                    out.rough_sharp = mix(out.rough_sharp, 0.10, front_enamel * 0.65);
                    out.sharp_w = clamp(out.sharp_w + front_enamel * 0.10, 0.0, 0.24);
                }
                if (hero_is_portrait(inst.rig_info.y)) {
                    let wet_tissue = oral_mask.g * (1.0 - enamel);
                    out.mouth_spec_damp *= mix(0.24, 0.42, wet_tissue);
                }
            } else if (is_human_dna) {
                // `prim 5 (dna_teeth_gums)` merges teeth (`COLOR_0 = [180,120,210]`, `thick=0.71, root=0.47`)
                // and tongue (`COLOR_0 = [120,180,170]`, `thick=0.47, root=0.71`)! Separate them cleanly so
                // the tongue NEVER renders as an icy white-enamel slab inside parted mouths (`Panel 8`)!
                let is_tongue = in.normal_root.w > 0.58 || in.world_thick.w < 0.58;
                out.metal = 0.0;
                if (is_tongue) {
                    out.albedo = vec3<f32>(0.24, 0.085, 0.085);
                    out.rough_broad = 0.44;
                    out.rough_sharp = 0.28;
                    out.sharp_w = 0.04;
                    out.ao = clamp(out.ao * select(0.20, mix(0.18, 0.12, mouth_open), HF_NPC_REALISM), select(0.10, 0.07, HF_NPC_REALISM), 0.22);
                    out.mouth_spec_damp = select(0.14, 0.10, HF_NPC_REALISM);
                    out.mouth_env_damp = 0.03;
                } else {
                    let hy_t = in.head_local_ao.y;
                    let gum_mask = clamp(smoothstep(-0.256, -0.242, hy_t) + smoothstep(-0.306, -0.320, hy_t), 0.0, 1.0);
                    out.albedo = mix(vec3<f32>(0.76, 0.72, 0.65), vec3<f32>(0.30, 0.12, 0.12), gum_mask);
                    out.rough_broad = mix(0.28, 0.44, gum_mask);
                    out.rough_sharp = 0.16;
                    out.sharp_w = mix(0.07, 0.03, gum_mask);
                    let oral_depth = smoothstep(0.095, 0.015, in.head_local_ao.z);
                    let upper_lip_sh = smoothstep(-0.290, -0.240, hy_t);
                    let corner_dark = smoothstep(0.038, 0.078, abs(in.head_local_ao.x));
                    let cav_m = clamp(oral_depth * 0.44 + upper_lip_sh * 0.24 + corner_dark * 0.62, 0.0, 1.0);
                    out.ao = clamp(out.ao * mix(0.68, 0.18, cav_m) * mix(1.0, 0.62, gum_mask), 0.14, 0.70);
                    out.mouth_spec_damp = mix(0.46, 0.12, cav_m);
                    out.mouth_env_damp = 0.06;
                    if (HF_NPC_REALISM) {
                        let lip_cover = upper_lip_sh * mix(0.42, 0.14, mouth_open);
                        let deep_cav = clamp(oral_depth * 0.62 + corner_dark * 0.72 + lip_cover, 0.0, 1.0);
                        out.ao = clamp(out.ao * mix(1.0, 0.42, deep_cav * (0.35 + 0.65 * mouth_open)), 0.08, 0.72);
                        let front_tooth = (1.0 - oral_depth) * (1.0 - corner_dark) * (1.0 - gum_mask) * smoothstep(0.10, 0.55, mouth_open);
                        out.rough_sharp = mix(out.rough_sharp, 0.10, front_tooth * 0.72);
                        out.sharp_w = clamp(out.sharp_w + front_tooth * 0.14, 0.0, 0.24);
                        out.mouth_spec_damp = mix(out.mouth_spec_damp, max(out.mouth_spec_damp, 0.68), front_tooth * 0.65);
                    }
                }
            } else {
                out.albedo = mix(out.albedo, out.albedo * vec3<f32>(1.03, 0.96, 0.84), 0.46);
                out.rough_broad = 0.28;
                out.rough_sharp = 0.18;
                out.sharp_w = 0.08;
                out.metal = 0.0;
                // Keep deep oral corridor & mouth corners dark (`|hl.x| > 0.065`), while lifting front
                // incisors (`0.58 -> 0.22`) so wide-open speaking mouths show natural warm ivory teeth!
                let oral_depth = smoothstep(0.120, 0.015, in.head_local_ao.z);
                let upper_lip_sh = smoothstep(-0.292, -0.245, in.head_local_ao.y);
                let corner_dark = smoothstep(0.052, 0.095, abs(in.head_local_ao.x));
                let cav_m = clamp(oral_depth * 0.55 + upper_lip_sh * 0.32 + corner_dark * 0.65, 0.0, 1.0);
                out.ao = clamp(out.ao * mix(0.58, 0.22, cav_m), 0.18, 0.62);
                out.mouth_spec_damp = mix(0.52, 0.14, cav_m);
                out.mouth_env_damp = 0.16;
                if (HF_NPC_REALISM) {
                    let deep_cav = clamp(oral_depth * 0.68 + corner_dark * 0.74 + upper_lip_sh * mix(0.40, 0.14, mouth_open), 0.0, 1.0);
                    out.ao = clamp(out.ao * mix(1.0, 0.40, deep_cav * (0.35 + 0.65 * mouth_open)), 0.08, 0.64);
                    let front_tooth = (1.0 - oral_depth) * (1.0 - corner_dark) * smoothstep(0.10, 0.55, mouth_open);
                    out.rough_sharp = mix(out.rough_sharp, 0.10, front_tooth * 0.72);
                    out.sharp_w = clamp(out.sharp_w + front_tooth * 0.14, 0.0, 0.24);
                    out.mouth_spec_damp = mix(out.mouth_spec_damp, max(out.mouth_spec_damp, 0.68), front_tooth * 0.65);
                    out.mouth_env_damp = 0.08;
                }
            }
        } else if (out.is_cloth) {
            let fitted_shoe = hero_is_portrait(inst.rig_info.y) && !cloth_page
                && abs(in.world_thick.w * 255.0 - 149.0) < 0.5;
            let is_shoe = !cloth_page && (local_h < 0.14 || fitted_shoe);
            if (cloth_page) {
                comb_xy = nt.xy;
            }
            let cloth_fade = 1.0 - smoothstep(1.1, 3.8, dist);
            if (is_shoe) {
                // Shoes and hems keep their own material: a forced gloss (roughness 0.42) and the
                // skin's pore grain lit them cream in every backlit view.
                out.sheen_str = 0.0;
                if (fitted_shoe) {
                    // Ankle-relative metres. UV0 remains on the source
                    // leather, piping or outsole swatch as the foot bends.
                    let p = in.head_local_ao.xyz;
                    let ax = abs(p.x);
                    let details = 1.0 - smoothstep(0.0009, 0.0036, max(pixel_span.x, pixel_span.y));
                    let sole = 1.0 - smoothstep(0.028, 0.034, p.y);
                    let welt = 1.0 - smoothstep(0.0017, 0.0044, abs(p.y - 0.033));
                    let toe = p.z + 7.2 * ax * ax - 0.179;
                    let heel = 0.070 - p.z - 0.79 * p.y;
                    let vamp = min(0.030 - ax + 0.042 * (0.136 - p.z), 0.174 - p.z);
                    let trim = max(heel, max(toe, vamp));
                    let face = smoothstep(0.040, 0.067, p.y);
                    let lip = smoothstep(0.130, 0.143, p.y);
                    let guard = smoothstep(-0.001, 0.001, trim) * face;
                    let thread = sin(1056.0 * (p.z + p.x + 0.73 * p.y));
                    let seam = 1.0 - smoothstep(0.0004, 0.0015, abs(trim - 0.0023));
                    let stitch = seam * smoothstep(-0.51, -0.12, thread) * face * details;
                    let grain = hskin_vnoise2((p.xz + p.y * vec2<f32>(0.75, 0.66)) * 218.0);
                    let knit = cos((p.x + p.z + p.y * 0.76) * 2360.0) * cos((p.z - p.x) * 1750.0);
                    let panel = 0.73 + 0.30 * grain + details * 0.22 * knit;
                    let lace = in.uv.y > 0.75 && p.y > 0.052;
                    let edge = 0.21 + 0.79 * smoothstep(0.0008, 0.0021, abs(p.y - 0.021));
                    let rim = 0.42 + 0.58 * smoothstep(0.004, 0.014, p.y);
                    let rubber = mix(sqrt(max(out.albedo, vec3<f32>(0.0))), vec3<f32>(0.52, 0.55, 0.53), 0.46);
                    let upper = out.albedo * mix(panel, 0.59 + 0.25 * grain, guard) * (1.0 - 0.58 * lip);
                    out.albedo = mix(upper + vec3<f32>(0.055) * stitch, rubber * edge * rim, sole) * (1.0 - 0.43 * welt);
                    if (lace) {
                        out.albedo = rubber * (0.61 + 0.24 * grain + 0.11 * knit * details);
                    }
                    out.rough_broad = mix(0.86 - 0.22 * guard, 0.72, sole);
                    out.rough_sharp = 0.57;
                    out.sharp_w = 0.02;
                }
                if (HF_NPC_REALISM && rain_wet > 0.02) {
                    let shoe_wet = rain_wet * mix(0.45, 1.0, up_expo);
                    out.albedo = out.albedo * mix(1.0, 0.72, shoe_wet);
                    out.rough_broad = mix(out.rough_broad, 0.18, shoe_wet * 0.68);
                    out.rough_sharp = 0.10;
                    out.sharp_w = shoe_wet * 0.26;
                }
            } else {
                // Lift dark tailored fabric/blazer albedo floor & ensure natural wool/twill sheen!
                if (!cloth_page) {
                    out.albedo = max(out.albedo, vec3<f32>(0.018, 0.018, 0.020));
                }
                let cloth_kind = (iflags >> HERO_CLOTH_KIND_SHIFT) & 3u;
                var w_scale = 28.0;
                var w_norm = 0.48;
                var w_cav = 0.30;
                var base_r = 0.84;
                var sh_str = 0.40;
                var sh_r = 0.66;
                var c_trans = 0.08;
                if (cloth_kind == 1u) {
                    w_scale = 24.0; w_norm = 0.58; w_cav = 0.38; base_r = 0.88; sh_str = 0.50; sh_r = 0.76; c_trans = 0.07;
                } else if (cloth_kind == 2u) {
                    w_scale = 30.0; w_norm = 0.54; w_cav = 0.34; base_r = 0.80; sh_str = 0.34; sh_r = 0.62; c_trans = 0.02;
                } else if (cloth_kind == 3u) {
                    w_scale = 22.0; w_norm = 0.68; w_cav = 0.44; base_r = 0.92; sh_str = 0.60; sh_r = 0.82; c_trans = 0.03;
                }

                // Derivative-aware weave anti-aliasing (completely eliminates shirt lapel moire!)
                // On Unified DNA (`is_human_dna`), 2K fabric normals are already baked per garment,
                // so keep procedural micro-weave ultra-subtle (`0.18x`) to avoid zebra moire stacking!
                // The resident shirt covers a quarter of the crowd atlas.
                // Filter its weave by thread spacing (32 threads per tile)
                // rather than by individual normal texels.
                let knit = hero_is_portrait(inst.rig_info.y) && !cloth_page
                    && (mat.flags & HERO_M_ATLAS) != 0u
                    && abs(in.world_thick.w * 255.0 - 150.0) < 0.5
                    && in.head_local_ao.y > 0.90;
                if (knit) {
                    w_scale = 38.0;
                    w_norm = 0.32;
                }
                let weave_rate = max(length(duvx * w_scale), length(duvy * w_scale))
                    * select(256.0, 32.0, knit);
                let aa_fade = cloth_fade * (1.0 - smoothstep(0.32, 0.88, weave_rate));
                let dna_cloth_w = select(1.0, 0.18, is_human_dna);
                var fuzz_h = 1.04;
                if (!cloth_page && aa_fade > 0.005) {
                    let w_uv = in.uv * w_scale;
                    let weave = textureSampleGrad(h_cloth_weave, h_samp_repeat, w_uv, duvx * w_scale, duvy * w_scale);
                    comb_xy = comb_xy + (weave.rg * 2.0 - 1.0) * (w_norm * aa_fade * dna_cloth_w);
                    out.pore_cav = mix(1.0, mix(0.68, 1.0, weave.b), w_cav * aa_fade * select(1.0, 0.35, is_human_dna));
                    fuzz_h = mix(0.76, 1.32, weave.a);
                }
                out.rough_broad = select(clamp(base_r, 0.68, 0.96), out.rough_broad, cloth_page);
                out.sheen_str = sh_str * fuzz_h * select(1.0, 0.62, is_human_dna);
                out.sheen_rough = sh_r;
                out.cloth_trans = c_trans;
                if (knit && max(pixel_span.x, pixel_span.y) < 0.009) {
                    // Follow the welded armhole through the stride. Keep the
                    // folds in bind metres so they cross UV islands intact.
                    let p = in.head_local_ao.xyz;
                    let footprint = max(pixel_span.x, pixel_span.y);
                    let fade = 1.0 - smoothstep(0.003, 0.009, footprint);
                    let seam = (1.0 - in.normal_root.w) * fade;
                    out.ao *= 1.0 - seam;
                    let x = abs(p.x);
                    let arm = smoothstep(0.11, 0.18, x) * (1.0 - smoothstep(0.23, 0.32, x));
                    let tension = p.y - 1.355 - 0.38 * (x - 0.20) - 0.12 * p.z;
                    let a = hskin_crease(tension, 0.014);
                    let b = hskin_crease(tension + 0.033 - 0.22 * (x - 0.20), 0.009);
                    let gather = arm * fade * (a.y + 0.62 * b.y);
                    let fall = hskin_vnoise2(vec2f(p.x + 0.4 * p.z, p.y - 0.2 * p.z) * 38.0) - 0.5;
                    out.albedo *= 1.0 - 0.19 * seam - 0.085 * gather + 0.072 * fall * fade;
                    out.rough_broad = clamp(out.rough_broad + 0.06 * fall * fade, 0.68, 0.96);
                    // The wool panel and the turned collar share an atlas
                    // swatch. Set the wale spacing in bind metres so a
                    // sleeve boundary cannot change its size or direction.
                    let neck = vec2f(p.x, p.z + 0.011);
                    let r = max(length(neck), 0.005);
                    let collar = smoothstep(1.397, 1.434, p.y) * (1.0 - smoothstep(0.099, 0.117, r));
                    let bend = 0.36 * p.x * p.x + 0.042 * p.x;
                    let tuck = smoothstep(0.95, 1.02, p.y) * (1.0 - smoothstep(1.2, 1.31, p.y));
                    let fold_a = hskin_crease(p.y - 1.060 - bend - 0.14 * p.x, 0.011);
                    let fold_b = hskin_crease(p.y - 1.142 - bend + 0.32 * p.x, 0.015);
                    let hip = smoothstep(-0.042, 0.11, p.x);
                    let fold = mix(fold_a, fold_b, hip) * (tuck * fade);
                    let along = (1.0 - collar) * (1.0 - smoothstep(0.16, 0.225, x));
                    let placket = hskin_crease(r + 0.43 * (p.y - 1.41) - 0.108, 0.0031)
                          * smoothstep(1.363, 1.396, p.y) * (1.0 - smoothstep(1.416, 1.445, p.y));
                    let direction = vec3f(neck.y, 0.0, -neck.x) / r;
                    let wool = vec2f(along, collar) * (1.0 - smoothstep(0.00068, 0.00225, footprint));
                    var ridge = 0.0;
                    var slope = vec2f(0.);
                    if (wool.x > 0.) {
                        let rib = p.x * 1403.0;
                        ridge += wool.x * cos(rib);
                        slope.x = sin(rib) * wool.x * 0.088;
                    }
                    if (wool.y > 0.) {
                        let rib = atan2(neck.x, select(neck.y, 0.005, r <= 0.005)) * 86.0;
                        ridge += wool.y * cos(rib);
                        slope.y = sin(rib) * wool.y * 0.244;
                    }
                    // Comb in the surface tangent plane. Compute the slope
                    // from bind-space derivatives so it follows a bent arm.
                    let fibre = vec3f(slope.x, 0., 0.) + direction * slope.y
                              + vec3f(0., 1., 0.) * (0.26 * fold.x + 0.075 * placket.x);
                    let du = cross(world_dy, ng);
                    let dv = cross(ng, world_dx);
                    let det = dot(du, world_dx);
                    let grad = (dot(fibre, local_dx) * du + dot(fibre, local_dy) * dv)
                        * (sign(det) / max(0.22 * abs(det), 1e-10));
                    let bump = vec2f(dot(grad, t_vec), -dot(grad, b_vec));
                    comb_xy += clamp(bump, vec2f(-0.39), vec2f(0.39));
                    let melange = hskin_vnoise2(vec2f(p.x + p.z * 0.32, p.y - p.z * 0.17)
                                                    * vec2f(175., 693.)) - 0.5;
                    let fleck = (1.0 - smoothstep(0.00058, 0.0025, footprint)) * melange;
                    out.albedo *= 1.0 + 0.054 * ridge + 0.236 * fleck - 0.184 * fold.y
                                 - fade * (0.18 * collar + 0.285 * placket.y);
                    out.pore_cav *= 1.0 - fade * (0.14 * placket.y + 0.114 * collar);
                    out.sheen_str *= 1.0 + 0.35 * fleck;
                }
                if (hero_is_portrait(inst.rig_info.y) && cloth_page) {
                    // The stitched seams and yarn direction are in the
                    // garment's own normal map. Add low-frequency gathers
                    // in the rest frame, with no pattern drift on a stride.
                    let p = in.head_local_ao.xyz;
                    let footprint = max(pixel_span.x, pixel_span.y);
                    let fade = 1.0 - smoothstep(0.0032, 0.008, footprint);
                    // Use the garment's UVs for the nap so the threads bend
                    // with the surface. Only grazing fuzz survives minification.
                    let weave_gain = select(1.42, 1.18, shorts);
                    comb_xy = clamp(comb_xy * weave_gain, vec2<f32>(-0.64), vec2<f32>(0.64));
                    if (footprint < 0.006) {
                        let weave = vec2<f32>(p.x + 0.44 * p.z, p.y - 0.27 * p.z);
                        let yarn = hskin_vnoise2(weave * vec2<f32>(165.0, 351.0)) - 0.5;
                        let contrast = 1.0 - smoothstep(0.001, 0.006, footprint);
                        out.albedo *= 1.0 + 0.094 * contrast * yarn;
                        out.rough_broad = clamp(out.rough_broad + 0.070 * contrast * yarn, 0.47, 0.94);
                    }
                    if (footprint < 0.002) {
                        let density = select(18.0, 15.0, shorts);
                        let yarn = textureSampleGrad(h_cloth_weave, h_samp_repeat,
                            in.uv * density, duvx * density, duvy * density);
                        let nap = 1.0 - smoothstep(0.00048, 0.002, footprint);
                        comb_xy += (yarn.rg * 2.0 - 1.0) * (0.23 * nap);
                        out.pore_cav *= 1.0 - (1.0 - yarn.b) * 0.18 * nap;
                        out.sheen_str *= 1.0 + (yarn.a - 0.5) * 0.49 * nap;
                    }
                    if (!shorts) {
                        let hem = smoothstep(0.932, 1.024, p.y) * (1.0 - smoothstep(1.25, 1.41, p.y));
                        let front = smoothstep(0.04, 0.11, abs(p.z));
                        let curve = 0.54 * p.x * p.x + 0.018 * sin(9.0 * p.x);
                        let a = hskin_crease(p.y - 1.06 - 0.154 * p.x - curve, 0.010);
                        let b = hskin_crease(p.y - 1.15 + 0.44 * p.x - 0.66 * curve, 0.016);
                        let c = hskin_crease(p.y - 1.204 - 0.51 * p.x - 0.42 * curve, 0.012);
                        let side = smoothstep(-0.07, 0.16, p.x);
                        let g = a * (1.0 - 0.72 * side) + 0.83 * (b * side + c * (1.0 - side));
                        let weight = fade * hem * (0.5 + 0.5 * front);
                        out.albedo *= 1.0 - weight * 0.17 * g.y;
                        comb_xy += vec2<f32>(-0.051 * sign(p.x), 0.23) * g.x * weight;
                    }
                }

                // (`--npc-realism`) Deterministic per-citizen street-worn garment wear & crease breakup:
                // subtle worn denim/cotton knees, shoulder seams, cuffs, and fuzz sheen variation
                // strictly within calibrated dielectric albedo bounds [0.03..0.85] (zero muddy caricature).
                if (HF_NPC_REALISM) {
                    let c_seed = hero_hash21(vec2<f32>(
                        f32(inst.mesh_slice.x & 4095u) * 0.13 + f32(inst.rig_info.z & 255u) * 1.73,
                        f32((iflags >> 10u) & 255u) * 0.41 + 3.7,
                    ));
                    let wear_amt = mix(0.20, 0.85, c_seed);
                    let h_norm = clamp(max(local_h, 0.0) / max(inst.pos_scale.w * 1.72, 0.5), 0.0, 1.0);
                    let knee_w = exp(-hskin_sq((h_norm - 0.30) / 0.068)) * smoothstep(0.55, 0.90, out.ao);
                    let shoulder_w = exp(-hskin_sq((h_norm - 0.79) / 0.055)) * smoothstep(0.15, 0.72, up_expo);
                    let cuff_w = exp(-hskin_sq((h_norm - 0.13) / 0.042));
                    let wear_zone = clamp(knee_w * select(0.65, 1.0, cloth_kind == 2u) + shoulder_w * 0.72 + cuff_w * 0.58, 0.0, 1.0) * wear_amt;
                    let wear_page = select(1.0, 0.40, cloth_page);
                    var crease_v = 0.5;
                    if (cloth_fade > 0.005) {
                        crease_v = hskin_vnoise2(in.uv * 15.0 + vec2<f32>(c_seed * 17.0, h_norm * 5.0));
                        let joint_band = clamp(knee_w + exp(-hskin_sq((h_norm - 0.54) / 0.085)) * 0.65, 0.0, 1.0);
                        let crease_ao = mix(1.0, mix(0.93, 1.02, crease_v), joint_band * cloth_fade * wear_amt * 0.75 * wear_page);
                        out.ao = clamp(out.ao * crease_ao, 0.24, 1.0);
                    }
                    let base_alb = out.albedo;
                    let lum_c = lk_luma(base_alb);
                    let wash_mul = mix(0.965, 1.035, fract(c_seed * 7.31));
                    let fade_target = mix(base_alb, vec3<f32>(lum_c), 0.22) * 1.065;
                    let worn_alb = mix(base_alb * wash_mul, fade_target, wear_zone * 0.42 * wear_page);
                    out.albedo = clamp(worn_alb, min(base_alb, vec3<f32>(0.03)), max(base_alb, vec3<f32>(0.85)));
                    let r_delta = (select(-0.035, 0.028, cloth_kind == 1u || cloth_kind == 3u) * wear_zone + (c_seed - 0.5) * 0.05) * wear_page;
                    out.rough_broad = clamp(out.rough_broad + r_delta, 0.62, 0.96);
                    out.sheen_str = out.sheen_str * mix(0.84, 1.18, fract(c_seed * 13.7 + crease_v * 0.35));
                }

                if (rain_wet > 0.02) {
                    if (HF_NPC_REALISM) {
                        // Top-down graded porous fabric rain soak (`porosity * height_grade`) + slick rain-film sheen.
                        var porosity = 0.82;
                        if (cloth_kind == 1u) {
                            porosity = 0.90;
                        } else if (cloth_kind == 2u) {
                            porosity = 0.95;
                        } else if (cloth_kind == 3u) {
                            porosity = 0.92;
                        }
                        let wet_f = hero_rain_height_grade(rain_wet, local_h, inst.pos_scale.w, ng.y, out.ao);
                        out.albedo = out.albedo * mix(1.0, 1.0 - 0.50 * porosity, wet_f);
                        out.rough_broad = mix(out.rough_broad, 0.44, wet_f * 0.72);
                        out.rough_sharp = mix(0.26, 0.14, up_expo);
                        out.sharp_w = clamp(out.sharp_w + wet_f * 0.24, 0.0, 0.36);
                        out.sheen_str = out.sheen_str * mix(1.0, 0.35, wet_f);
                    } else {
                        let wet_f = rain_wet * mix(0.30, 1.0, up_expo);
                        out.albedo = out.albedo * mix(1.0, 0.58, wet_f);
                        out.rough_broad = mix(out.rough_broad, 0.52, wet_f * 0.65);
                        out.sheen_str = out.sheen_str * mix(1.0, 0.45, wet_f);
                    }
                }
            }
        } else {
            if (rain_wet > 0.02) {
                out.rough_broad = mix(out.rough_broad, 0.18, rain_wet * 0.55);
            }
        }

        // (`--npc-realism`) Physically grounded foot-to-pavement sole contact AO on standing/walking heroes.
        if (HF_NPC_REALISM && (iflags & HERO_IFLAG_SEATED) == 0u && role != HERO_ROLE_TEETH && local_h < 0.24) {
            let h_foot = max(local_h, 0.0);
            let h_t = smoothstep(0.0, 0.22, h_foot);
            let down_w = mix(1.0, 0.60, clamp(ng.y, 0.0, 1.0));
            let foot_ao = mix(1.0 - 0.52 * down_w, 1.0, h_t);
            out.ao = clamp(out.ao * foot_ao, 0.18, 1.0);
            out.sole_env_damp = mix(0.35, 1.0, smoothstep(0.0, 0.08, h_foot));
        }

        let nw0 = normalize(t_vec * comb_xy.x - b_vec * comb_xy.y + ng * max(nt.z, 0.16));
        let g_soft_c = smoothstep(0.04, 0.28, dot(ng, v));
        var nw = select(ng, normalize(mix(ng, nw0, mix(0.25, 1.0, g_soft_c))), all(nw0 == nw0));
        let snv_c = dot(nw, v);
        if (snv_c < 0.14) {
            nw = normalize(nw + v * (0.14 - snv_c));
        }
        out.n_diff = nw;
        out.n_spec = nw;
    }

    // The separable subsurface blur only on near faces: its radius is under two pixels past
    // `HERO_SSS_FAR_M`, where the pass (people_hero.rs `encode_ssss`) is left out and the skin
    // carries its own specular again.
    out.sss_strength = out.sss_strength * surface_diffusion * (1.0 - smoothstep(HERO_SSS_FAR_M - 2.0, HERO_SSS_FAR_M, dist));
    if (HF_PORTRAIT && (inst.rig_info.y & HERO_JOB_REDUCED) != 0u) {
        // Keep the scattering pass for a conversation at arm's length.
        // Match the draw's centre so no fragment loses its specular.
        let centre = inst.pos_scale.xyz + vec3<f32>(0.0, 1.0, 0.0);
        if (distance(centre, hframe.cam_pos.xyz) > 2.2) {
            out.sss_strength = 0.0;
        }
        if (out.profile_skin) {
            out.n_diff = normalize(mix(ng, out.n_diff, 0.22));
            out.n_spec = normalize(mix(ng, out.n_spec, 0.58));
            out.rough_broad = max(0.49, out.rough_broad);
            out.rough_sharp = max(0.36, out.rough_sharp);
        }
    }
    return out;
}

// Unified dermal / cloth diffuse + optional specular shading in ONE lighting pass:
// shares `iv`, `vis_key`, `ind_irr`, `cl`, and one clustered local-light loop across diffuse
// and specular (eliminating 2x shadow PCF, 2x SSAO/ambient, and 2x light loops on cloth and
// mid-distance skin while keeping `n_diff` / `n_spec` distinct for dot products).
fn hskin_lobes(s: HeroSkinSample, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>) -> vec3<f32> {
    let weight = select(s.sharp_w * s.ridge_mask, s.sharp_w, s.profile_skin);
    if (s.collection_surface) {
        return collection_skin(n, v, l, f0, s.rough_broad, s.rough_sharp, weight);
    }
    return hero_ggx(n, v, l, f0, s.rough_broad) * (1.0 - s.sharp_w * 0.45)
        + hero_ggx(n, v, l, f0, s.rough_sharp) * weight;
}

fn hskin_shade_combined(in: HeroVertOut, s: HeroSkinSample, iv: IvEval, dist: f32, with_spec: bool) -> vec3<f32> {
    let world = in.world_thick.xyz;
    let v = normalize(hframe.cam_pos.xyz - world);
    let n_d = s.n_diff;
    let n_s = s.n_spec;
    let ng = s.ng_world;
    let nv_d = max(dot(n_d, v), 1e-4);
    let nv_s = max(dot(n_s, v), 1e-4);
    let slot = hero_slot(in.hero_aux);

    let sm_enc = hero_sm_enclosure_iv(world, iv);
    let out_w = 1.0 - sm_enc;
    let cloth_f0 = select(0.04, 0.018, s.is_cloth && s.rough_broad > 0.70);
    let dielectric = s.is_skin || s.generated_eye;
    let f0_d = select(mix(vec3<f32>(cloth_f0), s.albedo, s.metal), vec3<f32>(s.skin_f0), dielectric);
    let f0_s = select(
        select(mix(vec3<f32>(cloth_f0), s.albedo, s.metal), vec3<f32>(0.042), s.role == HERO_ROLE_TEETH),
        vec3<f32>(s.skin_f0),
        dielectric,
    );
    let wrap_gain = select(1.05, 0.72, HF_SSS) * select(1.0, 0.36, s.is_dna);
    let sigma = HSKIN_MFP_MM / HSKIN_FEATURE_MM;
    let broad_old = select(1.0, 1.0 - s.sharp_w * 0.45, s.is_skin || s.role == HERO_ROLE_TEETH);
    let broad_w = select(broad_old, 1.0 - s.sharp_w, s.profile_skin);
    let sharp_eff = select(s.sharp_w * s.ridge_mask, s.sharp_w, s.profile_skin);
    let vellus_col = mix(s.albedo, vec3<f32>(1.0, 0.91, 0.80), 0.68);
    let sheen_tint = select(
        sqrt(max(s.albedo, vec3<f32>(0.0))),
        mix(s.albedo * 1.45 + vec3<f32>(0.012), sqrt(max(s.albedo, vec3<f32>(0.008))), 0.26),
        s.is_dna && s.is_cloth,
    );
    var flush_sss_tint = vec3<f32>(1.0);
    if (HF_NPC_REALISM) {
        if (s.flush_scatter > 0.005) {
            flush_sss_tint = vec3<f32>(1.0 + 0.28 * s.flush_scatter, 1.0 - 0.14 * s.flush_scatter, 1.0 - 0.22 * s.flush_scatter);
        } else if (s.flush_scatter < -0.005) {
            let p_sc = -s.flush_scatter;
            flush_sss_tint = vec3<f32>(1.0 - 0.22 * p_sc, 1.0 - 0.03 * p_sc, 1.0 + 0.08 * p_sc);
        }
    }

    var diffuse_acc = vec3<f32>(0.0);
    var spec_acc = vec3<f32>(0.0);

    let l_key = look.key_dir.xyz;
    let nl_key_d = dot(n_d, l_key);
    let nl_key_s = dot(n_s, l_key);
    let vis_dom = select(1.0, hero_strand_dom_vis(world), HF_STRAND_HAIR && s.is_skin);
    let vis_key = hero_key_vis_iv(world, ng, dist, iv, hero_inset_limit(world, ng, slot)) * vis_dom;
    let e_key = look.key.xyz * vis_key;
    let is_thin_cart = smoothstep(0.70, 0.40, s.thickness);
    let e_key_back = look.key.xyz * vis_key * (is_thin_cart * out_w);

    if (s.is_skin) {
        let lambert = max(nl_key_d, 0.0);
        let sss_raw = hskin_terminator(nl_key_d, sigma, s.melanin) * wrap_gain * flush_sss_tint;
        let sss_wrap = mix(sss_raw, vec3<f32>(lk_luma(sss_raw)) * vec3<f32>(1.06, 0.98, 0.95), select(0.0, 0.54, s.is_dna));
        let dir_ao = mix(vec3<f32>(1.0), hskin_cavity_tint(s.ao, s.melanin), 0.20);
        let pore_dir = mix(1.0, s.pore_cav, 0.34);
        diffuse_acc = diffuse_acc + e_key * (vec3<f32>(lambert) + sss_wrap) * (s.albedo / HERO_PI) * (dir_ao * pore_dir);
        if (s.profile_skin) {
            // Use Earth Online's light, visibility and current exposure once.
            diffuse_acc += e_key * out_w * s.profile_transmission * s.albedo * mh_profile_phase(n_d, v, l_key);
        } else {
            diffuse_acc = diffuse_acc + e_key_back * hskin_backlit(n_d, v, l_key, s.thickness, s.albedo, s.melanin) * flush_sss_tint;
        }
        if (with_spec) {
            if (nl_key_s > 0.0) {
                let lobes = hskin_lobes(s, n_s, v, l_key, f0_s);
                spec_acc = spec_acc + e_key * nl_key_s * lobes * (s.pore_cav * s.mouth_spec_damp);
            }
            if (s.vellus_mask > 0.01 && nl_key_s > -0.35) {
                let h_k = normalize(l_key + v);
                let nh_k = max(dot(n_s, h_k), 0.0);
                let graz = pow(1.0 - nv_s, 3.4) * smoothstep(-0.35, 0.35, nl_key_s);
                let fuzz = hero_charlie_d(nh_k, 0.72) * graz * s.vellus_mask * 0.18;
                spec_acc = spec_acc + e_key * fuzz * vellus_col;
            }
        }
    } else {
        let lambert = max(nl_key_d, 0.0);
        let teeth_dir_ao = select(1.0, s.ao, s.role == HERO_ROLE_TEETH);
        diffuse_acc = diffuse_acc + e_key * lambert * (s.albedo * (1.0 - s.metal) / HERO_PI) * (s.pore_cav * teeth_dir_ao);
        if (s.cloth_trans > 0.005) {
            let back_c = pow(clamp(dot(-n_d, l_key) * 0.5 + 0.5, 0.0, 1.0), 2.0) * pow(clamp(dot(v, -l_key), 0.0, 1.0), 2.0);
            diffuse_acc = diffuse_acc + e_key_back * (s.albedo * s.cloth_trans * back_c);
        }
        if (with_spec && nl_key_s > 0.0) {
            let g_b = hero_ggx(n_s, v, l_key, f0_s, s.rough_broad) * broad_w;
            let g_s = select(vec3<f32>(0.0), hero_ggx(n_s, v, l_key, f0_s, s.rough_sharp) * s.sharp_w, s.sharp_w > 0.01);
            var spec = (g_b + g_s) * (s.pore_cav * s.mouth_spec_damp);
            if (s.collection_surface) {
                spec = collection_fabric(n_s, v, l_key, s.rough_broad, sheen_tint, s.sheen_str, spec);
            } else if (s.sheen_str > 0.01) {
                spec += hskin_cloth_sheen(n_s, v, l_key, s.sheen_rough) * s.sheen_str * sheen_tint;
            }
            spec_acc += e_key * nl_key_s * spec;
        }
    }

    let l_rim = look.rim_dir.xyz;
    let profile = h_instances[slot].rig_info.y;
    let generated = HF_PORTRAIT && (profile & HERO_JOB_CLOSEUP) != 0u;
    if (hero_is_portrait(profile) || (generated && (s.is_skin || s.generated_eye))) {
        diffuse_acc += hero_sky_fill(n_d, out_w) * (s.albedo * s.ao * (1.0 - s.metal));
    } else if (out_w > 0.005) {
        let nl_rim_d = max(dot(n_d, l_rim), 0.0);
        if (nl_rim_d > 0.0) {
            diffuse_acc = diffuse_acc + look.rim.xyz * (nl_rim_d * out_w) * (s.albedo * (1.0 - s.metal) / HERO_PI);
        }
        if (with_spec) {
            let nl_rim_s = max(dot(n_s, l_rim), 0.0);
            if (nl_rim_s > 0.0) {
                if (s.profile_skin) {
                    spec_acc += look.rim.xyz * (nl_rim_s * out_w) * hskin_lobes(s, n_s, v, l_rim, f0_s)
                        * (s.pore_cav * s.mouth_spec_damp);
                } else {
                    spec_acc = spec_acc + look.rim.xyz * (nl_rim_s * out_w) * hero_ggx(n_s, v, l_rim, f0_s, s.rough_broad) * (broad_w * s.pore_cav * s.mouth_spec_damp);
                }
            }
        }
    }

    var local_diff = vec3<f32>(0.0);
    let portrait_skin = hero_is_portrait(h_instances[slot].rig_info.y) && s.profile_skin;
    let cl = hero_light_cluster(world);
    let opposing = saturate(0.34 - ng.y);
    var nearby = vec3<f32>(0.0);
    if (portrait_skin && cl.y > 0u) {
        var missing = 1.0;
        if (look.ao_params.x > 0.5 && slot < arrayLength(&h_ground_bounce)) {
            missing = saturate(1.0 - h_ground_bounce[slot].w / 6.0);
        }
        let floor_share = 0.084 * (1.0 - n_d.y) * missing;
        let pigment = sqrt(clamp(s.albedo, vec3<f32>(0.0), vec3<f32>(1.0)));
        let folds = dot(s.portrait_folds, vec2<f32>(0.19, 0.61));
        nearby = floor_share + pigment * (0.044 + opposing * folds);
    }
    for (var k = 0u; k < cl.y; k = k + 1u) {
        let li = sky_lights[sky_clusters[cl.x + k]];
        let d = li.pos - world;
        let dist_l = max(length(d), 1e-3);
        let l = d / dist_l;
        let e = hero_local_light_e(li, l, dist_l);
        if (e <= 1e-5) {
            continue;
        }
        let is_int_diff = sm_enc > 0.05 && li.kind >= 4u && li.cos_outer < 0.0;
        let int_scale = select(1.0, mix(1.0, s.ao, 0.60) * mix(1.0, select(0.26, 1.0, HF_CROWD_LAMPS), sm_enc), is_int_diff);
        let rad_raw = li.color * (e * int_scale);
        let rl = lk_luma(rad_raw);
        let rad = select(rad_raw, rad_raw * (5.0 / max(rl, 1e-4)), rl > 5.0);
        let nl_d = dot(n_d, l);
        let nl_s = dot(n_s, l);
        if (s.is_skin) {
            let sss_l_raw = hskin_terminator(nl_d, sigma, s.melanin) * wrap_gain * flush_sss_tint;
            let sss_l = mix(sss_l_raw, vec3<f32>(lk_luma(sss_l_raw)) * vec3<f32>(1.06, 0.98, 0.95), select(0.0, 0.54, s.is_dna));
            let dir_ao = mix(vec3<f32>(1.0), hskin_cavity_tint(s.ao, s.melanin), 0.20);
            var local_irr = vec3<f32>(max(nl_d, 0.0)) + sss_l;
            if (portrait_skin) {
                // Only an overhead source illuminates the opposing
                // cheek and lower lip in this approximation. Its colour
                // and attenuation are applied once with the direct term.
                local_irr += max(l.y, 0.0) * (1.0 - saturate(nl_d)) * nearby;
            }
            local_diff += rad * local_irr * (s.albedo / HERO_PI) * dir_ao;
            if (s.profile_skin) {
                local_diff += min(rad, vec3<f32>(2.0)) * s.profile_transmission * s.albedo * mh_profile_phase(n_d, v, l);
            } else {
                local_diff = local_diff + min(rad, vec3<f32>(2.0)) * hskin_backlit(n_d, v, l, s.thickness, s.albedo, s.melanin) * flush_sss_tint * (0.65 * is_thin_cart);
            }
            if (with_spec) {
                if (nl_s > 0.0) {
                    let lobes = hskin_lobes(s, n_s, v, l, f0_s);
                    spec_acc = spec_acc + rad * nl_s * lobes * (s.pore_cav * s.mouth_spec_damp);
                }
                if (s.vellus_mask > 0.01 && nl_s > -0.30) {
                    let h_l = normalize(l + v);
                    let nh_l = max(dot(n_s, h_l), 0.0);
                    let graz_l = pow(1.0 - nv_s, 3.4) * smoothstep(-0.30, 0.35, nl_s);
                    spec_acc = spec_acc + rad * (hero_charlie_d(nh_l, 0.72) * graz_l * s.vellus_mask * 0.14) * vellus_col;
                }
            }
        } else {
            if (nl_d > 0.0) {
                let teeth_dir_ao = select(1.0, s.ao, s.role == HERO_ROLE_TEETH);
                local_diff = local_diff + rad * nl_d * (s.albedo * (1.0 - s.metal) / HERO_PI) * (s.pore_cav * teeth_dir_ao);
            }
            if (with_spec && nl_s > 0.0) {
                let g_b = hero_ggx(n_s, v, l, f0_s, s.rough_broad) * broad_w;
                let g_s = select(vec3<f32>(0.0), hero_ggx(n_s, v, l, f0_s, s.rough_sharp) * s.sharp_w, s.sharp_w > 0.01);
                var spec = (g_b + g_s) * (s.pore_cav * s.mouth_spec_damp);
                if (s.collection_surface) {
                    spec = collection_fabric(n_s, v, l, s.rough_broad, sheen_tint, s.sheen_str, spec);
                } else if (s.sheen_str > 0.01) {
                    spec += hskin_cloth_sheen(n_s, v, l, s.sheen_rough) * s.sheen_str * sheen_tint;
                }
                spec_acc += rad * nl_s * spec;
            }
        }
    }
    if (sm_enc > 0.05 && !HF_CROWD_LAMPS) {
        let ld_l = lk_luma(local_diff);
        let alb_l = max(lk_luma(s.albedo), 0.02);
        let cap_d = alb_l * 1.45;
        if (ld_l > cap_d) {
            let soft_d = cap_d + (ld_l - cap_d) * 0.28;
            local_diff = local_diff * (soft_d / max(ld_l, 1e-4));
        }
    }
    diffuse_acc = diffuse_acc + local_diff;

    let ind_base = hero_indirect_irradiance_iv(world, n_d, dist, iv);
    var ind_irr_d = max(ind_base + hskin_ground_bounce(slot, n_d) * out_w, vec3<f32>(0.0));
    if (portrait_skin) {
        // Keep the broad return from the incident field. Restrict the
        // additional return in the folds to surfaces facing the lit
        // cheek or lower lip and leave their contact shadows intact.
        let spread = 1.0 - saturate(nl_key_d) * vis_key;
        let facing = out_w * max(l_key.y, 0.0);
        let folds = dot(s.portrait_folds, vec2<f32>(0.83, 0.58));
        let return_light = vec3<f32>(0.94, 0.81, 0.74)
            + vec3<f32>(1.0, 0.84, 0.75) * (facing * opposing * folds);
        // Sky and ground are already in the shared field. Only the
        // opposing tissue supplies an additional diffuse reflection.
        let backscatter = clamp(s.albedo * 1.6, vec3f(0.12), vec3f(0.52));
        ind_irr_d *= vec3f(1.0) + return_light * spread * backscatter;
    }
    if (hero_is_portrait(h_instances[slot].rig_info.y) && s.role == HERO_ROLE_TEETH) {
        let occluded = 1.0 - max(dot(n_d, l_key), 0.0) * vis_key;
        // Light reflected by the lips and cheeks reaches the recessed
        // teeth and the top of the tongue. More light returns
        // from enamel as the lips part. The pigment attenuates
        // each exchange, including the second one between teeth.
        let lip = vec3f(0.028, 0.0077, 0.0048);
        let bounce = s.albedo * (vec3f(0.194, 0.147, 0.13) + s.albedo * vec3f(0.35, 0.33, 0.31));
        let opening = smoothstep(0.036, 0.31, s.ao);
        let fill = ind_irr_d * mix(0.68, 2.12, opening) + e_key * (0.036 * opening);
        diffuse_acc += fill * ((lip + bounce) / HERO_PI) * (occluded * occluded * s.pore_cav);
    }
    let dfg_d = hero_dfg(nv_d, s.rough_broad);
    let fss_d = f0_d * dfg_d.x + vec3<f32>(dfg_d.y);
    let kd = (vec3<f32>(1.0) - fss_d) * (1.0 - s.metal);
    // The collection mask already supplies cavity visibility through s.ao.
    let cav_d = select(s.pore_cav, mix(1.0, s.pore_cav, 0.65), s.is_skin && !s.collection_surface);
    let cavity = select(cav_d, 1.0, s.collection_surface && s.is_skin);
    let ao_rgb = select(vec3<f32>(s.ao), hskin_cavity_tint(s.ao, s.melanin), s.is_skin);
    diffuse_acc = diffuse_acc + ind_irr_d * kd * (s.albedo / HERO_PI) * (ao_rgb * cavity);
    let diff_out = min(select(vec3<f32>(0.0), max(diffuse_acc, vec3<f32>(0.0)), all(diffuse_acc == diffuse_acc)), vec3<f32>(32.0));

    if (!with_spec) {
        return diff_out;
    }

    let ind_irr_s = max(ind_base + hskin_ground_bounce(slot, n_s) * out_w, vec3<f32>(0.0));
    let dfg_s_broad = select(dfg_d, hero_dfg(nv_s, s.rough_broad), s.is_skin);
    let fss_s_broad = f0_s * dfg_s_broad.x + vec3<f32>(dfg_s_broad.y);
    let ao_spec = s.ao * s.pore_cav * s.mouth_spec_damp;

    let refl = reflect(-v, n_s);
    let physical = s.collection_surface || s.generated_eye;
    var reflected = hero_surface_env_iv(world, refl, s.rough_broad, iv, physical);
    if (s.generated_eye) {
        // Use the same enclosure and probe as the fitted wet cornea.
        // Keep the sky reflection local to the exposed tear film.
        let sky = smoothstep(-0.06, 0.10, refl.y) * (1.0 - sm_enc);
        let dome = hero_sh(refl) * (lk_phys() * sky / HERO_PI);
        reflected = max(reflected, dome);
        let probe = hero_probe_sample(refl, s.rough_broad);
        reflected = mix(reflected, probe.rgb, probe.w * (1.0 - iv.seal_sky));
    }
    let env_broad = hero_env_occluded(reflected, ind_irr_s) * fss_s_broad * broad_w;
    var env_sharp = vec3<f32>(0.0);
    if (sharp_eff > 0.01) {
        let dfg_s = hero_dfg(nv_s, s.rough_sharp);
        let fss_s = f0_s * dfg_s.x + vec3<f32>(dfg_s.y);
        env_sharp = hero_env_occluded(hero_surface_env_iv(world, refl, s.rough_sharp, iv, s.collection_surface), ind_irr_s) * fss_s * sharp_eff;
    }
    let env_teeth_scale = select(1.0, 0.06, s.role == HERO_ROLE_TEETH);
    let env_vis = hskin_environment_visibility(s, nv_s, in.head_local_ao.w);
    spec_acc = spec_acc + (env_broad * env_vis.x + env_sharp * env_vis.y) * (ao_spec * env_teeth_scale * s.mouth_env_damp * s.sole_env_damp);

    if (s.vellus_mask > 0.01) {
        spec_acc = spec_acc + ind_irr_s * pow(1.0 - nv_s, 3.8) * s.vellus_mask * 0.042 * vellus_col * s.ao * env_vis.z;
    }
    if (s.sheen_str > 0.01) {
        spec_acc = spec_acc + ind_irr_s * pow(1.0 - nv_s, 3.2) * (s.sheen_str * 0.14) * sheen_tint * s.ao;
    }

    let spec_out = min(select(vec3<f32>(0.0), max(spec_acc, vec3<f32>(0.0)), all(spec_acc == spec_acc)), vec3<f32>(18.0));
    return diff_out + spec_out;
}

fn hskin_fill_visibility(ao: f32, face: bool) -> f32 {
    return mix(select(0.76, 0.68, face), 1.0, clamp(ao, 0.22, 1.0));
}

// The face has a local hemisphere measurement at each vertex. The
// diffuse path allows light scattered through nearby tissue. For sky
// reflection replace that factor with each specular lobe's visibility.
// Keep the atlas cavity, local lights and direct sun independent.
fn hskin_environment_visibility(s: HeroSkinSample, nv: f32, ao: f32) -> vec3<f32> {
    if (!s.profile_skin || ao >= 1.0) {
        return vec3<f32>(1.0);
    }
    let visible = clamp(ao, 0.0, 1.0);
    return vec3<f32>(mh_specular_occlusion(nv, s.rough_broad, visible),
                     mh_specular_occlusion(nv, s.rough_sharp, visible),
                     visible) / hskin_fill_visibility(visible, true);
}

// Compute crisp unblurred dual-lobe pore-ridge-masked specular + vellus peach-fuzz for `hero_sss_mask_fs` (skin only).
fn hskin_shade_spec_iv(in: HeroVertOut, s: HeroSkinSample, iv: IvEval, dist: f32) -> vec3<f32> {
    let world = in.world_thick.xyz;
    let v = normalize(hframe.cam_pos.xyz - world);
    let n = s.n_spec;
    let ng = s.ng_world;
    let nv = max(dot(n, v), 1e-4);
    let slot = hero_slot(in.hero_aux);

    let f0 = vec3<f32>(s.skin_f0);
    let broad_w = select(1.0 - s.sharp_w * 0.45, 1.0 - s.sharp_w, s.profile_skin);
    let sharp_eff = select(s.sharp_w * s.ridge_mask, s.sharp_w, s.profile_skin);
    let vellus_col = mix(s.albedo, vec3<f32>(1.0, 0.91, 0.80), 0.68);

    var spec_acc = vec3<f32>(0.0);

    let l_key = look.key_dir.xyz;
    let nl_key = dot(n, l_key);
    let vis_dom = select(1.0, hero_strand_dom_vis(world), HF_STRAND_HAIR);
    let vis_key = hero_key_vis_iv(world, ng, dist, iv, hero_inset_limit(world, ng, slot)) * vis_dom;
    let e_key = look.key.xyz * vis_key;

    if (nl_key > 0.0) {
        let lobes = hskin_lobes(s, n, v, l_key, f0);
        spec_acc = spec_acc + e_key * nl_key * lobes * (s.pore_cav * s.mouth_spec_damp);
    }
    if (s.vellus_mask > 0.01 && nl_key > -0.35) {
        let h_k = normalize(l_key + v);
        let nh_k = max(dot(n, h_k), 0.0);
        let graz = pow(1.0 - nv, 3.4) * smoothstep(-0.35, 0.35, nl_key);
        let fuzz = hero_charlie_d(nh_k, 0.72) * graz * s.vellus_mask * 0.18;
        spec_acc = spec_acc + e_key * fuzz * vellus_col;
    }

    let sm_enc = hero_sm_enclosure_iv(world, iv);
    let out_w = 1.0 - sm_enc;
    let l_rim = look.rim_dir.xyz;
    let nl_rim = max(dot(n, l_rim), 0.0);
    let profile = h_instances[slot].rig_info.y;
    let generated = HF_PORTRAIT && (profile & HERO_JOB_CLOSEUP) != 0u;
    if (!hero_is_portrait(profile) && !generated && nl_rim > 0.0 && out_w > 0.005) {
        if (s.profile_skin) {
            spec_acc += look.rim.xyz * (nl_rim * out_w) * hskin_lobes(s, n, v, l_rim, f0)
                * (s.pore_cav * s.mouth_spec_damp);
        } else {
            spec_acc = spec_acc + look.rim.xyz * (nl_rim * out_w) * hero_ggx(n, v, l_rim, f0, s.rough_broad) * (broad_w * s.pore_cav * s.mouth_spec_damp);
        }
    }

    let cl = hero_light_cluster(world);
    for (var k = 0u; k < cl.y; k = k + 1u) {
        let li = sky_lights[sky_clusters[cl.x + k]];
        let d = li.pos - world;
        let dist_l = max(length(d), 1e-3);
        let l = d / dist_l;
        let nl = dot(n, l);
        let e = hero_local_light_e(li, l, dist_l);
        if (e <= 1e-5) {
            continue;
        }
        let is_int_diff = sm_enc > 0.05 && li.kind >= 4u && li.cos_outer < 0.0;
        let int_scale = select(1.0, mix(1.0, s.ao, 0.60) * mix(1.0, select(0.26, 1.0, HF_CROWD_LAMPS), sm_enc), is_int_diff);
        let rad_raw = li.color * (e * int_scale);
        let rl = lk_luma(rad_raw);
        let rad = select(rad_raw, rad_raw * (5.0 / max(rl, 1e-4)), rl > 5.0);
        if (nl > 0.0) {
            let lobes = hskin_lobes(s, n, v, l, f0);
            spec_acc = spec_acc + rad * nl * lobes * (s.pore_cav * s.mouth_spec_damp);
        }
        if (s.vellus_mask > 0.01 && nl > -0.30) {
            let h_l = normalize(l + v);
            let nh_l = max(dot(n, h_l), 0.0);
            let graz_l = pow(1.0 - nv, 3.4) * smoothstep(-0.30, 0.35, nl);
            spec_acc = spec_acc + rad * (hero_charlie_d(nh_l, 0.72) * graz_l * s.vellus_mask * 0.14) * vellus_col;
        }
    }

    let ind_irr = max(hero_indirect_irradiance_iv(world, n, dist, iv) + hskin_ground_bounce(slot, n) * out_w, vec3<f32>(0.0));
    let dfg = hero_dfg(nv, s.rough_broad);
    let fss = f0 * dfg.x + vec3<f32>(dfg.y);
    let ao_spec = s.ao * s.pore_cav * s.mouth_spec_damp;

    let refl = reflect(-v, n);
    let env_broad = hero_env_occluded(hero_surface_env_iv(world, refl, s.rough_broad, iv, s.collection_surface), ind_irr) * fss * broad_w;
    var env_sharp = vec3<f32>(0.0);
    if (sharp_eff > 0.01) {
        let dfg_s = hero_dfg(nv, s.rough_sharp);
        let fss_s = f0 * dfg_s.x + vec3<f32>(dfg_s.y);
        env_sharp = hero_env_occluded(hero_surface_env_iv(world, refl, s.rough_sharp, iv, s.collection_surface), ind_irr) * fss_s * sharp_eff;
    }
    let env_vis = hskin_environment_visibility(s, nv, in.head_local_ao.w);
    spec_acc = spec_acc + (env_broad * env_vis.x + env_sharp * env_vis.y) * (ao_spec * s.mouth_env_damp);

    if (s.vellus_mask > 0.01) {
        spec_acc = spec_acc + ind_irr * pow(1.0 - nv, 3.8) * s.vellus_mask * 0.042 * vellus_col * s.ao * env_vis.z;
    }

    return min(select(vec3<f32>(0.0), max(spec_acc, vec3<f32>(0.0)), all(spec_acc == spec_acc)), vec3<f32>(18.0));
}

fn hero_skin_eval(in: HeroVertOut, is_front: bool) -> vec4<f32> {
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
    // Solid opaque skin/cloth/teeth/gear mesh (hair/brows/lashes are split into `hair_core`/`hair_fringe`):
    // no fragment `discard` here so Apple TBDR hardware Early-Z/HSR rejects occluded pedestrians!
    let world = in.world_thick.xyz;
    let dist = length(world - hframe.cam_pos.xyz);
    let iv = hero_eval_iv(world);
    let s = hskin_resolve(in, duvx, duvy, is_front, false, iv.seal_sky);
    let want_spec = !(HF_SSS && s.is_skin && s.sss_strength > 0.001);
    let lit = hskin_shade_combined(in, s, iv, dist, want_spec);
    return vec4<f32>(hero_apply_fog_iv(world, lit, iv), 1.0);
}

@fragment
fn hero_skin_fs(in: HeroVertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return hero_skin_eval(in, is_front);
}

struct HeroSssMaskOut {
    @location(0) mask: vec4<f32>,
    @location(1) spec: vec4<f32>,
};

@fragment
fn hero_sss_mask_fs(in: HeroVertOut, @builtin(front_facing) is_front: bool) -> HeroSssMaskOut {
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
    let world = in.world_thick.xyz;
    let dist = length(world - hframe.cam_pos.xyz);
    if (dist >= HERO_SSS_FAR_M) {
        discard;
    }
    let early_role = hero_role_id(in.packed_tag);
    let early_vflags = hero_vflags(in.packed_tag);
    if (early_role == HERO_ROLE_TEETH || early_role == HERO_ROLE_GEAR
        || (early_role == HERO_ROLE_CLOTH && (early_vflags & HERO_VF_HD_BODY) == 0u)) {
        discard;
    }
    let iv = hero_eval_iv(world);
    let s = hskin_resolve(in, duvx, duvy, is_front, true, iv.seal_sky);
    if (s.alpha < 0.5 || !s.is_skin || s.sss_strength <= 0.001) {
        discard;
    }
    let z_view = max(dot(world - look.cam_pos.xyz, look.cam_fwd.xyz), 0.01);
    let oct_n = hero_oct_encode(normalize(s.n_diff));
    let fog_f = hero_fog_factor_iv(world, iv);
    let spec = hskin_shade_spec_iv(in, s, iv, dist) * (1.0 - fog_f);

    var out: HeroSssMaskOut;
    out.mask = vec4<f32>(s.sss_strength, z_view, oct_n.x, oct_n.y);
    out.spec = vec4<f32>(spec, 1.0);
    return out;
}
