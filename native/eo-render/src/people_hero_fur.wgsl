// Dedicated LOD0 Hero Standalone 6-Shell Volumetric Vellus Peach-Fuzz & Fuzzy Wool Shader (`people_hero.rs`).
//
// Prepended with `look_common.wgsl`, `sky_common.wgsl`, feature constants
// (`HF_HD_HEAD`, `HF_SSS`, `HF_EYES`, `HF_HAIR_HQ`, `HF_HERO_CAST`, `HF_WRINKLES`, `HF_FUR`),
// and `people_hero_common.wgsl`.
//
// Architecture (v4):
//  - Completely standalone tiny WGSL module (keeps Apple Metal compiler IR safe!).
//  - Reads the ALREADY-skinned `hero_skinned_vb` directly as a 6-shell instanced draw
//    (`instance_index = 0..6`, ZERO extra skinning compute!), rendered ONLY for hero
//    NPCs within `7.5 m` of the camera and composited cleanly AFTER SSSS (premultiplied
//    alpha blending, depth-tested `GreaterEqual`, depth-write OFF).
//  - Facial shell dot-stubble has been REMOVED in v4 (replaced by real 3D slanted individual
//    whisker blades `HERO_GROOM_STUBBLE = 4` in `people_hero_hair.wgsl`!).
//  - Two physically calibrated micro-hair regimes driven by `h_fur_shells` (`fur-fiber-shells.png`):
//      1. **Ultra-Fine Backlit Vellus Peach-Fuzz** (`1.7 mm`, cheeks/jaw/ears/nose bridge):
//         strictly grazing-silhouette ONLY (`pow(1 - N*V, 3.2)`), invisible straight-on,
//         catching luminous golden sunlit backlit rim halos!
//      2. **3D Fuzzy Wool / Tweed / Knit Sweater Nap** (`2.8..3.4 mm` for knit/wool, `1.0 mm`
//         whisper-rim for close-up cotton/denim): soft gravity-draped clumped fibers with
//         backlit rim glow & root self-shadowing (strictly excluding bare V-neck/neck/wrist
//         skin via `h_hd_body_albedo.a`!).

const HFUR_SHELLS: f32 = 6.0;
const HFUR_MAX_DIST: f32 = 7.5;

struct HeroFurVertOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_shell: vec4<f32>,    // xyz = extruded world pos, w = shell_t (0..1)
    @location(1) normal_pad: vec4<f32>,     // xyz = surface normal, w = unused
    @location(2) fur_w: vec4<f32>,          // x = peach_w, y = 0.0, z = wool_w, w = fine_w
    @location(3) uv_dist: vec3<f32>,        // xy = uv, z = cam distance
    @location(4) @interpolate(flat) packed_tag: u32,
    @location(5) @interpolate(flat) hero_aux: u32,
};

fn hfur_sq(x: f32) -> f32 { return x * x; }

@vertex
fn hero_fur_vs(
    @location(0) world_thick: vec4<f32>,
    @location(1) normal_root: vec4<f32>,
    @location(2) tangent_sign: vec4<f32>,
    @location(3) head_local_ao: vec4<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) packed_tag: u32,
    @location(6) hero_aux: u32,
    @builtin(instance_index) shell_idx: u32,
) -> HeroFurVertOut {
    var out: HeroFurVertOut;
    out.clip = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.world_shell = vec4<f32>(world_thick.xyz, 0.0);
    out.normal_pad = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    out.fur_w = vec4<f32>(0.0);
    out.uv_dist = vec3<f32>(uv, 999.0);
    out.packed_tag = packed_tag;
    out.hero_aux = hero_aux;

    // Uniform per-draw-call early-out ONLY (never per-vertex! Partial-triangle early returns
    // stretch boundary triangles to off-screen clip corners). Every vertex in one `draw_indexed`
    // call shares the same `slot` and `inst`.
    let slot = hero_slot(hero_aux);
    let inst = h_instances[slot];
    let inst_center = inst.pos_scale.xyz + vec3<f32>(0.0, 1.35 * max(inst.pos_scale.w, 0.5), 0.0);
    let inst_dist = length(inst_center - hframe.cam_pos.xyz);
    if (!HF_FUR || inst_dist > HFUR_MAX_DIST + 1.2) {
        return out;
    }

    let world = world_thick.xyz;
    let dist = length(world - hframe.cam_pos.xyz);
    let iflags = inst.rig_info.w;
    let mat = h_materials[hero_mat_id(packed_tag)];
    var role = hero_role_id(packed_tag);
    if (role == HERO_ROLE_UNKNOWN) {
        role = (mat.flags >> HERO_M_ROLE_SHIFT) & 15u;
    }

    let shell_t = (f32(shell_idx) + 0.5) / HFUR_SHELLS;
    let nrm = select(vec3<f32>(0.0, 1.0, 0.0), normalize(normal_root.xyz), dot(normal_root.xyz, normal_root.xyz) > 1e-8);

    var fur_len = 0.0;
    var comb_dir = vec3<f32>(0.0, -0.35, 0.0);
    var peach_w = 0.0;
    var wool_w = 0.0;
    var fine_w = 0.0;

    if (role == HERO_ROLE_FACE_SKIN) {
        let face_dist_w = 1.0 - smoothstep(2.2, 4.2, dist);
        if (face_dist_w > 0.005) {
            let hl = head_local_ao.xyz;
            let ax = abs(hl.x);
            let hy = hl.y;
            let hz = hl.z;
            let head_env = smoothstep(1.25, 0.88, length(hl));
            // Strictly exclude eyes, vermilion lips, and nostrils so peach-fuzz NEVER sprouts over them!
            let eye_excl = exp(-hfur_sq((ax - 0.145) / 0.085) - hfur_sq((hy - 0.010) / 0.072));
            let lip_excl = exp(-hfur_sq(ax / 0.115) - hfur_sq((hy + 0.285) / 0.036));
            let nos_excl = exp(-hfur_sq((ax - 0.055) / 0.044) - hfur_sq((hy + 0.180) / 0.040));
            let allow_f = clamp(1.0 - max(max(eye_excl, lip_excl), nos_excl) * 1.45, 0.0, 1.0) * head_env;

            // Ultra-fine sunlit vellus peach-fuzz on cheeks, jawline, OUTER ear helix rim ONLY (strictly
            // excluding inner ear concha/tragus so shadowed ear folds NEVER get a white fur stencil!),
            // nose bridge & chin rim.
            let cheek_jaw = smoothstep(0.06, 0.18, ax) * smoothstep(-0.48, -0.34, hy) * smoothstep(0.24, 0.06, hy);
            let ear_helix = smoothstep(0.34, 0.41, ax) * exp(-hfur_sq((hy + 0.01) / 0.14)) * exp(-hfur_sq((hz + 0.27) / 0.16));
            let bridge_fuzz = exp(-hfur_sq(ax / 0.090) - hfur_sq((hy + 0.10) / 0.14)) * smoothstep(0.03, 0.14, hz) * 0.72;
            let chin_fuzz = exp(-hfur_sq(ax / 0.13) - hfur_sq((hy + 0.42) / 0.08)) * smoothstep(-0.04, 0.10, hz) * 0.62;
            peach_w = clamp((cheek_jaw + ear_helix + bridge_fuzz + chin_fuzz) * allow_f * face_dist_w, 0.0, 1.0);
            fur_len = 0.0013 * peach_w;
            comb_dir = vec3<f32>(0.0, -0.26, 0.0);
        }
    } else if (role == HERO_ROLE_CLOTH) {
        // Volumetric fur shells STRICTLY for fuzzy knit sweaters & Rocketbox tweed/wool jackets!
        // Smooth tailored Unified DNA jackets/blazers/shirts (`cloth_kind != 1`) stay shell-free
        // (eliminating giant speckled polka dots on DNA shoulders/lapels!), while DNA chunky knits
        // (`cloth_kind == 1`) get a delicate micro-fine rim-only halo (`1.8 mm`, upper body only).
        let local_y = world.y - inst.pos_scale.y;
        let is_dna = HF_HUMAN_DNA && (iflags & HERO_IFLAG_HUMAN_DNA) != 0u;
        let zone_w = select(smoothstep(0.14, 0.24, local_y), smoothstep(0.92, 1.04, local_y), is_dna);
        let cloth_kind = (iflags >> HERO_CLOTH_KIND_SHIFT) & 3u;
        let allow_cloth_fur = select(cloth_kind == 1u || cloth_kind == 3u, cloth_kind == 1u, is_dna);
        if (allow_cloth_fur) {
            let cloth_dist_w = 1.0 - smoothstep(4.5, HFUR_MAX_DIST, dist);
            wool_w = zone_w * cloth_dist_w;
            fur_len = select(select(0.0028, 0.0034, cloth_kind == 3u), 0.0018, is_dna) * wool_w;
            comb_dir = vec3<f32>(0.0, -0.45, 0.0);
        }
    }

    // ALWAYS extrude & project for every vertex of an in-range hero (`fur_len == 0` sits
    // flush on non-fur geometry so boundary triangles form seamless zero-stretch caps!).
    let drape = comb_dir - nrm * dot(comb_dir, nrm);
    let world_s = world + nrm * (fur_len * shell_t) + drape * (fur_len * shell_t * shell_t * 0.85);

    out.clip = zstab_project(world_s, hframe.view_proj, look.view_proj_rel, hframe.cam_pos.xyz, false, 8u, 0u);
    out.world_shell = vec4<f32>(world_s, shell_t);
    out.normal_pad = vec4<f32>(nrm, 0.0);
    out.fur_w = vec4<f32>(peach_w, 0.0, wool_w, fine_w);
    out.uv_dist = vec3<f32>(uv, dist);
    out.packed_tag = packed_tag;
    out.hero_aux = hero_aux;
    return out;
}

fn hero_fur_eval(in: HeroFurVertOut) -> vec4<f32> {
    if (!HF_FUR) {
        discard;
    }

    let peach_w = in.fur_w.x;
    let wool_w = in.fur_w.z;
    let fine_w = in.fur_w.w;
    let cloth_w = max(wool_w, fine_w);
    if (max(peach_w, cloth_w) < 0.015) {
        discard;
    }

    let uv = in.uv_dist.xy;
    let dist = in.uv_dist.z;
    let duvx = dpdx(uv);
    let duvy = dpdy(uv);

    let world = in.world_shell.xyz;
    let shell_t = in.world_shell.w;

    let v = normalize(hframe.cam_pos.xyz - world);
    var ng = normalize(in.normal_pad.xyz);
    if (dot(ng, v) < 0.0) {
        ng = -ng;
    }
    let nv = clamp(dot(ng, v), 0.0, 1.0);

    let mat = h_materials[hero_mat_id(in.packed_tag)];
    let vflags = hero_vflags(in.packed_tag);
    let hd_layer = hero_hd_layer(in.hero_aux);

    let l_key = look.key_dir.xyz;
    // Evaluate `iv_eval`, shadow PCF, and indirect irradiance STRICTLY AFTER all geometry/fade/
    // rim/fiber/strand discards so the 85-95% discarded shell fragments pay zero lighting cost!
    var lit = vec3<f32>(0.0);
    var alpha = 0.0;
    var iv = iv_empty();

    if (peach_w >= cloth_w) {
        // ---- Ultra-Fine Sunlit Grazing Vellus Peach-Fuzz ONLY (strictly shadow-gated, ZERO ear stencils!) ----
        let face_fade = 1.0 - smoothstep(2.0, 4.0, dist);
        let rim = pow(1.0 - nv, 3.0);
        if (face_fade <= 0.01 || rim < 0.04) {
            discard;
        }
        let p_scale = 5.8;
        let fur = textureSampleGrad(h_fur_shells, h_samp_repeat, uv * p_scale, duvx * (p_scale * 0.75), duvy * (p_scale * 0.75));
        let p_cut = 0.26 + shell_t * 0.64;
        let fiber = smoothstep(p_cut - 0.06, p_cut + 0.08, fur.a);
        if (fiber < 0.02) {
            discard;
        }
        let back_gate = smoothstep(0.22, 0.65, dot(v, -l_key));
        let pre_alpha = fiber * rim * peach_w * face_fade * (1.0 - shell_t * 0.38) * mix(0.16, 0.22, back_gate);
        if (pre_alpha < 0.008) {
            discard;
        }
        let key_day = smoothstep(0.08, 0.45, lk_luma(look.key.xyz));
        if (key_day <= 0.01) {
            discard;
        }
        iv = hero_eval_iv(world);
        let vis_key = hero_sun_vis_iv(world, ng, dist, iv);
        let sun_vis_w = smoothstep(0.06, 0.42, vis_key) * key_day;
        if (sun_vis_w <= 0.01) {
            discard;
        }
        alpha = clamp(pre_alpha * sun_vis_w, 0.0, 0.78);
        if (alpha < 0.008) {
            discard;
        }
        var skin_tone = vec3<f32>(0.62, 0.44, 0.35);
        if ((HF_HD_HEAD || HF_HUMAN_DNA) && (vflags & HERO_VF_HD_UV) != 0u && hd_layer < textureNumLayers(h_hd_albedo) && textureDimensions(h_hd_albedo).x > 1u) {
            skin_tone = textureSampleGrad(h_hd_albedo, h_samp_clamp, uv, i32(hd_layer), duvx, duvy).rgb;
        }
        let fuzz_col = mix(skin_tone, vec3<f32>(1.0, 0.88, 0.72), 0.72);
        let root_ao = mix(0.64, 1.0, shell_t) * mix(0.76, 1.0, fur.b);
        let back_tt = pow(clamp(dot(v, -l_key), 0.0, 1.0), 2.4);
        let wrap_key = 0.28 + 0.72 * clamp(dot(ng, l_key) * 0.5 + 0.5, 0.0, 1.0);
        let e_vellus = look.key.xyz * vis_key;
        let ind_irr = hero_indirect_irradiance_iv(world, ng, dist, iv);
        let sun_halo = 0.34 * wrap_key + back_tt * mix(1.25, 2.20, back_gate);
        lit = (e_vellus * sun_halo + ind_irr * 0.44) * (fuzz_col / HERO_PI) * root_ao;
    } else {
        // ---- Cloth: Delicate 3D Fuzzy Wool / Tweed / Knit Sweater Halo (+ subtle close-up cotton lint) ----
        let is_wool_knit = wool_w >= fine_w;
        let c_w = select(fine_w, wool_w, is_wool_knit);
        let cloth_fade = select(1.0 - smoothstep(1.5, 3.1, dist), 1.0 - smoothstep(4.2, 7.2, dist), is_wool_knit) * c_w;
        if (cloth_fade <= 0.01) {
            discard;
        }

        let slot = hero_slot(in.hero_aux);
        let inst = h_instances[slot];
        let is_dna = HF_HUMAN_DNA && (inst.rig_info.w & HERO_IFLAG_HUMAN_DNA) != 0u;
        let rim = pow(1.0 - nv, select(select(2.6, 1.85, is_wool_knit), 2.6, is_dna));
        let angle_w = select(select(rim * 0.20, 0.14 + 0.86 * rim, is_wool_knit), rim * 0.55, is_dna);
        let max_a = angle_w * cloth_fade * mix(0.42, 0.20, shell_t);
        if (max_a < 0.008) {
            discard;
        }

        // Read actual 2K body/atlas garment color AND strictly discard bare exposed skin (`body_albedo.a > 0.40`)!
        var base_col = mat.base.rgb;
        let use_hd_body = (HF_HD_HEAD || HF_HUMAN_DNA) && (vflags & HERO_VF_HD_BODY) != 0u
            && hd_layer < textureNumLayers(h_hd_body_albedo)
            && textureDimensions(h_hd_body_albedo).x > 1u;
        if (use_hd_body) {
            let alb = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv, i32(hd_layer), duvx, duvy);
            if (alb.a > 0.40) {
                discard; // bare V-neck / neck / forearm / wrist skin: NEVER sprout wool fur!
            }
            base_col = alb.rgb;
        } else if ((mat.flags & HERO_M_ATLAS) != 0u) {
            let alb = textureSampleGrad(h_atlas_albedo, h_samp_clamp, uv, max(mat.layer, 0), duvx, duvy);
            base_col = alb.rgb;
        }

        // Calibrated to `fur-fiber-shells.png`'s 128x128 strand density:
        // on Unified DNA chunky knits use micro-fine `w_scale = 32.0` + rim-only silhouette so
        // garments NEVER show giant leopard-spot polka dots!
        let w_scale = select(select(11.5, 7.5, is_wool_knit), 32.0, is_dna);
        let fur0 = textureSampleGrad(h_fur_shells, h_samp_repeat, uv * w_scale, duvx * (w_scale * 0.75), duvy * (w_scale * 0.75));
        let curl_off = vec2<f32>(fur0.g - 0.5, fur0.b - 0.5) * (0.018 * shell_t);
        let fur = textureSampleGrad(h_fur_shells, h_samp_repeat, uv * w_scale + curl_off, duvx * (w_scale * 0.75), duvy * (w_scale * 0.75));
        let strand_h = fur.r * mix(0.74, 1.05, fur.g);
        let w_cut = select(0.36 + shell_t * 0.56, 0.24 + shell_t * 0.68, is_wool_knit);
        let strand = smoothstep(w_cut - 0.06, w_cut + 0.08, strand_h);
        alpha = clamp(strand * max_a, 0.0, 0.78);
        if (strand < 0.02 || alpha < 0.008) {
            discard;
        }

        iv = hero_eval_iv(world);
        let sm_enc = hero_sm_enclosure_iv(world, iv);
        let vis_key = hero_sun_vis_iv(world, ng, dist, iv);
        let e_key = look.key.xyz * vis_key;
        let ind_irr = hero_indirect_irradiance_iv(world, ng, dist, iv);
        let back_tt = pow(clamp(dot(v, -l_key), 0.0, 1.0), 2.4);
        let wrap_key = 0.28 + 0.72 * clamp(dot(ng, l_key) * 0.5 + 0.5, 0.0, 1.0);

        let root_ao = mix(0.48, 1.0, shell_t * 0.65 + 0.35) * mix(0.72, 1.0, fur.b);
        let fiber_col = mix(base_col, min(base_col * 1.24 + vec3<f32>(0.045), vec3<f32>(0.93)), shell_t * 0.48);
        let rim_lit = e_key * (wrap_key + 0.85 * back_tt * (0.35 + 0.65 * rim)) * (1.0 - sm_enc * 0.90);
        lit = (rim_lit + ind_irr * 0.96) * (fiber_col / HERO_PI) * root_ao;

        let cl = hero_light_cluster(world);
        for (var k = 0u; k < cl.y; k = k + 1u) {
            let li = sky_lights[sky_clusters[cl.x + k]];
            let d = li.pos - world;
            let dist_l = max(length(d), 1e-3);
            let l = d / dist_l;
            let e = hero_local_light_e(li, l, dist_l);
            if (e <= 1e-4) {
                continue;
            }
            let wl = 0.25 + 0.75 * clamp(dot(ng, l) * 0.5 + 0.5, 0.0, 1.0);
            let rad_raw = li.color * e;
            let rl = lk_luma(rad_raw);
            let rad = select(rad_raw, rad_raw * (4.0 / max(rl, 1e-4)), rl > 4.0);
            lit = lit + rad * wl * (fiber_col / HERO_PI) * root_ao;
        }
    }

    let lit_safe = min(select(vec3<f32>(0.0), max(lit, vec3<f32>(0.0)), all(lit == lit)), vec3<f32>(12.0));
    let final_rgb = hero_apply_fog_iv(world, lit_safe, iv);
    // Premultiplied alpha output matching PREMULTIPLIED_ALPHA_BLENDING
    return vec4<f32>(final_rgb * alpha, alpha);
}

@fragment
fn hero_fur_fs(in: HeroFurVertOut) -> @location(0) vec4<f32> {
    return hero_fur_eval(in);
}
