// Fitted skin and oral surfaces, clothing and accessories.
//
// Prepended with `look_common.wgsl`, `sky_common.wgsl`, feature constants
// (`HF_HD_HEAD`, `HF_SSS`, `HF_EYES`, `HF_HAIR_HQ`, `HF_WRINKLES`, `HF_FUR`),
// and `people_hero_common.wgsl`.
//
// Surface maps come from the fitted collection. The morph pass supplies the
// ordinary atlas chart when the HD layers are disabled or unavailable.
// Expression, wetness and circulation are independent of map resolution.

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

// Filtered textile variation in the garment's rest frame.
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

// Garment crease slope and depth.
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

// The street round a hero's feet lighting them from below (precomputed once per active hero
// in `people_hero_ground_bounce.wgsl` -> `h_ground_bounce[slot]`, bit-identical to the 6-tap
// 0.9 m ring around `inst.pos_scale.xyz`), scaled per pixel by `(0.5 - 0.5 * n.y)`.
// The bounce cache can replace the rig's indirect irradiance. Evaluate
// the base light first so every ground estimate uses the same coverage.
fn hskin_rig_share() -> f32 { return 1.0; }

fn hskin_ground_bounce(slot: u32, n: vec3<f32>) -> vec3<f32> {
    if (look.ao_params.x < 0.5) {
        return vec3<f32>(0.0);
    }
    let lower = 0.5 - 0.5 * n.y;
    if (lower <= 0.02 || slot >= arrayLength(&h_ground_bounce)) {
        return vec3<f32>(0.0);
    }
    return h_ground_bounce[slot].rgb * lower * hskin_rig_share();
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
    is_cloth: bool,
    collection_surface: bool,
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
    out.flush_scatter = 0.0;
    out.sole_env_damp = 1.0;

    // Preserve rest-space textile gradients through the posed mesh.
    let local = in.head_local_ao.xyz * 0.22 + vec3f(0.0, 1.60, 0.04);
    let local_dx = dpdx(local);
    let local_dy = dpdy(local);
    let world_dx = dpdx(in.world_thick.xyz);
    let world_dy = dpdy(in.world_thick.xyz);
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

    var nt = vec3<f32>(0.0, 0.0, 1.0);
    let use_hd_body = HF_HD_HEAD && (vflags & HERO_VF_HD_BODY) != 0u
        && hd_layer < textureNumLayers(h_hd_body_albedo)
        && textureDimensions(h_hd_body_albedo).x > 1u;
    let use_hd_head = HF_HD_HEAD && !use_hd_body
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
    out.profile_skin = false;
    out.portrait_folds = vec2<f32>(0.0);
    out.profile_transmission = vec3<f32>(0.0);
    out.thickness = clamp(in.world_thick.w, 0.04, 1.0);

    // Vertex or explicit material roles identify the surface. The HD switch
    // selects its chart and auxiliary layers, never an alternate face shader.
    let mapped_skin = is_face_or_lip && (mat.flags & HERO_M_ATLAS) != 0u;
    let mapped_body = is_body && (mat.flags & HERO_M_ATLAS) != 0u;
    out.collection_surface = cloth_page || (is_skin && mapped_skin) || mapped_body;
    let authored = hero_is_portrait(inst.rig_info.y) && mapped_skin && is_face
        && abs(in.world_thick.w * 255.0 - 158.0) < 0.5;
    if (hero_is_portrait(inst.rig_info.y) && mapped_skin && is_skin && !authored) {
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
            // The body chart already carries pigment and roughness.
            let dry = 1.0 - rain_wet;
            out.rough_sharp = mix(out.rough_sharp, 0.49, dry);
            out.sharp_w = mix(0.024, out.sharp_w, rain_wet);
            out.skin_f0 = mix(0.019, out.skin_f0, rain_wet);
        }
        if (HF_NPC_REALISM && sweat_exert > 0.01) {
            out.rough_broad = mix(out.rough_broad, max(out.rough_broad * 0.72, 0.26), sweat_exert * 0.35);
            out.sharp_w = clamp(out.sharp_w + sweat_exert * 0.10, 0.0, 0.32);
        }
        out.sss_strength = 0.76 * mix(1.0, 0.66, out.melanin);
    } else if (mapped_skin) {
        // The ordinary atlas supplies albedo, normal and ORM. Only the
        // measured head can supply optical data and a separate wrinkle normal.
        let has_skin_aux = use_hd_head && hd_layer < textureNumLayers(h_skin_aux)
            && textureDimensions(h_skin_aux).x > 1u;
        let has_wrinkle_map = use_hd_head && !resident_skin && hd_layer < textureNumLayers(h_wrinkle_normal)
            && textureDimensions(h_wrinkle_normal).x > 1u;
        var skin_aux = vec4<f32>(0.54, 1.0, out.thickness, 0.50);
        if (has_skin_aux) {
            skin_aux = textureSampleGrad(h_skin_aux, h_samp_clamp, surface_uv, surface_layer, surface_dx, surface_dy);
        }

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
        var lip_w = select(0.0, 1.0, is_lips);
        if (use_hd_head) {
            let lip_geom = exp(-hskin_sq(ax / 0.092) - hskin_sq((hy + 0.285) / 0.018)) * smoothstep(0.04, 0.13, hz) * head_env;
            lip_w = smoothstep(0.24, 0.72, lip_geom);
        }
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
        var oral_cav = 0.0;
        if (use_hd_head && HF_NPC_REALISM && mouth_open > 0.02 && head_env > 0.01) {
            let oral_y = -0.286 - 0.018 * mouth_open;
            let oral_hy = mix(0.017, 0.052, mouth_open);
            oral_cav = exp(-hskin_sq(ax / (0.094 + 0.024 * mouth_open)) - hskin_sq((hy - oral_y) / oral_hy))
                * smoothstep(0.118, 0.036, hz) * head_env;
            let cav_str = oral_cav * mouth_open;
            inner_lip_ao = inner_lip_ao * (1.0 - 0.62 * cav_str);
            out.mouth_spec_damp = out.mouth_spec_damp * (1.0 - 0.82 * cav_str);
            out.mouth_env_damp = out.mouth_env_damp * (1.0 - 0.88 * cav_str);
        }

        // Only a calibrated head has measured distances in alpha and
        // conservative opposing-surface validity in blue. Older maps use
        // blue as relative thickness and have no measured transmission.
        let aux_thick = clamp(skin_aux.b, 0.14, 1.0);
        let marker = in.world_thick.w * 255.0;
        let regions = abs(marker - 158.0) < 0.5;
        out.profile_skin = is_face && mapped_skin && has_skin_aux
            && (abs(marker - 154.0) < 0.5 || abs(marker - 157.0) < 0.5 || regions);
        if (out.profile_skin) {
            out.skin_f0 = mh_skin_f0(marker, head_alpha, HSKIN_F0);
            let depth_cm = clamp(skin_aux.a, 0.0, 1.0);
            let valid = smoothstep(0.5, 0.98, skin_aux.b) * (1.0 - smoothstep(0.95, 1.0, depth_cm));
            out.thickness = mix(1.0, max(depth_cm, 0.14), valid);
            out.profile_transmission = mh_profile_transmittance(depth_cm) * valid;
        } else if (is_body) {
            out.thickness = max(aux_thick, 0.90);
        } else {
            let thin_cart = clamp(ear_m + nostril_m * 0.35, 0.0, 1.0);
            out.thickness = mix(max(aux_thick, 0.86), clamp(min(aux_thick, 1.0 - 0.72 * thin_cart), 0.18, 0.92), thin_cart);
        }

        // On the regional chart green is brow contact. The micro-cavity
        // response is already baked into the dielectric reflectance.
        let fade1 = 1.0 - smoothstep(1.25, 4.00, dist);
        let ao_floor = select(0.18, mix(0.18, 0.08, oral_cav * mouth_open), HF_NPC_REALISM);
        if (authored && out.profile_skin) {
            out.pore_cav = mix(1.0, skin_aux.g, fade1);
            out.ao = clamp(out.ao * inner_lip_ao, ao_floor, 1.0);
        } else {
            out.pore_cav = mix(1.0, clamp(skin_aux.g, 0.44, 1.0), fade1);
            out.ao = clamp(out.ao * mix(1.0, out.pore_cav, 0.50) * inner_lip_ao, ao_floor, 1.0);
        }
        out.ridge_mask = mix(1.0, clamp(0.32 + 0.78 * smoothstep(0.48, 0.90, out.pore_cav), 0.28, 1.08), fade1);

        // Optional source motion normals have their own UVs.
        var wrk_nxy = vec2<f32>(0.0);
        if (HF_WRINKLES && has_wrinkle_map && fade1 > 0.005) {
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
                let wn_map = textureSampleGrad(h_wrinkle_normal, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy).xy * 2.0 - 1.0;
                let expr_gain = select(
                    0.52,
                    mix(0.52, 0.86, clamp(max(w_scream, max(w_grimace, max(w_brow_dn, max(w_smile, inst.physiology.z)))), 0.0, 1.0)),
                    HF_NPC_REALISM,
                );
                wrk_nxy = wn_map * (wrk_w * expr_gain);
                let crease_scale = select(0.28, mix(0.28, 0.38, max(w_scream, w_grimace)), HF_NPC_REALISM);
                let crease_cap = select(0.18, 0.26, HF_NPC_REALISM);
                let crease_d = clamp(length(wn_map) * wrk_w * crease_scale, 0.0, crease_cap);
                out.ao = clamp(out.ao * (1.0 - crease_d), ao_floor, 1.0);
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

        // Retain the authored normal at separate diffuse and specular widths.
        var nt_diff = normalize(vec3<f32>(nt.xy * 0.68 + wrk_nxy * 0.48, max(nt.z, 0.22)));
        var nt_spec = normalize(vec3<f32>(nt.xy * 1.12 + wrk_nxy * 0.85, max(nt.z, 0.16)));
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
        let nw_d0 = normalize(t_vec * nt_diff.x - b_vec * nt_diff.y + ng * nt_diff.z + scm_world * 0.65);
        let nw_s0 = normalize(t_vec * nt_spec.x - b_vec * nt_spec.y + ng * nt_spec.z + scm_world);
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
        let roughness = select(out.rough_broad, 0.56, use_hd_head);
        let skin_r = clamp(max(select(roughness, skin_aux.r, has_skin_aux), select(0.45, 0.52, is_body)) + 0.07 * high_mel, 0.45, 0.78);
        // Authored roughness includes the actual vermilion boundaries.
        // Do not add a pigment-dependent roughness offset a second time.
        let head_r = select(mix(skin_r, 0.36, lip_w), clamp(skin_aux.r, 0.28, 0.84), has_skin_aux);
        let base_r = select(clamp(out.rough_broad, 0.28, 0.84), head_r, use_hd_head);
        let pit_dull = (1.0 - out.pore_cav) * 0.22;
        let mel_spec_damp = mix(1.0, 0.68, high_mel);
        out.rough_broad = clamp(base_r + pit_dull, 0.36, 0.84);
        out.rough_sharp = clamp(max(base_r * 0.62 + pit_dull * 0.28, mix(0.22, 0.31, high_mel)), 0.22, 0.50);
        out.sharp_w = (mix(0.11, 0.05, smoothstep(0.45, 0.66, skin_r)) * mel_spec_damp + lip_w * 0.06);
        if (out.profile_skin) {
            // The authored wet lid edge is much smoother than the cheek.
            // Keep a finite GGX width even in a quantized zero texel.
            let lobes = mh_profile_lobes(select(base_r, max(skin_aux.r, 0.02), regions));
            out.rough_sharp = lobes.x;
            out.rough_broad = lobes.y;
            out.sharp_w = lobes.z;
        }

        // (`--npc-realism`) Wet vermilion lip-crest specular catchlight (strictly on outer exposed lips,
        // never inside the dark oral cavity and never overriding calibrated `profile_skin`).
        if (HF_NPC_REALISM && !out.profile_skin && lip_w > 0.02) {
            let outer_lip = lip_w * (1.0 - oral_cav) * smoothstep(0.055, 0.130, hz);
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
        let forehead = exp(-hskin_sq(ax / 0.29) - hskin_sq((hy - 0.27) / 0.14)) * front * head_env;
        let nose = exp(-hskin_sq(ax / 0.080) - hskin_sq((hy + 0.11) / 0.12)) * smoothstep(0.02, 0.16, hz) * head_env;
        let temple = exp(-hskin_sq((ax - 0.24) / 0.085) - hskin_sq((hy - 0.10) / 0.10)) * smoothstep(-0.12, 0.10, hz) * head_env;
        let neck_vasc = smoothstep(-0.42, -0.56, hy) * smoothstep(-1.05, -0.78, hy) * smoothstep(-0.20, 0.08, hz) * head_env;
        let base_vasc = clamp(mix(0.35, 1.0, 1.0 - out.thickness * 0.65) * select(0.42, 1.0, is_face || is_lips), 0.0, 1.0);
        let real_vasc = clamp(mix(base_vasc * 0.65, 1.0, clamp(cheek_m * 0.95 + nose * 0.85 + ear_m * 0.90 + neck_vasc * 0.72, 0.0, 1.0)), 0.28, 1.0) * select(0.46, 1.0, is_face || is_lips);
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
                let pallor_vasc = clamp(mix(base_vasc * 0.58, 1.0, clamp(cheek_m * 0.95 + lip_w * 1.05 + nose * 0.75, 0.0, 1.0)), 0.25, 1.0) * select(0.40, 1.0, is_face || is_lips);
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
                clamp(forehead * 1.0 + temple * 0.85 + nose * 0.78 + cheek_m * 0.52, 0.0, 1.0) * (1.0 - lip_w * 0.85),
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
            if (!authored) {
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
            }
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
            if (authored) {
                // Exposure at the seam follows the actual aperture and
                // measured contact. An exposed lower lip is not the mouth.
                let jaw = saturate(hero_morph_w(slot, 39u));
                let lift = saturate(max(hero_morph_w(slot, 62u), hero_morph_w(slot, 63u)));
                let open = smoothstep(0.015, 0.48, jaw + 0.5 * lift);
                let contact = slit * (1.0 - smoothstep(0.08, 0.52, in.head_local_ao.w));
                out.mouth_env_damp *= 1.0 - contact * (1.0 - 0.82 * open);
                out.mouth_spec_damp *= 1.0 - contact * (1.0 - 0.65 * open);
            } else {
                out.mouth_env_damp *= 1.0 - 0.98 * inside;
                out.mouth_spec_damp *= 1.0 - 0.92 * inside;
            }
            let detail = 1.0 - smoothstep(0.00050, 0.0014, max(pixel_span.x, pixel_span.y));
            if (detail > 0.0 && front > 0.0) {
                let upper_lip = exp(-hskin_sq(ax / 0.10) - hskin_sq((hy + 0.278) / 0.014));
                let lower_lip = exp(-hskin_sq(ax / 0.079) - hskin_sq((hy + 0.317) / 0.018));
                let film = max(upper_lip, lower_lip);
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
            }
        }
        // Reproject the source micro-normal through the local stretch.
        // The signed log area carries uniform expansion. Shape change
        // comes from the two rest-space derivatives on the posed surface.
        if (HF_WRINKLES && !has_wrinkle_map && hero_is_portrait(inst.rig_info.y) && is_face) {
            let face = cross(world_dx, world_dy);
            let area2 = dot(face, face);
            let detail = 1.0 - smoothstep(0.0005, 0.0014, max(pixel_span.x, pixel_span.y));
            if (area2 > 1e-22 && detail > 0.0) {
                let g = face * inverseSqrt(area2);
                let t = t_vec - g * dot(g, t_vec);
                let b = cross(g, t);
                // The determinant in the inverse screen Jacobian is the
                // same on both axes. It cancels when dividing by trace.
                let p = local_dx * dot(world_dy, b) - local_dy * dot(world_dx, b);
                let q = local_dy * dot(world_dx, t) - local_dx * dot(world_dy, t);
                let pp = dot(p, p);
                let qq = dot(q, q);
                // The trace-free part of the inverse metric points along
                // the compressed axis. It vanishes under rigid motion, a
                // change of units, or an isotropic change of head scale.
                let shape = vec2f(pp - qq, 2.0 * dot(p, q)) / max(pp + qq, 1e-28);
                let dev = mat2x2f(shape, vec2f(shape.y, -shape.x));
                let xy = vec2f(dot(out.n_spec, t), dot(out.n_spec, b));
                let strain = clamp(in.normal_root.w, -0.60, 0.60);
                let shear = dev * xy;
                let change = 0.5 * detail * (strain * xy + shear);
                let tangent = t * change.x + b * change.y;
                let delta = tangent - ng * dot(tangent, ng);
                out.n_spec = normalize(out.n_spec + delta);
                out.n_diff = normalize(out.n_diff + delta * 0.41);
                // The unresolved part of the same normal distribution
                // widens under compression and tightens under tension.
                let delta_r = (0.125 * strain + 0.035 * dot(shape, shape)) * detail;
                out.rough_broad = clamp(out.rough_broad + delta_r, 0.14, 0.89);
            }
        }
        let mel_sss = mix(1.0, 0.66, out.melanin);
        if (is_face || is_lips) {
            let tight_zone = max(max(socket_m, nostril_m), select(0.0, oral_cav * mouth_open, HF_NPC_REALISM));
            out.sss_strength = mix(0.72, 1.0, 1.0 - out.thickness * 0.32) * mix(1.0, 0.48, tight_zone) * mel_sss;
            if (hero_is_portrait(inst.rig_info.y) && out.profile_skin) {
                // The measured diffuse normals are already filtered over
                // the epidermal path. Keep the wider dermal pass from
                // washing out the thinner tissue over the lid and lip.
                // At the pass's 4.4 mm reference radius the red kernel
                // has a standard deviation of 0.99 radius units. Target
                // roughly 1.3 mm before the melanin and fold masks.
                out.sss_strength *= 0.36 - 0.08 * max(out.portrait_folds.x, out.portrait_folds.y);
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
    } else {
        // ---- Teeth, Micro-Weave Cloth, and Leather/Gear ----
        var comb_xy = nt.xy * max(mat.params.z, 0.85);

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
                var fuzz_h = 1.04;
                if (!cloth_page && aa_fade > 0.005) {
                    let w_uv = in.uv * w_scale;
                    let weave = textureSampleGrad(h_cloth_weave, h_samp_repeat, w_uv, duvx * w_scale, duvy * w_scale);
                    comb_xy = comb_xy + (weave.rg * 2.0 - 1.0) * (w_norm * aa_fade);
                    out.pore_cav = mix(1.0, mix(0.68, 1.0, weave.b), w_cav * aa_fade);
                    fuzz_h = mix(0.76, 1.32, weave.a);
                }
                out.rough_broad = select(clamp(base_r, 0.68, 0.96), out.rough_broad, cloth_page);
                out.sheen_str = sh_str * fuzz_h;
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
    out.sss_strength = out.sss_strength * (1.0 - smoothstep(HERO_SSS_FAR_M - 2.0, HERO_SSS_FAR_M, dist));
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

// Integrate the clamped cosine over a uniform interval of incidence.
// The quadratic transition and its slope join the two Lambert branches
// at +/-width. The full integral is pi * (1 + scatter * width^2 / 3).
// Divide out the extra area so the terminator redistributes incident
// energy. Use the measured profile's channel ratios for the width.
fn hskin_profile_diffuse(nl: f32, melanin: f32, scatter: vec3<f32>) -> vec3<f32> {
    let path_mm = vec3<f32>(1.05, 0.406872, 0.2625);
    let width = sqrt(path_mm / HSKIN_FEATURE_MM) * mix(1.23, 0.91, melanin);
    let edge = max(width - abs(nl), vec3<f32>(0.0));
    let fraction = clamp(scatter, vec3f(0.0), vec3f(1.0));
    let response = vec3<f32>(max(nl, 0.0)) + fraction * edge * edge / (4.0 * width);
    return response / (1.0 + fraction * width * width / 3.0);
}

// A measured opposing surface can admit back light only on the far
// side of the geometric tangent. Microfacets alone cannot turn a
// front-lit cheek into a transmissive sheet.
fn hskin_profile_backlight(s: HeroSkinSample, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let incidence = smoothstep(0.0, 0.24, -dot(s.ng_world, l));
    return s.profile_transmission * s.albedo * (incidence * mh_profile_phase(s.n_diff, v, l));
}

// The six ground samples are screen-space. A head-and-shoulders view
// commonly projects all of them below the image. Where coverage is
// missing, replace just the rig's lower lobe with irradiance measured
// at the close subject's probe. The SH is already cosine-convolved.
fn hskin_probe_ground(world: vec3f, n: vec3f, slot: u32, open_sky: f32,
                      indirect: vec3f) -> vec3f {
    if (!HF_HERO_PROBE || look.ao_params.x < 0.5 || open_sky <= 0.0
        || slot >= arrayLength(&h_ground_bounce) || arrayLength(&h_probe_sh) < 10u
        || h_probe_sh[0].w < 0.5 || !any(indirect > vec3f(0.0))) {
        return indirect;
    }
    let uncovered = saturate(1.0 - h_ground_bounce[slot].w / 6.0);
    let distance_to_probe = distance(world, h_probe_sh[0].xyz);
    let local_weight = 1.0 - smoothstep(0.25, 1.0, distance_to_probe);
    let lower = 0.5 - 0.5 * n.y;
    let share = uncovered * local_weight * lower * open_sky * hskin_rig_share();
    if (share <= 0.0) {
        return indirect;
    }
    let down = vec3f(0.0, -1.0, 0.0);
    let env_scale = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
    let prior = max(look.hemi_ground.xyz + look.ambient.xyz + hero_sh(down) * env_scale, vec3f(0.0));
    let probe = hero_probe_sh(down);
    // Restrict the return to incident energy available at this time.
    // A stale bright capture cannot relight a dark scene.
    let horizontal = look.key.xyz * saturate(look.key_dir.y);
    let ceiling = lk_luma(prior + horizontal);
    let measured = probe * min(1.0, ceiling / max(lk_luma(probe), 1e-5));
    return max(indirect + share * (measured - prior), vec3f(0.0));
}

// Approximate the opposing cheek or lower lip by an oriented disk
// in the actor's frame. The centre and radius are in head heights.
// Reuse the receiver's pigment as a nearby estimate of the disk albedo.
// Restrict this return to measured folds with a visible opposing surface.
fn hskin_fold_return(in: HeroVertOut, s: HeroSkinSample, iv: IvEval,
                     dist: f32, slot: u32, visibility: f32) -> vec3f {
    let weight = max(s.portrait_folds.x, s.portrait_folds.y);
    let direct = saturate(dot(s.n_diff, look.key_dir.xyz)) * visibility;
    if (weight < 0.04 || direct >= 0.95 || !any(look.key.xyz > vec3f(0.0))) {
        return vec3f(0.0);
    }
    let inst = h_instances[slot];
    let axis = inst.rot.xyz;
    let up = vec3f(0.0, 1.0, 0.0);
    let front = vec3f(0.0, 0.0, 1.0);
    let forward = front + 2.0 * cross(axis, cross(axis, front) + inst.rot.w * front);
    let vertical = up + 2.0 * cross(axis, cross(axis, up) + inst.rot.w * up);
    let hl = in.head_local_ao.xyz;
    let mouth = s.portrait_folds.y > s.portrait_folds.x;
    let jaw = saturate(hero_morph_w(slot, 39u));
    let drop = saturate(max(hero_morph_w(slot, 48u), hero_morph_w(slot, 49u)));
    let lower = -0.316 - 0.12 * jaw - 0.024 * drop;
    let target_y = select(-0.102, lower, mouth);
    let target_z = select(0.050, 0.115 - 0.05 * jaw, mouth);
    let radius = select(0.094, 0.034, mouth);
    let delta = vertical * (target_y - hl.y) + forward * (target_z - hl.z);
    let distance2 = max(dot(delta, delta), 1e-6);
    let toward = delta * inverseSqrt(distance2);
    let emitter_n = normalize(mix(forward, vertical, select(0.24, 0.52, mouth)));
    let incidence = saturate(dot(emitter_n, look.key_dir.xyz));
    let receiver = saturate(dot(s.ng_world, toward));
    let emitter = saturate(dot(emitter_n, -toward));
    let area = radius * radius / (distance2 + radius * radius);
    let coupling = weight * receiver * emitter * area * (1.0 - direct);
    if (coupling <= 0.001 || incidence <= 0.0) {
        return vec3f(0.0);
    }
    // Estimate the neighbouring surface's exposure in the same key
    // shadow map and hair transmittance field. No illuminated neighbour
    // means no return, including under a roof or in a sealed volume.
    let partner = in.world_thick.xyz + delta * (0.25 * inst.pos_scale.w);
    let inset = hero_inset_limit(partner, emitter_n, slot);
    let key = hero_key_vis_iv(partner, emitter_n, dist, iv, inset);
    let strands = select(1.0, hero_strand_dom_vis(partner), HF_STRAND_HAIR);
    return look.key.xyz * s.albedo * (key * strands * incidence * coupling);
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
    let portrait_skin = hero_is_portrait(h_instances[slot].rig_info.y) && s.profile_skin;
    let authored = portrait_skin && abs(in.world_thick.w * 255.0 - 158.0) < 0.5;

    let sm_enc = hero_sm_enclosure_iv(world, iv);
    let out_w = 1.0 - sm_enc;
    let cloth_f0 = select(0.04, 0.018, s.is_cloth && s.rough_broad > 0.70);
    let dielectric = s.is_skin;
    let f0_d = select(mix(vec3<f32>(cloth_f0), s.albedo, s.metal), vec3<f32>(s.skin_f0), dielectric);
    let f0_s = select(
        select(mix(vec3<f32>(cloth_f0), s.albedo, s.metal), vec3<f32>(0.042), s.role == HERO_ROLE_TEETH),
        vec3<f32>(s.skin_f0),
        dielectric,
    );
    let wrap_gain = select(1.05, 0.72, HF_SSS);
    let sigma = HSKIN_MFP_MM / HSKIN_FEATURE_MM;
    let broad_old = select(1.0, 1.0 - s.sharp_w * 0.45, s.is_skin || s.role == HERO_ROLE_TEETH);
    let broad_w = select(broad_old, 1.0 - s.sharp_w, s.profile_skin);
    let sharp_eff = select(s.sharp_w * s.ridge_mask, s.sharp_w, s.profile_skin);
    let vellus_col = mix(s.albedo, vec3<f32>(1.0, 0.91, 0.80), 0.68);
    let sheen_tint = sqrt(max(s.albedo, vec3<f32>(0.0)));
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
    // The inset and chart can describe the same brow. Intersect their
    // visibility instead of attenuating the already shaded light again.
    let contact = select(1.0, s.pore_cav, authored);
    let e_key = look.key.xyz * min(vis_key, contact);
    let is_thin_cart = smoothstep(0.70, 0.40, s.thickness);
    let e_key_back = look.key.xyz * vis_key * (is_thin_cart * out_w);

    if (s.is_skin) {
        var irradiance = vec3<f32>(max(nl_key_d, 0.0));
        if (portrait_skin) {
            irradiance = hskin_profile_diffuse(nl_key_d, s.melanin, wrap_gain * flush_sss_tint);
        } else {
            irradiance += hskin_terminator(nl_key_d, sigma, s.melanin) * wrap_gain * flush_sss_tint;
        }
        let dir_ao = select(mix(vec3<f32>(1.0), hskin_cavity_tint(s.ao, s.melanin), 0.20), vec3f(1.0), authored);
        let pore_dir = select(mix(1.0, s.pore_cav, 0.34), 1.0, authored);
        diffuse_acc += e_key * irradiance * (s.albedo / HERO_PI) * (dir_ao * pore_dir);
        if (portrait_skin) {
            diffuse_acc += e_key * out_w * hskin_profile_backlight(s, v, l_key);
            if (authored) {
                let reflected = hskin_fold_return(in, s, iv, dist, slot, vis_key);
                diffuse_acc += reflected * (s.albedo / HERO_PI) * contact;
            }
        } else if (s.profile_skin) {
            // Use Earth Online's light, visibility and current exposure once.
            diffuse_acc += e_key * out_w * s.profile_transmission * s.albedo * mh_profile_phase(n_d, v, l_key);
        } else {
            diffuse_acc = diffuse_acc + e_key_back * hskin_backlit(n_d, v, l_key, s.thickness, s.albedo, s.melanin) * flush_sss_tint;
        }
        if (with_spec) {
            if (nl_key_s > 0.0) {
                let lobes = hskin_lobes(s, n_s, v, l_key, f0_s);
                spec_acc = spec_acc + e_key * nl_key_s * lobes * (select(s.pore_cav, 1.0, authored) * s.mouth_spec_damp);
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
    let rim = hero_rim_radiance_iv(world, ng, iv);
    let profile = h_instances[slot].rig_info.y;
    if (hero_is_portrait(profile)) {
        diffuse_acc += hero_sky_fill(n_d, rim) * (s.albedo * s.ao * (1.0 - s.metal));
    } else if (any(rim > vec3<f32>(0.0))) {
        let nl_rim_d = max(dot(n_d, l_rim), 0.0);
        if (nl_rim_d > 0.0) {
            diffuse_acc = diffuse_acc + rim * nl_rim_d * (s.albedo * (1.0 - s.metal) / HERO_PI);
        }
        if (with_spec) {
            let nl_rim_s = max(dot(n_s, l_rim), 0.0);
            if (nl_rim_s > 0.0) {
                if (s.profile_skin) {
                    spec_acc += rim * nl_rim_s * hskin_lobes(s, n_s, v, l_rim, f0_s)
                        * (s.pore_cav * s.mouth_spec_damp);
                } else {
                    spec_acc = spec_acc + rim * nl_rim_s * hero_ggx(n_s, v, l_rim, f0_s, s.rough_broad) * (broad_w * s.pore_cav * s.mouth_spec_damp);
                }
            }
        }
    }

    let ind_base = hero_indirect_irradiance_iv(world, n_d, dist, iv);
    var local_diff = vec3<f32>(0.0);
    let cl = hero_light_cluster(world);
    let opposing = saturate(0.34 - ng.y);
    var nearby = vec3<f32>(0.0);
    if (portrait_skin && cl.y > 0u) {
        var missing = 1.0;
        if (look.ao_params.x > 0.5 && slot < arrayLength(&h_ground_bounce)) {
            missing = saturate(1.0 - h_ground_bounce[slot].w / 6.0);
        }
        let floor_share = 0.084 * (1.0 - n_d.y) * missing * hskin_rig_share();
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
        let rad = select(rad_raw, rad_raw * (5.0 / max(rl, 1e-4)), rl > 5.0) * contact;
        let nl_d = dot(n_d, l);
        let nl_s = dot(n_s, l);
        if (s.is_skin) {
            let dir_ao = select(mix(vec3<f32>(1.0), hskin_cavity_tint(s.ao, s.melanin), 0.20), vec3f(1.0), authored);
            var local_irr = vec3<f32>(max(nl_d, 0.0));
            if (portrait_skin) {
                local_irr = hskin_profile_diffuse(nl_d, s.melanin, wrap_gain * flush_sss_tint);
                // Only an overhead source illuminates the opposing
                // cheek and lower lip in this approximation. Its colour
                // and attenuation are applied once with the direct term.
                local_irr += max(l.y, 0.0) * (1.0 - saturate(nl_d)) * nearby;
            } else {
                local_irr += hskin_terminator(nl_d, sigma, s.melanin) * wrap_gain * flush_sss_tint;
            }
            local_diff += rad * local_irr * (s.albedo / HERO_PI) * dir_ao;
            if (portrait_skin) {
                local_diff += min(rad, vec3<f32>(2.0)) * hskin_profile_backlight(s, v, l);
            } else if (s.profile_skin) {
                local_diff += min(rad, vec3<f32>(2.0)) * s.profile_transmission * s.albedo * mh_profile_phase(n_d, v, l);
            } else {
                local_diff = local_diff + min(rad, vec3<f32>(2.0)) * hskin_backlit(n_d, v, l, s.thickness, s.albedo, s.melanin) * flush_sss_tint * (0.65 * is_thin_cart);
            }
            if (with_spec) {
                if (nl_s > 0.0) {
                    let lobes = hskin_lobes(s, n_s, v, l, f0_s);
                    spec_acc = spec_acc + rad * nl_s * lobes * (select(s.pore_cav, 1.0, authored) * s.mouth_spec_damp);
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

    var ind_irr_d = max(ind_base + hskin_ground_bounce(slot, n_d) * out_w, vec3<f32>(0.0));
    if (authored) {
        ind_irr_d = hskin_probe_ground(world, ng, slot, out_w, ind_irr_d);
    }
    if (portrait_skin) {
        // Keep the broad return from the incident field. Restrict the
        // additional return in the folds to surfaces facing the lit
        // cheek or lower lip and leave their contact shadows intact.
        let spread = 1.0 - saturate(nl_key_d) * vis_key;
        let facing = out_w * max(l_key.y, 0.0);
        let folds = dot(s.portrait_folds, vec2<f32>(0.83, 0.58));
        // A second reflection carries the opposing tissue's albedo.
        // Avoid applying a second fixed red tint to that pigment.
        let backscatter = min(s.albedo * 1.6, vec3f(0.52));
        // The explicit neighbour handles the key. Reserve the shared
        // irradiance for the remaining sky and ground return.
        let exchange = spread * select(0.92 + facing * opposing * folds, 0.92, authored);
        ind_irr_d *= vec3f(1.0) + exchange * backscatter;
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
    var dfg_d = hero_dfg(nv_d, s.rough_broad);
    if (portrait_skin) {
        // The diffuse budget must account for both reflected lobes,
        // including the narrower oil film at grazing incidence.
        dfg_d = mix(dfg_d, hero_dfg(nv_d, s.rough_sharp), s.sharp_w);
    }
    let fss_d = f0_d * dfg_d.x + vec3<f32>(dfg_d.y);
    let kd = (vec3<f32>(1.0) - fss_d) * (1.0 - s.metal);
    // The collection mask already supplies cavity visibility through s.ao.
    let cav_d = select(s.pore_cav, mix(1.0, s.pore_cav, 0.65), s.is_skin && !s.collection_surface);
    let cavity = select(cav_d, 1.0, s.collection_surface && s.is_skin);
    let ao_rgb = select(vec3<f32>(s.ao), hskin_cavity_tint(s.ao, s.melanin), s.is_skin && !authored);
    let indirect_visibility = select(ao_rgb * cavity, vec3f(min(s.ao, s.pore_cav)), authored);
    diffuse_acc += ind_irr_d * kd * (s.albedo / HERO_PI) * indirect_visibility;
    let diff_out = min(select(vec3<f32>(0.0), max(diffuse_acc, vec3<f32>(0.0)), all(diffuse_acc == diffuse_acc)), vec3<f32>(32.0));

    if (!with_spec) {
        return diff_out;
    }

    let ind_irr_s = max(ind_base + hskin_ground_bounce(slot, n_s) * out_w, vec3<f32>(0.0));
    let dfg_s_broad = select(dfg_d, hero_dfg(nv_s, s.rough_broad), s.is_skin);
    let fss_s_broad = f0_s * dfg_s_broad.x + vec3<f32>(dfg_s_broad.y);
    let ao_spec = select(s.ao * s.pore_cav * s.mouth_spec_damp, 1.0, authored);

    let refl = reflect(-v, n_s);
    let reflected = hero_surface_env_iv(world, refl, s.rough_broad, iv, s.collection_surface);
    let env_broad = hero_env_occluded(reflected, ind_irr_s) * fss_s_broad * broad_w;
    var env_sharp = vec3<f32>(0.0);
    if (sharp_eff > 0.01) {
        let dfg_s = hero_dfg(nv_s, s.rough_sharp);
        let fss_s = f0_s * dfg_s.x + vec3<f32>(dfg_s.y);
        env_sharp = hero_env_occluded(hero_surface_env_iv(world, refl, s.rough_sharp, iv, s.collection_surface), ind_irr_s) * fss_s * sharp_eff;
    }
    let env_teeth_scale = select(1.0, 0.06, s.role == HERO_ROLE_TEETH);
    let env_vis = hskin_environment_visibility(s, nv_s, in.head_local_ao.w, authored);
    spec_acc = spec_acc + (env_broad * env_vis.x + env_sharp * env_vis.y) * (ao_spec * env_teeth_scale * select(s.mouth_env_damp, 1.0, authored) * s.sole_env_damp);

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
fn hskin_environment_visibility(s: HeroSkinSample, nv: f32, ao: f32, authored: bool) -> vec3<f32> {
    if (authored) {
        // The hemisphere measurement already sees the opposing lip.
        // Use one visibility per lobe, including the moving oral aperture.
        let visible = saturate(ao);
        let contact = min(s.pore_cav, min(s.mouth_spec_damp, s.mouth_env_damp));
        return min(vec3f(mh_specular_occlusion(nv, s.rough_broad, visible),
                         mh_specular_occlusion(nv, s.rough_sharp, visible),
                         visible), vec3f(contact));
    }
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
    let authored = hero_is_portrait(h_instances[slot].rig_info.y) && s.profile_skin
        && abs(in.world_thick.w * 255.0 - 158.0) < 0.5;

    let f0 = vec3<f32>(s.skin_f0);
    let broad_w = select(1.0 - s.sharp_w * 0.45, 1.0 - s.sharp_w, s.profile_skin);
    let sharp_eff = select(s.sharp_w * s.ridge_mask, s.sharp_w, s.profile_skin);
    let vellus_col = mix(s.albedo, vec3<f32>(1.0, 0.91, 0.80), 0.68);

    var spec_acc = vec3<f32>(0.0);

    let l_key = look.key_dir.xyz;
    let nl_key = dot(n, l_key);
    let vis_dom = select(1.0, hero_strand_dom_vis(world), HF_STRAND_HAIR);
    let vis_key = hero_key_vis_iv(world, ng, dist, iv, hero_inset_limit(world, ng, slot)) * vis_dom;
    // The inset and chart can describe the same brow. Intersect their
    // visibility instead of attenuating the already shaded light again.
    let contact = select(1.0, s.pore_cav, authored);
    let e_key = look.key.xyz * min(vis_key, contact);

    if (nl_key > 0.0) {
        let lobes = hskin_lobes(s, n, v, l_key, f0);
        spec_acc = spec_acc + e_key * nl_key * lobes * (select(s.pore_cav, 1.0, authored) * s.mouth_spec_damp);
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
    let rim = hero_rim_radiance_iv(world, ng, iv);
    if (!hero_is_portrait(profile) && nl_rim > 0.0 && any(rim > vec3<f32>(0.0))) {
        if (s.profile_skin) {
            spec_acc += rim * nl_rim * hskin_lobes(s, n, v, l_rim, f0)
                * (s.pore_cav * s.mouth_spec_damp);
        } else {
            spec_acc = spec_acc + rim * nl_rim * hero_ggx(n, v, l_rim, f0, s.rough_broad) * (broad_w * s.pore_cav * s.mouth_spec_damp);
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
        let rad = select(rad_raw, rad_raw * (5.0 / max(rl, 1e-4)), rl > 5.0) * contact;
        if (nl > 0.0) {
            let lobes = hskin_lobes(s, n, v, l, f0);
            spec_acc = spec_acc + rad * nl * lobes * (select(s.pore_cav, 1.0, authored) * s.mouth_spec_damp);
        }
        if (s.vellus_mask > 0.01 && nl > -0.30) {
            let h_l = normalize(l + v);
            let nh_l = max(dot(n, h_l), 0.0);
            let graz_l = pow(1.0 - nv, 3.4) * smoothstep(-0.30, 0.35, nl);
            spec_acc = spec_acc + rad * (hero_charlie_d(nh_l, 0.72) * graz_l * s.vellus_mask * 0.14) * vellus_col;
        }
    }

    let rig = hero_indirect_irradiance_iv(world, n, dist, iv);
    let ind_irr = max(rig + hskin_ground_bounce(slot, n) * out_w, vec3<f32>(0.0));
    let dfg = hero_dfg(nv, s.rough_broad);
    let fss = f0 * dfg.x + vec3<f32>(dfg.y);
    let ao_spec = select(s.ao * s.pore_cav * s.mouth_spec_damp, 1.0, authored);

    let refl = reflect(-v, n);
    let env_broad = hero_env_occluded(hero_surface_env_iv(world, refl, s.rough_broad, iv, s.collection_surface), ind_irr) * fss * broad_w;
    var env_sharp = vec3<f32>(0.0);
    if (sharp_eff > 0.01) {
        let dfg_s = hero_dfg(nv, s.rough_sharp);
        let fss_s = f0 * dfg_s.x + vec3<f32>(dfg_s.y);
        env_sharp = hero_env_occluded(hero_surface_env_iv(world, refl, s.rough_sharp, iv, s.collection_surface), ind_irr) * fss_s * sharp_eff;
    }
    let env_vis = hskin_environment_visibility(s, nv, in.head_local_ao.w, authored);
    spec_acc = spec_acc + (env_broad * env_vis.x + env_sharp * env_vis.y) * (ao_spec * select(s.mouth_env_damp, 1.0, authored));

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
    // The diffusion boundary follows the tissue surface. A recess
    // in the normal map is not a break between two pieces of skin.
    let surface = select(s.n_diff, normalize(mix(s.ng_world, s.n_diff, 0.32)), s.profile_skin);
    let oct_n = hero_oct_encode(surface);
    let fog_f = hero_fog_factor_iv(world, iv);
    let spec = hskin_shade_spec_iv(in, s, iv, dist) * (1.0 - fog_f);

    var out: HeroSssMaskOut;
    out.mask = vec4<f32>(s.sss_strength, z_view, oct_n.x, oct_n.y);
    out.spec = vec4<f32>(spec, 1.0);
    return out;
}
