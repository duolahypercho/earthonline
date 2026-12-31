// Earth Online close hair lighting and coverage.
//
// Prepended with `look_common.wgsl`, `sky_common.wgsl`, feature constants
// (`HF_HD_HEAD`, `HF_SSS`, `HF_EYES`, `HF_HAIR_HQ`, `HF_WRINKLES`, `HF_FUR`),
// and `people_hero_common.wgsl`.
//
// Imported root coverage, measured locks, flyaways, brows and lashes.
// The depth-writing core precedes the alpha fringe and local lighting uses
// the same scene visibility as the skin. The lobe terms follow Marschner
// (2003) and Chiang (2016).

const HHAIR_ETA: f32 = 1.55;         // keratin refractive index
const HHAIR_CUTICLE_DEG: f32 = 2.6;  // cuticle tilt angle (deg)
const HHAIR_ALPHA_R: f32 = -0.0908;  // -2 * cuticle_rad (tip-shifted primary)
const HHAIR_ALPHA_TT: f32 = 0.0454;  // +1 * cuticle_rad (transmission)
const HHAIR_ALPHA_TRT: f32 = 0.1361; // +3 * cuticle_rad (root-shifted secondary)
const HHAIR_CORE_CUTOFF: f32 = 0.72; // opaque core depth pre-pass alpha threshold

@vertex
fn hero_hair_vs(
    @location(0) world_thick: vec4<f32>,
    @location(1) normal_root: vec4<f32>,
    @location(2) tangent_sign: vec4<f32>,
    @location(3) head_local_ao: vec4<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) packed_tag: u32,
    @location(6) hero_aux: u32,
) -> HeroVertOut {
    let slot = hero_slot(hero_aux);
    let inst = h_instances[slot];
    let role = hero_role_id(packed_tag);
    let root_to_tip = clamp(normal_root.w, 0.0, 1.0);
    let strand = hero_strand_id(packed_tag);
    let is_micro = world_thick.w > 1.5;
    let groom_kind = select(0u, u32(round(max(world_thick.w - 2.0, 0.0))), is_micro);

    var world = world_thick.xyz;

    // Rooted scalp strands respond to wind and head motion.
    let can_sway = role != HERO_ROLE_BROW_LASH
        && groom_kind != HERO_GROOM_EYEBROW
        && groom_kind != HERO_GROOM_EYELASH;
    let is_card_lod = groom_kind == HERO_GROOM_LOCK;
    let min_tip = select(0.05, 0.22, is_card_lod);
    if (HF_HAIR_HQ && can_sway && root_to_tip > min_tip) {
        let tip_w = root_to_tip * root_to_tip;
        let t = hframe.misc.y;
        let wind_xz = skyu.wind.xy;
        let gust = 1.0 + 0.45 * skyu.wind.z;
        let phase = t * (2.6 + 0.8 * strand) + world.x * 1.9 + world.z * 1.7 + strand * 6.28318;
        let flutter = 0.55 + 0.45 * sin(phase) + 0.22 * cos(phase * 1.73 + 1.1);
        let sway_scale = select(select(1.0, 0.65, groom_kind == HERO_GROOM_FLYAWAY), 0.42, is_card_lod);
        let wind_disp = vec3<f32>(wind_xz.x, -0.15 * length(wind_xz), wind_xz.y) * (0.0028 * gust * flutter * sway_scale);
        let inertia_disp = -inst.hair_dynamics.xyz * (0.012 * sway_scale);
        let total_disp = wind_disp + inertia_disp;
        let dlen = length(total_disp);
        let max_sway = select(select(0.032, 0.016, groom_kind == HERO_GROOM_FLYAWAY), 0.011, is_card_lod);
        let clamped = select(total_disp, total_disp * (max_sway / dlen), dlen > max_sway);
        world = world + clamped * tip_w;
    }

    var out: HeroVertOut;
    out.clip = zstab_project(world, hframe.view_proj, look.view_proj_rel, hframe.cam_pos.xyz, false, 8u, 0u);
    out.world_thick = vec4<f32>(world, world_thick.w);
    out.normal_root = normal_root;
    out.tangent_sign = tangent_sign;
    out.head_local_ao = head_local_ao;
    out.uv = uv;
    out.packed_tag = packed_tag;
    out.hero_aux = hero_aux;
    return out;
}

// Normalized Gaussian longitudinal scattering function M(theta, beta).
fn hhair_gaussian(x: f32, beta: f32) -> f32 {
    let b = max(beta, 0.035);
    return exp(-(x * x) / (2.0 * b * b)) / (2.5066283 * b);
}

// Dielectric Fresnel at keratin IOR 1.55 (Schlick form for speed & stability).
fn hhair_fresnel(cos_t: f32) -> f32 {
    let f0 = 0.0465; // ((1.55 - 1) / (1.55 + 1))^2
    let m = clamp(1.0 - cos_t, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

// Physically-based Marschner / Chiang single-scatter (R + TT + TRT) +
// achromatic Dual-Scattering multiple-scatter approximation for one light direction `l`,
// with `tt_scale` controlling forward transmission (attenuated on opaque dark eyelashes/brows).
fn hhair_bsdf_tt(
    t: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    beta_r: f32,
    shift_jitter: f32,
    tt_scale: f32,
) -> vec3<f32> {
    let sin_ti = clamp(dot(l, t), -0.995, 0.995);
    let sin_to = clamp(dot(v, t), -0.995, 0.995);
    let ti = asin(sin_ti);
    let to = asin(sin_to);
    let theta_h = 0.5 * (ti + to);
    let theta_d = 0.5 * (to - ti);
    let cos_d = max(cos(theta_d), 0.05);
    let inv_cos2 = 1.0 / max(cos_d * cos_d, 0.08);

    let l_perp = l - t * sin_ti;
    let v_perp = v - t * sin_to;
    let lp2 = dot(l_perp, l_perp);
    let vp2 = dot(v_perp, v_perp);
    let cos_phi = select(0.0, clamp(dot(l_perp, v_perp) * inverseSqrt(lp2 * vp2), -1.0, 1.0), lp2 > 1e-6 && vp2 > 1e-6);

    let fres_r = hhair_fresnel(cos_d * sqrt(clamp(0.5 * (1.0 + cos_phi), 0.0, 1.0)));
    let fres_tt = hhair_fresnel(cos_d * sqrt(clamp(0.5 * (1.0 - cos_phi), 0.0, 1.0)));
    let fres_trt = hhair_fresnel(clamp(cos_d * 0.85, 0.0, 1.0));
    let col = clamp(albedo, vec3<f32>(0.012), vec3<f32>(0.96));

    // 1. R lobe: silky uncolored tip-shifted primary cuticle reflection (vital for dark & night hair sheen!)
    let m_r = hhair_gaussian(theta_h - (HHAIR_ALPHA_R + shift_jitter), beta_r);
    let n_r = 0.25 * sqrt(clamp(0.5 * (1.0 + cos_phi), 0.0, 1.0));
    let lobe_r = vec3<f32>(fres_r * m_r * n_r * 0.26);

    // 2. TT lobe: luminous backlit forward-transmitted rim halo (strong when cos_phi < 0)
    let m_tt = hhair_gaussian(theta_h - (HHAIR_ALPHA_TT - shift_jitter * 0.5), beta_r * 0.78);
    let phi_back = acos(clamp(-cos_phi, -1.0, 1.0));
    let n_tt = exp(-(phi_back * phi_back) / 0.42) * 0.55;
    let a_tt = pow(col, vec3<f32>(0.55));
    let t_fres_tt = (1.0 - fres_tt) * (1.0 - fres_tt);
    let lobe_tt = a_tt * (t_fres_tt * m_tt * n_tt * 0.58 * tt_scale);

    // 3. TRT lobe: broader melanin-tinted root-shifted internal reflection
    let m_trt = hhair_gaussian(theta_h - (HHAIR_ALPHA_TRT + shift_jitter * 1.2), beta_r * 1.95);
    let n_trt = 0.22 + 0.30 * exp(-pow(cos_phi - 0.65, 2.0) / 0.28);
    let t_fres_trt = (1.0 - fres_trt) * (1.0 - fres_trt) * fres_trt;
    let a_trt = pow(col, vec3<f32>(1.15)) * t_fres_trt;
    let lobe_trt = a_trt * (m_trt * n_trt * 1.45);

    let single_raw = (lobe_r + lobe_tt + lobe_trt) * min(inv_cos2, 1.35);
    let single = single_raw / (vec3<f32>(1.0) + single_raw * 0.45);

    // 4. Dual-Scattering Multiple-Scatter Approximation (Zinke 2008 / Chiang):
    // Achromatic luminance-based `k_ms` keeps silver/blonde hair 1:1 matched to painted scalp!
    let wrap_nl = clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0);
    let c_lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let k_ms = clamp(0.56 + 0.56 * pow(max(c_lum, 1e-4), 0.40), 0.56, 1.06);
    let multi = (col * k_ms / HERO_PI) * (0.28 + 0.72 * wrap_nl);

    return max(single + multi, vec3<f32>(0.0));
}

// Fast mid-distance (`> 8 m`) hair BSDF for secondary rim/sky/local lights:
// retains cuticle R sheen + achromatic Dual-Scattering wrap without TT/TRT transcendentals.
fn hhair_bsdf_fast(
    t: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    beta_r: f32,
    shift_jitter: f32,
) -> vec3<f32> {
    let th = 0.5 * (asin(clamp(dot(l, t), -0.995, 0.995)) + asin(clamp(dot(v, t), -0.995, 0.995)));
    let col = clamp(albedo, vec3<f32>(0.012), vec3<f32>(0.96));
    let m_r = hhair_gaussian(th - (HHAIR_ALPHA_R + shift_jitter), beta_r);
    let nl_pos = max(dot(n, l), 0.0);
    let lobe_r = vec3<f32>(0.0465 * m_r * (0.14 + 0.14 * nl_pos));
    let wrap_nl = clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0);
    let c_lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let k_ms = clamp(0.56 + 0.56 * pow(max(c_lum, 1e-4), 0.40), 0.56, 1.06);
    let multi = (col * k_ms / HERO_PI) * (0.28 + 0.72 * wrap_nl);
    return max(lobe_r + multi, vec3<f32>(0.0));
}

// Mirrored identically by `people_hero.rs::marschner_hair_bsdf`.
fn hhair_bsdf(
    t: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    beta_r: f32,
    shift_jitter: f32,
) -> vec3<f32> {
    return hhair_bsdf_tt(t, n, v, l, albedo, beta_r, shift_jitter, 1.0);
}

struct HeroHairSample {
    albedo: vec3<f32>,
    alpha: f32,
    t_world: vec3<f32>,
    axis_moment: vec2<f32>,
    n_world: vec3<f32>,
    root_to_tip: f32,
    strand_id: f32,
    depth_ao: f32,
    beta_r: f32,
    shift_jitter: f32,
    collection: bool,
    integrated: bool,
    groom_kind: u32, // 0 = regular card, 1 = 3D flyaway, 2 = 3D eyebrow, 3 = 3D eyelash
};

// 0x42/0x43 reserve a 1.8x raster footprint for subpixel brows/lashes.
// Integrate the physical fibre's interval against a one-pixel box.
fn hhair_box(u: f32, width: f32, taper: f32, portrait: bool) -> f32 {
    let offset = (u - 0.5) * width;
    let half_width = (0.40 / 1.8) * width * taper;
    let covered = saturate(min(0.5, offset + half_width) - max(-0.5, offset - half_width));
    if (!portrait) {
        return covered;
    }

    // The rasterizer only visits pixel centres inside the ribbon. For a
    // subpixel ribbon this clips the tails of the box-filtered fibre.
    // Integrate the surviving trapezoid over a uniform pixel phase. Limit
    // the correction to 2x so a grazing ribbon cannot flash at a single sample.
    let diameter = 2.0 * half_width;
    let clipped = max(0.0, diameter - abs(1.0 - width));
    let retained = min(1.0, width) - clipped * clipped / max(4.0 * diameter, 1e-6);
    return saturate(covered / max(0.5, retained));
}

const HERO_GROOM_LOCK: u32 = 8u;

// A directly fitted head carries both sides of the measured ribbon and
// its original variation in width. Paired residents have thinner supports.
fn hhair_direct_face(rig: vec4u) -> bool {
    return hero_is_portrait(rig.y) && (rig.z == 0xffffffffu || (rig.z >> 16u) == 0u);
}

fn hhair_filaments(x: f32, id: f32) -> f32 {
    let i = floor(x);
    let r = hero_hash21(vec2<f32>(i, id * 274.0));
    let q = hero_hash21(vec2<f32>(i + 1.0, id * 274.0));
    return 2.0 * mix(r, q, smoothstep(0.16, 0.84, fract(x))) - 1.0;
}

fn hhair_lock(initial: HeroHairSample, base_hair: vec3f, uv: vec2f, dx: vec2f, dy: vec2f,
              ng: vec3f, t_vec: vec3f, b_vec: vec3f, wet: f32) -> HeroHairSample {
    var out = initial;
    out.groom_kind = HERO_GROOM_LOCK;
    let id = out.strand_id;
    let u = uv.x;
    let v = uv.y;
    // Follow the comb in material space. Filter each band over the pixel's
    // projected footprint, including along V on the foreshortened crown.
    let phase = 6.2831853 * id;
    let a = v * 7.0 + phase;
    let b = v * 17.0 + id * 41.0;
    let bend = 0.055 * sin(a) + 0.017 * sin(b);
    let slope = bend + v * (0.385 * cos(a) + 0.289 * cos(b));
    let flow = u + bend * v;
    let grad = vec2f(dx.x + slope * dx.y, dy.x + slope * dy.y);
    let width = length(grad);
    let length_v = length(vec2f(dx.y, dy.y));
    let spread = length(vec2f(dx.x, dy.x));
    let coarse = hhair_filaments(flow * 5.0, id) * (1.0 - smoothstep(0.073, 0.255, width));
    let fine = hhair_filaments(flow * 18.0 + 0.41 * coarse, 1.0 + id)
        * (1.0 - smoothstep(0.021, 0.070, width));
    let grain = hhair_filaments(43.0 * flow + 3.1 * v + 0.31 * coarse, 2.0 + id)
        * (1.0 - smoothstep(0.009, 0.030, width));
    let comb = 0.43 * coarse + 0.44 * fine + 0.13 * grain;
    // Each lock includes short inner fibres, longer guard hairs and a
    // gradual decrease in pigment density where the ends separate.
    let edge_d = min(u, 1.0 - u) + 0.068 * comb;
    let border = min(0.39, 0.5 * spread);
    let feather = smoothstep(-0.022 - border, 0.166 + border, edge_d);
    let end_spread = 0.077 * coarse + 0.065 * fine + 0.048 * grain;
    let tip = 1.0 - v + end_spread + 0.036 * sin(phase + 3.1);
    let pad = min(0.14, 0.5 * length_v);
    let tail = smoothstep(-0.021 - pad, 0.19 + pad, tip);
    let root = smoothstep(-0.025 - pad, 0.113 + pad, v - 0.043 * comb);
    let covered = feather * root * tail;
    let layer = (0.925 + 0.115 * comb) * covered;
    out.alpha = saturate(layer) / max(1.0, spread);
    // A strand disappears into an adjacent pixel with its own opacity.
    // Preserve that opacity in the fringe instead of thresholding it again.
    out.integrated = out.alpha < HHAIR_CORE_CUTOFF;
    out.root_to_tip = v;
    out.albedo = base_hair * (0.94 + 0.27 * (id - 0.5) + 0.41 * comb) * mix(1.0, 0.66, wet);
    let cross_slope = 0.18 * comb + 0.052 * sin(a);
    out.n_world = normalize(ng + b_vec * cross_slope);
    out.t_world = normalize(t_vec + b_vec * (0.052 * sin(a) + 0.064 * comb)
        + ng * (0.040 * sin(b) + 0.049 * fine + 0.013 * grain));
    out.depth_ao = 0.51 + 0.318 * smoothstep(0.0, 0.24, v) + 0.108 * comb;
    // Increasing the visible footprint broadens the distribution while
    // the normalized lobe conserves its integrated energy.
    let unresolved = smoothstep(0.025, 0.18, width);
    out.beta_r = mix(0.323, 0.244, wet) - 0.044 * comb + 0.062 * (id - 0.5) + 0.045 * unresolved;
    out.shift_jitter = (id - 0.5) * 0.126 + 0.077 * comb;
    out.collection = true;
    return out;
}

fn hhair_resolve(in: HeroVertOut, duvx: vec2<f32>, duvy: vec2<f32>, is_front: bool) -> HeroHairSample {
    let mat = h_materials[hero_mat_id(in.packed_tag)];
    let vflags = hero_vflags(in.packed_tag);
    let hd_layer = hero_hd_layer(in.hero_aux);
    let slot = hero_slot(in.hero_aux);
    let inst = h_instances[slot];

    let dist = length(in.world_thick.xyz - hframe.cam_pos.xyz);

    let v = normalize(hframe.cam_pos.xyz - in.world_thick.xyz);
    var ng = normalize(in.normal_root.xyz);
    if (!is_front) {
        ng = -ng;
    }
    let ng_v = dot(ng, v);
    if (ng_v < 0.05) {
        ng = normalize(ng + v * (0.05 - ng_v));
    }

    var t_vec = in.tangent_sign.xyz - ng * dot(in.tangent_sign.xyz, ng);
    if (dot(t_vec, t_vec) > 1e-8) {
        t_vec = normalize(t_vec);
    } else {
        let down = vec3<f32>(0.0, -1.0, 0.0);
        let d0 = down - ng * dot(ng, down);
        t_vec = select(vec3<f32>(1.0, 0.0, 0.0), normalize(d0), dot(d0, d0) > 1e-4);
    }
    let b_vec = cross(ng, t_vec) * in.tangent_sign.w;

    var out: HeroHairSample;
    out.n_world = ng;
    out.t_world = t_vec;
    out.axis_moment = vec2<f32>(1.0, 0.0);
    out.albedo = mat.base.rgb;
    out.alpha = mat.base.a;
    out.root_to_tip = clamp(in.normal_root.w, 0.0, 1.0);
    out.strand_id = hero_strand_id(in.packed_tag);
    out.depth_ao = 1.0;
    out.beta_r = 0.125;
    out.shift_jitter = 0.0;

    let is_micro = in.world_thick.w > 1.5;
    // Decode the source material independently of optional fibre shading.
    let imported = (mat.flags & HERO_M_ATLAS) != 0u && ((mat.flags >> HERO_M_ROLE_SHIFT) & 15u) != 0u;
    let underlay = imported && abs(in.world_thick.w * 255.0 - 253.0) < 0.5;
    out.collection = imported && is_micro;
    let tag = select(0u, u32(round(max(in.world_thick.w - 2.0, 0.0))), is_micro);
    let guarded = hero_role_id(in.packed_tag) == HERO_ROLE_BROW_LASH && (tag == 0x42u || tag == 0x43u);
    out.groom_kind = select(tag, tag & 0x3fu, guarded);
    out.integrated = guarded && imported;
    // Keep the proxy until the strand scheduler has accepted the complete
    // measured scalp. Brows, lashes and every other actor stay independent.
    if (HF_STRAND_HAIR && imported && hero_role_id(in.packed_tag) == HERO_ROLE_HAIR &&
        !hero_is_portrait(inst.rig_info.y) && (underlay || tag == 1u) && h_strand_dom_u.params.z == 2.0 + f32(slot)) {
        out.alpha = 0.0;
        return out;
    }

    let wet_raw = select(
        clamp(max(select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET)), inst.hair_dynamics.w), 0.0, 1.0),
        hero_effective_wetness(inst, hero_sm_enclosure(in.world_thick.xyz)),
        HF_NPC_REALISM,
    );
    // (`--npc-realism`) Top-down crown soak: upper/outer crown strands darken & slick glossy faster than shaded nape.
    let wet = select(
        wet_raw,
        wet_raw * mix(0.45, 1.0, smoothstep(-0.22, 0.58, ng.y)) * mix(0.72, 1.0, smoothstep(0.0, 0.65, 1.0 - out.root_to_tip)),
        HF_NPC_REALISM && wet_raw > 0.02,
    );

    // Micro-groom strands and cards. Keep the imported curl underlay opaque.
    if (underlay) {
        // Opaque curl mass has no straight card atlas. Vertex coverage
        // comes from source roots and feeds the common core/fringe split.
        out.albedo = inst.hair_tint.rgb;
        out.alpha = in.head_local_ao.w;
        out.depth_ao = mix(0.56, 0.92, out.root_to_tip);
        out.beta_r = mix(0.32, 0.20, wet);
        if (hero_is_portrait(inst.rig_info.y) && (vflags & HERO_VF_HD_UV) != 0u &&
            hd_layer < textureNumLayers(h_hd_hair_aux) && textureDimensions(h_hd_hair_aux).x > 1u) {
            let flow = textureSampleGrad(h_hd_hair_aux, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy);
            let doubled = flow.xy * 2.0 - 1.0;
            // The chart stores the mean of (cos 2θ, sin 2θ). Keep its
            // magnitude, including the isotropic limit of crossing fibres.
            // Clamp compression overshoot to keep the second moment positive.
            let alignment = length(doubled);
            let handedness = select(-1.0, 1.0, in.tangent_sign.w >= 0.0);
            out.axis_moment = doubled * vec2<f32>(1.0, handedness) / max(1.0, alignment);
            // The shell stores follicle coverage in the cavity channel.
            // Undo its skin AO floor before filtering the edge against the
            // measured density. A bare vertex must stay transparent.
            let roots = smoothstep(0.15, 1.0, out.alpha);
            out.alpha = roots * smoothstep(0.03, 0.30, flow.z);
            // The outer layer sees the light. Deeper fibres lose light to
            // the other layers rather than changing their pigment.
            out.albedo *= mix(1.0, 0.66, wet) * (0.58 + 0.48 * flow.a);
            out.beta_r = mix(0.52, 0.29, saturate(alignment)) * (1.0 - 0.23 * wet);
            out.depth_ao = 0.42 + 0.58 * flow.a - 0.19 * flow.z * (1.0 - flow.a);
            out.collection = true;
        }
        return out;
    }
    if (is_micro) {
        let base_hair = inst.hair_tint.rgb;

        if (out.groom_kind == HERO_GROOM_LOCK) {
            return hhair_lock(out, base_hair, in.uv, duvx, duvy, ng, t_vec, b_vec, wet);
        }
        // Individual flyaway, brow and lash supports.
        let u_across = clamp(in.uv.x, 0.0, 1.0);
        let v_along = clamp(mix(in.uv.y, out.root_to_tip, 0.5), 0.0, 1.0);
        out.root_to_tip = v_along;

        let edge_x = u_across * 2.0 - 1.0; // -1..+1 across cylindrical 3D hair fiber
        let edge_d = abs(edge_x);
        let width_px = 1.0 / max(length(vec2<f32>(duvx.x, duvy.x)), 1e-6);
        let cyl_z = sqrt(max(1.0 - edge_x * edge_x, 0.12));
        let strand_v = mix(0.86, 1.16, out.strand_id);
        // Paired heads use narrower brow and lash ribbons. The high layer
        // selects the shared optical chart, while the low layer owns the skin.
        let portrait_fibre = out.integrated && hero_is_portrait(inst.rig_info.y);
        let paired_fibre = portrait_fibre && inst.rig_info.z != 0xffffffffu && (inst.rig_info.z >> 16u) != 0u;
        let measured_fibre = portrait_fibre && !paired_fibre;

        if (out.groom_kind == HERO_GROOM_EYELASH) {
            // 3D Graduated Curved Eyelashes (`kind == 3`): rich dark glossy keratin tapering to fine tips!
            // The narrower lash support carries the upper row alone. Keep
            // the root visible against the lid and taper to the same fine tip.
            let variation = fract(157.6 * out.strand_id);
            let diameter = select(mix(0.64, 0.98, variation), mix(0.88, 1.10, variation), paired_fibre);
            let shaft = mix(0.95, 0.20, pow(v_along, 1.35)) * select(1.0, diameter, portrait_fibre);
            let lash_w = select(shaft, diameter * (0.93 - 0.50 * smoothstep(0.40, 0.98, v_along)), measured_fibre);
            var across_c = 1.0 - smoothstep(lash_w * 0.44, lash_w, edge_d);
            if (out.integrated) {
                across_c = hhair_box(u_across, width_px, lash_w, hero_is_portrait(inst.rig_info.y));
            }
            let root_in = smoothstep(0.0, 0.05, v_along);
            let tip_out = 1.0 - smoothstep(select(0.66, 0.72, measured_fibre), 1.0, v_along);
            // Fade distant subpixel lashes before they cover the whole eye.
            // smeared into dark sockets (the painted head carries its lash line).
            let dist_fade = 1.0 - smoothstep(2.5, 5.0, dist);
            out.alpha = across_c * root_in * tip_out * select(0.94, 0.766, measured_fibre) * dist_fade;
            out.albedo = mix(vec3<f32>(0.020, 0.017, 0.015), base_hair * 0.20, 0.28) * mix(0.86, 1.14, out.strand_id);
            out.beta_r = mix(0.088, 0.058, wet);
            out.depth_ao = mix(0.72, 1.0, v_along) * mix(0.80, 1.0, cyl_z);
        } else if (out.groom_kind == HERO_GROOM_EYEBROW) {
            // Preserve variation across the shorter paired brow ribbons.
            // The two-segment shaft needs more coverage at its middle knot.
            let variation = fract(157.6 * out.strand_id);
            let diameter = select(mix(0.58, 0.96, variation), mix(0.80, 0.98, variation), paired_fibre);
            let brow_base = select(0.84, diameter, portrait_fibre);
            // The support itself narrows from the middle knot to the tip.
            // Keep an unbroken shaft and let the end feather once.
            let shaft = mix(brow_base, 0.20, pow(v_along, select(1.25, 1.65, paired_fibre)));
            let brow_w = select(shaft, diameter * (1.0 - 0.52 * smoothstep(0.43, 0.96, v_along)), measured_fibre);
            var across_c = 1.0 - smoothstep(brow_w * 0.40, brow_w, edge_d);
            if (out.integrated) {
                across_c = hhair_box(u_across, width_px, brow_w, hero_is_portrait(inst.rig_info.y));
            }
            let root_in = smoothstep(0.0, select(select(0.18, 0.08, paired_fibre), 0.075, measured_fibre), v_along);
            let tip_out = 1.0 - smoothstep(select(select(0.50, 0.70, paired_fibre), 0.72, measured_fibre), 1.0, v_along);
            // Gone by 7 m over the painted brow (doubled, it read as a dark bar at a distance).
            let dist_fade = 1.0 - smoothstep(3.5, 7.0, dist);
            let density = select(select(0.54, 0.97, portrait_fibre), 0.685, measured_fibre);
            out.alpha = across_c * root_in * tip_out * density * dist_fade;
            let brow_mul = mix(0.68, 0.82, smoothstep(0.10, 0.26, lk_luma(base_hair)));
            // The common floor clips all three channels of dark brows,
            // erasing the variation between neighbouring hairs.
            let pigment_floor = select(vec3f(0.026, 0.022, 0.020), vec3f(0.012, 0.006, 0.004), portrait_fibre);
            out.albedo = clamp(base_hair * brow_mul * strand_v, pigment_floor, vec3<f32>(0.82));
            out.beta_r = mix(0.130, 0.078, wet);
            out.depth_ao = mix(0.74, 1.0, smoothstep(0.0, 0.55, v_along)) * mix(0.84, 1.0, cyl_z);
        } else {
            // 3D Backlit Hair Flyaways & Hairline Baby-Hair Wisps (`kind == 1`):
            // Gossamer tapered silhouette-breaking strands always routed through smooth ALPHA_BLENDING!
            let fly_w = mix(0.88, 0.18, pow(v_along, 1.20));
            let across_c = 1.0 - smoothstep(fly_w * 0.35, fly_w, edge_d);
            let root_in = smoothstep(0.0, 0.16, v_along);
            let tip_out = 1.0 - smoothstep(0.52, 1.0, v_along);
            let dist_fade = 1.0 - smoothstep(2.8, 6.5, dist);
            // Keep the same thin loose hairs over the entire transition
            // between the direction map and the simulated fibres.
            let wisps = select(0.64, 0.19, hero_is_portrait(inst.rig_info.y));
            out.alpha = across_c * root_in * tip_out * (wisps * dist_fade);
            out.albedo = clamp(base_hair * strand_v * mix(0.94, 1.08, v_along), vec3<f32>(0.022, 0.019, 0.017), vec3<f32>(0.94));
            out.beta_r = mix(0.115, 0.068, wet);
            out.depth_ao = mix(0.84, 1.0, v_along);
        }

        out.albedo = out.albedo * mix(1.0, 0.68, wet);
        out.shift_jitter = (out.strand_id - 0.5) * 0.14;
        // Real cylindrical fiber normal across the 3D ribbon width (`edge_x`)
        // Collection UVs run across a ribbon in U, along it in V.
        if (imported) {
            out.t_world = select(-b_vec, b_vec, is_front);
            let footprint = max(abs(duvx.x) + abs(duvy.x), 1.0);
            let thin = 1.0 / footprint;
            let response = select(0.78, 0.88, out.groom_kind == HERO_GROOM_EYELASH);
            let coverage = response * thin * (1.0 - smoothstep(0.7, 1.0, v_along));
            let fade = 1.0 - smoothstep(2.5, 5.0, dist);
            if (!out.integrated) {
                out.alpha = mix(out.alpha, coverage * fade, 1.0 - thin);
            }
            if (out.groom_kind == HERO_GROOM_FLYAWAY) {
                // These ribbons already taper in the source. Give the
                // opaque shaft a depth-writing centre and retain a soft edge.
                let centre = 1.0 - smoothstep(0.24, 0.96, edge_d);
                let tip = 1.0 - smoothstep(0.73, 1.0, v_along);
                if (hero_is_portrait(inst.rig_info.y)) {
                    // U spans the raster support; V runs along the curve.
                    // Short, exposed hairs carry less material across the
                    // support than long locks. Taper both ends into the scalp.
                    let transverse = length(vec2<f32>(duvx.x, duvy.x));
                    let longitudinal = length(vec2<f32>(duvx.y, duvy.y));
                    let aspect = transverse / max(longitudinal, 1e-6);
                    let bundle = smoothstep(6.0, 28.0, aspect);
                    let shaft = mix(0.34, 1.48, bundle);
                    out.albedo = base_hair * strand_v * mix(0.72, 1.0, v_along) * mix(1.0, 0.68, wet);
                    let root = mix(0.55, 1.0, smoothstep(0.0, 0.22, v_along));
                    let taper = 1.0 - 0.58 * smoothstep(0.55, 0.95, v_along);
                    let cover = hhair_box(u_across, width_px, shaft * root * taper, false);
                    out.alpha = cover * fade * tip * mix(0.52, 1.0, bundle);
                    out.integrated = out.alpha < HHAIR_CORE_CUTOFF;
                } else {
                    out.alpha = max(out.alpha, centre * tip * fade);
                }
                out.beta_r = select(mix(0.22, max(out.beta_r, 0.15), thin),
                    mix(0.31, 0.215, thin), hero_is_portrait(inst.rig_info.y));
            } else {
                // A brow or lash can be narrower than a pixel. Integrate
                // the keratin lobe across the unresolved tangent range.
                out.beta_r = mix(0.34, max(out.beta_r, 0.24), thin);
            }
        }
        let axis = select(b_vec, t_vec, imported);
        let n_cyl = normalize(ng * cyl_z + axis * (edge_x * 0.65));
        out.n_world = select(ng, n_cyl, all(n_cyl == n_cyl));
        return out;
    }
    // Imported hair cards use the optical flow supplied with the actor.
    // ---- Regular 2K Hair Card Path ----
    let use_hd_hair = HF_HD_HEAD && (vflags & HERO_VF_HD_UV) != 0u
        && hd_layer < textureNumLayers(h_hd_hair_albedo)
        && textureDimensions(h_hd_hair_albedo).x > 1u;

    var flow_xy = vec2<f32>(0.0, 1.0);

    if (use_hd_hair) {
        let ha = textureSampleGrad(h_hd_hair_albedo, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy);
        let aux = textureSampleGrad(h_hd_hair_aux, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy);
        out.albedo = ha.rgb;
        out.alpha = clamp(max(ha.a, aux.r), 0.0, 1.0);
        flow_xy = aux.gb * 2.0 - 1.0;
        out.root_to_tip = clamp(mix(out.root_to_tip, aux.a, 0.7), 0.0, 1.0);
    } else if ((mat.flags & HERO_M_ATLAS) != 0u) {
        let layer = max(mat.layer, 0);
        let alb = textureSampleGrad(h_atlas_albedo, h_samp_clamp, in.uv, layer, duvx, duvy);
        out.albedo = alb.rgb;
        out.alpha = alb.a;
    } else {
        out.alpha = 0.0;
        return out;
    }

    if (inst.hair_tint.a > 0.01) {
        out.albedo = mix(out.albedo, inst.hair_tint.rgb, clamp(inst.hair_tint.a, 0.0, 1.0));
    }

    let root = smoothstep(0.06, 0.58, out.root_to_tip);
    out.depth_ao = mix(0.84, 1.0, root);
    out.albedo *= mix(1.0, 0.62, wet);
    out.beta_r = mix(0.132, 0.072, wet);
    out.shift_jitter = (out.strand_id - 0.5) * 0.06;

    // The atlas V direction is the shaft direction unless a measured flow
    // is available. A filtered zero vector carries no extra orientation.
    let axis = t_vec * flow_xy.x + b_vec * flow_xy.y;
    let length_sq = dot(axis, axis);
    if (length_sq > 1e-6) {
        out.t_world = axis * inverseSqrt(length_sq);
    }

    return out;
}

fn hhair_direct(s: HeroHairSample, t: vec3<f32>, n: vec3<f32>, v: vec3<f32>,
                l: vec3<f32>, scale: f32) -> vec3<f32> {
    if (s.collection) {
        let col = clamp(s.albedo, vec3<f32>(0.012), vec3<f32>(0.96));
        let single = collection_hair(t, v, l, col, s.beta_r, s.shift_jitter, scale);
        let wrap = saturate(0.5 + 0.5 * dot(n, l));
        let diffuse = col * ((0.28 + 0.72 * wrap) / HERO_PI);
        let projected = sqrt(saturate(1.0 - dot(l, t) * dot(l, t)));
        let visibility = mix(0.12, 1.0, smoothstep(-0.3, 0.6, dot(n, l)));
        return (single / (vec3<f32>(1.0) + single * 0.45) + diffuse) * (projected * visibility);
    }
    return hhair_bsdf_tt(t, n, v, l, s.albedo, s.beta_r, s.shift_jitter, scale);
}

// Integrate the broadened first reflection over the captured fibre
// direction. Bundles on the shell have a wider distribution of axes
// than a flyaway. The same closure sees the key and every local light.
fn hhair_bundle(s: HeroHairSample, v: vec3<f32>, l: vec3<f32>, exposure: f32) -> vec3<f32> {
    let t = s.t_world;
    let tl = dot(t, l);
    let tv = dot(t, v);
    let lv = dot(l, v);
    var ll = tl * tl;
    var vv = tv * tv;
    var vl = tl * tv;
    let shell = s.groom_kind == 0u;
    if (shell) {
        // E[axis axisᵀ] in the tangent plane. For a coherent bundle
        // this is the original rank-one projection. At zero alignment
        // every in-plane direction contributes equally.
        let bitangent = cross(s.n_world, t);
        let light_xy = vec2<f32>(tl, dot(l, bitangent));
        let view_xy = vec2<f32>(tv, dot(v, bitangent));
        let m = s.axis_moment;
        let moment = 0.5 * mat2x2<f32>(
            vec2<f32>(1.0 + m.x, m.y),
            vec2<f32>(m.y, 1.0 - m.x),
        );
        let light_axis = moment * light_xy;
        ll = dot(light_xy, light_axis);
        vv = dot(view_xy, moment * view_xy);
        vl = dot(view_xy, light_axis);
    }
    let projected = sqrt(saturate(1.0 - ll));
    let radial = (lv - vl) * inverseSqrt(max(0.0001, (1.0 - vv) * (1.0 - ll)));
    let half_phi = sqrt(saturate(0.5 + 0.5 * radial));
    let incidence = sqrt(saturate(0.5 + 0.5 * lv));
    let cuticle = 0.139 * half_phi;
    var reflected: f32;
    if (shell) {
        // The chart cannot distinguish root from tip. Match the variance
        // of the two opposite cuticle shifts with one normalized Gaussian.
        let axial_sq = max(0.0, ll + vv + 2.0 * vl);
        let inv_width = inverseSqrt(s.beta_r * s.beta_r + cuticle * cuticle);
        reflected = exp(-0.5 * axial_sq * inv_width * inv_width) * (inv_width / 2.5066283);
    } else {
        reflected = hhair_gaussian(tl + tv + cuticle + s.shift_jitter, s.beta_r);
    }
    let sheen = half_phi * hhair_fresnel(incidence) * reflected * exposure;
    let wrap = saturate(dot(s.n_world, l) * 0.5 + 0.5);
    let scatter = s.albedo * (0.18 + 0.68 * wrap + 0.44 * (1.0 - half_phi)) / HERO_PI;
    return projected * (sheen + scatter);
}

fn hhair_bundle_light(world: vec3<f32>, s: HeroHairSample, v: vec3<f32>,
                      d: f32, iv: IvEval) -> vec3<f32> {
    let n = s.n_world;
    let key = hero_sun_vis_iv(world, n, d, iv) * look.key.rgb;
    let shell = s.groom_kind == 0u;
    let lash = s.groom_kind == HERO_GROOM_EYELASH || s.groom_kind == HERO_GROOM_EYEBROW;
    let exposed = select(select(select(0.28, 0.077, shell), 0.11, lash), 0.112, s.groom_kind == HERO_GROOM_LOCK);
    var light = key * hhair_bundle(s, v, look.key_dir.xyz, exposed);
    let closed = hero_sm_enclosure_iv(world, iv);
    let cl = hero_light_cluster(world);
    for (var k = 0u; k < cl.y; k += 1u) {
        let li = sky_lights[sky_clusters[cl.x + k]];
        let delta = li.pos - world;
        let dist = max(length(delta), 1e-3);
        let l = delta / dist;
        let e = hero_local_light_e(li, l, dist);
        if (e > 1e-4) {
            let interior = closed > 0.05 && li.kind >= 4u && li.cos_outer < 0.0;
            let energy = li.color * e * select(1.0, 0.26, interior && !HF_CROWD_LAMPS);
            let cap = 6.0 / max(6.0, lk_luma(energy));
            light += energy * cap * hhair_bundle(s, v, l, exposed);
        }
    }
    let fill = hero_indirect_irradiance_iv(world, n, d, iv) / HERO_PI;
    let open_sky = hero_sky_fill(n, hero_rim_radiance_iv(world, n, iv));
    var indirect = fill * (s.albedo * 0.74 + vec3<f32>(exposed * 0.031)) + open_sky * s.albedo;
    if (s.groom_kind == HERO_GROOM_LOCK) {
        // The average fibre on the surface sees a broad range of directions.
        // Blend the specular part of this response toward the incident
        // radiance along the projected hair axis. Respect local occlusion.
        let r = hero_hair_reflection(n, s.t_world, v);
        let env = hero_env_occluded(hero_surface_env_iv(world, r, s.beta_r, iv, true), fill * HERO_PI);
        let incidence = sqrt(saturate(0.5 + 0.5 * dot(v, r)));
        let coat = hhair_fresnel(incidence);
        let scattered = (fill + open_sky) * s.albedo;
        indirect = mix(scattered, env, coat * sqrt(saturate(1.0 - dot(v, s.t_world) * dot(v, s.t_world))));
    }
    return hero_apply_fog_iv(world, (light + indirect) * s.depth_ao, iv);
}

fn hhair_shade(in: HeroVertOut, s: HeroHairSample) -> vec3<f32> {
    let world = in.world_thick.xyz;
    let to_cam = hframe.cam_pos.xyz - world;
    let dist_cam = length(to_cam);
    let v = to_cam / max(dist_cam, 1e-5);
    let close_hq = dist_cam <= 8.0;
    let iv = hero_eval_iv(world);
    let inst = h_instances[hero_slot(in.hero_aux)];
    if (s.collection && (hero_is_portrait(inst.rig_info.y) || s.groom_kind == HERO_GROOM_LOCK)) {
        return hhair_bundle_light(world, s, v, dist_cam, iv);
    }
    let n = s.n_world;
    let t = s.t_world;

    // Smooth macro hair-volume normal pointing outward from head center for hair cards
    // (`groom_kind == 0`): eliminates 180-degree back-facing ponytail fin luminance flips!
    let head_c = inst.pos_scale.xyz + vec3<f32>(0.0, 1.56 * max(inst.pos_scale.w, 0.5), 0.0);
    let to_w = world - head_c;
    let n_vol = select(n, normalize(to_w), dot(to_w, to_w) > 1e-4);
    let n_shade = select(n, normalize(mix(n, n_vol, 0.52)), s.groom_kind == 0u);

    var acc = vec3<f32>(0.0);

    let l_key = look.key_dir.xyz;
    let vis_key = hero_sun_vis_iv(world, n_shade, dist_cam, iv);
    let c_lum = lk_luma(s.albedo);
    let day_w = smoothstep(0.12, 0.55, lk_luma(look.key.xyz));

    // Less forward scattering at opaque roots and around the eyelids.
    var tt_scale = 1.0;
    if (s.groom_kind == HERO_GROOM_EYELASH) {
        tt_scale = 0.12;
    } else if (s.groom_kind == HERO_GROOM_EYEBROW) {
        tt_scale = 0.22;
    } else if (s.groom_kind == 0u) {
        tt_scale = select(
            mix(0.55, 0.92, smoothstep(0.30, 0.90, s.root_to_tip)),
            mix(0.22, 0.38, smoothstep(0.45, 0.92, s.root_to_tip)),
            s.alpha >= HHAIR_CORE_CUTOFF,
        );
    }

    let is_facial_hair = s.groom_kind == HERO_GROOM_EYELASH || s.groom_kind == HERO_GROOM_EYEBROW;
    // The sun reaches the hair as it reaches the rest of the scene: none in shadow (a floor of
    // 8 to 38 % of the key once lit shaded hair, a glowing head in the shade).
    let vis_hair = vis_key;
    let e_key = look.key.xyz * vis_hair;
    // When backlit (`dot(v, -l_key) > 0.22`) on hair (`groom_kind == 0`), damp oblique
    // protruding fins sitting on the shadow side of the head/ponytail so they blend seamlessly into
    // the shadowed ponytail mass instead of flashing 2 stark cream stripes!
    let backlit_w = smoothstep(0.22, 0.55, dot(v, -l_key));
    let macro_lit = smoothstep(-0.35, 0.35, min(dot(n_shade, l_key), dot(n_vol, l_key)));
    var fin_atten = 1.0;
    if (s.groom_kind == 0u) {
        let min_fin = select(0.34, 0.14, s.alpha >= HHAIR_CORE_CUTOFF);
        fin_atten = mix(1.0, mix(min_fin, 1.0, macro_lit), backlit_w);
    }
    acc = acc + e_key * hhair_direct(s, t, n_shade, v, l_key, tt_scale) * fin_atten;

    // Backscatter follows key irradiance and goes to zero in shadow.
    if (s.groom_kind == HERO_GROOM_FLYAWAY) {
        let tip_mask = 0.42 + 0.58 * s.root_to_tip;
        let back_rim = pow(clamp(dot(v, -l_key), 0.0, 1.0), 2.4) * tip_mask;
        let gold_t = pow(clamp(s.albedo, vec3<f32>(0.04), vec3<f32>(0.96)), vec3<f32>(0.55));
        acc = acc + e_key * gold_t * (back_rim * 0.30);
    }

    let sm_enc = hero_sm_enclosure_iv(world, iv);
    let out_w = 1.0 - sm_enc;
    let l_rim = look.rim_dir.xyz;
    let rim = hero_rim_radiance_iv(world, n_shade, iv);
    if (hero_is_portrait(inst.rig_info.y)) {
        acc += hero_sky_fill(n_shade, rim) * s.albedo;
    } else if (any(rim > vec3<f32>(0.0))) {
        let rim_bsdf = select(
            hhair_bsdf_fast(t, n_shade, v, l_rim, s.albedo, s.beta_r, s.shift_jitter),
            hhair_direct(s, t, n_shade, v, l_rim, tt_scale),
            close_hq,
        );
        acc = acc + rim * rim_bsdf * (0.45 * mix(0.32, 1.0, day_w));
    }

    // Local clustered lights (SF streetlamps, shop windows, Bay Market LEDs):
    // Full Marschner R+TT+TRT close-up (`<= 8 m`), fast diffuse+R beyond `8 m`.
    let cl = hero_light_cluster(world);
    let hair_hue_t = mix(vec3<f32>(1.0), clamp(s.albedo / max(c_lum, 0.03), vec3<f32>(0.65), vec3<f32>(1.35)), 0.24);
    for (var k = 0u; k < cl.y; k = k + 1u) {
        let li = sky_lights[sky_clusters[cl.x + k]];
        let d = li.pos - world;
        let dist = max(length(d), 1e-3);
        let l = d / dist;
        let e = hero_local_light_e(li, l, dist);
        if (e <= 1e-4) {
            continue;
        }
        let rad_raw = li.color * e * select(1.0, select(0.26, 1.0, HF_CROWD_LAMPS), sm_enc > 0.05 && li.kind >= 4u && li.cos_outer < 0.0);
        let rl = lk_luma(rad_raw);
        let rad = select(rad_raw, rad_raw * (6.0 / max(rl, 1e-4)), rl > 6.0);
        if (close_hq) {
            let bsdf_l = hhair_direct(s, t, n_shade, v, l, tt_scale);
            let th_l = 0.5 * (asin(clamp(dot(l, t), -0.995, 0.995)) + asin(clamp(dot(v, t), -0.995, 0.995)));
            let silky_r = hhair_gaussian(th_l - (HHAIR_ALPHA_R + s.shift_jitter), max(s.beta_r * 1.15, 0.14));
            let nl_l = pow(clamp(dot(n_shade, l), 0.0, 1.0), 0.70);
            // The mapped curl mass already integrates the collection
            // reflection lobe. A second highlight lights the whole shell.
            let lamp_sheen = hair_hue_t * (0.0465 * silky_r * nl_l * select(0.24, 0.10, is_facial_hair));
            acc = acc + rad * (bsdf_l + lamp_sheen);
        } else {
            acc = acc + rad * hhair_bsdf_fast(t, n_shade, v, l, s.albedo, s.beta_r, s.shift_jitter);
        }
    }

    // Physical Keratin Fresnel Sky-IBL Reflection (NEVER flat 0.28..0.48 sky floor -> ZERO blue lashes or blue hair!)
    let ind_irr = hero_indirect_irradiance_iv(world, n_shade, dist_cam, iv);
    let k_ms_ind = clamp(0.64 + 0.42 * pow(max(c_lum, 1e-4), 0.35), 0.64, 1.04);
    let ind_diff = ind_irr * (s.albedo * k_ms_ind / HERO_PI);

    // Scattering and reflection both receive the shared local light field.
    let r_aniso = hero_hair_reflection(n_shade, t, v);
    let fres_env = hhair_fresnel(max(dot(n_shade, v), 0.05));
    var env_spec_w = clamp(fres_env * 0.28, 0.010, 0.18);
    if (s.groom_kind == HERO_GROOM_EYELASH || s.groom_kind == HERO_GROOM_EYEBROW) {
        env_spec_w = fres_env * 0.14;
    }
    // Scale down sky-dome environment reflection cleanly at night & tint toward hair hue so dark night
    // hair cards never reflect cool-grey sky as flat matte-grey bang quads over dark scalp!
    let ind_spec = hero_env_occluded(hero_env_radiance_at_iv(world, r_aniso, select(0.28, 0.16, s.groom_kind == HERO_GROOM_EYELASH), iv), ind_irr)
        * (env_spec_w * (0.45 + 0.55 * s.root_to_tip) * mix(0.14, 1.0, day_w) * out_w)
        * mix(vec3<f32>(1.0), hair_hue_t, 0.45);

    // Close to the lid and brow the fibres occlude each other. The direct
    // response above models an isolated cylinder, including its white
    // Fresnel flash. Fade its exposed solid angle toward the root while
    // retaining diffuse bounce from the skin below the hairs.
    var lit = acc + ind_diff + ind_spec;
    if (is_facial_hair && s.integrated && hero_is_portrait(inst.rig_info.y)) {
        let exposed = mix(0.24, 0.63, smoothstep(0.16, 0.98, s.root_to_tip));
        lit = (acc + ind_spec) * exposed + ind_diff;
    }
    acc = lit * s.depth_ao;

    let hl = lk_luma(acc);
    let knee = max(skyu.bloom.x * 0.85, 1.4);
    if (hl > knee) {
        let soft_l = knee + (hl - knee) / (1.0 + (hl - knee) / max(knee * 0.55, 0.4));
        acc = acc * (soft_l / max(hl, 1e-4));
    }
    return hero_apply_fog_iv(world, max(acc, vec3<f32>(0.0)), iv);
}

// Pass 1: Opaque Hair Core Depth Pre-Pass (`alpha >= 0.72`, writes depth cleanly).
fn hero_hair_core_eval(in: HeroVertOut, is_front: bool) -> vec4<f32> {
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
    let s = hhair_resolve(in, duvx, duvy, is_front);
    // Integrated facial fibres already have filtered coverage. At a
    // wide sample the core would replace it with opaque colour and write
    // depth before the same sample was blended by the fringe pass.
    if (s.integrated && (s.groom_kind == HERO_GROOM_EYEBROW || s.groom_kind == HERO_GROOM_EYELASH)
        && hhair_direct_face(h_instances[hero_slot(in.hero_aux)].rig_info)) {
        discard;
    }
    if (s.alpha < HHAIR_CORE_CUTOFF) {
        discard;
    }
    return vec4<f32>(hhair_shade(in, s), 1.0);
}

@fragment
fn hero_hair_core_fs(in: HeroVertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return hero_hair_core_eval(in, is_front);
}

// Pass 2: Feathery Outer Strands, Temple Wisps, 3D Flyaways, 3D Eyebrows & Eyelash Tips.
// Smooth hardware ALPHA_BLENDING (`depth_write = false`, GreaterEqual) executed AFTER `ssss_v_fs`
// in single-sample SSSS mode (and right after `hair_core` otherwise).
fn hero_hair_fringe_eval(in: HeroVertOut, is_front: bool) -> vec4<f32> {
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
    let s = hhair_resolve(in, duvx, duvy, is_front);

    if (s.integrated) {
        if (s.alpha < 0.01) { discard; }
        return vec4<f32>(hhair_shade(in, s), s.alpha);
    }
    if ((s.groom_kind != HERO_GROOM_EYELASH && s.alpha >= HHAIR_CORE_CUTOFF) || s.alpha < 0.06) {
        discard;
    }
    let cov = smoothstep(0.06, HHAIR_CORE_CUTOFF, s.alpha);
    return vec4<f32>(hhair_shade(in, s), cov);
}

@fragment
fn hero_hair_fringe_fs(in: HeroVertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return hero_hair_fringe_eval(in, is_front);
}
