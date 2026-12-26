// Dedicated LOD0 Hero AAA Strand-Synthesized Marschner / Chiang Hair + 3D Micro-Groom Shader (`people_hero.rs`).
//
// Prepended with `look_common.wgsl`, `sky_common.wgsl`, feature constants
// (`HF_HD_HEAD`, `HF_SSS`, `HF_EYES`, `HF_HAIR_HQ`, `HF_HERO_CAST`, `HF_WRINKLES`, `HF_FUR`),
// and `people_hero_common.wgsl`.
//
// Features:
//   - Full Marschner (2003) / Chiang (2016) physical hair BSDF (`R + TT + TRT`)
//     + achromatic Dual-Scattering multiple-scatter approximation (1:1 scalp-matched
//     luminance on silver/blonde/brown/black hair) with bloom-safe soft HDR knee
//   - 2-scale ultra-fine procedural strand synthesis (~1080 individual hairs + ~280 locks)
//   - v4 Procedural 3D Micro-Groom Support (`HERO_VFLAG_MICRO_GROOM` -> `world_thick.w > 1.5`):
//       * `kind == 1` (`HERO_GROOM_FLYAWAY`): 3D backlit hair flyaways & hairline baby hairs (golden TT rim!)
//       * `kind == 2` (`HERO_GROOM_EYEBROW`): dense 3D chevron-flow directional eyebrow hairs
//       * `kind == 3` (`HERO_GROOM_EYELASH`): dense graduated 3D curved eyelashes (glossy dark keratin)
//       * `kind == 4` (`HERO_GROOM_STUBBLE`): slanted 3D individual cylindrical facial stubble whiskers
//       * `kind == 5` (`HERO_GROOM_SCALP_CARD`): layered 3D cranial hair strand cards sampling 2K 8-col atlas
//   - Full Sky-Hemisphere IBL + Night Streetlamp/Practical Marschner `R` & `TRT` specular sheen
//     (eliminates pitch-black night hair voids!).
//   - Smooth post-SSSS hardware `ALPHA_BLENDING` fringe (`hero_hair_fringe_fs`) with zero
//     opaque stochastic speckles on thin temple wisps and zero SSSS bleed over forehead bangs!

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

    // Live San Francisco wind + head-turn inertia sway (locked to 0 at roots, brows, lashes, and 3D stubble;
    // gentle outer-tip flutter on 3D flyaways and layered 3D scalp cards!).
    let can_sway = role != HERO_ROLE_BROW_LASH
        && groom_kind != HERO_GROOM_EYEBROW
        && groom_kind != HERO_GROOM_EYELASH
        && groom_kind != HERO_GROOM_STUBBLE;
    let is_card_lod = groom_kind == HERO_GROOM_SCALP_CARD || groom_kind == HERO_GROOM_DNA_CARD_LOD || groom_kind == HERO_GROOM_LOCK;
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
// with `tt_scale` controlling forward transmission (attenuated on opaque dark eyelashes/brows/stubble).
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

fn hhair_filaments(x: f32, id: f32) -> f32 {
    let i = floor(x);
    let r = hero_hash21(vec2<f32>(i, id * 274.0));
    let q = hero_hash21(vec2<f32>(i + 1.0, id * 274.0));
    return 2.0 * mix(r, q, smoothstep(0.16, 0.84, fract(x))) - 1.0;
}

fn hhair_lock(initial: HeroHairSample, base_hair: vec3f, uv: vec2f, width: f32,
              ng: vec3f, t_vec: vec3f, b_vec: vec3f, wet: f32) -> HeroHairSample {
    // The long axis is V. Two irregular group sizes break up the
    // sheen without a fixed screen-space frequency. As a ribbon
    // narrows each band integrates to its mean pigment.
    var out = initial;
    out.groom_kind = HERO_GROOM_LOCK;
    let id = out.strand_id;
    let u = uv.x;
    let v = uv.y;
    let turn = sin(v * 9.0 + 6.283 * id);
    let drift = sin(v * 19.0 + id * 41.0);
    let flow = u + (0.079 * turn + 0.024 * drift) * v;
    let veins = hhair_filaments(flow * 7.0, id)
        * (1.0 - smoothstep(0.067, 0.22, width));
    let fibre = hhair_filaments(flow * 19.0 + veins * 0.88, 1.0 + id)
        * (1.0 - smoothstep(0.027, 0.091, width));
    let grain = hhair_filaments(41.0 * v + 5.0 * fibre - veins + 31.5 * u, 2.0 + id);
    let comb = 0.44 * veins + 0.56 * fibre;
    let edge = min(u, 1.0 - u) + 0.106 * comb;
    let taper = 1.0 - v + 0.166 * comb + 0.025 * turn;
    // Root lengths differ even on a heavily combed hairline.
    let root = smoothstep(-0.044, 0.132, v - (0.024 * veins + 0.039 * fibre));
    let broken = 0.910 + 0.224 * comb + 0.088 * grain;
    out.alpha = smoothstep(-0.029, 0.17, edge) * root * smoothstep(-0.011, 0.092, taper) * min(1.0, broken);
    out.root_to_tip = v;
    out.albedo = base_hair * (0.801 + 0.205 * (id - 0.5) + 0.461 * comb + 0.093 * grain) * mix(1.0, 0.66, wet);
    out.n_world = normalize(ng + b_vec * (0.39 * comb + 0.09 * turn));
    out.t_world = normalize(t_vec + b_vec * (0.092 * turn + 0.155 * comb)
        + ng * (0.063 * drift + 0.123 * fibre + 0.062 * grain));
    out.depth_ao = 0.49 + 0.265 * smoothstep(0.0, 0.21, v) + 0.145 * comb;
    out.beta_r = mix(0.245, 0.195, wet) - comb * 0.083 + id * 0.084;
    out.shift_jitter = (id - 0.5) * 0.321 + 0.21 * comb + 0.073 * grain;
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
    let world_dx = dpdx(in.world_thick.xyz);
    let world_dy = dpdy(in.world_thick.xyz);
    let fine_fade = 1.0 - smoothstep(0.65, 2.45, dist);
    let lock_fade = 1.0 - smoothstep(0.95, 3.40, dist);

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

    // ---- Fast Path for Procedural 3D Micro-Groom Strands & Unified DNA Hair-Card LOD (`#117`, `#155`, `#209`) ----
    // Handles: 1=flyaway, 2=eyebrow, 3=eyelash, 4=3D slanted stubble, 5=layered 3D scalp cards,
    // 7=Unified DNA hair-card proxy (hidden < 14.5 m & cross-faded 14.5..16.5 m when `--strand-hair` is ON).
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
    // The generator packs the two-dimensional guides beside the shoe.
    // Recover the animated root-to-tip direction from the same chart the
    // ordinary crowd pass uses. No extra vertex stream or texture binding.
    if (HF_PORTRAIT && (inst.rig_info.y & HERO_JOB_CLOSEUP) != 0u &&
        hero_role_id(in.packed_tag) == HERO_ROLE_HAIR &&
        in.uv.x > 0.75 && in.uv.y > 0.25 && in.uv.y < 0.5) {
        let chart = in.uv * 256.0 - vec2f(192.0, 64.0);
        let bank = floor(chart / 32.0);
        let uv = (chart - bank * 32.0 - 3.0) / 26.0;
        let width = length(vec2f(duvx.x, duvy.x)) * (256.0 / 26.0);
        let sign_v = sign(duvx.x * duvy.y - duvy.x * duvx.y);
        let axis = sign_v * (duvx.x * world_dy - duvy.x * world_dx);
        let along = axis - ng * dot(ng, axis);
        let d = dot(along, along);
        let t = select(t_vec, along * inverseSqrt(max(d, 1e-18)), d > 1e-18);
        let col = textureSampleLevel(h_atlas_albedo, h_samp_clamp, in.uv, max(mat.layer, 0), 0.0).rgb;
        out.strand_id = (bank.x + bank.y * 2.0 + 0.5) * 0.25;
        return hhair_lock(out, col, uv, width, ng, t, cross(ng, t), wet);
    }
    if (is_micro) {
        let has_tint = dot(inst.hair_tint.rgb, inst.hair_tint.rgb) > 1e-5;
        let base_hair = select(vec3<f32>(0.18, 0.13, 0.09), inst.hair_tint.rgb, has_tint);
        let age_tier = f32((inst.rig_info.w >> HERO_AGE_SHIFT) & 3u);

        if (out.groom_kind == HERO_GROOM_LOCK) {
            return hhair_lock(out, base_hair, in.uv, length(vec2f(duvx.x, duvy.x)), ng, t_vec, b_vec, wet);
        }
        if (out.groom_kind == HERO_GROOM_DNA_CARD_LOD) {
            let lod_fade = select(1.0, smoothstep(14.5, 16.5, dist), HF_STRAND_HAIR);
            if (lod_fade <= 0.01) {
                out.alpha = 0.0;
                return out;
            }
            let use_hd_card = HF_HD_HEAD && hd_layer < textureNumLayers(h_hd_hair_albedo)
                && textureDimensions(h_hd_hair_albedo).x > 1u;
            var card_rgb = base_hair;
            var card_a = 1.0;
            if (use_hd_card) {
                let ha = textureSampleGrad(h_hd_hair_albedo, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy);
                card_rgb = mix(ha.rgb, base_hair * (0.85 + 0.30 * out.strand_id), clamp(inst.hair_tint.a * 0.55, 0.0, 0.55));
                card_a = ha.a;
            } else {
                let st = textureSampleGrad(h_hair_strands, h_samp_clamp, in.uv, duvx, duvy);
                card_rgb = base_hair * mix(0.84, 1.16, st.a);
                card_a = st.r;
            }
            out.alpha = clamp(card_a * lod_fade, 0.0, 1.0);
            out.albedo = clamp(card_rgb * mix(1.0, 0.64, wet), vec3<f32>(0.018, 0.015, 0.013), vec3<f32>(0.94));
            out.depth_ao = mix(0.62, 1.0, smoothstep(0.05, 0.55, out.root_to_tip));
            out.beta_r = mix(0.118, 0.068, wet);
            out.shift_jitter = (out.strand_id - 0.5) * 0.14;
            return out;
        }

        // Dedicated path for Layered 3D Cranial Hair Strand Cards (`HERO_GROOM_SCALP_CARD = 5`):
        // Directly samples the 2K 8-column `hair-strands-atlas.png` + `hair-strands-flow.png` (`#157`)!
        if (out.groom_kind == HERO_GROOM_SCALP_CARD) {
            let strand_tex = textureSampleGrad(h_hair_strands, h_samp_clamp, in.uv, duvx, duvy);
            let flow_tex = textureSampleGrad(h_hair_flow, h_samp_clamp, in.uv, duvx, duvy);
            let v_card = clamp(in.uv.y, 0.0, 1.0);
            out.root_to_tip = clamp(mix(out.root_to_tip, strand_tex.b, 0.55), 0.0, 1.0);
            let sid = fract(out.strand_id * 0.43 + strand_tex.a * 0.57);
            out.strand_id = sid;

            // Route ALL scalp cards strictly through soft post-SSSS `ALPHA_BLENDING` (`<= 0.68 < HHAIR_CORE_CUTOFF`)
            // with wide silky root (`v in [0..0.24]`), tip (`v in [0.64..1.0]`), and lateral column feathering
            // so ZERO opaque masking-tape rectangles ever enter `hair_core`!
            let root_feather = smoothstep(0.0, 0.24, v_card);
            let tip_feather = 1.0 - smoothstep(0.64, 1.0, v_card);
            let col_u = fract(in.uv.x * 8.0);
            let lat_feather = smoothstep(0.0, 0.14, col_u) * (1.0 - smoothstep(0.86, 1.0, col_u));
            let strand_cov = pow(clamp(strand_tex.r, 0.0, 1.0), 1.15);
            out.alpha = clamp(strand_cov * root_feather * tip_feather * lat_feather * 0.68, 0.0, 0.68);

            let base_lum = lk_luma(base_hair);
            let light_hair = smoothstep(0.16, 0.34, base_lum);
            let strand_val = mix(0.84, 1.18, sid);
            let strand_hue = mix(vec3<f32>(0.93, 0.96, 1.04), vec3<f32>(1.07, 0.98, 0.90), strand_tex.a);
            let root_grad = mix(mix(0.82, 0.95, light_hair), 1.06, smoothstep(0.0, 0.65, out.root_to_tip));
            var card_col = base_hair * strand_val * strand_hue * root_grad;
            if (age_tier >= 2.5 && base_lum < 0.36) {
                let silver_w = smoothstep(0.74, 0.88, sid) * 0.38;
                card_col = mix(card_col, vec3<f32>(0.68, 0.66, 0.62), silver_w);
            }
            out.albedo = clamp(card_col * mix(1.0, 0.64, wet), vec3<f32>(0.018, 0.015, 0.013), vec3<f32>(0.94));

            // Deep inter-strand depth AO (`flow_tex.a` in [0.14..1.00]) + root-to-tip self-shadowing
            let strand_ao = mix(mix(0.42, 0.68, light_hair), 1.0, flow_tex.a);
            let card_ao = mix(mix(0.72, 0.88, light_hair), 1.0, smoothstep(0.05, 0.58, out.root_to_tip))
                * mix(0.82, 1.0, hero_strand_id(in.packed_tag));
            out.depth_ao = clamp(strand_ao * card_ao, mix(0.36, 0.64, light_hair), 1.0);

            // Flow-mapped tangent + subtle sculpted strand-ridge normal curvature
            let flow_xy = select(
                vec2<f32>((strand_tex.g * 2.0 - 1.0) * 0.45, 1.0),
                flow_tex.rg * 2.0 - 1.0,
                textureDimensions(h_hair_flow).x > 1u,
            );
            let fl_len = length(flow_xy);
            let fl = select(vec2<f32>(0.0, 1.0), flow_xy / fl_len, fl_len > 1e-4);
            var t_flow = t_vec * fl.y + b_vec * fl.x;
            t_flow = t_flow - ng * dot(t_flow, ng);
            out.t_world = select(t_vec, normalize(t_flow), dot(t_flow, t_flow) > 1e-6);

            let b_flow = normalize(cross(ng, out.t_world));
            let curv = (flow_tex.b - 0.5) * 0.34;
            let n_card = normalize(ng + b_flow * curv);
            out.n_world = select(ng, n_card, all(n_card == n_card));

            out.beta_r = mix(0.118, 0.068, wet) * mix(0.84, 1.18, sid);
            out.shift_jitter = (sid - 0.5) * 0.16;
            return out;
        }

        // Individual 3D cylindrical fiber blades (`1=flyaway, 2=eyebrow, 3=eyelash, 4=stubble`)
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

        if (out.groom_kind == HERO_GROOM_STUBBLE) {
            // 3D Slanted Individual Beard/Stubble Whiskers (`kind == 4`, ~2,300 crisp blades):
            // Sleek dark charcoal-espresso & warm silver-grey shafts in smooth post-SSSS alpha (`<= 0.62`).
            let w_half = mix(0.82, 0.22, pow(v_along, 1.20));
            let across_c = 1.0 - smoothstep(w_half * 0.48, w_half, edge_d);
            let root_in = smoothstep(0.0, 0.08, v_along);
            let tip_out = 1.0 - smoothstep(0.70, 1.0, v_along);
            let dist_fade = 1.0 - smoothstep(2.4, 4.8, dist);
            out.alpha = across_c * root_in * tip_out * dist_fade * 0.62;

            var whisk_col = mix(vec3<f32>(0.022, 0.019, 0.017), base_hair * 0.30, 0.36) * strand_v;
            if (age_tier >= 1.5) {
                // Natural warm silver-grey salt (~35% on age >= 2) paired with crisp dark charcoal pepper!
                let salt_frac = clamp((age_tier - 1.0) * 0.18, 0.0, 0.36);
                let is_salt = smoothstep(1.0 - salt_frac - 0.05, 1.0 - salt_frac + 0.05, out.strand_id);
                whisk_col = mix(whisk_col, vec3<f32>(0.42, 0.40, 0.38) * mix(0.90, 1.12, out.strand_id), is_salt);
            }
            out.albedo = clamp(whisk_col, vec3<f32>(0.020, 0.017, 0.015), vec3<f32>(0.50));
            out.beta_r = mix(0.115, 0.072, wet);
            out.depth_ao = mix(0.48, 1.0, smoothstep(0.0, 0.52, v_along)) * mix(0.78, 1.0, cyl_z);
        } else if (out.groom_kind == HERO_GROOM_EYELASH) {
            // 3D Graduated Curved Eyelashes (`kind == 3`): rich dark glossy keratin tapering to fine tips!
            // The narrower lash support carries the upper row alone. Keep
            // the root visible against the lid and taper to the same fine tip.
            let variation = fract(157.6 * out.strand_id);
            let diameter = select(mix(0.64, 0.98, variation), mix(0.88, 1.10, variation), paired_fibre);
            let lash_w = mix(0.95, 0.20, pow(v_along, 1.35)) * select(1.0, diameter, portrait_fibre);
            var across_c = 1.0 - smoothstep(lash_w * 0.44, lash_w, edge_d);
            if (out.integrated) {
                across_c = hhair_box(u_across, width_px, lash_w, hero_is_portrait(inst.rig_info.y));
            }
            let root_in = smoothstep(0.0, 0.05, v_along);
            let tip_out = 1.0 - smoothstep(0.66, 1.0, v_along);
            // Gone by 5 m, as the stubble and flyaways go: at a 2-3 px eye the near-black cards
            // smeared into dark sockets (the painted head carries its lash line).
            let dist_fade = 1.0 - smoothstep(2.5, 5.0, dist);
            out.alpha = across_c * root_in * tip_out * 0.94 * dist_fade;
            out.albedo = mix(vec3<f32>(0.020, 0.017, 0.015), base_hair * 0.20, 0.28) * mix(0.86, 1.14, out.strand_id);
            out.beta_r = mix(0.088, 0.058, wet);
            out.depth_ao = mix(0.72, 1.0, v_along) * mix(0.80, 1.0, cyl_z);
        } else if (out.groom_kind == HERO_GROOM_EYEBROW) {
            // Preserve variation across the shorter paired brow ribbons.
            // The two-segment shaft needs more coverage at its middle knot.
            let variation = fract(157.6 * out.strand_id);
            let diameter = select(mix(0.58, 0.96, variation), mix(0.80, 0.98, variation), paired_fibre);
            let brow_base = select(0.84, diameter, portrait_fibre);
            let brow_w = mix(brow_base, 0.20, pow(v_along, select(1.25, 1.65, paired_fibre)));
            var across_c = 1.0 - smoothstep(brow_w * 0.40, brow_w, edge_d);
            if (out.integrated) {
                across_c = hhair_box(u_across, width_px, brow_w, hero_is_portrait(inst.rig_info.y));
            }
            let root_in = smoothstep(0.0, select(0.18, 0.08, paired_fibre), v_along);
            let tip_out = 1.0 - smoothstep(select(0.50, 0.70, paired_fibre), 1.0, v_along);
            // Gone by 7 m over the painted brow (doubled, it read as a dark bar at a distance).
            let dist_fade = 1.0 - smoothstep(3.5, 7.0, dist);
            let density = select(0.54, 0.97, portrait_fibre);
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

    // ---- Regular 2K Hair Card Path ----
    let use_hd_hair = HF_HD_HEAD && (vflags & HERO_VF_HD_UV) != 0u
        && hd_layer < textureNumLayers(h_hd_hair_albedo)
        && textureDimensions(h_hd_hair_albedo).x > 1u;

    var flow_xy = vec2<f32>(0.0, 1.0);

    if (use_hd_hair) {
        let ha = textureSampleGrad(h_hd_hair_albedo, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy);
        let aux = textureSampleGrad(h_hd_hair_aux, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy);
        let strand_tex = textureSampleGrad(h_hair_strands, h_samp_clamp, in.uv, duvx, duvy);
        out.albedo = ha.rgb;
        out.alpha = clamp(max(ha.a, aux.r), 0.0, 1.0);
        flow_xy = aux.gb * 2.0 - 1.0;
        out.root_to_tip = clamp(mix(out.root_to_tip, aux.a, 0.7), 0.0, 1.0);
        out.strand_id = fract(out.strand_id * 0.5 + strand_tex.a * 0.5);
    } else if ((vflags & HERO_VF_HERO_CAST) != 0u && textureDimensions(h_hair_strands).x > 1u) {
        let strand_tex = textureSampleGrad(h_hair_strands, h_samp_clamp, in.uv, duvx, duvy);
        let flow_tex = textureSampleGrad(h_hair_flow, h_samp_clamp, in.uv, duvx, duvy);
        out.alpha = strand_tex.r;
        out.root_to_tip = clamp(mix(out.root_to_tip, strand_tex.b, 0.8), 0.0, 1.0);
        out.strand_id = strand_tex.a;
        out.depth_ao = mix(0.55, 1.0, flow_tex.a);
        flow_xy = select(vec2<f32>((strand_tex.g * 2.0 - 1.0) * 0.45, 1.0), flow_tex.rg * 2.0 - 1.0, textureDimensions(h_hair_flow).x > 1u);
    } else if ((mat.flags & HERO_M_ATLAS) != 0u) {
        let layer = max(mat.layer, 0);
        let alb = textureSampleGrad(h_atlas_albedo, h_samp_clamp, in.uv, layer, duvx, duvy);
        out.albedo = alb.rgb;
        out.alpha = alb.a;
        let s_uv = in.uv * vec2<f32>(3.0, 1.0);
        let st_hi = textureSampleGrad(h_hair_strands, h_samp_repeat, s_uv, duvx * vec2<f32>(3.0, 1.0), duvy * vec2<f32>(3.0, 1.0));
        let fl_hi = textureSampleGrad(h_hair_flow, h_samp_repeat, s_uv, duvx * vec2<f32>(3.0, 1.0), duvy * vec2<f32>(3.0, 1.0));
        out.strand_id = fract(out.strand_id * 0.35 + st_hi.a * 0.65);
        flow_xy = select(vec2<f32>((st_hi.g - 0.5) * 0.45, 1.0), fl_hi.rg * 2.0 - 1.0, textureDimensions(h_hair_flow).x > 1u);
    }

    if (inst.hair_tint.a > 0.01) {
        out.albedo = mix(out.albedo, inst.hair_tint.rgb, clamp(inst.hair_tint.a, 0.0, 1.0));
    }

    // 2-Scale Ultra-Fine Procedural Hair-Strand Synthesis (~720 fine hairs + ~200 locks;
    // gated strictly by `lock_fade > 0.005` (`dist < 3.4 m`) so mid-distance hair skips trig & hashes!).
    let clump_var = mix(0.90, 1.10, out.strand_id);
    var lock_var = 1.0;
    var fiber_val = 1.0;
    var fiber_hue = vec3<f32>(1.0);
    var groove_ao = 1.0;
    var beta_var = mix(0.76, 1.28, out.strand_id);
    var shift_extra = 0.0;
    var f_x = 0.0;
    var l_x = 0.0;
    var f_h2 = 0.5;
    var l_h = 0.5;
    if (lock_fade > 0.005) {
        let micro_wave = sin(in.uv.y * 18.0 + in.uv.x * 11.0) * 0.0011 + sin(in.uv.y * 44.0 - in.uv.x * 29.0) * 0.00045;
        let u_fine = (in.uv.x + micro_wave) * 720.0;
        let f_idx = floor(u_fine);
        let f_frac = fract(u_fine);
        f_x = f_frac * 2.0 - 1.0;
        let f_cyl = sqrt(max(1.0 - f_x * f_x, 0.08));
        let f_h1 = hero_hash21(vec2<f32>(f_idx, floor(in.uv.y * 2.0) + 1.0));
        f_h2 = hero_hash21(vec2<f32>(f_idx * 1.73 + 17.0, 11.0));

        let u_lock = (in.uv.x + micro_wave * 0.6) * 195.0;
        let l_frac = fract(u_lock);
        l_x = l_frac * 2.0 - 1.0;
        let l_cyl = sqrt(max(1.0 - l_x * l_x, 0.14));
        l_h = hero_hash21(vec2<f32>(floor(u_lock), 3.0));

        lock_var = mix(1.0, mix(0.86, 1.14, l_h), lock_fade * 0.78);
        fiber_val = mix(1.0, mix(0.82, 1.18, f_h1), fine_fade * 0.85);
        fiber_hue = mix(vec3<f32>(1.0), mix(vec3<f32>(0.95, 0.97, 1.03), vec3<f32>(1.06, 0.98, 0.91), f_h2), fine_fade * 0.58);
        groove_ao = mix(1.0, mix(0.68, 1.06, f_cyl * 0.65 + l_cyl * 0.35), max(fine_fade * 0.85, lock_fade * 0.55));
        beta_var = mix(0.76, 1.28, mix(l_h, f_h1, fine_fade * 0.65));
        shift_extra = (l_h - 0.5) * 0.14 * lock_fade + (f_h1 - 0.5) * 0.26 * fine_fade;
    }

    let base_lum = lk_luma(out.albedo);
    let light_hair = smoothstep(0.16, 0.34, base_lum);
    let root_grad = mix(mix(0.90, 0.98, light_hair), 1.04, smoothstep(0.0, 0.60, out.root_to_tip));
    // Maintain realistic keratin melanin minimum floor so jet-black hair stays deep rich espresso-black at night!
    out.albedo = clamp(out.albedo * clump_var * lock_var * fiber_val * fiber_hue * root_grad, vec3<f32>(0.018, 0.015, 0.013), vec3<f32>(0.94));

    let root_ao = mix(mix(0.84, 0.96, light_hair), 1.0, smoothstep(0.06, 0.58, out.root_to_tip));
    let ao_floor = mix(0.56, 0.88, light_hair);
    out.depth_ao = clamp(out.depth_ao * root_ao * groove_ao, ao_floor, 1.0);

    out.albedo = out.albedo * mix(1.0, 0.62, wet);
    out.beta_r = mix(0.132, 0.072, wet) * beta_var;
    out.shift_jitter = (out.strand_id - 0.5) * 0.06 + shift_extra;

    let fl_len = length(flow_xy);
    let fl = select(vec2<f32>(0.0, 1.0), flow_xy / fl_len, fl_len > 1e-4);
    var t_flow = t_vec * fl.y + b_vec * fl.x;
    if ((vflags & HERO_VF_HERO_CAST) == 0u) {
        // UV-seam-free C1-continuous gravity-projected strand tangent for Rocketbox hair caps & ponytails:
        // eliminates 90-degree UV-island MikkT tangent flips that caused bright flat chalk-grey forehead
        // bang quads at night and discontinuous specular patches across overlapping hair cards!
        let down_p = vec3<f32>(0.0, -1.0, 0.0) - ng * (-ng.y);
        let down_l2 = dot(down_p, down_p);
        let crown_r = vec3<f32>(ng.x, 0.0, ng.z);
        let crown_l2 = dot(crown_r, crown_r);
        let t_grav = select(
            select(vec3<f32>(0.0, 0.0, -1.0), crown_r * inverseSqrt(crown_l2), crown_l2 > 1e-4),
            down_p * inverseSqrt(down_l2),
            down_l2 > 0.04,
        );
        let b_grav = normalize(cross(ng, t_grav));
        t_flow = t_grav + b_grav * (fl.x * 0.28);
    }
    t_flow = t_flow - ng * dot(t_flow, ng);
    out.t_world = select(t_vec, normalize(t_flow), dot(t_flow, t_flow) > 1e-6);

    if (lock_fade > 0.005) {
        let b_flow = normalize(cross(ng, out.t_world));
        let n_cyl = normalize(
            ng
            + b_flow * (f_x * 0.40 * fine_fade + l_x * 0.24 * lock_fade)
            + out.t_world * ((f_h2 - 0.5) * 0.16 * fine_fade + (l_h - 0.5) * 0.12 * lock_fade),
        );
        out.n_world = select(ng, n_cyl, all(n_cyl == n_cyl));
    } else {
        out.n_world = ng;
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
    let open_sky = hero_sky_fill(n, 1.0 - closed);
    let indirect = fill * (s.albedo * 0.74 + vec3<f32>(exposed * 0.031)) + open_sky * s.albedo;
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
    // The generated scalp swatch and its lock charts cover the same
    // hair. Evaluate the incident field once for both. The legacy cards
    // add a separate sky lobe on top of the indirect sky and reflection.
    let scalp = HF_PORTRAIT && (inst.rig_info.y & HERO_JOB_CLOSEUP) != 0u
        && hero_role_id(in.packed_tag) == HERO_ROLE_HAIR && s.groom_kind == 0u
        && in.uv.x > 0.25 && in.uv.x < 0.5 && in.uv.y < 0.25;
    if (scalp || (s.collection && (hero_is_portrait(inst.rig_info.y) || s.groom_kind == HERO_GROOM_LOCK))) {
        return hhair_bundle_light(world, s, v, dist_cam, iv);
    }
    let n = s.n_world;
    let t = s.t_world;

    // Smooth macro hair-volume normal pointing outward from head center for Rocketbox hair cards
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

    // Attenuate backlit TT transmission on opaque dark eyelashes/brows/stubble, flat scalp roots,
    // AND opaque core hair volumes (`s.alpha >= HHAIR_CORE_CUTOFF` -> kills pale-cream ponytail stripes
    // while preserving lush golden backlit TT halo on feathery fringe, tips & 3D flyaways!).
    var tt_scale = 1.0;
    if (s.groom_kind == HERO_GROOM_EYELASH) {
        tt_scale = 0.12;
    } else if (s.groom_kind == HERO_GROOM_EYEBROW) {
        tt_scale = 0.22;
    } else if (s.groom_kind == HERO_GROOM_STUBBLE) {
        tt_scale = 0.30;
    } else if (s.groom_kind == HERO_GROOM_SCALP_CARD) {
        tt_scale = 0.16 + 0.36 * smoothstep(0.35, 0.85, s.root_to_tip);
    } else if (s.groom_kind == 0u) {
        tt_scale = select(
            mix(0.55, 0.92, smoothstep(0.30, 0.90, s.root_to_tip)),
            mix(0.22, 0.38, smoothstep(0.45, 0.92, s.root_to_tip)),
            s.alpha >= HHAIR_CORE_CUTOFF,
        );
    }

    let is_facial_hair = s.groom_kind == HERO_GROOM_EYELASH || s.groom_kind == HERO_GROOM_EYEBROW || s.groom_kind == HERO_GROOM_STUBBLE;
    // The sun reaches the hair as it reaches the rest of the scene: none in shadow (a floor of
    // 8 to 38 % of the key once lit shaded hair, a glowing head in the shade).
    let vis_hair = vis_key;
    let e_key = look.key.xyz * vis_hair;
    // When backlit (`dot(v, -l_key) > 0.22`) on Rocketbox hair (`groom_kind == 0`), damp oblique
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

    // Extra golden backlit rim halo on 3D flyaways & subtle tip shimmer on scalp cards (never cream ribbons!)
    if (s.groom_kind == HERO_GROOM_FLYAWAY || s.groom_kind == HERO_GROOM_SCALP_CARD) {
        let tip_mask = select(smoothstep(0.55, 0.94, s.root_to_tip), 0.42 + 0.58 * s.root_to_tip, s.groom_kind == HERO_GROOM_FLYAWAY);
        let back_rim = pow(clamp(dot(v, -l_key), 0.0, 1.0), 2.4) * tip_mask;
        let gold_t = pow(clamp(s.albedo, vec3<f32>(0.04), vec3<f32>(0.96)), vec3<f32>(0.55));
        let rim_gain = select(0.05, 0.30, s.groom_kind == HERO_GROOM_FLYAWAY);
        acc = acc + e_key * gold_t * (back_rim * rim_gain);
    }

    let sm_enc = hero_sm_enclosure_iv(world, iv);
    let out_w = 1.0 - sm_enc;
    let l_rim = look.rim_dir.xyz;
    if (hero_is_portrait(inst.rig_info.y)) {
        acc += hero_sky_fill(n_shade, out_w) * s.albedo;
    } else if (out_w > 0.005) {
        let rim_bsdf = select(
            hhair_bsdf_fast(t, n_shade, v, l_rim, s.albedo, s.beta_r, s.shift_jitter),
            hhair_direct(s, t, n_shade, v, l_rim, tt_scale),
            close_hq,
        );
        acc = acc + look.rim.xyz * rim_bsdf * (0.45 * mix(0.32, 1.0, day_w) * out_w);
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

    // Exposure-safe overhead sky-dome Marschner R+TRT sheen: keeps dark night hair deep silky espresso-black
    // with cohesive streetlamp highlights (NEVER blowing into a silver-blue cardboard helmet under ×15 night EV!).
    let l_sky = normalize(vec3<f32>(0.0, 0.90, 0.0) + n_shade * 0.36);
    let sky_field = look.hemi_sky.xyz * 0.48 + look.ambient.xyz * 0.32;
    let sky_e = select(max(sky_field, vec3<f32>(0.0025, 0.0030, 0.0040)), sky_field, hero_is_portrait(inst.rig_info.y));
    let sky_ibl_gain = select(
        mix(0.22, 0.16, day_w),
        select(0.18, 0.08, s.groom_kind == HERO_GROOM_EYELASH || s.groom_kind == HERO_GROOM_EYEBROW),
        is_facial_hair,
    ) * out_w;
    let sky_bsdf_raw = select(
        hhair_bsdf_fast(t, n_shade, v, l_sky, s.albedo, max(s.beta_r * 1.4, 0.16), s.shift_jitter),
        hhair_bsdf_tt(t, n_shade, v, l_sky, s.albedo, max(s.beta_r * 1.4, 0.16), s.shift_jitter, tt_scale),
        close_hq,
    );
    let sky_bsdf = sky_bsdf_raw * sky_ibl_gain;
    let sky_ibl_spec = sky_e * sky_bsdf * (0.46 + 0.54 * clamp(n_shade.y * 0.5 + 0.5, 0.0, 1.0));

    let t_env = normalize(v - t * dot(v, t));
    let r_aniso = reflect(-v, normalize(mix(n_shade, t_env, 0.55)));
    let fres_env = hhair_fresnel(max(dot(n_shade, v), 0.05));
    var env_spec_w = clamp(fres_env * 0.28, 0.010, 0.18);
    if (s.groom_kind == HERO_GROOM_EYELASH || s.groom_kind == HERO_GROOM_EYEBROW) {
        env_spec_w = fres_env * 0.14;
    } else if (s.groom_kind == HERO_GROOM_STUBBLE) {
        env_spec_w = fres_env * 0.20;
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
    var lit = acc + ind_diff + sky_ibl_spec + ind_spec;
    if (is_facial_hair && s.integrated && hero_is_portrait(inst.rig_info.y)) {
        let exposed = mix(0.24, 0.63, smoothstep(0.16, 0.98, s.root_to_tip));
        lit = (acc + sky_ibl_spec + ind_spec) * exposed + ind_diff;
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
