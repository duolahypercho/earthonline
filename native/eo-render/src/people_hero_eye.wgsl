// Dedicated LOD0 Hero AAA Caustic Anatomical Eye Shader (`people_hero.rs`).
//
// Prepended with `look_common.wgsl`, `sky_common.wgsl`, feature constants
// (`HF_HD_HEAD`, `HF_SSS`, `HF_EYES`, `HF_HAIR_HQ`, `HF_HERO_CAST`), and
// `people_hero_common.wgsl`.
//
// Works gracefully on BOTH:
//   - Upgraded single-mesh Rocketbox eye regions (2K `h_hd_albedo` + forward-pole
//     alignment `normal_root.w` + live gaze axis `eye_target`), AND
//   - Dedicated anatomical separate-cornea Hero Cast meshes (`HERO_VF_CORNEA_SHELL`,
//     `HERO_ROLE_CORNEA_IRIS`, `HERO_ROLE_SCLERA`).
//
// Markers 152 and 156 use the licensed eye charts, material masks and
// single wet interface below. The following effects belong to older rigs:
//   - True cornea-focused opposite-side iris caustic glow: refracts incoming sun
//     and local lights through convex cornea (`IOR 1.376`) onto inward-tilted
//     concave iris bowl so light focuses brightly across the opposite iris arc
//   - Ultra-crisp wet cornea dual-reflection (`rough = 0.012` pinpoint sun/lamp
//     catchlight + `0.045` soft sky/cloud sheen)
//   - Radial stromal iris fiber relief + collarette warmth + dark collagen limbus
//     ring (cleanly overlaid on both Rocketbox 2K iris and Hero Cast iris atlas)
//   - Live pupil dilation driven by scene exposure (`EV100`) + emotional arousal
//   - Sclera corner vascularity + warm reddish sclera subsurface terminator wrap
//   - Soft top-22% upper-eyelid contact shadow gradient (with live blink tracking)
//   - Glistening lower-eyelid wet tear meniscus liquid highlight ribbon

const HEYE_CORNEA_IOR: f32 = 1.376;
const HEYE_INV_IOR: f32 = 0.7267442; // 1.0 / 1.376
const HEYE_CORNEA_F0: f32 = 0.0251;  // ((1.376 - 1) / (1.376 + 1))^2
const HEYE_CORNEA_ROUGH: f32 = 0.012;
const HEYE_IRIS_RADIUS: f32 = 0.25;  // anatomical 11.4 mm iris mapped to ~0.24..0.25 in eye UV
const HEYE_IRIS_DEPTH: f32 = 0.088;  // optical anterior chamber depth for Snell parallax (~2.2 mm)

@vertex
fn hero_eye_vs(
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
    out.tangent_sign = tangent_sign;
    out.head_local_ao = head_local_ao;
    out.uv = uv;
    out.packed_tag = packed_tag;
    out.hero_aux = hero_aux;
    return out;
}

// Compute sun + environment/probe portion of wet-cornea specular using hoisted `vis_key`, `sm_enc`, `iv`.
fn heye_cornea_sun_env(
    world: vec3<f32>,
    n_c: vec3<f32>,
    v: vec3<f32>,
    lid_shadow: f32,
    rough_core: f32,
    vis_key: f32,
    sm_enc: f32,
    iv: IvEval,
    measured_eye: bool,
) -> vec3<f32> {
    let f0 = vec3<f32>(HEYE_CORNEA_F0);
    let f0_wet = vec3<f32>(0.042);
    let nv = max(dot(n_c, v), 1e-4);
    let fresnel = HEYE_CORNEA_F0 + (1.0 - HEYE_CORNEA_F0) * pow(1.0 - nv, 5.0);

    var spec = vec3<f32>(0.0);
    let l_key = look.key_dir.xyz;
    let nl_key = max(dot(n_c, l_key), 0.0);
    if (nl_key > 0.0 && vis_key > 0.01) {
        let g_pin = hero_ggx(n_c, v, l_key, f0_wet, rough_core);
        let g_halo = hero_ggx(n_c, v, l_key, f0, 0.048) * 0.16;
        spec = spec + min(look.key.xyz * vis_key * nl_key * (g_pin + g_halo), vec3<f32>(4.6)) * mix(0.10, 1.0, lid_shadow);
    }

    let r = reflect(-v, n_c);
    var env_r0 = hero_env_radiance_at_iv(world, r, rough_core, iv);
    var env_r1 = hero_env_radiance_at_iv(world, r, 0.055, iv);
    if (HF_HERO_PROBE) {
        let pr0 = hero_probe_sample(r, rough_core);
        if (pr0.w > 0.01) {
            let pr1 = hero_probe_sample(r, 0.055);
            let cap0 = max(env_r0 * 2.4, vec3<f32>(0.35 * (1.0 - sm_enc * 0.65)));
            let cap1 = max(env_r1 * 2.2, vec3<f32>(0.30 * (1.0 - sm_enc * 0.65)));
            env_r0 = mix(env_r0, min(pr0.rgb, cap0), pr0.w * 0.78);
            env_r1 = mix(env_r1, min(pr1.rgb, cap1), pr1.w * 0.72);
        }
    }
    if (measured_eye) {
        // The physical look stores its diffuse sky in SH9. Use the
        // corresponding radiance for any missing exterior dome energy.
        // Preserve probe/volume coverage and the actual reflected horizon.
        let sky = smoothstep(-0.06, 0.10, r.y);
        let sky_rad = hero_sh(r) * (lk_phys() * (1.0 - sm_enc) * sky / HERO_PI);
        let incident = max(mix(env_r0, env_r1, 0.08), sky_rad);
        // Single wet interface, complementary to transmitted iris radiance.
        return spec + incident * (fresnel * lid_shadow);
    }
    let env_sharp = env_r0 * (fresnel * select(0.60, 0.72, HF_NPC_REALISM));
    let env_soft = env_r1 * (fresnel * 0.08);
    let day_w = smoothstep(0.12, 0.55, lk_luma(look.key.xyz)) * (1.0 - sm_enc);
    let l_win = normalize(l_key * 0.45 + vec3<f32>(0.0, 0.85, 0.25));
    let nl_win = max(dot(n_c, l_win), 0.0);
    let win_gain = select(0.16, 0.24, HF_NPC_REALISM);
    let win_pin = select(
        vec3<f32>(0.0),
        look.hemi_sky.xyz * (nl_win * win_gain * day_w) * hero_ggx(n_c, v, l_win, f0_wet, select(0.014, 0.011, HF_NPC_REALISM)),
        nl_win > 0.0 && day_w > 0.01,
    );
    // (`--npc-realism`) Photographic upper-sky vs lower-ground corneal horizon contrast so close-up eyes read alive.
    let horizon_contrast = select(1.0, mix(0.68, 1.18, smoothstep(-0.08, 0.26, r.y)), HF_NPC_REALISM);
    let env = min((env_sharp * horizon_contrast) + env_soft + win_pin, vec3<f32>(select(2.40, 2.60, HF_NPC_REALISM)));
    spec = spec + env * mix(0.12, 1.0, lid_shadow);
    return spec;
}

// Single clustered local light catchlight on wet cornea (shared inside ONE light loop!).
fn heye_cornea_local_one(li: HeroSkyLight, l: vec3<f32>, e: f32, n_c: vec3<f32>, v: vec3<f32>, lid_shadow: f32) -> vec3<f32> {
    let nl = max(dot(n_c, l), 0.0);
    if (nl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let f0 = vec3<f32>(HEYE_CORNEA_F0);
    let f0_wet = vec3<f32>(0.042);
    let r_pin = select(0.015, 0.032, li.size > 0.25);
    let g_pin = hero_ggx(n_c, v, l, f0_wet, r_pin);
    let g_wet = hero_ggx(n_c, v, l, f0, 0.058) * 0.06;
    return min(li.color * e * nl * (g_pin + g_wet) * 1.35, vec3<f32>(4.6)) * mix(0.16, 1.0, lid_shadow);
}

// Procedural radial iris stromal fibers + collarette ring + crypt relief.
fn heye_iris_fibers(ang: f32, r_norm: f32) -> vec3<f32> {
    let f1 = sin(ang * 52.0 + sin(ang * 13.0) * 1.45 + r_norm * 5.2);
    let f2 = sin(ang * 104.0 - r_norm * 9.5 + cos(ang * 23.0) * 1.25);
    let f3 = cos(ang * 29.0 + r_norm * 3.0);
    let fibers = 0.5 + 0.28 * f1 + 0.16 * f2 + 0.08 * f3;
    // Derivative along azimuthal angle for crisp stromal fiber micro-normal
    let df_ang = 0.28 * cos(ang * 52.0 + sin(ang * 13.0) * 1.45 + r_norm * 5.2)
               + 0.20 * cos(ang * 104.0 - r_norm * 9.5 + cos(ang * 23.0) * 1.25);
    let collarette = exp(-pow((r_norm - 0.34) * 10.0, 2.0));
    let crypts = smoothstep(0.28, 0.86, sin(ang * 19.0 + r_norm * 14.0) * cos(ang * 11.0 - r_norm * 8.0) * 0.5 + 0.5);
    let height = fibers * (0.76 + 0.24 * collarette) - 0.18 * crypts * (1.0 - r_norm);
    return vec3<f32>(clamp(height, 0.0, 1.0), collarette, clamp(df_ang, -1.0, 1.0));
}

// Cornea-focused opposite-side iris caustic irradiance factor for one light direction `l`.
// Physically calibrated (<= 1.05 on lit side, 0.0 in deep shadow) so irises show subtle rich
// opposite-arc warmth without EVER glowing radioactively brighter than the white sclera!
fn heye_iris_caustic(mapped: bool, ng: vec3<f32>, iris_bowl_n: vec3<f32>, n_fiber: vec3<f32>, l: vec3<f32>) -> f32 {
    if (mapped) {
        return collection_iris(n_fiber, iris_bowl_n, l);
    }
    let front_gate = smoothstep(-0.22, 0.18, dot(ng, l));
    if (front_gate <= 0.001) {
        return 0.0;
    }
    let refr_in = refract(-l, ng, HEYE_INV_IOR);
    let l_refr = select(l, normalize(-refr_in), dot(refr_in, refr_in) > 1e-4);
    let direct_bowl = max(dot(iris_bowl_n, l_refr), 0.0);
    let focus = pow(direct_bowl, 1.85) * 0.72;
    let stromal = max(dot(n_fiber, l_refr), 0.0) * 0.28;
    let wrap = max(dot(ng, l), 0.0) * 0.10;
    return min((focus + stromal + wrap) * front_gate, 1.05);
}

// Map `iris_color_idx` (0..7) into the 1024x512 4x2 iris atlas grid (locked #15).
fn heye_sample_iris(local_uv: vec2<f32>, idx: u32, duvx: vec2<f32>, duvy: vec2<f32>) -> vec3<f32> {
    let cell = idx & 7u;
    let col = f32(cell & 3u);
    let row = f32(cell >> 2u);
    let pad = 0.015;
    let clamped = clamp(local_uv, vec2<f32>(pad), vec2<f32>(1.0 - pad));
    let atlas_uv = vec2<f32>((col + clamped.x) * 0.25, (row + clamped.y) * 0.5);
    let scale = vec2<f32>(0.25, 0.5);
    return textureSampleGrad(h_iris_atlas, h_samp_clamp, atlas_uv, duvx * scale, duvy * scale).rgb;
}

// Unreal Engine, Copyright 1998–2026 Epic Games, Inc. All rights reserved.
// heye_lid_opacity is Modified Code adapted from M_eye_occlusion_unified
// and MI_eye_occlusion_unified in MetaHumanCharacter/Content/Lookdev_UHM/
// Eye/Materials at 6f69c116a96f7664f770d8b5cb6e05ca9cc33a09.
// Licensed Technology subject to ../../eo-agents/LICENSES/UnrealEngine-5.9.txt.
// The m5 chart runs outer to inner and upper to lower on both eyes.
// Only the inner and upper shadow radii are nonzero. All four borders
// attenuate the mask. The shared cornea pass has no scene colour for blur.
fn heye_lid_opacity(uv: vec2<f32>, portrait: bool) -> f32 {
    let d = vec4<f32>(uv.x, 1.0 - uv.x, uv.y, 1.0 - uv.y);
    let shadow = saturate((vec2<f32>(1.0) - d.yz / vec2<f32>(0.274399, 0.7504))
        / vec2<f32>(1.0 - 0.708, 1.0 - 0.4864));
    let border = saturate((vec4<f32>(1.0) - d / vec4<f32>(0.102, 0.2044, 0.1844, 0.05))
        / vec4<f32>(1.0, 1.0 - 0.382406, 1.0, 1.0));
    let keep = vec4<f32>(1.0) - border;
    let union_mask = 1.0 - (1.0 - shadow.x) * (1.0 - shadow.y);
    let mask = saturate(union_mask * keep.x * keep.y * keep.z * keep.w);
    let t = mask * mask;
    let opacity = 1.0 - (1.0 - 0.25 * t) * (1.0 - (1.0 - 0.901042) * t);
    if (!portrait) { return opacity; }
    // The shell overlaps the lid and the caruncle. Taper the contact
    // seal at the same four boundaries as the authored absorption.
    let h = uv.y;
    let seal = (1.0 - smoothstep(0.03, 0.38, h)) * 0.45 + smoothstep(0.80, 1.0, h) * 0.24;
    return opacity + (1.0 - opacity) * seal * keep.x * keep.y * keep.z * keep.w;
}

// Unreal Engine, Copyright 1998–2026 Epic Games, Inc. All rights reserved.
// Modified Code. See ../../eo-agents/LICENSES/UnrealEngine-5.9.txt.
// MetaHumanCharacter/Content/Lookdev_UHM/Eye at
// 6f69c116a96f7664f770d8b5cb6e05ca9cc33a09. M_eye_eyeball_unified,
// MI_eye_eyeball_unified_MH_preset_left and _left_right, MF_circularMask,
// MF_pupilScale, MF_refractedUVs and Common/Material_Functions/
// MF_normalRotator and MF_normalStrength. The photographic iris is preserved.
// The preset's mean transition widths omit the optional variation maps.
// Engine/Shaders/Private/{DeferredShadingCommon,ShadingModels}.ush at
// 3eff67728f3af055923319b71972e86b39cc77bd, IRIS_NORMAL desktop path.
const HEYE_SOURCE_SIZE: f32 = 0.165;
const HEYE_SOURCE_F0: f32 = 0.25 * 0.08;
const HEYE_SOURCE_ROUGH: f32 = 0.075;

// Match sky_light.wgsl's lens radii and half-angle widening. The street
// record's size is the mounting height. Area emitters carry square metres
// and the regular punctual lights use the shared street lens approximation.
fn heye_portrait_gloss(li: HeroSkyLight, dist: f32, rough: f32) -> f32 {
    let lens = select(0.30, 0.09, li.kind == 1u);
    let radius = select(lens, 0.5 * sqrt(max(li.size, 0.0)), li.kind >= 4u);
    return sqrt(min(1.0, rough * rough + radius / (2.0 * dist)));
}

// Colour and light use separate masks. The last two components apply
// sclera transmission at the limbus and tint at the canthi respectively.
fn heye_source_masks(radius: f32) -> vec4<f32> {
    let c = HEYE_SOURCE_SIZE;
    let rim = 1.0 - smoothstep(c - 0.0275, c + 0.0275, radius);
    let colour = (1.0 - smoothstep(c - 0.02, c + 0.02, radius)) * mix(1.0, rim, 0.5);
    let iris = 1.0 - smoothstep(c - 0.01 - 0.0314, c - 0.01 + 0.0314, radius);
    return vec4<f32>(colour, iris, 1.0 - smoothstep(c, c + 0.12, radius),
                     smoothstep(0.20, 0.35, radius));
}

fn heye_source_sclera(base: vec3<f32>, masks: vec4<f32>) -> vec3<f32> {
    let white = vec3<f32>(1.0);
    let transmission = mix(white, vec3<f32>(0.540625, 0.488099, 0.48262), masks.z);
    let limbus = mix(white, vec3<f32>(0.85, 0.892468, 1.0), masks.x);
    let corners = mix(white, vec3<f32>(0.65, 0.5525, 0.5525), masks.w);
    return base * vec3<f32>(1.1, 1.078, 1.078) * transmission * limbus * corners;
}

// Input is in units of iris radii. Output is a radius in the 1K source.
fn heye_source_pupil_radius(radius: f32, scale: f32) -> f32 {
    return 0.5 * (1.0 - saturate((1.0 - radius) * scale));
}

// The displacement texture is a depth from the globe's midplane. Subtract
// the depth at the outer edge of the cornea before refracting. Both values
// use the same independent scalar palette in the native 512px sclera tile.
fn heye_source_travel(v: vec3<f32>, n: vec3<f32>, axis: vec3<f32>,
                      plane: f32, edge: f32, coverage: f32) -> vec3<f32> {
    let ray = refract(-v, n, 1.00029 / 1.41);
    let facing = dot(v, axis);
    let depth = max(plane - edge, 0.0) * 1.630859375;
    return ray * (depth * coverage / mix(0.325, 1.0, facing * facing));
}

// EyeBxDF, punctual light with the energy-preserving transmission term.
// X is transmission before pigment / pi. Y is the reflected fraction
// per steradian including NoL. Shared GGX with equal lobe widths gives
// one distribution, one SmithJointApprox and native multiple scattering.
fn heye_source_light(n: vec3<f32>, iris: vec3<f32>, bowl: vec3<f32>, weight: f32,
                     v: vec3<f32>, l: vec3<f32>, rough: f32) -> vec2<f32> {
    let nl = saturate(dot(n, l));
    let incidence = mix(nl, collection_iris(iris, bowl, l), weight);
    let f0 = vec3<f32>(HEYE_SOURCE_F0);
    let vh = sqrt(saturate(0.5 + 0.5 * dot(v, l)));
    let transmitted = incidence * (1.0 - collection_fresnel(f0, vh).r);
    var reflected = 0.0;
    if (nl > 0.0 && vh > 0.0) {
        reflected = nl * collection_skin(n, v, l, f0, rough, rough, 0.0).r;
    }
    return vec2<f32>(transmitted, reflected);
}

// A valid scene probe replaces the environment where it sees geometry.
// Do not reconstruct sky over a dark reflection, or layer another wet
// highlight over the measured interface. Interior volumes take priority.
fn heye_source_environment(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>,
                           rough: f32, enclosure: f32, iv: IvEval,
                           portrait: bool, local_irr: vec3<f32>) -> vec3<f32> {
    let r = reflect(-v, n);
    let environment = hero_surface_env_iv(world, r, rough, iv, true);
    let probe = hero_probe_sample(r, rough);
    var incident = mix(environment, probe.rgb, probe.w * (1.0 - enclosure));
    if (portrait) {
        // Probe texels outside the captured geometry use the open sky.
        // Bound the mixed radiance at the socket just as on the adjacent
        // skin. The sun, lamps and wet highlights are separate lobes.
        incident = hero_env_occluded(incident, local_irr);
    }
    return incident * collection_fresnel(vec3<f32>(HEYE_SOURCE_F0), dot(n, v));
}

struct HeroEyeSurface {
    pigment: vec3<f32>,
    film: vec3<f32>,
    iris: vec3<f32>,
    caustic: vec3<f32>,
    iris_weight: f32,
};

// The preset stores rotations in turns. MF_normalRotator is the transpose
// of the UV rotation in the source's +V-down frame. Undo the OpenGL green
// conversion before rotating a sampled slope in that frame.
fn heye_source_rotation(cs: vec2<f32>) -> mat2x2<f32> {
    return mat2x2<f32>(cs, vec2<f32>(-cs.y, cs.x));
}

// M_eye_eyeball_unified nodes 625,609,118 → masks 164,167,168,171,192.
// Node 626 feeds the same unrotated globe UV into MF_refractedUVs (159).
// The EOH1 geometry is already posed by the eye bones. No second gaze
// rotation is required. Marker 152 retains its original packed axes.
const HEYE_UV_TO_OPTICAL: vec2<f32> = vec2<f32>(0.25, -0.25) / HEYE_SOURCE_SIZE;

fn heye_source_optical(uv: vec2<f32>) -> vec2<f32> {
    // The shared optical input is Y up with 0.25 units per iris radius.
    // V grows down the authored globe. The iris tile flips V back once.
    return (uv - 0.5) * HEYE_UV_TO_OPTICAL + 0.5;
}

fn heye_source_surface(uv: vec2<f32>, optical_xy: vec2<f32>, v: vec3<f32>,
                       ng: vec3<f32>, t: vec3<f32>, b: vec3<f32>, axis: vec3<f32>,
                       right: vec3<f32>, pupil: f32, layer: i32, right_eye: bool, iris_slot: u32,
                       ux: vec2<f32>, uy: vec2<f32>, ox: vec2<f32>, oy: vec2<f32>) -> HeroEyeSurface {
    let p = (optical_xy - 0.5) * 4.0;
    let masks = heye_source_masks(length(p) * HEYE_SOURCE_SIZE);
    let pad = 0.5 / f32(textureDimensions(h_hd_body_albedo).x);
    // Left/right sclera 0.25/0.65, iris 0.0/0.35. Both eyes share a
    // texture, but their vessels and stromal fibres have different axes.
    let sclera_rot = heye_source_rotation(select(vec2<f32>(0.0, 1.0), vec2<f32>(-0.58778525, -0.80901699), right_eye));
    let iris_rot = heye_source_rotation(select(vec2<f32>(1.0, 0.0), vec2<f32>(-0.58778525, 0.80901699), right_eye));
    let sclera_uv = clamp((sclera_rot * (uv - 0.5) + 0.5) * 0.25, vec2<f32>(pad), vec2<f32>(0.25 - pad));
    let sx = sclera_rot * ux * 0.25;
    let sy = sclera_rot * uy * 0.25;
    let sclera = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, sclera_uv, layer, sx, sy);
    let slope = textureSampleGrad(h_hd_body_normal, h_samp_clamp, sclera_uv, layer, sx, sy).xy * 2.0 - 1.0;
    let flip = vec2<f32>(1.0, -1.0);
    let film_xy = transpose(sclera_rot) * (slope * flip);
    let film_mapped = ng * sqrt(max(0.0, 1.0 - dot(film_xy, film_xy))) + t * film_xy.x + b * film_xy.y;
    let film = normalize(mix(ng, film_mapped, mix(1.0, 0.1, masks.x)));
    let depth_uv = clamp(uv * 0.25, vec2<f32>(pad), vec2<f32>(0.25 - pad));
    let plane = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, depth_uv, layer, ux * 0.25, uy * 0.25).a;
    let edge_uv = (vec2<f32>(0.5) + vec2<f32>(HEYE_SOURCE_SIZE, 0.0)) * 0.25;
    let edge = textureSampleLevel(h_hd_body_albedo, h_samp_clamp, edge_uv, layer, 0.0).a;
    let up = cross(axis, right);
    let travel = heye_source_travel(v, film, axis, plane, edge, masks.x);
    let refracted = p + vec2<f32>(dot(travel, right), dot(travel, up));
    let distance = length(refracted);
    let direction = refracted / max(distance, 1e-6);

    // Keep the authored 0.95 at daylight and scale by the live iris
    // annulus as the pupil dilates. The outer rim stays fixed.
    let scale = 0.95 * (1.0 - 0.24) / (1.0 - pupil);
    let r = heye_source_pupil_radius(distance, scale);
    let iris_uv = vec2<f32>(0.75, 0.25) + iris_rot * (direction * flip) * min(0.5 * r, 0.25 - pad);
    let ix = iris_rot * (ox * flip) * scale;
    let iy = iris_rot * (oy * flip) * scale;
    // Paired residents share corneal detail. Blend their colour tile into
    // the measured annulus at the same refraction and live pupil radius.
    var pigment = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, iris_uv, layer, ix, iy).rgb;
    if (iris_slot < 8u && masks.x > 0.0) {
        let uv_iris = vec2f(0.5) + iris_rot * (direction * flip) * min(r, 0.465);
        let tint = heye_sample_iris(uv_iris, iris_slot, ix * 2.0, iy * 2.0);
        // The scanned iris contains its own radial falloff. Change pigment
        // in optical density, preserving the darker fibre structure under
        // the palette and the natural pupil transition on the chart.
        let ratio = tint / max(vec3f(0.012), pigment);
        pigment *= sqrt(clamp(ratio, vec3f(0.12), vec3f(2.20)));
    }
    let sampled = textureSampleGrad(h_hd_body_normal, h_samp_clamp, iris_uv, layer, ix, iy).xy * 2.0 - 1.0;
    let xy = (transpose(iris_rot) * (sampled * flip)) * flip;
    let ring = mix(1.0, 0.58125, smoothstep(0.335, 0.435, r));
    let feather = 0.45 * (1.0 - smoothstep(0.085, 0.285, r));
    let opening = max(1.0 - smoothstep(0.115, 0.135, r), feather);
    let iris_colour = pigment * (ring * (1.0 - opening));
    let iris_normal = normalize(axis * sqrt(max(0.01, 1.0 - dot(xy, xy))) + right * xy.x + up * xy.y);
    let depth = pow(0.15 * distance, 0.35);
    let caustic = normalize(mix(axis, -film, masks.y * depth));
    return HeroEyeSurface(mix(heye_source_sclera(sclera.rgb, masks), iris_colour, masks.x),
                          film, iris_normal, caustic, masks.y);
}

// The portrait globe carries a constant frame per rigid eye joint. Its
// two octahedral directions can cross the world-space −Z seam.
fn heye_globe_axis(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), e >= vec2<f32>(0.0));
        v = vec3<f32>((vec2<f32>(1.0) - abs(e.yx)) * s, v.z);
    }
    return normalize(v);
}

// An overhead source sees the upper rim. A source below the eye
// sees the lower rim. Keep the same visibility on both wet and
// transmitted light and leave the direct shadow receiver intact.
fn heye_lid_visibility(contact: vec2f, elevation: f32) -> f32 {
    let blocked = contact.x * max(elevation, 0.0) + contact.y * max(-elevation, 0.0);
    return 1.0 - saturate(blocked);
}

fn hero_eye_eval(in: HeroVertOut, is_front: bool) -> vec4<f32> {
    // In the optional collection charts, the calibrated 6.1 mm iris spans
    // 0.25 attribute units and 0.42 of one half-width tile per radius.
    let optical_xy = vec2<f32>(in.normal_root.w, in.head_local_ao.w);
    let optical_dx = dpdx(optical_xy);
    let optical_dy = dpdy(optical_xy);
    let iris_dx = optical_dx * vec2<f32>(0.84, -0.84);
    let iris_dy = optical_dy * vec2<f32>(0.84, -0.84);
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);

    // Integrate the curvature within a pixel into the GGX slope width.
    // A 0.01 roughness lobe otherwise misses the sampled sun at portrait scale.
    let dx = dpdx(in.normal_root.xyz);
    let dy = dpdy(in.normal_root.xyz);
    let variance = (dot(dx, dx) + dot(dy, dy)) / 12.0;
    let world = in.world_thick.xyz;
    let dist = length(world - hframe.cam_pos.xyz);
    let detail_fade = 1.0 - smoothstep(0.55, 2.35, dist);
    let v = normalize(hframe.cam_pos.xyz - world);
    var ng = normalize(in.normal_root.xyz);
    if (!is_front) {
        ng = -ng;
    }
    let ng_v = dot(ng, v);
    if (ng_v < 0.05) {
        ng = normalize(ng + v * (0.05 - ng_v));
    }

    // Orthonormal eyeball TBN
    var t_vec = in.tangent_sign.xyz - ng * dot(in.tangent_sign.xyz, ng);
    if (dot(t_vec, t_vec) > 1e-8) {
        t_vec = normalize(t_vec);
    } else {
        let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(ng.y) > 0.92);
        t_vec = normalize(cross(up, ng));
    }
    let b_vec = cross(ng, t_vec) * in.tangent_sign.w;

    let slot = hero_slot(in.hero_aux);
    let inst = h_instances[slot];
    let mat = h_materials[hero_mat_id(in.packed_tag)];
    let hd_layer = hero_hd_layer(in.hero_aux);
    let role = hero_role_id(in.packed_tag);
    let vflags = hero_vflags(in.packed_tag);
    // EOH1 roles 0x54 and 0x55 opt into two eye tiles on the body page.
    // Keep the face chart and the original photographic atlas independent.
    // Both feature paths can upload the collection's HD eye/body page.
    // When neither is active, keep the original crowd UV fallback.
    let mapped_eye = (HF_HD_HEAD || HF_HUMAN_DNA) && (mat.flags & HERO_M_ATLAS) != 0u
        && ((mat.flags >> 27u) & 15u) != 0u
        && (vflags & HERO_VF_HD_UV) != 0u && (vflags & HERO_VF_HD_BODY) != 0u
        && hd_layer < textureNumLayers(h_hd_body_albedo)
        && textureDimensions(h_hd_body_albedo).x > 1u;
    let is_cornea_shell = (vflags & HERO_VF_CORNEA_SHELL) != 0u;
    let chart = u32(round(in.world_thick.w * 255.0));
    let direct_eye = mapped_eye && (chart == 152u || chart == 156u);
    let portrait_globe = direct_eye && chart == 156u && HEYE_SOURCE_CHART && hero_is_portrait(inst.rig_info.y);
    // Match ActiveHeroDraw::world_pos and HERO_EYE_CORNEA_MAX_DIST_M.
    // Testing fragment distance here would switch the opaque eye and its
    // transparent lid at different ranges.
    let to_actor = inst.pos_scale.xyz + vec3<f32>(0.0, 1.0, 0.0) - hframe.cam_pos.xyz;
    let lid_pass = mapped_eye && (HF_EYES || HF_HERO_CAST) && dot(to_actor, to_actor) <= 64.0;
    if (is_cornea_shell && chart == 155u && (mat.flags & HERO_M_ATLAS) != 0u) {
        if (!lid_pass) { return vec4<f32>(0.0); }
        // Premultiplied absorption over the lit eye, before the m7 wet edge.
        let opacity = heye_lid_opacity(in.uv, hero_is_portrait(inst.rig_info.y));
        return vec4<f32>(0.0, 0.0, 0.0, opacity);
    }
    let is_hero_cast = (vflags & HERO_VF_HERO_CAST) != 0u;
    let is_human_dna = HF_HUMAN_DNA && (inst.rig_info.w & HERO_IFLAG_HUMAN_DNA) != 0u;
    let iris_idx = (inst.rig_info.w >> 4u) & 7u;

    // Smooth, C1-continuous world-space optical gaze hint (NEVER hard-branches across the eyeball!)
    // and world-vertical eyelid basis so upper-lid shadow & meniscus are 100% seam-free.
    var f_world = ng;
    let has_target = dot(inst.eye_target.xyz, inst.eye_target.xyz) > 0.04;
    if (has_target) {
        let to_tgt = normalize(inst.eye_target.xyz - world);
        let align_w = smoothstep(0.25, 0.78, dot(to_tgt, ng));
        f_world = normalize(mix(ng, to_tgt, align_w));
    }
    let eye_up = vec3<f32>(0.0, 1.0, 0.0);
    let right_raw = cross(eye_up, f_world);
    let eye_right = select(vec3<f32>(1.0, 0.0, 0.0), normalize(right_raw), dot(right_raw, right_raw) > 1e-4);

    // Strong soft analytical upper-eyelid & lash cast shadow across the top ~26% of visible eyeball
    // (`ng.y` is strictly continuous across the entire sphere -> zero seams, cures wide "staring doll eyes"!).
    // Decouple wet cornea specular occlusion (`cornea_lid`) strictly to the top lash margin so daylight
    // & night eyes retain crisp sparkling wet catchlights across the visible open cornea!
    let blink = clamp(inst.eye_target.w, 0.0, 1.0);
    let ey_up = clamp(ng.y, -1.0, 1.0);
    let upper_grad = select(smoothstep(-0.24, 0.12, ey_up + blink * 0.45),
        smoothstep(-0.06, 0.25, ey_up + blink * 0.45), mapped_eye);
    let lash_rim = smoothstep(0.00, 0.24, ey_up + blink * 0.38);
    let lower_rim = smoothstep(-0.16, -0.40, ey_up);
    let lid_ao = mix(1.0, 0.08, upper_grad) * mix(1.0, 0.46, lash_rim) * mix(1.0, 0.64, lower_rim);
    // The collection cornea is more convex than a spherical eyeball.
    // Drive upper-lid coverage from the measured 6.1 mm iris coordinates.
    let lid_y = select(ey_up, (optical_xy.y - 0.5) * 2.0, mapped_eye);
    let mesh_lid = chart == 156u && lid_pass;
    let cornea_lid = select(1.0 - smoothstep(0.16, 0.34, lid_y + blink * 0.42), 1.0, mesh_lid);

    // Dedicated 3D Wet Lower-Eyelid Tear Meniscus & Inner Lacrimal Caruncle Ribbon
    // (`HERO_GROOM_TEAR_MENISCUS = 6` -> `world_thick.w = 8.0`, composited post-SSSS via PREMULTIPLIED_ALPHA!).
    if (in.world_thick.w > 7.5) {
        let t_in = clamp(in.uv.x, 0.0, 1.0);   // 0 = inner lacrimal caruncle .. 1 = outer canthus
        let v_lid = clamp(in.uv.y, 0.0, 1.0);  // 0 = eyeball edge .. 1 = lower lid margin
        let across = sin(v_lid * HERO_PI);
        let melanin = hero_skin_melanin(inst.rig_info.w, vec3<f32>(0.5));
        let iv_m = hero_eval_iv(world);
        let sm_enc_m = hero_sm_enclosure_iv(world, iv_m);

        // 1. Subtle recessed moist rose-mauve inner lacrimal caruncle (feathered cleanly to 0 at t=0 and t=0.22!)
        let car_env = smoothstep(0.0, 0.05, t_in) * (1.0 - smoothstep(0.08, 0.22, t_in)) * pow(max(across, 0.0), 0.75);
        let car_alb = mix(vec3<f32>(0.36, 0.14, 0.13), vec3<f32>(0.20, 0.08, 0.08), melanin);
        let l_key_m = look.key_dir.xyz;
        let vis_m = hero_key_vis_iv(world, ng, dist, iv_m, hero_inset_limit(world, ng, slot));
        let wrap_m = clamp((dot(ng, l_key_m) + 0.30) / 1.30, 0.0, 1.0);
        var car_irr = look.key.xyz * vis_m * wrap_m + hero_indirect_irradiance_iv(world, ng, dist, iv_m);
        let men_env = smoothstep(0.02, 0.12, t_in) * (1.0 - smoothstep(0.86, 1.0, t_in)) * across;
        let n_men = normalize(ng + eye_up * (0.50 * (1.0 - v_lid * 0.45)));
        var car_spec_l = vec3<f32>(0.0);
        var men_spec_l = vec3<f32>(0.0);
        let cl_m = hero_light_cluster(world);
        for (var km = 0u; km < cl_m.y; km = km + 1u) {
            let li = sky_lights[sky_clusters[cl_m.x + km]];
            let dm = li.pos - world;
            let dist_m = max(length(dm), 1e-3);
            let lm = dm / dist_m;
            let em = hero_local_light_e(li, lm, dist_m);
            if (em > 1e-4) {
                car_irr = car_irr + li.color * em * clamp((dot(ng, lm) + 0.25) / 1.25, 0.0, 1.0);
                if (car_env > 0.005) {
                    car_spec_l = car_spec_l + heye_cornea_local_one(li, lm, em, ng, v, 0.85);
                }
                if (men_env > 0.005) {
                    men_spec_l = men_spec_l + heye_cornea_local_one(li, lm, em, n_men, v, 1.0);
                }
            }
        }
        let car_diff = car_irr * (car_alb / HERO_PI) * 0.72;
        var car_spec = vec3<f32>(0.0);
        if (car_env > 0.005) {
            car_spec = (heye_cornea_sun_env(world, ng, v, 0.85, 0.040, vis_m, sm_enc_m, iv_m, false) + car_spec_l) * (car_env * 0.55);
        }
        let car_a = clamp(car_env * 0.58, 0.0, 0.58);

        // 2. Hairline-thin concave wet lower-eyelid liquid tear meniscus ribbon catching crisp glints
        let nv_m = max(dot(n_men, v), 1e-4);
        let fres_m = 0.025 + 0.975 * pow(1.0 - nv_m, 3.8);
        var men_spec = vec3<f32>(0.0);
        if (men_env > 0.005) {
            men_spec = (heye_cornea_sun_env(world, n_men, v, 1.0, 0.012, vis_m, sm_enc_m, iv_m, false) + men_spec_l) * (men_env * 0.95);
        }
        let men_a = clamp(men_env * (0.04 + 0.30 * fres_m), 0.0, 0.34);

        let total_a = clamp(max(car_a, men_a), 0.0, 0.62);
        let premul_rgb = car_diff * car_a + car_spec + men_spec;
        if (total_a < 0.005 && lk_luma(premul_rgb) < 0.004) {
            discard;
        }
        return vec4<f32>(hero_apply_fog_iv(world, max(premul_rgb, vec3<f32>(0.0)), iv_m), total_a);
    }

    // Separate transparent outer cornea shell mesh (Hero Cast GLBs):
    // premultiplied physical Fresnel transmission (`L_out = cornea_spec + (1 - F) * L_iris`).
    if (is_cornea_shell) {
        let edge = chart == 153u && (mat.flags & HERO_M_ATLAS) != 0u;
        if (edge && !mapped_eye) {
            return vec4<f32>(0.0);
        }
        let iv_c = hero_eval_iv(world);
        let sm_enc_c = hero_sm_enclosure_iv(world, iv_c);
        let vis_c = hero_key_vis_iv(world, ng, dist, iv_c, hero_inset_limit(world, ng, slot));
        let nv = max(dot(ng, v), 1e-4);
        let fresnel = clamp(HEYE_CORNEA_F0 + (1.0 - HEYE_CORNEA_F0) * pow(1.0 - nv, 5.0), 0.025, 0.42);
        let tear_band = smoothstep(-0.18, -0.36, ey_up) * (1.0 - smoothstep(-0.46, -0.70, ey_up));
        let do_tb = !edge && tear_band > 0.01 && dist < 5.0;
        let n_men = normalize(ng + eye_up * 0.44);
        let wet_lid = select(cornea_lid, 1.0, edge);
        let portrait_margin = edge && HEYE_SOURCE_CHART && hero_is_portrait(inst.rig_info.y);
        var margin_rough = HEYE_SOURCE_ROUGH;
        var cornea_spec: vec3<f32>;
        if (portrait_margin) {
            // The authored strip curves sharply across the lid. Integrate
            // its normal footprint before sampling a light or the probe.
            margin_rough = sqrt(sqrt(min(variance, 0.028) + pow(HEYE_SOURCE_ROUGH, 4.0)));
            let nl = max(dot(ng, look.key_dir.xyz), 0.0);
            let sun = hero_ggx(ng, v, look.key_dir.xyz, vec3<f32>(HEYE_SOURCE_F0), margin_rough);
            let local_irr = hero_indirect_irradiance_iv(world, ng, dist, iv_c);
            cornea_spec = heye_source_environment(world, ng, v, margin_rough, sm_enc_c, iv_c, true, local_irr)
                + min(look.key.xyz * vis_c * nl * sun, vec3<f32>(4.6));
        } else {
            cornea_spec = heye_cornea_sun_env(world, ng, v, wet_lid, HEYE_CORNEA_ROUGH, vis_c, sm_enc_c, iv_c, edge);
        }
        var tear_boost = vec3<f32>(0.0);
        if (do_tb) {
            tear_boost = heye_cornea_sun_env(world, n_men, v, 1.0, 0.014, vis_c, sm_enc_c, iv_c, false);
        }
        let cl_c = hero_light_cluster(world);
        for (var kc = 0u; kc < cl_c.y; kc = kc + 1u) {
            let li = sky_lights[sky_clusters[cl_c.x + kc]];
            let dc = li.pos - world;
            let dist_c = max(length(dc), 1e-3);
            let lc = dc / dist_c;
            let ec = hero_local_light_e(li, lc, dist_c);
            if (ec <= 1e-4) {
                continue;
            }
            if (portrait_margin) {
                let nl = max(dot(ng, lc), 0.0);
                let gloss = heye_portrait_gloss(li, dist_c, margin_rough);
                let spec = hero_ggx(ng, v, lc, vec3<f32>(HEYE_SOURCE_F0), gloss);
                cornea_spec += min(li.color * ec * nl * spec, vec3<f32>(4.6));
            } else {
                cornea_spec += heye_cornea_local_one(li, lc, ec, ng, v, wet_lid);
            }
            if (do_tb) {
                tear_boost = tear_boost + heye_cornea_local_one(li, lc, ec, n_men, v, 1.0);
            }
        }
        if (edge) {
            // The m7 chart has its own UVs. Only the R coverage mask is
            // packed here, in the alpha channel under the iris colour.
            let pad = 0.5 / f32(textureDimensions(h_hd_body_albedo).x);
            let uv = vec2<f32>(0.5, 0.0) + clamp(in.uv * 0.5, vec2<f32>(pad), vec2<f32>(0.5 - pad));
            let coverage = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv, i32(hd_layer), duvx * 0.5, duvy * 0.5).a;
            if (!portrait_margin && hero_is_portrait(inst.rig_info.y)) {
                // The tear margin is narrower than a pixel at conversational
                // distance. Integrate the sun lobe over its normal footprint.
                // The sky reflection sees the same enclosure as the cornea.
                let cos_incidence = max(0.0, dot(ng, look.key_dir.xyz));
                let spread = pow(clamp(variance * 1.75, 0.0028, 0.028), 0.25);
                let highlight = hero_ggx(ng, v, look.key_dir.xyz, vec3<f32>(0.022), spread);
                let reflected = reflect(-v, ng);
                let skyward = smoothstep(-0.18, 0.68, reflected.y);
                let incident = max(look.hemi_sky.xyz, hero_sh(reflected) * lk_phys());
                let sky = (1.0 - sm_enc_c) * skyward * incident * (fresnel / HERO_PI);
                let gloss = look.key.xyz * vis_c * cos_incidence * highlight;
                cornea_spec = max(cornea_spec, sky) + min(gloss, look.key.xyz * 0.12);
            }
            // Match transmission to the same interface used for the
            // reflected light on the portrait margin and globe.
            let film = collection_fresnel(vec3f(HEYE_SOURCE_F0), nv).x;
            let alpha = select(fresnel, film, portrait_margin) * coverage;
            let fog = hero_fog_factor_iv(world, iv_c);
            let air = hero_apply_fog_iv(world, vec3<f32>(0.0), iv_c);
            return vec4<f32>(cornea_spec * (coverage * (1.0 - fog)) + air * alpha, alpha);
        }
        let col = hero_apply_fog_iv(world, cornea_spec + tear_boost * (tear_band * 0.52), iv_c);
        return vec4<f32>(col, fresnel);
    }

    // Live pupil dilation responding to scene exposure (EV100) + emotional arousal (+ adrenaline fear mydriasis)
    let ev100 = hero_scene_ev100();
    let night_w = 1.0 - smoothstep(1.5, 6.5, ev100);
    let light_dilate = 1.0 - smoothstep(2.5, 13.5, ev100);
    let vasc_eye = hero_vascular_tone(slot, inst);
    let arousal = select(
        clamp(inst.physiology.y, 0.0, 1.0),
        clamp(max(inst.physiology.y, clamp(-vasc_eye * 0.85, 0.0, 1.0)), 0.0, 1.0),
        HF_NPC_REALISM,
    );
    let dilation = clamp(mix(light_dilate, arousal, 0.55), 0.0, 1.0);

    let use_hd = (HF_HD_HEAD || HF_HUMAN_DNA) && (vflags & HERO_VF_HD_UV) != 0u
        && hd_layer < textureNumLayers(h_hd_albedo)
        && textureDimensions(h_hd_albedo).x > 1u;
    let use_atlas = !use_hd && (mat.flags & HERO_M_ATLAS) != 0u;
    let use_photo_eye = !is_hero_cast && (use_hd || use_atlas || is_human_dna);

    var base_albedo = vec3<f32>(0.78, 0.73, 0.69);
    var n_diff = ng;
    var iris_bowl_n = ng;
    var film_n = ng;
    var iris_n = ng;
    var is_iris_px = 0.0;
    var corner_ao = 1.0;
    var iris_shadow = 0.0;
    var lid_contact = vec2f(0.0);
    var lid_up = eye_up;

    if (direct_eye) {
        let globe = HEYE_SOURCE_CHART && chart == 156u;
        let centre = select(optical_xy, heye_source_optical(in.uv), globe);
        // Use derivatives taken before divergence. The iris colour and
        // normal tiles must use the same footprint as the new coordinates.
        let gx = select(optical_dx, duvx * HEYE_UV_TO_OPTICAL, globe);
        let gy = select(optical_dy, duvy * HEYE_UV_TO_OPTICAL, globe);
        var axis = f_world;
        var right = eye_right;
        if (globe && hero_is_portrait(inst.rig_info.y) && inst.rig_info.x < 64u) {
            // The posed globe already follows the eye bone. Use its axes
            // for refraction and iris relief, including vergence and roll.
            axis = heye_globe_axis(in.head_local_ao.yz);
            right = heye_globe_axis(optical_xy);
        }
        let paired = portrait_globe && inst.rig_info.z != 0xffffffffu && (inst.rig_info.z >> 16u) != 0u;
        let surface = heye_source_surface(in.uv, centre, v, ng, t_vec, b_vec,
            axis, right, mix(0.24, 0.40, dilation), i32(hd_layer),
            in.head_local_ao.x < 0.0, select(8u, iris_idx, paired), duvx, duvy, gx, gy);
        base_albedo = surface.pigment;
        if (hero_is_portrait(inst.rig_info.y)) {
            // The lid blocks overhead light. Keep the iris pigment independent
            // of the blink and let the animated shell supply the contact shadow.
            let iris = vec3<f32>(0.59, 0.61, 0.64);
            base_albedo *= mix(vec3<f32>(0.72, 0.81, 0.845), iris, surface.iris_weight);
            iris_shadow = upper_grad * surface.iris_weight * 0.33;
            // Paired heads have no m5 occluder. The posed opening is in
            // head_local_ao.x, with its sign reserved for the eye side.
            if (paired && mesh_lid && !is_cornea_shell && inst.rig_info.x < 64u) {
                let height = abs(in.head_local_ao.x) - 1.5;
                // The paired globe has no occluding shell. Its projected
                // lashes shelter the upper half of the opening. At the
                // corners the visible sky narrows towards both canthi.
                let upper = smoothstep(0.23, 0.94, height);
                let lower = 1.0 - smoothstep(-0.05, 0.31, height);
                lid_contact = vec2f(upper, lower);
                let corners = smoothstep(0.25, 0.51, length(centre - 0.5));
                let lids = max(upper, 0.65 * lower);
                corner_ao = (1.0 - 0.50 * corners) * (1.0 - 0.51 * lids);
                lid_up = cross(axis, right);
                // The contact model below covers the iris and sclera together.
                iris_shadow = 0.0;
            }
        }
        film_n = surface.film;
        iris_n = surface.iris;
        iris_bowl_n = surface.caustic;
        is_iris_px = surface.iris_weight;
        n_diff = normalize(mix(film_n, iris_n, is_iris_px));
    } else if (use_photo_eye) {
        // DIRECT 2K `512x512` photographic `h_iris_atlas` driven by exact linear 2D iris coords
        // `(ix, iy) in [-2..+2]` packed in `(normal_root.w, head_local_ao.w)` (`#172`)!
        // Passes linearly through exact `(0.0, 0.0)` -> razor-sharp circular velvet jet-black pupil!
        // NOTE: On Unified DNA (`is_human_dna`), `h_hd_albedo` holds the 4K face-skin texture (NOT an
        // eyeball map!), so NEVER sample `h_hd_albedo` onto sclera/iris — use clean anatomical sclera!
        var tex_rgb = vec3<f32>(0.60, 0.57, 0.54);
        var tex_avg = vec3<f32>(0.50, 0.50, 0.50);
        if (mapped_eye) {
            // attrs.x = 151 splits the sclera tile with mapped oral tissue.
            let scale = select(0.5, 0.25, chart == 151u);
            let pad = 0.5 / f32(textureDimensions(h_hd_body_albedo).x);
            let uv = clamp(in.uv * scale, vec2<f32>(pad), vec2<f32>(scale - pad));
            let sclera_sample = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv, i32(hd_layer), duvx * scale, duvy * scale);
            tex_rgb = sclera_sample.rgb;
        } else if (!is_human_dna) {
            tex_rgb = select(
                textureSampleGrad(h_atlas_albedo, h_samp_clamp, in.uv, max(mat.layer, 0), duvx, duvy).rgb,
                textureSampleGrad(h_hd_albedo, h_samp_clamp, in.uv, i32(hd_layer), duvx, duvy).rgb,
                use_hd,
            );
            tex_avg = select(
                textureSampleLevel(h_atlas_albedo, h_samp_clamp, in.uv, max(mat.layer, 0), 4.0).rgb,
                textureSampleLevel(h_hd_albedo, h_samp_clamp, in.uv, i32(hd_layer), 4.2).rgb,
                use_hd,
            );
        }

        let p_lin = (vec2<f32>(in.normal_root.w, in.head_local_ao.w) * 2.0 - 1.0) * 2.0;
        let r_raw_p = length(p_lin);
        // On Unified DNA, inner eyeball (`prim 3`) carries both sclera AND recessed iris+pupil inside
        // outer transparent Fresnel `dna_cornea` (`prim 4`), so always evaluate iris on DNA inner eyeballs!
        is_iris_px = select(1.0 - smoothstep(0.94, 1.04, r_raw_p), 0.0, role == HERO_ROLE_SCLERA && !is_human_dna);

        // Smooth world-space radial vector pointing outward from pupil along eyeball tangent plane
        let rad_raw = ng - f_world * dot(ng, f_world);
        let rad_len = length(rad_raw);
        let rad_w = select(eye_right, rad_raw / max(rad_len, 1e-5), rad_len > 1e-4);
        let rad_valid = smoothstep(0.04, 0.18, r_raw_p);
        let azim_w = cross(f_world, rad_w);

        // Gentle Snell anterior-chamber iris view parallax (IOR 1.376)
        let refr_v = refract(-v, ng, HEYE_INV_IOR);
        let v_shift = vec2<f32>(dot(refr_v, eye_right), dot(refr_v, eye_up)) * (0.085 * max(1.0 - r_raw_p * r_raw_p, 0.0) * is_iris_px);
        let p_refr_p = p_lin + v_shift;
        let r_norm = length(p_refr_p);
        let ang = atan2(p_refr_p.y, p_refr_p.x);
        let dir2 = select(vec2<f32>(1.0, 0.0), p_refr_p / max(r_norm, 1e-5), r_norm > 1e-5);

        // Dynamic live pupil dilation (`0.24` bright daylight .. `0.40` dark night / aroused so
        // night portraits still display a rich legible brown/hazel iris ring around the velvet black pupil!)
        let pupil_r = mix(0.24, 0.40, dilation);
        let radial_t = clamp((r_norm - pupil_r) / max(1.0 - pupil_r, 0.14), 0.0, 1.0);
        let warped_r = mix(0.16, 0.465, radial_t);
        let atlas_local = vec2<f32>(0.5) + dir2 * warped_r;
        // Direct crisp 512x512 photographic radial trabeculae, collarette lace, Fuchs' crypts & limbus!
        var atlas_col: vec3<f32>;
        var iris_slope = vec2<f32>(0.0);
        if (mapped_eye) {
            // Remap the moving pupil and limbus to the source iris annulus.
            let uv = vec2<f32>(0.75, 0.25) + dir2 * vec2<f32>(0.5, -0.5) * mix(0.125, 0.42, radial_t);
            atlas_col = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv, i32(hd_layer), iris_dx, iris_dy).rgb;
            iris_slope = textureSampleGrad(h_hd_body_normal, h_samp_clamp, uv, i32(hd_layer), iris_dx, iris_dy).xy * 2.0 - 1.0;
        } else {
            atlas_col = heye_sample_iris(atlas_local, iris_idx, duvx * 1.25, duvy * 1.25);
        }

        let fib = select(vec3<f32>(0.5, 0.0, 0.0), heye_iris_fibers(ang, radial_t), detail_fade > 0.005);
        let mel_eye = hero_skin_melanin(inst.rig_info.w, vec3<f32>(0.4));
        let avg_lum = max(lk_luma(tex_avg), 0.06);
        let hue_tint = clamp(tex_avg / avg_lum, vec3<f32>(0.80), vec3<f32>(1.25));
        // Physically calibrated natural human iris reflectance in daylight (`0.46..0.28`), smoothly lifted
        // at night (`* 1.72`) so night eyes show living warm hazel/brown depth instead of black marbles!
        let iris_refl = mix(0.46, 0.28, smoothstep(0.45, 0.90, mel_eye)) * mix(1.0, 1.72, night_w);
        var iris_rich = select(mix(atlas_col, atlas_col * hue_tint, 0.22), atlas_col, is_human_dna) * iris_refl;
        if (mapped_eye) {
            iris_rich = atlas_col;
        } else if (detail_fade > 0.005) {
            iris_rich = iris_rich * mix(1.0, mix(0.90, 1.12, fib.x), detail_fade * 0.35 * rad_valid);
            // Subtle warm golden-amber collarette depth
            iris_rich = iris_rich + iris_rich * vec3<f32>(0.16, 0.10, 0.03) * (fib.y * 0.24 * detail_fade);
        }
        let limbus = smoothstep(select(0.78, 0.80, HF_NPC_REALISM), 0.98, r_norm);
        iris_rich = mix(iris_rich, iris_rich * vec3<f32>(0.18, 0.20, 0.26), limbus * select(0.85, 0.90, HF_NPC_REALISM));
        // Razor-sharp, perfectly circular velvet optical-cavity jet-black pupil!
        let pupil_edge = smoothstep(pupil_r * 0.90, pupil_r * 1.06, r_norm);
        iris_rich = mix(vec3<f32>(0.003, 0.003, 0.003), iris_rich, pupil_edge);

        // Warm natural living sclera (eliminates stark chalky white "wide-eyed" stare in daylight & night!)
        let corner_m = select(smoothstep(1.05, 1.85, r_raw_p), smoothstep(0.92, 1.55, r_raw_p), is_human_dna);
        var vessels = 0.0;
        if (detail_fade > 0.005) {
            let v_wave = sin(ang * 38.0 + sin(min(r_norm, 1.8) * 18.0) * 1.8) * cos(min(r_norm, 1.8) * 32.0 - ang * 14.0);
            vessels = smoothstep(0.66, 0.93, v_wave) * corner_m * detail_fade * rad_valid * 0.34;
        }
        let anger_red = select(
            smoothstep(0.55, 1.0, inst.physiology.x),
            smoothstep(0.40, 0.95, vasc_eye),
            HF_NPC_REALISM,
        );
        let night_damp = mix(0.66, 1.0, smoothstep(1.5, 6.5, ev100));
        let sclera_base = max(tex_rgb, vec3<f32>(0.52, 0.49, 0.46));
        let mel_sclera = select(1.0, mix(1.0, 0.70, smoothstep(0.30, 0.85, mel_eye)), is_human_dna);
        var sclera_col = sclera_base * vec3<f32>(0.84, 0.78, 0.74) * (night_damp * mel_sclera);
        sclera_col = mix(sclera_col, sclera_col * vec3<f32>(1.08, 0.76, 0.72), clamp(corner_m * 0.64 + vessels + anger_red * corner_m * 0.35, 0.0, 0.86));
        corner_ao = mix(1.0, select(0.62, 0.24, is_human_dna), corner_m * (1.0 - is_iris_px));

        base_albedo = mix(select(sclera_col, tex_rgb, mapped_eye), iris_rich, is_iris_px);

        // Concave inward-tilted iris bowl normal (faces OPPOSITE radial outward direction!)
        let bowl_tilt = 0.50 * smoothstep(0.08, 0.82, radial_t) * rad_valid * is_iris_px;
        iris_bowl_n = normalize(f_world * 0.86 - rad_w * bowl_tilt);
        var n_fib = normalize(iris_bowl_n + azim_w * (fib.z * 0.22 * detail_fade * rad_valid * is_iris_px));
        if (mapped_eye) {
            // Stromal relief affects transmitted light only. The cornea stays smooth.
            let axis_up = cross(f_world, eye_right);
            let nz = sqrt(max(0.01, 1.0 - dot(iris_slope, iris_slope)));
            n_fib = normalize(iris_bowl_n * nz + eye_right * iris_slope.x + axis_up * iris_slope.y);
        }
        n_diff = normalize(mix(ng, n_fib, is_iris_px));
    } else {
        // Dedicated Hero Cast eyeball with centered `[0..1]^2` UV:
        // Snell-refracted parallax concave iris from `h_iris_atlas` + dark limbus + sclera vessels.
        let p_uv = in.uv - vec2<f32>(0.5);
        let r_raw = length(p_uv);
        let pupil_r = mix(0.14, 0.37, dilation);

        let v_ts = vec3<f32>(dot(v, t_vec), dot(v, b_vec), max(dot(v, ng), 0.08));
        let refr_ts = refract(-normalize(v_ts), vec3<f32>(0.0, 0.0, 1.0), HEYE_INV_IOR);
        let iris_mask_soft = 1.0 - smoothstep(HEYE_IRIS_RADIUS * 0.88, HEYE_IRIS_RADIUS * 1.04, r_raw);
        let bowl_depth = HEYE_IRIS_DEPTH * max(1.0 - (r_raw / HEYE_IRIS_RADIUS) * (r_raw / HEYE_IRIS_RADIUS), 0.0);
        let parallax_off = (refr_ts.xy / max(-refr_ts.z, 0.30)) * bowl_depth * iris_mask_soft;
        let p_refr = p_uv + parallax_off;
        let r_iris = length(p_refr) / HEYE_IRIS_RADIUS;

        var iris_albedo = vec3<f32>(0.012, 0.010, 0.009);
        var n_iris = ng;
        if (r_iris < 1.06) {
            let radial_t = clamp((r_iris - pupil_r) / max(1.0 - pupil_r, 0.1), 0.0, 1.0);
            let dir2 = select(vec2<f32>(1.0, 0.0), p_refr / max(length(p_refr), 1e-5), length(p_refr) > 1e-5);
            let warped_r = mix(0.24, 0.96, radial_t) * 0.46;
            let iris_uv = vec2<f32>(0.5) + dir2 * warped_r;
            let atlas_col = heye_sample_iris(iris_uv, iris_idx, duvx, duvy);
            var col_i = atlas_col;
            var fib_z = 0.0;
            if (detail_fade > 0.005) {
                let fib = heye_iris_fibers(atan2(p_refr.y, p_refr.x), radial_t);
                col_i = atlas_col * mix(0.76, 1.24, fib.x);
                col_i = col_i + col_i * vec3<f32>(0.20, 0.13, 0.04) * fib.y * 0.36;
                fib_z = fib.z;
            }
            let limbus = smoothstep(0.78, 0.98, r_iris);
            col_i = mix(col_i, col_i * vec3<f32>(0.18, 0.21, 0.26), limbus * 0.86);
            let pupil_edge = smoothstep(pupil_r * 0.88, pupil_r * 1.12, r_iris);
            iris_albedo = mix(vec3<f32>(0.007, 0.006, 0.006), col_i, pupil_edge);

            let inward = -dir2 * (0.48 * smoothstep(0.1, 0.85, radial_t));
            let fib_tilt = vec2<f32>(-dir2.y, dir2.x) * (fib_z * 0.24 * detail_fade);
            n_iris = normalize(t_vec * (inward.x + fib_tilt.x) + b_vec * (inward.y + fib_tilt.y) + ng * 0.88);
            iris_bowl_n = normalize(t_vec * (inward.x * 1.25) + b_vec * (inward.y * 1.25) + ng * 0.80);
        }

        let corner_t = smoothstep(0.48, 0.95, r_raw * 2.0);
        var vessels = 0.0;
        if (detail_fade > 0.005) {
            let vessel_n = sin(p_uv.x * 95.0 + sin(p_uv.y * 42.0) * 2.2) * cos(p_uv.y * 80.0 - p_uv.x * 35.0);
            vessels = smoothstep(0.68, 0.95, vessel_n) * corner_t * 0.34 * detail_fade;
        }
        var sclera_col = mix(vec3<f32>(0.76, 0.71, 0.67), vec3<f32>(0.74, 0.46, 0.40), corner_t * 0.48 + vessels);
        let anger_red = select(
            smoothstep(0.55, 1.0, inst.physiology.x),
            smoothstep(0.40, 0.95, vasc_eye),
            HF_NPC_REALISM,
        );
        sclera_col = mix(sclera_col, sclera_col * vec3<f32>(1.04, 0.86, 0.82), anger_red * corner_t * 0.48);

        is_iris_px = select(1.0 - smoothstep(0.92, 1.05, r_iris), 0.0, role == HERO_ROLE_SCLERA);
        corner_ao = mix(1.0, 0.58, corner_t * (1.0 - is_iris_px));
        base_albedo = mix(sclera_col, iris_albedo, is_iris_px);
        n_diff = normalize(mix(ng, n_iris, is_iris_px));
    }

    // 3. Unified Diffuse + Iris Caustics + Wet Cornea Dual-Reflection + Conditional Tear Meniscus
    //    (evaluates `iv`, `vis_key`, `sm_enc`, and clustered local-light loop ONCE instead of 3x!).
    let iv = hero_eval_iv(world);
    let sm_enc_e = hero_sm_enclosure_iv(world, iv);
    let l_key = look.key_dir.xyz;
    // Marker 156 uses the separate opaque globe and lid meshes. Its
    // shadow receiver stays the same when only the optical UVs change.
    let globe_receiver = mesh_lid && !is_cornea_shell
        && (role == HERO_ROLE_SCLERA || role == HERO_ROLE_CORNEA_IRIS);
    let inset = hero_inset_receiver(world, ng, slot, globe_receiver);
    let vis_key = hero_key_vis_iv(world, ng, dist, iv, inset);
    let e_key = look.key.xyz * vis_key;

    let has_hero_cast_shell = !direct_eye && ((is_hero_cast && HF_HERO_CAST) || is_human_dna);
    let shell_sclera_w = select(0.45, 0.12, is_human_dna);
    let cornea_weight = select(1.0, select(0.18, shell_sclera_w, is_iris_px < 0.5), has_hero_cast_shell);
    let tear_y = smoothstep(-0.16, -0.38, ey_up) * (1.0 - smoothstep(-0.48, -0.74, ey_up));
    let do_tear = !direct_eye && (!is_human_dna || HF_NPC_REALISM) && tear_y > 0.01 && dist < 5.0;
    let n_meniscus = normalize(ng + eye_up * 0.46);

    let iris_ind_scale = select(mix(0.78, 1.24, night_w), 1.0, direct_eye);
    let ind_irr = hero_indirect_irradiance_iv(world, n_diff, dist, iv) * mix(1.0, iris_ind_scale, is_iris_px);
    let wet_base = select(HEYE_CORNEA_ROUGH, HEYE_SOURCE_ROUGH, direct_eye);
    let filtered = pow(min(variance, 0.0016) + pow(wet_base, 4.0), 0.25);
    let wet_rough = select(HEYE_CORNEA_ROUGH, filtered, mapped_eye);
    var diffuse: vec3<f32>;
    var cornea_spec: vec3<f32>;
    if (direct_eye) {
        let direct = heye_source_light(film_n, iris_n, iris_bowl_n, is_iris_px, v, l_key, wet_rough);
        let lid_visibility = 1.0 - iris_shadow * saturate(l_key.y);
        let key_contact = heye_lid_visibility(lid_contact, dot(lid_up, l_key));
        diffuse = e_key * (direct.x * lid_visibility * key_contact) * (base_albedo / HERO_PI);
        let environment = heye_source_environment(world, film_n, v, wet_rough, sm_enc_e, iv,
            hero_is_portrait(inst.rig_info.y), ind_irr) * (1.0 - dot(lid_contact, vec2f(0.65, 0.22)));
        cornea_spec = (e_key * direct.y + environment) * cornea_lid;
        if (hero_is_portrait(inst.rig_info.y)) {
            // Resolve the finite highlight at glancing incidence. Integrate
            // the wet interface over the pixel instead of a point sample.
            let spread = max(0.145, wet_rough);
            let lobe = heye_source_light(film_n, iris_n, iris_bowl_n, is_iris_px, v, l_key, spread);
            if (portrait_globe) {
                // Use the same reflected radiance as the wet margin. The sky
                // and local probe already account for the visible hemisphere.
                cornea_spec = (e_key * (mix(direct.y, lobe.y, 0.64) * key_contact) + environment) * cornea_lid;
            } else {
                let r = reflect(-v, film_n);
                let sky = smoothstep(-0.04, 0.09, r.y);
                let exposed = sky * (1.0 - sm_enc_e) * (1.0 - hero_probe_sample(r, wet_rough).w);
                let dome = max(hero_sh(r) * (lk_phys() / HERO_PI), look.hemi_sky.xyz / HERO_PI);
                let film_f = collection_fresnel(vec3<f32>(HEYE_SOURCE_F0), dot(film_n, v));
                // Resolve the brighter portion of the sky around the key
                // azimuth. Only add incident light in an open, lit hemisphere.
                let horizon = normalize(vec3<f32>(l_key.x, 0.29, l_key.z));
                let azimuth = pow(max(0.0, dot(r, horizon)), 92.0);
                let day = smoothstep(0.0, 0.46, l_key.y);
                let sky_light = dome * (1.0 + azimuth * 19.0 * day);
                let reflected = max(environment, hero_env_occluded(sky_light, ind_irr) * film_f * exposed);
                cornea_spec = (e_key * mix(direct.y, lobe.y, 0.64) + reflected) * cornea_lid;
            }
        }
    } else {
        let nl_sclera = clamp((dot(ng, l_key) + 0.24) / 1.24, 0.0, 1.0);
        let nl_iris = heye_iris_caustic(mapped_eye, ng, iris_bowl_n, n_diff, l_key);
        let key_diff_factor = mix(nl_sclera, nl_iris, is_iris_px);
        let sclera_sss = (1.0 - is_iris_px) * smoothstep(-0.35, 0.25, dot(ng, l_key)) * (1.0 - smoothstep(0.0, 0.55, dot(ng, l_key))) * vec3<f32>(0.26, 0.065, 0.032);
        diffuse = e_key * (vec3<f32>(key_diff_factor) + sclera_sss) * (base_albedo / HERO_PI);
        cornea_spec = heye_cornea_sun_env(world, ng, v, cornea_lid, wet_rough, vis_key, sm_enc_e, iv, mapped_eye);
    }
    var tear_spec = vec3<f32>(0.0);
    if (do_tear) {
        tear_spec = heye_cornea_sun_env(world, n_meniscus, v, 1.0, 0.010, vis_key, sm_enc_e, iv, mapped_eye);
    }

    // Single clustered local light loop for sclera/iris diffuse + cornea catchlight + tear meniscus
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
        let rad_raw = li.color * e * select(1.0, select(0.26, 1.0, HF_CROWD_LAMPS), sm_enc_e > 0.05 && li.kind >= 4u && li.cos_outer < 0.0);
        let rl = lk_luma(rad_raw);
        let rad = select(rad_raw, rad_raw * (6.0 / max(rl, 1e-4)), rl > 6.0);
        if (direct_eye) {
            // Integrate the projected emitter as well as the corneal
            // normal distribution when a lamp is close to the face.
            let angle = clamp(li.size / dist_l, 0.0, 0.22);
            let footprint = sqrt(wet_rough * wet_rough + 0.48 * angle);
            var gloss = select(wet_rough, max(0.15, footprint), hero_is_portrait(inst.rig_info.y));
            if (HEYE_SOURCE_CHART && chart == 156u && hero_is_portrait(inst.rig_info.y)) {
                gloss = heye_portrait_gloss(li, dist_l, wet_rough);
            }
            let local = heye_source_light(film_n, iris_n, iris_bowl_n, is_iris_px, v, l, gloss);
            let lid_visibility = 1.0 - iris_shadow * saturate(l.y);
            let contact = heye_lid_visibility(lid_contact, dot(lid_up, l));
            diffuse += rad * (local.x * lid_visibility * contact) * (base_albedo / HERO_PI);
            cornea_spec += rad * local.y * (cornea_lid * contact);
        } else {
            let iris_local = heye_iris_caustic(mapped_eye, ng, iris_bowl_n, n_diff, l) + max(dot(ng, l), 0.0) * (0.24 * night_w);
            let nl_l = mix(clamp((dot(ng, l) + 0.20) / 1.20, 0.0, 1.0), iris_local, is_iris_px);
            diffuse = diffuse + rad * nl_l * (base_albedo / HERO_PI);
            cornea_spec = cornea_spec + heye_cornea_local_one(li, l, e, ng, v, cornea_lid);
        }
        if (do_tear) {
            tear_spec = tear_spec + heye_cornea_local_one(li, l, e, n_meniscus, v, 1.0);
        }
    }

    // Indirect environment irradiance + baked eye-socket cavity + upper-lid & corner orbital shadow!
    let sock_raw = select(in.head_local_ao.w, in.world_thick.w, use_photo_eye);
    let socket_ao = mix(0.72, 1.0, clamp(select(1.0, sock_raw, sock_raw > 0.01), 0.25, 1.0));
    let eff_lid_ao = mix(lid_ao, max(lid_ao, mix(0.14, 0.28, night_w)), is_iris_px);
    if (mapped_eye) {
        // attrs.x is the chart layout, not cavity AO. Diffuse sky
        // visibility spans the lid hemisphere instead of a direct ray.
        // Marker 156 pairs with the m5 occluder. Apply its shadow once.
        let lid_ind = select(1.0 - 0.5 * upper_grad - 0.22 * lower_rim, 1.0, mesh_lid);
        let lid_key = select(eff_lid_ao, 1.0, mesh_lid);
        let f0 = select(HEYE_CORNEA_F0, HEYE_SOURCE_F0, direct_eye);
        let transmission = vec3<f32>(1.0) - collection_fresnel(vec3<f32>(f0), dot(film_n, v));
        // Direct source lights already evaluated Fresnel at VoH.
        let key_transmission = select(transmission, vec3<f32>(1.0), direct_eye);
        var orbital = ind_irr;
        if (hero_is_portrait(inst.rig_info.y)) {
            // The shell already supplies lid occlusion. Integrate the
            // warm return from the surrounding skin only over the part
            // of the globe shaded from direct sunlight.
            if (!portrait_globe) {
                let shaded = 1.0 - vis_key * max(0.0, dot(ng, l_key));
                orbital *= 1.0 + vec3<f32>(0.96, 0.83, 0.77) * shaded * max(l_key.y, 0.0) * (1.0 - sm_enc_e);
            }
            // Cosine-weighted mean elevation over the visible hemisphere.
            orbital *= 1.0 - iris_shadow * (2.0 / 3.0) - dot(lid_contact, vec2f(0.65, 0.32));
        }
        diffuse = (diffuse * lid_key * key_transmission
                 + orbital * (base_albedo / HERO_PI) * lid_ind * transmission) * corner_ao;
    } else {
        diffuse = (diffuse + ind_irr * (base_albedo / HERO_PI)) * (eff_lid_ao * socket_ao * corner_ao);
    }
    let tear_scale = select(0.88, select(0.56, 0.94, !is_human_dna) * mix(1.0, 1.24, smoothstep(0.40, 0.95, max(inst.physiology.x, arousal))), HF_NPC_REALISM);
    let tear_glint = select(vec3<f32>(0.0), tear_spec * (tear_y * tear_scale), do_tear);
    let lit_raw = diffuse + cornea_spec * cornea_weight + tear_glint;
    let lit = min(select(vec3<f32>(0.0), max(lit_raw, vec3<f32>(0.0)), all(lit_raw == lit_raw)), vec3<f32>(18.0));
    let final_rgb = hero_apply_fog_iv(world, lit, iv);
    return vec4<f32>(final_rgb, 1.0);
}

@fragment
fn hero_eye_fs(in: HeroVertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return hero_eye_eval(in, is_front);
}
