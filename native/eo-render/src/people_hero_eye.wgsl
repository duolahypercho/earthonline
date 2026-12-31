// Verified MetaHuman optical materials. The authored globe uses the
// measured body page with m5 occlusion and m7 wet margin. A reduced
// globe may only read a verified authored lower-resolution eye chart.
// Its UV and material layer are selected during collection assembly.
// The shared skin and crowd passes use the same atlas coordinates.

const HEYE_CORNEA_F0: f32 = 0.0251;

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
    local_irr: vec3<f32>,
) -> vec3<f32> {
    let f0 = vec3f(HEYE_CORNEA_F0);
    let nl = max(dot(n_c, look.key_dir.xyz), 0.0);
    let sun = hero_ggx(n_c, v, look.key_dir.xyz, f0, rough_core);
    let key = min(look.key.xyz * (vis_key * nl) * sun, vec3f(4.6));
    let r = reflect(-v, n_c);
    let room = select(hero_env_radiance_at_iv(world, r, rough_core, iv),
                      hero_surface_env_iv(world, r, rough_core, iv, true), measured_eye);
    let probe = hero_probe_sample(r, rough_core);
    let incident = hero_env_occluded(mix(room, probe.rgb, probe.w * (1.0 - sm_enc)), local_irr);
    let nv = saturate(dot(n_c, v));
    let fresnel = HEYE_CORNEA_F0 + (1.0 - HEYE_CORNEA_F0) * pow(1.0 - nv, 5.0);
    return (key + incident * fresnel) * lid_shadow;
}

// Single clustered local light catchlight for the measured wet margin.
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
    let seal = (1.0 - smoothstep(0.03, 0.33, h)) * 0.40 + smoothstep(0.80, 1.0, h) * 0.18;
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

// Match the 2% normal-incidence film reflectance of the authored preset.
// The corresponding air-to-film refractive index also fixes the grazing
// response. Evaluate both polarizations instead of fitting the edge.
fn heye_film_fresnel(cosine: f32) -> f32 {
    let c = saturate(cosine);
    let root = sqrt(HEYE_SOURCE_F0);
    let eta = (1.0 + root) / (1.0 - root);
    let t = sqrt((eta * eta - 1.0) + c * c);
    let s = (c - t) / (c + t);
    let p = (eta * eta * c - t) / (eta * eta * c + t);
    return 0.5 * (s * s + p * p);
}

// Finite disk over the GGX slope distribution. In the tangent plane the
// reflected cone has a half-width of twice the GGX slope parameter. At
// near-normal incidence its density integrates to one. The radial integral
// over a uniform off-centre disk has a closed form. The two branches avoid
// cancellation for distant directions and small emitters.
fn heye_disk_density(separation2: f32, width2: f32, radius2: f32) -> f32 {
    let x = radius2 - separation2 - width2;
    let root = sqrt(x * x + 4.0 * radius2 * width2);
    if (x > 0.0) {
        return (1.0 + x / root) / (2.0 * radius2);
    }
    return 2.0 * width2 / (root * (root - x));
}

// Local approximation around the specular direction. Retain the native
// Smith visibility, Fresnel and multiscatter correction. At zero emitter
// radius this reduces to hero_ggx times NoL. Radiance remains proportional
// to the light's integrated irradiance, including its existing shadows.
fn heye_disk_film(n: vec3f, v: vec3f, l: vec3f, rough: f32, radius: f32) -> f32 {
    let nl = dot(n, l);
    let nv = dot(n, v);
    if (nl <= 0.0 || nv <= 0.0) { return 0.0; }
    let h = normalize(l + v);
    let slope = rough * rough;
    let slope2 = slope * slope;
    let tangent = cross(n, h);
    let separation2 = 4.0 * dot(tangent, tangent) * (1.0 - slope2);
    let width2 = 4.0 * slope2;
    let density = heye_disk_density(separation2, width2, radius * radius);
    let gv = nl * sqrt(slope2 + (1.0 - slope2) * nv * nv);
    let gl = nv * sqrt(slope2 + (1.0 - slope2) * nl * nl);
    let visibility = 0.5 / max(gv + gl, 1e-5);
    let f0 = vec3f(HEYE_SOURCE_F0);
    let f = heye_film_fresnel(dot(v, h));
    return f * lk_ms_comp(f0, nv, rough).x * (4.0 / HERO_PI) * density * visibility * nl;
}

// Same lens sizes as the shared street lighting. A street record's size
// holds mounting height. Only area emitters use it as a surface area.
fn heye_lamp_radius(li: HeroSkyLight, dist: f32) -> f32 {
    let lens = select(0.30, 0.09, li.kind == 1u);
    let radius = select(lens, 0.5 * sqrt(max(li.size, 0.0)), li.kind >= 4u);
    return min(radius / dist, 1.0);
}

const HEYE_SUN_RADIUS: f32 = 0.004653; // 0.2666 degrees, as in agents_car_paint.wgsl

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
                     v: vec3<f32>, l: vec3<f32>, rough: f32, radius: f32) -> vec2<f32> {
    let nl = saturate(dot(n, l));
    let focused = collection_iris(iris, bowl, l);
    let incidence = mix(nl, select(focused, min(focused, 1.0), radius >= 0.0), weight);
    let f0 = vec3<f32>(HEYE_SOURCE_F0);
    let vh = sqrt(saturate(0.5 + 0.5 * dot(v, l)));
    let reflection = select(collection_fresnel(f0, vh).r, heye_film_fresnel(vh), radius >= 0.0);
    let transmitted = incidence * (1.0 - reflection);
    var reflected = 0.0;
    if (radius >= 0.0) {
        reflected = heye_disk_film(n, v, l, rough, radius);
    } else if (nl > 0.0 && vh > 0.0) {
        reflected = nl * collection_skin(n, v, l, f0, rough, rough, 0.0).r;
    }
    return vec2<f32>(transmitted, reflected);
}

// A valid scene probe replaces the environment where it sees geometry.
// Do not reconstruct sky over a dark reflection, or layer another wet
// highlight over the measured interface. Interior volumes take priority.
fn heye_source_environment(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>,
                           rough: f32, enclosure: f32, iv: IvEval,
                           local_irr: vec3<f32>) -> vec3<f32> {
    let r = reflect(-v, n);
    let environment = hero_surface_env_iv(world, r, rough, iv, true);
    let probe = hero_probe_sample(r, rough);
    // Uncovered probe texels see the exterior. Bound the combined
    // reflection by the same incident light as the adjacent skin.
    let incident = hero_env_occluded(mix(environment, probe.rgb, probe.w * (1.0 - enclosure)), local_irr);
    return incident * collection_fresnel(vec3<f32>(HEYE_SOURCE_F0), dot(n, v));
}

struct HeroEyeSurface {
    pigment: vec3<f32>,
    film: vec3<f32>,
    iris: vec3<f32>,
    caustic: vec3<f32>,
    iris_weight: f32,
    sclera: vec3f,
};

// Project the measured angular field onto the open part of the orbit.
// A dark probe direction must stay dark. The directional sample and its
// convolution are captured from the same cube. Their ratio distributes
// the received irradiance without assigning a source position.
fn heye_orbit_film(world: vec3f, n: vec3f, v: vec3f, axis: vec3f,
                   rough: f32, enclosure: f32, iv: IvEval, local_irr: vec3f) -> vec3f {
    let energy = lk_luma(local_irr);
    if (energy <= 0.0) { return vec3f(0.0); }
    let r = reflect(-v, n);
    let room = hero_surface_env_iv(world, r, rough, iv, true);
    let room_light = hero_env_occluded(room, local_irr);
    let probe = hero_probe_sample(r, rough);
    var incident = room_light;
    if (probe.w > 0.0 && enclosure < 1.0) {
        let travel = length(h_probe_sh[0].xyz - hframe.cam_pos.xyz);
        let weight = probe.w * (1.0 - enclosure) * (1.0 - smoothstep(0.5, 3.0, travel));
        let integral = lk_luma(hero_probe_sh(axis));
        let ratio = energy / max(integral, 1e-6);
        let trust = 1.0 - smoothstep(2.0, 4.0, ratio);
        let bounded = hero_env_occluded(probe.rgb, local_irr);
        let measured = mix(bounded, probe.rgb * min(ratio, 4.0), trust);

        // The integrated sky term on a hemisphere facing forward
        // covers pi/2 projected steradians. The exposed upper band
        // spans the horizon to the brow (sin elevation = 0.50).
        // Keep lower and side returns from the rest of the scene.
        let h = 0.5;
        let upper = smoothstep(-0.04, 0.04, r.y) * (1.0 - smoothstep(h - 0.08, h + 0.08, r.y));
        let projected = asin(h) + h * sqrt(1.0 - h * h);
        let sky = lk_luma(look.hemi_sky.xyz) * (0.5 + 0.5 * axis.y);
        let fraction = saturate(sky / energy);
        let sky_visibility = upper * (0.5 * HERO_PI / projected);
        let facing = smoothstep(-0.10, 0.30, dot(axis, r));
        let transfer = mix(1.0, sky_visibility, fraction * facing);
        incident = mix(room_light, measured * transfer, weight);
    }
    return incident * heye_film_fresnel(dot(n, v));
}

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

// A smooth radial fit to the last three polygon rings of the source
// cornea. Across r=.80..1.16 the geometry falls 1.5 mm in 2.2 mm,
// while the vertex normals flatten to a mean tangent component of
// 0.58 at r=.98. The small correction restores the measured curvature.
// Keep the apex, azimuth, normal detail and the rigid eye rotation.
fn heye_profile_normal(ng: vec3f, p: vec2f, right: vec3f, up: vec3f) -> vec3f {
    let r = length(p);
    let radial = (right * p.x + up * p.y) / max(r, 1e-5);
    let ring = smoothstep(0.72, 0.98, r) * (1.0 - smoothstep(1.04, 1.50, r));
    return normalize(ng + radial * (0.055 * ring));
}

fn heye_source_surface(uv: vec2<f32>, optical_xy: vec2<f32>, v: vec3<f32>,
                       ng: vec3<f32>, t: vec3<f32>, b: vec3<f32>, axis: vec3<f32>,
                       right: vec3<f32>, pupil: f32, layer: i32, right_eye: bool, portrait: bool,
                       ux: vec2<f32>, uy: vec2<f32>, ox: vec2<f32>, oy: vec2<f32>) -> HeroEyeSurface {
    let p = (optical_xy - 0.5) * 4.0;
    let radius = length(p) * HEYE_SOURCE_SIZE;
    var masks = heye_source_masks(radius);
    if (portrait) {
        // Broaden the pigment transition by the pixel footprint, leaving
        // pupil geometry and the source's light/caustic mask independent.
        let pixel = 4.0 * HEYE_SOURCE_SIZE * max(length(ox), length(oy));
        let width = max(0.0275, 0.5 * pixel);
        masks.x = 1.0 - smoothstep(HEYE_SOURCE_SIZE - width, HEYE_SOURCE_SIZE + width, radius);
    }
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
    let up = cross(axis, right);
    let measured = normalize(mix(ng, film_mapped, mix(1.0, 0.1, masks.x)));
    let film = select(measured, heye_profile_normal(measured, p, right, up), portrait);
    let depth_uv = clamp(uv * 0.25, vec2<f32>(pad), vec2<f32>(0.25 - pad));
    let plane = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, depth_uv, layer, ux * 0.25, uy * 0.25).a;
    let edge_uv = (vec2<f32>(0.5) + vec2<f32>(HEYE_SOURCE_SIZE, 0.0)) * 0.25;
    let edge = textureSampleLevel(h_hd_body_albedo, h_samp_clamp, edge_uv, layer, 0.0).a;
    let travel = heye_source_travel(v, measured, axis, plane, edge, masks.x);
    let refracted = p + vec2<f32>(dot(travel, right), dot(travel, up));
    let distance = length(refracted);
    let direction = refracted / max(distance, 1e-6);

    // Keep the authored 0.95 at daylight and scale by the live iris
    // annulus as the pupil dilates. The outer rim stays fixed.
    let scale = 0.95 * (1.0 - 0.24) / (1.0 - pupil);
    let r = heye_source_pupil_radius(distance, scale);
    let iris_uv = vec2<f32>(0.75, 0.25) + iris_rot * (direction * flip) * min(0.5 * r, 0.25 - pad);
    // The radial warp is affine along a ray. Across a ray the
    // magnification is radius / distance. Use its Jacobian for the
    // two pigment/relief lookups so pupil dilation filters the annulus
    // without blurring its outer rim.
    let radial = select(0.0, scale, distance > 1.0 - 1.0 / scale && distance < 1.0);
    let azimuthal = (2.0 * r) / max(distance, 1e-5);
    let change = (radial - azimuthal) * direction;
    let dxi = select(ox * scale, ox * azimuthal + change * dot(direction, ox), portrait);
    let dyi = select(oy * scale, oy * azimuthal + change * dot(direction, oy), portrait);
    let ix = iris_rot * (dxi * flip);
    let iy = iris_rot * (dyi * flip);
    // The body layer carries the source pigment for this eye. A paired
    // resident must have that same chart certified at collection assembly.
    let pigment = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, iris_uv, layer, ix, iy).rgb;
    let sampled = textureSampleGrad(h_hd_body_normal, h_samp_clamp, iris_uv, layer, ix, iy).xy * 2.0 - 1.0;
    let xy = (transpose(iris_rot) * (sampled * flip)) * flip;
    // The source tile already darkens toward the rim. Keep the native
    // falloff and ease the extra dark ring only at the outer boundary.
    let ring_min = select(0.58125, 0.80, portrait);
    let ring = mix(1.0, ring_min, smoothstep(0.335, 0.435, r));
    let feather = 0.45 * (1.0 - smoothstep(0.085, 0.285, r));
    let footprint = (abs(dot(direction, ox)) + abs(dot(direction, oy))) * radial;
    let width = select(0.010, max(0.010, footprint), portrait);
    let opening = max(1.0 - smoothstep(0.125 - width, 0.125 + width, r), feather);
    let iris_colour = pigment * (ring * (1.0 - opening));
    let iris_normal = normalize(axis * sqrt(max(0.01, 1.0 - dot(xy, xy))) + right * xy.x + up * xy.y);
    let depth = pow(0.15 * distance, 0.35);
    let caustic = normalize(mix(axis, -measured, masks.y * depth));
    return HeroEyeSurface(mix(heye_source_sclera(sclera.rgb, masks), iris_colour, masks.x),
                          film, iris_normal, caustic, masks.y, sclera.rgb);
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
    // The 152 chart uses packed optical coordinates. Chart 156 reads
    // the authored globe UV and the rigid eye's two packed axes.
    let optical_xy = vec2<f32>(in.normal_root.w, in.head_local_ao.w);
    let optical_dx = dpdx(optical_xy);
    let optical_dy = dpdy(optical_xy);
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);

    // Integrate the curvature within a pixel into the GGX slope width.
    // A 0.01 roughness lobe otherwise misses the sampled sun at portrait scale.
    let dx = dpdx(in.normal_root.xyz);
    let dy = dpdy(in.normal_root.xyz);
    let variance = (dot(dx, dx) + dot(dy, dy)) / 12.0;
    let world = in.world_thick.xyz;
    let dist = length(world - hframe.cam_pos.xyz);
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
    let chart = u32(round(in.world_thick.w * 255.0));
    let is_cornea_shell = (vflags & HERO_VF_CORNEA_SHELL) != 0u;
    let globe_role = role == HERO_ROLE_SCLERA || role == HERO_ROLE_CORNEA_IRIS;
    let source_material = (mat.flags & HERO_M_ATLAS) != 0u
        && ((mat.flags >> HERO_M_ROLE_SHIFT) & 15u) == role && globe_role;
    let mapped_eye = HF_HD_HEAD && HF_EYES && source_material
        && (vflags & HERO_VF_HD_UV) != 0u && (vflags & HERO_VF_HD_BODY) != 0u
        && hd_layer < textureNumLayers(h_hd_body_albedo)
        && hd_layer < textureNumLayers(h_hd_body_normal)
        && textureDimensions(h_hd_body_albedo).x > 1u
        && all(textureDimensions(h_hd_body_albedo) == textureDimensions(h_hd_body_normal));
    let direct_eye = mapped_eye && !is_cornea_shell && (chart == 152u || chart == 156u);
    // Marker 156 with no HD flags carries the ordinary authored atlas
    // coordinates. A resident's unqualified marker 150 is not a licence
    // to substitute an unrelated iris. Validate the complete head on CPU.
    // A missing HD layer must be rejected when optical shading is enabled.
    let reduced_eye = (!HF_HD_HEAD || !HF_EYES) && source_material
        && chart == 156u && vflags == 0u
        && mat.layer >= 0 && u32(mat.layer) < textureNumLayers(h_atlas_albedo)
        && textureDimensions(h_atlas_albedo).x > 1u;
    let portrait_globe = direct_eye && chart == 156u && HEYE_SOURCE_CHART && hero_is_portrait(inst.rig_info.y);
    // Match ActiveHeroDraw::world_pos and HERO_EYE_CORNEA_MAX_DIST_M.
    // Testing fragment distance here would switch the opaque eye and its
    // transparent lid at different ranges.
    let to_actor = inst.pos_scale.xyz + vec3<f32>(0.0, 1.0, 0.0) - hframe.cam_pos.xyz;
    let lid_pass = mapped_eye && dot(to_actor, to_actor) <= 64.0;
    if (is_cornea_shell && chart == 155u && role == HERO_ROLE_CORNEA_IRIS) {
        if (!lid_pass) { return vec4<f32>(0.0); }
        // Premultiplied absorption over the lit eye, before the m7 wet edge.
        let opacity = heye_lid_opacity(in.uv, hero_is_portrait(inst.rig_info.y));
        return vec4<f32>(0.0, 0.0, 0.0, opacity);
    }
    let margin = is_cornea_shell && chart == 153u && role == HERO_ROLE_CORNEA_IRIS;
    if (!direct_eye && !reduced_eye && !margin) {
        // Invalid draws should have been rejected before registration.
        discard;
    }
    if (margin && !lid_pass) { return vec4f(0.0); }

    // The packed chart uses the posed gaze basis. Live chart 156 reads
    // the posed eye joint's frame below.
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

    let blink = clamp(inst.eye_target.w, 0.0, 1.0);
    let ey_up = clamp(ng.y, -1.0, 1.0);
    let upper_grad = smoothstep(-0.06, 0.25, ey_up + blink * 0.45);
    let lower_rim = smoothstep(-0.16, -0.40, ey_up);
    let lid_y = (optical_xy.y - 0.5) * 2.0;
    let mesh_lid = chart == 156u && lid_pass;
    let cornea_lid = select(1.0 - smoothstep(0.16, 0.34, lid_y + blink * 0.42), 1.0, mesh_lid || reduced_eye);

    if (margin) {
        let iv_c = hero_eval_iv(world);
        let sm_enc_c = hero_sm_enclosure_iv(world, iv_c);
        let vis_c = hero_key_vis_iv(world, ng, dist, iv_c, hero_inset_limit(world, ng, slot));
        let nv = max(dot(ng, v), 1e-4);
        let fresnel = clamp(HEYE_CORNEA_F0 + (1.0 - HEYE_CORNEA_F0) * pow(1.0 - nv, 5.0), 0.025, 0.42);
        let portrait_margin = HEYE_SOURCE_CHART && hero_is_portrait(inst.rig_info.y);
        var local_irr = hero_indirect_irradiance_iv(world, ng, dist, iv_c);
        if (portrait_margin) {
            local_irr = hero_portrait_probe_field(world, ng, slot, 1.0 - sm_enc_c, local_irr);
        }
        let margin_rough = sqrt(sqrt(min(variance, 1.0) + pow(HEYE_SOURCE_ROUGH, 4.0)));
        var cornea_spec: vec3f;
        if (portrait_margin) {
            let sun = heye_disk_film(ng, v, look.key_dir.xyz, margin_rough, HEYE_SUN_RADIUS);
            cornea_spec = heye_source_environment(world, ng, v, margin_rough, sm_enc_c, iv_c, local_irr)
                + min(look.key.xyz * vis_c * sun, vec3f(4.6));
        } else {
            cornea_spec = heye_cornea_sun_env(world, ng, v, 1.0, margin_rough, vis_c, sm_enc_c, iv_c, true, local_irr);
        }
        let cl_c = hero_light_cluster(world);
        for (var kc = 0u; kc < cl_c.y; kc = kc + 1u) {
            let li = sky_lights[sky_clusters[cl_c.x + kc]];
            let dc = li.pos - world;
            let dist_c = max(length(dc), 1e-3);
            let lc = dc / dist_c;
            let ec = hero_local_light_e(li, lc, dist_c);
            if (ec <= 1e-4) { continue; }
            let spec = heye_disk_film(ng, v, lc, margin_rough, heye_lamp_radius(li, dist_c));
            cornea_spec += min(li.color * ec * spec, vec3f(4.6));
        }
        // The m7 chart's coverage is packed under the iris colour.
        let pad = 0.5 / f32(textureDimensions(h_hd_body_albedo).x);
        let uv = vec2f(0.5, 0.0) + clamp(in.uv * 0.5, vec2f(pad), vec2f(0.5 - pad));
        let mask = textureSampleGrad(h_hd_body_albedo, h_samp_clamp, uv, i32(hd_layer), duvx * 0.5, duvy * 0.5).a;
        let coverage = select(mask, mask * smoothstep(0.04, 0.84, mask), portrait_margin);
        let film = heye_film_fresnel(nv);
        let alpha = select(fresnel, film, portrait_margin) * coverage;
        let fog = hero_fog_factor_iv(world, iv_c);
        let air = hero_apply_fog_iv(world, vec3f(0.0), iv_c);
        return vec4f(cornea_spec * (coverage * (1.0 - fog)) + air * alpha, alpha);
    }

    // Live pupil dilation responding to scene exposure (EV100) + emotional arousal (+ adrenaline fear mydriasis)
    let ev100 = hero_scene_ev100();
    let light_dilate = 1.0 - smoothstep(2.5, 13.5, ev100);
    let vasc_eye = hero_vascular_tone(slot, inst);
    let arousal = select(
        clamp(inst.physiology.y, 0.0, 1.0),
        clamp(max(inst.physiology.y, clamp(-vasc_eye * 0.85, 0.0, 1.0)), 0.0, 1.0),
        HF_NPC_REALISM,
    );
    let dilation = clamp(mix(light_dilate, arousal, 0.55), 0.0, 1.0);

    var base_albedo: vec3f;
    var n_diff = ng;
    var iris_bowl_n = ng;
    var film_n = ng;
    var iris_n = ng;
    var optical_axis = ng;
    var scleral_return = vec3f(0.0);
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
            in.head_local_ao.x < 0.0, portrait_globe && inst.rig_info.x < 64u, duvx, duvy, gx, gy);
        base_albedo = surface.pigment;
        optical_axis = axis;
        scleral_return = surface.sclera;
        if (hero_is_portrait(inst.rig_info.y)) {
            // The lid blocks overhead light. Keep the iris pigment independent
            // of the blink and let the animated shell supply the contact shadow.
            // The pigment already contains the limbal roll-off. Apply
            // a neutral absorption through the anterior chamber instead
            // of tinting the chart twice.
            let iris = vec3f(0.70);
            base_albedo *= mix(vec3<f32>(0.72, 0.81, 0.845), iris, surface.iris_weight);
            let upper = smoothstep(0.03, 0.40, dot(surface.film, eye_up));
            iris_shadow = select(upper_grad * 0.33, upper * 0.38, portrait_globe) * surface.iris_weight;
            // Paired heads have no m5 occluder. The posed opening is in
            // head_local_ao.x, with its sign reserved for the eye side.
            if (paired && mesh_lid && inst.rig_info.x < 64u) {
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
    } else {
        // The reduced chart already includes the iris, pupil, sclera
        // and limbus in the actor's own atlas. Preserve the pigment and
        // use the posed globe normal. No palette, synthesis or recolour.
        base_albedo = textureSampleGrad(h_atlas_albedo, h_samp_clamp, in.uv, mat.layer, duvx, duvy).rgb;
    }

    // Share visibility, fill and the clustered light list across the globe.
    let iv = hero_eval_iv(world);
    let sm_enc_e = hero_sm_enclosure_iv(world, iv);
    let l_key = look.key_dir.xyz;
    // Marker 156 uses the separate opaque globe and lid meshes. Its
    // shadow receiver stays the same when only the optical UVs change.
    let globe_receiver = mesh_lid && globe_role;
    let inset = hero_inset_receiver(world, ng, slot, globe_receiver);
    let vis_key = hero_key_vis_iv(world, ng, dist, iv, inset);
    let e_key = look.key.xyz * vis_key;

    var local_irr = hero_indirect_irradiance_iv(world, n_diff, dist, iv);
    if (portrait_globe) {
        local_irr = hero_portrait_probe_field(world, n_diff, slot, 1.0 - sm_enc_e, local_irr);
    }
    let wet_rough = pow(min(variance, 0.0016) + pow(HEYE_SOURCE_ROUGH, 4.0), 0.25);
    var diffuse: vec3<f32>;
    var cornea_spec: vec3<f32>;
    {
        let sun_radius = select(-1.0, HEYE_SUN_RADIUS, portrait_globe);
        let direct = heye_source_light(film_n, iris_n, iris_bowl_n, is_iris_px, v, l_key, wet_rough, sun_radius);
        let lid_visibility = 1.0 - iris_shadow * saturate(l_key.y);
        let key_contact = heye_lid_visibility(lid_contact, dot(lid_up, l_key));
        diffuse = e_key * (direct.x * lid_visibility * key_contact) * (base_albedo / HERO_PI);
        let aperture = 1.0 - dot(lid_contact, vec2f(0.65, 0.22));
        if (portrait_globe) {
            let environment = heye_orbit_film(world, film_n, v, optical_axis, wet_rough, sm_enc_e, iv, local_irr);
            cornea_spec = (e_key * (direct.y * key_contact) + environment * aperture) * cornea_lid;
        } else {
            let environment = heye_source_environment(world, film_n, v, wet_rough, sm_enc_e, iv, local_irr) * aperture;
            cornea_spec = (e_key * direct.y + environment) * cornea_lid;
        }
    }

    // Single clustered local-light loop for pigment and film.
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
        {
            // Integrate the projected emitter as well as the corneal
            // normal distribution when a lamp is close to the face.
            let angle = clamp(li.size / dist_l, 0.0, 0.22);
            let footprint = sqrt(wet_rough * wet_rough + 0.48 * angle);
            let gloss = select(wet_rough, max(0.15, footprint), hero_is_portrait(inst.rig_info.y));
            let radius = select(-1.0, heye_lamp_radius(li, dist_l), portrait_globe);
            let local = heye_source_light(film_n, iris_n, iris_bowl_n, is_iris_px, v, l,
                select(gloss, wet_rough, portrait_globe), radius);
            let lid_visibility = 1.0 - iris_shadow * saturate(l.y);
            let contact = heye_lid_visibility(lid_contact, dot(lid_up, l));
            diffuse += rad * (local.x * lid_visibility * contact) * (base_albedo / HERO_PI);
            var wet_radiance = rad;
            if (portrait_globe && li.kind == 0u) {
                // The shared light's attenuation floor interprets size
                // as a diameter. For a street light it is pole height.
                // Use the lens's projected area on the reflected path;
                // keep the same gathered power, range, cone and shadow.
                let floor_area = 0.5 * li.size * li.size;
                let lens_area = 0.30 * 0.30;
                let squared = dist_l * dist_l;
                let correction = max(squared + floor_area, 0.25) / max(squared + lens_area, 0.25);
                let wet_raw = rad_raw * correction;
                wet_radiance = wet_raw * min(1.0, 6.0 / max(lk_luma(wet_raw), 1e-4));
            }
            cornea_spec += wet_radiance * local.y * (cornea_lid * contact);
        }
    }

    // The chart marker is not cavity AO. Contact on the mapped
    // globe is supplied by the real m5 mesh or the paired lid pose.
    let lid_ind = select(1.0 - 0.5 * upper_grad - 0.22 * lower_rim, 1.0, mesh_lid);
    // Without the close shell, use the posed lid attenuation once.
    // No minimum transmission or night brightness floor.
    let lash_rim = smoothstep(0.00, 0.24, ey_up + blink * 0.38);
    let lid_direct = mix(1.0, 0.08, upper_grad) * mix(1.0, 0.46, lash_rim) * mix(1.0, 0.64, lower_rim);
    let lid_key = select(lid_direct, 1.0, mesh_lid);
    let transmitted_f = collection_fresnel(vec3f(HEYE_SOURCE_F0), dot(film_n, v));
    let film_f = vec3f(heye_film_fresnel(dot(film_n, v)));
    let transmission = vec3f(1.0) - select(transmitted_f, film_f, portrait_globe);
    var orbital = local_irr;
    if (hero_is_portrait(inst.rig_info.y)) {
        if (portrait_globe) {
            let facing = dot(iris_n, optical_axis);
            let view_factor = 0.5 * is_iris_px * saturate(facing);
            let scatter = min(scleral_return, vec3f(0.65)) * view_factor;
            orbital += local_irr * scatter;
        }
        orbital *= 1.0 - iris_shadow * (2.0 / 3.0) - dot(lid_contact, vec2f(0.65, 0.32));
    }
    diffuse = (diffuse * lid_key + orbital * (base_albedo / HERO_PI) * lid_ind * transmission) * corner_ao;
    let lit_raw = diffuse + cornea_spec;
    let lit = min(select(vec3<f32>(0.0), max(lit_raw, vec3<f32>(0.0)), all(lit_raw == lit_raw)), vec3<f32>(18.0));
    let final_rgb = hero_apply_fog_iv(world, lit, iv);
    return vec4<f32>(final_rgb, 1.0);
}

@fragment
fn hero_eye_fs(in: HeroVertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return hero_eye_eval(in, is_front);
}
