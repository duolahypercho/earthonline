// Unreal Engine, Copyright 1998–2026 Epic Games, Inc. All rights reserved.
// Modified Code adapted to Earth Online from Unreal Engine 5.9.0-release
// 3eff67728f3af055923319b71972e86b39cc77bd, Engine/Shaders/Private.
// Licensed Technology subject to ../../eo-agents/LICENSES/UnrealEngine-5.9.txt.
// See THIRD_PARTY_NOTICES.md. Shared visibility, light intensity, shadowing,
// multi-scatter compensation and environment probes remain in the hero passes.

// ReflectionEnvironmentShared.ush GetSpecularOcclusion. The caller in
// ReflectionEnvironmentPixelShader.usf passes squared perceptual roughness.
fn mh_specular_occlusion(nv: f32, roughness: f32, ao: f32) -> f32 {
    return clamp(pow(max(nv + ao, 0.0), roughness * roughness) - 1.0 + ao, 0.0, 1.0);
}

// MF_skin_microSkinDetails, MI_skin_unified_MH_preset_Baked. Only
// marker 157 has the matching linear cavity mask in the head alpha.
// It modulates the material specular input before Fresnel evaluation.
fn mh_specular_cavity(marker: f32, cavity: f32) -> f32 {
    return select(1.0, mix(1.0, 0.2, saturate(cavity)), abs(marker - 157.0) < 0.5);
}

// UE dielectric Specular maps [0,1] to a normal-incidence reflectance
// of [0,.08]. The regional bake already includes both cavity bands.
fn mh_skin_f0(marker: f32, alpha: f32, fallback: f32) -> f32 {
    let regional = abs(marker - 158.0) < 0.5;
    return select(fallback * mh_specular_cavity(marker, alpha), 0.08 * saturate(alpha), regional);
}

// SubsurfaceProfileCommon.ush GetSubsurfaceProfileDualSpecular.
// Opaque surfaces have a fully active profile. Apply the authored
// modifiers to perceptual roughness before converting to GGX alpha.
fn mh_profile_lobes(r: f32) -> vec3<f32> {
    return vec3<f32>(clamp(0.8 * r, 0.02, 1.0), clamp(1.1 * r, 0.0, 1.0), 0.5);
}

// The profile on the licensed reference material is SSP_skin_unified.
// UE 5.9 UAsset SHA-256 a8d740f5647a44b1528066a2d75a4f005415840e667d87a669c1eabab4a8b32e.
// Modified Code from Engine/Source/Runtime/Engine/Private/Rendering/
// BurleyNormalizedSSS.cpp and SubsurfaceProfile.cpp, and the corresponding
// Engine/Shaders/Private/{TransmissionCommon,ShadingModels}.ush.
//
// ComputeTransmissionProfileBurley has 32 entries covering 5 cm. The
// inputs below are the *loaded* profile, including its version upgrade.
// White SurfaceAlbedo gives the perpendicular conversion factor 0.906.
// The Burley shape factor cancels with the conversion from MFP to DMFP.
fn mh_profile_entry(index: f32) -> vec3<f32> {
    let mfp_mm = vec3<f32>(0.35, 0.13562400639, 0.0875) * 3.0;
    let radius_mm = (index * (50.0 / 32.0) + 0.6) / 10.0;
    let q = exp(-vec3<f32>((0.906 * 0.6 / 3.0) * radius_mm) / mfp_mm);
    let tint = max(vec3<f32>(0.1, 0.033, 0.0), vec3<f32>(0.009));
    return 0.25 * tint * (q * q * q + 3.0 * q);
}

// Only the first centimetre is measured in this material. The original
// lookup uses 31 intervals, distinct from the 32 integration samples.
fn mh_profile_transmittance(depth_cm: f32) -> vec3<f32> {
    let coord = clamp(depth_cm, 0.0, 1.0) * (31.0 / 5.0);
    let i = floor(coord);
    return mix(mh_profile_entry(i), mh_profile_entry(i + 1.0), fract(coord));
}

// Substrate/SubstrateEvaluation.ush, thin diffusion-profile transmission.
fn mh_profile_phase(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> f32 {
    let g = 0.5;
    let refracted = refract(v, -n, 1.0 / 1.55);
    let f = 1.0 - g * dot(-l, refracted);
    return 0.5 * (1.0 - g * g) / max(1.e-5, f * f);
}

// ShadingModels.ush EyeBxDF, iris transmission. The exposed iris normal
// carries the measured fiber relief. The bowl focuses incident light.
fn collection_iris(iris: vec3<f32>, bowl: vec3<f32>, l: vec3<f32>) -> f32 {
    let incidence = saturate(dot(iris, l));
    let power = mix(12.0, 1.0, incidence);
    let focus = pow(saturate(dot(bowl, l)), power);
    return incidence * (0.8 + 0.2 * (power + 1.0) * focus);
}

fn collection_fresnel(base: vec3<f32>, vh: f32) -> vec3<f32> {
    return base + (vec3<f32>(1.0) - base) * pow(1.0 - saturate(vh), 5.0);
}

// ShadingModels.ush ClothBxDF and BRDF.ush D_InvGGX, Vis_Cloth.
// Interpolate the two lobes, keeping the original dye under the fuzz.
fn collection_fabric(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32,
                     fuzz: vec3<f32>, weight: f32, surface: vec3<f32>) -> vec3<f32> {
    let h = normalize(l + v);
    let nv = max(dot(n, v), 1e-4);
    let nl = max(dot(n, l), 0.0);
    let nh = saturate(dot(n, h));
    let a2 = pow(rough, 4.0);
    let inv = a2 / mix(a2, 1.0, nh * nh);
    let distribution = (1.0 + 4.0 * inv * inv) / (HERO_PI * (1.0 + 4.0 * a2));
    let visibility = 0.25 / (nl + nv - nl * nv);
    let sheen = collection_fresnel(fuzz, dot(v, h)) * (distribution * visibility);
    return mix(surface, sheen, saturate(weight));
}

fn collection_ndf(nh: f32, rough: f32) -> f32 {
    let a2 = pow(rough, 4.0);
    let denom = mix(1.0, a2, nh * nh);
    return a2 / (HERO_PI * denom * denom);
}

// ShadingModels.ush DualSpecularGGX. One joint visibility term at
// the blended roughness. The native key and local lights are punctual.
fn collection_skin(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>,
                   broad: f32, sharp: f32, weight: f32) -> vec3<f32> {
    let h = normalize(l + v);
    let nv = max(dot(n, v), 1e-4);
    let nl = max(dot(n, l), 0.0);
    let nh = saturate(dot(n, h));
    let w = saturate(weight);
    let d = mix(collection_ndf(nh, broad), collection_ndf(nh, sharp), w);
    let rough = mix(broad, sharp, w);
    let a = rough * rough;
    let vis = 0.5 / max(nl * mix(nv, 1.0, a) + nv * mix(nl, 1.0, a), 1e-5);
    return collection_fresnel(f0, dot(v, h)) * (d * vis) * lk_ms_comp(f0, nv, rough);
}

// HairBsdf.ush Hair_g. Resolved strands use the true lobe width for
// falloff. Limit the normalization at grazing angles. Retain the older
// width floor for cards and the reduced groom.
fn collection_fiber_g(x: f32, width: f32, strand: bool) -> f32 {
    let b = max(width, select(0.035, 1e-6, strand));
    return exp(-0.5 * (x / b) * (x / b)) / (2.5066283 * max(b, 0.01));
}

// HairBsdf.ush HairShading. HairShadingCommon.ush enables separable R
// and changes absorption in InitHairStrandsTransmittanceData.
fn collection_hair_material(t: vec3<f32>, v: vec3<f32>, l: vec3<f32>, color: vec3<f32>,
                            width: f32, jitter: f32, backlit: f32, area: f32,
                            specular: f32, strand: bool) -> vec3<f32> {
    let si = clamp(dot(l, t), -0.999, 0.999);
    let so = clamp(dot(v, t), -0.999, 0.999);
    let cos_d = max(0.1, cos(0.5 * (asin(si) - asin(so))));
    let lp = l - si * t;
    let vp = v - so * t;
    let cp = dot(lp, vp) * inverseSqrt(dot(lp, lp) * dot(vp, vp) + 1e-4);
    let half_phi = sqrt(saturate(0.5 + 0.5 * cp));
    let inv_eta = 1.0 / (1.19 / cos_d + 0.36 * cos_d);
    let shift = 0.035 + jitter * 0.25;
    let angle = -2.0 * shift;
    let tilt = 2.0 * sin(angle) * (cos(angle) * half_phi * sqrt(1.0 - so * so) + sin(angle) * so);
    let spec = vec3<f32>(select(0.0465, 0.046520569, strand));
    let scale = select(1.0, 1.41421356 * half_phi, strand);
    let reflection = collection_fiber_g(si + so - tilt, (area + width) * scale, strand) * 0.25 * half_phi
        * collection_fresnel(spec, sqrt(saturate(0.5 + 0.5 * dot(l, v))))
        * (2.0 * specular) * mix(1.0, backlit, saturate(-dot(l, v)));

    let h = half_phi * (1.0 + inv_eta * (0.6 - 0.8 * cp));
    let ft = 1.0 - collection_fresnel(spec, cos_d * sqrt(saturate(1.0 - h * h))).r;
    let h2 = h * h * inv_eta * inv_eta;
    var trans = vec3<f32>(0.0);
    if (backlit > 0.0) {
        var tint: vec3<f32>;
        if (strand) {
            // HairColorToAbsorption at the default B=0.3. A positive
            // lower bound keeps black pigment finite in the logarithm.
            let a = log(max(color, vec3<f32>(1e-6))) / 5.88841475;
            tint = exp(-a * a * (2.0 * abs(1.0 - h2 / cos_d)));
        } else {
            tint = pow(color, vec3<f32>(0.5 * sqrt(saturate(1.0 - h2)) / cos_d));
        }
        trans = tint * (ft * ft * backlit)
            * collection_fiber_g(si + so - shift, area + 0.5 * width, strand) * exp(-3.65 * cp - 3.98);
    }

    let internal = collection_fresnel(spec, 0.5 * cos_d).r;
    let trt = pow(color, vec3<f32>(0.8 / cos_d)) * (internal * (1.0 - internal) * (1.0 - internal))
        * collection_fiber_g(si + so - 4.0 * shift, area + 2.0 * width, strand) * exp(17.0 * cp - 16.78);
    return reflection + trans + trt;
}

fn collection_hair(t: vec3<f32>, v: vec3<f32>, l: vec3<f32>, color: vec3<f32>,
                   width: f32, jitter: f32, backlit: f32) -> vec3<f32> {
    return collection_hair_material(t, v, l, color, width, jitter, backlit, 0.0, 0.5, false);
}

fn collection_strand(t: vec3<f32>, v: vec3<f32>, l: vec3<f32>, color: vec3<f32>,
                     roughness: f32, specular: f32, backlit: f32, area: f32) -> vec3<f32> {
    let r = clamp(roughness, 1.0 / 255.0, 1.0);
    return collection_hair_material(t, v, l, color, r * r, 0.0, backlit, area, specular, true);
}
