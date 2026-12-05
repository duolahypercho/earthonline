// City shading under the JS game's light rig (appended to draw.wgsl by
// eo-render/src/look.rs). three's physical model, as the game's
// MeshStandardMaterial gets it (three/src/nodes/functions/PhysicalLightingModel.js):
//
//  * direct: the key (the sun, cascaded shadow) and the rim, irradiance
//    E = radiance x N.L, diffuse E x albedo / pi, GGX specular
//    (Smith height-correlated visibility, Schlick Fresnel);
//  * indirect diffuse: hemisphere light (mix(ground, sky, 0.5 n.y + 0.5)) +
//    ambient + the environment's irradiance (SH9 of the analytic sky, standing
//    in for the PMREM'd probe) x scene.environmentIntensity x the material
//    class's envMapIntensity, all x albedo / pi, x the material's AO;
//  * indirect specular: the analytic sky along the reflection (blurred toward
//    the SH irradiance with roughness) x the same intensities, with the
//    analytic split-sum DFG fit;
//  * three's range fog: mix(colour, fog colour, smoothstep(near, far, view depth)).

// envMapIntensity classes a surface may name (Surface.env).
// 0 (a Surface that never set it, e.g. an agent's) and below: none.
const ENV_ASPHALT: i32 = 1;
const ENV_SIDEWALK: i32 = 2;
const ENV_PAINTED_METAL: i32 = 3;
// A film of water over sand (the swash's wet band, landmarks_surface.wgsl): it reflects the environment strongly.
const ENV_WET_FILM: i32 = 4;
// The house's local reflections (draw.wgsl: the kitchen's captured room, the fitted
// finishes, the entry brass): no screen-space term or environment intensity over them.
const ENV_LOCAL_PROBE: i32 = 5;
// The water pass accounts for air-interface reflection on submerged terrain.
const ENV_SUBMERGED: i32 = 6;
const ENV_PARK_LAKE: i32 = 8;
// Conservatory interior lily pools & basins (unified AAA water: SSR/RT reflections over vault fallback).
const ENV_INDOOR_WATER: i32 = 9;
// The house's waxed boards, reflecting their surveyed room (draw.wgsl `floor_reflected_room`).
const ENV_INTERIOR_FLOOR: i32 = 7;
// GLAZING_PROBE_ROUGHNESS_FLOOR (src/render/materials/glazing-environment.js:
// a 4-texel footprint on the 128 px probe).
const GLAZING_ROUGHNESS_FLOOR: f32 = 0.152;

@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(1) var lk_shadow_map: texture_depth_2d_array;
@group(1) @binding(2) var lk_shadow_cmp: sampler_comparison;
// the atmosphere's sky-view table (sky_atmo.wgsl), read for the physical daylight's sky
// (group 1 binding 20, look.rs `B_ATMO_VIEW`: after the lighting additions' 12-19, look_ext.wgsl)
@group(1) @binding(20) var lk_atmo_view: texture_2d<f32>;
// (`--far-street-light`) the street lamps' pools on the ground, lux (sky.rs `bake_lamp_map`, `LAMP_MAP_*`).
@group(1) @binding(22) var lk_lamp_map: texture_2d<f32>;
// (`--aaa-buildings`) hemispherical volumetric cloud reflection dome (128^2 RGBA16F, 5 mips, hemi-octahedral).
@group(1) @binding(23) var lk_cloud_refl: texture_2d<f32>;
// (`--skyline-field`) citywide 2.5D skyline heightfield + horizon sky-vis / bent-normal (2048^2 RGBA16F, 5 mips).
@group(1) @binding(24) var lx_skyline_field: texture_2d<f32>;
const LK_LAMP_MAP_SIZE: f32 = 3072.0;
const LK_LAMP_MAP_TEXEL_M: f32 = 8.0;
const LK_LAMP_MAP_ORIGIN_M: f32 = -12288.0;

// sf:TAA_POLISH+
// (`--taa-polish`) Tokuyoshi-Kaplanyan geometric normal-variance specular AA:
// `lk_spec_aa_var` holds `min(0.5 * (|dpdx(n)|^2 + |dpdy(n)|^2), 0.18)` evaluated in
// uniform control flow at the fragment entry point and folded into GGX roughness here.
var<private> lk_spec_aa_var: f32 = 0.0;

fn lk_spec_aa_rough(r: f32, sigma2: f32) -> f32 {
    return sqrt(clamp(r * r + sigma2, 0.0009, 1.0));
}
// sf:end

// (`--far-street-light`) a street's light from its lamps' pools past the frame's
// lamp lights: the map's lux at the point, as outgoing Lambert radiance per albedo,
// where the clustered lights stop (sky_light.wgsl `sky_local_lights_ao`: past the
// clusters' far plane in forward depth, `skyu.cluster.y`), over a band of a few metres.
fn lk_far_street_light(world: vec3<f32>, eye: vec3<f32>) -> vec3<f32> {
    if (skyu.spare.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let vz = dot(world - skyu.eye.xyz, skyu.cam_fwd.xyz);
    var w = smoothstep(skyu.cluster.y - 2.0, skyu.cluster.y + 2.0, vz);
    if (frame.copy_step.z > 0.5) {
        w = 1.0; // the probe pass draws no clustered lights (`sky_local_lights_ao`): the map is the lamps' light in every face
    }
    if (w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let uv = (world.xz - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / (LK_LAMP_MAP_TEXEL_M * LK_LAMP_MAP_SIZE);
    var lux = textureSampleLevel(lk_lamp_map, lk_ao_samp, uv, 0.0).r;
// sf:NIGHT_LIGHT+
    if (SF_NIGHT_LIGHT) {
        // (`--night-light`) the map read through a cubic B-spline (Sigg & Hadwiger 2005: four
        // bilinear taps), a bell as wide as a pool's shoulder, in place of the bilinear tent
        // whose 8 m texels drew each far pool as a flat-topped diamond and a street of them
        // as one slab; each pool's peak over the street's mean restored (`lk_nl_far_pools`),
        // so far streets read as chains of pools.
        lux = lk_nl_far_pools(world.xz);
    }
// sf:end
    return skyu.spare.rgb * (lux * w / LK_PI);
}
// sf:NIGHT_LIGHT+
/// (`--night-light`) The pools' contrast against the street's mean two texels each way:
/// the cobra heads' pools stand ~1.6-2.5 x a lit street's mean (RP-8's 3:1 average to
/// minimum); the batwing the map is baked with (sky.rs `bake_lamp_map`) flattens them to
/// ~1.2 x. INFERRED: a power of 1.6 about the local mean.
const LK_NL_FAR_CONTRAST: f32 = 0.6;

/// (`--night-light`) The lamp map's lux at `p` (m, x and z) through a cubic B-spline.
fn lk_nl_bspline(p: vec2<f32>) -> f32 {
    let t = (p - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / LK_LAMP_MAP_TEXEL_M - 0.5;
    let i = floor(t);
    let f = t - i;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let h0 = (i + 0.5 + w1 / g0 - 1.0) / LK_LAMP_MAP_SIZE;
    let h1 = (i + 0.5 + w3 / g1 + 1.0) / LK_LAMP_MAP_SIZE;
    let a = textureSampleLevel(lk_lamp_map, lk_ao_samp, vec2<f32>(h0.x, h0.y), 0.0).r;
    let b = textureSampleLevel(lk_lamp_map, lk_ao_samp, vec2<f32>(h1.x, h0.y), 0.0).r;
    let c = textureSampleLevel(lk_lamp_map, lk_ao_samp, vec2<f32>(h0.x, h1.y), 0.0).r;
    let d = textureSampleLevel(lk_lamp_map, lk_ao_samp, vec2<f32>(h1.x, h1.y), 0.0).r;
    return g0.y * (g0.x * a + g1.x * b) + g1.y * (g0.x * c + g1.x * d);
}

/// (`--night-light`) The far street's lux at `p`: the B-spline's, its contrast about the
/// street's local mean raised by `LK_NL_FAR_CONTRAST` (a pool's centre gains, the gap between
/// poles loses), held to 0.25-2.5 x that mean so a lone lamp's rim does not ring.
fn lk_nl_far_pools(p: vec2<f32>) -> f32 {
    let e = lk_nl_bspline(p);
    let s = 2.0 * LK_LAMP_MAP_TEXEL_M;
    let o = vec2<f32>(LK_LAMP_MAP_ORIGIN_M);
    let k = 1.0 / (LK_LAMP_MAP_TEXEL_M * LK_LAMP_MAP_SIZE);
    let m = 0.25 * (textureSampleLevel(lk_lamp_map, lk_ao_samp, (p + vec2<f32>(s, 0.0) - o) * k, 0.0).r
        + textureSampleLevel(lk_lamp_map, lk_ao_samp, (p - vec2<f32>(s, 0.0) - o) * k, 0.0).r
        + textureSampleLevel(lk_lamp_map, lk_ao_samp, (p + vec2<f32>(0.0, s) - o) * k, 0.0).r
        + textureSampleLevel(lk_lamp_map, lk_ao_samp, (p - vec2<f32>(0.0, s) - o) * k, 0.0).r);
    let mean = 0.5 * (e + m);
    if (mean <= 1e-4) {
        return e;
    }
    return mean * clamp(pow(max(e, 0.0) / mean, 1.0 + LK_NL_FAR_CONTRAST), 0.25, 2.5);
}
// sf:end

// the physical daylight's weight in this frame (eo-look `phys`; 0 with the rig's light,
// and compiled out with `--no-phys-sky` at start: look.rs `ShaderFeatures::phys_sky`)
fn lk_phys() -> f32 {
    if (!SF_PHYS_SKY) {
        return 0.0;
    }
    return clamp(look.hemi_sky.w, 0.0, 1.0);
}

// the sky the physical daylight draws, along a reflection: the sky-view table at the
// sun's own scale (`skyu.atmo4`) above the horizon, and under it the SH9 of the ground's
// and the sky's light (the ground's radiance), blended over the horizon's few degrees.
fn lk_phys_sky(r: vec3<f32>) -> vec3<f32> {
    let up = normalize(vec3<f32>(r.x, max(r.y, 0.0), r.z) + vec3<f32>(0.0, 1e-4, 0.0));
    var sky = at_spectral(textureSampleLevel(lk_atmo_view, lk_ao_samp, at_view_uv(up, skyu.atmo.xyz), 0.0).rgb * skyu.atmo4.rgb, 1.0);
// sf:WEATHER_FX_FLOOR+
    if (SF_CINEMATIC_SHADERS && SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC) && skyu.atmo.y > -0.02) {
        let cs = max(dot(up, skyu.atmo.xyz), 0.0);
        let cs2 = cs * cs;
        let cs4 = cs2 * cs2;
        let cs16 = cs4 * cs4 * cs4 * cs4;
        let beam = clamp(skyu.beam.x, 0.0, 1.0) * smoothstep(-0.02, 0.08, skyu.atmo.y);
        let low_s = smoothstep(0.45, 0.06, look.sun.y) * smoothstep(-0.01, 0.05, look.sun.y);
        let mie_c = mix(vec3<f32>(1.04, 0.99, 0.92), vec3<f32>(1.20, 0.92, 0.62), low_s);
        let aureole = (cs4 * cs * 0.06 + cs16 * 0.12) * beam;
        let hz_mie = exp(-max(up.y, 0.0) * 7.5) * cs2 * (0.024 + 0.045 * low_s) * beam;
        sky = sky + look.key.xyz * mie_c * ((aureole + hz_mie) * 0.032);
    }
// sf:end
    let below = lk_sh(r) / LK_PI;
    return mix(below, sky, smoothstep(-0.03, 0.02, r.y));
}

// a specular environment read toward the physical sky by the daylight's weight
fn lk_sky_spec(r: vec3<f32>, rig: vec3<f32>) -> vec3<f32> {
    let w = lk_phys();
    if (w <= 0.0) {
        return rig;
    }
    return mix(rig, lk_phys_sky(r), w);
}

/// (`--night-photometry`; eo-sky `night_photometry`) the practicals' gain on
/// the emission carried in the rig's own units (lit rooms, signs, the lenses
/// of lamps, signals and vehicles): the look uniform's `fog.z`, 1 off.
fn lk_practical_gain() -> f32 {
    return select(1.0, look.fog.z, SF_NIGHT_PHOTOMETRY && look.fog.z > 0.0);
}

fn lk_sh(n: vec3<f32>) -> vec3<f32> {
    let x = n.x;
    let y = n.y;
    let z = n.z;
    var e = look.sh[0].xyz * 0.282095;
    e = e + look.sh[1].xyz * (0.488603 * y) + look.sh[2].xyz * (0.488603 * z) + look.sh[3].xyz * (0.488603 * x);
    e = e + look.sh[4].xyz * (1.092548 * x * y) + look.sh[5].xyz * (1.092548 * y * z) + look.sh[6].xyz * (0.315392 * (3.0 * z * z - 1.0));
    e = e + look.sh[7].xyz * (1.092548 * x * z) + look.sh[8].xyz * (0.546274 * (x * x - y * y));
    return max(e, vec3<f32>(0.0));
}

// Sun visibility from cascade `c` at a world point (normal offset, depth
// pull-back, four bilinear compares at half-texel offsets: a 3 x 3 texel
// tent), or -1 where the point lies outside the cascade's box and `bounded`
// asks (the probe pass sees round the camera; the blend's next cascade).
fn lk_cascade(c: i32, world: vec3<f32>, ng: vec3<f32>, bounded: bool) -> f32 {
    let b = look.cascade_bias[c];
    // On walls grazing the sun (past recommend_bias's 75 deg protection),
    // shadow texels stretch steeply and a perpendicular return face (drawn with
    // cull_mode: None) can step into the 3x3 tent. Scale the normal offset,
    // depth pull-back and tent half-width smoothly across the grazing band
    // while leaving normal-incidence faces untouched.
    let graz = 1.0 - lk_smooth(0.02, 0.42, dot(ng, look.key_dir.xyz));
    let nb = b.x + b.z * (1.65 * graz);
    let p = world + ng * nb;
    let clip = look.cascade_vp[c] * vec4<f32>(p, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let z = clip.z + b.y * (1.0 + 1.8 * graz);
    if (bounded && (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || z < 0.0 || z > 1.0)) {
        return -1.0;
    }
    let texel = 1.0 / f32(textureDimensions(lk_shadow_map).x);
    let h = (0.5 + 0.35 * graz) * texel;
    return 0.25 * (textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(-h, -h), c, z)
        + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(h, -h), c, z)
        + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(-h, h), c, z)
        + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(h, h), c, z));
}

// (`--soft-shadows`, SF_SOFT_SHADOWS; eo-look `penumbra`) the sun's visibility
// through its disc 0.5334 degrees across: percentage-closer soft shadows
// (Fernando 2005). The casters in a disc of PS_MAX_SPREAD_M round the point
// give the distance d up the beam to the edge that shades it: each caster's
// height over the receiver's plane at its own texel, the nearest past
// PS_MIN_CASTER_M (the map holds a caster's sun-facing surface, so the mean
// over a thick or layered caster overstates the distance to the edge, and
// differently either side of it, which bent the band). The comparison is
// then filtered over a disc of the penumbra's half width, d x tan(0.5334
// deg) / 2 (a uniform disc: a straight edge's soft band is the sun's disc
// past a chord). Each tap compares against the receiver's own plane (its
// geometric normal in the cascade's clip space). Only a point with casters
// round it but not all round (the band itself) runs the filter. -1: too
// narrow a penumbra, the cascade's 3 x 3 tent stands. Both discs are
// constant Vogel tables (PS_SEARCH_DISC, PS_FILTER_DISC) turned by `rot`
// (cos, sin): one rotation a pixel, not a sine and a cosine a tap.
fn lk_cascade_soft(c: i32, uv: vec2<f32>, z: f32, b: vec4<f32>, ng: vec3<f32>, rot: vec2<f32>) -> f32 {
    let nl = dot(ng, look.key_dir.xyz);
    // On extreme grazing faces where direct sun is nearly parallel to the surface,
    // fall back to the grazing-protected hardware tent.
    if (nl <= 0.10) {
        return -1.0;
    }
    let g_fade = smoothstep(0.10, 0.42, nl);
    let grazing_pad = (1.0 - clamp(nl, 0.0, 1.0)) * 0.75 * b.y;
    let dims = vec2<f32>(textureDimensions(lk_shadow_map).xy);
    let texel = 1.0 / dims.x;
    // the receiver's plane: dz per uv (rows r0, r1 and the normal solved for the tangent offset).
    let m = look.cascade_vp[c];
    let r0 = vec3<f32>(m[0].x, m[1].x, m[2].x);
    let r1 = vec3<f32>(m[0].y, m[1].y, m[2].y);
    let r2 = vec3<f32>(m[0].z, m[1].z, m[2].z);
    let c1 = cross(r1, ng);
    let c0 = cross(ng, r0);
    let det = dot(r0, c1);
    var g = vec2<f32>(0.0);
    if (abs(det) > 1e-12) {
        g = vec2<f32>(2.0 * dot(r2, c1), -2.0 * dot(r2, c0)) / det;
    }
    let gmax = PS_MAX_PLANE_SLOPE * b.z / (b.w * texel);
    g = clamp(g, vec2<f32>(-gmax), vec2<f32>(gmax));
    // Match search radius cap to the filter cap (6 texels) so the 12 Vogel search taps
    // cover the actual filter footprint densely, and keep a grazing floor so grazing faces
    // stay smoothly filtered instead of collapsing back to the narrow tent.
    let base = uv * dims;
    let rs_base = clamp(PS_MAX_SPREAD_M / b.z, 1.0, min(PS_MAX_RADIUS_TEXELS, 6.0));
    let rs = min(rs_base, max(rs_base * g_fade, 3.0));
    if (rs <= PS_TENT_TEXELS) {
        return -1.0;
    }
    let ms = mat2x2<f32>(rot.x, rot.y, -rot.y, rot.x) * rs;
    var nb = 0.0;
    var dz_min = 1e9;
    var dz_sum = 0.0;
    var dz_cnt = 0.0;
    for (var i = 0u; i < PS_SEARCH_TAPS; i = i + 1u) {
        let t = clamp(floor(base + ms * PS_SEARCH_DISC[i]), vec2<f32>(0.0), dims - 1.0);
        let d = textureLoad(lk_shadow_map, vec2<i32>(t), c, 0);
        let zp = z + grazing_pad + dot(g, (t + 0.5 - base) * texel);
        if (d < zp) {
            nb = nb + 1.0;
            let h = (zp - d) * b.w;
            if (h > PS_MIN_CASTER_M) {
                dz_min = min(dz_min, h);
                dz_sum = dz_sum + h;
                dz_cnt = dz_cnt + 1.0;
            }
        }
    }
    let graz = 1.0 - lk_smooth(0.10, 0.45, nl);
    let rf_max = min(rs, 6.0);
    let rf_floor = min(mix(1.75, 2.35, graz), rf_max);
    // Verify sparse-disc early-outs against a gapless 4-tap bilinear box covering
    // [-1.95, +1.95]^2 texels around uv (with receiver-plane slope) so thin 1-texel
    // shadow edges or sunlit slits never snap along texel-grid boundaries.
    if (nb < 0.5 || nb > f32(PS_SEARCH_TAPS) - 0.5) {
        let hc = min(0.5 * rf_floor, 0.95) * texel;
        let zb = z + grazing_pad;
        var chk = 0.0;
        for (var j = 0u; j < 4u; j = j + 1u) {
            let ox = select(-hc, hc, (j & 1u) != 0u);
            let oy = select(-hc, hc, (j & 2u) != 0u);
            let o = vec2<f32>(ox, oy);
            chk = chk + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + o, c, zb + dot(g, o));
        }
        if (nb < 0.5 && chk > 3.996) {
            return 1.0;
        }
        if (nb > f32(PS_SEARCH_TAPS) - 0.5 && chk < 0.004) {
            return 0.0;
        }
    }
    // Blend nearest caster with mean caster distance for spatial stability, and keep the
    // filter radius within the dense coverage of 16 overlapping 2x2 bilinear hardware PCF taps
    // so the penumbra reads as a continuous soft shadow rather than discrete texel blocks.
    var rf = rf_floor;
    if (dz_cnt >= 0.5) {
        let dz = mix(dz_min, dz_sum / dz_cnt, 0.35);
        rf = clamp(0.5 * dz * PS_TAN_DIAMETER / b.z, rf_floor, rf_max);
    }
    let mf = mat2x2<f32>(rot.x, rot.y, -rot.y, rot.x) * (rf * texel);
    var s = 0.0;
    var wsum = 0.0;
    for (var i = 0u; i < PS_FILTER_TAPS; i = i + 1u) {
        let tap = PS_FILTER_DISC[i];
        let o = mf * tap;
        let w = exp(-1.25 * dot(tap, tap));
        s = s + w * textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + o, c, z + grazing_pad + dot(g, o));
        wsum = wsum + w;
    }
    return s / max(wsum, 1e-6);
}

// (`--soft-shadows`) the cascades' visibility through the sun's disc while the
// penumbra runs (look.cascade_bias[c].w the cascade's depth range; never in
// the probe pass). Uses static Interleaved Gradient Noise for a full 360 deg
// spatially-ordered phase turn (no temporal crawl, no horizontal Bayer bands)
// and blends cascade splits smoothly.
fn lk_cascades_soft(c0: i32, world: vec3<f32>, ng: vec3<f32>, vd: f32) -> f32 {
    let cp = frame.view_proj * vec4<f32>(world, 1.0);
    let sp = floor((cp.xy / max(cp.w, 1e-6) * vec2<f32>(0.5, -0.5) + 0.5) * vec2<f32>(textureDimensions(lk_ao)) * 2.0);
    let ign = fract(52.9829189 * fract(dot(sp, vec2<f32>(0.06711056, 0.00583715))));
    let a = ign * 6.2831853;
    let b = look.cascade_bias[c0];
    let graz = 1.0 - lk_smooth(0.02, 0.42, dot(ng, look.key_dir.xyz));
    let nb = b.x + b.z * (1.65 * graz);
    let clip = look.cascade_vp[c0] * vec4<f32>(world + ng * nb, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let z = clip.z + b.y;
    var vis = lk_cascade_soft(c0, uv, z, b, ng, vec2<f32>(cos(a), sin(a)));
    if (vis < 0.0) {
        vis = lk_cascade(c0, world, ng, false);
    }
    if (LK_SHADOW_BLEND && c0 < 2 && lk_lx_on(LX_BIT_CASCADE_BLEND)) {
        let split = look.cascade_split;
        let end = select(split.x, split.y, c0 == 1);
        let start = select(0.0, split.x, c0 == 1);
        let t = lk_smooth(end - (end - start) * LK_CASCADE_BLEND_BAND, end, vd);
        if (t > 0.0) {
            let next = lk_cascade(c0 + 1, world, ng, true);
            if (next >= 0.0) {
                vis = mix(vis, next, t);
            }
        }
    }
    return vis;
}

// (`--soft-shadows`, eo-look `penumbra::resolves`) whether the widest penumbra
// (PS_MAX_SPREAD_M each way) is wider than the blur the tent already draws:
// the cascade's texel (look.cascade_bias[c].z metres) and PS_SUBPIXEL_PX of the
// frame's pixels at view depth vd (look.ao_params.y: 1 / the focal length in
// pixels). Where it is not, the tent draws the same edge without the search.
fn lk_soft_resolves(c: i32, vd: f32) -> bool {
    return PS_MAX_SPREAD_M > max(look.cascade_bias[c].z * PS_TENT_TEXELS, vd * look.ao_params.y * PS_SUBPIXEL_PX);
}

// Sun visibility 0..1 at a world point: the cascade by view depth, the last
// fading out over the shadow fade (cascade_split.w to .z). With
// `--cascade-blend` (LX_BIT_CASCADE_BLEND) a cascade hands over to the next
// over the last LK_CASCADE_BLEND_BAND of its slice (eo-look
// `cascade_blend_weight`) instead of switching at the split; with
// `--far-shadows` the far map (far_shadow.wgsl) takes over in the fade and
// past it. LK_SHADOW_* (look.rs `ShadowLevels`) say which parts a pipeline
// compiles.
// sf:PROP_FAR+
// (`--prop-far-shadow`) the far map's sun visibility where a pipeline compiles
// no far map of its own: the props set it from their vertex shader's lookup
// (props_draw.wgsl `pr_far_sun`); 1 everywhere else, as before.
var<private> lk_far_vertex: f32 = 1.0;
// sf:end
fn lk_shadow_ex(world: vec3<f32>, ng: vec3<f32>, soft: bool) -> f32 {
    var vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    let probe = frame.copy_step.z > 0.5;
    if (probe) {
        vd = distance(world, look.cam_pos.xyz); // probe pass
    }
    let split = look.cascade_split;
    if (look.key_dir.w <= 0.0) {
        return 1.0;
    }
    let far = LK_SHADOW_FAR && lk_far_on();
    if (vd >= split.z || !LK_SHADOW_CASCADES) {
        if (!far) {
// sf:PROP_FAR-
            return 1.0;
// sf:end
// sf:PROP_FAR+
            return mix(1.0, lk_far_vertex, look.key_dir.w);
// sf:end
        }
        return mix(1.0, lk_far_shadow(world, ng), look.key_dir.w);
    }
    var c = 0;
    if (vd > split.x) {
        c = 1;
    }
    if (vd > split.y) {
        c = 2;
    }
    var vis = 0.0;
    // (the agents' module, LK_SUN_PRE, keeps the penumbra's branch uniform: with the
    // resolve test in it Apple's compiler aborted their opaque pipeline again, r2i2)
    // When `SF_RT_SHADOWS` is compiled on, hardware RT shadows replace primary opaque
    // sun visibility in `rt_composite` while CSM only supplies lacy tree foliage (`fol_w`)
    // and distant blockers (> 85 m), where the fast 3x3 hardware PCF tent (`lk_cascade`)
    // matches visually and eliminates 28-tap PCSS register pressure from the RT opaque shader.
    if (soft && SF_SOFT_SHADOWS && LK_SHADOW_SOFT && !SF_RT_SHADOWS && look.cascade_bias[0].w > 0.0 && !probe && (LK_SUN_PRE || lk_soft_resolves(c, vd))) {
        vis = lk_cascades_soft(c, world, ng, vd); // (`--soft-shadows`) the penumbra, one cascade a pixel
    } else {
        vis = lk_cascade(c, world, ng, probe);
        if (vis < 0.0) {
            return 1.0; // the probe pass, outside the cascade's box: unshadowed
        }
        if (LK_SHADOW_BLEND && c < 2 && lk_lx_on(LX_BIT_CASCADE_BLEND)) {
            let end = select(split.x, split.y, c == 1);
            let start = select(0.0, split.x, c == 1);
            let t = lk_smooth(end - (end - start) * LK_CASCADE_BLEND_BAND, end, vd);
            if (t > 0.0) {
                let next = lk_cascade(c + 1, world, ng, true);
                if (next >= 0.0) {
                    vis = vis + (next - vis) * t;
                }
            }
        }
    }
    let fade = lk_smooth(split.w, split.z, vd);
    if (far && fade > 0.0) {
        return mix(1.0, mix(vis, lk_far_shadow(world, ng), fade), look.key_dir.w);
    }
// sf:PROP_FAR-
    return mix(1.0, mix(vis, 1.0, fade), look.key_dir.w);
// sf:end
// sf:PROP_FAR+
    return mix(1.0, mix(vis, lk_far_vertex, fade), look.key_dir.w);
// sf:end
}

fn lk_shadow(world: vec3<f32>, ng: vec3<f32>) -> f32 {
    return lk_shadow_ex(world, ng, true);
}

// Cascade 3x3 tent + far shadow (no 28-tap soft penumbra): used by terrain canopy
// estimators (`nt_turf`, `nt_cover`, `nt_bare`) so `draw-opaque-general` compiles
// one copy of `lk_cascades_soft` instead of four while `look_light` keeps full soft shadows.
fn lk_shadow_tent(world: vec3<f32>, ng: vec3<f32>) -> f32 {
    return lk_shadow_ex(world, ng, false);
}

fn lk_ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    let h = normalize(l + v);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 1e-4);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(v, h), 0.0);
    let a = rough * rough;
    let a2 = a * a;
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / (LK_PI * dd * dd);
    let gv = nl * sqrt(a2 + (1.0 - a2) * nv * nv);
    let gl = nv * sqrt(a2 + (1.0 - a2) * nl * nl);
    let vis = 0.5 / max(gv + gl, 1e-6);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vh, 5.0);
    return f * (vis * d);
}

// Analytic split-sum DFG (three's `DFGApprox`).
fn lk_dfg(nv: f32, rough: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return vec2<f32>(-1.04, 1.04) * a004 + r.zw;
}

// the room behind kit glazing at night (rooms.wgsl), set by the city
// shader before `look_light`: the pane's emission (kit/materials.js emissiveNode).
var<private> rm_emit: vec3<f32>;
// Set by the house vertices that select a local reflection, consumed by enamel and waxed boards.
var<private> room_radiance: vec3<f32>;
var<private> oak_coated: bool;
var<private> oak_coat_radiance: vec3<f32>;
var<private> oak_daylight: vec3<f32>;
var<private> oak_pendant: vec3<f32>;
var<private> room_enclosure: f32;
var<private> room_daylight: f32;
var<private> measured_room: bool;
var<private> room_diffuse: vec3<f32>;
var<private> surface_fixture: vec3<f32>;
var<private> dielectric_scale: f32;

// Site irradiance is set by the fitted garden and exterior plaster receivers.
var<private> front_ambient: vec3<f32>;
var<private> measured_front: f32;
var<private> measured_wall: f32;
var<private> joinery_diffuse: vec4<f32>;
var<private> porch_field: vec3<f32>;
var<private> porch_measured: f32;
// the share of a landmark wall that is glazing (landmarks_surface.wgsl
// `lm_authored3`): its environment reflection takes the glass class.
var<private> lm_glaze: f32;
// the share of a landmark wall's pixel its own relief shades from the key
// light (landmarks_surface.wgsl `lm_authored4`: fins, sunshades and reveals).
var<private> lm_unlit: f32;
// Analytic glasshouse vault reflection fallback set by `lm_conservatory_water` (`ENV_INDOOR_WATER`).
var<private> lm_water_env: vec3<f32>;

// (`--people-shading`, agents_draw.wgsl `pp_person`) what `look_light` found:
// the key's visibility (shadow x clouds x contact; 0 where it did not look)
// and the fog it laid over the point; and how far past the terminator (n.l
// down to minus this) the caller wants the visibility looked up (skin: its
// wrap's tail; 0, everywhere else, as before). Read and set only by the people.
var<private> lk_key_vis: f32;
var<private> lk_fog_out: f32;
var<private> lk_vis_wrap: f32;
// (`--stable-car-shadows`, agents_draw.wgsl `ag_shade`) bypass the previous
// frame's half-resolution screen-space contact shadow raymarch on vehicles so
// moving/bouncing cars do not flicker against stale Halton-jittered depth.
var<private> lk_no_contact_shadow: bool;
// sf:CROWN+
// (`--crown-light`) the share of the key `look_light` lays on the surface's own
// normal: 0 for a far crown, whose sun the far trees add as a volume's
// (hlod_trees.wgsl `ft_crown`, reading `lk_key_vis` and `lk_fog_out` as the
// people do, with `lk_vis_wrap` set so the visibility is always looked up); 1
// everywhere else, as before.
var<private> lk_leaf_sun: f32 = 1.0;
// sf:end

// (`--car-materials`) a car paint's reflection class (agents_draw.wgsl; 0 elsewhere: the surface's own).
var<private> sky_coat_env: f32;

// (`--soft-shadows`) the sun's visibility looked up before the shading
// (LK_SUN_PRE, look.rs `shadow_wgsl`: on only in the agents' module, whose
// fragment sets it first thing, agents_draw.wgsl `ag_shade`). Inside the key's
// branch below, with the cars' materials, the penumbra made Apple's compiler
// abort (an LLVM fatal error in its instruction emission, MTLCompilerService);
// looked up where little else is live it builds.
var<private> lk_sun_pre: f32 = 1.0;

// (`--aaa-buildings`) Per-fragment dual-lobe glazing & skyline facade state, set by
// hlod_draw.wgsl, far_box.wgsl and landmarks_surface.wgsl right before `look_light`
// and reset before `look_light` returns so non-building surfaces stay untouched.
var<private> aaa_bldg_on: bool = false;
var<private> aaa_glass_cov: f32 = 0.0;
var<private> aaa_glass_rough: f32 = 0.09;
var<private> aaa_glass_f0: vec3<f32> = vec3<f32>(0.08);
var<private> aaa_glass_n: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);
var<private> aaa_glass_room: vec3<f32> = vec3<f32>(0.022, 0.026, 0.030);
var<private> aaa_bldg_top_y: f32 = 0.0;
// sf:WINDOW_SUNLIGHT+
// (`--window-sunlight`) Dielectric double-pane F0 override set by draw.wgsl on pure-dielectric windows.
var<private> lk_win_f0: f32 = 0.0;
// sf:end

// sf:AAA_BUILDINGS|UNIFIED_REFLECT+
/// Seamless hemi-octahedral encode matching `sky_clouds.wgsl::vc_hemi_oct_decode`.
fn aaa_hemi_oct_encode(d: vec3<f32>) -> vec2<f32> {
    let du = normalize(vec3<f32>(d.x, max(d.y, 0.004), d.z));
    let p = du.xz / max(abs(du.x) + abs(du.y) + abs(du.z), 1e-5);
    return vec2<f32>(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}

/// Physical sky radiance composited with the live 128^2 5-mip volumetric cloud reflection
/// dome and forward-scattered Mie solar corona along upper-hemisphere direction `dir`.
fn aaa_sky_with_clouds(dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let up = normalize(vec3<f32>(dir.x, max(dir.y, 0.004), dir.z));
    // Subtle horizon lift so skyline glass reflects real mid-sky tone without yanking shaded
    // street-canyon reflections up into bright overhead cumulus blobs.
    let lift = 0.045 * (1.0 - smoothstep(0.0, 0.35, up.y));
    let sky_up = normalize(vec3<f32>(up.x, clamp(up.y + lift * 0.72, 0.035, 0.995), up.z));
    let pw = lk_phys();
    var sky: vec3<f32>;
    if (pw >= 0.999) {
        sky = at_spectral(textureSampleLevel(lk_atmo_view, lk_ao_samp, at_view_uv(sky_up, skyu.atmo.xyz), 0.0).rgb * skyu.atmo4.rgb, 1.0);
    } else {
        sky = lk_sky_sample(sky_up);
        if (pw > 0.0) {
            let phys_s = at_spectral(textureSampleLevel(lk_atmo_view, lk_ao_samp, at_view_uv(sky_up, skyu.atmo.xyz), 0.0).rgb * skyu.atmo4.rgb, 1.0);
            sky = mix(sky, phys_s, pw);
        }
    }
    if ((SF_AAA_CLOUD_REFL || SF_UNIFIED_REFLECT || SF_GLASS_RT) && sky_vol_clouds_on(skyu.cirrus) && sky_on(skyu.flags.x, SKY_CLOUDS) && skyu.cloud0.z > 0.0) {
        // Under `--unified-reflect` / `--glass-rt`, mirror-sharp glass reads mip 0.25 of the 128^2 cloud dome for crisp clouds.
        let mip_min = select(0.65, 0.25, SF_UNIFIED_REFLECT || SF_GLASS_RT);
        let mip = clamp(mip_min + (rough - 0.04) * 5.0, mip_min, 2.8);
        let cl_up = normalize(vec3<f32>(up.x, clamp(up.y + lift * 0.90, 0.055, 0.995), up.z));
        let cr = textureSampleLevel(lk_cloud_refl, lk_ao_samp, aaa_hemi_oct_encode(cl_up), mip);
        let day_c = smoothstep(0.05, 0.24, look.sun.y);
        let sky_deep = sky * mix(vec3<f32>(1.0), vec3<f32>(0.88, 0.95, 1.08), day_c * 0.65);
        let comp = sky_deep * (1.0 - clamp(cr.a, 0.0, 1.0)) + max(cr.rgb, vec3<f32>(0.0)) * 1.04;
        let base_l = lk_luma(sky);
        let comp_l = lk_luma(comp);
        sky = comp * min(1.0, (base_l * 5.5 + 1e-4) / max(comp_l, 1e-6));
    }
    // At night, replace muddy grey-brown sky dome reflections with deep midnight indigo-navy sky
    // (`06a_night_skyline`, `06b_night_street`) so dark glass & upper stone reflect cool blue night air.
    let night_s = smoothstep(0.55, 0.95, skyu.night.z) * (1.0 - smoothstep(-0.08, 0.02, look.sun.y));
    if (night_s > 0.001) {
        let nl_s = max(lk_luma(sky), 0.0018);
        let indigo = mix(vec3<f32>(0.36, 0.54, 1.25), vec3<f32>(0.18, 0.42, 1.55), smoothstep(0.04, 0.45, sky_up.y));
        sky = mix(sky, indigo * (nl_s * 1.15), night_s * 0.85);
    }
    if ((SF_AAA_CLOUD_REFL || SF_UNIFIED_REFLECT || SF_GLASS_RT) && skyu.atmo.y > -0.02) {
        // Subtle broad Mie atmospheric halo + soft golden-hour horizon scatter (no sharp second sun
        // spike that double-counts `g_dir_s` and clips mirror-aligned golden-hour facades to white).
        let cs = max(dot(sky_up, skyu.atmo.xyz), 0.0);
        let beam = clamp(skyu.beam.x, 0.0, 1.0) * smoothstep(-0.02, 0.08, skyu.atmo.y);
        let low_s = smoothstep(0.45, 0.06, look.sun.y) * smoothstep(-0.01, 0.05, look.sun.y);
        let rough_d = 1.0 - clamp(rough * 2.2, 0.0, 0.85);
        let corona = pow(cs, 8.0) * 0.11 * beam * rough_d;
        var mie_add = look.key.xyz * (corona * 0.035);
        if (SF_CINEMATIC_SHADERS && SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
            let cs2 = cs * cs;
            let cs4 = cs2 * cs2;
            let cs16 = cs4 * cs4 * cs4 * cs4;
            let mie_c = mix(vec3<f32>(1.05, 0.99, 0.91), vec3<f32>(1.20, 0.92, 0.62), low_s);
            let fwd_mie = (cs4 * 0.055 + cs16 * 0.09) * beam * rough_d;
            let hz_mie = exp(-max(sky_up.y, 0.0) * 7.2) * cs2 * (0.024 + 0.048 * low_s) * beam;
            mie_add = mie_add + look.key.xyz * mie_c * ((fwd_mie + hz_mie) * 0.032);
        }
        sky = sky + mie_add;
        // At golden hour (`look.sun.y < 0.26`), softly roll off extreme forward-sun horizon Mie
        // aureole radiance so curved/faceted curtain walls (`101 California`, `One Steuart Lane`)
        // reflect natural warm golden-hour sky without harsh orange vertical banding.
        let low_sun = (1.0 - smoothstep(0.10, 0.26, look.sun.y)) * smoothstep(0.0, 0.05, look.sun.y);
        if (low_sun > 0.001 && cs > 0.25) {
            let sky_cap = 0.48 / max(look.key.w, 0.05);
            let sl = lk_luma(sky);
            if (sl > sky_cap) {
                let comp_s = sky_cap * (1.0 + 0.18 * log(sl / sky_cap)) / max(sl, 1e-5);
                sky = mix(sky, sky * comp_s, low_sun * smoothstep(0.25, 0.72, cs));
            }
        }
    }
    return sky;
}

/// Full-sphere building glazing reflection environment: live volumetric clouds + physical sky
/// above the horizon, sunlit Bay water shimmer & urban canyon bounce below, and 5-step citywide
/// heightfield tower-on-tower silhouette reflections (`sf_reflect_occlusion`).
fn aaa_building_env(r: vec3<f32>, rough: f32, world: vec3<f32>, ng: vec3<f32>, allow_tower_refl: bool) -> vec3<f32> {
    let up_dir = normalize(vec3<f32>(r.x, max(r.y, 0.015), r.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let sky_up = aaa_sky_with_clouds(up_dir, rough);
    let r_hz = normalize(r.xz + vec2<f32>(1e-5, 0.0));
    let sun_hz = normalize(look.sun.xz + vec2<f32>(1e-5, 0.0));
    let day_w = smoothstep(-0.02, 0.10, look.sun.y);
    let night_w = clamp(look.rooms_env.x, 0.0, 1.0) * (1.0 - day_w);
    let bay_view = smoothstep(-2600.0, 350.0, world.x) * smoothstep(-0.25, 0.55, r_hz.x * 0.85 - r_hz.y * 0.52);
    var env_col = sky_up;
    if (r.y < 0.03) {
        let f_water = 0.10 + 0.82 * pow(1.0 - clamp(-r.y, 0.0, 1.0), 2.6);
        let bay_sun = pow(max(dot(r_hz, sun_hz), 0.0), 6.0) * smoothstep(-0.65, -0.02, r.y) * max(look.sun.y, 0.02) * clamp(skyu.beam.x, 0.0, 1.0) * day_w;
        let water_col = sky_up * (f_water * vec3<f32>(0.70, 0.85, 1.00))
            + vec3<f32>(0.032, 0.082, 0.128) * lk_luma(sky_up)
            + look.key.xyz * (0.075 * bay_sun);
        let opp_lit = smoothstep(-0.3, 0.85, -dot(r_hz, sun_hz));
        let city_tint = mix(vec3<f32>(0.10, 0.14, 0.20), vec3<f32>(0.44, 0.38, 0.30), opp_lit * day_w);
        var city_col = sky_up * city_tint * (0.58 + 0.42 * smoothstep(-0.7, 0.0, r.y));
        if (night_w > 0.01) {
            let hz_band = exp(-abs(r.y) * 9.0) * (0.45 + 0.55 * smoothstep(20.0, 180.0, world.y));
            let glow_col = mix(vec3<f32>(1.0, 0.68, 0.36), vec3<f32>(0.55, 0.72, 1.0), bay_view * 0.45);
            city_col = city_col + glow_col * (skyu.bloom_w2.z * 0.85 * hz_band * night_w);
        }
        let lower = mix(city_col, water_col, bay_view);
        env_col = mix(lower, sky_up, smoothstep(-0.04, 0.03, r.y));
    }
    // Skip heightfield ray-march only for steep upward rays (> 46 deg), negligible glass weight, or
    // waterfront rays reflecting straight east over open Bay water so narrow downtown canyons
    // (e.g. California St) actually reflect tall opposing skyscrapers across the street.
    if (allow_tower_refl && (SF_AAA_SKYLINE_FIELD || SF_UNIFIED_REFLECT || SF_GLASS_RT) && sf_field_on() && r.y < 0.72 && bay_view < 0.72) {
        // Reflect actual neighboring skyscraper silhouettes from the citywide 2.5D heightfield so
        // downtown curtain walls show crisp dark/sunlit neighbor facades slicing across bright clouds.
        let ro = sf_reflect_occlusion(world, ng, r);
        if (ro.x > 0.01) {
            let face_sun = smoothstep(-0.22, 0.72, dot(-r_hz, sun_hz)) * day_w * clamp(skyu.beam.x, 0.0, 1.0);
            let sky_l = lk_luma(sky_up);
            let dark_bldg = vec3<f32>(0.020, 0.036, 0.068) * sky_l + sky_up * (0.036 + 0.085 * ro.y);
            let warm_bldg = look.key.xyz * vec3<f32>(0.185, 0.160, 0.132) * (0.28 + 0.72 * ro.y) * face_sun;
            var bldg_refl = dark_bldg + warm_bldg;
            if (night_w > 0.01) {
                let win_h = fract(sin(dot(floor(r.xz * 28.0 + r.y * 20.0), vec2<f32>(12.9898, 78.233))) * 43758.5453);
                let win_col = mix(vec3<f32>(1.05, 0.68, 0.30), vec3<f32>(0.68, 0.90, 1.22), step(0.48, fract(win_h * 7.3)));
                bldg_refl = bldg_refl + win_col * (skyu.bloom_w2.z * 0.28 * (0.25 + 0.75 * win_h) * night_w);
            }
            let refl_w = ro.x * mix(0.94, 0.72, smoothstep(0.02, 0.18, rough));
            env_col = mix(env_col, bldg_refl, refl_w);
        }
    }
    return env_col;
}
// sf:end
// sf:UNIFIED_REFLECT+
const REFL_NONE: u32 = 0u;
const REFL_GLOSSY: u32 = 1u;
const REFL_MIRROR: u32 = 2u;

/// Universal reflector classification derived from continuous physical surface properties
/// (windows, clearcoat, wet surfaces, bare metals, glossy stone) without consuming occupied flag bits.
fn lk_refl_class(rough: f32, metal: f32, glass: bool, coat_on: bool, wet_w: f32, env: i32) -> u32 {
    if (glass || coat_on || env == ENV_WET_FILM || env == ENV_PARK_LAKE || env == ENV_INDOOR_WATER || wet_w > 0.35 || (rough <= 0.14 && (metal >= 0.45 || rough <= 0.09))) {
        return REFL_MIRROR;
    }
    if (rough <= 0.34 || metal >= 0.35 || wet_w > 0.08) {
        return REFL_GLOSSY;
    }
    return REFL_NONE;
}

/// (`--unified-reflect`) Shared off-screen reflection resolver for every tagged reflective material:
/// physical sky + live volumetric clouds + citywide 2.5D skyline silhouettes, blended with crisp
/// local probe geometry where the probe sees real nearby buildings/street instead of stale sky.
fn lk_unified_env(r: vec3<f32>, rough: f32, world: vec3<f32>, ng: vec3<f32>, probe_rad: vec3<f32>, has_probe: bool, glass: bool) -> vec3<f32> {
    let allow_tr = rough <= 0.28 && (!SF_GLASS_RT || length(world - look.cam_pos.xyz) < 420.0);
    var live_env = aaa_building_env(r, rough, world, ng, allow_tr);
    if (has_probe) {
        let j_sky = lk_sky_sample(r);
        let jl = max(lk_luma(j_sky), 1e-4);
        let rl = lk_luma(probe_rad);
        let match_sky = smoothstep(0.45, 0.80, min(rl, jl) / max(max(rl, jl), 1e-5));
        let pw = lk_phys();
        let pl = max(lk_luma(live_env), 1e-4);
        let preetham_sky = smoothstep(1.20, 2.40, jl / pl) * smoothstep(0.25, 0.75, rl / jl) * pw;
        let sky_like = max(max(match_sky, preetham_sky) * smoothstep(-0.08, 0.08, r.y), smoothstep(0.24, 0.50, r.y));
        let geom_w = (1.0 - sky_like) * select(0.65, 0.52, glass);
        live_env = mix(live_env, probe_rad, geom_w);
    }
    return live_env;
}
// sf:end

// Whether this pipeline can shade glass (`F_GLASS`), clearcoat (`sky_coat`), or
// wet-street light streaks (`sky_streak_w` / `sky_cine_streaks`). `look.rs` folds
// dead axes to `false` per specialized city class so Metal drops unreachable
// `pg_reflect`, `fa_glazing`, `sky_cine_streaks`, and per-light clearcoat GGX code.
const LK_GLASS_COAT: bool = true;
const LK_GLASS: bool = true;
const LK_COAT: bool = true;
const LK_STREAKS: bool = true;
// sf:INTERIOR_PBR+

/// (`--interior-pbr`) The walkable market's enclosure weight (look.rs `InteriorEnclosure`, its
/// lanes of the look uniform): 0 outside its ground floor (the walks, the piers, the upper
/// storeys), from 0.35 just behind the Howard Street and 2nd Street glass (more daylight
/// through the open doors round x = 12) to 1 deep in the store.
fn lk_sm_enclosure(world: vec3<f32>) -> f32 {
    if (look.hemi_ground.w < 0.5) {
        return 0.0;
    }
    let floor_y = look.house_sky.w;
    let ceil_y = look.fog.w;
    if (world.y < floor_y - 0.25 || world.y > ceil_y + 0.05) {
        return 0.0;
    }
    let d = world.xz - look.house_sky.yz;
    let lx = dot(d, look.field.zw);
    let lz = dot(d, vec2<f32>(look.rim_dir.w, look.rim.w));
    if (lx < 0.0 || lx > 24.0 || lz < 0.0 || lz > 24.0) {
        return 0.0;
    }
    let in_y = smoothstep(floor_y - 0.25, floor_y - 0.02, world.y)
             * (1.0 - smoothstep(ceil_y - 0.12, ceil_y + 0.04, world.y));
    let in_box = smoothstep(0.0, 0.22, lx) * (1.0 - smoothstep(23.75, 24.0, lx))
               * smoothstep(0.0, 0.22, lz) * (1.0 - smoothstep(23.75, 24.0, lz));
    if (in_y * in_box <= 1e-4) {
        return 0.0;
    }
    let door_w = 1.0 - smoothstep(1.4, 2.6, abs(lx - 12.0));
    let z_reach = mix(2.9, 3.8, door_w);
    let depth_z = smoothstep(0.15, z_reach, lz);
    let depth_x = smoothstep(0.15, 2.7, lx);
    return in_y * in_box * mix(0.35, 1.0, depth_z * depth_x);
}

/// (`--interior-pbr`) The store's own reflection environment (floor, walls, the lit ceiling)
/// in place of the outdoor sky's, at the indoor level `sm_base`.
fn lk_sm_env_rad(r: vec3<f32>, sm_base: f32) -> vec3<f32> {
    let up = smoothstep(-0.15, 0.45, r.y);
    let ceil_hi = smoothstep(0.25, 0.85, r.y);
    let floor_col = vec3<f32>(0.65, 0.63, 0.60) * 0.34;
    let wall_col = vec3<f32>(0.53, 0.52, 0.50) * 0.44;
    let ceil_col = vec3<f32>(0.96, 0.94, 0.90) * 0.70;
    return mix(mix(floor_col, wall_col, up), ceil_col, ceil_hi) * sm_base;
}
// sf:end

fn lk_cloud_t(world: vec3<f32>, cached: ptr<function, f32>) -> f32 {
    if (*cached < 0.0) {
        *cached = sky_cloud_transmittance(world);
    }
    return *cached;
}

fn look_light(s_in: Surface, m: Material, v: vec3<f32>, world: vec3<f32>, ng: vec3<f32>, object: u32) -> vec4<f32> {
    var s = s_in; // sky
// sf:INTERIOR_PBR-
    if ((m.flags & F_GLASS) == 0u && s.env <= 0 && (!SF_HOUSE || room_enclosure < 0.5)) { // (not inside the house's rooms)
// sf:INTERIOR_PBR+
    // (`--interior-pbr`) the market's enclosure weight (0 outside it)
    var sm_enc = 0.0;
    if (LK_INTERIOR_PBR) {
        sm_enc = lk_sm_enclosure(world);
    }
    if ((m.flags & F_GLASS) == 0u && s.env <= 0 && (!SF_HOUSE || room_enclosure < 0.5) && (!LK_INTERIOR_PBR || sm_enc < 0.5)) { // (not inside the house's rooms or the market)
// sf:end
        sky_wet_generic_at(&s, ng, world, object != 0u); // roofs, ground, walls, bodies in the rain (the street wets itself)
    }
// sf:AAA_BUILDINGS+
    var dry_flat_roof = false;
// sf:AAA_BUILDINGS&!UV0_MAPS+
    if (SF_AAA_BRDF && skyu.wet.x < 0.02 && ng.y > 0.65 && s.env <= 0 && (!SF_HOUSE || (objects[object].kind & 0xfffffe00u) == 0u)) {
// sf:AAA_BUILDINGS&UV0_MAPS+
    // (`--supermarket`, `--park-aaa-assets`) not on a UV0-mapped surface: market goods and park heroes are no roof
    if (SF_AAA_BRDF && skyu.wet.x < 0.02 && ng.y > 0.65 && s.env <= 0 && (!SF_HOUSE || (objects[object].kind & 0xfffffe00u) == 0u) && (m.flags & F_UV0_MAPS) == 0u) {
// sf:AAA_BUILDINGS+
        let rk = objects[object].kind & 255u;
        if (rk == 0u || rk == 4u || rk == 5u || rk == 9u || rk == 10u) {
            if ((m.flags & F_GLASS) == 0u) {
                if (s.metal < 0.25) {
                    // Dry rough tar-and-gravel / cap-sheet / concrete flat roofs: authentic matte
                    // mineral roughness (0.90) + low micro-cavity Fresnel F0 (0.014 below), plus
                    // neutralization of NAIP aerial-shadow blue casts so dark charcoal roofs never
                    // read as glossy blue sky-mirror pools (`05a_hills_vista`).
                    s.rough = max(s.rough, 0.90);
                    dry_flat_roof = true;
                    if (ng.y > 0.85) {
                        let rl = lk_luma(s.albedo);
                        let rg_max = max(s.albedo.r, s.albedo.g);
                        if (s.albedo.b > rg_max * 1.03) {
                            let blue_cast = smoothstep(1.03, 1.18, s.albedo.b / max(rg_max, 1e-4));
                            s.albedo = mix(s.albedo, vec3<f32>(rl) * vec3<f32>(1.03, 1.00, 0.94), blue_cast * 0.88);
                        }
                        if (rl < 0.048) {
                            let lift_t = smoothstep(0.048, 0.012, rl);
                            s.albedo = mix(s.albedo, max(s.albedo, vec3<f32>(0.048, 0.046, 0.042)), lift_t * 0.72);
                        }
                    }
                } else {
                    s.rough = max(s.rough, 0.64);
                }
// sf:AAA_BUILDINGS&!SUPERMARKET+
            } else if (ng.y > 0.82 && (rk == 4u || rk == 5u)) {
// sf:AAA_BUILDINGS&SUPERMARKET+
            // (`--supermarket`) the kit's glazing (textured) only: not the market's untextured
            // blended display glass and bottles (no other model's glass is blended and untextured)
            } else if (ng.y > 0.82 && (rk == 4u || rk == 5u) && ((m.flags & F_TEXTURED) != 0u || (m.flags & F_BLEND) == 0u)) {
// sf:AAA_BUILDINGS+
                // Dusty horizontal roof skylights / flat roof glazing: strictly above SSR threshold.
                s.rough = max(s.rough, 0.56);
            }
        }
    }
// sf:end
// sf:TAA_POLISH+
    if ((u32(look.fog_color.w + 0.5) & 1u) != 0u && lk_spec_aa_var > 0.0) {
        s.rough = lk_spec_aa_rough(s.rough, lk_spec_aa_var);
    }
// sf:end
    let n = s.n;
    let rough = s.rough;
// sf:INTERIOR_PBR-
    let diffuse = s.albedo * (1.0 - s.metal);
// sf:INTERIOR_PBR+
    var diffuse = s.albedo * (1.0 - s.metal);
// sf:end
    var f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF && dry_flat_roof) {
        f0 = vec3<f32>(0.014);
    }
// sf:end
    if (SF_HOUSE && dielectric_scale > 0.0) {
        f0 = mix(vec3<f32>(0.04 * dielectric_scale), s.albedo, s.metal); // (the house's fitted cloth and oiled boards)
    }
    let lake = SF_PARK_MATERIALS && s.env == ENV_PARK_LAKE;
    let indoor_water = s.env == ENV_INDOOR_WATER;
    let is_water = lake || indoor_water;
    if (is_water) { f0 = vec3<f32>(select(0.0204, 0.048, indoor_water)); } // air / freshwater Fresnel (mirrored calm indoor pools)
    let glass = LK_GLASS_COAT && LK_GLASS && (m.flags & F_GLASS) != 0u;
// sf:WINDOW_SUNLIGHT+
    if ((SF_WINDOW_SUNLIGHT || SF_GLASS_RT) && glass && lk_win_f0 > 0.0) {
        f0 = vec3<f32>(lk_win_f0);
    }
// sf:end
// sf:INTERIOR_PBR+
    if (LK_INTERIOR_PBR && sm_enc > 0.05 && glass && (m.flags & F_BLEND) != 0u) {
        // (`--interior-pbr`) a PET or glass bottle's wall thickness: darker and more saturated
        // towards its silhouette (Beer-Lambert), the reflection a clean F0 0.04.
        let rim_t = pow(1.0 - max(dot(n, v), 1e-4), 2.2);
        let body_tint = pow(max(s.albedo, vec3<f32>(0.02)), vec3<f32>(1.0 + 0.95 * rim_t));
        diffuse = body_tint * (1.0 - s.metal) * mix(1.0, 0.36, rim_t);
        f0 = vec3<f32>(0.04);
    }
// sf:end
    // envMapIntensity class: glass, roads and the street surface (asphalt),
    // terrain (sidewalk), else painted facade.
    let kind = objects[object].kind & 255u;
    var cls = look.env_class.x;
    if (glass) {
        cls = look.env_class.y;
    } else if (s.env == ENV_ASPHALT) {
        cls = look.env_class.z;
    } else if (s.env == ENV_SIDEWALK) {
        cls = look.env_class.w;
    } else if (s.env == ENV_PAINTED_METAL) {
        cls = ST_ENV_PAINTED_METAL;
    } else if (s.env == ENV_SUBMERGED) {
        cls = 0.0;
    } else if (s.env == ENV_WET_FILM) {
        cls = 0.65 / max(look.ambient.w, 1e-3); // env_i 0.65 (at 1 the film reads as standing water)
    } else if (kind == 2u || kind == 6u || kind == 7u) {
        cls = look.env_class.z;
    } else if (kind == 1u) {
        cls = look.env_class.w;
    }
    // the rig's envMapIntensity classes stand in for the light a probe delivered; the
    // physical daylight's environment is the light itself, at its own intensity
    // (landmark glazing, landmarks_surface.wgsl `lm_glaze`: the glass class; `--wet-surfaces`: the water's environment whole)
    let env_i = sky_w2_env(mix(look.ambient.w * mix(cls, look.env_class.y, clamp(lm_glaze, 0.0, 1.0)), 1.0, lk_phys()));
    // (`--car-materials`) a car's paint: its reflections (the base's and the
    // lacquer's) at their own class (agents_draw.wgsl sets `sky_coat_env`; 0
    // elsewhere), the diffuse at the surface's; wet (`--wet-surfaces`), the
    // water's environment whole as on any other surface.
    var env_s = env_i;
    if (SF_CAR_MATERIALS && sky_coat_env > 0.0) {
        env_s = sky_w2_env(mix(look.ambient.w * sky_coat_env, 1.0, lk_phys()));
    }

    // Key light with its shadow.
    let l = look.key_dir.xyz;
    let nl = max(dot(n, l), 0.0);
    let ngl = dot(ng, l);
    var key = vec3<f32>(0.0);
    // Cached cloud transmittance at `world` so key, ground bounce and skyline bounce
    // never perform duplicate cloud-shadow map fetches for the same fragment.
    var cloud_t = -1.0;
// sf:WEATHER_FX_FLOOR+
    // Cinematic warm golden-sun directional energy scaling (noon crisp gold -> golden-hour amber),
    // applied identically to `key` and `lk_key_unsh` so cascaded and RT shadows stay 1:1 matched.
    // Compiled into near city pipelines only (`WEATHER_FX_FLOOR`), leaving `agent-opaque`,
    // `prop-opaque`/`prop-cutout`, and far-layer shaders at baseline Apple Metal IR complexity.
    var lk_out_w = 1.0;
// sf:WEATHER_FX_FLOOR&INTERIOR_PBR+
    lk_out_w = 1.0 - sm_enc;
// sf:WEATHER_FX_FLOOR+
    let cine_on = SF_CINEMATIC_SHADERS && SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC) && frame.copy_step.z < 0.5;
    let cine_day = select(0.0, smoothstep(0.02, 0.16, look.sun.y) * (1.0 - clamp(look.wx.x, 0.0, 1.0) * 0.85) * lk_out_w, cine_on && s.env != ENV_SUBMERGED && !(SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0 || measured_wall > 0.0)));
    let cine_low_sun = smoothstep(0.46, 0.07, look.sun.y);
    let lk_sun_col = look.key.xyz * mix(vec3<f32>(1.0), mix(vec3<f32>(1.105, 1.065, 0.980), vec3<f32>(1.260, 1.100, 0.865), cine_low_sun), cine_day);
    var lk_sun_vis_c = 0.0;
// sf:end
// sf:WEATHER_FX_FLOOR-
    let lk_sun_col = look.key.xyz;
// sf:end
// sf:RT_SHADOWS+
    var lk_key_unsh = vec3<f32>(0.0);
    var lk_sun_vis = 1.0;
// sf:end
    if (nl > -lk_vis_wrap && ngl > -0.05 - lk_vis_wrap) {
        var sun_vis = lk_sun_pre;
        if (!LK_SUN_PRE) {
            sun_vis = lk_shadow(world, ng);
        }
        cloud_t = sky_cloud_transmittance(world);
        var contact_vis = 1.0;
        if (!lk_no_contact_shadow) {
            contact_vis = sky_contact_shadow(world, ng);
        }
        let kv = vec3<f32>(sun_vis, cloud_t, contact_vis);
        // Smooth geometric horizon terminator: prevents normal-mapped back-faces
        // and near-parallel grazing faces from flashing stretched shadow texels.
        var g_term = 1.0;
        if (lk_vis_wrap <= 0.0) {
            g_term = lk_smooth(0.0, 0.10, ngl);
        }
        key = lk_sun_col * max(nl, 0.0) * g_term * kv.x * kv.y * kv.z * lm_key_vis * (1.0 - lm_unlit); // cloud and contact shadows (and a bridge deck's, a landmark's relief: landmarks_surface.wgsl)
// sf:RT_SHADOWS+
        lk_key_unsh = lk_sun_col * max(nl, 0.0) * g_term * kv.y * lm_key_vis * (1.0 - lm_unlit);
        lk_sun_vis = kv.x * kv.z;
// sf:end
// sf:SHADE_FIX&RT_SHADOWS+
        // (`--shade-fix`, shade_fix.rs) the traced pass draws the contact-scale shadows: the raster floor
        // the composite clamps to is the shadow map alone (the screen-space contact term's halo behind a
        // walker's legs would otherwise stay as a ghost beside the traced shadow).
        key = lk_key_unsh * kv.x;
        lk_sun_vis = kv.x;
// sf:end
        lk_key_vis = kv.x * kv.y * kv.z; // (`--people-shading`)
// sf:WEATHER_FX_FLOOR+
        lk_sun_vis_c = lk_key_vis * lm_key_vis * (1.0 - lm_unlit);
// sf:end
// sf:CROWN+
        key = key * lk_leaf_sun; // (`--crown-light`)
// sf:CROWN&RT_SHADOWS+
        lk_key_unsh = lk_key_unsh * lk_leaf_sun;
// sf:end
        if (SF_STREET_PBR) {
            key = key * sp_sun_vis; // (`--street-pbr`, street_pbr.wgsl) the paving's own relief over the key
// sf:RT_SHADOWS+
            lk_key_unsh = lk_key_unsh * sp_sun_vis;
// sf:end
        }
// sf:FAR_CITY-
        if (SF_FAR_RELIEF || SF_WINDOW_DEPTH) {
// sf:FAR_CITY+
        if (SF_FAR_RELIEF || SF_WINDOW_DEPTH || SF_FAR_CITY) { // (`--far-city`, hlod_draw.wgsl `fc_sun`) the far canyons' shade
// sf:end
            key = key * fr_sun_vis; // (`--far-relief`, hlod_draw.wgsl) the far layer's relief over the key; (`--window-depth`, rooms.wgsl) a kit pane's reveal
// sf:RT_SHADOWS+
            lk_key_unsh = lk_key_unsh * fr_sun_vis;
// sf:end
        }
// sf:AAA_BUILDINGS+
        if (aaa_bldg_on && SF_AAA_SKYLINE_FIELD && sf_field_on() && kv.x > 0.02 && nl > 0.01 && dot(ng, l) > 0.02) {
            // Distant 0.12-10 km tower-on-tower soft sun shadows from the max-pooled skyline heightfield
            // (skipped on already-shadowed and backlit faces to avoid redundant heightfield raymarches).
            let sf_d = length(world - look.cam_pos.xyz);
            let sf_w = smoothstep(110.0, 220.0, sf_d);
            if (sf_w > 0.001) {
// sf:AAA_BUILDINGS&!RT_SHADOWS+
                key = key * mix(1.0, sf_sun_shadow(world, ng, l), sf_w);
// sf:AAA_BUILDINGS&RT_SHADOWS+
                let sf_s = mix(1.0, sf_sun_shadow(world, ng, l), sf_w);
                key = key * sf_s;
                lk_sun_vis = lk_sun_vis * sf_s;
// sf:AAA_BUILDINGS+
            }
        }
// sf:end
    }
    var direct_d = key * diffuse / LK_PI;
// sf:RT_SHADOWS-
    var direct_s = key * lk_ggx(n, v, l, f0, rough);
// sf:RT_SHADOWS+
    let lk_sun_ggx = lk_ggx(n, v, l, f0, rough);
    var direct_s = key * lk_sun_ggx;
    var lk_sun_u = lk_key_unsh * (diffuse / LK_PI + lk_sun_ggx);
// sf:end
    // Rim (no shadow).
    let rl = look.rim_dir.xyz;
    let rnl = max(dot(n, rl), 0.0);
    var rim = look.rim.xyz * rnl * lm_rim_vis; // (a bridge's night: landmarks_surface.wgsl)
    if (SF_HOUSE && (room_enclosure > 0.0 || measured_wall > 0.0)) {
        rim = rim * (1.0 - room_enclosure) * (1.0 - measured_wall); // (the house's enclosed and measured surfaces)
    }
// sf:INTERIOR_PBR+
    if (LK_INTERIOR_PBR && sm_enc > 0.0) {
        rim = rim * (1.0 - sm_enc); // (`--interior-pbr`) no outdoor rim light inside the market
    }
// sf:end
// sf:GARAGE_LIGHTS+
    // (`--garage-lights`, `--no-garage-enclosure` off) evaluate covered-storey enclosure once
    // as a single scalar (`1.0` outdoors or off, `0.012..0.55` inside a covered deck), keeping
    // `look_light` branch-free and well inside Apple Metal's IR limit on `agent-opaque`.
    let gl_e = select(select(1.0, mix(1.0, 0.16, clamp(look.lx[17].w, 0.0, 1.0)), GL_ENCLOSURE_EYE), gl_enclosure(world), GL_ENCLOSURE);
    gl_e_last = gl_e;
    rim = rim * gl_e;
// sf:end
    direct_d = direct_d + rim * diffuse / LK_PI;
// sf:WEATHER_FX_FLOOR+
    var rim_spec_w = select(1.0, 0.0, is_water || s.env == ENV_WET_FILM || s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR); // the rig's rim light draws no false sun in a water film
    if (sky_weather_fx_on(skyu.cirrus) && skyu.wet.x > 0.05 && ng.y > 0.92) {
        // Suppress the rig's synthetic rim-light glare on glossy rain puddles so storm puddles reflect the sky instead of a false white sun.
        rim_spec_w = rim_spec_w * (1.0 - smoothstep(0.32, 0.06, rough) * skyu.wet.x);
    }
    direct_s = direct_s + rim * lk_ggx(n, v, rl, f0, rough) * rim_spec_w;
// sf:end
// sf:WEATHER_FX_FLOOR-
    direct_s = direct_s + rim * lk_ggx(n, v, rl, f0, rough) * select(1.0, 0.0, is_water || s.env == ENV_WET_FILM || s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR); // the rig's rim light draws no false sun in a water film
// sf:end

    // Indirect diffuse.
    let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
    var env_e = lk_sh(n);
    // the probe grid (`--probe-grid`, probe_grid.wgsl): the two probes round
    // the point by distance and presence, in the single probe's place (never
    // inside the probe pass).
    let pg = pg_live() && frame.copy_step.z < 0.5;
    var pgs = PgSel(vec4<f32>(0.0), vec4<f32>(0.0), 0u, 0.0, 0.0);
    if (pg) {
        pgs = pg_select(world);
    }
    if (fa_probe_on() && (fa_run() & 16u) != 0u) {
        env_e = fa_probe_irradiance(n); // the bound scene probe's diffuse
    } else if (pg && pgs.cover > 0.0 && (fa_run() & 16u) != 0u) {
        env_e = mix(env_e, pg_irradiance(pgs, n), pgs.cover); // the grid's diffuse (`--probe-yield`)
    }
    var irr = hemi + look.ambient.xyz + env_e * env_i;
    // the ambient volume (`--ambient-volume`, ambient.wgsl): the sky terms
    // by the large-scale sky visibility round the normal.
    let amb = amb_on();
    var av = AMB_OPEN;
    if (amb) {
        av = amb_sample_ground(world, ng, n);
        irr = amb_irradiance(av, n, env_e * env_i);
        // the ground bounce (`--ground-bounce`, ambient.wgsl): light from the
        // sunlit open ground below (look.lx[0].yzw, zero while off or at night).
        if (AMB_SHADER_LEVELS > 0u) {
            if (n.y < 0.9999 && any(look.lx[0].yzw > vec3<f32>(0.0))) {
                let ag = amb_ground(world, ng);
                if (ag.w > 0.0) { irr += amb_bounce(ag, n, lk_cloud_t(world, &cloud_t)); }
            }
        }
    }
// sf:GARAGE_LIGHTS+
    // (`--garage-lights`, `--no-garage-enclosure` off) inside a covered garage storey (`gl_e < 0.99`),
    // outdoor daylight enters laterally through the open perimeter bays, mixing horizon sky
    // (`look.lx[17].xyz`, precomputed from `hemi_sky + env_sh` so `--phys-sky` stays full-scale)
    // and sunlit street bounce (`look.lx[22].xyz`): upward decks see the bright perimeter band
    // directly while downward soffits see only secondary bounce off the deck.
    let gl_open_sky = look.lx[17].xyz * 0.54 + look.lx[22].xyz * 0.46;
    irr = mix(irr, gl_open_sky * (gl_e * mix(0.24, 1.0, clamp(n.y * 0.5 + 0.5, 0.0, 1.0))), select(0.0, 1.0, GL_ENCLOSURE && gl_e < 0.99));
// sf:end
    // the playable house (`--house-*`, SF_HOUSE): inside, the room's daylight transfer
    // or its measured irradiance; outside, the measured site irradiance.
    let indoor_field = (0.30 + 0.70 * sqrt(room_daylight)) * vec3<f32>(1.0, 0.92, 0.80);
    if (SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0)) {
        irr = select(irr * mix(vec3<f32>(1.0), indoor_field, room_enclosure), room_diffuse * LK_PI, measured_room);
        irr = mix(irr, front_ambient, measured_front);
    }
// sf:INTERIOR_PBR+
    // (`--interior-pbr`) inside the market no sky dome through the ceiling slab: its own light
    // bounced off the cream floor and walls, warm by the doors and the glass.
    var sm_base = 0.0;
    if (LK_INTERIOR_PBR && sm_enc > 0.0) {
        sm_base = max(lk_luma(irr) * 0.18, 0.030 / max(look.key.w, 0.25));
        let sm_bounce = mix(vec3<f32>(0.99, 0.96, 0.91), vec3<f32>(1.03, 1.01, 0.97), n.y * 0.5 + 0.5) * sm_base;
        irr = mix(irr, sm_bounce, sm_enc);
    }
// sf:end
    let nv = max(dot(n, v), 1e-4);
    let dfg = lk_dfg(nv, rough);
    let fss = f0 * dfg.x + vec3<f32>(dfg.y);
    // the scene-scale occlusion and bounce (previous frame).
    var ao4 = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (frame.copy_step.z < 0.5 && !(SF_HOUSE && measured_room)) {
        ao4 = ao_fetch(world); // no screen-space AO inside the probe pass (nor in the house's measured rooms: their bake holds it)
        if (SF_HOUSE && measured_front > 0.0) {
            ao4 = vec4<f32>(ao4.rgb * (1.0 - measured_front), ao4.a); // (the house's measured site carries its share of the bounce)
        }
    }
    let ao_vis = ao_multi_bounce(ao4.a);
    // The measured room contains the furniture and walls. Its vertex contact
    // term resolves folds below the probe spacing; the broad screen-space
    // visibility would darken that same lighting a second time.
    var ao = s.ao * ao_vis;
    if (SF_HOUSE && (measured_room || measured_front > 0.0 || measured_wall > 0.0)) {
        ao = mix(s.ao * select(mix(ao_vis, 1., measured_front), 1., measured_room), 1., measured_wall);
    }
    // (`--ao-albedo`) the multi-bounce at the surface's own albedo on the indirect diffuse.
    var ao_d = vec3<f32>(ao);
    if (SF_AO_ALBEDO && ao_run(2u) && !(SF_HOUSE && (measured_room || measured_front > 0.0 || measured_wall > 0.0))) {
        ao_d = s.ao * ao_multi_bounce_albedo(ao4.a, diffuse);
    }
    var indirect_d = irr * diffuse / LK_PI * (vec3<f32>(1.0) - fss) * ao_d;
// sf:AAA_BUILDINGS+
// sf:AAA_BUILDINGS&!INTERIOR_PBR+
    if (SF_AAA_BRDF && !(SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0 || measured_wall > 0.0)) && s.env != ENV_SUBMERGED) {
// sf:AAA_BUILDINGS&INTERIOR_PBR+
    if (SF_AAA_BRDF && sm_enc < 0.99 && !(SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0 || measured_wall > 0.0)) && s.env != ENV_SUBMERGED) {
        let out_w = 1.0 - sm_enc; // (`--interior-pbr`) the outdoor sky's share: none deep in the market
// sf:AAA_BUILDINGS+
        // Photographic warm-sun vs cool-azure-skylight shadow separation & shadow-crush rescue:
        // prevents ambient volume + SSAO from double-crushing urban courtyards & canyons into
        // muddy dark brown/black (`04`, `05a`, `05b`) while keeping tight contact crevices crisp.
// sf:AAA_BUILDINGS&!INTERIOR_PBR+
        var day_cool = smoothstep(0.03, 0.18, look.sun.y) * (1.0 - clamp(look.wx.x, 0.0, 1.0) * 0.75);
// sf:AAA_BUILDINGS&INTERIOR_PBR+
        var day_cool = smoothstep(0.03, 0.18, look.sun.y) * (1.0 - clamp(look.wx.x, 0.0, 1.0) * 0.75) * out_w;
// sf:AAA_BUILDINGS&GARAGE_LIGHTS+
        day_cool = day_cool * gl_e; // no unshadowed outdoor sky fill through garage slabs
// sf:AAA_BUILDINGS+
        // (`--shade-fill`, `SF_AAA_SHADE_FILL`; look.rs `AAA_SHADE_FILL`)
        if (SF_AAA_SHADE_FILL && day_cool > 0.001) {
            let sun_hit = smoothstep(0.0, 0.28, lk_luma(key) / max(lk_luma(look.key.xyz), 1e-4));
            let in_shade = 1.0 - sun_hit;
            let up_sky = 0.42 + 0.58 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
            let sky_ref = max(lk_luma(look.hemi_sky.xyz + lk_sh(vec3<f32>(0.0, 1.0, 0.0)) * env_i), 0.05);
            let azure_col = vec3<f32>(0.78, 0.93, 1.18);
            // Lift crushed deep shadows softly while preserving crisp contact occlusion (`ao < 0.22`),
            // keeping dry charcoal flat roofs (`dry_flat_roof`) & horizontal asphalt/sidewalks neutral
            // slate rather than over-tinted steel blue (`04_fidi_canyon_street`, `05a_hills_vista`).
            let horiz_w = select(1.0, 0.38, ng.y > 0.72);
            let roof_cool_w = select(horiz_w, 0.20, dry_flat_roof);
            let wall_gain = select(0.185, 0.115, ng.y > 0.72);
            let ao_lift = mix(select(0.36, 0.28, ng.y > 0.72), 1.0, smoothstep(0.05, 0.52, ao_vis)) * s.ao;
            let shade_fill = mix(vec3<f32>(1.0), azure_col, roof_cool_w) * (sky_ref * wall_gain * up_sky * in_shade * day_cool * select(1.0, 0.35, dry_flat_roof)) * (diffuse / LK_PI) * (vec3<f32>(1.0) - fss) * ao_lift;
            // Subtle cool-sky chromaticity cleanup on shaded walls so stone/stucco/clapboard avoids muddy khaki or crushed black (`04`, `05a`, `09`).
            indirect_d = mix(indirect_d, indirect_d * vec3<f32>(0.94, 1.00, 1.09), in_shade * day_cool * 0.30 * roof_cool_w) + shade_fill;
        }
        // Subtle cool midnight-indigo skylight ambient at night so unlit upper facades, roofs & asphalt
        // read photographic midnight-navy instead of flat brown-black (`06a`, `06b`).
// sf:AAA_BUILDINGS&!INTERIOR_PBR+
        var night_cool = smoothstep(0.55, 0.95, skyu.night.z) * (1.0 - smoothstep(-0.08, 0.02, look.sun.y));
// sf:AAA_BUILDINGS&INTERIOR_PBR+
        var night_cool = smoothstep(0.55, 0.95, skyu.night.z) * (1.0 - smoothstep(-0.08, 0.02, look.sun.y)) * out_w;
// sf:AAA_BUILDINGS&GARAGE_LIGHTS+
        night_cool = night_cool * gl_e;
// sf:AAA_BUILDINGS+
        // (`--night-indigo`, `SF_AAA_NIGHT_INDIGO`; look.rs `AAA_NIGHT_INDIGO`)
        if (SF_AAA_NIGHT_INDIGO && night_cool > 0.001) {
            let n_up = 0.35 + 0.65 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
            let n_sky = vec3<f32>(0.018, 0.044, 0.125) / max(look.key.w, 0.25);
            indirect_d = indirect_d + n_sky * (n_up * night_cool) * (diffuse / LK_PI) * ao_d;
        }
    }
// sf:end
    if (SF_HOUSE && (objects[object].kind & TABLE_LIGHT_BIT) != 0u) {
        indirect_d += surface_fixture * diffuse * (vec3<f32>(1.0) - fss);
    }
// sf:WEATHER_FX_FLOOR+
    // Cinematic warm-sun vs cool coastal sky-blue shadow chroma separation (without milky lift)
    // plus tight micro-cavity grounding so architectural joints, plinths, and props seat crisply.
    var lk_micro_occ = 1.0;
    if (SKY_CINE_FULL && cine_on && lk_out_w > 0.01 && s.env != ENV_SUBMERGED && !(SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0 || measured_wall > 0.0))) {
        lk_micro_occ = smoothstep(0.03, 0.36, ao4.a * s.ao);
        indirect_d = indirect_d * mix(0.84, 1.0, lk_micro_occ);
        if (cine_day > 0.001) {
            let sun_hit_c = smoothstep(0.0, 0.30, lk_luma(key) / max(lk_luma(lk_sun_col), 1e-4));
            let in_shade_c = 1.0 - sun_hit_c;
            let surf_cool = select(1.0, 0.42, ng.y > 0.72);
            let sky_exp = (0.30 + 0.45 * ao_vis) * (0.45 + 0.55 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
            let cool_w = in_shade_c * cine_day * surf_cool * sky_exp;
            let cool_tint = mix(vec3<f32>(0.91, 0.99, 1.13), vec3<f32>(0.86, 0.97, 1.19), cine_low_sun);
            indirect_d = mix(indirect_d, indirect_d * cool_tint, clamp(cool_w * 0.72, 0.0, 0.72));
        }
    }
// sf:end

    // Indirect specular: the sky along the reflection, blurred with roughness.
    let r = reflect(-v, n);
    var rad = lk_sh(r) / LK_PI;
    let sharp = 1.0 - lk_smooth(0.15, 0.5, rough);
    if (SF_HOUSE && (s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR)) { // (only the house's surfaces take these classes)
        rad = room_radiance;
    } else if (fa_probe_on()) {
        // the scene probe is the specular environment (glass reads it
        // through the glazing floor and canyon parallax).
        if (glass) {
            rad = fa_glazing(r, world, rough);
        } else {
// sf:AAA_BUILDINGS-
            rad = fa_probe_sample(r, fa_probe_lod(rough));
// sf:end
// sf:AAA_BUILDINGS+
            if (!SF_AAA_BRDF || sharp > 0.0 || lk_phys() <= 0.0) {
                rad = fa_probe_sample(r, fa_probe_lod(rough));
            }
// sf:end
        }
    } else {
        if (sharp > 0.0) {
            rad = mix(rad, lk_sky_spec(r, lk_sky_sample(r)), sharp);
        }
        if (pg && pgs.cover > 0.0) {
            // the probe grid is the specular environment where its probes reach
            // (glass through the glazing floor and the canyon lift).
            rad = mix(rad, pg_reflect(pgs, r, world, rough, glass), pgs.cover);
        }
    }
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF && !(SF_UNIFIED_REFLECT || SF_GLASS_RT) && fa_probe_on() && !glass && sharp > 0.0 && !(SF_HOUSE && (s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR))) {
        let pw_p = lk_phys();
        if (pw_p > 0.0) {
            // Glossy non-glass hits only (street-level kit/GLB `glass` keeps its crisp `fa_glazing` +
            // `cg_apply` cobalt sky reflections untouched so hillside residential bay windows in `09`
            // never wash out into chalky overcast grey): replace raw unscaled Preetham sky texels
            // from `probe_fill.wgsl` with physical sky + live clouds while keeping real building reflections.
            var rad_cal = rad;
            if (r.y > -0.12) {
                var p_env = lk_phys_sky(r);
                if (SF_AAA_CLOUD_REFL && r.y > 0.0 && rough < 0.30) {
                    p_env = aaa_sky_with_clouds(r, rough);
                }
                let j_sky = lk_sky_sample(r);
                let jl = max(lk_luma(j_sky), 1e-4);
                let pl = max(lk_luma(p_env), 1e-4);
                let rl = lk_luma(rad);
                let preetham_ratio = smoothstep(1.25, 2.5, jl / pl);
                let sky_like = smoothstep(0.28, 0.78, rl / jl) * smoothstep(-0.12, 0.05, r.y) * preetham_ratio;
                rad_cal = mix(rad, p_env, sky_like * pw_p);
            }
            rad = mix(lk_sh(r) / LK_PI, rad_cal, sharp);
        }
    }
// sf:end
    // glossy (wet) ground reflects the previous frame where its ray finds it.
    // (`--look cinematic`, stage L3) on car paint the clearcoat's sharper reflection (below)
    let coat_on = LK_GLASS_COAT && LK_COAT && SKY_CINE_FULL && sky_coat > 0.0;
    // the house's kitchen and its other local probes reflect their own captured room
    // (draw.wgsl `kitchen_reflection`, `floor_reflected_room`): no screen-space term,
    // ambient volume or environment intensity over it.
    let kitchen = SF_HOUSE && (s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR);
    let lk_vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    // (`--glass-rt`) Within the full-weight hardware RT reflection zone (< 290 m opaque,
    // < 180 m inline F_BLEND glass), `rt_composite` / `BLEND_GLASS_RT_HOOK` replaces
    // `indirect_s` completely; skip redundant 2.5D heightfield & vertical SSR ray-marches.
// sf:LIGHT_BALANCE&GLASS_RT-
    let lk_rt_opaque_cov = SF_GLASS_RT && frame.copy_step.z < 0.5 && (m.flags & F_BLEND) == 0u && rough <= 0.58 && lk_vd > 0.0 && lk_vd < 290.0;
// sf:LIGHT_BALANCE&GLASS_RT+
    // (`--light-balance`, light_balance.rs) the wet film on the ground is not traced: its one
    // ~0.45-0.5 lobe at half resolution is mostly sky misses, a light grey wash over the wet
    // road. It keeps the screen-space reflection, the unified environment and its streaks;
    // near-mirror water (puddles, ponds: LB_MIRROR_ROUGH) stays traced.
    let lb_wet_film = (LB_PARTS & LB_PART_WET) != 0u && !glass && !kitchen && ng.y > 0.6 && sky_w2_water > 0.0 && rough > LB_MIRROR_ROUGH;
    let lk_rt_opaque_cov = SF_GLASS_RT && frame.copy_step.z < 0.5 && (m.flags & F_BLEND) == 0u && rough <= 0.58 && lk_vd > 0.0 && lk_vd < 290.0 && !lb_wet_film;
// sf:end
    let lk_rt_blend_cov = SF_GLASS_RT && frame.copy_step.z < 0.5 && glass && (m.flags & F_BLEND) != 0u && !kitchen && !(SF_HOUSE && room_enclosure > 0.5) && rough <= 0.20 && lk_vd > 0.0 && lk_vd < 180.0;
// sf:UNIFIED_REFLECT+
    let ur_cls = lk_refl_class(rough, s.metal, glass, coat_on, sky_streak_w, s.env);
    let ur_outdoor = (SF_UNIFIED_REFLECT || SF_GLASS_RT) && !kitchen && ur_cls != REFL_NONE && !(SF_HOUSE && room_enclosure > 0.5);
    if (ur_outdoor && !lk_rt_opaque_cov && !lk_rt_blend_cov) {
        let has_p = fa_probe_on() || (pg && pgs.cover > 0.0);
        let u_env = lk_unified_env(r, rough, world, ng, rad, has_p, glass);
        let u_blur = mix(lk_sh(r) / LK_PI, u_env, sharp);
        let u_blend = select(1.0 - lk_smooth(0.20, 0.36, rough), 1.0, ur_cls == REFL_MIRROR);
        rad = mix(rad, u_blur, u_blend);
    }
// sf:end
    if (SF_HOUSE && room_enclosure > 0.0 && s.env != ENV_LOCAL_PROBE && s.env != ENV_INTERIOR_FLOOR) {
        let local = select(indoor_field * (hemi + look.ambient.xyz + env_e * env_i) / LK_PI, room_diffuse + surface_fixture, measured_room);
        rad = mix(rad, local, room_enclosure * smoothstep(0.18, 0.75, rough));
    }
    var spec_occ = clamp(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
// sf:UNIFIED_REFLECT+
    if (ur_outdoor && ur_cls == REFL_MIRROR) {
        spec_occ = mix(0.45, 1.0, spec_occ);
    }
// sf:end
    if (is_water) {
        spec_occ = 1.0;
    }
    var ssr = vec4<f32>(0.0);
    if (!kitchen && !lk_rt_opaque_cov && !(SF_GLASS_RT && (glass || n.y < 0.6))) {
        sky_sr_glass = glass; // (`--screen-reflect`) panes trace too
        let ssr_n = select(n, select(ng, n, lk_no_contact_shadow), coat_on);
// sf:UNIFIED_REFLECT-
        ssr = sky_surface_reflection(world, ssr_n, v, select(rough, sky_coat_rough, coat_on), is_water);
// sf:end
// sf:UNIFIED_REFLECT+
        let ssr_r = select(select(rough, min(rough, 0.08), glass), sky_coat_rough, coat_on);
        ssr = sky_surface_reflection(world, ssr_n, v, ssr_r, is_water);
// sf:end
    }
    var rad_e = rad;
    if (indoor_water) {
        rad_e = lm_water_env;
    } else if (!kitchen) {
        rad_e = rad * env_s;
        if (amb) {
            // the ambient volume: the environment by the sky seen along the
            // reflection, what blocks it by its own radiance (ambient.wgsl).
            let aw = amb_reflection(av, r);
// sf:UNIFIED_REFLECT-
            rad_e = rad_e * aw.x + amb_occluder_light() * (env_s * aw.y / LK_PI); // (`--occluder-light`: the shaded walls)
// sf:end
// sf:UNIFIED_REFLECT+
            if (ur_outdoor && glass) {
                // `lk_unified_env` already resolved 2.5D skyline & probe occlusion along `r`;
                // avoid double-crushing sunlit opposing facades inside urban canyons.
                rad_e = rad_e * mix(0.45, 1.0, aw.x) + amb_occluder_light() * (env_s * aw.y * 0.45 / LK_PI);
            } else {
                rad_e = rad_e * aw.x + amb_occluder_light() * (env_s * aw.y / LK_PI);
            }
// sf:end
        }
        if (SF_CANYON_GLASS && glass && cg_sky.w > 0.0) {
// sf:UNIFIED_REFLECT-
            rad_e = cg_apply(rad) * env_i; // (`--canyon-glass`, rooms.wgsl) the street canyon in kit glass, the volume's occlusion in it
// sf:end
// sf:UNIFIED_REFLECT+
            // (`--unified-reflect`) Preserve real sky/clouds/skyline + ambient occlusion; apply only the physical window reveal reflection (`wd_refl`).
            if (SF_WINDOW_DEPTH && !SF_GLASS_RT && wd_refl.w > 0.0) {
                rad_e = mix(rad_e, wd_refl.rgb * env_i, wd_refl.w);
            }
// sf:end
        }
// sf:INTERIOR_PBR+
        if (LK_INTERIOR_PBR && sm_enc > 0.0) {
            // (`--interior-pbr`) the terrazzo, the deli glass, the chrome and the bottles reflect the
            // store (and the tubes, the traced reflections), not the outdoor sky.
            rad_e = mix(rad_e, lk_sm_env_rad(r, sm_base), sm_enc);
        }
// sf:end
// sf:GARAGE_LIGHTS+
        rad_e = rad_e * gl_e; // (`--garage-enclosure`) attenuate outdoor sky IBL inside covered decks
// sf:end
    }
    var indirect_s = sky_sr_spec(rad_e, ssr, fss, spec_occ); // (`--screen-reflect`) the occlusion on what the trace did not find
    // BLEND_GLASS_RT_HOOK
// sf:WINDOW_GLASS+
    if (glass) {
        indirect_s = indirect_s * (1.0 - WG_FILM_REFL * wg_dirt); // (`--window-glass`, rooms.wgsl `wg_film`) the old glass's film
    }
// sf:end
    if (SF_HOUSE && measured_wall > 0.0) {
        // Rough plaster sees the enclosing passage in its broad reflection (the house's measured walls).
        let spec_e = mix(mix(rad_e, ssr.rgb, ssr.a), front_ambient / LK_PI, measured_wall * smoothstep(0.30, 0.75, rough));
        indirect_s = spec_e * fss * spec_occ;
    }
// sf:WEATHER_FX_FLOOR+
    if (SKY_CINE_FULL && cine_on && lk_out_w > 0.01 && !glass && !is_water && s.env != ENV_WET_FILM && s.env != ENV_SUBMERGED && !kitchen && !(SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0 || measured_wall > 0.0))) {
        indirect_s = indirect_s * mix(0.76, 1.0, lk_micro_occ);
        if (cine_day > 0.001 && !aaa_bldg_on && abs(ng.y) < 0.75 && rough > 0.20) {
            let om = 1.0 - max(dot(n, v), 0.0);
            let om2 = om * om;
            let rim_f = om2 * om2 * (1.0 - smoothstep(0.22, 0.74, abs(ng.y)));
            let back_s = smoothstep(-0.12, 0.72, dot(v, -l));
            let sun_rim_c = lk_sun_col * (lk_sun_vis_c * (0.016 + 0.038 * back_s) / LK_PI);
            let sky_rim_c = look.hemi_sky.xyz * vec3<f32>(0.84, 0.94, 1.12) * (0.024 * ao_vis / LK_PI);
            let mat_w = mix(1.0, 0.48, smoothstep(0.25, 0.95, rough));
            indirect_s = indirect_s + (sun_rim_c + sky_rim_c) * (rim_f * mat_w * spec_occ * cine_day);
        }
    }
// sf:end
    // (the playable house, SF_HOUSE) its source-lit joinery takes its measured diffuse
    // light in place of the rig's. The house's terms replace the rig's inputs (here and
    // at the occlusion fetch above), so the default frame's sums stay the same
    // expressions, bit for bit, with the house compiled in or out.
    if (SF_HOUSE && joinery_diffuse.a > 0.) {
        direct_d = joinery_diffuse.rgb;
        indirect_d = vec3<f32>(0.0);
        ao4 = vec4<f32>(vec3<f32>(0.0), ao4.a);
// sf:RT_SHADOWS+
        lk_sun_u = lk_key_unsh * lk_sun_ggx;
// sf:end
    }
    // The bounce is outgoing Lambert radiance (bounce x diffuse albedo), added
    // outside the occlusion multiply as the JS adds it on the emissive slot.
    var bounce = ao4.rgb * diffuse;
// sf:GARAGE_LIGHTS+
    // (`--garage-enclosure`) attenuate outdoor far-sun-map `ao_sun_bounce` and screen-space
    // exterior bleed inside covered decks so IGN bounce noise never amplifies under indoor exposure.
    bounce = bounce * gl_e;
// sf:end
    var lk_rt_rough = rough;
    var lk_rt_fss = fss * spec_occ;
    var lk_rt_n = ng;
    var lk_rt_is_glass = false;
    if (SF_GLASS_RT && !glass && !kitchen && ng.y > 0.7 && sky_streak_w > 0.05 && rough <= 0.45) {
        // Hardware RT traces real curb/car/building occlusion; keep wet puddle/rut reflections crisp near curbs.
        lk_rt_fss = fss * mix(spec_occ, 1.0, 0.55 * clamp(sky_streak_w, 0.0, 1.0));
    }
// sf:LIGHT_BALANCE&GLASS_RT+
    if (lb_wet_film) {
        // (`--light-balance`) the film past what the reflect pass traces (rt_reflect.wgsl skips
        // it, the composite adds nothing); the occlusion boost only on the water still traced.
        lk_rt_rough = LB_NO_TRACE_ROUGH;
        lk_rt_fss = fss * spec_occ;
    }
// sf:end
    if (SF_GLASS_RT && glass && !kitchen && !(SF_HOUSE && room_enclosure > 0.5) && abs(ng.y) < 0.72 && rough <= 0.20) {
        // Double-pane insulated glazing unit (IGU) multi-interface Fresnel: `2R / (1 + R)` gives
        // physical ~18-32% oblique reflectance on residential/storefront panes and 30-45% on coated office glass.
        let r1_g = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - max(dot(n, v), 1e-3), 4.0);
        let igu_f = (2.0 * r1_g) / (vec3<f32>(1.0) + r1_g);
        lk_rt_n = n;
        lk_rt_fss = max(fss, igu_f) * mix(0.86, 1.0, spec_occ);
        lk_rt_is_glass = true;
// sf:WINDOW_GLASS+
        // (`--window-glass`, rooms.wgsl `wg_single`, `wg_film`) a home's single glazing (two faces of
        // F0 0.04, Schlick) in place of the sealed unit, and the old glass's film
        let wg_r1 = 0.04 + 0.96 * pow(1.0 - max(dot(n, v), 1e-3), 4.0);
        let wg_sg = (2.0 * wg_r1) / (1.0 + wg_r1) * mix(0.86, 1.0, spec_occ);
        lk_rt_fss = mix(lk_rt_fss, min(lk_rt_fss, vec3<f32>(wg_sg)), wg_single) * (1.0 - WG_FILM_REFL * wg_dirt);
// sf:end
    }
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF) {
        let night_b = max(clamp(look.rooms_env.x, 0.0, 1.0), smoothstep(0.25, 0.75, skyu.night.z)) * (1.0 - smoothstep(-0.01, 0.08, look.sun.y));
        if (night_b > 0.001) {
            // surfaces_ao.wgsl clamps per-sample radiance at raw AO_RADIANCE_CAP=4.0 unscaled by exposure;
            // cap by peak RGB channel (not luma, since pure-red brake/taillight bounce has luma = 0.21*R)
            // at dusk & night so stochastic bounce rays never stamp pink/red specks onto dark walls (`10`, `06b`).
            let b_cap = 0.032 / max(look.key.w, 0.5);
            let b_pk = max(max(ao4.r, ao4.g), ao4.b);
            if (b_pk > 1e-6) {
                let b_soft = b_cap * (b_pk / (b_pk + b_cap));
                bounce = mix(bounce, ao4.rgb * (b_soft / b_pk) * diffuse, night_b);
            }
        }
    }
    if (aaa_bldg_on) {
        // Citywide 2.5D skyline heightfield horizon AO + bent-normal openness (0-10 km canyon depth).
        // Default `sf_top_y` from `objects[object].max.y` so all 102 hero landmark towers get crown lift.
        var sf_sky_vis = 1.0;
        var sf_open = 0.5;
        let sf_dist = length(world - look.cam_pos.xyz);
        if (SF_AAA_SKYLINE_FIELD && sf_field_on()) {
            let sf_top_y = select(aaa_bldg_top_y, objects[object].max.y, aaa_bldg_top_y <= 0.0 && object != 0u);
            let sf2 = sf_sky_ao(world, ng, sf_top_y);
            // Inside the near ambient volume (~140 m), blend gently; past ~300 m where the volume
            // collapses to a flat street plane, give full 3D skyline canyon occlusion & crown lift.
            let sf_ao_w = mix(0.42, 0.92, smoothstep(140.0, 320.0, sf_dist));
            sf_sky_vis = mix(1.0, sf2.x, sf_ao_w);
            sf_open = sf2.y;
            indirect_d = indirect_d * sf_sky_vis;
            indirect_s = indirect_s * mix(0.55, 1.0, sf_sky_vis);
        }
        let gcov = select(0.0, clamp(aaa_glass_cov, 0.0, 1.0), SF_AAA_BRDF);
        let wall_w = 1.0 - gcov;
        if (SF_AAA_BRDF && gcov > 0.001) {
            // Dual-lobe architectural facade BRDF: keep the matte opaque wall/mullion lobe at its
            // true roughness (weighted by 1 - gcov) and evaluate an optically crisp mirror glazing lobe
            // on its own per-panel normal with physical Schlick Fresnel + live cloud/tower/bay reflections.
            let gn = normalize(aaa_glass_n);
            let gr = clamp(aaa_glass_rough, 0.015, 0.22);
            let gnv = max(dot(gn, v), 1e-3);
            let g_dfg = lk_dfg(gnv, gr);
            let g_fres = aaa_glass_f0 + (vec3<f32>(1.0) - aaa_glass_f0) * pow(1.0 - gnv, 3.6);
            let g_fss = max(aaa_glass_f0 * g_dfg.x + vec3<f32>(g_dfg.y), g_fres * 0.98);
            let gr_vec = reflect(-v, gn);
            let g_rt_cov = SF_GLASS_RT && frame.copy_step.z < 0.5 && (m.flags & F_BLEND) == 0u && lk_vd > 0.0 && lk_vd < 290.0 && gcov > 0.35 && abs(ng.y) < 0.72;
            var g_env: vec3<f32>;
            if (g_rt_cov) {
                g_env = lk_sh(gr_vec) / LK_PI;
            } else {
                let allow_tr = gcov >= 0.08 && (sf_dist < 2800.0 || gcov >= 0.28);
                g_env = aaa_building_env(gr_vec, gr, world, ng, allow_tr);
            }
            let g_env_i = sky_w2_env(mix(look.ambient.w * look.env_class.y, 1.0, lk_phys()));
            var g_rad_e = g_env * g_env_i;
            if (!g_rt_cov && amb && sf_dist < 380.0) {
                // Honor true canyon occlusion inside downtown corridors instead of leaking 72%
                // unobstructed sky/clouds onto shaded street-level glazing.
                let gaw = amb_reflection(av, gr_vec);
                let amb_w = 1.0 - smoothstep(180.0, 360.0, sf_dist);
                let g_occ_sky = mix(1.0, mix(0.10, 1.0, gaw.x), amb_w);
                let g_occ_wall = amb_occluder_light() * (g_env_i * gaw.y * amb_w * 0.75 / LK_PI);
                g_rad_e = g_rad_e * g_occ_sky + g_occ_wall;
            }
            // Exposed skyline / waterfront glass catches full crisp cloud & Bay reflections; deep canyon glass dims physically.
            g_rad_e = g_rad_e * mix(0.38, 1.06, clamp(0.55 * sf_sky_vis + 0.45 * sf_open, 0.0, 1.0));
            if ((SF_UNIFIED_REFLECT || SF_GLASS_RT) && ssr.a > 0.0 && sf_dist < 110.0) {
                g_rad_e = mix(g_rad_e, ssr.rgb, ssr.a * smoothstep(110.0, 45.0, sf_dist));
            }
            let g_spec_occ = mix(0.45, 1.0, clamp(pow(gnv + ao, exp2(-16.0 * gr - 1.0)) - 1.0 + ao, 0.0, 1.0));
            var g_ind_s = g_rad_e * g_fss * g_spec_occ;
            var g_dir_s = vec3<f32>(0.0);
            let gnl = max(dot(gn, l), 0.0);
            if (gnl > 0.0 && any(key > vec3<f32>(0.0))) {
                let key_g = key * min(gnl / max(nl, 0.08), 1.20);
                let gr_sun = max(gr, select(0.185, 0.045, SF_UNIFIED_REFLECT || SF_WINDOW_SUNLIGHT || SF_GLASS_RT));
                var raw_s = key_g * lk_ggx(gn, v, l, aaa_glass_f0, gr_sun);
                // Strict post-exposure luminance knee so mirror-aligned golden-hour & curved-cylinder facets
                // (`101 California`, `One Steuart Lane`) show natural warm sheen without harsh orange bands.
                let low_sun_g = (1.0 - smoothstep(0.08, 0.24, look.sun.y)) * smoothstep(0.0, 0.04, look.sun.y);
                let gs_cap_base = select(mix(0.26, 0.17, low_sun_g), mix(2.2, 1.4, low_sun_g), SF_UNIFIED_REFLECT || SF_WINDOW_SUNLIGHT || SF_GLASS_RT);
                let gs_cap = gs_cap_base / max(look.key.w, 0.05);
                let gs_l = lk_luma(raw_s);
                if (gs_l > 1e-5) {
                    let gs_out = gs_cap * (gs_l / (gs_l + gs_cap));
                    raw_s = raw_s * (gs_out / gs_l);
                }
                g_dir_s = raw_s;
            }
            // Combined glazing highlight shoulder (preserves chromaticity while preventing white-slab clipping).
            let g_tot_cap = select(0.68, 3.2, SF_UNIFIED_REFLECT || SF_WINDOW_SUNLIGHT || SF_GLASS_RT) / max(look.key.w, 0.05);
            let g_tot_l = lk_luma(g_ind_s + g_dir_s);
            if (g_tot_l > g_tot_cap) {
                let g_comp = g_tot_cap * (1.0 + 0.16 * log(g_tot_l / g_tot_cap)) / max(g_tot_l, 1e-5);
                g_ind_s = g_ind_s * g_comp;
                g_dir_s = g_dir_s * g_comp;
            }
            let g_trans = max(vec3<f32>(1.0) - g_fss, vec3<f32>(0.0));
            let g_room_d = (irr * sf_sky_vis * aaa_glass_room * 1.15 / LK_PI * ao_d + key * aaa_glass_room * (0.11 / LK_PI)) * g_trans;
            direct_d = direct_d * wall_w;
            direct_s = direct_s * wall_w + g_dir_s * gcov;
            indirect_d = indirect_d * wall_w + g_room_d * gcov;
            indirect_s = indirect_s * wall_w + g_ind_s * gcov;
            bounce = bounce * wall_w;
// sf:AAA_BUILDINGS&RT_SHADOWS+
            var g_dir_s_u = vec3<f32>(0.0);
            if (gnl > 0.0 && any(lk_key_unsh > vec3<f32>(0.0))) {
                if (lk_sun_vis > 0.05) {
                    g_dir_s_u = g_dir_s / lk_sun_vis;
                } else {
                    let key_gu = lk_key_unsh * min(gnl / max(nl, 0.08), 1.20);
                    let gr_sun_u = max(gr, select(0.185, 0.045, SF_UNIFIED_REFLECT || SF_WINDOW_SUNLIGHT || SF_GLASS_RT));
                    var raw_su = key_gu * lk_ggx(gn, v, l, aaa_glass_f0, gr_sun_u);
                    let low_sun_gu = (1.0 - smoothstep(0.08, 0.24, look.sun.y)) * smoothstep(0.0, 0.04, look.sun.y);
                    let gs_cap_u = select(mix(0.26, 0.17, low_sun_gu), mix(2.2, 1.4, low_sun_gu), SF_UNIFIED_REFLECT || SF_WINDOW_SUNLIGHT || SF_GLASS_RT) / max(look.key.w, 0.05);
                    let gs_lu = lk_luma(raw_su);
                    if (gs_lu > 1e-5) {
                        raw_su = raw_su * ((gs_cap_u * (gs_lu / (gs_lu + gs_cap_u))) / gs_lu);
                    }
                    g_dir_s_u = raw_su;
                }
            }
            lk_sun_u = lk_sun_u * wall_w + (g_dir_s_u + lk_key_unsh * aaa_glass_room * (0.11 / LK_PI) * g_trans) * gcov;
// sf:AAA_BUILDINGS+
            if (SF_UNIFIED_REFLECT || SF_GLASS_RT) {
                let rt_g_occ = select(g_spec_occ, mix(0.86, 1.0, g_spec_occ), SF_GLASS_RT);
                lk_rt_rough = mix(lk_rt_rough, gr, gcov);
                lk_rt_fss = mix(lk_rt_fss, g_fss * rt_g_occ, gcov);
            }
            if (SF_GLASS_RT && gcov > 0.35 && abs(ng.y) < 0.72) {
                lk_rt_n = gn;
                lk_rt_is_glass = true;
            }
        }
        if (SF_AAA_BOUNCE && abs(ng.y) < 0.45) {
            let day_b = smoothstep(-0.02, 0.08, look.sun.y);
            if (day_b > 0.001) {
                let vert = clamp(1.0 - abs(ng.y), 0.0, 1.0);
                let nh = normalize(ng.xz + vec2<f32>(1e-5, 0.0));
                let sh = normalize(look.sun.xz + vec2<f32>(1e-5, 0.0));
                let opp_sun = clamp(dot(-nh, sh), 0.0, 1.0);
                let side_sun = 1.0 - abs(dot(nh, sh));
                let bay_face = smoothstep(-0.25, 0.75, nh.x * 0.85 - nh.y * 0.52) * smoothstep(-2800.0, 300.0, world.x);
                let elev_fade = mix(1.0, 0.42, smoothstep(14.0, 210.0, world.y));
                let f_dir = normalize(vec3<f32>(ng.x, 0.24, ng.z));
                let face_sky = (lk_sh(f_dir) / LK_PI) * env_i;
                let ghi = look.key.xyz * max(look.sun.y, 0.045) * lk_cloud_t(world, &cloud_t);
                let bounce_alb = mix(vec3<f32>(0.15, 0.13, 0.11), vec3<f32>(0.10, 0.16, 0.22), bay_face * 0.78);
                let open_boost = mix(0.45, 1.40, sf_open);
                let dir_bounce = ghi * bounce_alb * (0.30 + 0.70 * opp_sun) * elev_fade * open_boost;
                let sky_aniso = face_sky * (0.18 + 0.18 * side_sun) * mix(0.45, 1.25, sf_sky_vis);
                indirect_d = indirect_d + (dir_bounce + sky_aniso) * (diffuse / LK_PI) * ao_d * (wall_w * vert * day_b);
                // Crisp vertical grazing Fresnel bevel/rim separation & warm backlit atmospheric edge bleed.
                let rim_nv = max(dot(ng, v), 0.0);
                let rim_f = pow(1.0 - rim_nv, 2.75) * vert * day_b;
                let back_l = smoothstep(-0.15, 0.76, dot(v, -look.sun.xyz));
                let sun_rim = look.key.xyz * (0.19 * clamp(skyu.beam.x, 0.0, 1.0));
                let rim_col = mix(face_sky * 0.56, sun_rim + face_sky * 0.72, back_l);
                indirect_s = indirect_s + rim_col * (rim_f * mix(0.26, 0.68, back_l) * spec_occ * mix(0.62, 1.32, sf_sky_vis));
            }
        }
    } else if (SF_AAA_BRDF && !glass && (kind == 0u || kind == 4u) && lm_kind(m.flags) != 0u && abs(ng.y) < 0.45 && rough <= 0.14 && s.metal <= 0.42 && s.env <= 0 && (!SF_HOUSE || (objects[object].kind & 0xfffffe00u) == 0u)) {
        // Glossy non-F_GLASS architectural windows on landmarks (e.g. Ferry Building upper & arcade arched windows):
        // physical dielectric F0 + canyon/arcade occlusion so recessed arches stay deep reflective dark glazing.
        let day_w = smoothstep(0.02, 0.18, look.sun.y);
        if (day_w > 0.001) {
            let tw = normalize(vec2<f32>(-ng.z, ng.x) + vec2<f32>(1e-5, 0.0));
            let cell_w = floor(vec2<f32>(dot(world.xz, tw) / 1.15, world.y / 1.65));
            let jx = (fract(sin(dot(cell_w, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.024;
            let jy = (fract(sin(dot(cell_w + vec2<f32>(7.3, 3.1), vec2<f32>(39.346, 11.135))) * 24634.6345) - 0.5) * 0.024;
            let wn = normalize(n + vec3<f32>(tw.x * jx, jy + 0.015, tw.y * jx));
            let wnv = max(dot(wn, v), 1e-3);
            let wf0 = max(f0, vec3<f32>(0.062, 0.072, 0.082));
            let wf = wf0 + (vec3<f32>(1.0) - wf0) * pow(1.0 - wnv, 4.5);
            let wr = reflect(-v, wn);
            var w_env = aaa_building_env(wr, max(rough, 0.055), world, ng, true);
            let w_env_i = sky_w2_env(mix(look.ambient.w * look.env_class.y, 1.0, lk_phys()));
            var w_rad = w_env * w_env_i;
            if (amb) {
                let waw = amb_reflection(av, wr);
                w_rad = w_rad * mix(0.14, 1.0, waw.x) + amb_occluder_light() * (w_env_i * waw.y * 0.55 / LK_PI);
            }
            indirect_s = mix(indirect_s, w_rad * wf * mix(0.45, 1.0, spec_occ), day_w);
            if (SF_GLASS_RT) {
                lk_rt_rough = min(rough, 0.055);
                lk_rt_fss = wf * mix(0.84, 1.0, spec_occ);
                lk_rt_n = wn;
                lk_rt_is_glass = true;
            }
        }
    }
// sf:end
    // (`--glass-rt`) Landmark lobby colonnade & Beaux-Arts glossy glass (`skyline.rs::ms.glass_near`,
    // `lm_kind == 0u`, `rough <= 0.08`, vertical) and non-`aaa_bldg_on` curtain-wall glazing (`medium --glass-rt`):
    // route through full-resolution `rr_trace_glass` with per-pane bowed normals and architectural low-E Fresnel.
    let lm_lobby_glass = !lk_rt_is_glass && !aaa_bldg_on && !glass && (kind == 9u || kind == 10u) && lm_kind(m.flags) == 0u && rough <= 0.08 && s.metal <= 0.45 && abs(ng.y) < 0.72;
    if (SF_GLASS_RT && lm_lobby_glass) {
        let tw_l = normalize(vec2<f32>(-ng.z, ng.x) + vec2<f32>(1e-5, 0.0));
        let cell_l = floor(vec2<f32>(dot(world.xz, tw_l) / 1.8, world.y / 2.6));
        let jlx = (fract(sin(dot(cell_l, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.018;
        let jly = (fract(sin(dot(cell_l + vec2<f32>(7.3, 3.1), vec2<f32>(39.346, 11.135))) * 24634.6345) - 0.5) * 0.018;
        var ln_g = normalize(n + vec3<f32>(tw_l.x * jlx, jly, tw_l.y * jlx));
        if (dot(ln_g, v) < 0.0) {
            ln_g = -ln_g;
        }
        let lnv = max(dot(ln_g, v), 1e-3);
        let lf0 = vec3<f32>(0.18, 0.20, 0.21);
        let lfres = lf0 + (vec3<f32>(1.0) - lf0) * pow(1.0 - lnv, 3.6);
        lk_rt_rough = min(rough, 0.035);
        lk_rt_fss = lfres * mix(0.86, 1.0, spec_occ);
        lk_rt_n = ln_g;
        lk_rt_is_glass = true;
    } else if (SF_GLASS_RT && !lk_rt_is_glass && !aaa_bldg_on && lm_glaze > 0.35 && rough <= 0.14 && abs(ng.y) < 0.72) {
        lk_rt_n = n;
        lk_rt_fss = fss * mix(0.86, 1.0, spec_occ);
        lk_rt_is_glass = true;
    }
    if (look.ao_params.z > 0.5 && look.ao_params.z < 9.5) {
        // EO_AO_DEBUG=1: visibility; =2: the bounce irradiance fraction.
        if (look.ao_params.z > 1.5) {
            return vec4<f32>(ao4.rgb, 1.0);
        }
        return vec4<f32>(vec3<f32>(ao4.a), 1.0);
    }

    let rm_emit_out = select(rm_emit, rm_emit * max(vec3<f32>(1.0) - lk_rt_fss, vec3<f32>(0.0)), SF_GLASS_RT && glass && (m.flags & F_BLEND) == 0u && !kitchen && rough <= 0.20);
    var lit = direct_d + direct_s + indirect_d + indirect_s + bounce + m.emissive.rgb + rm_emit_out; // + the room
    if (SF_NIGHT_PHOTOMETRY && look.fog.z > 0.0) {
        lit = lit + m.emissive.rgb * (look.fog.z - 1.0); // (`--night-photometry`: the lenses' gain, applied after the sum so the default frame stays bit-identical)
    }
    // the playable house (SF_HOUSE): the porch lamp's field
    if SF_HOUSE && porch_field.z > 0. {
        lit = porch_lit(lit,world,n,v,diffuse,f0,rough);
    }
    var rough_loc = rough;
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF) {
        // Anti-firefly roughness broadening for point/spot lamps on normal-mapped/bumped facades
        // and vehicles so steep micro-normal texels never produce isolated red/white GGX dots at night.
        let n_dev = clamp(1.0 - dot(n, select(ng, n, lk_no_contact_shadow)), 0.0, 1.0);
// sf:AAA_BUILDINGS&INTERIOR_PBR+
        if (LK_INTERIOR_PBR && sm_enc > 0.05 && (m.flags & F_UV0_MAPS) != 0u) {
            // (`--interior-pbr`) the honed terrazzo and the glossy tiles and produce keep their
            // roughness: the tubes overhead reflect as crisp long streaks.
            rough_loc = sqrt(min(rough * rough + 0.14 * n_dev, 1.0));
        } else {
// sf:AAA_BUILDINGS+
        let wet_floor = ng.y > 0.7 && sky_streak_w > 0.01;
        rough_loc = sqrt(min(rough * rough + select(0.36, 0.14, wet_floor) * n_dev + select(0.0, 0.035, !glass && !wet_floor && rough < 0.42), 1.0));
// sf:AAA_BUILDINGS&INTERIOR_PBR+
        }
// sf:AAA_BUILDINGS+
    }
// sf:end
// sf:INTERIOR_PBR+
    var sm_bottle_sp = 0.0;
    if (LK_INTERIOR_PBR) {
        sm_coat = 0.0;
        sm_coat_lights = vec3<f32>(0.0);
        sm_bottle_sp = sm_bottle_sparkle;
        if (sm_enc > 0.05 && (m.flags & F_UV0_MAPS) != 0u && !glass && s.metal < 0.45 && rough < 0.28) {
            // (`--interior-pbr`) a dielectric clearcoat on the glossy UV0 surfaces (the honed
            // terrazzo, the glazed tile, waxed produce, laminated cartons).
            sm_coat = smoothstep(0.28, 0.06, rough) * (1.0 - s.metal) * sm_enc * select(0.52, 0.78, n.y > 0.85);
        }
    }
// sf:end
    var local_lit = sky_local_lights_ao(world, n, v, diffuse, f0, rough_loc, ao); // street lamps, headlamps (`ao` and their shadows only with the light shadows on)
// sf:INTERIOR_PBR+
    if (LK_INTERIOR_PBR) {
        sm_bottle_sparkle = 0.0;
    }
// sf:end
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF) {
        let loc_cap = 7.5 / max(look.key.w, 0.1);
        let loc_l = lk_luma(local_lit);
        if (loc_l > loc_cap) {
            local_lit = local_lit * (loc_cap * (1.0 + 0.35 * log(loc_l / loc_cap)) / max(loc_l, 1e-5));
        }
    }
// sf:end
    lit = lit + local_lit;
// sf:INTERIOR_PBR+
    if (LK_INTERIOR_PBR && sm_coat > 0.001) {
        // (`--interior-pbr`) the clearcoat over the lit base: the store, the sun and the tubes in it.
        let cc_r = select(0.08, 0.06, n.y > 0.85);
        let nvc = max(dot(ng, v), 1e-4);
        let fcc = 0.04 + 0.96 * pow(1.0 - nvc, 5.0);
        let dfg_c = lk_dfg(nvc, cc_r);
        let rc = reflect(-v, ng);
        let sm_env_c = lk_sm_env_rad(rc, sm_base) * (0.04 * dfg_c.x + dfg_c.y) * spec_occ;
        var cc_sun = vec3<f32>(0.0);
        if (nl > 0.0) {
            cc_sun = key * lk_ggx(ng, v, l, vec3<f32>(0.04), cc_r) / max(nl, 1e-4) * max(dot(ng, l), 0.0);
        }
        lit = lit * (1.0 - sm_coat * fcc * 0.65) + sm_coat * (sm_env_c + cc_sun + sm_coat_lights);
// sf:INTERIOR_PBR&RT_SHADOWS+
        var cc_sun_u = vec3<f32>(0.0);
        if (nl > 0.0) {
            cc_sun_u = lk_key_unsh * lk_ggx(ng, v, l, vec3<f32>(0.04), cc_r) / max(nl, 1e-4) * max(dot(ng, l), 0.0);
        }
        lk_sun_u = lk_sun_u * (1.0 - sm_coat * fcc * 0.65) + sm_coat * cc_sun_u;
// sf:INTERIOR_PBR+
        sm_coat = 0.0;
        sm_coat_lights = vec3<f32>(0.0);
    }
// sf:end
// sf:WEATHER_FX_FLOOR+
    if (sky_weather_fx_on(skyu.cirrus) && sky_rain_spark > 0.001) {
        // (`--weather-fx`) subtle raindrop specular glints on standing puddles,
        // kept understated so impacts read as delicate water droplets rather than painted dots.
        let sp_light = (irr / LK_PI) * 0.42 + look.hemi_sky.xyz * 0.08 + key * 0.35 + local_lit * 0.85;
        lit = lit + sp_light * min(sky_rain_spark, 0.45);
// sf:WEATHER_FX_FLOOR&RT_SHADOWS+
        lk_sun_u = lk_sun_u + lk_key_unsh * (0.35 * min(sky_rain_spark, 0.45));
// sf:WEATHER_FX_FLOOR+
    }
    sky_rain_spark = 0.0;
// sf:end
    // the house's fitted finishes and waxed oak: their clear coats over the lit base
    if (SF_HOUSE && (objects[object].kind & FITTED_ROOM_BIT) != 0u && m.thin_absorption>0. && measured_room) {
        if (any(fitted_pendant_horizontal>vec3<f32>(0.))) {
            lit += pendant_gloss(fitted_pendant_horizontal,world,n,v,rough);
        }
        if (m.emissive.w > 0.) {
            let coat_rough=max(.035,m.rough_flatten);
            let coat_nv=max(dot(ng,v),.0001);
            let fresnel=.04+.96*pow(1.-coat_nv,5.);
            let lut=lk_dfg(coat_nv,coat_rough);
            var coat=fitted_coat_light*(.04*lut.x+lut.y);
            if (nl>0.) { coat+=key*(max(dot(ng,l),0.)/nl)*lk_ggx(ng,v,l,vec3<f32>(.04),coat_rough); }
            if (any(fitted_pendant_horizontal>vec3<f32>(0.))) {
                coat+=pendant_gloss(fitted_pendant_horizontal,world,ng,v,coat_rough);
            }
            lit=lit*(1.-m.emissive.w*fresnel)+m.emissive.w*coat;
        }
    }
    if (SF_HOUSE && oak_coated) {
        let finish = look.oak_finish[1];
        let coat_nv = max(dot(ng,v),.0001);
        let grazing = finish.w + (1.-finish.w)*pow(1.-coat_nv,5.);
        let dfg_coat = lk_dfg(coat_nv,finish.z);
        var wax = oak_coat_radiance*(finish.w*dfg_coat.x+dfg_coat.y);
        if (nl>0.) {
            wax += key*(max(dot(ng,l),0.)/nl)*lk_ggx(ng,v,l,vec3<f32>(finish.w),finish.z);
        }
        if (any(oak_pendant > vec3<f32>(0.))) {
            wax += pendant_gloss(oak_pendant,world,ng,v,finish.z);
        }
        lit = lit*(1.-finish.y*grazing) + finish.y*wax;
    }
    var alpha = s.alpha;
    var lk_cc_ind = vec3<f32>(0.0);
    var lk_cc_w = vec3<f32>(0.0);
    var lk_cc_r = 1.0;
    if (glass && m.emissive.w > 0.0) {
        // the glass's clearcoat layer (three's PhysicalLightingModel:
        // F0 0.04 on the geometry normal, the base attenuated by
        // 1 - clearcoat x F), its environment read never sharper than the
        // JS glazing probe floor (glazing-environment.js, roughness ~0.152).
        let cc = m.emissive.w;
        let ncc = ng;
        let nvc = max(dot(ncc, v), 1e-4);
        let fcc = 0.04 + 0.96 * pow(1.0 - nvc, 5.0);
        let rc = reflect(-v, ncc);
// sf:UNIFIED_REFLECT-
        let ccr = max(GLAZING_ROUGHNESS_FLOOR, 0.08);
        let sharp_c = 1.0 - lk_smooth(0.15, 0.5, ccr);
        var rad_c = mix(lk_sh(rc) / LK_PI, lk_sky_spec(rc, lk_sky_sample(rc)), sharp_c);
        if (fa_probe_on()) {
            rad_c = fa_glazing(rc, world, ccr); // facade
        } else if (pg && pgs.cover > 0.0) {
            rad_c = mix(rad_c, pg_reflect(pgs, rc, world, ccr, true), pgs.cover); // the probe grid
        }
        if (SF_CANYON_GLASS && cg_sky.w > 0.0) {
            rad_c = cg_apply(rad_c); // (`--canyon-glass`, rooms.wgsl) the street canyon in kit glass
        }
// sf:end
// sf:AAA_BUILDINGS&!UNIFIED_REFLECT+
        if (SF_AAA_CLOUD_REFL && !kitchen && ng.y <= 0.82 && sky_vol_clouds_on(skyu.cirrus) && sky_on(skyu.flags.x, SKY_CLOUDS) && skyu.cloud0.z > 0.0) {
            // Keep crisp dark cobalt-blue `fa_glazing` + `cg_apply` street-level reflections intact
            // (`04`, `05b`, `09`) while adding only a delicate upper-sky sunlit cloud modulation so
            // shaded north-facing residential bay windows stay deep glossy blue instead of chalky grey.
            let day_g = smoothstep(0.04, 0.22, look.sun.y) * smoothstep(0.10, 0.36, rc.y);
            if (day_g > 0.001) {
                let sky_open = select(1.0, clamp(cg_sky.w, 0.20, 1.0), SF_CANYON_GLASS && cg_sky.w > 0.0);
                let cl_up = normalize(vec3<f32>(rc.x, max(rc.y, 0.12), rc.z) + vec3<f32>(1e-5, 0.0, 0.0));
                let cr = textureSampleLevel(lk_cloud_refl, lk_ao_samp, aaa_hemi_oct_encode(cl_up), 0.6);
                let rc_l = max(lk_luma(rad_c), 0.015);
                let cl_l = lk_luma(max(cr.rgb, vec3<f32>(0.0)));
                let cl_tint = max(cr.rgb, vec3<f32>(0.0)) * min(1.0, (rc_l * 1.25) / max(cl_l, 1e-5));
                rad_c = mix(rad_c, rad_c * (1.0 - 0.22 * clamp(cr.a, 0.0, 1.0)) + cl_tint * 0.22, 0.35 * sky_open * day_g);
            }
        }
// sf:end
// sf:UNIFIED_REFLECT+
        let ccr = clamp(rough, 0.018, 0.08);
        var rad_c: vec3<f32>;
        if (lk_rt_opaque_cov || lk_rt_blend_cov) {
            rad_c = lk_sh(rc) / LK_PI;
        } else {
            var probe_c = vec3<f32>(0.0);
            var has_p_c = false;
            if (fa_probe_on()) {
                probe_c = fa_glazing(rc, world, ccr);
                has_p_c = true;
            } else if (pg && pgs.cover > 0.0) {
                probe_c = pg_reflect(pgs, rc, world, ccr, true);
                has_p_c = true;
            }
            rad_c = lk_unified_env(rc, ccr, world, ng, probe_c, has_p_c, true);
            if (amb && !kitchen) {
                let awc = amb_reflection(av, rc);
                rad_c = rad_c * mix(0.14, 1.0, awc.x) + amb_occluder_light() * (awc.y * 0.65 / LK_PI);
            }
            if (SF_WINDOW_DEPTH && !SF_GLASS_RT && wd_refl.w > 0.0) {
                rad_c = mix(rad_c, wd_refl.rgb, wd_refl.w);
            }
        }
// sf:end
        rad_c = sky_sr_glass_mix(rad_c, ssr, env_i); // (`--screen-reflect`) the trace over the probes
// sf:GARAGE_LIGHTS+
        rad_c = rad_c * gl_e; // (`--garage-enclosure`) attenuate outdoor sky on glass inside covered decks
// sf:end
        let dfg_c = lk_dfg(nvc, ccr);
        // Keep physical clearcoat F0 = 0.04 on street-level kit/GLB windows (hills sit at world.y ~ 60 m,
        // so commercial tower low-E F0 belongs solely in the dedicated `aaa_bldg_on` skyscraper lobe).
        let cc_ind = rad_c * env_i * (0.04 * dfg_c.x + dfg_c.y);
        lk_cc_ind = cc * cc_ind;
        lk_cc_w = vec3<f32>(cc * (0.04 * dfg_c.x + dfg_c.y));
        lk_cc_r = ccr;
        var cc_dir = vec3<f32>(0.0);
        if (nl > 0.0) {
            cc_dir = key * lk_ggx(ncc, v, l, vec3<f32>(0.04), ccr) / max(nl, 1e-4) * max(dot(ncc, l), 0.0);
        }
        lit = lit * (1.0 - cc * fcc) + cc * (cc_ind + cc_dir);
// sf:RT_SHADOWS+
        var cc_dir_u = vec3<f32>(0.0);
        if (nl > 0.0) {
            cc_dir_u = lk_key_unsh * lk_ggx(ncc, v, l, vec3<f32>(0.04), ccr) / max(nl, 1e-4) * max(dot(ncc, l), 0.0);
        }
        lk_sun_u = lk_sun_u * (1.0 - cc * fcc) + cc * cc_dir_u;
// sf:end
    }
    if (coat_on) {
        // (`--look cinematic`, stage L3) car paint's clearcoat (set by
        // agents_draw.wgsl): F0 0.04 on the geometry normal, its own
        // roughness (grime roughens it), the base attenuated by 1 - coat x F;
        // the sky or the probe grid along its reflection (the street where the
        // screen-space reflection finds it), the key, and the street's lights
        // (gathered in the clusters' loop, `sky_coat_lights`).
        // Keep car clearcoat reflections smooth on `n` when `ng` carries the flat geometric
        // triangle normal for shadow bias (`lk_no_contact_shadow`), preserving `ng` for streets.
        let coat_n = select(ng, n, lk_no_contact_shadow);
        let ccr = sky_coat_rough;
        let nvc = max(dot(coat_n, v), 1e-4);
        let fcc = 0.04 + 0.96 * pow(1.0 - nvc, 5.0);
        let rc = reflect(-v, coat_n);
        var rad_c = mix(lk_sh(rc) / LK_PI, lk_sky_sample(rc), 1.0 - lk_smooth(0.15, 0.5, ccr));
        if (pg && pgs.cover > 0.0) {
            rad_c = mix(rad_c, pg_reflect(pgs, rc, world, ccr, false), pgs.cover);
        }
        var rad_ce = rad_c * env_s;
        if (SF_CAR_MATERIALS && amb && sky_coat_env > 0.0) {
            // (`--car-materials`) the lacquer's environment as the base's: by the
            // sky the ambient volume sees along it (a car under a deck reflects the deck)
            let awc = amb_reflection(av, rc);
            rad_ce = rad_ce * awc.x + amb_occluder_light() * (env_s * awc.y / LK_PI);
        }
// sf:GARAGE_LIGHTS+
        rad_ce = rad_ce * gl_e; // (`--garage-enclosure`) attenuate outdoor sky clearcoat inside covered decks
// sf:end
        rad_c = mix(rad_ce, ssr.rgb, ssr.a); // the street it stands on, where the reflection finds it
        let dfg_c = lk_dfg(nvc, ccr);
        var cc_dir = vec3<f32>(0.0);
        if (nl > 0.0) {
            cc_dir = key * lk_ggx(coat_n, v, l, vec3<f32>(0.04), ccr) / max(nl, 1e-4) * max(dot(coat_n, l), 0.0);
        }
        var coat_l = sky_coat_lights;
// sf:AAA_BUILDINGS+
        if (SF_AAA_BRDF) {
            // Suppress grazing-angle 1/max(nl, 1e-3) clearcoat fireflies on vehicles at night (`06b_night_street`).
            let c_cap = 5.5 / max(look.key.w, 0.1);
            let c_lum = lk_luma(coat_l);
            if (c_lum > c_cap) {
                coat_l = coat_l * (c_cap / max(c_lum, 1e-5));
            }
        }
// sf:end
        lit = lit * (1.0 - sky_coat * fcc) + sky_coat * (rad_c * (0.04 * dfg_c.x + dfg_c.y) * ao + cc_dir + coat_l);
// sf:RT_SHADOWS+
        var car_cc_u = vec3<f32>(0.0);
        if (nl > 0.0) {
            car_cc_u = lk_key_unsh * lk_ggx(ng, v, l, vec3<f32>(0.04), ccr) / max(nl, 1e-4) * max(dot(ng, l), 0.0);
        }
        lk_sun_u = lk_sun_u * (1.0 - sky_coat * fcc) + sky_coat * car_cc_u;
// sf:end
    }
    if (glass) {
        let fv = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
        alpha = mix(alpha, 1.0, fv);
        if (SF_GLASS_RT && (m.flags & F_BLEND) != 0u && !kitchen && (m.flags & F_THIN_GLASS) == 0u) {
            // (`--glass-rt`) Physically conserved Fresnel reflection + background transmission under
            // hardware `ALPHA_BLENDING` (`src * alpha + dst * (1 - alpha)`): scale reflections by
            // `1 / alpha` so transparent storefront/lobby glass never loses 70-80% of its reflection at normal incidence.
            let fv_g = clamp(lk_luma(fss), fv, 1.0);
            alpha = clamp(mix(s.alpha, 1.0, fv_g), 0.08, 1.0);
            lit = lit + (indirect_s + direct_s) * (1.0 / alpha - 1.0);
        }
// sf:INTERIOR_PBR+
        if (LK_INTERIOR_PBR && sm_enc > 0.05 && (m.flags & F_BLEND) != 0u) {
            // (`--interior-pbr`) a bottle's rim thickness and its highlights take opacity.
            let rim_t = pow(1.0 - nv, 2.2);
            let spec_hi = smoothstep(0.35, 2.2, lk_luma(local_lit)) * sm_bottle_sp;
            alpha = clamp(alpha + (rim_t * 0.28 + spec_hi * 0.65) * (1.0 - alpha), 0.0, 1.0);
        }
// sf:end
        if ((m.flags & F_THIN_GLASS) != 0u) {
            let fv_t = select(fv, clamp(lk_luma(fss), fv, 1.0), SF_GLASS_RT);
            alpha = clamp(1.0 - (1.0 - fv_t) * (1.0 - m.thin_absorption), 0.04, 1.0);
            lit = select(indirect_s + direct_s, (indirect_s + direct_s) / alpha, SF_GLASS_RT && (m.flags & F_BLEND) != 0u);
// sf:RT_SHADOWS+
            lk_sun_u = vec3<f32>(0.0);
// sf:end
        }
    }
    // three's range fog on view depth.
    var vd = lk_vd;
    if (frame.copy_step.z > 0.5) {
        vd = distance(world, frame.cam_pos.xyz); // probe pass
    }
    // the JS post chain's aerial path density (post-chain.js aerial
    // stage, not ported before): the haze thins with height (scale height
    // 400 m, a 20 m dead band), so a ray climbing or falling |dh| metres
    // crosses vd (1 - e^-u) / u of it, u = (|dh| - 20) / 400.
    if (frame.copy_step.z < 0.5 && skyu.flags.x != 0u) {
        let u = max(abs(world.y - look.cam_pos.y) - 20.0, 0.0) / 400.0;
        if (u > 1e-2) {
            vd = vd * (1.0 - exp(-u)) / u;
        }
    }
    var fog = lk_smooth(look.fog.x, look.fog.y, lm_fog_depth(m, vd)); // the set's capped sight distance
// sf:GARAGE_LIGHTS+
    // (`--garage-enclosure`) outdoor marine-layer sky haze does not fill a covered parking deck.
    fog = fog * gl_e;
// sf:end
// sf:AAA_AERIAL+
    if (frame.copy_step.z < 0.5 && skyu.atmo2.x > 0.5 && skyu.flags.w == 1u) {
        fog = 0.0; // physical volume aerial perspective owns atmospheric attenuation (zero double-fog)
    }
// sf:end
    lk_fog_out = fog; // (`--people-shading`)
    lit = mix(lit, look.fog_color.xyz, fog);
    // the radiance probe (`lk_probe`): one term of the light in place of the whole
    if (look.ao_params.z > 9.5) {
        lit = lk_probe(i32(round(look.ao_params.z)), lit, direct_d, direct_s, indirect_d, indirect_s, bounce + m.emissive.rgb + rm_emit, s.albedo);
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = false;
    aaa_glass_cov = 0.0;
    aaa_bldg_top_y = 0.0;
// sf:end
// sf:WINDOW_SUNLIGHT+
    lk_win_f0 = 0.0;
// sf:end
// sf:RT_SHADOWS+
    var lk_rt_k = vec4<f32>(lk_sun_u * (1.0 - fog), lk_sun_vis);
    if (look.ao_params.z > 9.5) {
        lk_rt_k = vec4<f32>(0.0);
    }
// sf:end
    lk_no_contact_shadow = false;
    // RT_GI_HOOK
    return vec4<f32>(lit, alpha);
}

// The radiance probe (EO_AO_DEBUG = 10 + term; eo-look `probe`): a surface draws
// one term of its scene-linear radiance in place of the whole, before the
// aerial perspective and the camera, and the camera writes the radiance
// log-encoded (look_camera.wgsl `cam_probe_encode`) so a capture reads back
// in the look's units. Terms: 10 all (as drawn), 11 the sun's diffuse, 12 the
// sun's specular, 13 the sky's and the ground's diffuse (the environment's
// irradiance), 14 the sky's specular, 15 the bounce (the scene's and the
// sea's reflected light, emission), 16 none (what is left is the aerial
// in-scatter over the surface), 17 a unit white (the aerial transmittance
// plus the in-scatter), 18 the surface's diffuse albedo as shaded (the critic
// tools' material mask: a green-dominant albedo is vegetation, a grey one
// asphalt or stone). Not split: the street lamps and headlamps
// (`sky_local_lights`), the glass clearcoat and the set's capped-sight fog are
// in term 10 only, so the single terms do not add up to it at night, on glass,
// or under thick set fog.
fn lk_probe(term: i32, all: vec3<f32>, sun_d: vec3<f32>, sun_s: vec3<f32>, sky_d: vec3<f32>, sky_s: vec3<f32>, bounce: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    switch (term) {
        case 11: { return sun_d; }
        case 12: { return sun_s; }
        case 13: { return sky_d; }
        case 14: { return sky_s; }
        case 15: { return bounce; }
        case 16: { return vec3<f32>(0.0); }
        case 17: { return vec3<f32>(1.0); }
        case 18: { return albedo; }
        default: { return all; }
    }
}
