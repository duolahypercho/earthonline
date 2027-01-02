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
// Reserve oil interference for explicitly authored spill patches.
const ENV_FUEL_SPILL: i32 = 11;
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
// sf:WATER_WAVES+
// Unpolarized air/freshwater reflectance. Use the same wave normal for
// reflection, bed refraction and the transmission of direct light.
fn lake_fresnel(mu: f32) -> f32 {
    let ior = 1.333;
    let c = clamp(mu, 0.0, 1.0);
    let ct = sqrt(1.0 - (1.0 - c * c) / (ior * ior));
    let rs = (c - ior * ct) / (c + ior * ct);
    let rp = (ior * c - ct) / (ior * c + ct);
    return 0.5 * (rs * rs + rp * rp);
}
// sf:end
// sf:PALACE_LAGOON+
const ENV_PALACE_LAGOON: i32 = 10;

// Player-view response for the sheltered lagoon. Retain the freshwater
// normal-incidence reflectance and widen the grazing lobe for the low bank.
// Use the same share for reflected light and transmission through the water.
fn lk_lagoon_fresnel(cosine: f32) -> f32 {
    let grazing = 1.0 - clamp(cosine, 0.0, 1.0);
    return 0.0204 + 0.9796 * grazing * grazing * (0.80 + 0.20 * grazing);
}
// sf:end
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

// sf:LIQUID_MICRO+
// (`--liquid-micro`) Nested Cascade 1 micro-ripple state (R: h, GB: precomputed dh/dx & dh/dz, A: v_y).
@group(1) @binding(29) var lx_liquid_micro: texture_2d<f32>;

fn lq_micro_grad_h(xz: vec2<f32>) -> vec2<f32> {
    if (!SF_LIQUID_MICRO || look.lx[25].w <= 1.5) {
        return vec2<f32>(0.0);
    }
    let p = i32(look.lx[25].x + 0.5);
    let rx = f32(p & 7);
    let rz = f32((p >> 3) & 7);
    let m_orig = look.lx[24].xy + vec2<f32>(80.0 + rx * 0.125, 80.0 + rz * 0.125);
    let m_uv = (xz - m_orig) * (1.0 / 32.0);
    let m_edge = min(min(m_uv.x, 1.0 - m_uv.x), min(m_uv.y, 1.0 - m_uv.y));
    if (m_edge <= 0.01) {
        return vec2<f32>(0.0);
    }
    let mw = lk_smooth(0.01, 0.16, m_edge);
    return textureSampleLevel(lx_liquid_micro, lk_ao_samp, m_uv, 0.0).gb * (0.30 * mw);
}
// sf:end
// sf:LIQUID_MICRO-
fn lq_micro_grad_h(xz: vec2<f32>) -> vec2<f32> { return vec2<f32>(0.0); }
// sf:end

// sf:LIQUID_PHYSICS+
// (`--liquid-physics`) Unified camera-local 2D liquid SWE state & 4-channel phase memory
// helpers (group 1 bindings 26-27, plus optional Cascade 1 micro-ripple binding 29).
// Fast uniform & window-bounds early-out before every texture tap keeps Apple AGX VGPR
// pressure and texture bandwidth minimal across dry city passes.
fn lq_active() -> bool {
    return SF_LIQUID_PHYSICS && look.lx[25].w > 0.5;
}

fn lq_coastal_active() -> bool {
    return SF_LIQUID_PHYSICS && look.lx[25].w > 0.5 && look.lx[25].z > 0.5;
}

fn lq_uv(xz: vec2<f32>) -> vec2<f32> {
    return (xz - look.lx[24].xy) * look.lx[24].z;
}

fn lq_window_w(xz: vec2<f32>) -> f32 {
    if (!lq_active()) {
        return 0.0;
    }
    let uv = lq_uv(xz);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    return lk_smooth(0.02, 0.20, edge);
}

fn lq_state(xz: vec2<f32>) -> vec4<f32> {
    if (!lq_active()) {
        return vec4<f32>(0.0);
    }
    let uv = lq_uv(xz);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998) {
        return vec4<f32>(0.0);
    }
    return textureSampleLevel(lx_liquid_state, lk_ao_samp, uv, 0.0);
}

fn lq_phase(xz: vec2<f32>) -> vec4<f32> {
    if (!lq_active()) {
        return vec4<f32>(0.0);
    }
    let uv = lq_uv(xz);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998) {
        return vec4<f32>(0.0);
    }
    return textureSampleLevel(lx_liquid_phase, lk_ao_samp, uv, 0.0);
}

fn lq_grad_h(xz: vec2<f32>) -> vec2<f32> {
    if (!lq_active()) {
        return vec2<f32>(0.0);
    }
    let uv = lq_uv(xz);
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99) {
        return vec2<f32>(0.0);
    }
    // Lean 3-tap centered L-stencil on Cascade 0 (cuts texture taps by 25% vs 4-tap)
    // plus 1-tap precomputed Cascade 1 micro-ripple gradient when active.
    let cell = max(look.lx[25].y, 0.25);
    let du = cell * look.lx[24].z;
    let uv0 = uv - vec2<f32>(0.5 * du);
    let hc = textureSampleLevel(lx_liquid_state, lk_ao_samp, uv0, 0.0).r;
    let hr = textureSampleLevel(lx_liquid_state, lk_ao_samp, uv0 + vec2<f32>(du, 0.0), 0.0).r;
    let hu = textureSampleLevel(lx_liquid_state, lk_ao_samp, uv0 + vec2<f32>(0.0, du), 0.0).r;
    return vec2<f32>(hr - hc, hu - hc) / cell + lq_micro_grad_h(xz);
}
// sf:end
// sf:LIQUID_PHYSICS-
fn lq_active() -> bool { return false; }
fn lq_coastal_active() -> bool { return false; }
fn lq_window_w(xz: vec2<f32>) -> f32 { return 0.0; }
fn lq_state(xz: vec2<f32>) -> vec4<f32> { return vec4<f32>(0.0); }
fn lq_phase(xz: vec2<f32>) -> vec4<f32> { return vec4<f32>(0.0); }
fn lq_grad_h(xz: vec2<f32>) -> vec2<f32> { return vec2<f32>(0.0); }
// sf:end
const LK_LAMP_MAP_SIZE: f32 = 3072.0;
const LK_LAMP_MAP_TEXEL_M: f32 = 8.0;
const LK_LAMP_MAP_ORIGIN_M: f32 = -12288.0;

// sf:TAA_POLISH+
// (`--taa-polish`) Tokuyoshi-Kaplanyan geometric normal-variance specular AA:
// `lk_spec_aa_var` holds `min(0.5 * (|dpdx(n)|^2 + |dpdy(n)|^2), 0.18)` evaluated in
// uniform control flow at the fragment entry point and folded into GGX roughness here.
var<private> lk_spec_aa_var: f32 = 0.0;
// sf:PBR_SPECULAR_AA+
var<private> pbr_normal_variance: f32;

fn pbr_variance(dx: vec3f, dy: vec3f) -> f32 {
    return min(0.5 * (dot(dx, dx) + dot(dy, dy)), 0.18);
}
// sf:TAA_POLISH|PBR_SPECULAR_AA+
fn lk_spec_aa_rough(r: f32, sigma2: f32) -> f32 {
    return sqrt(clamp(r * r + sigma2, 0.0009, 1.0));
}
// sf:end

// Both channels share the footprint, filtering and twilight gain.
// Only the opt-in dual map has a G channel with per-unit output.
fn lk_lamp_channel(lux: vec2f, flags: u32) -> f32 {
// sf:SOURCE_LIGHTING+
    return select(lux.r, lux.g, LU_ON && (flags & LU_BIT) != 0u);
// sf:SOURCE_LIGHTING-
    return lux.r;
// sf:end
}

fn lk_lamp_texel(uv: vec2f) -> f32 {
    return lk_lamp_channel(textureSampleLevel(lk_lamp_map, lk_ao_samp, uv, 0.0).rg, skyu.flags.x);
}

// A single outgoing diffuse pool on the receiving street. Clustered
// lights end at far_z, so finish the handover on that plane. Probes
// draw no local lights. All other receivers keep their normal shading.
fn lk_pool_share(z: f32, far_z: f32, probe: bool) -> f32 {
// sf:SOURCE_LIGHTING+
    return select(smoothstep(far_z - 4., far_z, z), 1., probe);
// sf:SOURCE_LIGHTING-
    return select(smoothstep(far_z - 2., far_z + 2., z), 1., probe);
// sf:end
}

/// (`true_sky_level`) set by `look_light`; 0 where a module has no sky uniform.
var<private> lk_grey_city: f32 = 0.0;

// `--city-lights` (far_wear.rs). Here, not in rooms.wgsl: every module that
// holds this file names it, also those without the rooms (agents, props).
const CL_ON: bool = false;
// (`--city-lights`) the light the street lamps give a street, past the frame's own lamp
// lights: the lux of a lit street's mean where the lamp map's pools fall short of it (IES
// RP-8 practice: about 8 lux on a residential street, 22 on an arterial), for the roadway
// and the foot of the walls. `w`: 1 on an arterial (16 m either side of its line, from the
// city's own roads), which also carries traffic.
const CL_ART_N: u32 = 16u;
const CL_ART = array<vec4<f32>, 16>(
    vec4<f32>(-1494.0, 1755.0, -625.0, 956.0),
    vec4<f32>(-625.0, 956.0, 285.0, 50.0),
    vec4<f32>(285.0, 50.0, 2206.0, -1865.0),
    vec4<f32>(2371.0, -1760.0, 614.0, -5.0),
    vec4<f32>(614.0, -5.0, -26.0, 1420.0),
    vec4<f32>(-26.0, 1420.0, 94.0, 3315.0),
    vec4<f32>(-512.0, -2996.0, -329.0, -1861.0),
    vec4<f32>(-329.0, -1861.0, 6.0, 328.0),
    vec4<f32>(-3951.0, -342.0, -2140.0, -521.0),
    vec4<f32>(-2140.0, -521.0, -166.0, -852.0),
    vec4<f32>(1527.0, -914.0, 2416.0, -20.0),
    vec4<f32>(2416.0, -20.0, 2592.0, 389.0),
    vec4<f32>(500.0, -2737.0, 1414.0, -1939.0),
    vec4<f32>(1393.0, -2999.0, 1907.0, -2379.0),
    vec4<f32>(1907.0, -2379.0, 2258.0, -1885.0),
    vec4<f32>(2258.0, -1885.0, 2574.0, -1410.0));
const CL_LUX_STREET: f32 = 8.0;
const CL_LUX_ARTERIAL: f32 = 22.0;

fn cl_arterial(xz: vec2<f32>) -> f32 {
    var on = 0.0;
    for (var i = 0u; i < CL_ART_N; i = i + 1u) {
        var art = CL_ART;
        let s = art[i];
        let ab = s.zw - s.xy;
        let h = clamp(dot(xz - s.xy, ab) / max(dot(ab, ab), 1.0), 0.0, 1.0);
        on = max(on, 1.0 - smoothstep(14.0, 22.0, distance(xz, s.xy + ab * h)));
    }
    return on;
}

// How far a person's screen bounce is capped as the city's is at night (0: not;
// set by agents_draw.wgsl under `--people-city-light`).
var<private> lk_person_night_cap: f32 = 0.0;
// the far street lamps' colour (x units per lux x lamps on) and their gain over `xz`
fn lk_far_lamp(xz: vec2<f32>) -> vec4<f32> {
    // (`far_pool_gain`, natural_sky.rs; 0 reads as 1) the far pools lifted against the dusk sky
    var far_gain = select(1.0, skyu.more.w, skyu.more.w > 0.0);
    if (skyu.lamps.x > 0.0) {
        // (`lamp_optics`) the same share as the near lamps' pools (sky_common.wgsl), so no
        // line shows where the far map takes over; no lift past the night's own strength
        far_gain = sky_dusk_lamp_share(look.sun.y, skyu.lamps.x);
    }
    var lamp_rgb = skyu.spare.rgb;
    if (skyu.fog2.z > 0.0) {
        // (`--night-colors`) the lit road under a district's lamps carries their colour
        lamp_rgb = sky_district_lamp(xz) * dot(lamp_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    }
    return vec4<f32>(lamp_rgb, far_gain);
}

// (`--city-lights`) the lamps' light on the foot of a wall past the frame's lamp lights: 0.6
// of the street's illuminance on the upright face at the pavement, gone by 12 m up. Radiance
// per albedo; `up` metres above the building's foot.
fn lk_far_wall_light(world: vec3<f32>, n: vec3<f32>, up: f32) -> vec3<f32> {
    if (!CL_ON || TRUE_SOURCES || LK_FL_ON || skyu.spare.w <= 0.0 || up < -1.0 || up > 12.0) {
        return vec3<f32>(0.0);
    }
    let vz = dot(world - skyu.eye.xyz, skyu.cam_fwd.xyz);
    let w = lk_pool_share(vz, skyu.cluster.y, frame.copy_step.z > 0.5);
    if (w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let at = world.xz + n.xz * 7.0; // the street it faces
    let uv = (at - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / (LK_LAMP_MAP_TEXEL_M * LK_LAMP_MAP_SIZE);
    let lux = max(lk_lamp_texel(uv), mix(CL_LUX_STREET, CL_LUX_ARTERIAL, cl_arterial(at)));
    let lamp = lk_far_lamp(at);
    return lamp.rgb * (lamp.w * 0.6 * lux * (1.0 - smoothstep(2.0, 12.0, up)) * w / LK_PI) * select(1.0, EO_LIGHT_LOCAL_GAIN, EO_LIGHT_ENV_ACTIVE);
}

// (`--far-lamp-light`, far_wear.rs) The lamps' light past the frame's own lamps, on every surface
// that is not a street (those take `lk_far_street_light`), with no distance of its own: the lamp
// map's lux, its alpha none, its blue the lux times the lamps' foot height, so a surface knows how
// high it stands over the street. Ground takes all of it, an upright face 0.6 of the street's in
// front of it, gone between 2 and 10 m up. Over everything the city's own glow, sent back by haze
// and cloud: Berlin's inner city measures 0.02-0.07 lux of it clear and 0.14-0.8 lux overcast
// (Jechow et al. 2022, arXiv 2202.08258, table 1).
const LK_FL_ON: bool = false;
const LK_FL_OUT_M: f32 = 6.0;
const LK_FL_WALL: f32 = 0.6;
const LK_FL_UP_M: vec2<f32> = vec2<f32>(2.0, 10.0);
const LK_FL_GLOW_LUX: vec2<f32> = vec2<f32>(0.05, 0.3);
var<private> lk_far_street_done: bool = false;

// (`--far-lamp-light`) the lower storeys of the fronts, near as far: the street lamps wash them with
// about a fifth of the street's own lux (1 to 5 lx), gone by 12 m over the lamps' feet
const LK_FL_FRONT: f32 = 0.2;
const LK_FL_FRONT_M: vec2<f32> = vec2<f32>(7.0, 12.0);

fn lk_lamp_front(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (!LK_FL_ON || TRUE_SOURCES || skyu.spare.w <= 0.0 || abs(n.y) > 0.5) {
        return vec3<f32>(0.0);
    }
    let at = world.xz + n.xz * LK_FL_OUT_M;
    let uv = (at - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / (LK_LAMP_MAP_TEXEL_M * LK_LAMP_MAP_SIZE);
    let t = textureSampleLevel(lk_lamp_map, lk_ao_samp, uv, 0.0);
    let up = world.y - t.b / max(t.r, 1e-3);
    let lamp = lk_far_lamp(at);
    let lux = lk_lamp_channel(t.rg, skyu.flags.x) * lamp.w * LK_FL_FRONT * (1.0 - smoothstep(LK_FL_FRONT_M.x, LK_FL_FRONT_M.y, up));
    return lamp.rgb * (lux / LK_PI) * select(1.0, EO_LIGHT_LOCAL_GAIN, EO_LIGHT_ENV_ACTIVE);
}

/// Outgoing radiance per albedo.
fn lk_far_lamp_surface(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (!LK_FL_ON || skyu.spare.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let at = world.xz + n.xz * LK_FL_OUT_M;
    let lamp = lk_far_lamp(at);
    var lux = mix(LK_FL_GLOW_LUX.x, LK_FL_GLOW_LUX.y, clamp(look.wx.x, 0.0, 1.0)) * (0.5 + 0.5 * n.y);
    let vz = dot(world - skyu.eye.xyz, skyu.cam_fwd.xyz);
    var w = lk_pool_share(vz, skyu.cluster.y, frame.copy_step.z > 0.5);
    // (`--true-sources`) a lamp the full list leaves out lights its walls from the map, as it
    // does the ground (`lk_far_street_light`): without this a hill's fronts are black from the
    // list's reach to the clusters' far plane
    if (TRUE_SOURCES) {
        let reach = lk_list_reach();
        if (reach > 0.0) { w = max(w, smoothstep(0.85 * reach, reach, distance(world, skyu.eye.xyz))); }
    }
    if (w > 0.0 && !lk_far_street_done) {
        let uv = (at - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / (LK_LAMP_MAP_TEXEL_M * LK_LAMP_MAP_SIZE);
        let t = textureSampleLevel(lk_lamp_map, lk_ao_samp, uv, 0.0);
        let up = world.y - t.b / max(t.r, 1e-3);
        let face = mix(LK_FL_WALL, 1.0, clamp(n.y, 0.0, 1.0)) * clamp(1.0 + n.y, 0.0, 1.0);
        lux = lux + lk_lamp_channel(t.rg, skyu.flags.x) * lamp.w * face * (1.0 - smoothstep(LK_FL_UP_M.x, LK_FL_UP_M.y, up)) * w;
    }
    return lamp.rgb * (lux / LK_PI) * select(1.0, EO_LIGHT_LOCAL_GAIN, EO_LIGHT_ENV_ACTIVE);
}

// (light_list.rs) the frame list's reach, the clusters' last word (sky_lights.wgsl; 0: all kept)
fn lk_list_reach() -> f32 {
    return bitcast<f32>(sky_clusters[arrayLength(&sky_clusters) - 1u]);
}

// (`--far-street-light`) a street's light from its lamps' pools past the frame's
// lamp lights: the map's lux at the point, as outgoing Lambert radiance per albedo,
// where the clustered lights stop (sky_light.wgsl `sky_local_lights_ao`: past the
// clusters' far plane in forward depth, `skyu.cluster.y`), over a band of a few metres.
fn lk_far_street_light(world: vec3<f32>, eye: vec3<f32>) -> vec3<f32> {
    if (skyu.spare.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let vz = dot(world - skyu.eye.xyz, skyu.cam_fwd.xyz);
    var w = lk_pool_share(vz, skyu.cluster.y, frame.copy_step.z > 0.5);
    // (light_list.rs) a full light list leaves out the lamps past its reach, fading over the last
    // 15 %: the pool takes exactly that over, so the ground's light has no gap
    let reach = lk_list_reach();
    if (reach > 0.0) {
        w = max(w, smoothstep(0.85 * reach, reach, distance(world, skyu.eye.xyz)));
    }
    if (w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let uv = (world.xz - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / (LK_LAMP_MAP_TEXEL_M * LK_LAMP_MAP_SIZE);
    var lux = lk_lamp_texel(uv);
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
    lk_far_street_done = true;
    var traffic = vec3<f32>(0.0);
    if (CL_ON && !TRUE_SOURCES) {
        // the street's mean light where the pools fall short of it, and on an arterial the
        // traffic's head lamps (white, 6 lux over the carriageway) and tail lamps (red)
        let art = cl_arterial(world.xz);
        lux = max(lux, mix(CL_LUX_STREET, CL_LUX_ARTERIAL, art));
        traffic = art * (vec3<f32>(6.0) + vec3<f32>(2.5, 0.05, 0.02));
    }
    let lamp = lk_far_lamp(world.xz);
    let lamp_rgb = lamp.rgb;
    let far_gain = lamp.w;
    let unit = dot(lamp_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let pool = (lamp_rgb * (far_gain * lux) + traffic * unit) * (w / LK_PI) * select(1.0, EO_LIGHT_LOCAL_GAIN, EO_LIGHT_ENV_ACTIVE);
// sf:SOURCE_LIGHTING+
    // A lamp's diffuse return belongs with local light. Routing through
    // surface emission would apply the emissive gain a second time.
    sky_street_pool = vec4f(pool, select(0., w, lux > 0.));
    return vec3f(0.);
// sf:SOURCE_LIGHTING-
    return pool;
// sf:end
}

// sf:POOL_RETURN+
// (`--pool-return`, with `--source-lighting`) The street's return of its lamps'
// pools onto what stands over it, past the near lamps' bounce lights
// (sky_lights.wgsl `lt_bounce`, which fade out from 40 m to 80 m of the eye:
// the rig's night fill stood for the return from there on, and source lighting
// took that fill out). The lit street as a Lambertian plane: it sends back
// `LK_POOL_RETURN_RHO` (eo-sky lamp_bounce GROUND_REFLECTANCE) of the lamp
// map's lux, and a surface takes the share of its hemisphere the ground fills,
// (1 - n.y) / 2: half for a wall, all for a soffit, none for level ground
// (whose light is the lamps' own). The map is read one texel in front of the
// surface: the street it faces, not the ground under its own wall. Irradiance
// in the frame's lamp units (`skyu.spare.rgb`: the pools' colour by their
// units per lux and the lamps lit, as `lk_far_street_light` reads it).
const LK_POOL_RETURN_RHO: f32 = 0.15;
// sky.rs BOUNCE_NEAR_M and BOUNCE_FAR_M, SKY_LAMP_BOUNCE_BIT
const LK_POOL_RETURN_NEAR_M: vec2<f32> = vec2<f32>(40.0, 80.0);
const LK_POOL_RETURN_BOUNCE_BIT: u32 = 67108864u;

fn lk_pool_return(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (skyu.spare.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ground = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    // where the near lamps' bounce lights are drawn, they return the pools themselves
    let near_bounce = (skyu.flags.x & LK_POOL_RETURN_BOUNCE_BIT) != 0u;
    let far = select(1.0, smoothstep(LK_POOL_RETURN_NEAR_M.x, LK_POOL_RETURN_NEAR_M.y, distance(world, skyu.eye.xyz)), near_bounce);
    if (ground * far <= 0.0) {
        return vec3<f32>(0.0);
    }
    let at = world.xz + n.xz * LK_LAMP_MAP_TEXEL_M;
    let uv = (at - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / (LK_LAMP_MAP_TEXEL_M * LK_LAMP_MAP_SIZE);
    let lux = lk_lamp_texel(uv);
    return skyu.spare.rgb * (lux * LK_POOL_RETURN_RHO * ground * far) * select(1.0, EO_LIGHT_LOCAL_GAIN, EO_LIGHT_ENV_ACTIVE);
}
// sf:end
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
    let a = lk_lamp_texel(vec2<f32>(h0.x, h0.y));
    let b = lk_lamp_texel(vec2<f32>(h1.x, h0.y));
    let c = lk_lamp_texel(vec2<f32>(h0.x, h1.y));
    let d = lk_lamp_texel(vec2<f32>(h1.x, h1.y));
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
    let m = 0.25 * (lk_lamp_texel((p + vec2<f32>(s, 0.0) - o) * k)
        + lk_lamp_texel((p - vec2<f32>(s, 0.0) - o) * k)
        + lk_lamp_texel((p + vec2<f32>(0.0, s) - o) * k)
        + lk_lamp_texel((p - vec2<f32>(0.0, s) - o) * k));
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
// sf:CINEMATIC_REFLECTIONS&WAVE_OPTICS+
    sky = at_view_color(lk_atmo_view, lk_ao_samp, sky, up, skyu.atmo.xyz, skyu.atmo4.rgb,
                        skyu.atmo3.x, max(skyu.cloud0.z, skyu.prev_eye.w), SF_PHOTOREAL);
// sf:end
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

// With full physical daylight, the analytic dome and street field have
// zero weight. Below the horizon blend the physical sky is precisely the
// SH fallback we already have, including its ground term.
fn lk_surface_sky(r: vec3f, below: vec3f, sharp: f32) -> vec3f {
    if (sharp == 0.) { return below; }
    if (lk_phys() == 1.) {
        if (r.y <= -0.03) { return below; }
        return mix(below, lk_phys_sky(r), sharp);
    }
    return mix(below, lk_sky_spec(r, lk_sky_sample(r)), sharp);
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

// CIE overcast sky, L(w) proportional to 1 + 2 w.y. Integrating the
// cosine-weighted linear term over the intersection of the two hemispheres
// gives the Lambert phase function. Normalize to the horizontal meter.
fn lk_overcast_sky(y: f32) -> f32 {
    let mu = clamp(y, -1., 1.);
    // The cosine integral has closed forms for axis-aligned receivers.
    if (transport_fast()) {
        if (mu == 0.) { return (1.5 + 4. / LK_PI) / 7.; }
        if (abs(mu) == 1.) { return max(mu, 0.); }
    }
    let phase = (sqrt(max(0., 1. - mu * mu)) + acos(-mu) * mu) / LK_PI;
    return (1.5 * (1. + mu) + 4. * phase) / 7.;
}

// Horizontal first moments from ambient_bake::coefficients and the sky's
// irradiance SH. Remove the component along the normal already counted by
// amb_vis. For a half sky open toward +X, ax = 1/4 and the cosine-weighted
// first moment on an upward surface is 2/(3 pi). Limit this approximation
// by both the available and the blocked light, per colour channel.
fn lk_sky_covariance(aperture: vec2f, n: vec3f, visible: f32, open: vec3f, east: vec3f, south: vec3f) -> vec3f {
    // A symmetric opening has zero directional correction for any sky.
    if (transport_fast() && all(aperture == vec2f(0.))) { return vec3f(0.); }
    let a = aperture - n.xz * dot(n.xz, aperture);
    let total = max(0., (1. + n.y) * .5);
    let share = clamp(visible / max(total, 1e-5), 0., 1.);
    let delta = (a.x * east + a.y * south) * (8. / (3. * LK_PI)) * total;
    return clamp(delta, -open * share, open * (1. - share));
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
    let z_lsb = select(0.0, -1.5 / 65535.0, SF_Z_STABILIZE);
    let z = clip.z + b.y * (1.0 + 1.8 * graz) + z_lsb;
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
// 8-tap true Vogel disc (r = sqrt((i + 0.5) / 8), theta = i * golden angle) for narrow
// penumbrae (rf <= 2.3 texels): 8 overlapping 2x2 bilinear hardware PCF taps cover 32
// texels across an area of <= 16.6 texels^2 (2x oversampled, continuous soft edge).
const PS_FILTER_DISC_8: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>(0.250000, 0.000000),
    vec2<f32>(-0.319290, 0.292329),
    vec2<f32>(0.048850, -0.556878),
    vec2<f32>(0.402402, 0.524950),
    vec2<f32>(-0.738515, -0.130762),
    vec2<f32>(0.700039, -0.444329),
    vec2<f32>(-0.236190, 0.869893),
    vec2<f32>(-0.448009, -0.858364),
);

// In shadow texels. The nearest blocker sets the edge even where a second,
// much higher roof overlaps the contact. A bilinear comparison supplies
// reconstruction at zero radius. Retain the slope guard at grazing angles.
fn lk_contact_radius(distance_m: f32, texel_m: f32, limit: f32, grazing: f32) -> f32 {
    let radius = .5 * max(distance_m, 0.) * PS_TAN_DIAMETER / texel_m;
    return min(limit, max(radius, grazing * PS_TENT_TEXELS));
}

fn lk_cascade_soft(c: i32, world: vec3<f32>, uv: vec2<f32>, z: f32, b: vec4<f32>, ng: vec3<f32>) -> f32 {
    let nl = dot(ng, look.key_dir.xyz);
    // On extreme grazing faces where direct sun is nearly parallel to the surface,
    // fall back to the grazing-protected hardware tent.
    if (nl <= select(0.10, 0.04, SF_PHOTOREAL)) {
        return -1.0;
    }
    let g_fade = smoothstep(0.10, 0.42, nl);
    let grazing_pad = (1.0 - clamp(nl, 0.0, 1.0)) * 0.75 * b.y;
    let dims = vec2<f32>(textureDimensions(lk_shadow_map).xy);
    let texel = 1.0 / dims.x;
    // Match search radius cap to the filter cap (6 texels) so the 12 Vogel search taps
    // cover the actual filter footprint densely, and keep a grazing floor so grazing faces
    // stay smoothly filtered instead of collapsing back to the narrow tent.
    let rs_base = clamp(PS_MAX_SPREAD_M / b.z, 1.0, min(PS_MAX_RADIUS_TEXELS, 6.0));
    let rs = min(rs_base, max(rs_base * g_fade, 3.0));
    if (rs <= PS_TENT_TEXELS) {
        return -1.0;
    }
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
    let zb = z + grazing_pad;
    // Fast rotation-free 2-stage hardware 2x2 bilinear PCF early-out BEFORE view_proj/IGN/trig:
    // Stage 1 probes 4 inner axis points (16 texels); if mixed, jump straight to blocker search.
    // Stage 2 probes 4 outer 45-deg diagonal points (32 texels total); if all agree, return
    // 1.0 or 0.0 immediately, skipping mat4*vec4 + IGN + cos/sin + 12-tap search + 16-tap filter.
    let r_in = (0.36 * rs) * texel;
    let gx_in = g.x * r_in;
    let gy_in = g.y * r_in;
    let s4 = textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(r_in, 0.0), c, zb + gx_in)
           + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv - vec2<f32>(r_in, 0.0), c, zb - gx_in)
           + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(0.0, r_in), c, zb + gy_in)
           + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv - vec2<f32>(0.0, r_in), c, zb - gy_in);
// sf:STABLE_SHADOWS+
    var isolated = false;
// sf:end
    if (s4 <= 0.004 || s4 >= 3.996) {
        let r_out = (0.76 * rs) * texel * 0.70710678;
        let o_d0 = vec2<f32>(r_out, r_out);
        let o_d1 = vec2<f32>(-r_out, r_out);
        let gd0 = dot(g, o_d0);
        let gd1 = dot(g, o_d1);
        let s4_out = textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + o_d0, c, zb + gd0)
                   + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv - o_d0, c, zb - gd0)
                   + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + o_d1, c, zb + gd1)
                   + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv - o_d1, c, zb - gd1);
// sf:STABLE_SHADOWS+
        // Both rings can miss a small caster, or the opening in one.
        // Check the receiver itself before declaring uniform sun or shade.
        let lit = s4 >= 3.996 && s4_out >= 3.996;
        if (lit || (s4 <= 0.004 && s4_out <= 0.004)) {
            let centre = textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv, c, zb);
            if ((lit && centre >= 0.999) || (!lit && centre <= 0.001)) {
                return select(0.0, 1.0, lit);
            }
            isolated = true;
        }
// sf:STABLE_SHADOWS-
        if (s4 >= 3.996 && s4_out >= 3.996) {
            return 1.0;
        }
        if (s4 <= 0.004 && s4_out <= 0.004) {
            return 0.0;
        }
// sf:end
    }
// sf:STABLE_SHADOWS+
    // A fixed world point keeps its disc orientation through camera motion,
    // temporal jitter and whole-texel cascade recentering. Use a continuous
    // low-discrepancy phase across the three axes, shared by all cascades.
    let cycles = dot(world, vec3<f32>(1.0, 0.754877666, 0.569840296)) / (4.0 * PS_MAX_SPREAD_M);
    let a = fract(cycles) * 6.2831853;
// sf:STABLE_SHADOWS-
    // Penumbra pixel: compute static IGN phase rotation lazily only when filtering.
    let cp = frame.view_proj * vec4<f32>(world, 1.0);
    let sp = floor((cp.xy / max(cp.w, 1e-6) * vec2<f32>(0.5, -0.5) + 0.5) * vec2<f32>(textureDimensions(lk_ao)) * 2.0);
    let ign = fract(52.9829189 * fract(dot(sp, vec2<f32>(0.06711056, 0.00583715))));
    let a = ign * 6.2831853;
// sf:end
    let rot = vec2<f32>(cos(a), sin(a));
    let base = uv * dims;
    let graz = 1.0 - lk_smooth(0.10, 0.45, nl);
    let rf_max = min(rs, 6.0);
    let rf_floor = min(mix(1.75, 2.35, graz), rf_max);
    let ms = mat2x2<f32>(rot.x, rot.y, -rot.y, rot.x) * rs;
    let contact = transport_enabled(64u);
    let nearest_only = transport_fast() && contact;
    var dz_min = 1e9;
    var dz_sum = 0.0;
    var dz_cnt = 0.0;
    for (var i = 0u; i < PS_SEARCH_TAPS; i = i + 1u) {
        let t = clamp(floor(base + ms * PS_SEARCH_DISC[i]), vec2<f32>(0.0), dims - 1.0);
        let d = textureLoad(lk_shadow_map, vec2<i32>(t), c, 0);
        let zp = zb + dot(g, (t + 0.5 - base) * texel);
        if (d < zp) {
            let h = (zp - d) * b.w;
            if (h > PS_MIN_CASTER_M) {
                dz_min = min(dz_min, h);
                if (!nearest_only) {
                    dz_sum = dz_sum + h;
                    dz_cnt = dz_cnt + 1.0;
                }
            }
        }
    }
    // The contact model uses only the nearest blocker. Retain the exact
    // search taps and let the sentinel represent an empty search.
    if (nearest_only) { dz_cnt = select(0., 1., dz_min < 1e9); }
// sf:STABLE_SHADOWS+
    if (isolated) {
        // The search disc has no centre tap. Resolve a distant, isolated
        // caster even when none of its neighbours contains a depth sample.
        if (dz_cnt < 0.5) {
            let t = clamp(floor(base), vec2<f32>(0.0), dims - 1.0);
            let d = textureLoad(lk_shadow_map, vec2<i32>(t), c, 0);
            dz_min = (zb + dot(g, (t + 0.5 - base) * texel) - d) * b.w;
            dz_sum = dz_min;
            dz_cnt = 1.0;
        }
        // A sub-texel solar radius needs the same contact footprint as
        // the fast path, not a broadened filter across the empty ring.
        if (!contact && 0.5 * dz_min * PS_TAN_DIAMETER <= b.z * PS_TENT_TEXELS) {
            return -1.0;
        }
    }
// sf:end
    // Blend nearest caster with mean caster distance for spatial stability, and keep the
    // filter radius within dense overlapping 2x2 bilinear hardware PCF coverage.
    var rf = rf_floor;
    if (!nearest_only && dz_cnt >= 0.5) {
        let dz = mix(dz_min, dz_sum / dz_cnt, 0.35);
        rf = clamp(0.5 * dz * PS_TAN_DIAMETER / b.z, rf_floor, rf_max);
    }
    if (contact) {
        rf = lk_contact_radius(select(0., dz_min, dz_cnt > 0.), b.z, rf_max, graz);
        if (rf < 0.25) {
            return textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv, c, zb);
        }
    }
    let mf = mat2x2<f32>(rot.x, rot.y, -rot.y, rot.x) * (rf * texel);
    var s = 0.0;
    var wsum = 0.0;
    if (rf <= 2.35) {
        for (var i = 0u; i < 8u; i = i + 1u) {
            let tap = PS_FILTER_DISC_8[i];
            let o = mf * tap;
            let w = exp(-1.25 * dot(tap, tap));
            s = s + w * textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + o, c, zb + dot(g, o));
            wsum = wsum + w;
        }
    } else {
        for (var i = 0u; i < PS_FILTER_TAPS; i = i + 1u) {
            let tap = PS_FILTER_DISC[i];
            let o = mf * tap;
            let w = exp(-1.25 * dot(tap, tap));
            s = s + w * textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + o, c, zb + dot(g, o));
            wsum = wsum + w;
        }
    }
    return s / max(wsum, 1e-6);
}

// (`--soft-shadows`) the cascades' visibility through the sun's disc while the
// penumbra runs (look.cascade_bias[c].w the cascade's depth range; never in
// the probe pass). Uses static Interleaved Gradient Noise for a full 360 deg
// spatially-ordered phase turn (no temporal crawl, no horizontal Bayer bands)
// and blends cascade splits smoothly.
fn lk_cascades_soft(c0: i32, world: vec3<f32>, ng: vec3<f32>, vd: f32) -> f32 {
// sf:STABLE_SHADOWS+
    var t = 0.0;
    if (LK_SHADOW_BLEND && c0 < 2 && lk_lx_on(LX_BIT_CASCADE_BLEND)) {
        let split = look.cascade_split;
        let end = select(split.x, split.y, c0 == 1);
        let start = select(0.0, split.x, c0 == 1);
        t = lk_smooth(end - (end - start) * LK_CASCADE_BLEND_BAND, end, vd);
    }
    // The incoming map must use the same filter at the end of the blend
    // as when it becomes primary. Only visit it inside the overlap.
    let count = select(1, 2, t > 0.0);
    let graz = 1.0 - lk_smooth(0.02, 0.42, dot(ng, look.key_dir.xyz));
    var vis = 0.0;
    for (var i = 0; i < count; i++) {
        let c = c0 + i;
        let b = look.cascade_bias[c];
        let nb = b.x + b.z * (1.65 * graz);
        let clip = look.cascade_vp[c] * vec4<f32>(world + ng * nb, 1.0);
        let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
        let z = clip.z + select(b.y, b.y * (1.0 + 1.2 * graz) - 1.5 / 65535.0, SF_Z_STABILIZE);
        if (i > 0 && (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || z < 0.0 || z > 1.0)) {
            break;
        }
        var shadow = -1.0;
        if (i == 0 || LK_SUN_PRE || lk_soft_resolves(c, vd)) {
            shadow = lk_cascade_soft(c, world, uv, z, b, ng);
        }
        if (shadow < 0.0) {
            shadow = lk_cascade(c, world, ng, i > 0);
        }
        if (shadow >= 0.0) {
            vis = select(shadow, mix(vis, shadow, t), i > 0);
        }
    }
// sf:STABLE_SHADOWS-
    let b = look.cascade_bias[c0];
    let graz = 1.0 - lk_smooth(0.02, 0.42, dot(ng, look.key_dir.xyz));
    let nb = b.x + b.z * (1.65 * graz);
    let clip = look.cascade_vp[c0] * vec4<f32>(world + ng * nb, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let z = clip.z + select(b.y, b.y * (1.0 + 1.2 * graz) - 1.5 / 65535.0, SF_Z_STABILIZE);
    var vis = lk_cascade_soft(c0, world, uv, z, b, ng);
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
// sf:end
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
// sf:VIRTUAL_SHADOW_MAPS+
// The near cascade's volume supplies every page draw. A miss, a cut or
// insufficient caster coverage leaves the existing cascade authoritative.
fn lk_virtual_page(world: vec3f, ng: vec3f, soft: bool, level: u32) -> f32 {
    let layout_v = look.lx[59];
// sf:VIRTUAL_SHADOW_MAPS&!SUN_CLIPMAP+
    let span = layout_v[2u + level];
// sf:VIRTUAL_SHADOW_MAPS&SUN_CLIPMAP+
    let span = 1.5 * f32(1u << level);
// sf:VIRTUAL_SHADOW_MAPS+
    let interior = layout_v.x - 8.;
    let texel = span / interior;
    let b = look.cascade_bias[0];
    if (texel >= b.z) { return -1.; }
    let grazing = 1. - lk_smooth(0.02, 0.42, dot(ng, look.key_dir.xyz));
    let scale = texel / b.z;
    let p = world + ng * (b.x * scale + texel * 1.65 * grazing);
    let clip = look.cascade_vp[0] * vec4f(p, 1.);
    let dims = f32(textureDimensions(lk_shadow_map).x);
    if (any(abs(clip.xy) > vec2f(1. - 8. / dims)) || clip.z <= 0. || clip.z >= 1.) {
        return -1.;
    }
    let grid = vec2f(dot(p, look.lx[60].xyz), dot(p, look.lx[61].xyz)) / span;
// sf:VIRTUAL_SHADOW_MAPS&!SUN_CLIPMAP+
    let cell = floor(grid) - select(look.lx[62].xy, look.lx[62].zw, level != 0u);
// sf:VIRTUAL_SHADOW_MAPS&SUN_CLIPMAP+
    let origin = look.lx[85u + level / 2u];
    let cell = floor(grid) - select(origin.xy, origin.zw, (level & 1u) != 0u);
// sf:VIRTUAL_SHADOW_MAPS+
    if (any(cell < vec2f(0.)) || any(cell >= vec2f(8.))) { return -1.; }
    let i = level * 64u + u32(cell.y) * 8u + u32(cell.x);
// sf:VIRTUAL_SHADOW_MAPS&!SUN_CLIPMAP+
    let word = u32(look.lx[63u + i / 16u][i / 4u % 4u]);
// sf:VIRTUAL_SHADOW_MAPS&SUN_CLIPMAP+
    let word = u32(look.lx[88u + i / 16u][i / 4u % 4u]);
// sf:VIRTUAL_SHADOW_MAPS+
    let address = (word >> ((i % 4u) * 4u)) & 15u;
    if (address == 0u) { return -1.; }

    let slot = address - 1u;
    if ((bitcast<u32>(layout_v.y) & (1u << slot)) != 0u) { return -1.; }
    let tile = vec2f(f32(slot % 4u), f32(slot / 4u)) * layout_v.x;
    let xy = fract(grid);
    let at = tile + vec2f(4.) + vec2f(xy.x, 1. - xy.y) * interior;
    let posed = vec2f(0., 2. * layout_v.x);
    let z = clip.z + b.y * scale * (1. + 1.8 * grazing) - select(0., 1.5 / 65535., SF_Z_STABILIZE);
    // Nearest blocker over the two depth sets. The solar half angle is
    // shared with the ordinary penumbra. Longer edges use its wider search.
    var radius = 0.5 + 0.35 * grazing;
    if (soft && b.w > 0.) {
        let d = min(textureLoad(lk_shadow_map, vec2i(at), 3, 0),
                    textureLoad(lk_shadow_map, vec2i(at + posed), 3, 0));
        let spread = max(z - d, 0.) * b.w * 0.004655 / texel;
        if (spread > 3.) { return -1.; }
        radius = max(radius, spread * 0.75);
    }
    // The four-pixel guard contains the complete comparison footprint.
    var sum = 0.;
    for (var tap = 0u; tap < 4u; tap++) {
        let offset = vec2f(select(-radius, radius, (tap & 1u) != 0u),
                           select(-radius, radius, (tap & 2u) != 0u));
        let uv = (at + offset) / dims;
        let fixed = textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv, 3, z);
        let moving = textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + posed / dims, 3, z);
        sum += min(fixed, moving);
    }
    return 0.25 * sum;
}
// sf:end

// sf:VIRTUAL_SHADOW_MAPS&SUN_CLIPMAP&!VSM_COMPACT_RECEIVERS+
// The finest resident page from `level` up, or -1: the cascade answers.
fn lk_clip_from(world: vec3f, ng: vec3f, soft: bool, level: u32) -> vec2f {
    for (var l = level; l < 6u; l++) {
        let v = lk_virtual_page(world, ng, soft, l);
        if (v >= 0.) { return vec2f(v, f32(l)); }
    }
    return vec2f(-1., 6.);
}

// sf:VIRTUAL_SHADOW_MAPS&SUN_CLIPMAP+
// The level whose texel is one pixel (sun_rule.rs clip_level) and the signed
// log footprint within it. Keep negative footprints for the level zero fade.
fn lk_clip_level(distance_m: f32) -> vec2f {
    let px = distance_m * look.ao_params.y;
    let t = log2(max(px * (look.lx[59].x - 8.) / 1.5, 1e-6));
    let level = ceil(max(t, 0.));
    return vec2f(level, t - level);
}

// sf:VIRTUAL_SHADOW_MAPS&SUN_CLIPMAP&!VSM_COMPACT_RECEIVERS+
// Blend the last quarter of a level into the next.
fn lk_clip_shadow(world: vec3f, ng: vec3f, soft: bool, fallback: f32) -> f32 {
    let footprint = lk_clip_level(distance(world, look.cam_pos.xyz));
    let level = u32(footprint.x);
    if (level >= 6u) { return fallback; }
    let fine = lk_clip_from(world, ng, soft, level);
    var v = select(fallback, fine.x, fine.x >= 0.);
    let blend = lk_smooth(-0.25, 0., footprint.y);
    // If the search already advanced, the next level resolves to the
    // same page (or the same cascade miss). Reuse its filtered visibility.
    if (blend > 0. && fine.y == f32(level)) {
        let next = lk_clip_from(world, ng, soft, level + 1u);
        v = mix(v, select(fallback, next.x, next.x >= 0.), blend);
    }
    return v;
}
// sf:end

fn lk_shadow_ex(world: vec3<f32>, ng: vec3<f32>, soft: bool) -> f32 {
    var vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    let probe = frame.copy_step.z > 0.5;
    if (probe) {
        vd = distance(world, look.cam_pos.xyz); // probe pass
    }
    let split = look.cascade_split;
    if (look.key_dir.w <= 0.0 || lk_regional_view()) {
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
// sf:VSM_PAGE_FIRST&!SUN_CLIPMAP+
    // Keep the original cascade value wherever either mix can use it.
    // In particular, a coarse-only mix with weight one can still round
    // differently if the compiler lowers it to a + (b - a) * t.
    var fine = -1.;
    var coarse = -1.;
    var distance_m = 18.;
    if (!probe && c == 0 && look.lx[59].x > 0. && vd >= 0.) {
        distance_m = distance(world, look.cam_pos.xyz);
        if (distance_m < 9.) { fine = lk_virtual_page(world, ng, soft, 0u); }
        if (distance_m >= 7. && distance_m < 18.) { coarse = lk_virtual_page(world, ng, soft, 1u); }
    }
    let page_only = fine >= 0. && (distance_m <= 7. || coarse >= 0.);
    if (!page_only) {
// sf:end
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
// sf:VSM_PAGE_FIRST&!SUN_CLIPMAP+
    }
    if (distance_m < 18.) {
        let a = select(vis, fine, fine >= 0.);
        let b = select(vis, coarse, coarse >= 0.);
        let pages = mix(a, b, lk_smooth(7., 9., distance_m));
        vis = mix(pages, vis, lk_smooth(16., 18., distance_m));
    }
// sf:end
// sf:VSM_COMPACT_RECEIVERS+
    // Limit the Metal object shaders to a single lookup.
    // Follow the requested level, but keep the cascade for a miss or fade.
    if (!probe && c == 0 && look.lx[59].x > 0. && vd >= 0.) {
        let distance_m = distance(world, look.cam_pos.xyz);
        if (distance_m < 9.) {
// sf:VSM_COMPACT_RECEIVERS&SUN_CLIPMAP+
            let level = u32(lk_clip_level(distance_m).x);
// sf:VSM_COMPACT_RECEIVERS&!SUN_CLIPMAP+
            let level = 0u;
// sf:VSM_COMPACT_RECEIVERS+
            if (level < 6u) {
                let fine = lk_virtual_page(world, ng, soft && LK_SHADOW_SOFT, level);
                if (fine >= 0.) {
                    vis = mix(fine, vis, lk_smooth(7., 9., distance_m));
                }
            }
        }
    }
// sf:end
// sf:VIRTUAL_SHADOW_MAPS&SUN_CLIPMAP&!VSM_PAGE_FIRST&!VSM_COMPACT_RECEIVERS+
    if (!probe && c == 0 && look.lx[59].x > 0. && vd >= 0.) {
        vis = lk_clip_shadow(world, ng, soft, vis);
    }
// sf:VIRTUAL_SHADOW_MAPS&!SUN_CLIPMAP&!VSM_PAGE_FIRST&!VSM_COMPACT_RECEIVERS+
    if (!probe && c == 0 && look.lx[59].x > 0.) {
        let distance_m = distance(world, look.cam_pos.xyz);
        if (distance_m < 18. && vd >= 0.) {
            var fine = -1.;
            var coarse = -1.;
            if (distance_m < 9.) { fine = lk_virtual_page(world, ng, soft, 0u); }
            if (distance_m >= 7.) { coarse = lk_virtual_page(world, ng, soft, 1u); }
            let a = select(vis, fine, fine >= 0.);
            let b = select(vis, coarse, coarse >= 0.);
            let pages = mix(a, b, lk_smooth(7., 9., distance_m));
            vis = mix(pages, vis, lk_smooth(16., 18., distance_m));
        }
    }
// sf:end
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

// sf:ROUGH_DIFFUSE+
// Oren-Nayar's two-term approximation. The azimuth and sine factors
// cancel into the projected dot product, including at normal incidence.
fn pbr_oren_nayar(n: vec3f, v: vec3f, l: vec3f, rough: f32) -> f32 {
    let nv = saturate(dot(n, v));
    let nl = saturate(dot(n, l));
    let sigma = rough * rough;
    let variance = sigma * sigma;
    let a = 1.0 - 0.5 * variance / (variance + 0.33);
    let b = 0.45 * variance / (variance + 0.09);
    let projected = max(dot(l, v) - nl * nv, 0.0);
    return a + b * projected / max(max(nl, nv), 1e-4);
}
// sf:end
// sf:PBR_SUBSURFACE+
var<private> pbr_scatter: vec4f;
var<private> pbr_scatter_anisotropy: f32;

// A sheet splits its diffuse transport between hemispheres. For a slab,
// approximate a scatter halfway through its thickness. The light arriving
// from behind must survive the path to that point. Normalize both shares.
fn pbr_scatter_split(attenuation: vec3f, phase: f32, volume: bool) -> vec3f {
    let forward = clamp(0.5 + 0.5 * phase, 0., 1.);
    if (!volume) { return vec3f(forward); }
    let transmitted = forward * sqrt(clamp(attenuation, vec3f(0.), vec3f(1.)));
    return transmitted / max(transmitted + (1. - forward), vec3f(1e-5));
}
// sf:PBR_MATERIALS+
// Only material-backed fragment entries set these. A plain surface or
// a non-material pass pays no extra table reads.
var<private> pbr_record: u32;
var<private> pbr_grain: vec3f;

fn pbr_f0(specular: vec4f, ior: f32) -> vec3f {
    let r = (ior - 1.0) / (ior + 1.0);
    return min(specular.rgb * (r * r), vec3f(1.0)) * specular.a;
}

// Two dielectric interfaces, evaluated at representative RGB wavelengths.
// Use the maximum film thickness for a constant (untextured) film.
fn pbr_film(f0: vec3f, film: vec4f, nv: f32) -> vec3f {
    let cosine = sqrt(max(0.0, 1.0 - (1.0 - nv*nv)/(film.y*film.y)));
    let phase = (4.0 * LK_PI * film.y * film.w * cosine) / vec3f(650., 510., 475.);
    let substrate = (1.0 + sqrt(f0)) / max(1.0 - sqrt(f0), vec3f(0.0001));
    let a = (1.0 - film.y) / (1.0 + film.y);
    let b = (film.y - substrate) / (film.y + substrate);
    let wave = 2.0 * a * b * cos(phase);
    let reflectance = (a*a + b*b + wave) / max(1.0 + a*a*b*b + wave, vec3f(1e-5));
    return mix(f0, saturate(reflectance), film.x);
}

// sf:ANISOTROPIC_LIGHT+
// Use the same orthogonal, rotated grain for the sun and the environment.
fn pbr_axis(n: vec3f, grain: vec3f, angle: f32) -> vec3f {
    var axis = grain - n * dot(grain, n);
    if (dot(axis,axis) < 1e-8) {
        axis = cross(n, select(vec3f(0,1,0), vec3f(1,0,0), abs(n.y) > 0.9));
    }
    let t0 = normalize(axis);
    return t0 * cos(angle) + cross(n,t0) * sin(angle);
}

// Approximate an elliptical reflection with one prefiltered lookup. As the
// tangent lobe widens, steer its normal towards the view in the narrow plane.
// A grazing view parallel to the tangent has no projection onto this plane.
fn pbr_bent_normal(n: vec3f, v: vec3f, t: vec3f, rough: f32, strength: f32) -> vec3f {
    let narrow = v - t * dot(t, v);
    let a = 1. - strength * (1. - rough);
    let bent = mix(narrow, n, (a*a)*(a*a));
    if (dot(bent, bent) < 1e-8 || dot(n, bent) <= 0.) { return n; }
    return normalize(bent);
}

// Anisotropic Trowbridge-Reitz distribution with correlated Smith masking.
fn pbr_aniso(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f, t: vec3f, strength: f32) -> vec3f {
    let b = cross(n,t);
    let h = (v+l) * inverseSqrt(max(dot(v+l,v+l), 1e-8));
    let ay = max(rough*rough, 0.0025);
    let ax = mix(ay, 1., strength * strength);
    let nh = saturate(dot(n,h));
    let nl = saturate(dot(n,l));
    let nv = max(dot(n,v), 0.0001);
    let q = vec3f(dot(t,h)/ax, dot(b,h)/ay, nh);
    let d = 1.0 / (LK_PI * ax * ay * max(1e-8, dot(q,q)*dot(q,q)));
    let gv = nl * length(vec3f(ax*dot(t,v), ay*dot(b,v), nv));
    let gl = nv * length(vec3f(ax*dot(t,l), ay*dot(b,l), nl));
    let f = f0 + (1.0-f0) * pow(1.0-saturate(dot(v,h)),5.);
    return f * (0.5 * d / max(gv + gl, 1e-6));
}

// sf:PBR_MATERIALS+
// Charlie distribution and Neubelt visibility for fabric fibres.
fn pbr_sheen(n: vec3f, v: vec3f, l: vec3f, rough: f32) -> f32 {
    let nv = saturate(dot(n,v));
    let nl = saturate(dot(n,l));
    let h = (v+l) * inverseSqrt(max(dot(v+l,v+l),1e-8));
    let nh = saturate(dot(n,h));
    let power = 1. / max(rough*rough, 0.0025);
    let d = (2.+power) * pow(max(1.-nh*nh, 0.), 0.5*power) / (2.*LK_PI);
    return d / max(4.*(nl+nv-nl*nv), 1e-4);
}
// sf:end

fn lk_ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    let nv = max(dot(n, v), 1e-4);
    return lk_ggx_single(n, v, l, f0, rough) * lk_ms_comp(f0, nv, rough);
}

fn lk_ggx_single(n: vec3f, v: vec3f, l: vec3f, f0: vec3f, rough: f32) -> vec3f {
    let h = normalize(l + v);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 1e-4);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(v, h), 0.0);
    let d = brdf_d_ggx(nh, rough);
    let vis = brdf_v_smith_ggx(nv, nl, rough);
    let f = brdf_f_schlick(vh, f0);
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

// Only the 0.50..0.52 transition needs both integrated fits. The
// analytic scale and bias are unused for a fully weighted fit, and a
// grazing reflection below the lower cutoff never uses either fit.
fn lk_environment_dfg(nv: f32, rough: f32, weight: f32) -> vec2f {
    let share = weight * smoothstep(0.10, 0.15, nv);
    var dfg = vec2f(0.);
    if (!transport_fast() || share != 1.) {
        dfg = lk_dfg(nv, rough);
    }
    if (weight > 0. && (!transport_fast() || share > 0.)) {
        var fit = vec2f(0.);
        if (!transport_fast() || rough > 0.50) {
            fit = lk_rough_albedo(nv, rough);
        }
        if (rough < 0.52) {
            fit = mix(lk_glossy_albedo(nv, rough), fit, smoothstep(0.50, 0.52, rough));
        }
        dfg = mix(dfg, vec2f(fit.x - fit.y, fit.y), share);
    }
    return dfg;
}

// A diffuse ray crosses the dielectric interface on entry and exit. The
// projected area term from Smith GGX approximates the two Fresnel cosines.
// A smooth interface recovers Schlick exactly. Use the same pair in either
// order so light paths remain reciprocal.
fn lk_diffuse_transmission(f0: vec3f, rough: f32, nv: f32, nl: f32) -> vec3f {
    let mu = saturate(vec2f(nv, nl));
    let a = saturate(rough * rough);
    let cosine = 0.5 * (mu + sqrt(mu * mu * (1. - a*a) + a*a));
    let x = 1. - cosine;
    let x2 = x*x;
    let t = 1. - x2*x2*x;
    let base = 1. - saturate(f0);
    return base*base * (t.x*t.y);
}

// The project's linear 0.03..0.85 dielectric range. Both knees meet the
// original curve with slope one. Preserve variation in dark and chalky
// materials instead of clipping all the texels to the same value.
fn lk_dielectric_albedo(rgb: vec3f) -> vec3f {
    if (transport_fast() && all(rgb >= vec3f(0.06)) && all(rgb <= vec3f(0.70))) {
        return rgb;
    }
    let x = max(rgb, vec3f(0.));
    let toe = max(vec3f(0.06) - x, vec3f(0.));
    let shoulder = max(x - 0.70, vec3f(0.));
    return min(x + toe * toe / 0.12, vec3f(0.70)) + 0.15 * (shoulder / (0.15 + shoulder));
}

// Centre the environment lookup on the dominant GGX direction. The lobe
// approaches the normal as roughness grows. Project a perturbed reflection
// that points into the surface onto its geometric horizon before sampling.
fn lk_environment_ray(n: vec3f, ng: vec3f, v: vec3f, rough: f32) -> vec3f {
    let a = saturate(rough * rough);
    let smoothness = 1. - a;
    let weight = smoothness * (sqrt(smoothness) + a);
    let normal = select(ng, n, dot(n,v) > 0. && dot(n,ng) > 0.);
    let ray = mix(normal, reflect(-v, normal), weight);
    let above = ray + ng * max(0., 1e-4 - dot(ray,ng));
    return normalize(above);
}

// sf:SURFACE_LIGHTING+
// The split sum accounts for one microfacet reflection. Integrate Schlick
// Fresnel over the hemisphere, then sum the remaining bounces as a geometric
// series. Supply this broad lobe with irradiance, never a second mirror ray.
fn lk_metal_scatter(f0: vec3<f32>, dfg: vec2<f32>) -> vec3<f32> {
    let f = clamp(f0, vec3<f32>(0.0), vec3<f32>(1.0));
    let single = clamp(f * dfg.x + vec3<f32>(dfg.y), vec3<f32>(0.0), vec3<f32>(1.0));
    let lost = clamp(1.0 - (dfg.x + dfg.y), 0.0, 1.0);
    let avg = f + (vec3<f32>(1.0) - f) / 21.0;
    return min(vec3<f32>(1.0) - single,
        single * (lost * avg) / max(vec3<f32>(1.0) - lost * avg, vec3<f32>(1e-5)));
}

// For a rough conductor, the first trapped ray scatters into many
// directions. Subsequent bounces escape with the cosine-weighted mean
// of lk_rough_albedo, not the escape probability at the camera angle.
fn lk_rough_scatter(f0: vec3f, dfg: vec2f, rough: f32) -> vec3f {
    let f = clamp(f0, vec3f(0.), vec3f(1.));
    let single = clamp(f * dfg.x + vec3f(dfg.y), vec3f(0.), vec3f(1.));
    let lost = clamp(1. - (dfg.x + dfg.y), 0., 1.);
    let avg = f + (vec3f(1.) - f) / 21.;
    let x = clamp(4. * (rough - 0.75), -1., 1.);
    // Integrate the four powers of y = 1 - max(mu, 0.15) with
    // weight 2 mu: the moments are 1, .33220833, .16466979, .09733881.
    let escape = dot(vec4f(1., x, x*x, x*x*x),
        vec4f(0.6553742, -0.2588922, -0.0104805, 0.0219182));
    let multiple = lost * avg * avg * escape / (vec3f(1.) - (1. - escape) * avg);
    return min(vec3f(1.) - single, multiple);
}
// sf:end
// the room behind kit glazing at night (rooms.wgsl), set by the city
// shader before `look_light`: the pane's emission (kit/materials.js emissiveNode).
var<private> rm_emit: vec3<f32>;
// sf:CLADDING_FINISH+
var<private> lk_sheet: bool = false;
// sf:end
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
// (`--facade-sun`, facade_sun.wgsl) the sun off the glass across the street, against the open sun's
var<private> facade_sun: f32 = 0.0;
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
// sf:WAVE_OPTICS+
// Fraction of the sand covered by a continuous film, set by lm_beach_swash_wet.
// Keep the sand's material class as the film drains out of its pores.
var<private> lm_beach_film: f32;
// sf:end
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
var<private> lk_coupe_finish: bool;
// Narrow brushed wheel faces reflect the environment prefiltered by roughness.
// A single screen hit cannot represent the reflection across the open spokes.
var<private> lk_satin_wheel: bool;
// With a layered finish the caller passes the smooth panel normal in ng.
// Texture relief belongs to the pigmented layer (s.n) below the lacquer.
var<private> lk_coupe_lacquer: bool;

// (`--soft-shadows`) the sun's visibility looked up before the shading
// (LK_SUN_PRE, look.rs `shadow_wgsl`: set by agents before shading and
// by lawn blades before evaluating their transmission). Inside the key's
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
// (`--pane-reflectance`) set by draw.wgsl on a clear kit pane whose reflectance is the clear unit's.
var<private> lk_pane_clear: bool = false;
// (`--optics-pbr`) Architectural blue laminated glass flag set by draw.wgsl on bridge/landmark panes.
var<private> lk_laminated_glass: bool = false;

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
    // Source lighting reflects the actual sky, even when its radiance is zero.
    // At night, replace muddy grey-brown sky dome reflections with deep midnight indigo-navy sky
    // (`06a_night_skyline`, `06b_night_street`) so dark glass & upper stone reflect cool blue night air.
    // LIGHT-LEDGER(night-indigo-reflection): a constant navy put in place of the night sky's reflection.
    let night_s = smoothstep(0.55, 0.95, skyu.night.z) * (1.0 - smoothstep(-0.08, 0.02, look.sun.y));
    if (!SF_SOURCE_LIGHTING && night_s > 0.001 && !SF_TRUE_DARK) {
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
    // The Bay shoreline and tower field only describe San Francisco.
    // Keep the same horizon transition into the regional ground lobe.
    if (lk_regional_view()) {
        if (r.y >= 0.03) { return sky_up; }
        return mix(lk_sh(r) / LK_PI, sky_up, smoothstep(-0.04, 0.03, r.y));
    }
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
        if (lk_grey_city > 0.0) {
            // (`true_sky_level`) what glass shows below the horizon is streets and walls, not a
            // second blue sky: grey, a little darker on the shaded side
            let grey_tint = mix(vec3<f32>(0.11, 0.115, 0.12), vec3<f32>(0.36, 0.33, 0.29), opp_lit * day_w);
            let grey = vec3<f32>(lk_luma(sky_up)) * grey_tint * (0.58 + 0.42 * smoothstep(-0.7, 0.0, r.y));
            city_col = mix(city_col, grey, lk_grey_city);
        }
        if (!SF_SOURCE_LIGHTING && night_w > 0.01) {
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
            if (!SF_SOURCE_LIGHTING && night_w > 0.01) {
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
fn lk_unified_env(r: vec3<f32>, rough: f32, world: vec3<f32>, ng: vec3<f32>, probe_rad: vec3<f32>, probe_share: f32, glass: bool, sky_gain: f32) -> vec3<f32> {
    let allow_tr = rough <= 0.28 && (!SF_GLASS_RT || length(world - look.cam_pos.xyz) < 420.0);
    var live_env = aaa_building_env(r, rough, world, ng, allow_tr);
    if (probe_share > 0.) {
        let j_sky = lk_sky_sample(r);
        let jl = max(lk_luma(j_sky), 1e-4);
        let rl = lk_luma(probe_rad);
        let match_sky = smoothstep(0.45, 0.80, min(rl, jl) / max(max(rl, jl), 1e-5));
        let pw = lk_phys();
        let pl = max(lk_luma(live_env), 1e-4);
        let preetham_sky = smoothstep(1.20, 2.40, jl / pl) * smoothstep(0.25, 0.75, rl / jl) * pw;
        let sky_like = max(max(match_sky, preetham_sky) * smoothstep(-0.08, 0.08, r.y), smoothstep(0.24, 0.50, r.y));
        let geom_w = (1.0 - sky_like) * select(0.65, 0.52, glass) * probe_share;
        return mix(live_env * sky_gain, probe_rad, geom_w);
    }
    return live_env * sky_gain;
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
// Folded per specialized opaque G-buffer pipeline in `lib.rs` when hardware compute `rt_reflect`
// already replaces opaque reflections: eliminates ~650 lines of dead Hi-Z fragment SSR from AGX
// register allocation while preserving park-lake SSR (`LK_FRAG_SSR_ANY = true` on `CITY_GENERAL`),
// non-RT fallbacks, transparent glass, and cars untouched.
const LK_FRAG_SSR_COMPLEX: bool = true;
const LK_FRAG_SSR_ANY: bool = true;
const LK_RT_OPAQUE_REFL: bool = false;

// The full-weight region ends before the deferred fade starts at 300 m.
// During a regional cut upload the forward pipeline can have glass enabled
// without any deferred pass. Keep its environment as the fallback.
fn lk_full_reflection(world: vec3f, vd: f32) -> bool {
    if (!(vd > 0. && vd < 290.)) { return false; }
    if (!lk_regional_view()) { return true; }
    return LK_RT_OPAQUE_REFL && dot(world.xz, world.xz) < 290. * 290.;
}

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

// Share of the outdoor shading retained in the final raster colour.
// Only the transition on the roadway writes it, once per fragment.
var<private> lk_portal_weight: f32 = 1.0;

fn lk_portal_response(term: vec4f, weight: f32) -> vec4f {
    return vec4f(term.rgb * weight, term.a);
}

// sf:ENCLOSED_LIGHT+
// Agent layers applied after the base BRDF share its portal visibility.
var<private> lk_outdoor_visibility: f32 = 1.0;
// sf:end
// sf:INTERIOR_VOLUMES+
// Optional low-frequency indirect diffuse irradiance fed by unified station shading (`draw.wgsl`),
// attenuated by real GTAO inside `look_light` and reset to zero on exit.
var<private> iv_baked_irr: vec3<f32> = vec3<f32>(0.0);
// Optional baked landmark-deck sky visibility (`0..1` from `access_sky.rs` via `in.aux.x / 254.0`;
// `-1.0` for non-deck surfaces). Handled inside `look_light` so sky-sealed station volumes
// (e.g. Embarcadero street wells inside `embarcadero_concourse`) admit stairwell daylight +
// concourse bounce without double-darkening `s.ao`, local practicals, or stainless reflections.
var<private> iv_deck_sky: f32 = -1.0;
// Active interior volume tube-axis state for `sky_local_lights_ao` linear-tube speculars.
var<private> iv_tube_on: bool = false;
var<private> iv_tube_inv_basis: vec4<f32> = vec4<f32>(1.0, 0.0, 0.0, 1.0);
// Allows vertical/grazing SSR on smooth surfaces inside interior volumes, and enables
// compact interior-room SSR march bounds (`iv_ssr_interior`) on glossy marble floors.
var<private> iv_ssr_allow: bool = false;
var<private> iv_ssr_interior: bool = false;
// sf:end

// sf:PHYSICAL_MATERIALS+
@group(1) @binding(30) var finish_shore: texture_2d<f32>;

fn finish_coast(xz: vec2f) -> f32 {
    let field = look.lx[26];
    if (any(field.zw <= vec2f(1.))) { return -400.; }
    let uv = (xz - field.xy) / field.zw;
    if (any(uv < vec2f(0.)) || any(uv > vec2f(1.))) { return -400.; }
    let size = vec2f(textureDimensions(finish_shore, 0));
    return textureSampleLevel(finish_shore, lk_ao_samp, (uv * (size - 1.) + 0.5) / size, 0.).x;
}
// sf:end

// A thin pane's coverage (`F_THIN_GLASS`: one sheet, no refraction): what it does not
// pass, from its reflectance at the eye `fv` (Schlick, F0 0.04) and the absorption its
// material states. It passes (1 - F)(1 - absorption): at normal incidence 0.96 x the
// material's transmission. `conserve` (`--glass-rt`, `--aaa-brdf`, `--optics-pbr`) takes
// the reflectance the specular lobe returned (`fss_luma`, its luminance) when larger.
fn lk_thin_glass_alpha(fv: f32, fss_luma: f32, absorption: f32, conserve: bool) -> f32 {
    let fv_t = select(fv, clamp(fss_luma, fv, 1.0), conserve);
    return clamp(1.0 - (1.0 - fv_t) * (1.0 - absorption), 0.04, 1.0);
}

// sf:STABLE_INDIRECT&LIGHT_FIELD&INTERIOR_VOLUMES+
// Traced room light already includes visibility. Previous-screen AO
// defaults to fully open outside the old camera, creating a moving line
// on both local light and rough reflections. Fade out that second mask
// across the enclosure transition. Keep material AO and the traced contacts.
fn lk_room_visibility(screen: f32, enclosure: f32, transmissive: bool) -> f32 {
    return select(mix(screen, 1., smoothstep(.5, 1., enclosure)), screen, transmissive);
}
// sf:end
// A film changes the light that passes through the pane, independently
// of the coating's reflective faces. The backdrop predates all glass.
@group(1) @binding(32) var op_backdrop: texture_2d<f32>;
var<private> op_pane_row: u32;
var<private> op_face_light: vec3f;

fn op_film(c: vec4f, pixel: vec2f, transparent: bool) -> vec4f {
    if (op_pane_row == 0u) { return c; }
    let bits = u32(op_load(op_pane_row + 1u).w);
    if (bits < 8u) { return c; }
    let opacity = f32((bits >> 3u) & 255u) / 255.;
    let frost = f32(bits >> 11u) / 255.;
    let dye = op_load(op_pane_row + 3u).xyz;
    let film = select(vec3f(0.36), dye, dye.x >= 0.) *
        (look.hemi_sky.rgb + look.hemi_ground.rgb) * (0.5 / LK_PI);
    if (!transparent) {
        // A baked room has no separate background image to sample.
        return vec4f(mix(c.rgb, film + op_face_light, opacity + (1. - opacity) * frost), c.a);
    }
    var through = vec3f(0.);
    if (frost > 0.) {
        let hi = vec2i(textureDimensions(op_backdrop)) - vec2i(1);
        // Normalised tent, clamped to the current render viewport.
        for (var y = -3; y <= 3; y++) {
            for (var x = -3; x <= 3; x++) {
                let xy = clamp(vec2i(pixel) + vec2i(x,y), vec2i(0), hi);
                let weight = f32((4-abs(x)) * (4-abs(y))) / 256.;
                through += textureLoad(op_backdrop, xy, 0).rgb * weight;
            }
        }
    }
    let a = saturate(c.a);
    let covered = a + (1.-a) * (opacity + (1.-opacity) * frost);
    let back = film * opacity + through * (frost * (1.-opacity));
    return vec4f((c.rgb * a + back * (1.-a)) / max(covered, 1e-6), covered);
}

fn look_light(s_in: Surface, m: Material, v: vec3<f32>, world: vec3<f32>, ng: vec3<f32>, object: u32) -> vec4<f32> {
    lk_grey_city = min(skyu.natural.z, 1.0);
    var s = s_in; // sky
// sf:PALACE_LAGOON+
    let is_lagoon = s.env == ENV_PALACE_LAGOON;
    if (is_lagoon) { s.env = ENV_PARK_LAKE; }
// sf:end
// sf:INTERIOR_VOLUMES+
    let iv = iv_eval(world);
    let iv_has_deck_sky = iv_deck_sky >= 0.0;
    let iv_well_open = select(0.0, smoothstep(0.10, 0.28, iv_deck_sky), iv_has_deck_sky);
    let iv_eff_seal_sun = iv.seal_sun * (1.0 - iv_well_open);
// sf:INTERIOR_VOLUMES&ENCLOSED_LIGHT+
    lk_outdoor_visibility = 1.0 - iv.seal_sky * (1.0 - iv_well_open);
    lk_room_seal = iv.seal_sky;
// sf:INTERIOR_VOLUMES+
    if (iv_has_deck_sky) {
        // Outside sky-sealed volumes (Coit, Salesforce, Transamerica, upper street well rim):
        // apply baked sky visibility to `s.ao` identically to non-IV builds. Inside a sky-sealed
        // volume (`iv.seal_sky -> 1`), smoothly restore `s.ao` so concourse practicals, GTAO, and
        // brushed-stainless reflections are not crushed 20x.
        s.ao = s.ao * mix(iv_deck_sky, 1.0, iv.seal_sky);
    }
// sf:end
    var allow_wet = (m.flags & F_GLASS) == 0u && s.env <= 0 && (!SF_HOUSE || room_enclosure < 0.5);
// sf:INTERIOR_PBR+
    // (`--interior-pbr`) the market's enclosure weight (0 outside it)
    var sm_enc = 0.0;
    if (LK_INTERIOR_PBR) {
        sm_enc = lk_sm_enclosure(world);
        allow_wet = allow_wet && sm_enc < 0.5;
    }
    // Keep the material classification above. For light transfer a registered
    // volume already describes the doorway and the room's authored fill.
    var sm_fallback = sm_enc;
// sf:INTERIOR_PBR&INTERIOR_VOLUMES&ENCLOSED_LIGHT+
    sm_fallback = iv_fallback_seal(sm_enc, iv.controls_sky);
// sf:end
// sf:INTERIOR_VOLUMES+
    allow_wet = allow_wet && iv.seal_sky < 0.5;
// sf:end
// sf:CLADDING_FINISH+
    // The convex sheet drains. Its film already modified the finish.
    allow_wet = allow_wet && !lk_sheet;
// sf:end
// sf:PHYSICAL_MATERIALS+
    let finish_kind = finish_code(m.thin_absorption);
    if (finish_kind != 0. && (m.flags & (F_GLASS | F_BLEND)) == 0u) {
        let shelter = select(1., 0., allow_wet);
        var coast = -400.;
        if (finish_needs_shore(finish_kind, world.y, shelter)) {
            coast = finish_coast(world.xz);
        }
        let exposure = finish_exposure(world, ng.y, coast, shelter);
        let rain = select(0., skyu.wet.x, sky_on(skyu.flags.x, SKY_WET) && allow_wet);
        let layer = finish_layer(s.albedo, vec2f(s.rough, s.metal), finish_kind, world, ng.y, exposure, rain);
        s.albedo = layer.color;
        s.rough = layer.rm.x;
        s.metal = layer.rm.y;
        allow_wet = false;
    }
// sf:end
    if (allow_wet) {
        sky_wet_generic_at(&s, ng, world, object != 0u); // roofs, ground, walls, bodies in the rain (the street wets itself)
    }
// sf:OPTICS_PBR+
    // (`--optics-pbr`) Porous concrete/masonry retaining walls & sloped embankments (`abs(ng.y) < 0.82`)
    // absorb rainwater into dark vertical gravity runoff streaks rather than forming liquid-mercury
    // mirror sheets (`rough >= 0.54`, no puddle-sheet flatness, excluded from half-res RT).
    if (allow_wet && s.metal < 0.25 && abs(ng.y) < 0.82 && sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x >= 0.02) {
        let ww_w = smoothstep(0.06, 0.45, skyu.wet.x);
        let h_run = dot(world.xz, vec2<f32>(0.73, 0.68));
        let run_a = fract(sin(floor(h_run * 1.4) * 127.1 + floor(world.y * 0.25) * 311.7) * 43758.5453);
        let streak_x = 0.5 + 0.5 * sin(h_run * 4.2 + run_a * 6.2831);
        let streak_f = 0.5 + 0.5 * sin(h_run * 13.5 + world.y * 0.35 + run_a * 11.0);
        let damp_run = smoothstep(0.28, 0.82, 0.62 * streak_x + 0.38 * streak_f) * ww_w;
        s.albedo = s.albedo * (1.0 - 0.14 * damp_run);
        let wall_r = mix(0.54, 0.74, 1.0 - damp_run * 0.65);
        s.rough = max(max(s.rough, mix(s.rough, wall_r, ww_w)), 0.54);
        if (sky_w2_on()) {
            sky_w2_water = 0.0;
        }
        if (SKY_CINE_FULL) {
            sky_streak_w = 0.0;
            sky_streak_pud = 0.0;
        }
    }
// sf:end
// sf:GARAGE_LIGHTS&REF_LOOKDEV_CITY+
    // (`--ref-lookdev`, Docs/GAME-REF-AUDIT.md) Evaluate covered-deck enclosure before the outdoor
    // dry-flat-roof clamp so interior power-troweled garage concrete decks (`gl_e < 0.99`) preserve
    // their real PBR roughness (`0.22..0.38`) & dielectric F0 = 0.04 while outdoor flat roofs stay matte 0.90.
    let gl_e = select(select(1.0, mix(1.0, select(0.16, 0.095, GL_CINEMATIC), clamp(look.lx[17].w, 0.0, 1.0)), GL_ENCLOSURE_EYE), gl_enclosure(world), GL_ENCLOSURE);
    gl_e_last = gl_e;
// sf:end
// sf:AAA_BUILDINGS+
    var dry_flat_roof = false;
    var gl_cov_deck = false;
// sf:AAA_BUILDINGS&GARAGE_LIGHTS&REF_LOOKDEV_CITY+
    gl_cov_deck = GL_ENCLOSURE && gl_e < 0.99;
// sf:AAA_BUILDINGS+
    if (EO_LIGHT_ENV_ACTIVE && EO_FLOOR_ROUGH_SCALE < 0.99 && object != 0u && world.y < objects[object].max.y - 1.5) {
        gl_cov_deck = true;
    }
    var allow_dry_roof = true;
// sf:AAA_BUILDINGS&INTERIOR_VOLUMES+
    allow_dry_roof = iv.seal_sky < 0.5;
// sf:AAA_BUILDINGS&CLADDING_FINISH+
    allow_dry_roof = allow_dry_roof && !lk_sheet;
// sf:AAA_BUILDINGS&!UV0_MAPS+
    if (!gl_cov_deck && allow_dry_roof && SF_AAA_BRDF && skyu.wet.x < 0.02 && ng.y > 0.65 && s.env <= 0 && (!SF_HOUSE || (objects[object].kind & 0xfffffe00u) == 0u)) {
// sf:AAA_BUILDINGS&UV0_MAPS+
    // (`--supermarket`, `--gas-station`, `--park-aaa-assets`) not on UV0-mapped, wet, or machined surfaces
    if (!gl_cov_deck && allow_dry_roof && SF_AAA_BRDF && skyu.wet.x < 0.02 && ng.y > 0.65 && s.env <= 0 && (!SF_HOUSE || (objects[object].kind & 0xfffffe00u) == 0u) && (m.flags & (F_UV0_MAPS | 4194304u | 8388608u)) == 0u) {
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
// sf:AAA_BUILDINGS&!SURFACE_LIGHTING+
                } else {
                    s.rough = max(s.rough, 0.64);
// sf:AAA_BUILDINGS+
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
// sf:TAA_POLISH|PBR_SPECULAR_AA+
    // Both paths estimate the same footprint. Count it once when both run.
    var geometric_variance = 0.;
// sf:TAA_POLISH+
    geometric_variance = select(0., lk_spec_aa_var, (u32(look.fog_color.w + 0.5) & 1u) != 0u);
// sf:PBR_SPECULAR_AA+
    geometric_variance = max(geometric_variance, pbr_normal_variance);
// sf:TAA_POLISH|PBR_SPECULAR_AA+
    if (geometric_variance > 0.) {
        s.rough = lk_spec_aa_rough(s.rough, geometric_variance);
    }
// sf:end
    let n = s.n;
// sf:OPTICS_PBR+
    // (`--optics-pbr`) NDF specular AA from micro-normal deviation (`1 - dot(n, ng)`):
    // catches 4K normal-map & micro-crack slopes on flat walls/sidewalks that geometric `dpdx(in.normal)`
    // misses, preventing specular sparkle/plastic aliasing while preserving mirror glass & puddles.
    if ((m.flags & F_GLASS) == 0u && s.env != ENV_PARK_LAKE && s.env != ENV_INDOOR_WATER && s.env != ENV_WET_FILM) {
        let op_ndev = clamp(1.0 - dot(n, ng), 0.0, 1.0);
        let op_aa_k = select(0.18, 0.06, ng.y > 0.65 && s.rough < 0.24);
        s.rough = sqrt(min(s.rough * s.rough + op_aa_k * op_ndev, 1.0));
    }
// sf:end
// sf:SUPERMARKET+
    // Anti-firefly micro-normal GGX broadening for non-glass, non-wet surfaces (protects
    // default Medium where `SF_AAA_BRDF` is off against grazing sun/lamp bump sparkles).
    if ((m.flags & (F_GLASS | 4194304u)) == 0u) {
        let gs_ndev = clamp(1.0 - dot(n, ng), 0.0, 1.0);
        s.rough = sqrt(min(s.rough * s.rough + 0.22 * gs_ndev, 1.0));
    }
// sf:end
    if (EO_LIGHT_ENV_ACTIVE && (m.flags & F_GLASS) == 0u) {
        let le_rscale = EO_SURFACE_ROUGH_SCALE * select(1.0, EO_FLOOR_ROUGH_SCALE, ng.y > 0.65);
        s.rough = clamp(s.rough * le_rscale, 0.04, 1.0);
    }
// sf:PHYSICAL_MATERIALS+
    let final_rm = finish_bounds(vec2f(s.rough, s.metal));
    s.rough = final_rm.x;
    s.metal = final_rm.y;
// sf:end
    var op_coated = false;
// sf:WINDOW_SUNLIGHT+
    op_coated = lk_win_f0 > 0.;
// sf:end
    let op_row = op_at(world, op_window, op_car, (m.flags & F_GLASS) != 0u);
    let op_reflect = op_reflects(op_row, op_front);
    op_pane_row = select(0u, op_row, (m.flags & F_GLASS) != 0u || op_car.y >= 4u);
    if (op_row != 0u) {
        let op = op_load(op_row + 2u);
        let tint = op_load(op_row + 3u).xyz;
        if (op.x >= 0.) { s.rough = op.x; }
        if (op.y >= 0.) { s.metal = op.y; }
        if (tint.x >= 0. && !op_coated) { s.albedo *= tint; }
    }
    let rough = s.rough;
    var diffuse = s.albedo * (1.0 - s.metal);
    // Only the diffuse substrate represents a pigment. A conductor's RGB
    // sets its specular F0, glass and water can encode transmission,
    // and a dark emitter backing must stay dark.
    if (transport_enabled(8u) && s.metal < 1. && (m.flags & (F_GLASS | F_BLEND)) == 0u
        && s.env <= ENV_PAINTED_METAL && !any(m.emissive.rgb > vec3f(0.))) {
        diffuse = lk_dielectric_albedo(s.albedo) * (1. - s.metal);
    }
    var f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF && dry_flat_roof) {
        f0 = vec3<f32>(0.014);
    }
// sf:end
    if (SF_HOUSE && dielectric_scale > 0.0) {
        f0 = mix(vec3<f32>(0.04 * dielectric_scale), s.albedo, s.metal); // (the house's fitted cloth and oiled boards)
    }
    let lake = s.env == ENV_PARK_LAKE;
    let indoor_water = s.env == ENV_INDOOR_WATER;
    let is_water = lake || indoor_water;
    if (is_water) { f0 = vec3<f32>(select(0.0204, 0.048, indoor_water)); } // air / freshwater Fresnel (mirrored calm indoor pools)
// sf:LIQUID_PHYSICS+
    if (s.env == ENV_WET_FILM) { f0 = vec3<f32>(0.0204); } // match ocean/freshwater air-water Fresnel on receding beach film
// sf:WAVE_OPTICS+
    f0 = mix(f0, vec3<f32>(0.0204), lm_beach_film);
// sf:end
    let glass = LK_GLASS_COAT && LK_GLASS && (m.flags & F_GLASS) != 0u;
// sf:INTERIOR_VOLUMES+
    var iv_in_sm = false;
// sf:INTERIOR_VOLUMES&INTERIOR_PBR+
    iv_in_sm = LK_INTERIOR_PBR && sm_enc > 0.05;
// sf:INTERIOR_VOLUMES+
    // Clear/tinted architectural glass inside interior volumes: station `F_THIN_GLASS` panes plus
    // hero GLB `F_BLEND | F_GLASS` elevator cab `clear_glass`, door vision `smoked_glass`, and
    // faregate wings (excluding supermarket bottles which keep `LK_INTERIOR_PBR` Beer-Lambert tint
    // and frosted glass `rough > 0.20`).
    let iv_clear_glass = (m.flags & F_BLEND) != 0u && glass && (
        (iv.weight > 0.05 && (m.flags & F_THIN_GLASS) != 0u)
        || (iv.seal_sky > 0.05 && rough <= 0.20 && !iv_in_sm)
    );
// sf:end
// sf:WINDOW_SUNLIGHT+
    if ((SF_WINDOW_SUNLIGHT || SF_GLASS_RT) && glass && lk_win_f0 > 0.0) {
        // (`--wavy-glass`, rooms.wgsl) a clean uncoated pane: F0 0.043 a face, about 8 % for the two
        // at normal incidence; coated office glass (0.2 and up) keeps its own
        f0 = vec3<f32>(select(lk_win_f0, min(lk_win_f0, GW_F0), (GW_ON || TG_ON) && lk_win_f0 < 0.2));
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
// sf:PBR_MATERIALS+
    var pbr_finish: Material;
// sf:PBR_MAPS+
    var pbr_coat_n = select(ng, n, lk_no_contact_shadow && !lk_coupe_lacquer);
// sf:PBR_MATERIALS+
    var pbr_volume: Material;
    let pbr_authored = pbr_record != 0u;
    if (pbr_authored) {
        pbr_finish = materials[pbr_record - 1u];
        pbr_volume = materials[pbr_record];
// sf:PBR_MATERIALS&PBR_SUBSURFACE+
        // Scattering factors follow texture descriptors, including on a
        // textured asset loaded with map sampling disabled.
        if (pbr_volume.layer < -1) {
            let last = materials[pbr_record + u32(-1 - pbr_volume.layer)];
            if (last.emissive.w == 21.) {
                pbr_scatter = last.base;
                pbr_scatter_anisotropy = last.emissive.x;
            }
        }
// sf:PBR_MAPS+
        if (pbr_volume.layer < -1) {
            pbr_apply_maps(pbr_record, &pbr_finish, &pbr_volume, &pbr_coat_n);
        }
// sf:PBR_MATERIALS+
        if (PBR_SPECULAR) {
            let dielectric = pbr_f0(pbr_finish.base, pbr_volume.emissive.x);
            f0 = mix(dielectric, s.albedo, s.metal);
        }
        if (PBR_IRIDESCENCE && pbr_volume.params.x > 0.) {
            f0 = pbr_film(saturate(f0), pbr_volume.params, saturate(dot(v,n)));
        }
        if (PBR_COAT && pbr_finish.emissive.x > 0.) {
            // Reuse the existing coat for both the probe and local lights.
            sky_coat = pbr_finish.emissive.x;
            sky_coat_rough = clamp(pbr_finish.emissive.y, 0.04, 1.);
// sf:PBR_SPECULAR_AA&PBR_MATERIALS+
            sky_coat_rough = lk_spec_aa_rough(sky_coat_rough, pbr_normal_variance);
// sf:PBR_MATERIALS+
        }
    }
// sf:end
    // Match the material on both sides of the inline trace's distance
    // fade, including a reflected environment fallback. Separate glazing
    // and glTF volume contracts keep their own attenuation and F0.
    // lr:thin var lr_sheet = glass && (m.flags & (F_BLEND | F_THIN_GLASS | F_TEXTURED)) == (F_BLEND | F_THIN_GLASS | F_TEXTURED)
    // lr:thin     && m.params.z < -1. && m.emissive.w == 0.;
// sf:INTERIOR_VOLUMES+
    // lr:thin lr_sheet = lr_sheet && !iv_clear_glass;
// sf:PBR_MATERIALS+
    // lr:thin lr_sheet = lr_sheet && !pbr_authored;
// sf:end
    // lr:thin if (lr_sheet) { f0 = vec3f(lr_sheet_f0(-m.params.z)); }
    if (op_row != 0u && !op_coated) {
        let op_r = op_load(op_row + 2u).z;
        let op_tint = op_load(op_row + 3u).xyz;
        if (op_r >= 0.) { f0 = vec3f(op_r); }
        if (op_tint.x >= 0. && (op_r >= 0. || s.metal < 0.5)) { f0 *= op_tint; }
    }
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
// sf:LIQUID_PHYSICS-
        cls = 0.65 / max(look.ambient.w, 1e-3); // env_i 0.65 (at 1 the film reads as standing water)
// sf:end
// sf:LIQUID_PHYSICS+
        cls = 0.96 / max(look.ambient.w, 1e-3); // coordinated dielectric water mirror for receding beach film
// sf:end
    } else if (kind == 2u || kind == 6u || kind == 7u) {
        cls = look.env_class.z;
    } else if (kind == 1u) {
        cls = look.env_class.w;
    }
// sf:WAVE_OPTICS+
    let film_env = select(0.65, 0.96, SF_LIQUID_PHYSICS) / max(look.ambient.w, 1e-3);
    cls = mix(cls, film_env, lm_beach_film);
// sf:end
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
    lk_out_w = 1.0 - sm_fallback;
// sf:WEATHER_FX_FLOOR&INTERIOR_VOLUMES+
    lk_out_w = lk_out_w * (1.0 - iv.seal_sky);
// sf:WEATHER_FX_FLOOR+
    let cine_on = SF_CINEMATIC_SHADERS && SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC) && frame.copy_step.z < 0.5;
    let ph_on = SF_PHOTOREAL && SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC) && frame.copy_step.z < 0.5;
    let lk_is_out = s.env != ENV_SUBMERGED && !(SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0 || measured_wall > 0.0));
    let cine_day = select(0.0, smoothstep(0.02, 0.16, look.sun.y) * (1.0 - clamp(look.wx.x, 0.0, 1.0) * 0.85) * lk_out_w, cine_on && lk_is_out);
    let ph_day = select(0.0, smoothstep(0.02, 0.16, look.sun.y) * (1.0 - clamp(look.wx.x, 0.0, 1.0) * 0.88) * lk_out_w, ph_on && lk_is_out);
    let cine_low_sun = smoothstep(0.46, 0.07, look.sun.y);
    let lk_sun_tint = select(
        mix(vec3<f32>(1.105, 1.065, 0.980), vec3<f32>(1.260, 1.100, 0.865), cine_low_sun),
        mix(vec3<f32>(1.105, 1.014, 0.972), vec3<f32>(1.275, 1.032, 0.745), cine_low_sun),
        SF_PHOTOREAL,
    );
    var lk_sun_col = look.key.xyz * mix(vec3<f32>(1.0), lk_sun_tint, select(cine_day, ph_day, SF_PHOTOREAL));
    // (`--natural-twilight`) the low sun's colour is already the key's (golden.rs, a clear beam's
    // by altitude): the golden tint on it again made the sun at 16 degrees 0.41 blue over red
    // where the air mass of 3.6 gives 0.47-0.50 (0.17 at 8 degrees for 0.27-0.30). Under a low
    // sun the tint keeps its light and loses its colour.
    if (skyu.natural.x > 0.0) {
        let lk_day_tint = select(vec3<f32>(1.105, 1.065, 0.980), vec3<f32>(1.105, 1.014, 0.972), SF_PHOTOREAL);
        let lk_true_tint = mix(lk_day_tint, vec3<f32>(1.04), cine_low_sun);
        lk_sun_col = mix(lk_sun_col, look.key.xyz * mix(vec3<f32>(1.0), lk_true_tint, select(cine_day, ph_day, SF_PHOTOREAL)), min(skyu.natural.x, 1.0));
    }
// sf:end
// sf:WEATHER_FX_FLOOR&NEUTRAL_SUN_KEY+
    // Fade the duplicate city-only sunlight chroma toward the measured physical
    // key from 30 to 50 degrees. Keep the original direct-light luminance.
    let high_sun_share = smoothstep(0.5, 0.76604444, look.sun.y);
    let clear_share = 1.0 - clamp(look.wx.x, 0.0, 1.0);
    let neutral_sun_share = lk_phys() * high_sun_share * clear_share;
    if (neutral_sun_share > 0.0 && select(cine_day, ph_day, SF_PHOTOREAL) > 0.0) {
        let physical_y = lk_luma(look.key.xyz);
        if (physical_y > 1e-6) {
            let physical_key = look.key.xyz * (lk_luma(lk_sun_col) / physical_y);
            lk_sun_col = mix(lk_sun_col, physical_key, neutral_sun_share);
        }
    }
// sf:end
// sf:WEATHER_FX_FLOOR+
    var lk_sun_vis_c = 0.0;
// sf:end
// sf:WEATHER_FX_FLOOR-
    var lk_sun_col = look.key.xyz;
// sf:PBR_LIGHTING+
    if (look.lx[28].y > 0. && nl > 0. && !glass && distance(world, look.cam_pos.xyz) < 24.) {
        lk_sun_col *= pbr_sun_filter(world);
    }
// sf:end
// sf:RT_SHADOWS+
    var lk_key_unsh = vec3<f32>(0.0);
    var lk_sun_vis = 1.0;
// sf:end
// sf:INTERIOR_VOLUMES+
    let iv_sun_open = iv_eff_seal_sun < 0.999;
    if (iv_sun_open && nl > -lk_vis_wrap && ngl > -0.05 - lk_vis_wrap) {
// sf:INTERIOR_VOLUMES-
    if (nl > -lk_vis_wrap && ngl > -0.05 - lk_vis_wrap) {
// sf:end
        var sun_vis = lk_sun_pre;
        if (!LK_SUN_PRE) {
            sun_vis = lk_shadow(world, ng);
        }
        cloud_t = sky_cloud_transmittance(world);
        var contact_vis = 1.0;
        if (!lk_no_contact_shadow && sun_vis > 0.0) {
            contact_vis = sky_contact_shadow(world, ng);
        }
// sf:SUN_ONE_ANSWER-
        let kv = vec3<f32>(sun_vis, cloud_t, contact_vis);
// sf:SUN_ONE_ANSWER&!SHADE_FIX+
        // (`--sun-one-answer`) the map and the screen's contact march see the same blockers
        let kv = vec3<f32>(min(sun_vis, contact_vis), cloud_t, 1.0);
// sf:SUN_ONE_ANSWER&SHADE_FIX+
        let kv = vec3<f32>(sun_vis, cloud_t, contact_vis);
// sf:end
        // Smooth geometric horizon terminator: prevents normal-mapped back-faces
        // and near-parallel grazing faces from flashing stretched shadow texels.
        var g_term = 1.0;
        if (lk_vis_wrap <= 0.0) {
            g_term = lk_smooth(0.0, select(0.10, 0.042, SF_PHOTOREAL), ngl);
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
// sf:MATERIAL_PARALLAX+
        key *= pom_sun_visibility;
// sf:MATERIAL_PARALLAX&RT_SHADOWS+
        lk_key_unsh *= pom_sun_visibility;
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
// sf:MICRO_SHADOW+
        // (`--micro-shadow`, micro_shadow.rs) the material's scanned occlusion as a cone of visibility
        // round the normal: a crevice loses the low sun or moon, diffuse and specular alike (Chan 2018)
        let lk_ms = lk_micro_shadow(nl, lk_mat_ao);
        key = key * lk_ms;
// sf:MICRO_SHADOW&RT_SHADOWS+
        lk_key_unsh = lk_key_unsh * lk_ms;
// sf:end
// sf:AAA_BUILDINGS+
// sf:AAA_BUILDINGS&!SUN_ONE_ANSWER+
        if (aaa_bldg_on && SF_AAA_SKYLINE_FIELD && sf_field_on() && kv.x > 0.02 && nl > 0.01 && dot(ng, l) > 0.02) {
// sf:AAA_BUILDINGS&SUN_ONE_ANSWER+
        // (`--sun-one-answer`) the far rings hold the same buildings and ground: the march stands in only past them
        let sf_ring = select(0.0, lk_far_cover(world), LK_SHADOW_FAR && lk_far_on());
        if (aaa_bldg_on && SF_AAA_SKYLINE_FIELD && sf_field_on() && kv.x > 0.02 && nl > 0.01 && dot(ng, l) > 0.02 && sf_ring < 1.0) {
// sf:AAA_BUILDINGS+
            // Distant 0.12-10 km tower-on-tower soft sun shadows from the max-pooled skyline heightfield
            // (skipped on already-shadowed and backlit faces to avoid redundant heightfield raymarches).
            let sf_d = length(world - look.cam_pos.xyz);
// sf:AAA_BUILDINGS&!SUN_ONE_ANSWER+
            let sf_w = smoothstep(110.0, 220.0, sf_d);
// sf:AAA_BUILDINGS&SUN_ONE_ANSWER+
            let sf_w = smoothstep(110.0, 220.0, sf_d) * (1.0 - sf_ring);
// sf:AAA_BUILDINGS+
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
    if (EO_LIGHT_ENV_ACTIVE) {
        key = key * EO_LIGHT_SUN_GAIN;
    }
// sf:INTERIOR_VOLUMES+
    if (iv_eff_seal_sun > 0.0) {
        let iv_sun_keep = 1.0 - iv_eff_seal_sun;
        key = key * iv_sun_keep;
        lk_key_vis = lk_key_vis * iv_sun_keep;
// sf:INTERIOR_VOLUMES&RT_SHADOWS+
        lk_key_unsh = lk_key_unsh * iv_sun_keep;
// sf:INTERIOR_VOLUMES+
    }
// sf:end
// sf:SOURCE_LIGHTING+
    let source_diffuse = sky_source_diffuse(diffuse, l, v, true);
    var direct_d = key * source_diffuse / LK_PI;
// sf:SOURCE_LIGHTING-
    var direct_d = key * diffuse / LK_PI;
// sf:end
    let conserve = transport_enabled(1u) && !glass && !is_water && s.env != ENV_WET_FILM;
    var sun_transmission = vec3f(1.);
    // Both the shaded and unshadowed sun terms include max(N.L, 0).
    if (conserve && (!transport_fast() || nl > 0.)) {
        sun_transmission = lk_diffuse_transmission(f0, rough, dot(n,v), nl);
        direct_d *= sun_transmission;
    }
    // Directional albedo depends on the view and finish, independent of
    // the light. Reuse it for the sun, rim and environment. Lake glints
    // broaden the solar lobe alone and need their own compensation.
    let nv = max(dot(n, v), 1e-4);
    let surface_ms = lk_ms_comp(f0, nv, rough);
    var sun_ms = surface_ms;
    var sun_rough = rough;
// sf:WAVE_OPTICS&WATER_WAVES+
    if (lake && look.sun.y > 0.0) {
        sun_rough = at_solar_roughness(rough, dot(v, l));
        sun_ms = lk_ms_comp(f0, nv, sun_rough);
    }
// sf:end
    var sun_lit = true;
// sf:RT_SHADOWS+
    if (EO_LIGHT_ENV_ACTIVE) {
        lk_key_unsh = lk_key_unsh * EO_LIGHT_SUN_GAIN;
    }
// sf:ROUGH_DIFFUSE&!INTERIOR_VOLUMES+
    // The shared GGX and rough diffuse lobes contribute nothing under a
    // fully blocked key. Keep the unshadowed source for traced visibility.
    sun_lit = any(key != vec3f(0.));
// sf:ROUGH_DIFFUSE&!INTERIOR_VOLUMES&RT_SHADOWS+
    sun_lit = sun_lit || any(lk_key_unsh != vec3f(0.));
// sf:INTERIOR_VOLUMES&RT_SHADOWS+
    sun_lit = any(key > vec3f(0.)) || any(lk_key_unsh > vec3f(0.));
// sf:INTERIOR_VOLUMES&!RT_SHADOWS+
    sun_lit = any(key > vec3f(0.));
// sf:end
// sf:PBR_MATERIALS+
    let authored_aniso = pbr_authored && PBR_ANISOTROPY && pbr_finish.emissive.z > 0.;
    var grain_axis = vec3f(0.);
    if (authored_aniso) {
        grain_axis = pbr_axis(n, pbr_grain, pbr_finish.emissive.w);
    }
// sf:end
    // The raster sun and the unshadowed term for traced visibility must
    // use the same lobe. Evaluate it once, including on a brushed receiver.
    var lk_sun_ggx = vec3f(0.);
    if (sun_lit) {
// sf:PBR_MATERIALS+
        if (authored_aniso && nl > 0.) {
            lk_sun_ggx = pbr_aniso(n, v, l, sun_rough, f0, grain_axis, pbr_finish.emissive.z) * sun_ms;
        } else
// sf:BRUSHED_METAL+
        if (brushed_lobe.w > 0. && !glass && s.metal > 0. && nl > 0.) {
            let axis = pbr_axis(n, brushed_lobe.xyz, 0.);
            lk_sun_ggx = pbr_aniso(n, v, l, sun_rough, f0, axis, brushed_lobe.w) * sun_ms;
        } else
// sf:ANISOTROPIC_LIGHT+
        {
// sf:end
        lk_sun_ggx = lk_ggx_single(n, v, l, f0, sun_rough) * sun_ms;
// sf:ANISOTROPIC_LIGHT+
        }
// sf:end
    }
    var direct_s = key * lk_sun_ggx;
// sf:RT_SHADOWS+
    var lk_sun_u = lk_key_unsh * (diffuse * sun_transmission / LK_PI + lk_sun_ggx * select(1.0, EO_SURFACE_SPEC_GAIN * select(1.0, EO_FLOOR_SPEC_GAIN, ng.y > 0.65), EO_LIGHT_ENV_ACTIVE && !glass));
// sf:SOURCE_LIGHTING&RT_SHADOWS+
    // The traced visibility correction needs the same unshadowed lobe.
    if (sky_retroreflector) {
        lk_sun_u += lk_key_unsh * (source_diffuse - diffuse) * sun_transmission / LK_PI;
    }
// sf:end
// sf:ROUGH_DIFFUSE+
    if (sun_lit && !glass && !is_water) {
        let pbr_diffuse_gain = pbr_oren_nayar(n, v, l, rough);
        direct_d *= pbr_diffuse_gain;
// sf:ROUGH_DIFFUSE&RT_SHADOWS+
        lk_sun_u += lk_key_unsh * (diffuse * sun_transmission / LK_PI) * (pbr_diffuse_gain - 1.);
// sf:ROUGH_DIFFUSE+
    }
// sf:end
// sf:ONE_BRDF+
    // (`--one-brdf`, Priority 2 / SU1) Unified multi-lobe PBR:
    //  1) Anisotropic brushed-metal GGX for rough/brushed architectural metals & rails,
    //  2) Charlie sheen for matte fabrics, awnings, umbrellas & grazing dielectric fiber scatter,
    //  3) Belcour-Barla spectral thin-film interference for road oil slicks & coated low-E glazing.
    if (any(key > vec3<f32>(0.0))) {
        let brdf_nl = max(dot(n, l), 0.0);
        let brdf_h = normalize(l + v);
        let brdf_vh = max(dot(v, brdf_h), 0.0);
        if (s.metal > 0.35 && !glass && !is_water && sun_rough > 0.10 && sun_rough < 0.78) {
            let ref_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
            let aniso_t = normalize(cross(n, ref_up));
            let a_iso = sun_rough * sun_rough;
            let aniso_w = smoothstep(0.35, 0.75, s.metal) * smoothstep(0.10, 0.20, sun_rough) * (1.0 - smoothstep(0.62, 0.78, sun_rough));
            let aniso_lobe = brdf_ggx_aniso(n, v, l, aniso_t, f0, max(a_iso * 1.85, 0.025), max(a_iso * 0.38, 0.010), sun_rough);
            direct_s = mix(direct_s, key * aniso_lobe * 1.25, aniso_w * 0.85);
        }
        if (s.metal < 0.08 && !glass && !is_water && rough > 0.55) {
            // Grazing Charlie sheen on matte cloth/awnings/banners/organic fibers.
            let chroma = max(s.albedo.r, max(s.albedo.g, s.albedo.b)) - min(s.albedo.r, min(s.albedo.g, s.albedo.b));
            let sheen_w = smoothstep(0.04, 0.20, chroma) * smoothstep(0.55, 0.78, rough) * 0.42;
            if (sheen_w > 0.002) {
                let sheen_col = mix(vec3<f32>(0.90), s.albedo * 1.45, 0.55);
                direct_s = direct_s + key * brdf_sheen(n, v, l, sheen_col, 0.48) * sheen_w;
            }
        }
        if (glass && !is_water && rw_pane_r > 0.0) {
            // (`--real-windows`) as below for the reflection: the sun's own glint keeps its colour
        } else if (glass && !is_water) {
            // Physical low-E coated architectural glazing interference at grazing incidence.
            let opd_glass = 340.0 + 180.0 * sin(world.x * 0.09 + world.z * 0.08 + world.y * 0.05);
            let f_tf = brdf_thin_film_fresnel(brdf_vh, f0, opd_glass, 1.54);
            let tf_ratio = clamp(f_tf / max(brdf_f_schlick(brdf_vh, f0), vec3<f32>(0.02)), vec3<f32>(0.45), vec3<f32>(2.40));
            // lr:thin if (!lr_sheet) {
            direct_s = direct_s * mix(vec3<f32>(1.0), tf_ratio, 0.78);
            // lr:thin }
        } else if (ng.y > 0.78 && !is_water && s.env == select(ENV_ASPHALT, ENV_FUEL_SPILL, SF_CLEAN_PUDDLES) && (skyu.wet.x > 0.04 || sky_w2_water > 0.01 || sky_streak_w > 0.01)) {
            // Smooth organic hydrocarbon oil-slick spectral thin-film iridescence on damp/wet asphalt.
            let oil_w = smoothstep(0.04, 0.22, max(skyu.wet.x, max(sky_w2_water, sky_streak_w)));
            let op0 = world.xz * 0.34;
            let oil_warp = vec2<f32>(st_noise(op0 * 1.3 + vec2<f32>(2.1, 7.3)), st_noise(op0 * 1.3 + vec2<f32>(9.4, 3.8))) - 0.5;
            let oil_f = st_noise(op0 + oil_warp * 1.15) * 0.62 + st_noise(op0 * 2.7 + oil_warp * 1.6 + vec2<f32>(4.2, 8.7)) * 0.38;
            let oil_mask = smoothstep(0.50, 0.72, oil_f) * oil_w;
            if (oil_mask > 0.01) {
                let opd_oil = 270.0 + 780.0 * clamp((oil_f - 0.48) * 2.4, 0.0, 1.0) + 120.0 * sin(world.x * 1.9 + world.z * 1.7 + oil_warp.x * 6.0);
                let f_oil = brdf_thin_film_fresnel(brdf_vh, vec3<f32>(0.045), opd_oil, 1.50);
                let oil_spec = brdf_d_ggx(max(dot(n, brdf_h), 0.0), 0.16) * brdf_v_smith_ggx(max(dot(n, v), 1e-4), brdf_nl, 0.16);
                direct_s = direct_s + key * f_oil * oil_spec * (oil_mask * 1.85);
            }
        }
    }
// sf:end
    // Rim (no shadow).
    let rl = look.rim_dir.xyz;
    let rnl = max(dot(n, rl), 0.0);
    var rim = look.rim.xyz * rnl * lm_rim_vis; // (a bridge's night: landmarks_surface.wgsl)
    // LIGHT-LEDGER(rim-fill): the old table's rim light, added with no shadow test and no source.
    if (SF_TRUE_DARK) {
        rim = vec3<f32>(0.0);
    }
    if (SF_GAME_CINEMATIC || SF_OPTICS_PBR) {
        // (`--game-cinematic` / `--optics-pbr`) Zero unshadowed world rim fill on environment geometry
        // so overcast, rain, twilight, and night shadows hold authentic contrast ratios without fake
        // back-glare on wet pavement or shaded walls.
        rim = vec3<f32>(0.0);
    }
    if (SF_HOUSE && (room_enclosure > 0.0 || measured_wall > 0.0)) {
        rim = rim * (1.0 - room_enclosure) * (1.0 - measured_wall); // (the house's enclosed and measured surfaces)
    }
// sf:INTERIOR_PBR+
    if (LK_INTERIOR_PBR && sm_fallback > 0.0) {
        rim = rim * (1.0 - sm_fallback); // (`--interior-pbr`) no outdoor rim light inside the market
    }
// sf:end
// sf:INTERIOR_VOLUMES+
    if (iv_eff_seal_sun > 0.0 || iv.seal_sky > 0.0) {
        rim = rim * (1.0 - max(iv_eff_seal_sun, iv.seal_sky * (1.0 - iv_well_open)));
    }
// sf:end
// sf:GARAGE_LIGHTS&!REF_LOOKDEV_CITY+
    // (`--garage-lights`, `--no-garage-enclosure` off) evaluate covered-storey enclosure once
    // as a single scalar (`1.0` outdoors or off, `0.02..0.50` inside a covered deck), keeping
    // `look_light` branch-free and well inside Apple Metal's IR limit on `agent-opaque`.
    let gl_e = select(select(1.0, mix(1.0, select(0.16, 0.095, GL_CINEMATIC), clamp(look.lx[17].w, 0.0, 1.0)), GL_ENCLOSURE_EYE), gl_enclosure(world), GL_ENCLOSURE);
    gl_e_last = gl_e;
// sf:GARAGE_LIGHTS+
    rim = rim * gl_e;
// sf:end
// sf:PHOTOREAL+
    // (`--photoreal`) Subtract unmotivated unshadowed world rim fill (matched in ambient.wgsl
    // so overcast drizzle and night crevices stay physically grounded instead of washed grey).
    rim = vec3<f32>(0.0);
// sf:end
    var rim_diffuse = diffuse;
    if (conserve && any(rim > vec3f(0.))) {
        rim_diffuse *= lk_diffuse_transmission(f0, rough, dot(n,v), rnl);
    }
    direct_d = direct_d + rim * rim_diffuse / LK_PI;
// sf:WEATHER_FX_FLOOR+
    if (facade_sun > 0.0 && lk_is_out) { direct_d += lk_sun_col * (facade_sun * lk_out_w) * diffuse / LK_PI; }
// sf:end
// sf:WAVE_OPTICS+
    rim *= 1.0 - lm_beach_film;
// sf:end
    var rim_spec_w = select(1.0, 0.0, is_water || s.env == ENV_WET_FILM || s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR); // the rig's rim light draws no false sun in a water film
// sf:WEATHER_FX_FLOOR+
    if (sky_weather_fx_on(skyu.cirrus) && skyu.wet.x > 0.05 && ng.y > 0.92) {
        // Suppress the rig's synthetic rim-light glare on glossy rain puddles so storm puddles reflect the sky instead of a false white sun.
        rim_spec_w = rim_spec_w * (1.0 - smoothstep(0.32, 0.06, rough) * skyu.wet.x);
    }
// sf:INTERIOR_VOLUMES+
    if (any(rim > vec3f(0.)) && rim_spec_w > 0.0) {
// sf:ROUGH_DIFFUSE&!INTERIOR_VOLUMES+
    if (any(rim != vec3f(0.)) && rim_spec_w != 0.) {
// sf:end
        direct_s += rim * (lk_ggx_single(n, v, rl, f0, rough) * surface_ms) * rim_spec_w;
// sf:INTERIOR_VOLUMES|ROUGH_DIFFUSE+
    }
// sf:end

    // Indirect diffuse.
    let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
// sf:INTERIOR_VOLUMES+
    // Skip outdoor SH, probe grid, and ambient-volume lookups inside completely sky-sealed
    // interior volumes where `iv` replaces both `irr` and `rad_e`.
    let iv_sky_open = iv.seal_sky < 0.999;
    let iv_has_floor = !iv_sky_open && iv_ambient_floor_of(iv, world.y).w > 0.0;
    var env_e = vec3<f32>(0.0);
    let pg = iv_sky_open && pg_live() && frame.copy_step.z < 0.5;
    var pgs = PgSel(vec4<f32>(0.0), vec4<f32>(0.0), 0u, 0.0, 0.0);
    if (!iv_has_floor) {
        env_e = lk_sh(n);
        if (pg) {
            pgs = pg_select(world);
        }
        if (fa_probe_on() && (fa_run() & 16u) != 0u) {
            env_e = fa_probe_irradiance(n); // the bound scene probe's diffuse
        } else if (pg && pgs.cover > 0.0 && (fa_run() & 16u) != 0u) {
            env_e = mix(env_e, pg_irradiance(pgs, n), pgs.cover); // the grid's diffuse (`--probe-yield`)
        }
    } else if (iv_has_deck_sky) {
        env_e = lk_sh(n);
    }
    var irr = hemi + look.ambient.xyz + env_e * env_i;
    let amb = iv_sky_open && amb_on();
// sf:INTERIOR_VOLUMES-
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
    let amb = amb_on();
// sf:end
// sf:PBR_LIGHTING+
    if (look.lx[28].x > 0. && distance(world, look.cam_pos.xyz) < 24.) {
        irr += pbr_emitter_irradiance(world, n);
    }
// sf:end
    var av = AMB_OPEN;
    var lk_closed_ground = 0.0;
// sf:AAA_BUILDINGS&VISIBLE_BOUNCE+
    // Coverage measures available ground data, including fully shaded cells.
    var lk_ground_coverage = 0.0;
// sf:end
    if (amb) {
// sf:SKY_TRANSPORT+
        // The share of `env_e` that is still the open daylight, by the branches that chose it
        // above. As one nested `select` of the two switches, the far layer's module (scene
        // probe compiled in, probe grid out, so its cover is 0) stops Apple's shader compiler
        // (sky_transport_test.rs `sky_transport_gpu_far_module_builds`).
        amb_day_mask = 1.;
        if ((fa_run() & 16u) != 0u) {
            if (fa_probe_on()) {
                amb_day_mask = 0.;
            } else if (pg) {
                amb_day_mask = 1. - pgs.cover;
            }
        }
        if (amb_day_mask > 0. && amb_day_mask < 1.) {
            amb_day_open = lk_sh(n) * env_i;
        }
        amb_day_kept = vec3f(0.);
// sf:end
        av = amb_sample_ground(world, ng, n);
        irr = amb_irradiance(av, n, env_e * env_i);
        if (transport_enabled(4u) && lk_phys() > 0. && ((fa_run() & 16u) == 0u || (!pg && !fa_probe_on()))) {
            // Probe captures already contain the occluders. Correct only
            // the open sky still represented by the environment expansion.
            let aperture = av.yw;
            let e = lk_sky_covariance(aperture, n, amb_vis(av, n), env_e,
                                      look.sh[3].xyz * 0.488603, look.sh[2].xyz * 0.488603);
            irr = max(vec3f(0.), irr + e * (lk_phys() * env_i));
        }
        // the ground bounce (`--ground-bounce`, ambient.wgsl): light from the
        // sunlit open ground below (look.lx[0].yzw, zero while off or at night).
        // Upward-facing surfaces (`n.y >= 0.985`, e.g. streets, sidewalks, flat roofs)
        // have lower-hemisphere share <= 0.0075 (< 0.25/255 sRGB); skip the 3D ground lookup.
        if (n.y < 0.985 && any(look.lx[0].yzw > vec3<f32>(0.0))) {
            if (AMB_SHADER_LEVELS > 0u) {
                let ag = amb_ground(world, ng);
                if (ag.w > 0.0) {
                    var reflected = amb_bounce(ag, n, lk_cloud_t(world, &cloud_t));
// sf:SKY_TRANSPORT+
                    reflected = amb_day_return(ag, n, cloud_t, reflected);
// sf:end
                    irr += reflected * select(1.0, EO_LIGHT_BOUNCE_GAIN * EO_FLOOR_BOUNCE_GAIN, EO_LIGHT_ENV_ACTIVE);
                }
// sf:ENCLOSED_LIGHT+
                // A scene probe is only used by some of the lobes below.
                let from_probe =
                    (SF_HOUSE && (measured_room || room_enclosure > 0.0 || s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR));
                lk_closed_ground = amb_closed_ground(av, ag, from_probe);
// sf:end
// sf:AAA_BUILDINGS&VISIBLE_BOUNCE+
                lk_ground_coverage = clamp(ag.w, 0.0, 1.0);
// sf:end
            }
// sf:SKY_TRANSPORT+
            // Plane shaders hold no ground level. Under a lid the street's sky stands for their
            // open share, and outside one they keep the default (ambient.wgsl `amb_day_plane`).
            if (AMB_SHADER_LEVELS == 0u && amb_day_weight() > 0.) {
                irr += amb_day_plane_return(av, n, lk_cloud_t(world, &cloud_t)) * select(1.0, EO_LIGHT_BOUNCE_GAIN * EO_FLOOR_BOUNCE_GAIN, EO_LIGHT_ENV_ACTIVE);
            }
// sf:end
        }
    }
    if (transport_enabled(2u) && look.tw2.w > 0. && look.sun.y > 0.) {
        // Only the analytic sky fill yields to the cloud deck. Ground,
        // sun, probe radiance and the physical clear-sky SH stay separate.
        let t = .5 + .5 * n.y;
        let visible = clamp(amb_vis(av, n) / max(t, 1e-5), 0., 1.);
        let cover = smoothstep(.1, .6, look.tw2.w) * smoothstep(0., .06, look.sun.y);
        if (!transport_fast() || (cover > 0. && visible > 0.)) {
            irr += look.hemi_sky.xyz * ((lk_overcast_sky(n.y) - t) * cover * visible);
        }
        irr = max(vec3f(0.), irr);
    }
    if (sky_ground_light_on()) {
        irr = irr * sky_ground_sky_vis(world);
    }
    // (`natural_twilight`) after sunset the sky toward the sun is several times brighter and
    // warm, the sky behind dim and blue: a wall takes its share by the way it faces (shares by
    // eye, inferred), so a tower's sides differ.
    let lk_twi = skyu.natural.x * (1.0 - smoothstep(-0.02, 0.05, look.sun.y)) * smoothstep(-0.18, -0.05, look.sun.y);
    if (lk_twi > 0.0) {
        let toward = dot(n.xz, look.sun.xz / max(length(look.sun.xz), 1e-4));
        let side = mix(vec3<f32>(0.62, 0.72, 0.92), vec3<f32>(1.75, 1.35, 1.05), smoothstep(-1.0, 1.0, toward));
        irr *= mix(vec3<f32>(1.0), side, lk_twi * (1.0 - abs(n.y)));
    }
    irr += lk_deck_light(world, n.y, env_i);
    irr += lk_city_night(world, n);
    // (`--night-colors`) after dark the light on what no lamp reaches is the city's glow off the
    // sky, not the night rig's indigo
    if (skyu.fog2.z > 0.0) {
        irr = mix(irr, sky_night_glow(irr), sky_dark_weight(look.sun.y));
    }
// sf:GARAGE_LIGHTS+
    // (`--garage-lights`, `--no-garage-enclosure` off) inside a covered garage storey (`gl_e < 0.99`),
    // outdoor daylight enters laterally through the open perimeter bays, mixing horizon sky
    // (`look.lx[17].xyz`, precomputed from `hemi_sky + env_sh` so `--phys-sky` stays full-scale)
    // and sunlit street bounce (`look.lx[22].xyz`): upward decks see the bright perimeter band
    // directly while downward soffits see only secondary bounce off the deck.
    let gl_open_sky = look.lx[17].xyz * 0.54 + look.lx[22].xyz * 0.46;
    var gl_irr = gl_open_sky * (gl_e * mix(0.24, 1.0, clamp(n.y * 0.5 + 0.5, 0.0, 1.0)));
    if (GL_CINEMATIC && GL_ENCLOSURE && gl_e < 0.99) {
        // (`--garage-cinematic`) Open-perimeter raking sidelight: vertical faces turned toward the
        // nearest open bay pick up cool sky + street bounce while core-facing backs drop into shadow.
        let vert_g = clamp(1.0 - abs(n.y), 0.0, 1.0);
        let bay_n = dot(n.xz, gl_bay_dir.xz);
        let bay_vis = mix(0.28, 1.60, smoothstep(-0.55, 0.72, bay_n));
        let dir_mod = mix(1.0, bay_vis, vert_g);
        let sky_vs_deck = clamp(0.5 + 0.5 * bay_n * vert_g + 0.35 * n.y, 0.0, 1.0);
        let warm_b = select(vec3<f32>(1.04, 0.97, 0.88), vec3<f32>(1.12, 1.02, 0.85), SF_REF_LOOKDEV);
        let gl_col = mix(look.lx[22].xyz * warm_b, look.lx[17].xyz * vec3<f32>(0.94, 0.99, 1.08), sky_vs_deck);
        let v_atten = mix(select(0.13, 0.11, SF_REF_LOOKDEV), select(0.95, 1.04, SF_REF_LOOKDEV), clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
        gl_irr = gl_col * (gl_e * v_atten * dir_mod);
    }
    if (SF_REF_LOOKDEV && GL_ENCLOSURE_EYE && gl_e < 0.99) {
        // (`--ref-lookdev`) Parked vehicles inside covered decks take covered-deck lateral sky
        // irradiance instead of unoccluded outdoor sky, preventing bright self-glow in darkness.
        gl_irr = gl_open_sky * (gl_e * mix(0.16, 0.88, clamp(n.y * 0.5 + 0.5, 0.0, 1.0)));
    }
    // (`--true-sources`) no share of the sky painted inside a storey: its own lamps light it,
    // and what enters by the open sides comes with the traced light
    if (TRUE_SOURCES) {
        gl_irr = vec3<f32>(0.0);
    }
    irr = mix(irr, gl_irr, select(0.0, 1.0, (GL_ENCLOSURE || (SF_REF_LOOKDEV && GL_ENCLOSURE_EYE)) && gl_e < 0.99));
// sf:end
    // the playable house (`--house-*`, SF_HOUSE): inside, the room's daylight transfer
    // or its measured irradiance; outside, the measured site irradiance.
    // LIGHT-LEDGER(house-room-floor): a room never under 30 % of the outdoor light.
    let hr_floor = select(0.30, 0.0, SF_TRUE_DARK || TRUE_SOURCES);
    let indoor_field = (hr_floor + (1.0 - hr_floor) * sqrt(room_daylight)) * vec3<f32>(1.0, 0.92, 0.80);
    if (SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0)) {
        irr = select(irr * mix(vec3<f32>(1.0), indoor_field, room_enclosure), room_diffuse * LK_PI, measured_room);
        irr = mix(irr, front_ambient, measured_front);
    }
// sf:INTERIOR_PBR+
    // (`--interior-pbr`) inside the market no sky dome through the ceiling slab: its own light
    // bounced off the cream floor and walls, warm by the doors and the glass.
    var sm_base = 0.0;
    if (LK_INTERIOR_PBR && sm_fallback > 0.0) {
// sf:INTERIOR_PBR&!ENCLOSED_LIGHT+
        sm_base = max(lk_luma(irr) * 0.18, 0.030 / max(look.key.w, 0.25));
// sf:INTERIOR_PBR+
        let sm_bounce = mix(vec3<f32>(0.99, 0.96, 0.91), vec3<f32>(1.03, 1.01, 0.97), n.y * 0.5 + 0.5) * sm_base;
        irr = mix(irr, sm_bounce, sm_fallback);
    }
// sf:end
    if (EO_LIGHT_ENV_ACTIVE) {
        irr = irr * EO_LIGHT_SKY_GAIN;
    }
// sf:INTERIOR_VOLUMES+
    // Multi-volume sky-IBL seal + low-frequency station indirect bounce (attenuated by GTAO `ao_d`).
    var iv_base = 0.0;
    if (iv.seal_sky > 0.0) {
// sf:INTERIOR_VOLUMES&ENCLOSED_LIGHT+
        // The transmitted daylight is already weighted by 1 - seal_sky.
        // Only an authored source may add ambient energy behind that seal.
        iv_base = max(0.0, iv_ambient_floor_of(iv, world.y).w);
// sf:INTERIOR_VOLUMES&!ENCLOSED_LIGHT+
        iv_base = select(max(lk_luma(irr) * 0.18, 0.030 / max(look.key.w, 0.25)), iv_ambient_floor_of(iv, world.y).w, iv_ambient_floor_of(iv, world.y).w > 0.0);
// sf:INTERIOR_VOLUMES+
        // (`--true-sources`) no authored ambient: a room has what reaches it
        if (TRUE_SOURCES) {
            iv_base = 0.0;
        }
        var iv_floor_col = mix(iv_ambient_floor_of(iv, world.y).rgb * 0.90, iv_ambient_floor_of(iv, world.y).rgb * 1.08, n.y * 0.5 + 0.5) * iv_base;
        if (SF_STATION_PATINA && world.y < 1.8) {
            // Strip flat room-filling ambient wash: warm-neutral stone shadow bounce on concourse
            // (`world.y >= -3.8`, preserving rich Carnelian granite shadow warmth per `corridor.jpg`)
            // vs cool subterranean slate shadow depth on deep Muni & BART platforms (`world.y < -3.8`).
            let is_conc_lvl = world.y >= -3.8;
            let sh_tint = select(vec3<f32>(0.84, 0.94, 1.12) * 0.52, vec3<f32>(1.06, 0.98, 0.89) * 0.64, is_conc_lvl);
            iv_floor_col = iv_floor_col * sh_tint;
        }
        if (iv_has_deck_sky) {
            // Landmark deck stairwell inside a sky-sealed station volume (Embarcadero street wells):
            // admit outdoor sky proportional to baked `access_sky` (`iv_deck_sky`, naturally dark at
            // night and continuous across `ceil_y`) plus concourse indirect bounce at the covered
            // concourse mouth & outer retaining walls (fading smoothly to 0 in the open sky throat).
            let iv_conc_w = 1.0 - smoothstep(0.10, 0.42, iv_deck_sky);
            if (SF_STATION_PATINA) {
                // Cool SF skylight pouring down from the street throat vs restrained warm concourse
                // floor-spill near the open mouth (no flat 10.5x ambient flood washing out stair shadows).
                let iv_portal_sky = irr * iv_deck_sky * vec3<f32>(0.84, 0.95, 1.14);
                let iv_conc_spill = mix(iv_ambient_floor_of(iv, world.y).rgb * 0.85, iv_ambient_floor_of(iv, world.y).rgb * 1.05, n.y * 0.5 + 0.5) * iv_base * vec3<f32>(1.10, 0.98, 0.84) * (3.6 * iv_conc_w);
                iv_floor_col = iv_portal_sky + iv_conc_spill;
            } else {
                let iv_portal_sky = irr * iv_deck_sky;
                iv_floor_col = iv_portal_sky + iv_floor_col * (10.5 * iv_conc_w);
            }
        }
        irr = mix(irr, iv_floor_col, iv.seal_sky);
    }
    irr = irr + iv_baked_irr;
// sf:INTERIOR_VOLUMES&ENCLOSED_LIGHT+
    // Uncovered probes reflect the room's diffuse sources. Never invent a
    // minimum luminance for polished surfaces in an unlit room.
    let iv_reflection_base = (iv_base + max(0.0, lk_luma(iv_baked_irr))) / LK_PI;
// sf:INTERIOR_VOLUMES&!ENCLOSED_LIGHT+
    let iv_reflection_base = max(iv_base, 0.08);
// sf:end
    let reflection_response = transport_enabled(512u) && !is_water && s.env != ENV_WET_FILM;
    var fit_weight = 0.;
// sf:SURFACE_LIGHTING+
    if (!glass && !is_water && s.env != ENV_WET_FILM) { fit_weight = s.metal; }
// sf:end
    // The integrated scale and Fresnel bias in look_common are independent
    // of F0. The same fits also apply to glass and opaque dielectrics.
    if (reflection_response) { fit_weight = 1.; }
    let dfg = lk_environment_dfg(nv, rough, fit_weight);
    // The broad conductor lobe below already returns the missing energy.
    // Never add a second copy to its directional reflection.
    let single_spec = f0 * dfg.x + vec3f(dfg.y);
// sf:SURFACE_LIGHTING+
    let diffuse_scatter = s.metal > 0.0 && !glass && !is_water && s.env != ENV_WET_FILM;
// sf:SURFACE_LIGHTING-
    let diffuse_scatter = false;
// sf:end
    var environment_spec = single_spec;
    if (SF_MS_GGX && !diffuse_scatter) {
        environment_spec = saturate(single_spec * surface_ms);
    }
// sf:PALACE_LAGOON|WATER_WAVES+
    // Both the SSR gather and the hardware reflection buffer consume fss.
    // (`--ms-ggx`, brdf.rs) the environment's share of the multiple-scattering term (1 when off)
    var fss = environment_spec;
// sf:WATER_WAVES+
    if (lake) { fss = vec3f(lake_fresnel(nv)); }
// sf:PALACE_LAGOON+
    if (is_lagoon) { fss = vec3<f32>(lk_lagoon_fresnel(nv)); }
// sf:PALACE_LAGOON|WATER_WAVES-
    // (`--ms-ggx`, brdf.rs) the environment's share of the multiple-scattering term (1 when off)
    let fss = environment_spec;
// sf:end
    // the scene-scale occlusion and bounce (previous frame).
    var ao4 = vec4<f32>(0.0, 0.0, 0.0, 1.0);
// sf:INTERIOR_VOLUMES+
    // Clear transparent glass inside interior volumes discards diffuse/bounce and should not
    // sample opaque geometry behind the pane into `spec_occ`.
    let iv_skip_ao = iv_clear_glass;
    if (!iv_skip_ao && frame.copy_step.z < 0.5 && !(SF_HOUSE && measured_room)) {
// sf:INTERIOR_VOLUMES-
    if (frame.copy_step.z < 0.5 && !(SF_HOUSE && measured_room)) {
// sf:end
        ao4 = ao_fetch(world); // no screen-space AO inside the probe pass (nor in the house's measured rooms: their bake holds it)
        if (SF_HOUSE && measured_front > 0.0) {
            ao4 = vec4<f32>(ao4.rgb * (1.0 - measured_front), ao4.a); // (the house's measured site carries its share of the bounce)
        }
    }
// sf:STABLE_INDIRECT&LIGHT_FIELD&INTERIOR_VOLUMES+
    ao4.a = lk_room_visibility(ao4.a, iv.seal_sky, glass || is_water);
// sf:end
    let ao_vis = ao_multi_bounce(ao4.a);
// sf:SUPERMARKET+
    // (`--gas-station`, `--supermarket`) Grazing downward-facing ceilings & canopy soffits (`ng.y < -0.5`)
    // pick up coarse 30-50 cm stochastic dark blotches from 2-slice 30 m far-reach GTAO visibility;
    // preserve tight contact shading around columns/beams while smoothing broad ceiling mottling.
    let gs_ceil_w = smoothstep(-0.45, -0.75, ng.y);
    let ao_vis_eff = mix(ao_vis, mix(0.62, 1.0, ao_vis), gs_ceil_w * 0.68);
// sf:end
    // The measured room contains the furniture and walls. Its vertex contact
    // term resolves folds below the probe spacing; the broad screen-space
    // visibility would darken that same lighting a second time.
// sf:SUPERMARKET-
    var ao = s.ao * ao_vis;
// sf:SUPERMARKET+
    var ao = s.ao * ao_vis_eff;
// sf:end
// sf:INTERIOR_VOLUMES+
    if (SF_GLOBAL_GI) {
        // Under `--global-gi`, generalize interior floor AO ease and recessed micro-AO grounding
        // to any sealed interior floor (`iv.seal_sky > 0.5 && n.y > 0.72`) and micro-AO volume
        // without location/elevation hard forks.
        if (iv.seal_sky > 0.5 && n.y > 0.72) {
            let fl_ease = smoothstep(0.5, 0.85, iv.seal_sky) * smoothstep(0.72, 0.85, n.y);
            let ao_s = pow(clamp(ao_vis, 0.0, 1.0), 1.15);
            ao = s.ao * mix(ao_vis, mix(1.0, ao_s, 0.58), fl_ease);
        } else if (iv.weight > 0.05 && (iv_flags_of(iv, world.y) & IV_MICRO_AO) != 0u) {
            let micro_p = mix(1.0, 1.42, clamp(max(iv.seal_sky, iv.weight * 0.85), 0.0, 1.0));
            ao = s.ao * pow(clamp(ao_vis, 0.0, 1.0), micro_p);
        }
    } else if (SF_STATION_PATINA && iv.weight > 0.05 && (iv_flags_of(iv, world.y) & IV_MICRO_AO) != 0u && world.y < 1.8) {
        // Deepen ambient occlusion inside recessed stair crevices, wall-floor coves, and damp ground pockets
        // while keeping smooth specular reflections alive below (`spec_occ`). On upward-facing honed
        // station floors (`n.y > 0.72`), ease broad 9.5 m horizon occlusion so open granite/marble floors
        // lift cleanly under multi-bounce SSGI while walls, baseboards, and stairs keep full crevice AO.
        if (iv.seal_sky > 0.5 && n.y > 0.72) {
            let ao_s = pow(clamp(ao_vis, 0.0, 1.0), 1.15);
            ao = s.ao * mix(1.0, ao_s, 0.58);
        } else {
            ao = s.ao * pow(clamp(ao_vis, 0.0, 1.0), 1.42);
        }
    }
// sf:end
// sf:INTERIOR_PBR+
    if (SF_GLOBAL_GI && LK_INTERIOR_PBR && sm_enc > 0.5 && n.y > 0.72) {
        let sm_fl_ease = smoothstep(0.5, 0.85, sm_enc) * smoothstep(0.72, 0.85, n.y);
        let ao_s = pow(clamp(ao_vis, 0.0, 1.0), 1.15);
        ao = s.ao * mix(ao_vis, mix(1.0, ao_s, 0.58), sm_fl_ease);
    }
// sf:end
    if (SF_HOUSE && (measured_room || measured_front > 0.0 || measured_wall > 0.0)) {
        ao = mix(s.ao * select(mix(ao_vis, 1., measured_front), 1., measured_room), 1., measured_wall);
    }
    // (`--ao-albedo`) the multi-bounce at the surface's own albedo on the indirect diffuse.
    var ao_d = vec3<f32>(ao);
    if (SF_AO_ALBEDO && ao_run(2u) && !(SF_HOUSE && (measured_room || measured_front > 0.0 || measured_wall > 0.0))) {
        ao_d = s.ao * ao_multi_bounce_albedo(ao4.a, diffuse);
// sf:INTERIOR_VOLUMES+
        if (SF_GLOBAL_GI) {
            // Preserve Jimenez chromatic multi-bounce saturation across any sealed interior floor
            // while keeping tight wall/stair/baseboard crevice occlusion crisp.
            if (iv.seal_sky > 0.5 && n.y > 0.72) {
                let fl_ease = smoothstep(0.5, 0.85, iv.seal_sky) * smoothstep(0.72, 0.85, n.y);
                let ao_mb = ao_multi_bounce_albedo(ao4.a, diffuse);
                ao_d = s.ao * mix(ao_mb, mix(vec3<f32>(1.0), ao_mb, 0.58), fl_ease);
            } else if (iv.weight > 0.05 && (iv_flags_of(iv, world.y) & IV_MICRO_AO) != 0u) {
                let micro_w = 0.40 * clamp(max(iv.seal_sky, iv.weight * 0.85), 0.0, 1.0);
                ao_d = mix(ao_d, min(ao_d, vec3<f32>(ao * 1.24)), micro_w);
            }
        } else if (SF_STATION_PATINA && iv.weight > 0.05 && (iv_flags_of(iv, world.y) & IV_MICRO_AO) != 0u && world.y < 1.8) {
            // Preserve Jimenez chromatic multi-bounce saturation in warm granite, bright marble,
            // and golden tactile corners while keeping tight crevice occlusion crisp.
            if (iv.seal_sky > 0.5 && n.y > 0.72) {
                ao_d = s.ao * mix(vec3<f32>(1.0), ao_multi_bounce_albedo(ao4.a, diffuse), 0.58);
            } else {
                ao_d = mix(ao_d, min(ao_d, vec3<f32>(ao * 1.24)), 0.40);
            }
        }
// sf:end
// sf:INTERIOR_PBR+
        if (SF_GLOBAL_GI && LK_INTERIOR_PBR && sm_enc > 0.5 && n.y > 0.72) {
            let sm_fl_ease = smoothstep(0.5, 0.85, sm_enc) * smoothstep(0.72, 0.85, n.y);
            let ao_mb = ao_multi_bounce_albedo(ao4.a, diffuse);
            ao_d = s.ao * mix(ao_mb, mix(vec3<f32>(1.0), ao_mb, 0.58), sm_fl_ease);
        }
// sf:end
    }
// sf:PHOTOREAL_CITY+
    // (`--photoreal`) Under overcast skies, multi-bounce diffuse AO washes out recessed arches and
    // under-vehicle cavities; blend toward single-bounce raw visibility proportional to overcast.
    if (!(SF_HOUSE && (measured_room || measured_front > 0.0 || measured_wall > 0.0))) {
        let ph_ov_ao = clamp(look.wx.x, 0.0, 1.0);
        ao_d = mix(ao_d, vec3<f32>(s.ao * ao4.a), clamp(0.30 + 0.66 * ph_ov_ao, 0.0, 0.96));
    }
// sf:end
// sf:WATER_WAVES+
    // park_littoral applies view transmission to the bed and water column
    // before mixing in surface foam. Basic park_lake has no such term.
    let diffuse_share = select(vec3f(1.0) - fss, vec3f(1.0), lake && lm_kind(m.flags) == LM_LITTORAL);
// sf:WATER_WAVES-
    let diffuse_share = vec3f(1.0) - fss;
// sf:end
    if ((SF_SCREEN_GI || SF_GLOBAL_GI) && transport_enabled(128u) && !glass && !is_water &&
        !(SF_HOUSE && (measured_room || measured_front > 0.0 || measured_wall > 0.0))) {
        let analytic = max(ao_d - vec3f(s.ao * ao4.a), vec3f(0.0));
        let exchange = gi_cavity_return(ao4, diffuse, analytic * diffuse_share * (irr / LK_PI));
        ao_d -= analytic * exchange.a;
        ao4 = vec4f(ao4.rgb + exchange.rgb, ao4.a);
    }
// sf:SURFACE_LIGHTING+
    // Traced GI replaces indirect_d with new irradiance times this same
    // response. Keep the broad lobe separate from directional reflection.
    var indirect_response = diffuse * diffuse_share;
    if (diffuse_scatter) {
        var scatter = lk_metal_scatter(f0, dfg);
        if (rough > 0.50) {
            scatter = mix(scatter, lk_rough_scatter(f0, dfg, rough), smoothstep(0.50, 0.52, rough));
        }
        indirect_response += s.metal * scatter;
    }
    // (`--true-sources`) In a shut room a rough metal mirrored a painted environment, and black
    // once that was gone: it mirrors what stands round it, which the gather has (its irradiance
    // over pi is a broad lobe's radiance). Nothing where nothing is gathered.
    if (TRUE_SOURCES) {
        indirect_response += fss * lk_gathered_metal(s.metal, rough, lk_room_seal);
    }
    var indirect_d = (irr / LK_PI) * indirect_response * ao_d;
// sf:SURFACE_LIGHTING-
    var indirect_d = irr * diffuse / LK_PI * diffuse_share * ao_d;
// sf:end
// sf:AAA_BUILDINGS+
// sf:AAA_BUILDINGS&!INTERIOR_PBR+
    if (SF_AAA_BRDF && !(SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0 || measured_wall > 0.0)) && s.env != ENV_SUBMERGED) {
// sf:AAA_BUILDINGS&INTERIOR_PBR+
    if (SF_AAA_BRDF && sm_fallback < 0.99 && !(SF_HOUSE && (measured_room || room_enclosure > 0.0 || measured_front > 0.0 || measured_wall > 0.0)) && s.env != ENV_SUBMERGED) {
        let out_w = 1.0 - sm_fallback; // (`--interior-pbr`) the outdoor sky's share: none deep in the market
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
// sf:AAA_BUILDINGS&INTERIOR_VOLUMES+
        day_cool = day_cool * (1.0 - iv.seal_sky);
// sf:AAA_BUILDINGS&ENCLOSED_LIGHT+
        day_cool *= clamp(amb_vis(av, vec3f(0.0, 1.0, 0.0)), 0.0, 1.0);
// sf:AAA_BUILDINGS+
        // (`--shade-fill`, `SF_AAA_SHADE_FILL`; look.rs `AAA_SHADE_FILL`)
        // LIGHT-LEDGER(shade-fill): a sky-coloured lift on shaded surfaces ("shadow-crush rescue").
        // In source mode irradiance already contains the visible sky.
        // A missing source cannot be replaced by a colour or a meter gain.
        if (!SF_SOURCE_LIGHTING && !SF_PHOTOREAL && !SF_OPTICS_PBR && SF_AAA_SHADE_FILL && !SF_TRUE_DARK && day_cool > 0.001) {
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
            let shade_fill = mix(vec3<f32>(1.0), azure_col, roof_cool_w) * (sky_ref * wall_gain * up_sky * in_shade * day_cool * select(1.0, 0.35, dry_flat_roof)) * (diffuse / LK_PI) * diffuse_share * ao_lift;
            // Subtle cool-sky chromaticity cleanup on shaded walls so stone/stucco/clapboard avoids muddy khaki or crushed black (`04`, `05a`, `09`).
            indirect_d = mix(indirect_d, indirect_d * vec3<f32>(0.94, 1.00, 1.09), in_shade * day_cool * 0.30 * roof_cool_w) + shade_fill;
        }
// sf:AAA_BUILDINGS&OPTICS_PBR+
        // (`--optics-pbr`) Authentic San Francisco coastal daylight calibration: bright warm
        // California sunlight contrasted against clean cool blue-slate skylight bounce in
        // building & tree canyon shadows (strictly `ao_vis`-gated so contact crevices stay deep,
        // horizontal asphalt & flat roofs stay clean slate rather than cyan, and interiors stay untouched).
        if (!SF_SOURCE_LIGHTING && !SF_PHOTOREAL && !SF_TRUE_DARK && day_cool > 0.001) {
            let sun_hit_op = smoothstep(0.0, 0.28, lk_luma(key) / max(lk_luma(look.key.xyz), 1e-4));
            let in_shade_op = 1.0 - sun_hit_op;
            let up_sky_op = 0.40 + 0.60 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
            let sky_ref_op = max(lk_luma(look.hemi_sky.xyz + lk_sh(vec3<f32>(0.0, 1.0, 0.0)) * env_i), 0.05);
            let coastal_azure = vec3<f32>(0.82, 0.95, 1.18);
            let horiz_op = select(1.0, 0.42, ng.y > 0.72);
            let cool_mask = select(horiz_op, 0.18, dry_flat_roof);
            let fill_gain = select(0.085, 0.042, ng.y > 0.72) * select(1.0, 0.25, dry_flat_roof);
            let crevice_keep = smoothstep(0.08, 0.58, ao_vis) * s.ao;
            let is_skin_op = lk_vis_wrap > 0.01;
            let op_sh_tint = select(vec3<f32>(0.90, 0.99, 1.13), vec3<f32>(0.95, 0.99, 1.07), is_skin_op);
            let coastal_fill = mix(vec3<f32>(1.0), coastal_azure, cool_mask) * (sky_ref_op * fill_gain * up_sky_op * in_shade_op * day_cool) * (diffuse / LK_PI) * diffuse_share * crevice_keep;
            indirect_d = mix(indirect_d, indirect_d * op_sh_tint, in_shade_op * day_cool * 0.36 * cool_mask) + coastal_fill;
            let high_sun_op = smoothstep(0.14, 0.34, look.sun.y);
            if (!glass && !is_water && sun_hit_op > 0.01 && high_sun_op > 0.01) {
                // Unit-luminance subtle warm California daylight balance on sunlit non-glass surfaces.
                direct_d = mix(direct_d, direct_d * vec3<f32>(1.018, 1.000, 0.964), sun_hit_op * day_cool * high_sun_op);
            }
        }
// sf:AAA_BUILDINGS+
        // Subtle cool midnight-indigo skylight ambient at night so unlit upper facades, roofs & asphalt
        // read photographic midnight-navy instead of flat brown-black (`06a`, `06b`).
// sf:AAA_BUILDINGS&!INTERIOR_PBR+
        var night_cool = smoothstep(0.55, 0.95, skyu.night.z) * (1.0 - smoothstep(-0.08, 0.02, look.sun.y));
// sf:AAA_BUILDINGS&INTERIOR_PBR+
        var night_cool = smoothstep(0.55, 0.95, skyu.night.z) * (1.0 - smoothstep(-0.08, 0.02, look.sun.y)) * out_w;
// sf:AAA_BUILDINGS&GARAGE_LIGHTS+
        night_cool = night_cool * gl_e;
// sf:AAA_BUILDINGS&INTERIOR_VOLUMES+
        night_cool = night_cool * (1.0 - iv.seal_sky);
// sf:AAA_BUILDINGS&ENCLOSED_LIGHT+
        night_cool *= clamp(amb_vis(av, vec3f(0.0, 1.0, 0.0)), 0.0, 1.0);
// sf:AAA_BUILDINGS+
        // (`--night-indigo`, `SF_AAA_NIGHT_INDIGO`; look.rs `AAA_NIGHT_INDIGO`)
        // LIGHT-LEDGER(night-indigo-ambient): a constant colour divided by exposure, added at night.
        if (!SF_SOURCE_LIGHTING && SF_AAA_NIGHT_INDIGO && !SF_GAME_CINEMATIC && !SF_TRUE_DARK && night_cool > 0.001) {
            if (SF_PHOTOREAL || SF_OPTICS_PBR) {
                // (`--photoreal`) Keep unlit night facades deep neutral charcoal (per SF night photo);
                // only upward open roofs take a faint midnight sky-visibility trace.
                let av_up = clamp(amb_vis(av, n) / max(n.y * 0.5 + 0.5, 0.15), 0.0, 1.0);
                let n_up = smoothstep(0.25, 0.90, n.y) * av_up;
                let n_sky = vec3<f32>(0.003, 0.008, 0.026) / max(look.key.w, 0.25);
                indirect_d = indirect_d + n_sky * (n_up * night_cool) * (diffuse / LK_PI) * ao_d;
            } else {
                let n_up = 0.35 + 0.65 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
                let n_sky = vec3<f32>(0.018, 0.044, 0.125) / max(look.key.w, 0.25);
                indirect_d = indirect_d + n_sky * (n_up * night_cool) * (diffuse / LK_PI) * ao_d;
            }
        }
    }
// sf:end
    if (SF_HOUSE && (objects[object].kind & TABLE_LIGHT_BIT) != 0u) {
        indirect_d += surface_fixture * diffuse * diffuse_share;
    }
// sf:SUPERMARKET+
    // (`--gas-station`) Enclosed wet car-wash tunnel (`F_WET_SURFACE = 4194304u` on wet concrete
    // deck & damp ceramic tiles): attenuate unshadowed outdoor sky fill so the roofed tunnel drops
    // into moody dark wet cave contrast against the bright sunlit exit portal.
    let gs_wet_tun = (m.flags & 4194304u) != 0u;
    if (gs_wet_tun) {
        let tun_day = 1.0 - smoothstep(0.15, 0.85, max(skyu.night.x, skyu.night.z));
        indirect_d = indirect_d * mix(0.68, 0.36, tun_day);
    }
// sf:end
// sf:PHOTOREAL_CITY+
    var ph_arch_occ = 1.0;
// sf:end
// sf:WEATHER_FX_FLOOR+
    // Cinematic warm-sun vs cool coastal sky-blue shadow chroma separation (without milky lift)
    // plus tight micro-cavity grounding so architectural joints, plinths, and props seat crisply.
    var lk_micro_occ = 1.0;
    if (SKY_CINE_FULL && (cine_on || ph_on) && lk_out_w > 0.01 && lk_is_out) {
        if (SF_PHOTOREAL) {
            let ph_ov = clamp(look.wx.x, 0.0, 1.0);
            let is_skin_ph = lk_vis_wrap > 0.01;
            lk_micro_occ = smoothstep(0.02, mix(0.42, 0.60, ph_ov), ao4.a * s.ao);
            let micro_floor = select(mix(0.62, 0.16, ph_ov), mix(0.82, 0.54, ph_ov), is_skin_ph);
            indirect_d = indirect_d * mix(micro_floor, 1.0, lk_micro_occ);
            if (amb && ph_ov > 0.10) {
                // Deepen recessed architectural arches & covered porches under diffuse overcast light (card5 Pin 8)
                // without crushing recessed masonry to dead black.
                let av_cav = smoothstep(0.12, 0.82, amb_vis(av, n));
                let arch_d = select(mix(0.24, 1.0, av_cav), mix(0.12, 0.88, av_cav), ng.y < 0.65);
                indirect_d = indirect_d * mix(1.0, arch_d, ph_ov);
// sf:WEATHER_FX_FLOOR&PHOTOREAL_CITY+
                if (ng.y < 0.65) {
                    ph_arch_occ = mix(1.0, mix(0.22, 1.0, av_cav), ph_ov);
                }
// sf:WEATHER_FX_FLOOR+
            }
            if (ph_day > 0.001) {
                let sun_hit_c = smoothstep(0.0, 0.28, lk_luma(key) / max(lk_luma(lk_sun_col), 1e-4));
                let in_shade_c = 1.0 - sun_hit_c;
                let surf_cool = select(1.0, 0.45, ng.y > 0.72);
                let sky_exp = (0.25 + 0.55 * ao_vis) * (0.35 + 0.65 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
                let cool_w = in_shade_c * ph_day * surf_cool * sky_exp;
                // Keep midday clear shadows crisp cool-neutral; at golden hour, separate sky-facing
                // cool slate from warm reflected golden-tower canyon bounce on shaded walls & soffits,
                // while keeping shaded human skin (`is_skin_ph`) warm-lifelike against cool blue sky fill.
                let cool_tint = mix(vec3<f32>(0.93, 0.98, 1.09), vec3<f32>(0.88, 0.96, 1.14), cine_low_sun);
                let wall_sh = (1.0 - smoothstep(0.25, 0.75, max(n.y, 0.0))) * cine_low_sun * in_shade_c * ph_day;
                let base_sh_tint = mix(cool_tint, vec3<f32>(1.28, 1.05, 0.78), clamp(wall_sh * 0.92, 0.0, 0.92));
                let sh_tint = mix(base_sh_tint, vec3<f32>(0.96, 0.99, 1.06), select(0.0, 0.45, is_skin_ph));
                indirect_d = mix(indirect_d, indirect_d * sh_tint, clamp(max(cool_w * 0.58, wall_sh * 0.74), 0.0, 0.78));
                if (wall_sh > 0.01) {
                    // Warm golden indirect canyon radiosity reflected off opposing sunlit towers onto
                    // recessed granite piers & arcade soffits (card3 Pin 8; physically grounded via ao_vis,
                    // keeping Pin 1 in honest opposing-tower shadow).
                    let opp_b = 0.45 + 0.55 * clamp(-dot(n.xz, l.xz) * 0.55 + 0.45, 0.0, 1.0);
                    let gold_b = vec3<f32>(1.0, 0.68, 0.34) * (lk_luma(lk_sun_col) * 0.042 * wall_sh * opp_b * (0.32 + 0.68 * ao_vis));
                    indirect_d = indirect_d + gold_b * (diffuse / LK_PI) * diffuse_share * ao_d;
                }
            }
        } else {
            lk_micro_occ = smoothstep(0.03, 0.36, ao4.a * s.ao);
            indirect_d = indirect_d * mix(select(0.84, 0.74, SF_GAME_CINEMATIC), 1.0, lk_micro_occ);
            if (SF_GAME_CINEMATIC) {
                let gc_rain_w = clamp(look.wx.x, 0.0, 1.0);
                let gc_night_w = 1.0 - smoothstep(-0.08, 0.04, look.sun.y);
                // Outdoor negative fill: deepen broad unlit crevices on overcast/rainy days and
                // night urban canyons while keeping sunlit faces & motivated practical pools crisp.
                let gc_canyon_neg = mix(select(0.76, 0.64, gc_rain_w > 0.25), 1.0, smoothstep(0.06, 0.76, ao_vis));
                indirect_d = indirect_d * mix(1.0, gc_canyon_neg, max(gc_rain_w * 0.86, gc_night_w * 0.88));
            }
            if (cine_day > 0.001) {
                let sun_hit_c = smoothstep(0.0, 0.30, lk_luma(key) / max(lk_luma(lk_sun_col), 1e-4));
                let in_shade_c = 1.0 - sun_hit_c;
                let surf_cool = select(1.0, 0.42, ng.y > 0.72);
                let sky_exp = (0.30 + 0.45 * ao_vis) * (0.45 + 0.55 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
                var cool_w = in_shade_c * cine_day * surf_cool * sky_exp;
// sf:WEATHER_FX_FLOOR&GARAGE_LIGHTS+
                if (GL_CINEMATIC) {
                    // (`--garage-cinematic`) outdoor sky-blue shadow tint attenuates inside covered decks
                    // so deep concrete cores stay neutral-warm under 4300K LEDs instead of turning cyan.
                    cool_w = cool_w * gl_e;
                }
// sf:WEATHER_FX_FLOOR+
                let cool_tint = mix(vec3<f32>(0.91, 0.99, 1.13), vec3<f32>(0.86, 0.97, 1.19), cine_low_sun);
                indirect_d = mix(indirect_d, indirect_d * cool_tint, clamp(cool_w * select(0.72, 0.88, SF_GAME_CINEMATIC), 0.0, 0.88));
                if (SF_GAME_CINEMATIC) {
                    // Grounded daytime shadow-to-key separation (negative fill strictly in shadow).
                    let gc_shade_neg = mix(0.82, 1.0, smoothstep(0.10, 0.72, ao_vis));
                    indirect_d = indirect_d * mix(1.0, gc_shade_neg, in_shade_c * cine_day * 0.72);
                }
            }
        }
    }
// sf:end

    // Indirect specular: the sky along the reflection, blurred with roughness.
    var specular_n = n;
// sf:PBR_MATERIALS+
    // Preserve the authored probe convention. The procedural brush broadens
    // the highlight about n. Steering the ray towards v instead would reverse
    // parallax once the bend crosses half the view angle.
    if (authored_aniso) {
        specular_n = pbr_bent_normal(n, v, grain_axis, rough, pbr_finish.emissive.z);
    }
// sf:end
    var r = reflect(-v, specular_n);
    if (reflection_response) {
        r = lk_environment_ray(specular_n, select(ng, n, lk_no_contact_shadow || dot(ng,v) <= 0.), v, rough);
    }
    let sharp = 1.0 - lk_smooth(0.15, 0.5, rough);
    var lk_base_closed = lk_closed_ground;
    // A room or facade probe supplies the entire reflection. Evaluate
    // the nine sky coefficients only where their light contributes.
    var rad = vec3<f32>(0.0);
// sf:INTERIOR_VOLUMES+
    if (iv_sky_open) {
// sf:end
        if (SF_HOUSE && (s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR)) { // (only the house's surfaces take these classes)
            rad = room_radiance;
        } else if (fa_probe_on()) {
            // the scene probe is the specular environment (glass reads it
            // through the glazing floor and canyon parallax).
            if (glass) {
                rad = fa_glazing(r, world, rough);
                lk_base_closed = 0.;
            } else {
// sf:AAA_BUILDINGS-
                rad = fa_probe_sample(r, fa_probe_lod(rough));
                lk_base_closed = 0.;
// sf:end
// sf:AAA_BUILDINGS&!PROBE_HANDOVER+
                if (!SF_AAA_BRDF || sharp > 0.0 || lk_phys() <= 0.0) {
                    rad = fa_probe_sample(r, fa_probe_lod(rough));
                    lk_base_closed = 0.;
                } else {
                    rad = lk_sh(r) / LK_PI;
                }
// sf:AAA_BUILDINGS&PROBE_HANDOVER+
                // (`--probe-handover`) The blend further down is not in these builds, so the source
                // would change in one step at roughness 0.5: a surface whose roughness wavers there
                // breaks into flakes of the other source. Outdoors it changes over a range.
                var probe_w = 1.0;
                if (SF_AAA_BRDF && lk_phys() > 0.0) {
                    probe_w = 1.0 - lk_smooth(0.5, 0.7, rough);
// sf:AAA_BUILDINGS&PROBE_HANDOVER&INTERIOR_VOLUMES+
                    // In a room with windows the probe is the room and the coefficients are the
                    // open sky: it keeps the probe. (A volume sealed from the sun, a station or a
                    // bore, has its own reflections further down.)
                    probe_w = max(probe_w, iv.weight - iv.seal_sun);
// sf:AAA_BUILDINGS&PROBE_HANDOVER+
                }
                if (probe_w < 1.0) {
                    rad = lk_sh(r) / LK_PI;
                }
                if (probe_w > 0.0) {
                    rad = mix(rad, fa_probe_sample(r, fa_probe_lod(rough)), probe_w);
                }
                lk_base_closed = lk_closed_ground * (1.0 - probe_w);
// sf:end
            }
        } else {
            rad = lk_surface_sky(r, lk_sh(r) / LK_PI, sharp);
            if (pg && pgs.cover > 0.0) {
                // the probe grid is the specular environment where its probes reach
                // (glass through the glazing floor and the canyon lift).
// sf:ENCLOSED_LIGHT+
                // Factor the missing lower lobe out of the analytic part
                // before the grid blend. The common visibility still runs.
                let pool_min = select(0., 0.45, glass && (SF_UNIFIED_REFLECT || SF_GLASS_RT));
                rad *= amb_before_probe(av, r, pool_min, lk_base_closed);
                lk_base_closed = 0.;
// sf:end
                rad = mix(rad, pg_reflect(pgs, r, world, rough, glass), pgs.cover);
            }
        }
// sf:INTERIOR_VOLUMES+
    }
// sf:end
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF && !(SF_UNIFIED_REFLECT || SF_GLASS_RT) && fa_probe_on() && !glass && sharp > 0.0 && !(SF_HOUSE && (s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR))) {
        let pw_p = lk_phys();
        if (pw_p > 0.0) {
            // Glossy non-glass hits only (street-level kit/GLB `glass` keeps its crisp `fa_glazing` +
            // `cg_apply` cobalt sky reflections untouched so hillside residential bay windows in `09`
            // never wash out into chalky overcast grey): replace raw unscaled Preetham sky texels
            // from `probe_fill.wgsl` with physical sky + live clouds while keeping real building reflections.
            var rad_cal = rad;
            var sky_gain = 1.;
// sf:AAA_BUILDINGS&ENCLOSED_LIGHT+
            sky_gain = amb_before_probe(av, r, 0., lk_closed_ground);
// sf:AAA_BUILDINGS+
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
                rad_cal = mix(rad, p_env * sky_gain, sky_like * pw_p);
            }
            rad = mix((lk_sh(r) / LK_PI) * sky_gain, rad_cal, sharp);
        }
    }
// sf:end
    // glossy (wet) ground reflects the previous frame where its ray finds it.
    // (`--look cinematic`, stage L3) on car paint the clearcoat's sharper reflection (below)
// sf:PHYSICAL_MATERIALS+
    // The vehicle pass can use near shadows only. Far shadow coverage
    // must not determine whether the authored lacquer exists.
    let coat_quality = SKY_CINE_FULL || SF_CAR_MATERIALS;
// sf:PHYSICAL_MATERIALS-
    let coat_quality = SKY_CINE_FULL;
// sf:end
// sf:PBR_MATERIALS-
    let coat_on = LK_GLASS_COAT && LK_COAT && coat_quality && sky_coat > 0.0;
// sf:PBR_MATERIALS+
    let coat_on = (LK_GLASS_COAT && LK_COAT && coat_quality && sky_coat > 0.0)
        || (PBR_COAT && pbr_authored && pbr_finish.emissive.x > 0.);
// sf:end
    // the house's kitchen and its other local probes reflect their own captured room
    // (draw.wgsl `kitchen_reflection`, `floor_reflected_room`): no screen-space term,
    // ambient volume or environment intensity over it.
    let kitchen = SF_HOUSE && (s.env == ENV_LOCAL_PROBE || s.env == ENV_INTERIOR_FLOOR);
    // The street's polished-stone coat (street_pbr.wgsl `sg_coat`) comes and goes with the view's
    // angle. It is its own thin lobe (added where the coat is lit, below): were it to pick the
    // road's own reflection too (its class, roughness and normal), the whole road would step where
    // the coat starts, a ring round the camera at 30 degrees below the horizon.
    let base_coat = coat_on && s.env != ENV_ASPHALT && s.env != ENV_SIDEWALK;
    let lk_vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    let lk_rt_near = lk_full_reflection(world, lk_vd);
    // (`--glass-rt`) Within the full-weight hardware RT reflection zone (< 290 m opaque,
    // < 180 m inline F_BLEND glass), `rt_composite` / `BLEND_GLASS_RT_HOOK` replaces
    // `indirect_s` completely; skip redundant 2.5D heightfield & vertical SSR ray-marches.
    var gl_rt_skip = false;
    // the garage's covered decks alone (`gl_rt_skip` also holds the car wash's wet tunnel, `--gas-station`)
    var gl_garage_skip = false;
// sf:SUPERMARKET+
    // (`--gas-station`) Enclosed wet car-wash tunnel concrete & ceramic tile (`F_WET_SURFACE`)
    // are not in the simplified far RT BVH: bypass far RT override so real-time screen-space
    // reflections (`ssr`) reflect the actual 3D brushes, stainless arches, rails & exit portal.
    gl_rt_skip = gs_wet_tun;
// sf:GARAGE_LIGHTS+
    // (`--ref-lookdev`, `EO_*` light env) Covered garage decks skip hardware RT reflection
    // replacement in `rt_composite.rs` (`rg_gl_skip`), so exclude them from `lk_rt_opaque_cov`
    // as well to allow real-time screen-space reflections (`ssr`) on garage concrete floors.
    gl_garage_skip = (GL_ENCLOSURE || (SF_REF_LOOKDEV && GL_ENCLOSURE_EYE)) && gl_e < 0.99 && (SF_REF_LOOKDEV || EO_LIGHT_ENV_ACTIVE);
    gl_rt_skip = gl_rt_skip || gl_garage_skip;
// sf:end
    // (`--game-cinematic` / `--optics-pbr`) Keep wet non-mirror road films (`rough > 0.22`) and wet
    // sloped/vertical porous concrete walls (`abs(ng.y) < 0.82`) on full-res SSR + unified physical
    // sky + real specular occlusion rather than half-res blurry RT sky-miss wash (mirror puddles
    // `rough <= 0.22` and architectural glass stay traced).
    // A partly traced pixel still needs its raster reflection underneath.
    let wet_receiver = SF_WET_OPTICS && !glass && !kitchen && ng.y > 0.6 &&
        (sky_streak_w > 0.01 || (sky_w2_water > 0.01 && (s.env == ENV_ASPHALT || s.env == ENV_SIDEWALK || s.env == ENV_WET_FILM)));
    let gc_wet_film = !glass && !kitchen && (
        ((SF_GAME_CINEMATIC || SF_OPTICS_PBR) && (
            (ng.y > 0.6 && (sky_w2_water > 0.01 || sky_streak_w > 0.01) && rough > select(0.10, 0.22, SF_OPTICS_PBR && !SF_GAME_CINEMATIC))
            || (SF_OPTICS_PBR && s.metal < 0.25 && abs(ng.y) < 0.82 && sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x >= 0.02)
        ))
        // Matches `rt_reflect.wgsl`: keep damp vertical porous concrete/masonry walls on full-res
        // physical sky + SSR + analytic local-light sheen instead of noisy 1-spp half-res RT.
        || (s.metal < 0.25 && abs(ng.y) < 0.82 && rough >= 0.34 && sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x >= 0.02)
    );
    // Inside sky-sealed interiors (`iv.seal_sky > 0.05` / `sm_enc > 0.5`), stacked `F_BLEND` glass
    // skips inline BVH traces (`lk_blend_rt_skip`) and vertical/sloped brushed or rough opaque
    // surfaces (`iv.seal_sky > 0.5 && ng.y < 0.70 && rough >= 0.10`) skip half-res BVH traces
    // (`lk_iv_skip_rt`), using the smooth parallax interior cubemap IBL directly.
    var lk_iv_skip_rt = false;
// sf:PHYSICAL_MATERIALS+
    var finish_ray_weight = 1.;
// sf:end
    var lk_blend_rt_skip = false;
    var lk_room_glass = false; // (`--room-glass`, room_glass.rs) small glass in a room the sun reaches: the ray, and no sky in its place
// sf:INTERIOR_PBR+
    if (LK_INTERIOR_PBR && sm_enc > 0.5) {
        lk_blend_rt_skip = true;
    }
// sf:end
// sf:INTERIOR_VOLUMES+
    lk_room_glass = ROOM_GLASS && iv_clear_glass && iv.seal_sun < 0.05;
    if (iv.seal_sky > 0.05 && !lk_room_glass) {
        lk_blend_rt_skip = true;
    }
// sf:INTERIOR_VOLUMES&!HOUSE_CYCLES_PBR+
    if (iv.seal_sky > 0.5 && !glass && !kitchen && rough >= 0.10 && (ng.y < 0.70 || (!(SF_HYBRID_REFLECT || SF_RADIANCE_CACHE) && SF_STATION_PATINA && world.y < 0.0))) {
// sf:INTERIOR_VOLUMES&HOUSE_CYCLES_PBR+
    let hc_rt_r_lim = select(0.10, 0.18, LK_HOUSE_CYCLES_PBR && world.y >= 0.0);
    if (iv.seal_sky > 0.5 && !glass && !kitchen && rough >= hc_rt_r_lim && (ng.y < 0.70 || (!(SF_HYBRID_REFLECT || SF_RADIANCE_CACHE) && SF_STATION_PATINA && world.y < 0.0))) {
// sf:INTERIOR_VOLUMES&PHYSICAL_MATERIALS+
        // Inside, transition smoothly from dielectric probe lighting to a
        // conductor's traced lobe. Use the same roughness limit as outdoors.
        finish_ray_weight = select(smoothstep(0.20, 0.50, s.metal), 1., base_coat);
        lk_iv_skip_rt = finish_ray_weight <= 0.;
// sf:INTERIOR_VOLUMES&!PHYSICAL_MATERIALS+
        lk_iv_skip_rt = true;
// sf:INTERIOR_VOLUMES+
    }
// sf:end
// sf:LIGHT_BALANCE&GLASS_RT-
    let lk_rt_opaque_cov = !wet_receiver && (SF_GLASS_RT || LK_RT_OPAQUE_REFL) && frame.copy_step.z < 0.5 && (m.flags & F_BLEND) == 0u && rough <= 0.58 && lk_rt_near && !gc_wet_film && !lk_iv_skip_rt && !gl_rt_skip;
// sf:LIGHT_BALANCE&GLASS_RT+
    // (`--light-balance`, light_balance.rs) the wet film on the ground is not traced: its one
    // ~0.45-0.5 lobe at half resolution is mostly sky misses, a light grey wash over the wet
    // road. It keeps the screen-space reflection, the unified environment and its streaks;
    // near-mirror water (puddles, ponds: LB_MIRROR_ROUGH) stays traced.
    let lb_wet_cut = select(LB_MIRROR_ROUGH, 0.38, SF_PHOTOREAL);
    let lb_wet_film = (LB_PARTS & LB_PART_WET) != 0u && !glass && !kitchen && ng.y > 0.6 && sky_w2_water > 0.0 && rough > lb_wet_cut;
    let lk_rt_opaque_cov = !wet_receiver && (SF_GLASS_RT || LK_RT_OPAQUE_REFL) && frame.copy_step.z < 0.5 && (m.flags & F_BLEND) == 0u && rough <= 0.58 && lk_rt_near && !lb_wet_film && !gc_wet_film && !lk_iv_skip_rt && !gl_rt_skip;
// sf:end
    let lk_rt_blend_cov = SF_GLASS_RT && frame.copy_step.z < 0.5 && glass && (m.flags & F_BLEND) != 0u && !kitchen && !(SF_HOUSE && room_enclosure > 0.5) && !lk_blend_rt_skip && rough <= 0.20 && lk_vd > 0.0 && lk_vd < 180.0 && !lk_regional_view();
// sf:UNIFIED_REFLECT+
    let ur_cls = lk_refl_class(rough, s.metal, glass, base_coat, sky_streak_w, s.env);
    var ur_outdoor = (SF_UNIFIED_REFLECT || SF_GLASS_RT) && !kitchen && ur_cls != REFL_NONE && !(SF_HOUSE && room_enclosure > 0.5);
// sf:UNIFIED_REFLECT&INTERIOR_VOLUMES+
    ur_outdoor = ur_outdoor && iv.seal_sky < 0.999;
// sf:UNIFIED_REFLECT+
    // Rough metal and wet films can still be classified as glossy after the
    // environment blend has faded out. Resolve only the lobes with weight.
    let u_blend = select(1.0 - lk_smooth(0.20, 0.36, rough), 1.0, ur_cls == REFL_MIRROR);
    if (ur_outdoor && !lk_rt_opaque_cov && !lk_rt_blend_cov && u_blend > 0.0) {
        var u_gain = 1.;
// sf:UNIFIED_REFLECT&ENCLOSED_LIGHT+
        // When the base already contains captured radiance, correct
        // only the outdoor estimates introduced by this second blend.
        u_gain = amb_before_probe(av, r, select(0., 0.45, glass), lk_closed_ground - lk_base_closed);
// sf:UNIFIED_REFLECT+
        var u_blur = (lk_sh(r) / LK_PI) * u_gain;
        if (sharp > 0.0) {
            let has_p = fa_probe_on() || (pg && pgs.cover > 0.0);
            let u_env = lk_unified_env(r, rough, world, ng, rad, select(0., 1., has_p), glass, u_gain);
            u_blur = mix(u_blur, u_env, sharp);
        }
        rad = mix(rad, u_blur, u_blend);
    }
// sf:end
    if (SF_HOUSE && room_enclosure > 0.0 && s.env != ENV_LOCAL_PROBE && s.env != ENV_INTERIOR_FLOOR) {
        let local = select(indoor_field * (hemi + look.ambient.xyz + env_e * env_i) / LK_PI, room_diffuse + surface_fixture, measured_room);
        rad = mix(rad, local, room_enclosure * smoothstep(0.18, 0.75, rough));
    }
// sf:PHOTOREAL_CITY|OPTICS_PBR|PBR_LIGHTING-
    var spec_occ = clamp(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
// sf:PHOTOREAL_CITY|OPTICS_PBR|PBR_LIGHTING+
    // (`--photoreal` / `--optics-pbr`) Single-bounce raw visibility for specular occlusion (Lagarde & de Rousiers):
    // prevents multi-bounce diffuse AO lift from leaking unoccluded sky IBL under cars, feet, and arches.
    let ao_spec = s.ao * ao4.a;
    var spec_occ = clamp(pow(nv + ao_spec, exp2(-16.0 * rough - 1.0)) - 1.0 + ao_spec, 0.0, 1.0);
// sf:end
// sf:INTERIOR_VOLUMES+
    let iv_refl_r_max = select(0.48, 0.56, SF_RADIANCE_CACHE || SF_HYBRID_REFLECT);
    if (((SF_GLOBAL_GI || SF_HYBRID_REFLECT || SF_RADIANCE_CACHE) || (SF_STATION_PATINA && world.y < 1.8)) && iv.seal_sky > 0.05 && !glass && ng.y > 0.70 && rough <= iv_refl_r_max) {
        // Complement deeply occluded damp recessed ground & honed/burnished granite and marble with
        // crisp real-time grazing reflections (SSR + RT reflections + parallax probes) off the floor.
        let damp_refl_keep = 1.0 - smoothstep(0.18, iv_refl_r_max, rough);
        spec_occ = mix(spec_occ, max(spec_occ, s.ao * (0.66 + 0.34 * ao_vis)), damp_refl_keep * 0.80);
    }
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES+
    if (LK_HOUSE_CYCLES_PBR && iv.weight > 0.05 && !glass && s.metal > 0.85 && rough < 0.10) {
        // (`--house-cycles-pbr`) Keep indoor silvered mirrors at full RT/probe clarity
        // instead of dimming wall-mounted mirrors with recess GTAO specular occlusion.
        spec_occ = max(spec_occ, mix(0.85, 1.0, s.ao));
    }
// sf:end
// sf:UNIFIED_REFLECT+
    // LIGHT-LEDGER(mirror-spec-occlusion-floor): a mirror-class surface's reflection is never
    // occluded under 45 %, whatever blocks it (a fin under an arcade reflects the open sky).
    if (ur_outdoor && ur_cls == REFL_MIRROR && (!(SF_GAME_CINEMATIC || SF_PHOTOREAL || SF_OPTICS_PBR) || glass) && !SF_TRUE_DARK) {
        spec_occ = mix(0.45, 1.0, spec_occ);
    }
// sf:end
    let gl_is_bldg = object != 0u && ((objects[object].kind & 255u) == 5u || (objects[object].kind & 255u) == 4u);
    if (is_water) {
        spec_occ = mix(0.58, 1.0, smoothstep(0.14, 0.68, ao4.a));
    }
    var ssr = vec4<f32>(0.0);
// sf:INTERIOR_VOLUMES+
    // Stacked clear architectural glass (4-6 layers at elevator shafts/cabs/doors/booths/faregates)
    // reflects the real 3D parallax cubemap + crisp tube glints directly without multi-layer SSR;
    // vertical opaque SSR stays gated to smooth chrome (`rough <= 0.22`), and glossy marble floors
    // keep crisp interior SSR (`iv_ssr_interior`).
    let iv_thin_glass_ssr = iv_clear_glass;
    let iv_ssr_vert = iv.weight > 0.05 && n.y < 0.6 && !iv_thin_glass_ssr && (glass || rough <= 0.22);
    iv_ssr_allow = iv_ssr_vert;
    iv_ssr_interior = iv.weight > 0.05 && !is_water; // (the park lake and the indoor pools keep the full march)
    if (!lk_satin_wheel && !iv_thin_glass_ssr && !kitchen && !lk_rt_opaque_cov && !(SF_GLASS_RT && (glass || n.y < 0.6))) {
// sf:INTERIOR_VOLUMES-
    if (!lk_satin_wheel && !kitchen && !lk_rt_opaque_cov && !(SF_GLASS_RT && (glass || n.y < 0.6))) {
// sf:end
        sky_sr_glass = glass; // (`--screen-reflect`) panes trace too
        sky_sr_interior = gl_rt_skip;
        sky_sr_brushed = gl_garage_skip && gl_is_bldg && (s.metal > 0.55 || (s.metal < 0.05 && rough < 0.12 && abs(ng.y) < 0.45));
        var ssr_n = select(specular_n, select(ng, n, lk_no_contact_shadow), base_coat);
        if (((gl_rt_skip && !gl_garage_skip) || (gl_garage_skip && gl_is_bldg)) && ng.y > 0.65 && s.metal < 0.55) {
            // Preserve crisp concrete micro-aggregate grain on damp concrete and dry sealed decks while allowing
            // near-mirror flatness (`0.12`) inside standing car-wash tunnel water puddles (`rough < 0.08`).
            let wet_flat = mix(0.12, 0.48, smoothstep(0.03, 0.22, rough));
            ssr_n = normalize(mix(ng, n, wet_flat));
        }
// sf:UNIFIED_REFLECT-
        ssr = sky_surface_reflection(world, ssr_n, v, select(rough, sky_coat_rough, base_coat), is_water);
// sf:end
// sf:UNIFIED_REFLECT+
        let ssr_r = select(select(rough, min(rough, 0.08), glass), sky_coat_rough, base_coat);
        ssr = sky_surface_reflection(world, ssr_n, v, ssr_r, is_water);
// sf:end
        sky_sr_interior = false;
        sky_sr_brushed = false;
    } else if (!lk_satin_wheel && !kitchen && !lk_rt_opaque_cov && SF_GLASS_RT && gl_garage_skip && !glass && n.y < 0.6) {
        // Covered garage vertical brushed stainless, rolled domes, dark cabinet glass & parked
        // car flanks bypass outdoor Glass-RT skip so indoor reflections run under `--glass-rt`.
        sky_sr_glass = false;
        sky_sr_interior = true;
        sky_sr_brushed = gl_is_bldg && (s.metal > 0.55 || (s.metal < 0.05 && rough < 0.12 && abs(ng.y) < 0.45));
        let ssr_n2 = select(specular_n, select(ng, n, lk_no_contact_shadow), base_coat);
        ssr = sky_surface_reflection(world, ssr_n2, v, select(rough, sky_coat_rough, base_coat), is_water);
        sky_sr_interior = false;
        sky_sr_brushed = false;
    }
// sf:INTERIOR_VOLUMES+
    iv_ssr_allow = false;
    iv_ssr_interior = false;
    if (iv_ssr_vert && !glass && ssr.a > 0.0) {
        let iv_v_fade = smoothstep(0.24, 0.12, rough) * select(1.0, 0.45, s.metal > 0.5);
        ssr = vec4<f32>(ssr.rgb, ssr.a * iv_v_fade);
    }
// sf:end
    var rad_e = rad;
    var gl_runway_add = vec3<f32>(0.0);
    var gl_indoor_ref = 0.0;
    var gl_in_env = false;
    if (indoor_water) {
        rad_e = lm_water_env;
    } else if (!kitchen) {
        rad_e = rad * env_s;
        if (amb) {
            // the ambient volume: the environment by the sky seen along the
            // reflection, what blocks it by its own radiance (ambient.wgsl).
            let aw = amb_reflection(av, r);
// sf:UNIFIED_REFLECT-
            rad_e = rad_e * amb_env_weight(aw.x, r.y, 0., lk_base_closed) + amb_occluder_light() * (env_s * aw.y / LK_PI); // (`--occluder-light`: the shaded walls)
// sf:end
// sf:UNIFIED_REFLECT+
            if (ur_outdoor && glass) {
                // `lk_unified_env` already resolved 2.5D skyline & probe occlusion along `r`;
                // avoid double-crushing sunlit opposing facades inside urban canyons.
                rad_e = rad_e * amb_env_weight(aw.x, r.y, 0.45, lk_base_closed) + amb_occluder_light() * (env_s * aw.y * 0.45 / LK_PI);
            } else {
                rad_e = rad_e * amb_env_weight(aw.x, r.y, 0., lk_base_closed) + amb_occluder_light() * (env_s * aw.y / LK_PI);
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
        if (LK_INTERIOR_PBR && sm_fallback > 0.0) {
            // (`--interior-pbr`) the terrazzo, the deli glass, the chrome and the bottles reflect the
            // store (and the tubes, the traced reflections), not the outdoor sky.
            rad_e = mix(rad_e, lk_sm_env_rad(r, sm_base), sm_fallback);
        }
// sf:end
// sf:INTERIOR_VOLUMES+
        if (iv.seal_sky > 0.0 || (iv.weight > 0.05 && (iv_flags_of(iv, world.y) & IV_PARALLAX_PROBE) != 0u)) {
            let iv_fb_rad = select(
                iv_env_fallback(r, iv_ambient_floor_of(iv, world.y).rgb, iv_reflection_base),
                iv_env_fallback_crisp(r, iv_ambient_floor_of(iv, world.y).rgb, iv_reflection_base),
                SF_RADIANCE_CACHE || SF_HYBRID_REFLECT
            );
            var iv_env_rad = iv_fb_rad;
            if (frame.copy_step.z < 0.5 && (iv_flags_of(iv, world.y) & IV_PARALLAX_PROBE) != 0u && (glass || s.metal > 0.15 || rough <= 0.72)) {
                // Single-probe parallax lookup on stacked thin transparent glass (`slot_hint < -1.5`).
                let iv_slot_h = select(iv_probe_min_of(iv, world.y).w, -2.0, iv_thin_glass_ssr && iv_probe_min_of(iv, world.y).w < 0.0);
                let pg_iv = pg_sample_interior(world, r, rough, iv_probe_min_of(iv, world.y).xyz, iv_probe_max_of(iv, world.y).xyz, iv_slot_h);
                iv_env_rad = mix(iv_fb_rad, pg_iv.rgb, pg_iv.w);
            }
            let iv_spec_w = select(select(iv.seal_sky, max(iv.seal_sky, iv.weight * 0.85), (iv_flags_of(iv, world.y) & IV_PARALLAX_PROBE) != 0u), 1.0, lk_room_glass);
            if (iv_well_open > 0.001 && !iv_sky_open) {
                rad_e = (lk_sh(r) / LK_PI) * env_s;
            }
            rad_e = mix(rad_e, iv_env_rad, clamp(iv_spec_w * (1.0 - iv_well_open), 0.0, 1.0));
        }
// sf:end
// sf:GARAGE_LIGHTS+
        rad_e = rad_e * gl_e; // (`--garage-enclosure`) attenuate outdoor sky IBL inside covered decks
// sf:end
// sf:SUPERMARKET+
        if (gs_wet_tun) {
            // (`--gas-station`) Enclosed wet car-wash tunnel reflection cavity: suppress open-sky
            // dome wash for true chiaroscuro AND lift roofed-tunnel `spec_occ` (preserving tight
            // contact shadows via `ao4.a * s.ao`) so standing water puddles reflect real-time 3D
            // SSR (cobalt brushes, arches, yellow rails), receding overhead vapor-tight LEDs, and
            // the bright sunlit exit portal cleanly from entrance to exit.
            let tun_day = 1.0 - smoothstep(0.15, 0.85, max(skyu.night.x, skyu.night.z));
            let cav_env = rad_e * mix(0.24, 0.16, tun_day);
            if (ng.y > 0.65) {
                let wet_k = smoothstep(0.30, 0.020, rough);
                let ao_mask = smoothstep(0.05, 0.26, ao4.a) * s.ao;
                // Roofed-tunnel ceiling lowers sky-hemisphere `ao`, which otherwise crushes Lagarde
                // `spec_occ` down to ~0.05 on mirror water; keep contact crevices dark via `ao_mask`.
                spec_occ = mix(spec_occ, mix(0.68, 1.0, ao_mask), wet_k * 0.92);
                let n_tun = normalize(mix(ng, n, mix(0.10, 0.48, smoothstep(0.025, 0.22, rough))));
                let r_t = reflect(-v, n_tun);
                let r_xz_l = max(length(r_t.xz), 1e-4);
                let r_xz_n = r_t.xz / r_xz_l;
                // Tunnel axis runs north-south along world Z (`abs(r_xz_n.y)`); narrow grazing exit portal
                let axis_align = abs(r_xz_n.y);
                let portal_h = exp(-pow((r_t.y - 0.042) / 0.12, 2.0)) * smoothstep(0.002, 0.016, r_t.y);
                let led_h = smoothstep(0.010, 0.045, r_t.y) * (1.0 - smoothstep(0.32, 0.66, r_t.y));
                let r_hit = clamp(3.35 / max(r_t.y, 0.03), 2.0, 26.0);
                let hit_xz = world.xz + r_xz_n * r_hit;
                // Periodic 4.5 m overhead vapor-tight LED tube reflection bands along tunnel world Z
                let led_row = 0.22 + 0.78 * pow(max(cos(hit_xz.y * 1.40), 0.0), 2.5);
                let arch_phase = 0.5 + 0.5 * sin(hit_xz.y * 0.56);
                let arch_tint = mix(vec3<f32>(0.22, 0.76, 1.00), vec3<f32>(0.94, 0.28, 0.70), arch_phase);
                let port_col = mix(
                    vec3<f32>(0.18, 0.25, 0.36),
                    (look.hemi_sky.xyz * 0.68 + look.key.xyz * max(look.sun.y, 0.0) * 0.14 + vec3<f32>(0.34, 0.37, 0.38)),
                    tun_day,
                ) / LK_PI;
                let led_col = vec3<f32>(0.90, 0.96, 1.00) * (mix(0.62, 0.92, tun_day) / max(look.key.w, 0.22));
                let wet_nv = max(dot(n_tun, v), 0.0);
                let wet_fss = max(fss, vec3<f32>(0.075 + 0.52 * pow(1.0 - wet_nv, 2.8)) * wet_k);
                let ssr_miss = 1.0 - ssr.a * 0.88;
                // Keep missed-ray environment dark so flooded concrete reads rich dark charcoal-mirror
                // instead of a bright milky veil, letting real-time SSR of brushes, yellow rails & exit
                // portal dominate inside standing water sheets.
                let narrow_portal = pow(axis_align, 26.0);
                rad_e = cav_env * 0.55;
                let runway_port = port_col * (0.72 * portal_h * narrow_portal * mix(0.18, 1.0, tun_day));
                let runway_led = led_col * (mix(2.20, 0.85, tun_day) * led_h * pow(axis_align, 18.0) * led_row);
                let runway_arch = arch_tint * (mix(0.42, 0.10, tun_day) / max(look.key.w, 0.22)) * (led_h * pow(axis_align, 14.0) * 0.75);
                let wet_ssr_boost = ssr.rgb * (ssr.a * wet_k * ao_mask * 1.55) * wet_fss;
                gl_runway_add = gl_runway_add + ((runway_port + runway_led + runway_arch) * (wet_k * ao_mask * ssr_miss) * wet_fss) + wet_ssr_boost;
            } else {
                // Glossy wet-sprayed ceramic tile walls pick up subtle cool receding LED streaks
                let wall_led = exp(-pow((r.y - 0.14) / 0.16, 2.0)) * smoothstep(0.30, 0.05, rough);
                let led_w = vec3<f32>(0.86, 0.94, 1.00) * (mix(0.22, 0.28, tun_day) / max(look.key.w, 0.25));
                spec_occ = mix(spec_occ, mix(0.55, 1.0, smoothstep(0.05, 0.30, ao4.a) * s.ao), 0.65);
                rad_e = cav_env + led_w * (0.48 * wall_led);
            }
        }
// sf:end
// sf:GARAGE_LIGHTS&REF_LOOKDEV_CITY+
        if (GL_ENCLOSURE && gl_e < 0.99) {
            gl_in_env = true;
            // (`--ref-lookdev`, Docs/GAME-REF-AUDIT.md) Physically unit-scaled 3D interior garage
            // reflection dome (anchored strictly to real `open_col * gl_e` and `led_rad`, never
            // an uncalibrated exposure reciprocal) plus additive receding-aisle LED & open-bay
            // concrete floor specular runway so real dark car/column SSR hits never get erased.
            let is_floor_g = gl_is_bldg && ng.y > 0.65 && s.metal < 0.55;
            let is_elev_metal = gl_is_bldg && s.metal > 0.55;
            let n_rg = select(n, normalize(mix(ng, n, 0.52)), is_floor_g);
            let r_g = reflect(-v, n_rg);
            let r_xz_len = max(length(r_g.xz), 1e-4);
            let r_xz_n = r_g.xz / r_xz_len;
            let r_bay = dot(r_xz_n, gl_bay_dir.xz);
            let aisle_perp = vec2<f32>(-gl_aisle_dir.y, gl_aisle_dir.x);
            let d_u = abs(dot(r_xz_n, gl_aisle_dir));
            let d_w = abs(dot(r_xz_n, aisle_perp));
            let aisle_align = max(d_u, d_w);
            let run_axis = select(aisle_perp, gl_aisle_dir, d_u >= d_w);
            let gl_day_r = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
            let open_col = (look.lx[17].xyz * 0.54 + look.lx[22].xyz * 0.46) / LK_PI;
            let led_n_w = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
            let led_unit = GL_DAY_UNITS * pow(max(skyu.bloom_w2.z / GL_DAY_UNITS, 1.0), led_n_w);
            let led_rad = GL_RGB * (GL_LENS_NIT * led_unit);
            gl_indoor_ref = max(lk_luma(open_col) * gl_e * gl_day_r, lk_luma(led_rad) * 0.00085);

            // Physical garage room dome calibrated directly to real deck lighting units
            let floor_ref = open_col * (gl_e * 0.14 * gl_day_r) + led_rad * (0.00022 * smoothstep(-0.98, -0.05, r_g.y));
            let core_ref = open_col * (gl_e * 0.018 * gl_day_r) + led_rad * 0.000055;
            let sof_ref = open_col * (gl_e * 0.030 * gl_day_r) + led_rad * 0.00010;
            let room_base = mix(mix(floor_ref, core_ref, smoothstep(-0.26, 0.08, r_g.y)), sof_ref, smoothstep(0.18, 0.56, r_g.y));
            let bay_win = smoothstep(-0.08, 0.78, r_bay) * smoothstep(-0.28, 0.05, r_g.y) * (1.0 - smoothstep(0.20, 0.56, r_g.y));
            let bay_col = open_col * (gl_e * 1.45 * bay_win * gl_day_r);
            let far_corridor = pow(aisle_align, 4.0) * exp(-pow((r_g.y - 0.032) / 0.09, 2.0));
            let far_day = open_col * (gl_e * 1.10 * far_corridor * gl_day_r);

            if (is_elev_metal) {
                // Evenly-lit architectural #4 satin brushed 304 stainless steel (elevator doors,
                // wrap-around stainless frames, threshold sill & spun lobby bin): warm-neutral
                // concrete lobby bounce + soft open-bay horizontal sheen + overhead luminaire &
                // sconce reflection, with NO artificial 90% black beam hole or double-crushed AO.
                let warm_nick = vec3<f32>(1.04, 1.00, 0.93);
                let horiz_sheen = exp(-pow((r_g.y - 0.02) / 0.22, 2.0));
                let beam_mod = 1.0 - 0.22 * exp(-pow((r_g.y - 0.24) / 0.12, 2.0));
                let ceil_glow = smoothstep(0.10, 0.55, r_g.y);
                let az_band = 0.78 + 0.28 * pow(aisle_align, 2.0);
                let lobby_wall_ref = (open_col * (gl_e * 0.34 * gl_day_r) + led_rad * mix(0.0010, 0.036, gl_day_r)) * warm_nick;
                let ss_miss = (room_base * 0.55 + lobby_wall_ref) * beam_mod
                    + open_col * (gl_e * 0.85 * horiz_sheen * az_band * beam_mod * gl_day_r) * warm_nick
                    + far_day * (0.50 * beam_mod) * warm_nick
                    + led_rad * (mix(0.0014, 0.072, gl_day_r) * ceil_glow + mix(0.0007, 0.035, gl_day_r) * horiz_sheen) * warm_nick;
                rad_e = mix(rad_e, ss_miss, 0.96);
                spec_occ = mix(0.46, 1.0, spec_occ);
            } else if (is_floor_g) {
                // Sealed power-troweled concrete deck (`concrete_floor_worn_001`): dark interior
                // room fallback for SSR misses, PLUS a continuous foreground-to-horizon overhead-LED
                // & open-bay satin specular reflection ribbon along BOTH structural grid axes (`u`
                // and `perp(u)`), attenuated where foreground SSR hits dark parked cars or columns.
                let sealer_r = 1.0 - smoothstep(0.38, 0.45, rough);
                let burn_r = sealer_r * mix(0.45, 1.0, 1.0 - smoothstep(0.18, 0.36, rough));
                rad_e = mix(rad_e, room_base, 0.96);
                let aisle_cone = pow(aisle_align, 28.0) + pow(aisle_align, 9.0) * 0.12;
                let led_elev = smoothstep(0.003, 0.016, r_g.y) * (1.0 - smoothstep(0.55, 0.90, r_g.y));
                let r_hit_d = clamp(2.65 / max(r_g.y, 0.022), 2.2, 72.0);
                let hit_xz = world.xz + r_xz_n * r_hit_d;
                let row_pulse = 0.54 + 0.46 * pow(max(cos(dot(hit_xz, run_axis) * 0.68), 0.0), 1.4);
                let runway_led = led_rad * (mix(0.0044, 0.115, gl_day_r) * led_elev * aisle_cone * row_pulse);
                let bay_open_k = mix(0.55, 1.0, smoothstep(0.02, 0.20, gl_e));
                let day_cone = pow(aisle_align, 22.0) + pow(aisle_align, 7.0) * 0.14;
                let day_elev = smoothstep(0.003, 0.016, r_g.y) * exp(-pow((r_g.y - 0.14) / 0.34, 2.0));
                let runway_day = open_col * (0.24 * bay_open_k * day_cone * day_elev * gl_day_r);
                let aisle_ao_mask = smoothstep(0.04, 0.22, ao4.a) * s.ao * (1.0 - ssr.a * 0.72);
                let f_fg = max(fss, vec3<f32>(select(0.042, 0.072, gl_day_r > 0.5)) * smoothstep(0.12, 0.45, r_g.y));
                gl_runway_add = (runway_led + runway_day) * (burn_r * aisle_ao_mask) * f_fg;
            } else {
                // Indoor dielectrics & painted metals (fire cabinet red enamel + dark cabinet glass,
                // smooth blue pipe bollards, painted columns & soffits):
                let is_cab_glass = s.metal < 0.05 && rough < 0.12;
                var prop_miss = room_base + bay_col * 0.90 + far_day * 0.55 + led_rad * (mix(0.0004, 0.012, gl_day_r) * smoothstep(0.22, 0.75, r_g.y));
                if (is_cab_glass) {
                    // Recessed dark tempered fire-cabinet glass: subtle smooth lobby & ceiling-light
                    // reflection over deep interior cavity (respecting grazing Schlick Fresnel so
                    // oblique views stay rich dark glass rather than washing to bright flat grey).
                    let cab_horiz = smoothstep(-0.22, 0.22, r_g.y) * (1.0 - smoothstep(0.32, 0.68, r_g.y));
                    let cab_led = exp(-pow((r_g.y - 0.14) / 0.16, 2.0));
                    prop_miss = room_base * 0.45 + open_col * (gl_e * 0.55 * cab_horiz * gl_day_r) + led_rad * (mix(0.0006, 0.06, gl_day_r) * cab_led);
                    spec_occ = min(spec_occ, 0.24);
                }
                rad_e = mix(rad_e, prop_miss, 0.96);
            }
        }
// sf:end
// sf:GARAGE_LIGHTS+
        if (SF_REF_LOOKDEV && GL_ENCLOSURE_EYE && gl_e < 0.99) {
            // Lean vehicle-only indoor garage metallic base-coat dome (compiled into `agents_draw`
            // where `REF_LOOKDEV_CITY` is stripped): dark grounded lower bounce + unit-clamped
            // screen-space floor bounce (`ao_in_v`) + crisp overhead 4-ft LED ceiling sheen.
            gl_in_env = true;
            let gl_day_v = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
            let open_v = (look.lx[17].xyz * 0.50 + look.lx[22].xyz * 0.50) / LK_PI;
            let led_nv = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
            let led_uv = GL_DAY_UNITS * pow(max(skyu.bloom_w2.z / GL_DAY_UNITS, 1.0), led_nv);
            let led_rv = GL_RGB * (GL_LENS_NIT * led_uv);
            gl_indoor_ref = max(lk_luma(open_v) * gl_e * gl_day_v, lk_luma(led_rv) * 0.00085);
            let ao_pk_v = max(max(ao4.r, ao4.g), ao4.b);
            let ao_cap_v = max(gl_indoor_ref * mix(0.65, 0.16, gl_day_v), 0.003);
            let ao_in_v = select(vec3<f32>(0.0), ao4.rgb * (ao_cap_v / (ao_pk_v + ao_cap_v)), ao_pk_v > 1e-6);
            let v_floor = open_v * (gl_e * 0.018 * gl_day_v) + led_rv * 0.000040 + ao_in_v * 0.16;
            let v_core = open_v * (gl_e * 0.008 * gl_day_v) + led_rv * 0.000018;
            let v_led = led_rv * (mix(0.0020, 0.007, gl_day_v) * exp(-pow((r.y - 0.44) / 0.10, 2.0)));
            let v_bay = open_v * (gl_e * 0.032 * gl_day_v * exp(-pow((r.y - 0.04) / 0.10, 2.0)));
            rad_e = mix(rad_e, mix(v_floor, v_core, smoothstep(-0.22, 0.08, r.y)) + v_led + v_bay, 0.985);
        }
// sf:end
        if (SF_REF_LOOKDEV && !gl_is_bldg && coat_on && !gl_in_env) {
            // (`--ref-lookdev`) Global outdoor metallic base-coat horizon contrast & road multi-bounce
            // on vehicles: bright sky above r.y > 0.03 snapping into dark street-canyon facade dip
            // and warm sunlit asphalt/curb road reflection + screen-space bounce below r.y < 0.
            let sky_b_v = smoothstep(-0.01, 0.09, r.y);
            let dip_b_v = 1.0 - 0.72 * exp(-pow((r.y - 0.01) / 0.075, 2.0));
            let night_bv = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
            let sun_road_b = look.key.xyz * (max(look.sun.y, 0.0) * 0.052 / LK_PI);
            let gnd_b_v = (look.hemi_ground.xyz * (0.28 / LK_PI) + sun_road_b + ao4.rgb * 0.52) * mix(1.0, 0.22, night_bv);
            rad_e = mix(gnd_b_v, rad_e * (1.45 * dip_b_v), sky_b_v);
        }
    }
    var indirect_s = sky_sr_spec(rad_e, ssr, fss, spec_occ); // (`--screen-reflect`) the occlusion on what the trace did not find
    indirect_s = indirect_s + gl_runway_add;
    var lk_spec_f = lk_luma(fss); // the reflectance `indirect_s` was weighed by (the hook sets its own)
    // BLEND_GLASS_RT_HOOK
// sf:ONE_BRDF+
    // Environment-reflection spectral thin-film (coated low-E architectural glazing & damp/wet road oil slicks)
    // placed AFTER BLEND_GLASS_RT_HOOK so `--glass-rt` reflections receive physical interference shifts,
    // plus brushed-metal multi-scatter energy recovery on sky/canyon IBL reflections.
    if (glass && !is_water && rw_pane_r > 0.0) {
        // (`--real-windows`) this glass has its own measured reflectance; no film of a guessed thickness over it
    } else if (glass && !is_water) {
        let opd_eg = 360.0 + 190.0 * sin(world.x * 0.08 + world.z * 0.07 + world.y * 0.04);
        let f_eg = brdf_thin_film_fresnel(nv, f0, opd_eg, 1.54);
        let eg_ratio = clamp(f_eg / max(brdf_f_schlick(nv, f0), vec3<f32>(0.02)), vec3<f32>(0.42), vec3<f32>(2.45));
        // lr:thin if (!lr_sheet) {
        indirect_s = indirect_s * mix(vec3<f32>(1.0), eg_ratio, 0.78);
        // lr:thin }
    } else if (ng.y > 0.78 && !is_water && s.env == select(ENV_ASPHALT, ENV_FUEL_SPILL, SF_CLEAN_PUDDLES) && (skyu.wet.x > 0.04 || sky_w2_water > 0.01 || sky_streak_w > 0.01 || rough < 0.42)) {
        let oil_ew_wet = smoothstep(0.04, 0.22, max(skyu.wet.x, max(sky_w2_water, max(sky_streak_w, (0.42 - rough) * 0.9))));
        let op_e = world.xz * 0.28;
        let oil_ewarp = vec2<f32>(st_noise(op_e * 1.4 + vec2<f32>(2.1, 7.3)), st_noise(op_e * 1.4 + vec2<f32>(9.4, 3.8))) - 0.5;
        let oil_ef = st_noise(op_e + oil_ewarp * 1.25) * 0.62 + st_noise(op_e * 2.6 + oil_ewarp * 1.6 + vec2<f32>(4.2, 8.7)) * 0.38;
        let oil_ew = smoothstep(0.46, 0.70, oil_ef) * oil_ew_wet;
        if (oil_ew > 0.01) {
            let opd_eo = 320.0 + 980.0 * clamp((oil_ef - 0.44) * 2.2, 0.0, 1.0) + 140.0 * sin(world.x * 1.6 + world.z * 1.5 + oil_ewarp.x * 5.0);
            let f_eo = brdf_thin_film_fresnel(nv, vec3<f32>(0.045), opd_eo, 1.52);
            // Physical Airy spectral interference band (cyan / emerald / violet / gold motor-oil sheen on wet bitumen).
            let cos_t_o = sqrt(max(1.0 - (1.0 - nv * nv) / (1.52 * 1.52), 0.05));
            let ph_o = vec3<f32>(6.2831853 * opd_eo * cos_t_o) / vec3<f32>(630.0, 532.0, 455.0);
            let irid_rgb = (vec3<f32>(0.5) + vec3<f32>(0.5) * cos(ph_o)) * exp(-opd_eo / 2600.0);
            let oil_spec_col = mix(f_eo * 5.0, irid_rgb * 1.65, 0.78);
            let sky_ref = max(rad_e, look.hemi_sky.xyz * 0.28);
            indirect_s = indirect_s + sky_ref * oil_spec_col * (oil_ew * (0.28 + 0.42 * pow(1.0 - nv, 2.0)) * spec_occ);
        }
    } else if (s.metal > 0.25 && !is_water) {
        indirect_s = indirect_s * (1.0 + 0.42 * smoothstep(0.16, 0.72, rough) * smoothstep(0.25, 0.75, s.metal));
    }
// sf:end
// sf:OPTICS_PBR+
    if (glass && !kitchen && abs(ng.y) < 0.72 && rough <= 0.20) {
        // (`--optics-pbr`) Subtle architectural low-iron float-glass reflection tint on blended & raster glazing.
        indirect_s = indirect_s * vec3<f32>(0.96, 0.995, 1.015);
    }
// sf:end
// sf:WINDOW_GLASS&!OPTICS_PBR+
    if (glass) {
        indirect_s = indirect_s * (1.0 - WG_FILM_REFL * wg_dirt); // (`--window-glass`, rooms.wgsl `wg_film`) the old glass's film
    }
// sf:WINDOW_GLASS&OPTICS_PBR+
    if (glass) {
        indirect_s = indirect_s * (1.0 - (WG_FILM_REFL * 0.30) * wg_dirt); // (`--optics-pbr`) restrain cow-spot reflection cutouts
    }
// sf:end
    if (SF_HOUSE && measured_wall > 0.0) {
        // Rough plaster sees the enclosing passage in its broad reflection (the house's measured walls).
        let spec_e = mix(mix(rad_e, ssr.rgb, ssr.a), front_ambient / LK_PI, measured_wall * smoothstep(0.30, 0.75, rough));
        indirect_s = spec_e * fss * spec_occ;
    }
// sf:WEATHER_FX_FLOOR+
    if (SKY_CINE_FULL && (cine_on || ph_on) && lk_out_w > 0.01 && !glass && !is_water && s.env != ENV_WET_FILM && lk_is_out && !kitchen) {
// sf:WEATHER_FX_FLOOR&WAVE_OPTICS+
        let grain_occ = mix(lk_micro_occ, 1.0, lm_beach_film);
        indirect_s = indirect_s * mix(select(0.76, 0.62, SF_PHOTOREAL), 1.0, grain_occ);
// sf:WEATHER_FX_FLOOR&!WAVE_OPTICS+
        indirect_s = indirect_s * mix(select(0.76, 0.62, SF_PHOTOREAL), 1.0, lk_micro_occ);
// sf:WEATHER_FX_FLOOR&PHOTOREAL_CITY+
        indirect_s = indirect_s * ph_arch_occ;
// sf:WEATHER_FX_FLOOR+
        if (!SF_PHOTOREAL && !SF_GAME_CINEMATIC && !SF_OPTICS_PBR && cine_day > 0.001 && !aaa_bldg_on && abs(ng.y) < 0.75 && rough > 0.20) {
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
// sf:SUPERMARKET+
    // (`--gas-station`, `--supermarket`) Downward-facing canopy soffits and interior ceilings
    // (`ng.y < -0.5`) receive almost zero direct sun/sky, so unfiltered 2-slice half-res GTAO
    // bounce (`ao4.rgb`) dominates 70-90% of their brightness as 30-50 cm grey/tan/color blotches.
    // Attenuate noisy stochastic bounce on ceilings (and harsh night-time wall blotches) and supply
    // smooth analytical forecourt/floor upward bounce so white aluminum soffits, FRP wash ceilings,
    // and acoustic shop ceilings read silky smooth day and night.
    let gs_night_b = smoothstep(0.15, 0.85, skyu.night.x);
    bounce = bounce * mix(1.0, 0.06, gs_ceil_w) * mix(1.0, 0.12, gs_night_b);
    if (gs_ceil_w > 0.01 && !glass) {
        let gs_sky_luma = max(lk_luma(look.hemi_sky.xyz + look.key.xyz * max(look.sun.y, 0.0) * 0.35), 0.04);
        let gs_day_up = vec3<f32>(0.97, 0.975, 0.99) * (gs_sky_luma * 0.045) * (1.0 - gs_night_b);
        let gs_night_up = vec3<f32>(0.96, 0.975, 1.00) * (0.036 / max(look.key.w, 0.25)) * gs_night_b;
        let gs_up = (gs_day_up + gs_night_up) * (diffuse / LK_PI) * (0.45 + 0.55 * ao_vis_eff) * s.ao * gs_ceil_w;
        indirect_d = indirect_d + gs_up;
    }
// sf:end
// sf:PHOTOREAL_CITY+
    bounce = bounce * mix(0.38, 1.0, ph_arch_occ);
// sf:end
    var gi_iv_seal = 0.0;
// sf:INTERIOR_VOLUMES+
    gi_iv_seal = iv.seal_sky;
    if (SF_GLOBAL_GI) {
        if (iv.seal_sky > 0.5) {
            if (n.y > 0.72) {
                // Lift upward-facing sealed interior floor multi-bounce pools & poster/sign color bleed.
                let fl_w = smoothstep(0.5, 0.85, iv.seal_sky) * smoothstep(0.72, 0.85, n.y);
                bounce = bounce * mix(1.0, 1.25, fl_w);
            } else if (abs(n.y) < 0.35 && s.ao < 0.45) {
                // Keep tight wall/fascia reveals and recessed pockets darkly sculpted.
                bounce = bounce * mix(0.45, 1.0, smoothstep(0.18, 0.45, s.ao));
            }
        }
    } else if (SF_STATION_PATINA && iv.seal_sky > 0.5 && world.y < 1.8) {
        if (n.y > 0.72) {
            // Lift upward-facing honed station floor multi-bounce pools & poster color bleed
            // so `--station-gi` ON cleanly brightens granite/marble floors (`ΔY > 0`).
            bounce = bounce * 1.25;
        } else if (abs(n.y) < 0.35 && s.ao < 0.45) {
            // Keep louver-shielded upper granite fascia beam & tight wall reveals darkly sculpted.
            bounce = bounce * mix(0.45, 1.0, smoothstep(0.18, 0.45, s.ao));
        }
    }
// sf:end
// sf:INTERIOR_PBR+
    if (SF_GLOBAL_GI && LK_INTERIOR_PBR && sm_fallback > 0.5 && gi_iv_seal <= 0.5) {
        gi_iv_seal = max(gi_iv_seal, sm_fallback);
        if (n.y > 0.72) {
            let sm_fl_w = smoothstep(0.5, 0.85, sm_fallback) * smoothstep(0.72, 0.85, n.y);
            bounce = bounce * mix(1.0, 1.25, sm_fl_w);
        }
    }
// sf:end
    if (SF_GLOBAL_GI) {
        // Smoothly lift outdoor & night multi-bounce consumption outside sealed interiors while
        // preserving crisp contact crevices (`s.ao * ao_vis` near 0 keeps unboosted grounding).
        let out_gi = 1.0 - smoothstep(0.5, 0.85, gi_iv_seal);
        if (out_gi > 0.001) {
            let night_gi = 1.0 - smoothstep(-0.04, 0.08, look.sun.y);
            let crevice_keep = smoothstep(0.08, 0.42, s.ao * ao_vis);
            let out_lift = mix(1.08, 1.16, night_gi);
            bounce = bounce * mix(1.0, mix(0.85, out_lift, crevice_keep), out_gi);
        }
    }
// sf:GARAGE_LIGHTS+
    // (`--garage-enclosure`) attenuate outdoor far-sun-map `ao_sun_bounce` and screen-space
    // exterior bleed inside covered decks so IGN bounce noise never amplifies under indoor exposure.
    bounce = bounce * gl_e;
// sf:end
// sf:GARAGE_LIGHTS+
    if (SF_REF_LOOKDEV && GL_ENCLOSURE_EYE && gl_e < 0.99) {
        // (`--ref-lookdev`) Lean vehicle-only indoor screen-space multi-bounce anchored to
        // `gl_indoor_ref` so parked cars pick up warm floor & neighbor bounce without glowing.
        let in_eye_v = smoothstep(0.02, 0.35, look.lx[17].w);
        let gl_day_bv = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
        let b_cap_v = max(gl_indoor_ref * mix(1.40, 0.20, gl_day_bv), 0.004);
        let b_pk_v = max(max(ao4.r, ao4.g), ao4.b);
        var b_rad_v = vec3<f32>(0.0);
        if (b_pk_v > 1e-6) {
            let b_soft_v = b_cap_v * (b_pk_v / (b_pk_v + b_cap_v));
            b_rad_v = ao4.rgb * (b_soft_v / b_pk_v);
        }
        let indoor_bv = b_rad_v * mix(0.48, 0.16, gl_day_bv) * diffuse * mix(0.35, 1.0, s.ao);
        bounce = mix(bounce, indoor_bv, in_eye_v);
    }
// sf:end
// sf:GARAGE_LIGHTS&REF_LOOKDEV_CITY+
    if (GL_ENCLOSURE && gl_e < 0.99) {
        // (`--ref-lookdev`, Docs/GAME-REF-AUDIT.md) Energy-conserving 4-slice cross-bilateral
        // screen-space color bounce anchored to actual indoor deck lighting units (`gl_indoor_ref`),
        // plus gentle upward floor-bounce fill on vertical concrete drop beams & soffits at night
        // so dark-framed overhead beams carry warm concrete depth instead of collapsing to black.
        let in_eye_w = smoothstep(0.02, 0.35, look.lx[17].w);
        let gl_day_b = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
        let b_cap_g = max(gl_indoor_ref * mix(2.2, 1.35, gl_day_b), 0.008);
        let b_pk_g = max(max(ao4.r, ao4.g), ao4.b);
        var b_rad_g = vec3<f32>(0.0);
        if (b_pk_g > 1e-6) {
            let b_soft_g = b_cap_g * (b_pk_g / (b_pk_g + b_cap_g));
            b_rad_g = ao4.rgb * (b_soft_g / b_pk_g);
        }
        let ceil_w_b = 1.0 - smoothstep(-0.70, -0.25, ng.y);
        let b_gain_g = select(mix(0.62, 0.32, gl_day_b), mix(mix(0.46, 0.40, gl_day_b), mix(0.72, 0.68, gl_day_b), ceil_w_b), gl_is_bldg);
        let up_fill_w = select(0.0, (1.0 - smoothstep(0.15, 0.55, ng.y)) * (1.0 - gl_day_b), gl_is_bldg);
        let night_floor_up = vec3<f32>(0.98, 0.94, 0.87) * (gl_indoor_ref * 0.125 * up_fill_w * mix(0.28, 1.0, ao) * s.ao);
        let indoor_b = (b_rad_g * b_gain_g + night_floor_up) * diffuse * mix(0.35, 1.0, s.ao);
        bounce = mix(bounce, indoor_b, in_eye_w);
    }
// sf:end
    var lk_rt_rough = rough;
// sf:WATER_WAVES+
    // The generic normal variance above broadens the sun highlight. For
    // the reflection use only the lake's own unresolved slope variance.
    if (lake) { lk_rt_rough = s_in.rough; }
// sf:end
    var lk_rt_fss = fss * spec_occ;
    var lk_rt_n = ng;
    // (`--standing-water`) Water levels over the road's triangles: traced with
    // the mesh's own normal, two facets of a crowned road mirrored different
    // things and met in a clean edge.
    if (SF_STANDING_WATER && !is_water && !glass && ng.y > 0.95 && sky_w2_water > 0.05 &&
        dot(n, v) > 0.0 && dot(reflect(-v, n), ng) > 0.0) {
        lk_rt_n = n;
    }
// sf:SURFACE_LIGHTING+
    // A normal map on exposed metal must steer the traced lobe too. Reject
    // overturned normals and reflected rays below the geometric horizon.
    if (s.metal >= 0.5 && !glass && !is_water && s.env != ENV_WET_FILM &&
        dot(n, ng) > 0.0 && dot(n, v) > 0.0 && dot(reflect(-v, n), ng) > 0.0) {
        lk_rt_n = n;
    }
// sf:end
// sf:PBR_MATERIALS+
    if (authored_aniso && !glass && dot(specular_n, ng) > 0. && dot(reflect(-v, specular_n), ng) > 0.) {
        lk_rt_n = specular_n;
    }
// sf:end
    var lk_rt_is_glass = false;
    if (is_water || s.env == ENV_WET_FILM || (ng.y > 0.7 && sky_w2_water > 0.5)) {
        // Route live ripple, raindrop-ring, and wake normals into hardware RT reflections
        // for inland lakes, Conservatory pools, receding beach film, and standing puddles.
        lk_rt_n = n;
    }
// sf:WAVE_OPTICS+
    if (lm_beach_film > 0.0) {
        lk_rt_n = normalize(mix(lk_rt_n, n, lm_beach_film));
    }
// sf:end
    if ((SF_GLASS_RT || LK_RT_OPAQUE_REFL) && !SF_GAME_CINEMATIC && !SF_OPTICS_PBR && !glass && !kitchen && ng.y > 0.7 && sky_streak_w > 0.05 && rough <= 0.45) {
        // Hardware RT traces real curb/car/building occlusion; keep wet puddle/rut reflections crisp near curbs.
// sf:OPTICS_PBR-
        lk_rt_fss = fss * mix(spec_occ, 1.0, select(0.55, 0.14, SF_PHOTOREAL) * clamp(sky_streak_w, 0.0, 1.0));
// sf:OPTICS_PBR+
        lk_rt_fss = fss * mix(spec_occ, 1.0, 0.14 * clamp(sky_streak_w, 0.0, 1.0));
// sf:end
    }
// sf:OPTICS_PBR+
    if ((SF_GLASS_RT || LK_RT_OPAQUE_REFL) && !SF_GAME_CINEMATIC && !glass && !kitchen && ng.y > 0.7 && sky_streak_w > 0.05 && rough <= 0.22 && !gc_wet_film) {
        // Hardware RT + hybrid water SSR already resolve real vehicle/curb/bridge occlusion: lift
        // mid-lane tire-track rut & rain puddle reflections (`rough 0.07..0.16`) while keeping
        // tight dark contact grounding directly underneath tires and car chassis (`ao4.a < 0.06`).
        let pud_k = (1.0 - smoothstep(0.08, 0.22, rough)) * clamp(sky_streak_w, 0.0, 1.0);
        let contact_keep = smoothstep(0.06, 0.28, ao4.a);
        lk_rt_fss = fss * mix(spec_occ, mix(spec_occ, 1.0, 0.78 * contact_keep), pud_k);
    }
// sf:PHYSICAL_MATERIALS+
    var finish_skip_ray = gc_wet_film || lk_iv_skip_rt;
    // Fade both sides of the reflection replacement before the wet-film cutoff.
    // Preserve the raster reflection where the water only partly covers a pixel.
    if (SF_PUDDLE_SHORE && SF_GAME_CINEMATIC && !glass && !kitchen &&
        (s.env == ENV_ASPHALT || s.env == ENV_SIDEWALK) && sky_w2_water > 0.01) {
        let mirror = 1.0 - smoothstep(select(0.0, 0.045, SF_WET_OPTICS), 0.10, rough);
        finish_ray_weight *= mirror;
    }
// sf:end
    if (gc_wet_film) {
// sf:PHYSICAL_MATERIALS-
        lk_rt_rough = 1.0;
// sf:end
        lk_rt_fss = fss * spec_occ;
    }
// sf:LIGHT_BALANCE&GLASS_RT+
    if (lb_wet_film) {
        // (`--light-balance`) the film past what the reflect pass traces (rt_reflect.wgsl skips
        // it, the composite adds nothing); the occlusion boost only on the water still traced.
// sf:LIGHT_BALANCE&GLASS_RT&PHYSICAL_MATERIALS+
        finish_skip_ray = true;
// sf:LIGHT_BALANCE&GLASS_RT&!PHYSICAL_MATERIALS+
        lk_rt_rough = LB_NO_TRACE_ROUGH;
// sf:LIGHT_BALANCE&GLASS_RT+
        lk_rt_fss = fss * spec_occ;
    }
// sf:end
    if (SF_GLASS_RT && glass && !kitchen && !(SF_HOUSE && room_enclosure > 0.5) && (abs(ng.y) < 0.72 || lk_laminated_glass) && rough <= 0.20) {
        // Double-pane insulated glazing unit (IGU) multi-interface Fresnel: `2R / (1 + R)` gives
        // physical ~18-32% oblique reflectance on residential/storefront panes and 30-45% on coated office glass.
// sf:OPTICS_PBR-
        let r1_g = glass_schlick3(f0, max(dot(n, v), 1e-3), 4.0);
// sf:OPTICS_PBR+
        let r1_g = glass_schlick3(f0, max(dot(n, v), 1e-3), 5.0);
// sf:end
        let igu_f = glass_igu3(r1_g);
        lk_rt_n = n;
        lk_rt_fss = max(fss, igu_f) * glass_trace_occ(spec_occ);
        lk_rt_is_glass = true;
// sf:OPTICS_PBR+
        // (`--optics-pbr`) Subtle architectural low-iron float-glass reflection tint so downtown SF
        // storefront plate glass reads as crisp dark-backed architectural mirrors.
        lk_rt_fss = lk_rt_fss * vec3<f32>(0.96, 0.995, 1.015);
// sf:end
// sf:WINDOW_GLASS&!OPTICS_PBR+
        // (`--window-glass`, rooms.wgsl `wg_single`, `wg_film`) a home's single glazing (two faces of
        // F0 0.04, Schlick) in place of the sealed unit, and the old glass's film
        let wg_r1 = glass_schlick(0.04, max(dot(n, v), 1e-3), 4.0);
        let wg_sg = glass_igu(wg_r1) * glass_trace_occ(spec_occ);
        lk_rt_fss = mix(lk_rt_fss, min(lk_rt_fss, vec3<f32>(wg_sg)), wg_single) * (1.0 - WG_FILM_REFL * wg_dirt);
// sf:WINDOW_GLASS&OPTICS_PBR+
        // (`--optics-pbr`) Physical Schlick exponent 5.0, soft grazing reflectance cap on residential
        // single-sash glass, and restrained `wg_dirt` reflection-hole carving so bay windows keep
        // natural weathered reflections without harsh binary sky-vs-foliage contrast at grazing angles.
        let wg_r1 = 0.04 + 0.96 * pow(1.0 - max(dot(n, v), 1e-3), 5.0);
        let wg_sg = min((2.0 * wg_r1) / (1.0 + wg_r1), 0.72) * mix(0.86, 1.0, spec_occ);
        lk_rt_fss = mix(lk_rt_fss, min(lk_rt_fss, vec3<f32>(wg_sg)), wg_single) * (1.0 - (WG_FILM_REFL * 0.30) * wg_dirt);
        if (rw_pane_r > 0.0) {
            // (`--real-windows`) what this glass mirrors at this angle (rooms.wgsl `rw_glass_at`)
            lk_rt_fss = vec3<f32>(rw_pane_r * glass_trace_occ(spec_occ) * (1.0 - (WG_FILM_REFL * 0.30) * wg_dirt));
        }
// sf:end
    }
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF && !(SF_REF_LOOKDEV && look.lx[17].w > 0.05)) {
        var night_b = max(clamp(look.rooms_env.x, 0.0, 1.0), smoothstep(0.25, 0.75, skyu.night.z)) * (1.0 - smoothstep(-0.01, 0.08, look.sun.y));
// sf:AAA_BUILDINGS&INTERIOR_VOLUMES+
        night_b = night_b * (1.0 - iv.seal_sky);
// sf:AAA_BUILDINGS+
        if (night_b > 0.001) {
            if (SF_GLOBAL_GI) {
                // Under `--global-gi`, `surfaces_ao_gi.wgsl` already applies exposure-normalized
                // soft-shoulder radiance, bare-lamp spike damping, and 1/z bilateral filtering;
                // keep a generous C1 soft-shoulder above `0.45 * inv_exp` (asymptote `0.90 * inv_exp`)
                // so neon signs, storefronts, signals, and headlights bounce vividly at night without
                // speckling dark walls.
                let b_knee = 0.45 / max(lk_bounce_scale(), 0.25);
                let b_pk = max(max(ao4.r, ao4.g), ao4.b);
                if (b_pk > b_knee) {
                    let d = b_pk - b_knee;
                    let b_soft = b_knee + b_knee * (d / (d + b_knee));
                    bounce = mix(bounce, bounce * (b_soft / b_pk), night_b);
                }
            } else {
                // surfaces_ao.wgsl clamps per-sample radiance at raw AO_RADIANCE_CAP=4.0 unscaled by exposure;
                // cap by peak RGB channel (not luma, since pure-red brake/taillight bounce has luma = 0.21*R)
                // at dusk & night so stochastic bounce rays never stamp pink/red specks onto dark walls (`10`, `06b`).
                let red_spike = smoothstep(2.2, 3.8, ao4.r / max(ao4.g, 1e-4));
                let b_cap = select(0.032, mix(0.036, 0.022, red_spike), SF_PHOTOREAL) / max(lk_bounce_scale(), 0.5);
                let b_pk = max(max(ao4.r, ao4.g), ao4.b);
                if (b_pk > 1e-6) {
                    let b_soft = b_cap * (b_pk / (b_pk + b_cap));
                    bounce = mix(bounce, ao4.rgb * (b_soft / b_pk) * diffuse, night_b);
                }
            }
        }
    }
// sf:end
    // (`--people-city-light`) the agents are compiled without the city's block
    // above: the same night cap on the screen bounce for a person, or the light
    // gathered off a white sign or a lit front stands on them uncapped while the
    // wall beside takes a thirtieth of it.
    if (lk_person_night_cap > 0.001) {
        let p_cap = 0.032 / max(lk_bounce_scale(), 0.5);
        let p_pk = max(max(ao4.r, ao4.g), ao4.b);
        if (p_pk > 1e-6) {
            bounce = mix(bounce, ao4.rgb * (p_cap * (p_pk / (p_pk + p_cap)) / p_pk) * diffuse, lk_person_night_cap);
        }
    }
    // The screen bounce arrives as irradiance. Reserve the same outgoing
    // specular share as the sky irradiance before mixing in any glazing.
    if (conserve) { bounce *= saturate(diffuse_share); }
    if (EO_LIGHT_ENV_ACTIVE) {
        let le_fb = mix(1.0, EO_FLOOR_BOUNCE_GAIN, clamp(0.55 - 0.45 * n.y, 0.0, 1.0));
        bounce = bounce * (EO_LIGHT_BOUNCE_GAIN * le_fb);
    }
// sf:AAA_BUILDINGS+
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
            let g_fres = aaa_glass_f0 + (vec3<f32>(1.0) - aaa_glass_f0) * pow(1.0 - gnv, select(3.6, 5.0, TG_ON));
            let g_fss = max(aaa_glass_f0 * g_dfg.x + vec3<f32>(g_dfg.y), g_fres * 0.98);
            let gr_vec = reflect(-v, gn);
            let g_rt_cov = SF_GLASS_RT && frame.copy_step.z < 0.5 && (m.flags & F_BLEND) == 0u && lk_rt_near && gcov > 0.35 && abs(ng.y) < 0.72;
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
                let g_occ_sky = mix(1.0, amb_env_weight(gaw.x, gr_vec.y, select(0.10, 0.0, SF_SOURCE_LIGHTING), lk_closed_ground), amb_w);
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
            var day_b = smoothstep(-0.02, 0.08, look.sun.y);
// sf:AAA_BUILDINGS&GARAGE_LIGHTS+
            if (GL_CINEMATIC) {
                // (`--garage-cinematic`) attenuate outdoor street-sun bounce & sun rim on covered
                // garage columns, core walls, and lift lobbies by open-bay enclosure.
                day_b = day_b * gl_e;
            }
// sf:AAA_BUILDINGS&ENCLOSED_LIGHT+
            // This extra, unshadowed sunlit-street estimate and its rim
            // need an opening. Match the canyon model below its minimum
            // sky share. Leave measured ground return and lamps alone.
            let sky_share = amb_vis(av, vec3f(0., 1., 0.));
            day_b *= min(lk_outdoor_visibility, clamp(sky_share / OL_MIN_STREET_SKY, 0., 1.));
// sf:AAA_BUILDINGS&VISIBLE_BOUNCE&!ENCLOSED_LIGHT+
            day_b *= clamp(amb_vis(av, vec3f(0., 1., 0.)) / OL_MIN_STREET_SKY, 0., 1.);
// sf:AAA_BUILDINGS&VISIBLE_BOUNCE&!ENCLOSED_LIGHT&INTERIOR_VOLUMES+
            day_b *= 1.0 - iv.seal_sky;
// sf:AAA_BUILDINGS+
            if (day_b > 0.001) {
                let vert = clamp(1.0 - abs(ng.y), 0.0, 1.0);
                let nh = normalize(ng.xz + vec2<f32>(1e-5, 0.0));
                let sh = normalize(look.sun.xz + vec2<f32>(1e-5, 0.0));
                let opp_sun = clamp(dot(-nh, sh), 0.0, 1.0);
                let side_sun = 1.0 - abs(dot(nh, sh));
                let bay_face = smoothstep(-0.25, 0.75, nh.x * 0.85 - nh.y * 0.52) * smoothstep(-2800.0, 300.0, world.x);
                let elev_fade = mix(1.0, 0.42, smoothstep(14.0, 210.0, world.y));
                let f_dir = normalize(vec3<f32>(ng.x, 0.24, ng.z));
// sf:AAA_BUILDINGS&VISIBLE_BOUNCE+
                // The ordinary indirect term already integrates the sky at n.
                // Only visible directional contrast can add a brighter facing lobe.
                let face_open = clamp(amb_vis(av, f_dir) / (0.5 + 0.5 * f_dir.y), 0., 1.);
                let face_sky = max(lk_sh(f_dir) - env_e, vec3f(0.)) * (face_open * env_i / LK_PI);
// sf:AAA_BUILDINGS&!VISIBLE_BOUNCE+
                let face_sky = (lk_sh(f_dir) / LK_PI) * env_i;
// sf:AAA_BUILDINGS+
                let ghi = look.key.xyz * max(look.sun.y, 0.045) * lk_cloud_t(world, &cloud_t);
                let bounce_alb = mix(vec3<f32>(0.15, 0.13, 0.11), vec3<f32>(0.10, 0.16, 0.22), bay_face * 0.78);
                let open_boost = mix(0.45, 1.40, sf_open);
// sf:AAA_BUILDINGS&VISIBLE_BOUNCE+
                // The directional return in irr is already weighted by the
                // loaded volume. Only its uncovered fraction needs a fallback.
                let dir_bounce = ghi * bounce_alb * (0.30 + 0.70 * opp_sun) * elev_fade * open_boost * (1.0 - lk_ground_coverage);
// sf:AAA_BUILDINGS&!VISIBLE_BOUNCE+
                let dir_bounce = ghi * bounce_alb * (0.30 + 0.70 * opp_sun) * elev_fade * open_boost;
// sf:AAA_BUILDINGS+
                let sky_aniso = face_sky * (0.18 + 0.18 * side_sun) * mix(0.45, 1.25, sf_sky_vis);
                let ph_far_b = select(1.0, smoothstep(85.0, 230.0, sf_dist), SF_PHOTOREAL);
                indirect_d = indirect_d + (dir_bounce + sky_aniso) * (diffuse / LK_PI) * ao_d * (wall_w * vert * day_b * ph_far_b);
                // Crisp vertical grazing Fresnel bevel/rim separation & warm backlit atmospheric edge bleed.
// sf:AAA_BUILDINGS&!OPTICS_PBR+
                if (!SF_GAME_CINEMATIC && !SF_PHOTOREAL) {
                    let rim_nv = max(dot(ng, v), 0.0);
                    let rim_f = pow(1.0 - rim_nv, 2.75) * vert * day_b;
                    let back_l = smoothstep(-0.15, 0.76, dot(v, -look.sun.xyz));
// sf:AAA_BUILDINGS&VISIBLE_BOUNCE&!OPTICS_PBR+
                    // Use the shadowed surface key, including contact and clouds.
                    let sun_rim = key * (0.19 * clamp(skyu.beam.x, 0.0, 1.0));
// sf:AAA_BUILDINGS&!VISIBLE_BOUNCE&!OPTICS_PBR+
                    let sun_rim = look.key.xyz * (0.19 * clamp(skyu.beam.x, 0.0, 1.0));
// sf:AAA_BUILDINGS&!OPTICS_PBR+
                    let rim_col = mix(face_sky * 0.56, sun_rim + face_sky * 0.72, back_l);
                    indirect_s = indirect_s + rim_col * (rim_f * mix(0.26, 0.68, back_l) * spec_occ * mix(0.62, 1.32, sf_sky_vis));
                }
// sf:AAA_BUILDINGS+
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
                w_rad = w_rad * amb_env_weight(waw.x, wr.y, 0.14, lk_closed_ground) + amb_occluder_light() * (w_env_i * waw.y * 0.55 / LK_PI);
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
// sf:PHOTOREAL_CITY+
    var ph_lobby_emit = vec3<f32>(0.0);
// sf:end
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
        let lf0 = select(vec3<f32>(0.18, 0.20, 0.21), vec3<f32>(0.135, 0.148, 0.158), SF_PHOTOREAL);
        let lfres = lf0 + (vec3<f32>(1.0) - lf0) * pow(1.0 - lnv, 3.6);
        lk_rt_rough = min(rough, 0.035);
        lk_rt_fss = lfres * glass_trace_occ(spec_occ);
        lk_rt_n = ln_g;
        lk_rt_is_glass = true;
// sf:PHOTOREAL_CITY+
        // Subtle warm architectural interior lobby glow & recessed ceiling downlights behind
        // ground-floor landmark colonnade glazing at golden hour & evening (card3 Pin 8),
        // transmitted through `(1 - lk_rt_fss)` so crisp RT reflections on Pins 3 & 4 stay intact.
        let lob_gnd = select(objects[object].min.y, amb_plane(world.xz).z, amb_on());
        let lob_y = world.y - lob_gnd;
        let warm_hr = smoothstep(0.38, 0.04, look.sun.y);
        if (lob_y > 0.1 && lob_y < 8.5 && warm_hr > 0.01) {
            let lob_trans = max(vec3<f32>(1.0) - lk_rt_fss, vec3<f32>(0.0));
            let lob_ref = max(lk_luma(look.hemi_sky.xyz + look.ambient.xyz), 0.04 / max(look.key.w, 0.25));
            let u_dl = fract(dot(world.xz, tw_l) / 3.2) - 0.5;
            let dy_dl = lob_y - 4.75;
            let downlight = exp(-(u_dl * u_dl * 14.0 + dy_dl * dy_dl * 3.2));
            let depth_v = 0.36 + 0.64 * smoothstep(0.8, 4.6, lob_y);
            let lob_col = vec3<f32>(1.0, 0.68, 0.32) * (0.14 * depth_v) + vec3<f32>(1.0, 0.84, 0.54) * (0.58 * downlight);
            ph_lobby_emit = lob_col * lob_trans * (lob_ref * warm_hr * (1.0 - smoothstep(6.2, 8.5, lob_y)));
        }
// sf:end
    } else if (SF_GLASS_RT && !lk_rt_is_glass && !aaa_bldg_on && lm_glaze > 0.35 && rough <= 0.14 && abs(ng.y) < 0.72) {
        lk_rt_n = n;
        lk_rt_fss = fss * glass_trace_occ(spec_occ);
        lk_rt_is_glass = true;
    }
// sf:INTERIOR_VOLUMES&!PHYSICAL_MATERIALS+
    if (lk_iv_skip_rt && !lk_rt_is_glass) {
        // Gate vertical/sloped brushed or rough opaque surfaces inside sky-sealed interiors (e.g.
        // brushed stainless elevator doors, portals & station walls) past `RtReflectConfig::max_rough`
        // so `rt_reflect.wgsl` skips them and `rt_composite.wgsl` preserves smooth parallax cubemap IBL.
        lk_rt_rough = 1.0;
    }
// sf:end
    if (look.ao_params.z > 0.5 && look.ao_params.z < 9.5) {
        // EO_AO_DEBUG=1: visibility; =2: the bounce irradiance fraction.
        if (look.ao_params.z > 1.5) {
            return vec4<f32>(ao4.rgb, 1.0);
        }
        return vec4<f32>(vec3<f32>(ao4.a), 1.0);
    }

    // Mask both the resolved probes/SSR and the weight handed to the RT
    // composite. Leave diffuse light, room emission and transmission intact.
    if (!op_reflect) {
        direct_s = vec3f(0.);
        indirect_s = vec3f(0.);
        lk_rt_fss = vec3f(0.);
        lk_rt_is_glass = false;
    }
    if (EO_LIGHT_ENV_ACTIVE && !glass) {
        let le_spec = EO_SURFACE_SPEC_GAIN * select(1.0, EO_FLOOR_SPEC_GAIN, ng.y > 0.65);
        direct_s = direct_s * le_spec;
        indirect_s = indirect_s * le_spec;
        lk_rt_fss = lk_rt_fss * le_spec;
    }
// sf:OPTICS_PBR-
    let rm_emit_out = select(rm_emit, rm_emit * max(vec3<f32>(1.0) - lk_rt_fss, vec3<f32>(0.0)), SF_GLASS_RT && glass && (m.flags & F_BLEND) == 0u && !kitchen && rough <= 0.20);
// sf:OPTICS_PBR+
    var rm_emit_out = select(rm_emit, rm_emit * max(vec3<f32>(1.0) - lk_rt_fss, vec3<f32>(0.0)), SF_GLASS_RT && glass && (m.flags & F_BLEND) == 0u && !kitchen && rough <= 0.20);
    // (`--optics-pbr`) Daytime architectural glass depth & anti-blotch calibration: real SF
    // storefront plate glass and residential bay windows read as crisp dark-backed mirrors over
    // low-contrast recessed daytime interiors, eliminating milky sunlit `wg_dirt` cow-spot glare
    // while keeping dusk and night lit interiors at 100% strength.
    if (SF_GLASS_RT && glass && (m.flags & F_BLEND) == 0u && !kitchen && rough <= 0.20 && lk_rt_is_glass) {
        let op_day_g = smoothstep(0.03, 0.18, look.sun.y) * (1.0 - clamp(look.rooms_env.x, 0.0, 1.0));
        if (op_day_g > 0.001) {
            var op_int_k = mix(1.0, 0.62, op_day_g);
// sf:OPTICS_PBR&WINDOW_GLASS+
            op_int_k = op_int_k * mix(1.0, 0.34, wg_dirt * op_day_g);
            if (RM_REAL_WIN || op_uses_profile(op_row)) {
                op_int_k = 1.0; // (`--real-windows`) the room is in the sun's own units already
            }
// sf:OPTICS_PBR+
            rm_emit_out = rm_emit_out * op_int_k;
        }
    }
// sf:end
    let le_emit = select(1.0, EO_LIGHT_EMISSIVE_GAIN, EO_LIGHT_ENV_ACTIVE);
// sf:SUPERMARKET-
    var lit = direct_d + direct_s + indirect_d + indirect_s + bounce + (m.emissive.rgb + rm_emit_out) * le_emit; // + the room
// sf:SUPERMARKET+
    // (`--gas-station`) Photocell-dim neutral/warm white exterior channel letters (`CAR WASH`,
    // `FOGLINE MARKET`) and canopy luminaire lenses in daylight/overcast while keeping high-chroma
    // red/green LED prices, traffic signals, and full night glow intact.
    var gs_emit_k = 1.0;
    if ((m.flags & 524288u) == 0u && any(m.emissive.rgb > vec3<f32>(0.05))) {
        let em_max = max(m.emissive.r, max(m.emissive.g, m.emissive.b));
        let em_min = min(m.emissive.r, min(m.emissive.g, m.emissive.b));
        let em_sat = (em_max - em_min) / max(em_max, 1e-4);
        let em_day = 1.0 - smoothstep(0.15, 0.85, max(skyu.night.x, skyu.night.z));
        let white_ext = 1.0 - smoothstep(0.24, 0.46, em_sat);
        gs_emit_k = mix(1.0, 0.16, em_day * white_ext);
    }
    var lit = direct_d + direct_s + indirect_d + indirect_s + bounce + (m.emissive.rgb * gs_emit_k + rm_emit_out) * le_emit; // + the room
// sf:end
// sf:PHOTOREAL_CITY+
    lit = lit + ph_lobby_emit;
// sf:end
    if (SF_NIGHT_PHOTOMETRY && look.fog.z > 0.0) {
        lit = lit + m.emissive.rgb * ((look.fog.z - 1.0) * le_emit); // (`--night-photometry`: the lenses' gain, applied after the sum so the default frame stays bit-identical)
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
        var wet_floor = ng.y > 0.7 && sky_streak_w > 0.01;
// sf:AAA_BUILDINGS&GARAGE_LIGHTS+
        wet_floor = wet_floor || (!SF_PHOTOREAL && GL_CINEMATIC && gl_e < 0.99 && ng.y > 0.7 && rough < 0.48);
// sf:AAA_BUILDINGS+
        let ndev_k = select(select(0.36, 0.14, wet_floor), select(0.10, 0.06, wet_floor), SF_PHOTOREAL || SF_OPTICS_PBR);
        rough_loc = sqrt(min(rough * rough + ndev_k * n_dev + select(0.0, 0.035, !SF_PHOTOREAL && !SF_OPTICS_PBR && !glass && !wet_floor && rough < 0.42), 1.0));
// sf:AAA_BUILDINGS&HOUSE_CYCLES_PBR&INTERIOR_VOLUMES+
        if (LK_HOUSE_CYCLES_PBR && iv.weight > 0.05 && (m.flags & 524288u) != 0u) {
            // (`--house-cycles-pbr`) Preserve razor-crisp UV0 roughness on indoor porcelain,
            // glazed tile, marble, chrome, brass, and mirrors without outdoor anti-firefly smearing.
            rough_loc = sqrt(min(rough * rough + 0.10 * n_dev, 1.0));
        }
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
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES+
    if (LK_HOUSE_CYCLES_PBR) {
        hc_coat = 0.0;
        hc_coat_rough = 0.08;
        hc_coat_lights = vec3<f32>(0.0);
        let hc_iv_e = iv.weight;
        var hc_not_sm = true;
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES&INTERIOR_PBR+
        hc_not_sm = sm_coat <= 0.001;
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES+
        if (hc_not_sm && hc_iv_e > 0.05 && (m.flags & 524288u) != 0u && !glass && s.metal < 0.45 && rough < 0.34) {
            // (`--house-cycles-pbr`) Dielectric clearcoat glaze (F0 = 0.04, roughness 0.06..0.09)
            // matching Cycles Principled BSDF Clearcoat on porcelain, glazed bath tile, marble,
            // and lacquered hardwood inside active interior volumes.
            let hc_smooth = smoothstep(0.34, 0.06, rough);
            hc_coat = hc_smooth * (1.0 - s.metal) * hc_iv_e;
            hc_coat_rough = mix(0.09, 0.06, hc_smooth);
        }
    }
// sf:end
// sf:SUPERMARKET+
    sky_loc_ng = ng;
// sf:end
    // Declared outside every switch block: `--restir-di` reads it (the pool terms below) even
    // when `--pt-restir-di` is compiled out, where it stays 1 (raster keeps all its light).
    var di_raster_keep = 1.0;
// sf:PT_RESTIR_DI+
    // (`--pt-restir-di` / `--realtime-pt`) On opaque city G-buffer passes (`rtg_di_active`),
    // skip clustered per-light raster evaluation inside ReSTIR DI's 140 m reach and cross-fade
    // smoothly over 140..200 m. Eliminates `GSlot::L` (saving 8 B/px MRT bandwidth) and saves
    // fragment light-loop cost while keeping props, glass, agents, probes, and covered decks
    // 100% raster-lit.
    if (rtg_di_active && frame.copy_step.z < 0.5 && look.ao_params.z < 9.5) {
        var di_skip_enc = glass && (m.flags & F_THIN_GLASS) != 0u;
// sf:PT_RESTIR_DI&GARAGE_LIGHTS+
        di_skip_enc = di_skip_enc || (GL_ENCLOSURE && gl_e < 0.99);
// sf:PT_RESTIR_DI&SUPERMARKET+
        di_skip_enc = di_skip_enc || gs_wet_tun;
// sf:PT_RESTIR_DI+
        if (!di_skip_enc) {
            let di_vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
            di_raster_keep = smoothstep(140.0, 200.0, di_vd);
        }
    }
    sky_restir_direct_scale = di_raster_keep;
// sf:end
// sf:RESTIR_DI+
    // Only the opaque MRT entry supplies a traced diffuse result. Hand
    // each eligible lamp over inside the loop, keeping the real pigment
    // for raster-only lamps, material classification and highlights.
    var rdi_skip = !sky_rdi_opaque || lk_rt_is_glass || (glass && (m.flags & F_THIN_GLASS) != 0u)
        || frame.copy_step.z >= 0.5 || look.ao_params.z >= 9.5;
// sf:RESTIR_DI&GARAGE_LIGHTS+
    rdi_skip = rdi_skip || (GL_ENCLOSURE && gl_e < 0.99);
// sf:RESTIR_DI&SUPERMARKET+
    rdi_skip = rdi_skip || gs_wet_tun;
// sf:RESTIR_DI+
    sky_rdi_diffuse = !rdi_skip;
// sf:end
    // CAR_DI_COVERAGE
    // cl:proof cl_inside = cl_index != 0u; cl_base = vec3f(0.); cl_interior = vec3f(0.); cl_terms = 0u; cl_scale = 1.;
// sf:INTERIOR_VOLUMES+
    var loc_diff = diffuse;
    if (glass && ((m.flags & F_THIN_GLASS) != 0u || iv_clear_glass)) {
        // Clear architectural interior glass reflects specular glints only (zero opaque Lambertian
        // diffuse wash divided by `alpha` on booth, elevator shaft/cab/door, and balustrade panes).
        loc_diff = vec3<f32>(0.0);
    }
    iv_tube_on = iv.weight > 0.05 && ((iv_flags_of(iv, world.y) & IV_TUBE_SPEC) != 0u || ((SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && ng.y > 0.70));
    iv_tube_inv_basis = iv_inv_basis_of(iv, world.y);
    var local_lit = sky_local_lights_ao(world, n, v, loc_diff, f0, rough_loc, ao);
    iv_tube_on = false;
// sf:!INTERIOR_VOLUMES+
    var local_lit = sky_local_lights_ao(world, n, v, diffuse, f0, rough_loc, ao); // street lamps, headlamps (`ao` and their shadows only with the light shadows on)
// sf:end
// sf:RESTIR_DI+
    sky_rdi_diffuse = false;
// sf:PT_RESTIR_DI+
    sky_restir_direct_scale = 1.0;
// sf:end
    // cl:proof cl_inside = false;
// sf:SUPERMARKET+
    sky_loc_ng = vec3<f32>(0.0);
    if (!SF_AAA_BRDF) {
        let gs_loc_cap = 6.0 / max(look.key.w, 0.15);
        let gs_loc_l = lk_luma(local_lit);
        if (gs_loc_l > gs_loc_cap) {
            local_lit = local_lit * (gs_loc_cap * (1.0 + 0.30 * log(gs_loc_l / gs_loc_cap)) / max(gs_loc_l, 1e-5));
        }
    }
// sf:end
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
// sf:SOURCE_LIGHTING&!RESTIR_DI+
    local_lit += sky_street_pool.rgb * s.albedo;
// sf:SOURCE_LIGHTING&RESTIR_DI+
    local_lit += sky_street_pool.rgb * (s.albedo * di_raster_keep);
// sf:POOL_RETURN+
    // (`--pool-return`) the street's return of its lamps' pools (`lk_pool_return`), with the
    // lamps' own light: under the surface's occlusion, and none in a sealed volume.
    var pool_back = lk_pool_return(world, n) * ao_d;
// sf:POOL_RETURN&INTERIOR_VOLUMES+
    pool_back *= 1.0 - iv.seal_sky;
// sf:POOL_RETURN&!RESTIR_DI+
    local_lit += pool_back * (diffuse * diffuse_share / LK_PI);
// sf:POOL_RETURN&RESTIR_DI+
    local_lit += pool_back * (diffuse * diffuse_share / LK_PI * di_raster_keep);
// sf:end
// sf:INTERIOR_VOLUMES+
    // (`--true-sources`) the sky's glow and the street's map reach a room only through its openings
    local_lit += lk_far_lamp_surface(world, n) * s.albedo * select(1.0, 1.0 - iv.seal_sky, TRUE_SOURCES);
// sf:INTERIOR_VOLUMES-
    local_lit += lk_far_lamp_surface(world, n) * s.albedo;
// sf:end
// sf:INTERIOR_VOLUMES+
    local_lit += lk_lamp_front(world, n) * s.albedo * (1.0 - iv.seal_sky);
// sf:INTERIOR_VOLUMES-
    local_lit += lk_lamp_front(world, n) * s.albedo;
// sf:end
    if (wet_receiver) {
        // Bound reflected lamp radiance in exposure space. A single scale
        // preserves coloured signals and keeps the toe and diffuse shadows intact.
        let peak = max(local_lit.r, max(local_lit.g, local_lit.b)) * max(look.key.w, 0.1);
        let knee = 0.075;
        let excess = max(peak - knee, 0.0);
        let shoulder = knee + excess / (1.0 + excess / 0.18);
        local_lit *= mix(1.0, shoulder / max(peak, knee), smoothstep(0.0, 0.24, max(sky_streak_w, sky_w2_water)));
    }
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
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES+
    if (LK_HOUSE_CYCLES_PBR && hc_coat > 0.001) {
        // (`--house-cycles-pbr`) Dielectric clearcoat glaze over indoor UV0 porcelain, glazed tile,
        // marble, and lacquered wood: indoor probe/room env + sun + local lights with Fresnel attenuation.
        let cc_r = hc_coat_rough;
        let nvc = max(dot(ng, v), 1e-4);
        let fcc = 0.04 + 0.96 * pow(1.0 - nvc, 5.0);
        let dfg_c = lk_dfg(nvc, cc_r);
        let rc = reflect(-v, ng);
        let hc_fb = select(
            iv_env_fallback(rc, iv_ambient_floor_of(iv, world.y).rgb, iv_reflection_base),
            iv_env_fallback_crisp(rc, iv_ambient_floor_of(iv, world.y).rgb, iv_reflection_base),
            SF_RADIANCE_CACHE || SF_HYBRID_REFLECT
        );
        var hc_env_rad = hc_fb;
        if (frame.copy_step.z < 0.5 && (iv_flags_of(iv, world.y) & IV_PARALLAX_PROBE) != 0u) {
            let pg_hc = pg_sample_interior(world, rc, cc_r, iv_probe_min_of(iv, world.y).xyz, iv_probe_max_of(iv, world.y).xyz, iv_probe_min_of(iv, world.y).w);
            hc_env_rad = mix(hc_fb, pg_hc.rgb, pg_hc.w);
        }
        if (ssr.a > 0.0) {
            hc_env_rad = mix(hc_env_rad, ssr.rgb, ssr.a * 0.65);
        }
        let hc_env_c = hc_env_rad * (0.04 * dfg_c.x + dfg_c.y) * spec_occ;
        var cc_sun = vec3<f32>(0.0);
        if (nl > 0.0) {
            cc_sun = key * lk_ggx(ng, v, l, vec3<f32>(0.04), cc_r) / max(nl, 1e-4) * max(dot(ng, l), 0.0);
        }
        let hc_w = hc_coat * select(0.58, 0.78, ng.y > 0.85);
        lit = lit * (1.0 - hc_w * fcc * 0.65) + hc_w * (hc_env_c + cc_sun + hc_coat_lights);
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES&RT_SHADOWS+
        var cc_sun_u = vec3<f32>(0.0);
        if (nl > 0.0) {
            cc_sun_u = lk_key_unsh * lk_ggx(ng, v, l, vec3<f32>(0.04), cc_r) / max(nl, 1e-4) * max(dot(ng, l), 0.0);
        }
        lk_sun_u = lk_sun_u * (1.0 - hc_w * fcc * 0.65) + hc_w * cc_sun_u;
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES+
        hc_coat = 0.0;
        hc_coat_lights = vec3<f32>(0.0);
    }
    if (LK_HOUSE_CYCLES_PBR && iv.weight > 0.05 && (m.flags & 524288u) != 0u && !glass && s.metal < 0.05 && rough >= 0.72) {
        // (`--house-cycles-pbr`) Charlie / velvet microfiber grazing sheen on matte upholstered
        // fabrics, boucle, drapes, rugs, and bedding: subtly albedo-tinted and strictly modulated
        // by actual indoor irradiance + AO (never glows in pitch black).
        let sh_r = smoothstep(0.70, 0.85, rough);
        let sh_graze = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.5);
        let sh_alb_l = max(lk_luma(s.albedo), 1e-4);
        let sh_tint = mix(vec3<f32>(1.0), clamp(s.albedo / sh_alb_l, vec3<f32>(0.40), vec3<f32>(1.50)), 0.50) * mix(0.35, 1.0, smoothstep(0.02, 0.35, sh_alb_l));
        let sh_irr = max(direct_d + indirect_d + bounce + local_lit, vec3<f32>(0.0)) / max(diffuse, vec3<f32>(0.15));
        lit = lit + sh_irr * sh_tint * (sh_r * sh_graze * iv.weight * ao * 0.24);
    }
// sf:end
// sf:WEATHER_FX_FLOOR+
    if (sky_weather_fx_on(skyu.cirrus) && sky_rain_spark > 0.001) {
        // (`--weather-fx`) subtle raindrop specular glints on standing puddles,
        // kept understated so impacts read as delicate water droplets rather than painted dots.
        let sp_light = (irr / LK_PI) * 0.42 + look.hemi_sky.xyz * 0.08 + key * 0.35 + local_lit * 0.85;
        // (`--lit-rain`) a splash crown by a lamp reads in a night photograph
        // (walls show no glint under it: a drop on a wall is not seen from metres away)
        let splash = select(1.0, 4.0 * smoothstep(0.85, 0.95, ng.y), SF_LIT_RAIN);
        lit = lit + sp_light * min(sky_rain_spark, 0.45) * splash;
// sf:WEATHER_FX_FLOOR&RT_SHADOWS+
        lk_sun_u = lk_sun_u + lk_key_unsh * (0.35 * min(sky_rain_spark, 0.45));
// sf:WEATHER_FX_FLOOR+
    }
    sky_rain_spark = 0.0;
// sf:end
    // (lab `wet_debug`) wet ground by class: red asphalt, green sidewalk, blue
    // wet film, yellow other; the bands step with each triangle's own tilt
    if (SF_STANDING_WATER && skyu.more2.x < 0.0 && skyu.more2.x > -1.5 && ng.y > 0.9) {
        var tag = vec3<f32>(1.0, 0.9, 0.0);
        if (s.env == ENV_ASPHALT) { tag = vec3<f32>(1.0, 0.0, 0.0); }
        if (s.env == ENV_SIDEWALK) { tag = vec3<f32>(0.0, 1.0, 0.0); }
        if (s.env == ENV_WET_FILM) { tag = vec3<f32>(0.0, 0.2, 1.0); }
        lit = tag * (0.25 + 0.75 * fract((ng.x + 2.0 * ng.z) * 40.0)) * (0.4 / max(look.key.w, 0.05));
    }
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
// sf:PBR_MATERIALS+
    if (pbr_authored && !glass) {
        // Thin translucent layers share the diffuse energy with a backlit
        // lobe. Thick, spatial diffusion remains the domain of the skin pass.
        if (PBR_DIFFUSE_TRANSMISSION && pbr_volume.thin_absorption > 0.) {
            let w = pbr_volume.thin_absorption;
            let colour = vec3f(pbr_finish.rough_flatten, pbr_finish.thin_absorption, pbr_volume.rough_flatten);
            var back = vec3f(0.);
            if (ngl < 0. && dot(n,l) < 0.) {
                let visibility = lk_shadow(world, -ng) * sky_cloud_transmittance(world) * lm_key_vis * (1. - lm_unlit);
                back = lk_sun_col * (-dot(n,l)) * visibility * s.ao;
// sf:PBR_MATERIALS&INTERIOR_VOLUMES+
                back *= 1. - iv_eff_seal_sun;
// sf:PBR_MATERIALS+
            }
            lit = max(lit - w * direct_d, vec3f(0.)) + w * back * colour * diffuse / LK_PI;
        }
        let fibres = pbr_finish.params;
        if (PBR_SHEEN && any(fibres.rgb > vec3f(0.))) {
            let gain = max(fibres.r, max(fibres.g, fibres.b)) * pow(1.-saturate(nv),5.);
            lit = lit * (1. - gain) + fibres.rgb * (key * pbr_sheen(n,v,l,fibres.w) + irr * (gain / LK_PI));
        }
    }
// sf:end
    var alpha = s.alpha;
    var lk_cc_ind = vec3<f32>(0.0);
    var lk_cc_w = vec3<f32>(0.0);
    var lk_cc_r = 1.0;
// sf:PHYSICAL_MATERIALS+
    var finish_coat_fresnel = 0.;
    var finish_trace_coat = false;
// sf:end
    if (glass && m.emissive.w > 0.0 && op_reflect) {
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
        var rad_c: vec3f;
        if (fa_probe_on()) {
            rad_c = fa_glazing(rc, world, ccr); // facade
        } else {
            let sharp_c = 1.0 - lk_smooth(0.15, 0.5, ccr);
            rad_c = lk_surface_sky(rc, lk_sh(rc) / LK_PI, sharp_c);
            if (pg && pgs.cover > 0.0) {
                rad_c = mix(rad_c, pg_reflect(pgs, rc, world, ccr, true), pgs.cover);
            }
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
            var coat_gain = 1.;
            var coat_share = select(0., 1., has_p_c);
// sf:UNIFIED_REFLECT&ENCLOSED_LIGHT+
            coat_gain = amb_before_probe(av, rc, 0.14, lk_closed_ground);
            if (has_p_c && !fa_probe_on()) { coat_share = pgs.cover; }
// sf:UNIFIED_REFLECT+
            rad_c = lk_unified_env(rc, ccr, world, ng, probe_c, coat_share, true, coat_gain);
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
// sf:INTERIOR_VOLUMES+
        if (iv.seal_sky > 0.0 || (iv.weight > 0.05 && (iv_flags_of(iv, world.y) & IV_PARALLAX_PROBE) != 0u)) {
            let iv_fb_c = iv_env_fallback(rc, iv_ambient_floor_of(iv, world.y).rgb, iv_reflection_base);
            var iv_c_rad = iv_fb_c;
            if (frame.copy_step.z < 0.5 && (iv_flags_of(iv, world.y) & IV_PARALLAX_PROBE) != 0u) {
                let pg_c = pg_sample_interior(world, rc, ccr, iv_probe_min_of(iv, world.y).xyz, iv_probe_max_of(iv, world.y).xyz, iv_probe_min_of(iv, world.y).w);
                iv_c_rad = mix(iv_fb_c, pg_c.rgb, pg_c.w);
            }
            rad_c = mix(rad_c, iv_c_rad / max(env_i, 1e-3), clamp(max(iv.seal_sky, iv.weight * 0.85), 0.0, 1.0));
        }
// sf:end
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
// sf:PBR_MAPS-
        let coat_n = select(ng, n, lk_no_contact_shadow && !lk_coupe_lacquer);
// sf:PBR_MAPS+
        let coat_n = pbr_coat_n;
// sf:end
        let ccr = sky_coat_rough;
        let nvc = max(dot(coat_n, v), 1e-4);
        let fcc = 0.04 + 0.96 * pow(1.0 - nvc, 5.0);
        let rc = reflect(-v, coat_n);
        var coat_sky = vec3f(0.);
        if (lk_coupe_finish && sky_coat_env > 0.) {
            // Approximate the vertical spread of a reflected GGX lobe with two
            // hemisphere samples. Their directions and weights vary continuously.
            let width = clamp(2. * ccr * ccr, 0.045, 0.24);
            let span = sqrt(rc.y * rc.y + width * width);
            let up = normalize(vec3f(rc.x, 0.5 * (rc.y + span), rc.z));
            let down = normalize(vec3f(rc.x, 0.5 * (rc.y - span), rc.z));
            coat_sky = mix(lk_ground_field(down), lk_sky_upper(up), 0.5 + 0.5 * rc.y / span);
        } else {
            coat_sky = lk_sky_sample_flat(rc);
        }
        var rad_c = mix(lk_sh(rc) / LK_PI, coat_sky, 1.0 - lk_smooth(0.15, 0.5, ccr));
        var coat_closed = lk_closed_ground;
        if (pg && pgs.cover > 0.0) {
// sf:ENCLOSED_LIGHT+
            rad_c *= amb_before_probe(av, rc, 0., coat_closed);
            coat_closed = 0.;
// sf:end
            rad_c = mix(rad_c, pg_reflect(pgs, rc, world, ccr, false), pgs.cover);
        }
        var rad_ce = rad_c * env_s;
        if (SF_CAR_MATERIALS && amb && sky_coat_env > 0.0) {
            // (`--car-materials`) the lacquer's environment as the base's: by the
            // sky the ambient volume sees along it (a car under a deck reflects the deck)
            let awc = amb_reflection(av, rc);
            rad_ce = rad_ce * amb_env_weight(awc.x, rc.y, 0., coat_closed) + amb_occluder_light() * (env_s * awc.y / LK_PI);
        }
// sf:GARAGE_LIGHTS+
        rad_ce = rad_ce * gl_e; // (`--garage-enclosure`) attenuate outdoor sky clearcoat inside covered decks
// sf:end
        var gl_car_in = false;
// sf:GARAGE_LIGHTS+
        if (SF_REF_LOOKDEV && (GL_ENCLOSURE || GL_ENCLOSURE_EYE) && gl_e < 0.99) {
            // (`--ref-lookdev`) Authentic deep dark covered-garage clearcoat environment anchored to
            // true room lighting units so dark cars sink into rich shadows while overhead LEDs &
            // real screen-space reflections pop sharply on mirror-smooth automotive lacquer.
            gl_car_in = true;
            let gl_day_c = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
            let open_c = (look.lx[17].xyz * 0.40 + look.lx[22].xyz * 0.60) / LK_PI;
            let led_nc = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
            let led_uc = GL_DAY_UNITS * pow(max(skyu.bloom_w2.z / GL_DAY_UNITS, 1.0), led_nc);
            let led_rc = GL_RGB * (GL_LENS_NIT * led_uc);
            let ao_pk_c = max(max(ao4.r, ao4.g), ao4.b);
            let ao_cap_c = max(gl_indoor_ref * mix(0.65, 0.16, gl_day_c), 0.003);
            let ao_in_c = select(vec3<f32>(0.0), ao4.rgb * (ao_cap_c / (ao_pk_c + ao_cap_c)), ao_pk_c > 1e-6);
            let car_floor = open_c * (gl_e * 0.025 * gl_day_c) + led_rc * 0.000045 + ao_in_c * 0.18;
            let car_core = open_c * (gl_e * 0.010 * gl_day_c) + led_rc * 0.000018;
            let car_ceil_strip = led_rc * (mix(0.0055, 0.016, gl_day_c) * exp(-pow((rc.y - 0.44) / 0.09, 2.0)));
            let car_bay_band = open_c * (gl_e * 0.14 * gl_day_c * exp(-pow((rc.y - 0.04) / 0.10, 2.0)));
            let car_int = mix(car_floor, car_core, smoothstep(-0.22, 0.08, rc.y)) + car_ceil_strip + car_bay_band;
            rad_ce = mix(rad_ce, car_int, 0.985);
        }
// sf:end
        if (SF_REF_LOOKDEV && !gl_car_in) {
            // (`--ref-lookdev`) Global outdoor urban-canyon horizon split & road multi-bounce on
            // vehicle clearcoat: crisp sky above horizon, dark shaded street-canyon wall band near
            // rc.y ~ 0, and sunlit asphalt road reflection + screen-space bounce below horizon.
            let sky_band = smoothstep(-0.01, 0.07, rc.y);
            let canyon_dip = 1.0 - 0.74 * exp(-pow((rc.y - 0.01) / 0.07, 2.0));
            let night_c = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
            let sun_road_c = look.key.xyz * (max(look.sun.y, 0.0) * 0.055 / LK_PI);
            let gnd_c = (look.hemi_ground.xyz * (0.28 / LK_PI) + sun_road_c + ao4.rgb * 0.55) * mix(1.0, 0.22, night_c);
            rad_ce = mix(gnd_c, rad_ce * (1.68 * canyon_dip), sky_band);
        }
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
        let coat_occ = select(ao, mix(mix(0.32, 1.0, spec_occ), 1.0, ssr.a), SF_REF_LOOKDEV);
        lit = lit * (1.0 - sky_coat * fcc) + sky_coat * (rad_c * (0.04 * dfg_c.x + dfg_c.y) * coat_occ + cc_dir + coat_l);
// sf:PHYSICAL_MATERIALS+
        // One ray samples one lobe. Leave the rough base in the original
        // lighting when a smoother clearcoat receives the directional trace.
        finish_coat_fresnel = fcc;
        finish_trace_coat = !glass && ccr < lk_rt_rough && dot(coat_n, v) > 0.;
        if (finish_trace_coat) {
            lk_cc_w = vec3f(sky_coat * (0.04 * dfg_c.x + dfg_c.y) * coat_occ);
            lk_cc_ind = rad_c * lk_cc_w;
            lk_cc_r = ccr;
            lk_rt_n = coat_n;
        }
// sf:end
// sf:RT_SHADOWS+
        var car_cc_u = vec3<f32>(0.0);
        if (nl > 0.0) {
            car_cc_u = lk_key_unsh * lk_ggx(ng, v, l, vec3<f32>(0.04), ccr) / max(nl, 1e-4) * max(dot(ng, l), 0.0);
        }
        lk_sun_u = lk_sun_u * (1.0 - sky_coat * fcc) + sky_coat * car_cc_u;
// sf:end
    }
    if (glass) {
        let fv = select(0., glass_schlick(0.04, nv, 5.0), op_reflect);
        alpha = mix(alpha, 1.0, fv);
        var handled_lam_glass = false;
// sf:OPTICS_PBR+
        if (op_reflect && lk_laminated_glass && (m.flags & F_BLEND) != 0u && !kitchen && (m.flags & F_THIN_GLASS) == 0u) {
            // Physically based dark-tinted laminated architectural float glass (Fillmore Bridge):
            // two-interface dielectric Fresnel reflection + restrained Beer-Lambert daylight tint
            // + subtle frosted ceramic-frit translucency, with ZERO artificial blue night glow
            // and soft-capped nearby practical light response (no milky white blowout at night).
            let f1 = clamp(lk_luma(fss), fv, 1.0);
            let fv_lam = clamp((2.0 * f1) / (1.0 + f1), f1, 1.0);
            let frost_s = smoothstep(0.06, 0.22, rough);
            let path_k = clamp(1.0 / max(nv, 0.32), 1.0, 2.4);
            let base_a = clamp(s.alpha, 0.26, 0.64);
            let body_a = clamp(1.0 - exp(-(-log(max(1.0 - base_a, 0.08))) * (0.84 + 0.16 * path_k)), 0.28, 0.72);
            alpha = clamp(mix(body_a, 1.0, fv_lam), 0.28, 1.0);
            // Physical glass body: daylight sky/sun transmission scaled by actual muted `s.albedo`
            // (naturally goes dark at night since `look.key` and `look.hemi_sky` drop to night levels).
            let back_sun = pow(max(dot(-l, v), 0.0), 2.8) * 0.34 + abs(dot(n, l)) * 0.30;
            let sun_body = look.key.xyz * (max(look.sun.y, 0.0) * back_sun * mix(0.48, 1.0, lk_key_vis) * (0.28 + 0.32 * frost_s) / LK_PI);
            let sky_body = (look.hemi_sky.xyz * 0.72 + look.hemi_ground.xyz * 0.28) * ((0.42 + 0.34 * frost_s) / LK_PI) * mix(0.60, 1.0, s.ao);
            let body_lit = s.albedo * (sun_body + sky_body) * (1.0 - fv_lam);
            // Crisp neutral Fresnel sky/environment/RT reflections conserved under hardware ALPHA_BLENDING.
            let refl_tot = (indirect_s + direct_s) * mix(1.06, 0.60, frost_s) / max(alpha, 0.18);
            // Local practical & vehicle lights: restrained glossy glints without `1/alpha` blowout.
            let loc_raw = local_lit * mix(0.24, 0.14, frost_s);
            let loc_cap_g = 0.42 / max(look.key.w, 0.08);
            let loc_l_g = lk_luma(loc_raw);
            let loc_clean = select(loc_raw, loc_raw * (loc_cap_g / max(loc_l_g, 1e-5)), loc_l_g > loc_cap_g);
            lit = body_lit + refl_tot + loc_clean + m.emissive.rgb;
            handled_lam_glass = true;
        }
// sf:end
        if (!handled_lam_glass && SF_GLASS_RT && (m.flags & F_BLEND) != 0u && !kitchen && (m.flags & F_THIN_GLASS) == 0u) {
            // (`--glass-rt`) Physically conserved Fresnel reflection + background transmission under
            // hardware `ALPHA_BLENDING` (`src * alpha + dst * (1 - alpha)`): scale reflections by
            // `1 / alpha` so transparent storefront/lobby glass never loses 70-80% of its reflection at normal incidence.
            var fv_g = clamp(lk_luma(fss), fv, 1.0);
// sf:WINDOW_GLASS+
            if (rw_pane_r > 0.0) { fv_g = rw_pane_r; }
// sf:end
            if (!op_reflect) { fv_g = 0.; }
            alpha = clamp(mix(s.alpha, 1.0, fv_g), 0.08, 1.0);
            lit = lit + (indirect_s + direct_s) * (1.0 / alpha - 1.0);
        }
// sf:SUPERMARKET+
        if (!SF_GLASS_RT && (m.flags & F_BLEND) != 0u && !kitchen && (m.flags & F_THIN_GLASS) == 0u && m.emissive.w > 0.5) {
            // (`--gas-station`) Preserve crisp sky/environment Fresnel reflections on low-alpha storefront
            // & car-wash glazing under hardware `ALPHA_BLENDING` without milky diffuse haze (gated by
            // clearcoat `m.emissive.w > 0.5` so Bay Market untinted glass is untouched).
            let refl_gain = clamp(1.0 / max(alpha, 0.14) - 1.0, 0.0, 4.2) * 0.68;
            let refl_add = min((indirect_s + direct_s + lk_cc_ind) * refl_gain, vec3<f32>(3.5 / max(look.key.w, 0.15)));
            lit = lit + refl_add;
        }
// sf:end
// sf:INTERIOR_PBR+
        if (LK_INTERIOR_PBR && sm_enc > 0.05 && (m.flags & F_BLEND) != 0u) {
            // (`--interior-pbr`) a bottle's rim thickness and its highlights take opacity.
            let rim_t = pow(1.0 - nv, 2.2);
            let spec_hi = smoothstep(0.35, 2.2, lk_luma(local_lit)) * sm_bottle_sp;
            alpha = clamp(alpha + (rim_t * 0.28 + spec_hi * 0.65) * (1.0 - alpha), 0.0, 1.0);
        }
// sf:end
        if ((m.flags & F_THIN_GLASS) != 0u) {
            let thin_conserve = SF_GLASS_RT || SF_AAA_BRDF || SF_OPTICS_PBR;
            alpha = lk_thin_glass_alpha(fv, lk_luma(fss), m.thin_absorption, thin_conserve);
// sf:WINDOW_GLASS+
            if ((RM_REAL_WIN || op_uses_profile(op_row)) && m.thin_absorption < 0.02 && !kitchen) {
                // (`--real-windows`) a clear low-iron pane (a market front, a cooler door): both its
                // faces mirror, and it keeps what the table says (glass_types.rs, `market`). A traced
                // reflection has both faces in it already: scale from what it was weighed by.
                let g = rw_local(RW_GT_MARKET, objects[object].lod_group, select(-nv, nv, op_front), world, op_window);
                let whole = g.refl;
                indirect_s = indirect_s * (whole / max(lk_spec_f, 1e-3));
                direct_s = direct_s * (whole / max(fv, 1e-3));
                alpha = clamp(1.0 - (1.0 - whole) * g.inside, 0.04, 1.0);
            }
// sf:end
            // The hardware blend multiplies the background by 1 - alpha. Return
            // the separate foreground once, including actual direct illumination.
            // lr:thin if (lr_sheet) { alpha = max(1. - lr_sheet_transmission(f0.x, dot(n, v), m.thin_absorption), 1e-6); }
            lit = select(indirect_s + direct_s, (indirect_s + direct_s) / alpha, thin_conserve && (m.flags & F_BLEND) != 0u);
// sf:RT_SHADOWS+
            lk_sun_u = vec3<f32>(0.0);
// sf:end
        }
// sf:INTERIOR_VOLUMES+
        if (iv_clear_glass) {
            // Crystal-clear or tinted architectural glass inside interior volumes (station shaft,
            // booth, balustrade `F_THIN_GLASS` panes plus hero GLB elevator cab `clear_glass`,
            // door vision `smoked_glass`, and faregate wings): physically conserved Fresnel
            // reflection (parallax cubemap + soft-shouldered tube glints) + ambient-grounded
            // tempered edge tint, with zero milky diffuse wash or blown-out white bloom blobs.
            let fv_iv = select(0., clamp(lk_luma(fss), fv, 1.0), op_reflect);
            let abs_iv = select(clamp(s.alpha, 0.04, 0.75), m.thin_absorption, (m.flags & F_THIN_GLASS) != 0u);
            alpha = clamp(1.0 - (1.0 - fv_iv) * (1.0 - abs_iv), 0.04, 1.0);
// sf:INTERIOR_VOLUMES&ENCLOSED_LIGHT+
            let edge_amb = min(iv_reflection_base * 1.35, 0.24);
// sf:INTERIOR_VOLUMES&!ENCLOSED_LIGHT+
            let edge_amb = clamp(max(iv_base, 0.045) * 1.35, 0.05, 0.24);
// sf:INTERIOR_VOLUMES+
            let edge_tint = s.albedo * (abs_iv * edge_amb * (0.25 + 0.75 * pow(1.0 - nv, 2.2)));
            var loc_iv = local_lit;
            let loc_iv_cap = 0.65 / max(look.key.w, 0.25);
            let loc_iv_l = lk_luma(loc_iv);
            if (loc_iv_l > 1e-5) {
                let loc_iv_out = loc_iv_cap * (loc_iv_l / (loc_iv_l + loc_iv_cap));
                loc_iv = loc_iv * (loc_iv_out / loc_iv_l);
            }
            let spec_tot = indirect_s + direct_s + loc_iv;
            lit = spec_tot / max(alpha, 0.04) + edge_tint + m.emissive.rgb;
        }
// sf:end
    }
    // three's range fog on view depth.
// sf:PBR_MATERIALS+
    if (pbr_authored && PBR_TRANSMISSION && pbr_volume.emissive.y > 0. && (m.flags & F_BLEND) != 0u) {
        let optics = pbr_volume.emissive;
        let path = pbr_path(n, v, pbr_volume);
        var scattered = vec4f(0.);
// sf:PBR_MATERIALS&PBR_SUBSURFACE+
        if (pbr_scatter.a > 0.) {
            let solid = PBR_VOLUME && optics.z > 0.;
            var back = vec3f(0.);
            if (ngl < 0. && dot(n, l) < 0.) {
                let exit_point = world - ng * select(0., optics.z, solid);
                let visibility = lk_shadow_tent(exit_point, -ng) * sky_cloud_transmittance(exit_point);
                back = lk_sun_col * (-dot(n, l)) * visibility * lm_key_vis * (1. - lm_unlit);
// sf:PBR_MATERIALS&PBR_SUBSURFACE&INTERIOR_VOLUMES+
                back *= 1. - iv_eff_seal_sun;
// sf:PBR_MATERIALS&PBR_SUBSURFACE+
            }
            let forward = pbr_scatter_split(path.attenuation, pbr_scatter_anisotropy, solid);
            let incoming = (mix(key, back, forward) + irr * s.ao) / LK_PI;
            // A sheet gives up its straight-through share. A solid recovers
            // only light lost to extinction, without absorbing it twice.
            let albedo = saturate(pbr_scatter.rgb) * pbr_scatter.a;
            let share = select(vec3f(1.), 1. - path.attenuation, solid);
            scattered = vec4f(incoming * albedo * share, select(pbr_scatter.a, 0., solid));
        }
// sf:PBR_MATERIALS+
        let glass_result = pbr_glass(world, n, v, rough, optics, path, lit, alpha, direct_s + indirect_s, m.base.rgb, f0, scattered);
        lit = glass_result.rgb;
        alpha = glass_result.a;
    }
// sf:end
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
// sf:INTERIOR_VOLUMES+
    // Outdoor marine fog does not enter sky-sealed interior volumes.
    fog = fog * (1.0 - iv.seal_sky);
// sf:end
// sf:AAA_AERIAL+
    if (frame.copy_step.z < 0.5 && skyu.atmo2.x > 0.5 && skyu.flags.w == 1u) {
        fog = 0.0; // physical volume aerial perspective owns atmospheric attenuation (zero double-fog)
    }
// sf:end
    lk_fog_out = fog; // (`--people-shading`)
    lit = mix(lit, look.fog_color.xyz, fog);
// sf:INTERIOR_VOLUMES+
    // Subterranean vault / humid conservatory distance haze (`IV_DEPTH_HAZE`).
    if ((iv_flags_of(iv, world.y) & IV_DEPTH_HAZE) != 0u && iv_haze_of(iv, world.y).w > 0.0 && iv.weight > 0.01) {
        let iv_dist = length(world - look.cam_pos.xyz);
        let iv_h = (1.0 - exp(-iv_dist * iv_haze_of(iv, world.y).w)) * iv.weight;
        lit = mix(lit, iv_haze_of(iv, world.y).rgb, clamp(iv_h, 0.0, 0.72));
    }
    iv_baked_irr = vec3<f32>(0.0);
    iv_deck_sky = -1.0;
// sf:end
    // the radiance probe (`lk_probe`): one term of the light in place of the whole
    if (look.ao_params.z > 9.5) {
        let channel = i32(round(look.ao_params.z));
        lit = lk_probe(channel, lit, direct_d, direct_s, indirect_d, indirect_s, bounce + m.emissive.rgb + rm_emit, s.albedo);
        // These are component readbacks from the linear raster, before
        // replacement by traced light. Never interpret them as beauty frames.
        if (channel == 19) { lit = vec3f(s.metal, rough, lk_luma(rm_emit)); }
        if (channel == 20) { lit = vec3f(lk_luma(direct_d), lk_luma(indirect_d), lk_luma(indirect_s)); }
        if (channel == 21) { lit = vec3f(length(n - ng), lk_luma(direct_s), sky_w2_water); }
        // 22 distinguishes incident key (before BRDF), shaded local light
        // and the material emission input. 23 separates the non-key terms.
        // Only the raster target has these units, never the display image.
        if (channel == 22) { lit = vec3f(lk_luma(key), lk_luma(local_lit), lk_luma(m.emissive.rgb)); }
        if (channel == 23) { lit = vec3f(lk_luma(rim), lk_luma(bounce), lk_luma(rm_emit_out)); }
// sf:BORE_PROBE+
        if (channel == 24) { lit = vec3f(lk_luma(lit), 0., 0.); }
        if (channel == 25) { lit = vec3f(0.); }
// sf:end
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = false;
    aaa_glass_cov = 0.0;
    aaa_bldg_top_y = 0.0;
// sf:end
// sf:WINDOW_SUNLIGHT+
    lk_win_f0 = 0.0;
    lk_pane_clear = false;
// sf:end
// sf:RT_SHADOWS+
    var lk_rt_k = vec4<f32>(lk_sun_u * (1.0 - fog), lk_sun_vis);
    if (look.ao_params.z > 9.5) {
        lk_rt_k = vec4<f32>(0.0);
    }
// sf:end
    lk_no_contact_shadow = false;
    lk_laminated_glass = false;
// sf:MICRO_SHADOW+
    lk_mat_ao = 1.0; // (`--micro-shadow`) the next surface sets its own
// sf:end
    if (op_pane_row != 0u) {
        op_face_light = (direct_s + indirect_s) * (1. - lk_fog_out);
    }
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

// sf:PBR_LIGHTING+
// Evaluate only the nearest intersection. This avoids double attenuation
// at shared triangle edges and across the two faces of a closed pane.
fn pbr_sun_filter(world: vec3f) -> vec3f {
    var nearest = 12.;
    var tint = vec3f(1.);
    for (var j = 0u; j < u32(look.lx[28].y); j++) {
        let i = 29u + j * 4u;
        let delta = world - look.lx[i].xyz;
        let a = look.lx[i+1u];
        let b = look.lx[i+2u];
        let c = look.lx[i+3u];
        let u = dot(delta, a.xyz);
        let v = dot(delta, b.xyz);
        let t = dot(delta, c.xyz);
        if (t > 0.002 && t < nearest && u >= 0. && v >= 0. && u+v <= 1.) {
            nearest = t;
            tint = 1. - vec3f(a.w,b.w,c.w) * (1. - smoothstep(8.,12.,t));
        }
    }
    return tint;
}

// A finite-area approximation to nearby emitter irradiance. Avoid
// counting the same bounce a second time when traced GI supplies it.
fn pbr_emitter_irradiance(world: vec3f, n: vec3f) -> vec3f {
    if (SF_RADIANCE_CACHE) { return vec3f(0.); }
    var e = vec3f(0.);
    for (var j = 0u; j < u32(look.lx[28].x); j++) {
        let i = 45u + j * 2u;
        let src = look.lx[i];
        let r = src.xyz - world;
        let d2 = max(dot(r,r), 0.0001);
        let cosine = max(dot(n,r),0.) * inverseSqrt(d2);
        let solid_angle = src.w / (d2 + src.w / LK_PI);
        e += look.lx[i+1u].rgb * (solid_angle * cosine * (1. - smoothstep(16.,64.,d2)));
    }
    return e;
}
// sf:end

// (`thin_fog`, a marine bank; natural_sky.rs) a sunlit fog deck is a white floor: what stands
// above it takes its light from below, `rho E_deck` on a face turned down and half that on a
// wall (a wide deck: no fall with height). Albedo 0.65 (stratocumulus 0.6-0.8) less the ground's
// 0.1 already counted. Where the bank lies: the Pacific and the Golden Gate's tongue
// (sky_volume.wgsl `vol_sf_marine_params`).
fn lk_deck_light(world: vec3<f32>, ny: f32, env_i: f32) -> vec3<f32> {
    let lid = skyu.cloud3.y - skyu.fog2.x;
    if (!(skyu.lamps.w > 0.0 && skyu.cloud3.x > 0.0002 && world.y > lid - 40.0)) {
        return vec3<f32>(0.0);
    }
    let gp = world.xz - vec2<f32>(-7500.0, -5700.0);
    let along = dot(gp, vec2<f32>(0.970725, -0.240192));
    let across = abs(dot(gp, vec2<f32>(0.240192, 0.970725)));
    let half_w = mix(1750.0, 3400.0, clamp(along / 9000.0, 0.0, 1.0));
    let gate = (1.0 - smoothstep(half_w * 0.45, half_w * 1.25, across))
        * smoothstep(-4500.0, -500.0, along) * (1.0 - smoothstep(4800.0, 10800.0, along));
    let bank = max(gate, 1.0 - smoothstep(-11200.0, -5800.0, world.x));
    let e_deck = look.key.xyz * max(look.key_dir.y, 0.0) + look.hemi_sky.xyz + max(lk_sh(vec3<f32>(0.0, 1.0, 0.0)), vec3<f32>(0.0)) * env_i;
    let above = smoothstep(lid - 40.0, lid + 10.0, world.y);
    return e_deck * (0.55 * (0.5 - 0.5 * ny) * bank * above * min(skyu.lamps.w, 1.0));
}

// (`--night-colors`) The city's own light on what no lamp of the frame reaches: a wall a few
// hundred metres off takes the light of the lit streets round it (the far lamp map, five taps over
// some 180 m), more near the ground, in the district's colour, and a little from the lit air; the
// lower air between it and the eye, lit by the same streets, shows as a faint veil, orange low and
// blue-green high. In the lamps' units: 0.2 of the streets' mean lux and 0.5 lux where they are
// bright (of the order facades lit from a street measure; the shares are INFERRED). No new light.
fn lk_city_night(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (!(skyu.fog2.z > 0.0 && skyu.spare.w > 0.0)) {
        return vec3<f32>(0.0);
    }
    let dark = sky_dark_weight(look.sun.y) * skyu.fog2.z;
    if (dark <= 0.0) {
        return vec3<f32>(0.0);
    }
    let span = LK_LAMP_MAP_TEXEL_M * LK_LAMP_MAP_SIZE;
    let uv = (world.xz - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / span;
    let r = 90.0 / span;
    let lux = 0.2 * (lk_lamp_texel(uv) + lk_lamp_texel(uv + vec2<f32>(r, 0.0)) + lk_lamp_texel(uv - vec2<f32>(r, 0.0))
        + lk_lamp_texel(uv + vec2<f32>(0.0, r)) + lk_lamp_texel(uv - vec2<f32>(0.0, r)));
    let lamp_l = dot(skyu.spare.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let dist = distance(world, look.cam_pos.xyz);
    // the veil: the air two thirds of the way out
    let mid = mix(look.cam_pos.xyz, world, 0.65);
    let lux_mid = lk_lamp_texel((mid.xz - vec2<f32>(LK_LAMP_MAP_ORIGIN_M)) / span);
    let air = mix(vec3<f32>(1.45, 0.90, 0.45), vec3<f32>(0.60, 1.08, 1.40), smoothstep(10.0, 90.0, mid.y));
    // (growing with the distance; at 0.008 a far tower's veil was too faint to see)
    rm_emit += air * (lamp_l * (0.5 * lux_mid + 0.5 * lux + 0.4) * (1.0 - exp(-dist / 6000.0)) * 0.025 * dark);
    // (near the eye the frame's own lamps light the walls)
    let wall = (1.0 - smoothstep(0.35, 0.7, abs(n.y))) * smoothstep(120.0, 400.0, dist);
    if (wall <= 0.0) {
        return vec3<f32>(0.0);
    }
    // (measured in the frame with 0.2 and 0.5: walls 75-240 units against a field mean of 1044,
    // the photograph's darkest quarter at 0.2 of it; these are some 2.3 x)
    let e = (0.45 * lux * exp(-max(world.y - 25.0, 0.0) / 90.0) + 1.2 * smoothstep(0.0, 2.5, lux) + 1.0 * smoothstep(8.0, 20.0, lux)) * wall * dark;
    // blue violet away from the lit streets (the sky's and the far city's light), the district's
    // lamps among them, gold over the brightest avenues
    let violet = vec3<f32>(0.86, 0.93, 1.55);
    let gold = vec3<f32>(1.42, 0.95, 0.42);
    let tint = mix(mix(violet, sky_district_lamp(world.xz), smoothstep(0.8, 6.0, lux)), gold, smoothstep(8.0, 20.0, lux));
    let light = tint * (lamp_l * e);
    // glass returns a little of it whatever the albedo
    rm_emit += light * 0.012;
    return light;
}

// How much of this point's sky the room round it shuts out (0 out of doors).
var<private> lk_room_seal: f32 = 0.0;

// The share of a surface's mirrored lobe taken from the gathered light: metals, from where the
// lobe is broad (none of a mirror), in rooms the sky does not reach.
fn lk_gathered_metal(metal: f32, rough: f32, seal: f32) -> f32 {
    return metal * smoothstep(0.12, 0.24, rough) * smoothstep(0.5, 0.85, seal);
}
