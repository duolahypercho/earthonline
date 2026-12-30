// the sea surface (eo-render/src/water.rs), a port of the JS game's
// open sea (src/render/materials/ocean-open-sea.js) and its material
// (src/render/materials/water-surface.js with tidewater's optics,
// ocean-water-optics.js):
//
//  vertex:   the camera-following graded grid, displaced by the FFT cascades
//            (band-limited at the vertex spacing, ramped in from 50 m to
//            220 m off the shore as the JS ramps it, the bay's swell reduced);
//  fragment: the shore mask, the wave normal (FFT slopes faded by footprint
//            and range, the near-field capillary taps, the v15 chop octaves,
//            foam relief), Cox-Munk roughness of the unresolved slopes, exact
//            dielectric Fresnel, the sky / scene probe along the raised
//            mirror ray with its horizon occlusion, the screen-space march
//            for the scene standing in the mirror (with the vanishing-point
//            tap where it finds nothing), the GGX sun glint under the
//            cascaded shadow, the refracted water column (Beer-Lambert +
//            single scattering, the regional body water), crest translucency,
//            the shore collar, spindrift and whitecaps, and the look's fog.
//
// Two fragment entry points: `fs_copy` (the frame was copied before the
// the refracted bottom and the mirror are read from the copy) and
// `fs_blend` (no copy this frame: the bottom shows through by blending, no
// screen-space reflection).

// sf:WAVE_OPTICS+
const W_SURF_OPTICS: bool = true;
// sf:WAVE_OPTICS-
const W_SURF_OPTICS: bool = false;
// sf:end

@group(0) @binding(0) var<uniform> wu: WaterU;
@group(0) @binding(1) var w_field: texture_2d<f32>;
@group(0) @binding(2) var w_disp: texture_2d_array<f32>;
@group(0) @binding(3) var w_deriv: texture_2d_array<f32>;
@group(0) @binding(4) var w_repeat: sampler;
@group(0) @binding(5) var w_clamp: sampler;
@group(0) @binding(6) var w_depth: texture_depth_2d;
@group(0) @binding(7) var w_scene: texture_2d<f32>;
@group(0) @binding(8) var w_probe: texture_2d_array<f32>;
@group(0) @binding(9) var w_probe_samp: sampler;
@group(0) @binding(10) var w_detail: texture_2d<f32>;
// the sky slice's atmosphere tables (sky view, transmittance)
@group(0) @binding(11) var w_atmo_view: texture_2d<f32>;
@group(0) @binding(12) var w_atmo_trans: texture_2d<f32>;
// the patches the cull kept this frame (water_cull.wgsl), one per instance
@group(0) @binding(13) var<storage, read> w_patches: array<u32>;
// (ppr) the projected reflection's sources (water_ppr.wgsl), one per pixel
@group(0) @binding(14) var<storage, read> w_ppr: array<u32>;
// (iteration 2, exposure) the sea's exposure (eo-water exposure.rs): R swell share, G wind ratio / 2, B fetch factor, A water
@group(0) @binding(15) var w_expo: texture_2d<f32>;
// (`--volumetric-clouds`) hemispherical off-screen cloud reflection dome (128^2 RGBA16F, 5 mips, hemi-octahedral)
@group(0) @binding(21) var w_cloud_refl: texture_2d<f32>;
// (`FEAT_FOAM_LACE`, `--no-water-foam-lace`) mipmapped 512^2 fluid-advected ocean foam atlas:
// R reticulated foam network & gossamer filaments, G 3D cauliflower height, B subsurface plume, A micro-fizz
@group(0) @binding(22) var w_foam_atlas: texture_2d_array<f32>;
// sf:UNIFIED_REFLECT_ALL+
// (`--unified-reflect`) citywide 2.5D skyline heightfield (look-bgl binding 24) for off-screen Bay skyline reflections
@group(1) @binding(24) var w_skyline_field: texture_2d<f32>;
// sf:end

// sf:LIQUID_PHYSICS_ALL+
// (`--liquid-physics`) Unified camera-local 2D SWE liquid state & 4-channel phase memory
// (group 1 bindings 25-26, Sigg & Hadwiger 2005 4-tap C^2 bicubic B-spline filter using `w_clamp`).
fn w_lq_active() -> bool {
    return SF_LIQUID_PHYSICS && look.lx[25].w > 0.5 && look.lx[25].z > 0.5;
}

fn w_lq_uv(xz: vec2<f32>) -> vec2<f32> {
    return (xz - look.lx[24].xy) * look.lx[24].z;
}

fn w_lq_window_w(xz: vec2<f32>) -> f32 {
    let uv = w_lq_uv(xz);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    return wg_smooth(0.02, 0.24, edge);
}

fn w_lq_state(xz: vec2<f32>) -> vec4<f32> {
    let uv = clamp(w_lq_uv(xz), vec2<f32>(0.002), vec2<f32>(0.998));
    return textureSampleLevel(lx_liquid_state, w_clamp, uv, 0.0);
}

fn w_lq_phase(xz: vec2<f32>) -> vec4<f32> {
    let uv = clamp(w_lq_uv(xz), vec2<f32>(0.002), vec2<f32>(0.998));
    return textureSampleLevel(lx_liquid_phase, w_clamp, uv, 0.0);
}

fn w_lq_grad_eta(xz: vec2<f32>) -> vec2<f32> {
    let cell = max(look.lx[25].y, 0.25);
    let inv_s = look.lx[24].z;
    let uv = clamp(w_lq_uv(xz), vec2<f32>(0.01), vec2<f32>(0.99));
    let du = cell * inv_s;
    let el = textureSampleLevel(lx_liquid_state, w_clamp, uv - vec2<f32>(du, 0.0), 0.0).r;
    let er = textureSampleLevel(lx_liquid_state, w_clamp, uv + vec2<f32>(du, 0.0), 0.0).r;
    let ed = textureSampleLevel(lx_liquid_state, w_clamp, uv - vec2<f32>(0.0, du), 0.0).r;
    let eu = textureSampleLevel(lx_liquid_state, w_clamp, uv + vec2<f32>(0.0, du), 0.0).r;
    return clamp(vec2<f32>(er - el, eu - ed) / (2.0 * cell), vec2<f32>(-0.45), vec2<f32>(0.45));
}

// Lean 2-tap forward difference reusing the already-fetched center `eta0` (halves texture bandwidth).
fn w_lq_grad_eta_from(xz: vec2<f32>, eta0: f32) -> vec2<f32> {
    let cell = max(look.lx[25].y, 0.25);
    let du = cell * look.lx[24].z;
    let uv = clamp(w_lq_uv(xz), vec2<f32>(0.01), vec2<f32>(0.99));
    let er = textureSampleLevel(lx_liquid_state, w_clamp, uv + vec2<f32>(du, 0.0), 0.0).r;
    let eu = textureSampleLevel(lx_liquid_state, w_clamp, uv + vec2<f32>(0.0, du), 0.0).r;
    return clamp(vec2<f32>(er - eta0, eu - eta0) / cell, vec2<f32>(-0.45), vec2<f32>(0.45));
}
// sf:end
// sf:LIQUID_PHYSICS_ALL-
fn w_lq_active() -> bool { return false; }
fn w_lq_window_w(xz: vec2<f32>) -> f32 { return 0.0; }
fn w_lq_state(xz: vec2<f32>) -> vec4<f32> { return vec4<f32>(0.0); }
fn w_lq_phase(xz: vec2<f32>) -> vec4<f32> { return vec4<f32>(0.0); }
fn w_lq_grad_eta(xz: vec2<f32>) -> vec2<f32> { return vec2<f32>(0.0); }
fn w_lq_grad_eta_from(xz: vec2<f32>, eta0: f32) -> vec2<f32> { return vec2<f32>(0.0); }
// sf:end
// (dry hulls, `--no-dry-hulls`: water.rs FEAT_HULLS, `GpuHull`) the floating hulls near the
// camera: the waterline's middle (world) and the deck line over it, the body's turn (body to
// world), the waterline's ends and draft and a reach, its half-beam at 9 stations
struct WHull {
    pos: vec4<f32>,
    rot: vec4<f32>,
    ends: vec4<f32>,
    beam: array<vec4<f32>, 3>,
};
struct WHulls {
    n: vec4<u32>,
    h: array<WHull, 16>,
};
@group(0) @binding(30) var<uniform> w_hulls: WHulls;

// (`--long-reflections`) the lamps that reflect here, by wedge of azimuth
// about the eye (water_columns.rs): 0..W_WEDGES are the wedges' heads (pos.y
// the count, pos.z how many of them are sums), then W_SLOTS records a wedge.
struct WLampRec {
    pos: vec3<f32>,
    candela: f32,
    color: vec3<f32>,
    pad: f32,
};
@group(0) @binding(25) var<storage, read> w_lamps: array<WLampRec>;
const W_WEDGES: u32 = 1024u;
const W_SLOTS: u32 = 19u;

// Smith's Lambda for a ray `c` (cosine from the vertical) over a sea of whole
// mean square slope `mss` (Walter et al. 2007's fit; water_columns.rs `smith_lambda`)
fn w_lamp_lambda(c: f32, mss: f32) -> f32 {
    let x = clamp(c, 1e-4, 1.0);
    let a = x / sqrt(max(mss * (1.0 - x * x), 1e-12));
    if (a >= 1.6) {
        return 0.0;
    }
    return (1.0 - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a);
}

// the slope variance along and across the sight line for a lamp: the
// unresolved waves', and across as much more as the pixel's own footprint
// spans (three pixels of `pix` rad, so a lamp draws no needle); the light
// over the sea is the same (water_columns.rs `lamp_var`)
fn w_lamp_var(var_u: f32, up: f32, short: f32, pix: f32) -> vec2<f32> {
    let least = 3.0 * pix / max(up * short, 1e-6);
    return vec2<f32>(var_u, var_u + min(least * least, 0.25));
}

// One lamp in the sea (Cox and Munk 1954): the radiance toward the eye of the
// facets at `p` that turn it there. The slope those need, s_h, is met by the
// drawn wave's slope `s_d` and the slopes the pixel does not resolve
// (variance `var_u` an axis). `to_l` runs from `p` to the lamp; `ci` is its
// colour x candela. (water_columns.rs `glint`)
fn w_lamp_glint(v: vec3<f32>, nv: f32, s_d: vec2<f32>, va: vec2<f32>, axis: vec2<f32>, mss: f32, to_l: vec3<f32>, ci: vec3<f32>) -> vec3<f32> {
    let d2 = max(dot(to_l, to_l), 1.0);
    let h = normalize(v + to_l * inverseSqrt(d2));
    let hy = max(h.y, 0.05);
    let e = -h.xz / hy - s_d;
    let ea = dot(e, axis);
    let ec = e.y * axis.x - e.x * axis.y;
    let prob = exp(-0.5 * (ea * ea / va.x + ec * ec / va.y)) / (6.2831853 * sqrt(va.x * va.y));
    let f = 0.02 + 0.98 * pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0);
    // masked and shadowed by the waves: without it a grazing view grows without limit
    let g2 = 1.0 / (1.0 + w_lamp_lambda(v.y, mss) + w_lamp_lambda(to_l.y * inverseSqrt(d2), mss));
    return ci * (f * prob * g2 / (4.0 * hy * hy * hy * hy * nv * d2));
}

fn w_erf(x: f32) -> f32 {
    let y = x * x;
    return sign(x) * sqrt(1.0 - exp(-y * (1.2732395 + 0.147 * y) / (1.0 + 0.147 * y)));
}

// the summed records of wedge `j`: their lamps stand evenly over its width and
// evenly over a range of distance (pos at the middle, pad -(1 + half the
// range)). Over the bearings the across slope integrates out; along, the
// needed slope tan((th_l - th_v) / 2) runs with the distance, and
// dd / |to|^2 = d th_l / h, so the range's light is the Gaussian's share between
// the slopes its two ends need: no lamp stands at any one place
// (water_columns.rs `sum_light`)
fn w_lamp_sums(j: u32, p: vec3<f32>, bearing: vec2<f32>, v: vec3<f32>, nv: f32, s_d: vec2<f32>, var_u: f32, mss: f32) -> vec3<f32> {
    let head = w_lamps[j];
    let count = u32(head.pos.y + 0.5);
    let x = length(p.xz - wu.cam.xz);
    let th_v = atan2(wu.cam.y - p.y, x);
    let s_a = dot(s_d, bearing);
    var sum = vec3<f32>(0.0);
    for (var k = count - min(u32(head.pos.z + 0.5), count); k < count; k = k + 1u) {
        let l = w_lamps[W_WEDGES + j * W_SLOTS + k];
        let mid = length(l.pos.xz - wu.cam.xz);
        let half = max(-l.pad - 1.0, 0.01 * mid);
        let lo = max(mid - half, x + 1.0);
        let hi = mid + half;
        if (hi <= lo) {
            continue;
        }
        let up_h = max(l.pos.y - p.y, 0.5);
        let near = lo;
        let far = hi;
        let e_near = tan(0.5 * (atan2(up_h, near - x) - th_v)) - s_a;
        let e_far = tan(0.5 * (atan2(up_h, far - x) - th_v)) - s_a;
        let z = 1.0 / sqrt(2.0 * var_u);
        let share = 0.5 * (w_erf(e_near * z) - w_erf(e_far * z));
        if (share <= 1e-6) {
            continue;
        }
        // the rest of the rule at the range's own mean slope under that Gaussian
        let za = (e_near - s_a) * z;
        let zb = (e_far - s_a) * z;
        let mean = s_a + (exp(-zb * zb) - exp(-za * za)) * sqrt(var_u) / (2.5066 * share);
        let th = th_v + 2.0 * atan(mean);
        var d = far;
        if (th > 0.0) {
            d = clamp(x + up_h / tan(th), near, far);
        }
        let at = wu.cam.xz + bearing * d;
        let to_l = vec3<f32>(at.x, l.pos.y, at.y) - p;
        let l_dir = normalize(to_l);
        let h = normalize(v + l_dir);
        let hy = max(h.y, 0.05);
        let f = 0.02 + 0.98 * pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0);
        let g2 = 1.0 / (1.0 + w_lamp_lambda(v.y, mss) + w_lamp_lambda(l_dir.y, mss));
        let e = tan(0.5 * (atan2(up_h, d - x) - th_v));
        let dist = 2.0 * share / (up_h * (1.0 + e * e));
        let across = (v.y + l_dir.y) * max(d - x, 0.0) / d;
        sum += l.color * (l.candela * f * g2 * dist * across / (4.0 * hy * hy * hy * hy * nv * (2.0 * half) * (6.2831853 / f32(W_WEDGES))));
    }
    return sum;
}

// every lamp's light in the water at `p` with the drawn normal `n`; `m2` the
// mean square slope the pixel does not resolve
fn w_lamp_light(p: vec3<f32>, n: vec3<f32>, m2: f32, mss: f32) -> vec3<f32> {
    let gain = skyu.bloom_w2.z * skyu.night.x * skyu.more.y * (1.0 - look.sources.x);
    let rel = p.xz - wu.cam.xz;
    let dist = length(rel);
    if (!(gain > 0.0) || wu.cam.y - wu.grid.z < 0.3 || dist < 1.0) {
        return vec3<f32>(0.0);
    }
    let v = normalize(wu.cam.xyz - p);
    let var_u = max(0.5 * m2, 1e-4);
    // the facets' share is per area of the mean sea (Cox and Munk): what the
    // waves hide at a grazing view is the masking's (`w_lamp_lambda`)
    let nv = max(v.y, 1e-4);
    let s_d = -n.xz / max(n.y, 0.2);
    let turns = fract(atan2(rel.y, rel.x) / 6.2831853 + 1.0) * f32(W_WEDGES);
    let wedge = u32(turns) % W_WEDGES;
    let count = min(u32(w_lamps[wedge].pos.y + 0.5), W_SLOTS);
    var sum = vec3<f32>(0.0);
    for (var k = 0u; k < count; k = k + 1u) {
        let l = w_lamps[W_WEDGES + wedge * W_SLOTS + k];
        if (l.pad < 0.0) {
            continue;
        }
        // (faded out inside the angle it is listed over, so no wedge cuts it)
        let to = l.pos.xz - wu.cam.xz;
        let off = abs(atan2(rel.x * to.y - rel.y * to.x, dot(rel, to)));
        if (off >= l.pad) {
            continue;
        }
        let to_l = l.pos - p;
        let va = w_lamp_var(var_u, v.y + normalize(to_l).y, length(to_l.xz) / max(length(to), 1.0), 2.0 * skyu.cluster.z * skyu.res.w);
        sum += w_lamp_glint(v, nv, s_d, va, rel / dist, mss, to_l, l.color * l.candela) * (1.0 - wg_smooth(0.7 * l.pad, l.pad, off));
    }
    let f = clamp(turns - f32(wedge) - 0.5, -0.5, 0.5);
    let next = (wedge + select(W_WEDGES - 1u, 1u, f > 0.0)) % W_WEDGES;
    let bearing = rel / dist;
    sum += mix(w_lamp_sums(wedge, p, bearing, v, nv, s_d, var_u, mss), w_lamp_sums(next, p, bearing, v, nv, s_d, var_u, mss), abs(f));
    return sum * gain;
}

// (dry hulls) the waterline's half-beam of hull k at body z (between its stations; none past its ends)
fn w_hull_beam(k: u32, z: f32) -> f32 {
    let e = w_hulls.h[k].ends;
    let s = (z - e.x) / max(e.y - e.x, 1e-3) * 8.0;
    if (s < 0.0 || s > 8.0) {
        return 0.0;
    }
    let i = min(u32(floor(s)), 7u);
    let a = w_hulls.h[k].beam[i / 4u][i % 4u];
    let b = w_hulls.h[k].beam[(i + 1u) / 4u][(i + 1u) % 4u];
    return mix(a, b, s - f32(i));
}

// (dry hulls) a world point inside one of the floating hulls (within its waterplane,
// between its keel and its deck line): the sea is not drawn there (eo-props `HullForm::contains`)
fn w_in_hull(p: vec3<f32>) -> bool {
    for (var k = 0u; k < min(w_hulls.n.x, 16u); k = k + 1u) {
        let h = w_hulls.h[k];
        let d = p - h.pos.xyz;
        if (dot(d.xz, d.xz) > h.ends.w * h.ends.w) {
            continue;
        }
        // into the body's frame: d turned by the inverse of its turn
        let q = vec4<f32>(-h.rot.xyz, h.rot.w);
        let t = 2.0 * cross(q.xyz, d);
        let l = d + q.w * t + cross(q.xyz, t);
        if (l.y < h.pos.w && l.y > -h.ends.z && abs(l.x) < w_hull_beam(k, l.z)) {
            return true;
        }
    }
    return false;
}

/// Seamless hemi-octahedral encode matching `sky_clouds.wgsl::vc_hemi_oct_decode`.
fn w_hemi_oct_encode(d: vec3<f32>) -> vec2<f32> {
    let du = normalize(vec3<f32>(d.x, max(d.y, 0.004), d.z));
    let p = du.xz / max(abs(du.x) + abs(du.y) + abs(du.z), 1e-5);
    return vec2<f32>(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}

// the reflected ray's height (sine) over which the cloud dome comes in
const W_DOME_UP: vec2<f32> = vec2<f32>(0.15, 0.35);

/// Composites the hemispherical off-screen cloud & marine-horizon reflection dome onto `base_dome`
/// when `--volumetric-clouds` is active (`--no-volumetric-clouds` returns `base_dome` untouched).
fn w_vc_cloud_dome(d: vec3<f32>, base_dome: vec3<f32>) -> vec3<f32> {
    let has_clouds = sky_on(skyu.flags.x, SKY_CLOUDS) && (skyu.cloud0.z > 0.0 || skyu.cloud1.z > 0.0 || (skyu.cirrus.x > 0.0 && skyu.cirrus.y > 0.0));
    let has_marine = sky_on(skyu.flags.x, SKY_FOG) && (skyu.cloud3.x > 0.0 || (skyu.cam_right.w >= 0.5 && skyu.cloud3.w > 0.0));
    if (!sky_vol_clouds_on(skyu.cirrus) || (!has_clouds && !has_marine) || skyu.taa.y < 0.5) {
        return base_dome;
    }
    // (`--wave-reflections`) Low in the mirror the dome laid a warm light no
    // drawn cloud had, on one side of a straight vertical line across the sea
    // (s32, s41; with the dome off the line is gone). Cause inside the dome's
    // drawing not found; far clouds that low are lost in the haze, so there the
    // mirror keeps the sky. Fades in from 9 to 20 degrees up.
    let up = select(1.0, wg_smooth(W_DOME_UP.x, W_DOME_UP.y, d.y), W_WAVE_REFL);
    if (up <= 0.0) {
        return base_dome;
    }
    let cr = textureSampleLevel(w_cloud_refl, w_clamp, w_hemi_oct_encode(d), 0.0);
    var comp = base_dome * (1.0 - clamp(cr.a, 0.0, 1.0)) + max(cr.rgb, vec3<f32>(0.0));
    // Soft ceiling matching `w_drawn_sky` so direct sun-rim cloud peaks never blow out water reflections.
    comp = comp * min(1.0, (lk_luma(base_dome) * 3.0 + 1e-4) / max(lk_luma(comp), 1e-6));
    return mix(base_dome, comp, up);
}
// sf:UNIFIED_REFLECT_ALL+
/// (`--unified-reflect`) 4-step heightfield skyline silhouette reflection for water surfaces,
/// so off-screen San Francisco waterfront towers reflect in Bay water with the same lighting
/// language as building glass (`aaa_building_env`).
fn w_skyline_reflect(world: vec3<f32>, r: vec3<f32>, dome: vec3<f32>, rough: f32, dist: f32) -> vec3<f32> {
    let inv_ext = look.lx[15].z;
    if (inv_ext <= 0.0 || r.y > 0.65 || dist > 3500.0) {
        return dome;
    }
    let rh = length(r.xz);
    if (rh < 0.05) {
        return dome;
    }
    let max_y = look.lx[15].w;
    let dir = r.xz / rh;
    let slope = max(r.y, 0.0) / rh;
    var d = 35.0;
    var mip = 0.5;
    var hit = 0.0;
    var hint = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let ray_y = world.y + d * slope;
        if (ray_y > max_y + 4.0) {
            break;
        }
        let uv = (world.xz + dir * d - look.lx[15].xy) * inv_ext;
        if (any(uv <= vec2<f32>(0.002)) || any(uv >= vec2<f32>(0.998))) {
            break;
        }
        let s = textureSampleLevel(w_skyline_field, w_clamp, uv, mip);
        let h = s.r;
        let is_water = h <= 4.0 && s.g > 0.85;
        if (!is_water) {
            let pen = max(d * 0.06, 5.0);
            let step_hit = clamp((h - ray_y) / pen + 0.35, 0.0, 1.0);
            if (step_hit > 0.01) {
                let dist_w = 1.0 - 0.35 * smoothstep(300.0, 1200.0, d);
                let eff = step_hit * dist_w;
                if (eff > hit) {
                    hit = eff;
                    let rel_h = clamp(1.0 - max(h - ray_y, 0.0) / max(h, 28.0), 0.0, 1.0);
                    hint = clamp(0.55 * rel_h + 0.45 * s.g, 0.0, 1.0);
                }
            }
            if (hit >= 0.95) {
                break;
            }
        }
        d = d * 2.9;
        mip = min(mip + 1.0, 3.5);
    }
    if (hit <= 0.01) {
        return dome;
    }
    let sun_hz = normalize(look.sun.xz + vec2<f32>(1e-5, 0.0));
    let day_w = smoothstep(-0.02, 0.10, look.sun.y);
    let night_w = clamp(look.rooms_env.x, 0.0, 1.0) * (1.0 - day_w);
    let face_sun = smoothstep(-0.22, 0.72, dot(-dir, sun_hz)) * day_w * clamp(skyu.beam.x, 0.0, 1.0);
    let sky_l = lk_luma(dome);
    let dark_bldg = vec3<f32>(0.020, 0.036, 0.068) * sky_l + dome * (0.036 + 0.085 * hint);
    let warm_bldg = look.key.xyz * vec3<f32>(0.185, 0.160, 0.132) * (0.28 + 0.72 * hint) * face_sun;
    var bldg_refl = dark_bldg + warm_bldg;
    if (night_w > 0.01) {
        let win_h = fract(sin(dot(floor(r.xz * 28.0 + r.y * 20.0), vec2<f32>(12.9898, 78.233))) * 43758.5453);
        let win_col = mix(vec3<f32>(1.05, 0.68, 0.30), vec3<f32>(0.68, 0.90, 1.22), step(0.48, fract(win_h * 7.3)));
        bldg_refl = bldg_refl + win_col * (skyu.bloom_w2.z * 0.28 * (0.25 + 0.75 * win_h) * night_w);
    }
    let w = hit * (1.0 - smoothstep(0.10, 0.55, rough)) * (1.0 - smoothstep(1800.0, 3500.0, dist));
    return mix(dome, bldg_refl, w);
}
// sf:end

// (exposure) set this point's exposure (`wg_ex`, water_common.wgsl) from the
// field, when there is one and --no-water-exposure is not given
fn w_expo_set(xz: vec2<f32>) {
    let on_e = wu.wv_gg2.z > 0.5 && wg_gg2(1u);
    let on_b = wu.wv_gg2.w > 0.5 && wg_gg2(16u);
    if (on_e || on_b) {
        let e = textureSampleLevel(w_expo, w_clamp, (xz - wu.wv_expo.xy) * wu.wv_expo.zw, 0.0);
        if (on_e) {
            wg_ex = vec4<f32>(e.x, e.y * 2.0, e.z, 1.0);
        }
        if (on_b) {
            w_surf_k = max(e.w * 10.0, 0.1);
        }
    }
    // (iteration 3, bathymetry) where the measured sea bed covers, the swell's
    // share is the refraction coefficient the swell carried over it reaches
    // here (eo-water bathymetry.rs) instead of the exposure's geometric stand-in
    wb_set(xz);
    if (wb.on > 0.0 && wg_ex.x >= 0.0) {
        wg_ex.x = mix(wg_ex.x, clamp(wb.kr, 0.0, 1.0), wb.on);
    }
}

// (iteration 2, beach profiles) the surf model's offshore distance over the
// world's here: its foreshore is the drawn 1:55, a beach's measured one is
// steeper (eo-water beaches.rs; the exposure texture's A holds 55 x the slope / 10),
// so the bores break and run up that much nearer the sand
var<private> w_surf_k: f32 = 1.0;

// (iteration 2, beach profiles) the surf model at signed shore distance `s`:
// its offshore distance compressed onto the drawn 1:55 (`w_surf_k`), and only
// over the surf zone, out to where the model's water is twice the depth its
// largest wave (`sf_wave_amp`'s top set, `SF_AMPLITUDE` x 1.15 x `amp`)
// breaks at (`sf_break`'s depth, McCowan's 0.78 breaker index): seaward of
// that a wave has not begun to steepen and the sea's own spectrum carries the
// swell, while the model's crests follow the shore field's distance, not the
// seabed, so they drew contour rings round piers, a tower's fender and the
// headlands. Unchanged with --no-beach-profiles.
fn w_surf(time: f32, s: f32, along: f32, beach: f32, amp: f32) -> Surf {
    // (iteration 3, surf break) on the measured bed where it covers (water_surf.wgsl)
    let on_b = select(0.0, wb.on, wg_gg3(512u));
    if (on_b >= 0.999) {
        return surf_at_bathy(time, s, along, beach, amp);
    }
    var o: Surf;
    if (!(wu.wv_gg2.w > 0.5 && wg_gg2(16u))) {
        o = surf_at(time, s, along, beach, amp);
    } else {
        let off = s * w_surf_k;
        let a_top = SF_AMPLITUDE * 1.15 * amp;
        let db = pow(a_top * 3.556 / SF_GAMMA, 0.8);
        let zone = wg_smooth(2.5 * db, 1.5 * db, sf_model_depth(off));
        o = surf_at(time, off, along, beach * zone, amp);
    }
    if (on_b > 0.0) {
        o = sf_mix(o, surf_at_bathy(time, s, along, beach, amp), on_b);
    }
    return o;
}

// (iteration 3, surf break) how far inside the ring (m, negative) the surf
// may run: on the measured bed as far as the surveyed water reaches
// (`surf_at_bathy` fades by depth there), else 2 m as before
fn w_surf_inland() -> f32 {
    return select(-2.0, -40.0, wb.on > 0.0 && wg_gg3(512u));
}

fn at_spectral_sky_on(atmo_g_w: f32) -> bool {
    return (u32(max(atmo_g_w, 0.0) + 0.5) & 32u) != 0u;
}

fn at_horizon_dip_eye(eye_y_m: f32, atmo_g_w: f32) -> f32 {
    let r = AT_R + max(eye_y_m, 1.0) * 0.001;
    return select(0.0, -acos(clamp(AT_R / max(r, AT_R), 0.0, 1.0)), at_spectral_sky_on(atmo_g_w));
}

fn at_view_uv_r(d: vec3<f32>, sun: vec3<f32>, el_h: f32) -> vec2<f32> {
    let de = asin(clamp(d.y, -1.0, 1.0)) - el_h;
    let span = select(0.5 * AT_PI + el_h, 0.5 * AT_PI - el_h, de >= 0.0);
    let v = 0.5 + 0.5 * sign(de) * sqrt(min(abs(de) / max(span, 1e-4), 1.0));
    let u = fract((atan2(d.z, d.x) - atan2(sun.z, sun.x)) / (2.0 * AT_PI) + 0.5);
    return vec2<f32>(u, v);
}

fn at_view_color_r(table: texture_2d<f32>, samp: sampler, incident: vec3f, d: vec3f, sun: vec3f,
                   gain: vec3f, veil: f32, cover: f32, photoreal: bool, el_h: f32, spec_sky: bool) -> vec3f {
    var c = incident;
    let el_rel = asin(clamp(d.y, -1.0, 1.0)) - el_h;
    if (el_rel > -0.02 && el_rel < 0.0698) {
        let el4 = el_h + 0.0698;
        let hd4 = max(length(d.xz), 1e-6);
        let d4 = vec3<f32>(d.x / hd4 * cos(el4), sin(el4), d.z / hd4 * cos(el4));
        let l4 = dot(textureSampleLevel(table, samp, at_view_uv_r(d4, sun, el_h), 0.0).rgb * gain, vec3<f32>(0.2126, 0.7152, 0.0722));
        c = at_horizon_limit(c, el_rel, l4);
    }
    if (spec_sky) {
        return c;
    }
    return at_day_color(c, d.y, sun.y, veil, cover, photoreal);
}

// the sky as the sky slice now draws it where nothing covers it: the
// look's graded dome blended toward the atmosphere tables (`at_sky`, its
// zenith held to the geometric mean of the graded and the model zenith, as
// sky_volume.wgsl `vol_atmo_gain`) by the slice's own weight (`atmo2.y`, lower
// under a cloud deck and at night).
fn w_atmo_dome(d: vec3<f32>) -> vec3<f32> {
    if (skyu.atmo2.x < 0.5 || skyu.atmo2.y <= 0.0) {
        return lk_sky_dome(d);
    }
    let spec_sky = at_spectral_sky_on(skyu.atmo_g.w);
    let el_h = at_horizon_dip_eye(skyu.eye.y, skyu.atmo_g.w);
    let d_up = normalize(vec3<f32>(d.x, max(d.y, 0.0), d.z));
// sf:CINEMATIC_REFLECTIONS+
    // The same physical daylight, spectrum and fallback as the sky above the horizon.
    let ph = select(0.0, clamp(skyu.atmo4.w, 0.0, 1.0), SF_PHYS_SKY);
    let gain = mix(vec3f(w_atmo_g), skyu.atmo4.rgb, ph);
    let raw = textureSampleLevel(w_atmo_view, w_clamp, at_view_uv_r(d_up, skyu.atmo.xyz, el_h), 0.0).rgb;
    var at = at_spectral(raw * gain, select(ph, 0.0, spec_sky));
// sf:CINEMATIC_REFLECTIONS-
    let ph = select(0.0, select(0.0, clamp(skyu.atmo4.w, 0.0, 1.0), SF_PHYS_SKY), spec_sky);
    let gain = mix(vec3<f32>(w_atmo_g), skyu.atmo4.rgb, ph);
    var at = textureSampleLevel(w_atmo_view, w_clamp, at_view_uv_r(d_up, skyu.atmo.xyz, el_h), 0.0).rgb * gain;
// sf:end
    if (spec_sky) {
        // Match `sky_volume.wgsl::vol_atmo_sky` near-sun twilight aureole scaling + horizon limiter 1:1
        // in both default (`--play-look`) and `--cinematic-reflections` water paths.
        if (ph < 1.0) {
            let ang = acos(clamp(dot(d_up, skyu.atmo.xyz), -1.0, 1.0)) * 57.29578;
            let near_sun = smoothstep(0.5, 1.5, ang) * (1.0 - smoothstep(18.0, 30.0, ang))
                * (1.0 - smoothstep(10.0, 15.0, asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578));
            if (near_sun > 0.0) {
                let z_t = textureSampleLevel(w_atmo_view, w_clamp, at_view_uv_r(vec3<f32>(0.0, 1.0, 0.0), skyu.atmo.xyz, el_h), 0.0).rgb;
                let g_model = clamp(lk_luma(look.dome_zenith.xyz) / max(lk_luma(z_t), 1e-9), 0.2 * skyu.atmo.w, 400.0 * skyu.atmo.w);
                let sh = normalize(skyu.atmo.xz + vec2<f32>(1e-5, 0.0));
                let r2 = vec2<f32>(0.766 * sh.x - 0.643 * sh.y, 0.643 * sh.x + 0.766 * sh.y);
                let hd = sqrt(max(1.0 - d_up.y * d_up.y, 0.0));
                let dref = vec3<f32>(r2.x * hd, d_up.y, r2.y * hd);
                let lref = lk_luma(textureSampleLevel(w_atmo_view, w_clamp, at_view_uv_r(dref, skyu.atmo.xyz, el_h), 0.0).rgb * w_atmo_g);
                let l_at = lk_luma(at);
                if (l_at > lref) {
                    let k = mix(1.0, min(g_model / max(w_atmo_g, 1e-9), 1.0), near_sun * (1.0 - ph));
                    at = at * ((lref + (l_at - lref) * k) / l_at);
                }
            }
        }
        at = at_view_color_r(w_atmo_view, w_clamp, at, d_up, skyu.atmo.xyz, gain,
                             skyu.atmo3.x, max(skyu.cloud0.z, skyu.prev_eye.w), SF_PHOTOREAL, el_h, true);
    } else {
// sf:CINEMATIC_REFLECTIONS&WAVE_OPTICS+
        at = at_view_color_r(w_atmo_view, w_clamp, at, d, skyu.atmo.xyz, gain,
                             skyu.atmo3.x, max(skyu.cloud0.z, skyu.prev_eye.w), SF_PHOTOREAL, el_h, false);
// sf:end
    }
    // (the graded dome only where the slice still blends it in: under a deck, at dusk)
    if (skyu.atmo2.y >= 0.999) {
        return w_sky_grade(at, d.y);
    }
    return w_sky_grade(mix(lk_sky_dome(d), at, skyu.atmo2.y), d.y);
}

// The sky the water mirrors off the screen takes the drawn sky's grade: without
// it the blue hour's bay mirrored the tables' raw primary blue (b/y 2.6 where the
// sky over it stood at 1.6), with a step where the screen's own sky took over.
fn w_sky_grade(c: vec3<f32>, up: f32) -> vec3<f32> {
    return sky_twilight_colour(c, up, skyu.natural.w, skyu.atmo.y, skyu.fog2.z, skyu.fog2.w);
}

// (`--natural-twilight`) The mirror as a whole takes the drawn sky's low-sun
// colour, whichever lookup it came from (the sky, a probe, a cloud or skyline
// texture): the dusk bay mirrored blue-primary light (b/y 5) no sky over it
// stood at. Warm and white light is under the grade's threshold and unchanged.
fn w_mirror_grade(c: vec3<f32>) -> vec3<f32> {
    return sky_twilight_colour(c, 1.0, skyu.natural.w, skyu.atmo.y, 0.0, 0.0);
}

@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(1) var lk_shadow_map: texture_depth_2d_array;
@group(1) @binding(2) var lk_shadow_cmp: sampler_comparison;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    // the undisplaced point the field and the spectrum are read at
    @location(1) base: vec2<f32>,
    // the atmosphere table's gain (constant over a frame), made per vertex, not per pixel
    @location(2) @interpolate(flat) atmo_g: f32,
    // cascades 0 and 1's slope read at the vertex at its spacing's mip
    // (xy cascade 0, zw cascade 1): the swell's tilt where the pixel no longer resolves it
    @location(3) wv_far: vec4<f32>,
};

// this fragment's vertex-read far slope (`wv_vertex_slope`); 0 for the surf strip
var<private> wv_far_slope: vec4<f32> = vec4<f32>(0.0);

// cascades 0 and 1's slope at an undisplaced point, times each
// place's amplitude (r2b: level 0; cascade 1 only where the vertex spacing still
// resolves it, under 8 of its texels).
fn wv_vertex_slope(base: vec2<f32>, spacing: f32) -> vec4<f32> {
    let amp = wg_cascade_amp(base.x);
    let s0 = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(base, 0u), 0u, 0.0).xy * amp.x;
    let k1 = 1.0 - smoothstep(1.0, 3.0, wv_lod(spacing, 1u));
    var s1 = vec2<f32>(0.0);
    if (k1 > 0.0) {
        s1 = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(base, 1u), 1u, 0.0).xy * amp.y * k1;
    }
    return vec4<f32>(s0, s1);
}

// the gain this fragment uses (`w_atmo_dome`)
var<private> w_atmo_g: f32 = 0.0;
// this fragment's pixel (w_shade sets it; the reflection march's dither)
var<private> w_frag_px: vec2<f32> = vec2<f32>(0.0);

// (`--spectral-sky`) Matches `sky_volume.wgsl::at_sp_twi_lift` 1:1 so Bay reflections track twilight sky exposure.
fn at_sp_twi_lift(sun_y: f32) -> f32 {
    let civ = (1.0 - smoothstep(-0.008, 0.025, sun_y)) * smoothstep(-0.175, -0.095, sun_y);
    let deep = (1.0 - smoothstep(-0.080, -0.048, sun_y)) * smoothstep(-0.155, -0.092, sun_y);
    return 1.0 + 0.92 * civ + 0.62 * deep;
}

// the table's gain so its zenith matches the drawn one (sky_volume.wgsl `vol_atmo_gain`)
fn w_atmo_gain() -> f32 {
    if (skyu.atmo2.x < 0.5 || skyu.atmo2.y <= 0.0) {
        return 0.0;
    }
    let spec_on = at_spectral_sky_on(skyu.atmo_g.w);
    var zl = sqrt(lk_luma(lk_sky_dome(vec3<f32>(0.0, 1.0, 0.0))) * lk_luma(look.dome_zenith.xyz));
    if (spec_on) {
        zl = zl * at_sp_twi_lift(skyu.atmo.y);
    }
    let el_h = at_horizon_dip_eye(skyu.eye.y, skyu.atmo_g.w);
    let z = textureSampleLevel(w_atmo_view, w_clamp, at_view_uv_r(vec3<f32>(0.0, 1.0, 0.0), skyu.atmo.xyz, el_h), 0.0).rgb;
    let g = zl / max(lk_luma(z), 1e-9);
    return select(g, clamp(g, 0.2 * skyu.atmo.w, 900.0 * skyu.atmo.w), spec_on);
}

// The shore field at a world point: x signed distance (m), y beach weight.
// Texel centres at origin + step * i, as the bake places them.
fn w_field_at(xz: vec2<f32>) -> vec2<f32> {
    let dims = vec2<f32>(textureDimensions(w_field, 0));
    let t = (xz - wu.field.xy) / wu.field.zw * (dims - 1.0);
    return textureSampleLevel(w_field, w_clamp, (t + 0.5) / dims, 0.0).xy;
}

fn w_casc_uv(xz: vec2<f32>, c: u32) -> vec2<f32> {
    return xz / wu.sizes[c] + vec2<f32>(0.5 / 256.0);
}

// The shoreward direction (down the field's gradient) and the along-shore
// coordinate (the world axis most nearly parallel to the shore), as
// ocean-open-sea.js derives them for the surf.
fn w_shore_frame(xz: vec2<f32>) -> vec3<f32> {
    let step = wu.field.zw / vec2<f32>(textureDimensions(w_field, 0) - vec2<u32>(1u, 1u));
    let gx = w_field_at(xz + vec2<f32>(step.x, 0.0)).x - w_field_at(xz - vec2<f32>(step.x, 0.0)).x;
    let gz = w_field_at(xz + vec2<f32>(0.0, step.y)).x - w_field_at(xz - vec2<f32>(0.0, step.y)).x;
    let shoreward = normalize(-vec2<f32>(gx, gz) + vec2<f32>(1e-5, 0.0));
    let along = select(xz.x, xz.y, abs(shoreward.x) > abs(shoreward.y));
    return vec3<f32>(shoreward, along);
}

// `seaDetailSample` (ocean-sea-detail.js, tidewater SeaDetail.js): x rough
// (short-wave slope multiplier), y gust, z slick, w streak.
fn w_sea_detail(xz: vec2<f32>, t: f32) -> vec4<f32> {
    let w = WS_WIND_DIR;
    let p = xz - w * (t * WS_WIND * 0.7);
    let g1 = textureSampleLevel(w_detail, w_repeat, p / 620.0, 0.0).x;
    let g2 = textureSampleLevel(w_detail, w_repeat, p / 230.0 + vec2<f32>(t * 0.0009, 0.37), 0.0).y;
    let gust = clamp((g1 * 0.62 + g2 * 0.38 - 0.5) * 2.4 + 0.5, 0.0, 1.0);
    let along = dot(xz, w);
    let across = dot(xz, vec2<f32>(-w.y, w.x)) + (g2 - 0.5) * 26.0;
    let sl = textureSampleLevel(w_detail, w_repeat, vec2<f32>(along / 1100.0, across / 70.0), 0.0).z;
    let calm = wg_smooth(13.0, 4.0, WS_WIND);
    let slick = wg_smooth(0.64, 0.76, sl) * (1.0 - gust * 0.8) * calm;
    let st = textureSampleLevel(w_detail, w_repeat, vec2<f32>(along / 380.0, across / 11.0) + vec2<f32>(0.13, 0.71), 0.0).w;
    let brk = textureSampleLevel(w_detail, w_repeat, vec2<f32>(along / 140.0, across / 40.0) + vec2<f32>(0.51, 0.29), 0.0).x;
    let fresh = wg_smooth(6.0, 12.0, WS_WIND);
    let streak = wg_smooth(0.68, 0.82, st) * wg_smooth(0.4, 0.62, brk) * fresh * 0.3;
    let rough = mix(0.5, 1.5, gust) * (1.0 - slick * 0.8) * (1.0 - streak / 0.3 * 0.45);
    return vec4<f32>(rough, gust, slick, streak);
}

// the Pacific's groundswell as three long-crested trains from the
// west-northwest (165-260 m, together about 1.6 m significant height), under
// the FFT's wind sea: the long parallel ridges that set the open ocean apart
// from the bay. Weighted out inside the Golden Gate and inside a beach's surf
// zone (the surf model carries the swell there). Returns (height, d/dx, d/dz).
fn w_swell(p: vec2<f32>, t: f32, signed: f32, beach: f32) -> vec3<f32> {
    let w = wg_ocean(p.x) * (1.0 - beach * (1.0 - wg_smooth(150.0, 450.0, signed))) * wu.wv_misc.y; // 0 when the spectrum carries the swell
    if (w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let dirs = array<vec2<f32>, 3>(vec2<f32>(0.970, 0.243), vec2<f32>(0.940, 0.342), vec2<f32>(0.995, 0.100));
    let lams = vec3<f32>(210.0, 165.0, 260.0);
    let amps = vec3<f32>(0.8, 0.5, 0.6); // (Hs about 2.5 m, the swell a reader sees)
    let phs = vec3<f32>(0.0, 2.1, 4.4);
    var o = vec3<f32>(0.0);
    for (var i = 0; i < 3; i = i + 1) {
        let k = 6.2832 / lams[i];
        let om = sqrt(9.81 * k);
        let a = dot(p, dirs[i]) * k - om * t + phs[i] + 0.6 * sin(dot(p, vec2<f32>(-dirs[i].y, dirs[i].x)) * 0.004 + f32(i));
        o = o + vec3<f32>(amps[i] * sin(a), amps[i] * k * cos(a) * dirs[i].x, amps[i] * k * cos(a) * dirs[i].y);
    }
    return o * w;
}

// a hash of a world cell and a step, 0..1.
fn w_hash(c: vec2<f32>, k: f32) -> f32 {
    let a = bitcast<u32>(i32(c.x)) * 73856093u;
    let b = bitcast<u32>(i32(c.y)) * 19349663u;
    let d = bitcast<u32>(i32(k)) * 83492791u;
    return sky_hash1(a ^ b ^ d);
}

// ---- water r2 (water.rs FEAT_GLINT, FEAT_SHORE, FEAT_FOAM_LIT, FEAT_WIND) ----

// (iteration 3) this fragment's world step per pixel in x and y (dpdx, dpdy of world.xz), set by w_shade
var<private> w_wdx: vec2<f32> = vec2<f32>(0.0);
var<private> w_wdy: vec2<f32> = vec2<f32>(0.0);
// This fragment's footprint across and along its own view ray (m), set by w_shade.
var<private> w_fp_lat: f32 = 0.0;
var<private> w_fp_along: f32 = 0.0;
// (diagnostics) the body's downwelling light: sun part, sky part, shadow (EO_WATER_DEBUG=10)
var<private> w_dbg_ed: vec3<f32> = vec3<f32>(0.0);
// (diagnostics, EO_WATER_DEBUG=17) the obstacle foam: its cover, the band's weight, the wave height there (m)
var<private> w_dbg_obs: vec3<f32> = vec3<f32>(0.0, 0.0, -1.0);
// (diagnostics, EO_WATER_DEBUG=16) the surf here: its fresh whitewater, its bore, its offshore amplitude scale
var<private> w_dbg_surf: vec3<f32> = vec3<f32>(0.0);
// (diagnostics, EO_WATER_DEBUG=14) the projected reflection's facet-weighted cover, and whether the flat mirror found a source
var<private> w_dbg_ppr: vec2<f32> = vec2<f32>(0.0);
// (`FEAT_FOAM_LACE`) two-layer photoreal ocean foam state for the active fragment:
// w_fm: (thick, height, subsurface plume, micro-fizz); w_fm_frame: (dir.x, dir.y, stretch, scale_m)
var<private> w_fm: vec4<f32> = vec4<f32>(0.0, 0.5, 0.0, 0.5);
var<private> w_fm_frame: vec4<f32> = vec4<f32>(1.0, 0.0, 1.0, 11.0);
var<private> w_fm_speed: f32 = 0.0;
var<private> w_lace_fm: vec4<f32> = vec4<f32>(0.0);

// (glint) the sun's disc: pi (0.2667 deg)^2 sr.
const WO_SUN_SR: f32 = AT_SUN_SR;
// (glint) the facets that flash the sun, per square metre: the short
// gravity-capillary wavelets of a few centimetres that carry most of the
// unresolved slope (Cox and Munk's slopes are mostly in waves of 2-30 cm;
// the ripples under the 1.7 cm phase-speed minimum are too small to hold the
// sun's disc in one facet), one facet per 5 cm square.
const WS_GLINT_FACETS: f32 = 400.0;
// (glint) no pixel of glint brighter than this on the display (the
// exposure's scale): the core of a glitter path is blinding white well under
// it, and a brighter single pixel only fed the bloom and the temporal resolve a firefly.
// (3, not 24: the temporal resolve reads its history through a 5-tap
// Catmull-Rom whose negative lobes, under a 24x highlight, left a black pixel
// beside each sparkle; at 3x display white the sparkle still clips to white)
const WS_GLINT_DISPLAY_MAX: f32 = 3.0;
// (shore) how far into the field's land the open sea draws at a wall, a pier
// or a rocky shore (m, negative landward; `water.rs` MASK_M is the earlier 4 m)
const WS_WALL_REACH_M: f32 = -40.0;
// (shore) the least column under open water off a wall, a pier or a rocky
// shore (m): what the survey raster holds there (a pier's deck smeared into
// the seabed, the carpet pressed 2 m down) is no bottom the eye can see. The
// city's seawall and piers front water several metres deep (the Port of San
// Francisco's seawall stands on a rock dike in the bay mud); under 10 m of
// the bay (diffuse attenuation about 0.25 / m in the green, more in the red
// and blue; eo-water optics.rs `fill_rate_spectral`) the bottom sends back
// under 1 % of its light, as under the open water round it.
const WS_WALL_FLOOR_M: f32 = 10.0;

// a Poisson draw of mean lam from two uniforms (by its CDF under 12, the
// normal approximation over).
fn w_poisson(lam: f32, u: f32, u2: f32) -> f32 {
    if (lam > 12.0) {
        let g = sqrt(-2.0 * log(max(u, 1e-7))) * cos(6.2831853 * u2);
        return max(lam + sqrt(lam) * g, 0.0);
    }
    var p = exp(-lam);
    var cdf = p;
    var k = 0.0;
    for (var i = 1; i < 40; i = i + 1) {
        if (u <= cdf) {
            break;
        }
        p = p * lam / f32(i);
        cdf = cdf + p;
        k = f32(i);
    }
    return k;
}

// (glint) how many of the facets in this pixel mirror the sun, over how many
// are expected (Zirr and Kaplanyan 2016, "Real-time rendering of procedural
// multiscale materials": a stochastic count of the microfacets that reflect
// the light into the pixel). `dens` is the expected glinting facets per
// square metre (the facet density x the probability that a facet's normal
// falls in the sun's disc). The pixel's sea is cut into world cells of its
// footprint (about 1.5 pixels, so the temporal jitter keeps a cell; along
// the view they stretch by the footprint's own ratio, in powers of two), at
// the two power-of-two sizes round it, blended: each cell draws a Poisson
// count of its expected facets. Near the eye a pixel holds a fraction of one
// glint (rare, brilliant sparkles); a kilometre off it holds hundreds (a
// sheen with a little grain); the path's sides, where the slope distribution
// thins, thin into scattered sparkles by themselves. Mean 1 everywhere.
fn w_glints(p: vec2<f32>, ea: vec2<f32>, lat: f32, along: f32, dens: f32, t: f32) -> f32 {
    // Orient the cells along the sun path so panning does not reseed them.
    let ec = vec2<f32>(-ea.y, ea.x);
    let q = vec2<f32>(dot(p, ec), dot(p, ea));
    let lv = log2(max(lat * 1.5, 2e-3) / 2e-3);
    let l0 = floor(lv);
    let fl = lv - l0;
    let asp = exp2(clamp(round(log2(max(along / max(lat, 1e-5), 1.0))), 0.0, 9.0));
    // (a glint lasts about a tenth of a second: the ripples turn their facets through it)
    let step = floor(t * 10.0);
    var m = 0.0;
    for (var i = 0; i < 2; i = i + 1) {
        let lev = l0 + f32(i);
        let s = 2e-3 * exp2(lev);
        let cs = vec2<f32>(s, s * asp);
        let cell = floor(q / cs);
        let lam = max(dens * cs.x * cs.y, 1e-7);
        let h1 = w_hash(cell, step * 7.0 + 131.0 * lev);
        let h2 = w_hash(cell + vec2<f32>(17.0, 3.0), step * 7.0 + 131.0 * lev + 57.0);
        m = m + select(1.0 - fl, fl, i == 1) * w_poisson(lam, h1, h2) / lam;
    }
    return m;
}

// the direction the wind sea runs here (eo-water waves.rs BAY_DIR, 10 deg
// south of east through the Gate; PACIFIC_DIR, 40 deg, off Ocean Beach)
fn w_sea_wind_dir(x: f32) -> vec2<f32> {
    return normalize(mix(vec2<f32>(0.98481, 0.17365), vec2<f32>(0.76604, 0.64279), wg_ocean(x)));
}

// (`FEAT_FOAM_LACE`, `--no-water-foam-lace`) fixed regional flow axis (27 deg S of E, midpoint of
// Bay 10 deg and Pacific 40 deg) so world-space UV projection never rotates large 10 km coordinates
// by spatially-varying quantized shore-field or wind-ramp vectors.
const W_FOAM_WIND_AX: vec2<f32> = vec2<f32>(0.8910065, 0.4539905);
const W_FOAM_SURF_AX: vec2<f32> = vec2<f32>(0.9659258, 0.2588190);

// (`FEAT_FOAM_LACE`, `--no-water-foam-lace`) dual-scale anti-tiled, hardware-mipmapped sample of the
// fluid-advected ocean foam atlas in a spatially-constant orthonormal frame (`dir` MUST be constant
// per call site, elongation `stretch`, drift `speed`, tile `scale_m`).
// Returns (network, height, plume, fizz), each in 0..1.
fn w_foam_atlas_eval(p: vec2<f32>, dir: vec2<f32>, stretch: f32, speed: f32, t: f32, scale_m: f32) -> vec4<f32> {
    let perp = vec2<f32>(-dir.y, dir.x);
    let inv_s = 1.0 / max(stretch, 1e-3);
    let q = vec2<f32>(dot(p, dir) * inv_s, dot(p, perp));
    let qdx = vec2<f32>(dot(w_wdx, dir) * inv_s, dot(w_wdx, perp));
    let qdy = vec2<f32>(dot(w_wdy, dir) * inv_s, dot(w_wdy, perp));
    // Gentle large-scale eddy domain warp breaks straight translation and hides tile periodicity.
    let wtap = textureSampleLevel(w_detail, w_repeat, q / 36.0 - vec2<f32>(t * 0.005, t * 0.002), 0.0);
    let qw = q + (wtap.xy - vec2<f32>(0.5)) * 2.0;
    let inv_a = 1.0 / scale_m;
    let uv_a = (qw - vec2<f32>(t * speed * inv_s, 0.0)) * inv_a;
    let s_a = textureSampleGrad(w_foam_atlas, w_repeat, uv_a, 0, qdx * inv_a, qdy * inv_a);
    // Secondary rotated incommensurate scale (37 deg, 0.47x, differential shear drift).
    let ca = 0.7986355;
    let sa = 0.6018150;
    let inv_b = 1.0 / (scale_m * 0.47);
    let qb = qw - vec2<f32>(t * speed * 0.78 * inv_s, t * speed * 0.14);
    let uv_b = vec2<f32>(qb.x * ca - qb.y * sa, qb.x * sa + qb.y * ca) * inv_b + vec2<f32>(0.37, 0.71);
    let dx_b = vec2<f32>(qdx.x * ca - qdx.y * sa, qdx.x * sa + qdx.y * ca) * inv_b;
    let dy_b = vec2<f32>(qdy.x * ca - qdy.y * sa, qdy.x * sa + qdy.y * ca) * inv_b;
    let s_b = textureSampleGrad(w_foam_atlas, w_repeat, uv_b, 0, dx_b, dy_b);
    // Preserve the connected sweeping macro foam bridges & rounded pools in `s_a` while letting
    // rotated secondary `s_b` carve organic secondary pinholes and contribute delicate cross-veins
    // (never multiplying `s_a * s_b` which chops continuous curved ridges into isolated scraps!).
    let net_carved = clamp(s_a.x - 0.16 * (1.0 - s_b.x) + 0.14 * s_b.x * s_a.z, 0.0, 1.0);
    let net_vein = max(net_carved, s_b.x * mix(0.24, 0.72, s_a.z));
    let net = clamp(mix(net_carved, net_vein, 0.34), 0.0, 1.0);
    let h = clamp(s_a.y * 0.68 + s_b.y * 0.42, 0.0, 1.0);
    let plume = clamp(s_a.z * 0.78 + s_b.z * 0.32, 0.0, 1.0);
    let fizz = clamp(s_a.w * 0.45 + s_b.w * 0.55, 0.0, 1.0);
    return vec4<f32>(net, h, plume, fizz);
}

// (`FEAT_FOAM_LACE`) dual-ramp surface foam dissolution:
// x = combined coverage (dense frothy core + translucent wispy gossamer veil & bubble fringe),
// y = dense frothy core weight (drives opaque 3D cauliflower thickness vs translucent gossamer veil).
fn w_foam_dual(net: f32, fizz: f32, cov: f32, near: f32, ew_near: f32) -> vec2<f32> {
    let thr = 1.0 - cov;
    let frayed = net + (fizz - 0.5) * 0.16 * near;
    let ew = mix(0.16, ew_near, near);
    let core = wg_smooth(thr - ew, thr + ew, frayed);
    let veil_in = net + (fizz - 0.5) * 0.24 * near;
    let veil = wg_smooth(thr - 0.32, thr + 0.04, veil_in) * mix(0.22, 0.38, near) * wg_smooth(0.02, 0.22, cov);
    let comb = max(core, veil);
    return vec2<f32>(mix(cov, comb, near), mix(cov * 0.72, core, near));
}

// (`FEAT_FOAM_LACE`) world-space (dh/dx, dh/dz) gradient of the 3D foam mound height
// for crisp sunlit ridges and cool sky-shaded crevices; visible across top-down aerial & grazing ranges.
fn w_foam_relief_grad(p: vec2<f32>, t: f32, h0: f32) -> vec2<f32> {
    let vis = 1.0 - wg_smooth(0.30, 2.2, w_fp_lat);
    if (vis <= 0.002) {
        return vec2<f32>(0.0);
    }
    let dir = w_fm_frame.xy;
    let perp = vec2<f32>(-dir.y, dir.x);
    let inv_s = 1.0 / max(w_fm_frame.z, 1e-3);
    let scale_m = w_fm_frame.w;
    let eps = clamp(max(w_fp_lat * 1.15, 0.14), 0.14, 0.90);
    let q = vec2<f32>(dot(p, dir) * inv_s, dot(p, perp));
    let qdx = vec2<f32>(dot(w_wdx, dir) * inv_s, dot(w_wdx, perp));
    let qdy = vec2<f32>(dot(w_wdy, dir) * inv_s, dot(w_wdy, perp));
    let wtap = textureSampleLevel(w_detail, w_repeat, q / 36.0 - vec2<f32>(t * 0.005, t * 0.002), 0.0);
    let qw = q + (wtap.xy - vec2<f32>(0.5)) * 2.0;
    let inv_a = 1.0 / scale_m;
    let uv_a = (qw - vec2<f32>(t * w_fm_speed * inv_s, 0.0)) * inv_a;
    let ex_q = vec2<f32>(dir.x * inv_s, perp.x) * eps;
    let ez_q = vec2<f32>(dir.y * inv_s, perp.y) * eps;
    let ca = 0.7986355;
    let sa = 0.6018150;
    let inv_b = 1.0 / (scale_m * 0.47);
    let qb = qw - vec2<f32>(t * w_fm_speed * 0.78 * inv_s, t * w_fm_speed * 0.14);
    let uv_b = vec2<f32>(qb.x * ca - qb.y * sa, qb.x * sa + qb.y * ca) * inv_b + vec2<f32>(0.37, 0.71);
    let dx_b = vec2<f32>(qdx.x * ca - qdx.y * sa, qdx.x * sa + qdx.y * ca) * inv_b;
    let dy_b = vec2<f32>(qdy.x * ca - qdy.y * sa, qdy.x * sa + qdy.y * ca) * inv_b;
    let ex_b = vec2<f32>(ex_q.x * ca - ex_q.y * sa, ex_q.x * sa + ex_q.y * ca) * inv_b;
    let ez_b = vec2<f32>(ez_q.x * ca - ez_q.y * sa, ez_q.x * sa + ez_q.y * ca) * inv_b;
    let hx = clamp(
        textureSampleGrad(w_foam_atlas, w_repeat, uv_a + ex_q * inv_a, 0, qdx * inv_a, qdy * inv_a).y * 0.68
        + textureSampleGrad(w_foam_atlas, w_repeat, uv_b + ex_b, 0, dx_b, dy_b).y * 0.42,
        0.0, 1.0
    );
    let hz = clamp(
        textureSampleGrad(w_foam_atlas, w_repeat, uv_a + ez_q * inv_a, 0, qdx * inv_a, qdy * inv_a).y * 0.68
        + textureSampleGrad(w_foam_atlas, w_repeat, uv_b + ez_b, 0, dx_b, dy_b).y * 0.42,
        0.0, 1.0
    );
    return clamp(vec2<f32>(hx - h0, hz - h0) / eps * 1.15, vec2<f32>(-2.4), vec2<f32>(2.4)) * vis;
}

// (foam lit) the foam's own texture at a world point, about 0.2 to 0.8:
// patches of two octaves of gradient noise (1.6 m and 0.55 m) drawn out
// two and a half to one along the wind (an aging whitecap's foam is combed
// into streaks downwind), drifting with it, under 0.32 m bubble cells whose
// middles open first (aged foam is a raft with holes in it, Monahan and
// Woolf's stage B). `near` fades it to its mean (0.5) where a pixel spans it.
// (water r2b: the earlier cell-wall lace thresholded into a net of thin bright
// lines, read as crackle, not foam)
fn w_foam_tex(p: vec2<f32>, t: f32, near: f32) -> f32 {
    if (near <= 0.0) {
        return 0.5;
    }
    if (wv_feat(8192u)) {
        // (`FEAT_FOAM_LACE`) mipmapped fluid-advected foam atlas replaces 3D Perlin + Voronoi cells
        let fm = w_foam_atlas_eval(p, W_FOAM_WIND_AX, 1.55, 0.28, t, 8.5);
        let v = clamp(0.14 + 0.72 * (fm.x + (fm.w - 0.5) * 0.14), 0.12, 0.86);
        w_fm.y = mix(w_fm.y, fm.y, 0.65 * near);
        w_fm.w = mix(w_fm.w, fm.w, 0.65 * near);
        return mix(0.5, v, near);
    }
    let wd = w_sea_wind_dir(p.x);
    let q = vec2<f32>(dot(p, wd), dot(p, vec2<f32>(-wd.y, wd.x)));
    let qa = vec2<f32>(q.x / 2.5 - t * 0.06, q.y);
    let n1 = mx_noise(vec3<f32>(qa / 1.6, t * 0.02));
    let n2 = mx_noise(vec3<f32>(qa / 0.55 + vec2<f32>(3.1, 7.7), t * 0.05 + 1.3));
    let blob = clamp(0.5 + 0.7 * (n1 * 0.68 + n2 * 0.32), 0.0, 1.0);
    var holes = 0.5;
    let k2 = wg_smooth(0.12, 0.03, w_fp_lat);
    if (k2 > 0.0) {
        let e = clamp(w_cells(p / 0.32, t * 1.4, 67.0) * 2.0, 0.0, 1.0);
        holes = mix(0.5, e * (2.0 - e), k2); // (rounded: no crease on the cell walls)
    }
    return mix(0.5, blob * 0.82 + (1.0 - holes) * 0.18, near);
}

// sf:WAVE_OPTICS+
// Filter the two simulated coverages together in cascade texels. Bilinear
// samples 3/4 of a cell apart share support even at grazing angles.
fn w_wind_foam(center: vec4f, uv: vec2f, c: u32, wind: vec2f, x: f32, gust: f32) -> f32 {
    var local_foam = center;
    if (wg_gg2(32u) && c > 0u) {
        let step_uv = wind * (0.75 / f32(textureDimensions(w_deriv, 0).x));
        let recent = textureSampleLevel(w_deriv, w_repeat, uv - step_uv, c, 0.0).zw;
        let older = textureSampleLevel(w_deriv, w_repeat, uv - 2.0 * step_uv, c, 0.0).zw;
        local_foam = vec4f(center.xy, wf_drift(center.zw, recent, older));
    }
    return wv_foam(local_foam, x, gust);
}
// sf:end

// A breaking texel spans many bubbles. Use its density to feed broken
// lines across the wind and finer threads behind them. Leave openings in
// both the surface and the plume, so they expose the same moving water.
fn w_crest_film(base: vec2f, t: f32, raw: f32, fine: f32, weight: f32) -> f32 {
    let across = vec2f(-W_FOAM_WIND_AX.y, W_FOAM_WIND_AX.x);
    let axes = mat2x2f(vec2f(W_FOAM_WIND_AX.x, across.x), vec2f(W_FOAM_WIND_AX.y, across.y));
    let q = axes * base - vec2f(0.32 * t, 0.0);
    let dx = axes * w_wdx;
    let dy = axes * w_wdy;
    let curl = textureSampleGrad(w_foam_atlas, w_repeat, q * 0.23, 0, dx * 0.23, dy * 0.23);
    let front_scale = vec2f(1.15, 0.24);
    let front_uv = (q + (curl.gb - vec2f(0.5)) * 0.19) * front_scale;
    let front = textureSampleGrad(w_foam_atlas, w_repeat, front_uv, 0, dx * front_scale, dy * front_scale);
    let trail_scale = vec2f(0.83, 1.72);
    let trail_uv = (q + (front.gb - vec2f(0.5)) * 0.035 + vec2f(0.043 * t, 0.0)) * trail_scale;
    let trail = textureSampleGrad(w_foam_atlas, w_repeat, trail_uv, 0, dx * trail_scale, dy * trail_scale);

    // A thick breaker can approach full coverage locally. Residual foam
    // only survives where the surface flow concentrates it into strands.
    let density = raw * (1.0 + 1.8 * clamp(fine, -0.25, 0.25));
    let mass = 1.0 - exp(-1.35 * density);
    let net = dot(vec3f(front.r, trail.r, curl.r), vec3f(0.54, 0.33, 0.13));
    let threshold = 0.92 - 0.47 * mass;
    let core = wg_smooth(threshold - 0.09, threshold + 0.09, net);
    let fringe = wg_smooth(threshold - 0.28, threshold, net);
    let cover = mass * (0.80 * core + 0.20 * fringe);
    let thickness = cover * (0.42 + 0.48 * front.g);
    let plume = mass * (0.07 + 0.26 * front.b) * fringe;
    w_fm = mix(w_fm, vec4f(thickness, front.g, plume, trail.a), weight);
    w_fm_frame = vec4f(W_FOAM_WIND_AX, 2.25, 15.5);
    w_fm_speed = 0.32;
    return cover;
}

// (foam lit) a whitecap from the cascades' foam `raw` (1 fresh, fading as it
// ages) and the fine chop under it: each crest its own size (a random scale
// per 9 m x 6 m cell along the wind), broken along the crest into the few
// metres where it actually spills (a crest's foam line from the cascades
// is the whole crest; a whitecap is a stretch of it), then the
// coverage-threshold dissolve of the foam texture: a dense fresh core, the
// aging foam patches and streaks with holes that thin until they are gone,
// with a soft edge. Far off (the patches under a pixel) the expected cover.
// Returns the foam's coverage of the pixel.
fn w_whitecap(raw: f32, fine: f32, p: vec2<f32>, t: f32, gust: f32, far: f32) -> f32 {
    if (wv_feat(8192u)) {
        // (`FEAT_FOAM_LACE`) smooth, continuous wind-aligned crest modulation (no hard 9m x 6m
        // cell-grid seams!) + two-layer Stage-A subsurface aerated plume beneath crisp Stage-B
        // wind-sheared fluid-advected foam streaks, rounded dark windows & gossamer filaments.
        if (raw <= 0.002) {
            return 0.0;
        }
        let perp = vec2<f32>(-W_FOAM_WIND_AX.y, W_FOAM_WIND_AX.x);
        let q = vec2<f32>(dot(p, W_FOAM_WIND_AX), dot(p, perp));
        let d_mod = textureSampleLevel(w_detail, w_repeat, vec2<f32>(q.x / 54.0, q.y / 32.0) + vec2<f32>(0.17, 0.43) - vec2<f32>(t * 0.004, 0.0), 0.0);
        let d_sp = textureSampleLevel(w_detail, w_repeat, vec2<f32>(q.x / 22.0, q.y / 14.0) + vec2<f32>(0.61, 0.19) - vec2<f32>(t * 0.008, 0.0), 0.0);
        let size = 0.55 + 0.90 * d_mod.x;
        let spill = wg_smooth(0.24, 0.68, d_sp.y * 0.65 + d_mod.z * 0.35);
// sf:WAVE_OPTICS+
        // The FFT injects a fractional area, including residual foam advected
        // from earlier crests. Overlapping bubble layers cover the still-open
        // fraction. A fixed gain and clamp make a single texel fully white.
        let density = raw * size * (1.0 + 1.8 * clamp(fine, -0.25, 0.25)) * spill;
        let c = 1.0 - exp(-density);
// sf:WAVE_OPTICS-
        let c = clamp(raw * size * (1.0 + 1.8 * clamp(fine, -0.25, 0.25)) * 2.75, 0.0, 1.0) * spill;
// sf:end
        if (c <= 0.004) {
            return 0.0;
        }
// sf:WAVE_OPTICS+
        // Measure both pixel axes in the same stretched frame as the foam atlas.
        // A grazing pixel may span several cells even when it is narrow laterally.
        let dx = vec2<f32>(dot(w_wdx, W_FOAM_WIND_AX) / 2.25, dot(w_wdx, perp));
        let dy = vec2<f32>(dot(w_wdy, W_FOAM_WIND_AX) / 2.25, dot(w_wdy, perp));
        let near = 1.0 - wg_smooth(0.15, 0.60, max(length(dx), length(dy)));
// sf:WAVE_OPTICS-
        let near = 1.0 - wg_smooth(0.28, 1.6, w_fp_lat);
// sf:end
        let fm = w_foam_atlas_eval(p, W_FOAM_WIND_AX, 2.25, 0.32, t, 15.5);
        // Trim stray isolated bright white confetti ticks while keeping cohesive wind-sheared streaks & gossamer tails.
        let c_surf = c * wg_smooth(0.10, 0.30, c);
        if (c_surf <= 0.004) {
            return 0.0;
        }
        let ew_n = mix(0.155, 0.078, wg_smooth(0.12, 0.48, c_surf));
        let du = w_foam_dual(fm.x, fm.w, c_surf, near, ew_n);
        let far_k = max(far * wg_smooth(0.30, 1.6, w_fp_lat), 1.0 - near);
        var cov = mix(du.x, c_surf, far_k);
        let thr = 1.0 - c_surf;
        let thick_gate = wg_smooth(0.10, 0.36, c_surf);
        var thick = mix(du.y * wg_smooth(thr + 0.02, thr + 0.36, fm.x) * (0.42 + 0.58 * fm.y), c_surf * 0.70, far_k) * thick_gate;
        // Turbulent submerged Stage-A bubble cloud trailing/haloing real breaking whitecaps (zero detached mint pills!).
        var plume = wg_smooth(0.14, 0.62, c) * pow(fm.z, 1.25) * 0.68 * mix(0.65, 1.0, near);
        if (wv_feat(16384u)) {
            // (`FEAT_AERIAL_OCEAN`) At aerial pixel footprints (> 0.3 m), average sub-pixel crest foam
            // softly into frothy aqua-rimmed foam wakes instead of stark chalk-white rice grains.
            let ae_fp = wg_smooth(0.28, 1.35, w_fp_lat);
            let ae_cov = c_surf * mix(0.72, 0.40, ae_fp) * (0.55 + 0.45 * fm.x);
            cov = mix(du.x, ae_cov, far_k);
            thick = mix(du.y * wg_smooth(thr + 0.02, thr + 0.36, fm.x) * (0.42 + 0.58 * fm.y), ae_cov * 0.58, far_k) * thick_gate;
            plume = wg_smooth(0.10, 0.56, c) * pow(fm.z, 1.15) * mix(0.68, 0.88, ae_fp);
        }
// sf:WAVE_OPTICS+
        // Distribute sparse foam across the resolved network. Thresholding
        // alone can turn an isolated high atlas sample into an opaque patch.
        // Dense breakers retain the existing sharp core and translucent edges.
        let strands = 1.0 + (1.0 - c_surf) * (2.0 * fm.x - 1.0) * near;
        let dense = wg_smooth(0.25, 0.80, c_surf);
        cov = mix(c_surf * strands, cov, dense);
        thick *= dense;
// sf:end
        w_fm = vec4<f32>(max(w_fm.x, thick), fm.y, max(w_fm.z, plume), fm.w);
        w_fm_frame = vec4<f32>(W_FOAM_WIND_AX.x, W_FOAM_WIND_AX.y, 2.25, 15.5);
        w_fm_speed = 0.32;
        return cov;
    }
    let wd = w_sea_wind_dir(p.x);
    let q = vec2<f32>(dot(p, wd), dot(p, vec2<f32>(-wd.y, wd.x)));
    let size = 0.5 + 0.9 * w_hash(floor(q / vec2<f32>(9.0, 6.0)), 41.0);
    // (the spilling stretches: a mask of noise about 5 m along the crest (across
    // the wind) and 2 m across it, applied over the saturated crest so a crest's
    // foam breaks into stretches; half the crest spills, each stretch twice as dense)
    let spill = wg_smooth(0.38, 0.72, 0.5 + 0.75 * mx_noise(vec3<f32>(q.x / 1.8, q.y / 4.5, 5.0 + t * 0.03)));
    // (the cascades' foam stands at about 0.55 on a fresh crest: a solid core there; aged foam a few tenths of that, patches)
    let c = clamp(raw * size * (1.0 + 2.0 * clamp(fine, -0.25, 0.25)) * 2.6, 0.0, 1.0) * spill;
    if (c <= 0.004) {
        return 0.0;
    }
    let near = 1.0 - wg_smooth(0.15, 0.6, w_fp_lat);
    // (the texture spread over 0..1, so a cover c leaves about c of the area foam)
    let tex = clamp((w_foam_tex(p, t, near) - 0.2) / 0.6, 0.0, 1.0);
    let thr = 1.0 - c;
    let w = mix(0.3, 0.16, near);
    let a = wg_smooth(thr - w, thr + w, tex);
    // the visible cover where the texture is resolved; its mean where it is not
    // (and where the foam's own texels are not, unless a pixel is still narrow
    // across the view: at a grazing view the footprint is long only along the
    // view, and the mean drew each crest's foam as a solid white pill)
    return mix(a, c, max(far * wg_smooth(0.2, 1.2, w_fp_lat), 1.0 - near));
}

// (wind texture) the Golden Gate's tidal current: the jet through the
// narrows (about 1.6 km wide at the bridge) on the strait's axis, from 2-5 km
// inside the bay to 3-7 km out past the bridge, its edges wandering. The ebb
// there runs at 4-5 knots (2-2.5 m/s, NOAA's tidal current predictions for
// the Golden Gate); wind waves running against it steepen and break, so the
// jet reads as rougher water with current lines along it. Returns (mask,
// rip lines), each 0..1.
fn w_tidal(p: vec2<f32>, t: f32) -> vec2<f32> {
    // mid-span of the Golden Gate Bridge (game m) and the strait's seaward axis (heading 255 deg)
    let o = vec2<f32>(-6478.0, -5791.0);
    let ax = vec2<f32>(-0.966, 0.259);
    let d = p * wu.bay.w - o;
    let along = dot(d, ax);
    // Outside the jet, or at slack water, its cross-stream position is immaterial.
    if (along <= -5000.0 || along >= 7000.0 || (wg_gg2(2u) && abs(wu.wv_gg2.x) <= 0.15)) {
        return vec2<f32>(0.0);
    }
    let across = dot(d, vec2<f32>(-ax.y, ax.x));
    let wob = mx_noise(vec3<f32>(along / 1400.0, 0.3, t * 0.002)) * 260.0;
    var m = wg_smooth(1000.0, 450.0, abs(across + wob)) * wg_smooth(-5000.0, -2500.0, along) * wg_smooth(7000.0, 3000.0, along);
    if (wg_gg2(2u)) {
        // (iteration 2, current) the jet runs with the tide (NOAA SFB1203's
        // harmonic constants on the game's clock, eo-water climate.rs): gone at slack water
        m = m * wg_smooth(0.15, 1.0, abs(wu.wv_gg2.x));
    }
    if (m <= 0.0) {
        return vec2<f32>(0.0);
    }
    // current lines: long streaks along the axis, a few tens of metres across
    let n = mx_noise(vec3<f32>(along / 700.0, across / 45.0, t * 0.004)) * 0.65 + mx_noise(vec3<f32>(along / 260.0, across / 18.0, 2.0 + t * 0.006)) * 0.35;
    return vec2<f32>(m, m * wg_smooth(0.05, 0.45, n));
}

// the swash on a beach. Each bore of the surf model reaches the still
// waterline once a wave period and runs up the sand as a thin sheet: the
// water level there rises quickly to the run-up (0.9 of that wave's offshore
// amplitude, cusped along the shore) and drains back over the rest of the
// period, drawing down a little below the sea. Returns (level above the sea
// in metres, phase 0..1 since the bore arrived).
fn w_swash(along: f32, t: f32, amp: f32) -> vec2<f32> {
    // the bores reach different stretches of the beach at different times
    let stagger = 0.22 * sin(along * 0.043 + 0.8) + 0.13 * sin(along * 0.117 + 2.9) + 0.06 * sin(along * 0.31 + 1.4);
    var phase = t / SF_PERIOD + sf_wobble(along) + stagger;
    if (wg_gg3(512u) && wb.on > 0.999) {
        // (iteration 3, surf break) the bores the measured bed brings in (`surf_at_bathy`'s
        // crests at the waterline, its along-shore sections)
        phase = t / WB_PERIOD_S - wb.t + sf_sections(along);
    }
    let m = floor(phase);
    let u = phase - m;
    let a = min(sf_wave_amp(m, along) * amp, 0.7); // a dissipative beach's run-up stays under about 0.6 m
    // (no shorter than ~10 m: the front is where the grid's level meets the sand)
    let cusp = (1.0 + 0.16 * sin(along * 0.19 + m * 2.3) + 0.1 * sin(along * 0.53 + m * 1.1)) * sf_swash_cusp(along, m); // scalloped (water_surf.wgsl)
    let rise = wg_smooth(0.0, 0.2, u);
    let fall = 1.0 - wg_smooth(0.2, 0.98, u);
    return vec2<f32>(a * (0.9 * cusp * rise * pow(fall, 1.4) - 0.08), u);
}

// the edge distance of a cellular field (F2 - F1, 0 on a cell
// wall), the cells' seeds wandering slowly: foam left by a breaking wave is a
// raft of bubble cells whose walls survive longest.
fn w_cells(q: vec2<f32>, t: f32, k: f32) -> f32 {
    let c = floor(q);
    let f = q - c;
    var d1 = 8.0;
    var d2 = 8.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let o = vec2<f32>(f32(i), f32(j));
            let h1 = w_hash(c + o, k);
            let h2 = w_hash(c + o, k + 7.0);
            let h = vec2<f32>(0.5 + 0.42 * sin(t * 0.21 + 6.2832 * h1), 0.5 + 0.42 * sin(t * 0.17 + 6.2832 * h2));
            let r = o + h - f;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return sqrt(d2) - sqrt(d1);
}

// foam lace from three nested cell scales (1.7 m rafts, 0.5 m
// cells, 0.13 m bubbles near the eye), carried shoreward with the bores and
// drifting along the shore; 1 on a cell wall, 0 in a cell's middle. Where a
// pixel spans a cell the scale is blended toward its mean, so the threshold
// that follows gives a soft, translucent coverage instead of a cut-out edge.
fn w_lace(p: vec2<f32>, shoreward: vec2<f32>, t: f32, footprint: f32) -> f32 {
    if (wv_feat(8192u)) {
        // (`FEAT_FOAM_LACE`) fluid-advected multi-scale organic reticulated lace on a fixed
        // world axis (immune to f16 shore-field gradient quantization at 10 km from origin).
        let fm = w_foam_atlas_eval(p, W_FOAM_SURF_AX, 1.12, 0.68, t, 16.5);
        w_lace_fm = fm;
        return mix(fm.x, 0.45, wg_smooth(0.35, 2.0, footprint));
    }
    let q0 = p - shoreward * (t * 0.8) + vec2<f32>(-shoreward.y, shoreward.x) * (t * 0.15);
    let wv = vec2<f32>(mx_noise(vec3<f32>(q0 * 0.21, 0.5)), mx_noise(vec3<f32>(q0 * 0.21 + vec2<f32>(3.1, 1.7), 0.9)));
    let q = q0 + wv * 1.2;
    let l1 = 1.0 - clamp(w_cells(q / 1.7, t, 11.0) * 1.5, 0.0, 1.0);
    var lace = mix(l1, 0.45, wg_smooth(0.15, 0.8, footprint));
    let k2 = 1.0 - wg_smooth(0.12, 0.4, footprint);
    if (k2 > 0.0) {
        let l2 = 1.0 - clamp(w_cells(q / 0.5 + vec2<f32>(3.7, 9.1), t * 1.5, 23.0) * 2.4, 0.0, 1.0);
        lace = mix(lace, max(lace * 0.7, l2), 0.55 * k2);
    }
    let k3 = 1.0 - wg_smooth(0.02, 0.07, footprint);
    if (k3 > 0.0) {
        let l3 = 1.0 - clamp(w_cells(q / 0.13 + vec2<f32>(1.3, 5.9), t * 2.0, 37.0) * 2.6, 0.0, 1.0);
        lace = mix(lace, lace * (0.65 + 0.5 * l3), k3);
    }
    return clamp(lace, 0.0, 1.0);
}

// how far the weather's wind is a storm's (0 under the reference 6 m/s
// breeze, 1 at 12 m/s and over: the storm preset's 12.2 m/s).
fn w_storm() -> f32 {
    if (skyu.flags.x == 0u) {
        return 0.0;
    }
    return wg_smooth(6.0, 12.0, length(skyu.wind.xy));
}

// rain on the water: rings spreading from drop strikes, two staggered
// layers of 0.6 m cells, each ring a damped ripple running out to 0.2 m and
// fading as it goes. Returns the surface slope (x, z).
fn w_rain_rings(p: vec2<f32>, t: f32) -> vec2<f32> {
    var g = vec2<f32>(0.0);
    let sc = 3.0; // 0.33 m cells (drops of a shower)
    for (var k = 0u; k < 2u; k = k + 1u) {
        let q = p * sc + vec2<f32>(f32(k) * 0.5, f32(k) * 0.37);
        let c = floor(q);
        let h = w_hash(c, f32(k) * 31.0 + 7.0);
        let centre = c + vec2<f32>(0.3 + 0.4 * h, 0.3 + 0.4 * fract(h * 13.7));
        let phase = fract(t * 1.1 + h * 7.3 + f32(k) * 0.5);
        let d = q - centre;
        let r = length(d);
        // (drops of different sizes, some cells empty: no stamped grid)
        let size = 0.55 + 0.9 * fract(h * 41.3);
        let live = select(0.0, 1.0, fract(h * 97.1) < 0.7);
        let x = (r - phase * 0.32 * size) * 30.0 / size;
        let env = exp(-x * x * 0.08) * (1.0 - phase) * (1.0 - phase) * live;
        g = g + d / max(r, 1e-3) * (cos(x) * env * 0.6); // (0.6, the rings were invisible)
    }
    return g;
}

// (`--weather-fx`) Physical raindrop impacts on water: three staggered scales of
// expanding capillary ripple rings plus delicate gossamer splash crowns and
// parallaxed rebounding central droplet beads (Worthington jets) that sparkle
// realistically under sky, sun and night-lamp light. Returns (slope_x, slope_z, splash_sparkle).
fn w_rain_impacts(p: vec2<f32>, t: f32, rain: f32, v: vec3<f32>, footprint: f32) -> vec3<f32> {
    var g = vec2<f32>(0.0);
    var spark = 0.0;
    let fp_g = footprint / max(abs(v.y), 0.16);
    let view_par = v.xz / max(abs(v.y), 0.28);
    // Natural intensity spectrum (drizzle -> light -> sun-rain -> medium -> heavy -> storm)
    // plus low-frequency passing shower bands across the water surface.
    let heavy_r = wg_smooth(5.0, 20.0, skyu.wet.z);
    let shower = 0.84 + 0.22 * sin(p.x * 0.031 + p.y * 0.023 - t * 0.45) * cos(p.x * 0.019 - p.y * 0.037 - t * 0.31);
    let density = clamp((0.18 + 0.52 * rain + 0.24 * heavy_r) * shower, 0.08, 0.96);
    let vigor = mix(0.76, 1.32, heavy_r);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let sc = select(select(2.1, 3.3, k == 1u), 5.0, k == 2u);
        let freq = select(select(1.05, 1.48, k == 1u), 2.15, k == 2u) * mix(0.85, 1.25, heavy_r);
        let ring_vis = 1.0 - wg_smooth(0.045 / (sc / 2.1), 0.16 / (sc / 2.1), fp_g);
        let drop_vis = 1.0 - wg_smooth(0.030, 0.14, fp_g);
        if (ring_vis <= 0.001 && drop_vis <= 0.001) {
            continue;
        }
        let q = p * sc + vec2<f32>(f32(k) * 0.47, f32(k) * 0.31);
        let c = floor(q);
        let h = w_hash(c, f32(k) * 31.0 + 7.0);
        let h2 = fract(h * 17.31);
        let h3 = fract(h * 53.7);
        if (fract(h * 97.1) > density) {
            continue;
        }
        let centre = c + vec2<f32>(0.30 + 0.40 * h, 0.30 + 0.40 * h2);
        let phase = fract(t * freq + h * 7.3 + f32(k) * 0.37);
        let d = q - centre;
        let d_m = d / sc;
        let r_m = length(d_m);
        let cell_r = 0.28 / sc;
        let cell_fade = 1.0 - wg_smooth(cell_r * 0.62, cell_r, r_m);
        let onset = wg_smooth(0.0, 0.08, phase);
        let size = (0.70 + 0.50 * h2) * mix(0.88, 1.12, heavy_r);
        let travel = min(0.115 * size, cell_r * 0.85);
        // Expanding concentric capillary ripple rings bounded smoothly inside each cell.
        if (ring_vis > 0.001 && cell_fade > 0.001) {
            let lam = 0.017 * (0.85 + 0.30 * h2);
            let x = (r_m - phase * travel) / lam;
            let env = exp(-x * x * 0.45) * onset * (1.0 - phase) * (1.0 - phase) * cell_fade * ring_vis;
            g = g + (d_m / max(r_m, 1e-4)) * (sin(6.2831853 * x) * env * 0.22 * vigor);
        }
        // Delicate splash crown + subtle pinpoint rebounding droplet.
        if (drop_vis > 0.001 && phase < 0.16) {
            let px_m = max(footprint * 0.55, 0.003);
            var sp = 0.0;
            if (phase < 0.08) {
                let ct = phase / 0.08;
                let cr_r = (0.003 + ct * 0.017) * size;
                let ang = atan2(d_m.y, d_m.x);
                let asym = 0.68 + 0.32 * sin(ang * 3.0 + h * 19.0) * cos(ang * 5.0 - h2 * 13.0);
                let rw = max(px_m * 0.9, 0.0030);
                let dr = (r_m - cr_r) / rw;
                sp = sp + exp(-dr * dr) * sin(ct * WG_PI) * asym * 0.15;
            }
            if (phase > 0.018 && phase < 0.155) {
                let jt = (phase - 0.018) / 0.137;
                let h_jet_m = 0.030 * size * sin(jt * WG_PI);
                let p_jet = d_m + view_par * h_jet_m;
                let bw = max(px_m * 0.8, 0.0035);
                sp = sp + exp(-dot(p_jet, p_jet) / (bw * bw)) * sin(jt * WG_PI) * 0.32;
            }
            // Energy-preserving attenuation as pixel size grows past the 4 mm droplet.
            let sub_att = clamp(0.006 / max(px_m, 0.006), 0.16, 1.0);
            spark = spark + sp * drop_vis * sub_att * vigor * (0.55 + 0.45 * h3);
        }
    }
    // Subtle circular pinpoint rain-pock glints at medium range (no square tiles).
    let mid_band = wg_smooth(0.05, 0.14, fp_g) * (1.0 - wg_smooth(0.28, 0.70, fp_g)) * rain;
    if (mid_band > 0.001) {
        let msc = 2.6;
        let mq = p * msc;
        let mc = floor(mq);
        let slot = floor(t * 9.0);
        let mh = w_hash(mc, slot * 1.37 + 19.0);
        let thr = 0.045 + 0.075 * rain;
        if (mh < thr) {
            let mh2 = fract(mh * 37.3);
            let mpos = mc + vec2<f32>(0.2 + 0.6 * fract(mh * 19.7), 0.2 + 0.6 * mh2);
            let md_m = (mq - mpos) / msc;
            let mw = max(footprint * 0.75, 0.010);
            let pt = exp(-dot(md_m, md_m) / (mw * mw));
            let life = sin(fract(t * 9.0 + mh2) * WG_PI);
            spark = spark + pt * life * mid_band * 0.55;
        }
    }
    return vec3<f32>(g.x, g.y, spark * rain);
}

// sf:DRS+
fn w_active_dims() -> vec2<i32> {
    let alloc = vec2<i32>(textureDimensions(w_depth));
    if (skyu.drs.x > 0.5) {
        return clamp(max(vec2<i32>(skyu.drs.xy), vec2<i32>(1)), vec2<i32>(1), alloc);
    }
    return alloc;
}

fn w_scene_uv(uv: vec2<f32>) -> vec2<f32> {
    let alloc = vec2<f32>(textureDimensions(w_scene));
    let act = vec2<f32>(w_active_dims());
    return drs_clamp_uv(uv, act, alloc);
}
// sf:DRS-
fn w_active_dims() -> vec2<i32> {
    return vec2<i32>(textureDimensions(w_depth));
}

fn w_scene_uv(uv: vec2<f32>) -> vec2<f32> {
    return uv;
}
// sf:end

// The resolved frame is a finite image. A reprojected hit inside the
// outer half texel still has a bilinear neighbour across the edge, and
// the short mirror smear can extend farther. Keep the old sampler on
// rollback. Only the image uses the clamp, never the periodic sky maps.
// (`--far-shore-lights`) the sea's facet tilt along the view, one sigma (rad)
const W_STREAK_SIGMA: f32 = 0.12;

fn w_mirror_history(uv: vec2f) -> vec3f {
    if (W_REPROJECT) {
        return textureSampleLevel(sky_prev, w_clamp, uv, 0.0).rgb;
    }
    return textureSampleLevel(sky_prev, sky_rep, uv, 0.0).rgb;
}

// w_depth belongs to wu.view_proj. Only the resolved colour in sky_prev
// belongs to skyu.prev_vp. A direction behind either eye has no sample.
fn w_clip_uv(c: vec4<f32>) -> vec2<f32> {
    if (c.w <= 1e-4) {
        return vec2<f32>(-1.0);
    }
    return vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
}

fn w_uv_valid(uv: vec2<f32>) -> bool {
    return all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0));
}

fn w_depth_uv(d: vec3<f32>, previous: vec2<f32>) -> vec2<f32> {
    if (W_REPROJECT) {
        return w_clip_uv(wu.view_proj * vec4<f32>(d, 0.0));
    }
    return previous;
}

// Both pixel mirrors and history taps must decode the same positive depth,
// including the far layer's 1e-9 / view depth beyond the camera's far plane.
fn w_world_at_depth(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let w = wu.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    var p = w.xyz / w.w;
    let rel = p - wu.cam.xyz;
    let vd = dot(rel, wu.fwd.xyz);
    if (1e-9 / d > vd * 1.001) {
        let dir = normalize(rel);
        p = wu.cam.xyz + dir * (1e-9 / d / max(dot(dir, wu.fwd.xyz), 1e-3));
    }
    return p;
}

fn w_history_uv(uv: vec2<f32>, d: f32) -> vec2<f32> {
    if (d <= 0.0) {
        // Sky has direction but no parallax under translation.
        let w = wu.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
        return w_clip_uv(skyu.prev_vp * vec4<f32>(w.xyz - wu.cam.xyz * w.w, 0.0));
    }
    return w_clip_uv(skyu.prev_vp * vec4<f32>(w_world_at_depth(uv, d), 1.0));
}

// the sky as the frame finally drew it: the sky slice's resolved
// previous frame (its clouds, rain, haze and fog) where the mirror direction
// falls on sky inside the last frame, the dome elsewhere. Brighter than three
// times the dome is the sun's disc and its glare, which the glint carries.
fn w_drawn_sky(d: vec3<f32>, dome: vec3<f32>) -> vec3<f32> {
    if (skyu.flags.x == 0u || skyu.taa.y < 0.5) {
        return dome;
    }
    let c = skyu.prev_vp * vec4<f32>(d, 0.0);
    var uv = vec2<f32>(-1.0);
    if (!W_REPROJECT || c.w > 1e-4) {
        uv = vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    }
    let current_uv = w_depth_uv(d, uv);
    let e = select(0.0, w_edge(uv), c.w > 1e-4);
    if (e <= 0.0 || (W_REPROJECT && !w_uv_valid(current_uv))) {
        let ahead = select(c.w > 1e-4, dot(wu.fwd.xyz, d) > 1e-4, W_REPROJECT);
        return w_sky_ratio(d, dome, current_uv, ahead);
    }
    let fs_far = textureLoad(w_depth, vec2<i32>(clamp(current_uv, vec2<f32>(0.0), vec2<f32>(0.99999)) * vec2<f32>(w_active_dims())), 0) < 1e-12; // the far land (depth 1e-9 / view depth past the far plane, DEPTH_K) mirrors as the sky does, at infinity
    if (!fs_far && !(w_scene_depth(current_uv) > 1e8)) {
        return w_sky_ratio(d, dome, current_uv, c.w > 1e-4);
    }
    var drawn = w_mirror_history(uv);
    drawn = drawn * min(1.0, (lk_luma(dome) * 3.0 + 1e-4) / max(lk_luma(drawn), 1e-6));
    if (e == 1.0) {
        return drawn;
    }
    return mix(w_sky_ratio(d, dome, current_uv, c.w > 1e-4), drawn, e);
}

// where the mirror direction before the sea's raise for the unresolved slope falls on the far land (depth under 1e-12: 1e-9 / view depth past the far plane, DEPTH_K), most of the reflection is that land as the last frame drew it; the raise alone lifted a far shore's reflection into the sky over it (a bright band under the hills).
fn fs_far_mirror(r: vec3<f32>, dome: vec3<f32>) -> vec3<f32> {
    if (skyu.flags.x == 0u || skyu.taa.y < 0.5) {
        return dome;
    }
    let d = normalize(vec3<f32>(r.x, max(r.y, 0.002), r.z));
    let c = skyu.prev_vp * vec4<f32>(d, 0.0);
    if (c.w <= 1e-4) {
        return dome;
    }
    let uv = vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return dome;
    }
    let current_uv = w_depth_uv(d, uv);
    if (W_REPROJECT && !w_uv_valid(current_uv)) {
        return dome;
    }
    let dz = textureLoad(w_depth, vec2<i32>(current_uv * vec2<f32>(w_active_dims())), 0);
    if (dz <= 0.0 || dz >= 1e-12) {
        return dome;
    }
    return mix(dome, w_far_land(uv, dome), 0.65);
}

// (`--far-shore-lights`) the far land in the mirror at night: a facet tilted
// below the mirror samples the horizon row, where the far shore's lamps stand,
// and each screen column repeated its lamp down the whole bay (bars). A lamp's
// reflection is the facet integral below (w_shade), so here the land is held
// to twice the sky's light. Day, and the switch off: the frame as it was.
fn w_far_land(uv: vec2f, dome: vec3f) -> vec3f {
    let h = w_mirror_history(uv);
    if (W_FAR_LAMP_WATER && skyu.night.z > 0.05) {
        let l = dot(h, vec3<f32>(0.2126, 0.7152, 0.0722));
        let cap = 2.0 * dot(dome, vec3<f32>(0.2126, 0.7152, 0.0722)) + 1e-4;
        return h * mix(1.0, min(1.0, cap / max(l, 1e-6)), wg_smooth(0.05, 0.4, skyu.night.z));
    }
    return h;
}

// (brdf) the land standing in the mirror past the reflection march: whatever
// the frame shows at the mirror direction's vanishing point that lies well
// beyond this water (by its view depth, whichever depth form it was drawn
// with: the city's or the far layer's 1e-9 / view depth), so a far shore's
// mirror image is continuous along it (the depth form alone keyed it by the
// far terrain's nodes, and its reflection stood in rectangles), fading at the
// screen's edge; the sky elsewhere.
fn fs_far_mirror2(r: vec3<f32>, dome: vec3<f32>, view_dist: f32) -> vec3<f32> {
    if (skyu.flags.x == 0u || skyu.taa.y < 0.5) {
        return dome;
    }
    let d = normalize(vec3<f32>(r.x, max(r.y, 0.002), r.z));
    let c = skyu.prev_vp * vec4<f32>(d, 0.0);
    if (c.w <= 1e-4) {
        return dome;
    }
    let uv = vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    let e = w_edge(uv);
    if (e <= 0.0) {
        return dome;
    }
    let current_uv = w_depth_uv(d, uv);
    if (W_REPROJECT && !w_uv_valid(current_uv)) {
        return dome;
    }
    let sd = w_scene_depth(current_uv);
    if (sd > 1e8) {
        return dome; // sky there
    }
    let beyond = wg_smooth(view_dist * 1.5, view_dist * 3.0, sd);
    return mix(dome, w_far_land(uv, dome), 0.85 * beyond * e);
}

// the dome for a direction off the last frame, carried by what the sky
// slice made of the dome at the nearest sky the frame shows (its haze, cloud
// cover, rain tint: per channel, drawn over dome, at the screen point nearest
// the direction, or the top centre for a direction behind the camera).
fn w_sky_ratio(d: vec3<f32>, dome: vec3<f32>, uv: vec2<f32>, ahead: bool) -> vec3<f32> {
    // under the full atmosphere sky (or volumetric cloud reflection dome) `dome` is already the drawn sky
    if ((skyu.atmo2.x > 0.5 && skyu.atmo2.y >= 0.999)
        || (sky_vol_clouds_on(skyu.cirrus) && sky_on(skyu.flags.x, SKY_CLOUDS) && skyu.cloud0.z > 0.0 && skyu.taa.y > 0.5)) {
        return dome;
    }
    var uc = vec2<f32>(0.5, 0.03);
    if (ahead) {
        uc = clamp(uv, vec2<f32>(0.03), vec2<f32>(0.97));
    }
    if (w_scene_depth(uc) < 1e8) {
        return dome;
    }
    let ndc = vec4<f32>(uc.x * 2.0 - 1.0, 1.0 - uc.y * 2.0, 1e-6, 1.0);
    let wp = wu.inv_view_proj * ndc;
    let dc = normalize(wp.xyz / wp.w - wu.cam.xyz);
    let dome_c = w_atmo_dome(dc);
    // three taps across the edge (one cloud at the edge must not paint a
    // column down the sea), the sun's glare capped as above
    var drawn_c = vec3<f32>(0.0);
    for (var i = 0; i < 3; i = i + 1) {
        let ut = vec2<f32>(clamp(uc.x + f32(i - 1) * 0.12, 0.03, 0.97), uc.y);
        var prev = ut;
        if (W_REPROJECT) {
            prev = w_history_uv(ut, 0.0);
            if (!w_uv_valid(prev)) {
                return dome;
            }
        }
        var s = w_mirror_history(prev);
        s = s * min(1.0, (lk_luma(dome_c) * 3.0 + 1e-4) / max(lk_luma(s), 1e-6));
        drawn_c = drawn_c + s * (1.0 / 3.0);
    }
    // mostly the brightness the sky slice gave the dome there, half its tint
    let lr = clamp(lk_luma(drawn_c) / max(lk_luma(dome_c), 1e-6), 0.35, 2.0);
    let tint = clamp(drawn_c / max(dome_c, vec3<f32>(1e-5)), vec3<f32>(0.2), vec3<f32>(3.0));
    return dome * mix(vec3<f32>(lr), tint, 0.5);
}

fn w_wave_ramp(f: vec2<f32>) -> f32 {
    return wg_smooth(50.0, 220.0, f.x) * (1.0 - 0.6 * f.y) + 0.25 * f.y * wg_smooth(0.0, 60.0, f.x);
}

// (basin chop, `--no-basin-chop`: eo-render water.rs FEAT_BASIN) per cascade,
// the shore's gain: `w_wave_ramp` for the swell and the long sea, while the
// chop under 7 m (cascades 2 and 3) is the place's own wherever the shore is
// not a beach, up to a wall (rising over its first 6 m): the chop a harbour
// basin raises over its own water and a wall reflects (eo-water sea.rs
// `shore_gains`, the physics' twin, with the reasoning and the source).
fn w_cascade_ramp(f: vec2<f32>) -> vec4<f32> {
    let r = w_wave_ramp(f);
    // Smoothly carry short harbor chop across `signed = 0` so submerged pier footprints never show a chop cliff.
    let wall = max(r, (1.0 - f.y) * wg_smooth(-5.0, 6.0, f.x));
    return vec4<f32>(r, r, wall, wall);
}

// The camera and the mesh sample the same swell, breakers and swash.
fn w_displacement(base: vec2<f32>, spacing: f32, f: vec2<f32>) -> vec3<f32> {
    var disp = vec3<f32>(0.0);
    let local = wg_local(base);
    let gain = wg_action(base) * (1. + local.y);
    if (wu.flags.w > 0.5 && wv_feat(2048u)) {
        // (basin chop) each cascade's own ramp: the short chop runs up to a wall
        let ramp = w_cascade_ramp(f);
        if (ramp.z > 0.0) {
            let w = wg_band(spacing) * wg_cascade_amp(base.x) * ramp;
            for (var c = 0u; c < 4u; c = c + 1u) {
                if (w[c] > 0.0) {
                    disp = disp + textureSampleLevel(w_disp, w_repeat, w_casc_uv(base + local.zw, c), c, 0.0).xyz * (w[c] * gain[c]);
                }
            }
        }
    } else if (wu.flags.w > 0.5) {
        // ocean-open-sea.js: full spectrum offshore, ramped from zero at the
        // hand-off (50 m) to full at 220 m; at a beach a quarter of it comes ashore.
        // the beach share fades out toward the waterline, where the swash level takes over.
        let ramp = w_wave_ramp(f);
        if (ramp > 0.0) {
            let w = wg_band(spacing) * wg_cascade_amp(base.x);
            for (var c = 0u; c < 4u; c = c + 1u) {
                if (w[c] > 0.0) {
                    disp = disp + textureSampleLevel(w_disp, w_repeat, w_casc_uv(base + local.zw, c), c, 0.0).xyz * (w[c] * gain[c]);
                }
            }
            // a storm's sea stands higher (the chop and the swell, 1.6 x at the storm preset)
            disp = disp * ramp; // the sea state's spectrum carries the storm's sea (was x (1 + 0.6 storm))
        }
    }
    // The breaking surf where the nearest shore is a beach (ocean-surf.js):
    // its height and its shoreward throw.
    // Only where the grid is fine enough to carry a breaking face: past ~2 m of
    // vertex spacing the face drew as a row of sawtooth triangles (the JS's
    // grid shows the same), so there the surf is shading and foam only.
    let surf_vw = 1.0 - wg_smooth(1.0, 2.5, spacing);
    var lq_disp_w = 0.0;
    var lq_eta_rel = 0.0;
    var lq_wake_h = 0.0;
// sf:LIQUID_PHYSICS_ALL+
    if (w_lq_active() && f.x > -46.0 && length(base - wu.cam.xz) < 135.0) {
        let lw = w_lq_window_w(base);
        if (lw > 0.005) {
            let st_v = w_lq_state(base);
            lq_eta_rel = st_v.r;
            // Wide smooth offshore SWE-to-FFT handoff over beach swash (`signed = 8..52 m`),
            // avoiding any sharp horizontal color/height seam at `signed ~ 38 m`.
            lq_disp_w = lw * wg_smooth(52.0, 8.0, f.x) * wg_smooth(0.05, 0.45, f.y);
            // Additive bow/wake wave displacement for active moving boats on open Bay/harbor water.
            let wake_act = wg_smooth(0.04, 0.25, st_v.w + length(st_v.yz));
            lq_wake_h = clamp(st_v.r, -0.25, 0.25) * lw * (1.0 - lq_disp_w) * 0.42 * wake_act;
        }
    }
// sf:end
    if (f.y > 0.01 && f.x > w_surf_inland() && f.x < 420.0 && surf_vw > 0.0) {
        let fr = w_shore_frame(base);
        let s = w_surf(wu.cam.w, f.x, fr.z, f.y, sf_amp_scale(base.x));
        // (sea r4: half the shoreward throw: on the 0.8 m grid the full curl folded the face over itself, and the folded triangles read as dark boxes on the breaker line)
        disp = disp + vec3<f32>(fr.x * s.shoreward * 0.5, s.height, fr.y * s.shoreward * 0.5) * surf_vw * (1.0 - lq_disp_w);
    }
    // the swash. Near a beach's waterline the water stands at the level
    // the last bore ran up to (`w_swash`): a level, so it meets the sand where
    // the drawn ground lies under it, whatever that ground's height.
    // (no sine swell: the waves simulation carries the swell)
    if (f.y > 0.01 && f.x < 40.0 && f.x > -120.0 && lq_disp_w < 0.99) {
        let frs = w_shore_frame(base);
        let sw_sa = sf_amp_scale(base.x);
        let sw_ob = clamp((sw_sa / (1.0 + 0.8 * w_storm()) - wu.bay.x) / (1.9 - wu.bay.x), 0.0, 1.0);
        var sw = w_swash(frs.z, wu.cam.w, sw_sa).x * f.y * mix(0.28, 1.0, wg_smooth(0.14, 0.48, sw_ob));
        if (wv_feat(16384u)) {
            // (`FEAT_AERIAL_OCEAN`) Coarse aerial water-grid vertices (spacing > 2 m) cannot resolve
            // 30-60 m swash cusps without poking dark right-angled water triangles up through the sloping
            // beach sand DEM; taper inland swash lift smoothly down onto the waterline as spacing grows.
            let coarse_k = wg_smooth(1.8, 9.0, spacing);
            let sw_smooth = 0.05 * f.y * wg_smooth(-2.0, 14.0, f.x);
            sw = mix(sw, sw_smooth, coarse_k);
        }
        let sw_w = wg_smooth(40.0, 6.0, f.x) * (1.0 - lq_disp_w);
        disp.y = mix(disp.y, max(disp.y, sw), sw_w);
    }
// sf:LIQUID_PHYSICS_ALL+
    if (lq_disp_w > 0.005) {
        // Real 2D SWE surface height `eta - sea_level_y` (automatically tucked 3 cm under dry sand where h = 0)
        disp.y = mix(disp.y, lq_eta_rel, lq_disp_w);
        disp.x = disp.x * (1.0 - 0.85 * lq_disp_w);
        disp.z = disp.z * (1.0 - 0.85 * lq_disp_w);
    }
    disp.y = disp.y + lq_wake_h;
// sf:end
    disp.y += local.x;
    return disp;
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let pid = w_patches[ii];
    let side = WG_PATCH_QUADS + 1u;
    let gi = f32((pid % WG_PATCHES) * WG_PATCH_QUADS + vi % side);
    let gj = f32((pid / WG_PATCHES) * WG_PATCH_QUADS + vi / side);
    let r = wu.fwd.w;
    var local = vec2<f32>(wg_axis(gi, r), wg_axis(gj, r));
    // the grid's outermost lines are a skirt thrown out to 12 x the
    // radius (53 km at street level), so the sea reaches the true horizon and
    // past the far-shore water: no rows of seabed under the horizon, no gap
    // between the grid and the far water from the air.
    let last = f32(WG_PATCHES * WG_PATCH_QUADS);
    // (from low eyes only: from the air the grid already reaches 10 x the height,
    // and there the skirt showed the sky volume's shafts through it as radial bands)
    let sk = mix(12.0, 1.0, wg_smooth(60.0, 200.0, wu.cam.y - wu.grid.z));
    if (gi < 0.5 || gi > last - 0.5) {
        local.x = local.x * sk;
    }
    if (gj < 0.5 || gj > last - 0.5) {
        local.y = local.y * sk;
    }
    let base = wu.grid.xy + local;
    w_expo_set(base); // (exposure)
    let f = w_field_at(base);
    let spacing = max(wg_spacing(local.x, r), wg_spacing(local.y, r));
    let disp = w_displacement(base, spacing, f);
    var wv_far = vec4<f32>(0.0);
    let ramp = w_wave_ramp(f);
    if (wu.flags.w > 0.5 && ramp > 0.0) {
        wv_far = wv_vertex_slope(base, spacing) * ramp;
    }
    let world = vec3<f32>(base.x + disp.x, wu.grid.z + disp.y, base.y + disp.z);
    var o: VsOut;
    o.clip = wu.view_proj * vec4<f32>(world, 1.0);
    // past the far plane (reverse Z below 0) held just inside it, so the
    // sea runs on into the haze from the air; it never writes depth.
    // past it the far layer's depth, 1e-9 / view depth (eo-farshore DEPTH_K), so the land stops the sea.
    o.clip.z = max(o.clip.z, 1e-9); // DEPTH_K
    o.world = world;
    o.base = base;
    o.atmo_g = w_atmo_gain();
    o.wv_far = wv_far;
    return o;
}

// ---- MaterialX Perlin noise (three's mx_noise_float, which the JS samples) ----

fn mx_rotl(x: u32, k: u32) -> u32 {
    return (x << k) | (x >> (32u - k));
}

fn mx_hash3(x: i32, y: i32, z: i32) -> u32 {
    let seed = 0xdeadbeefu + (3u << 2u) + 13u;
    var a = seed + bitcast<u32>(x);
    var b = seed + bitcast<u32>(y);
    var c = seed + bitcast<u32>(z);
    c = c ^ b;
    c = c - mx_rotl(b, 14u);
    a = a ^ c;
    a = a - mx_rotl(c, 11u);
    b = b ^ a;
    b = b - mx_rotl(a, 25u);
    c = c ^ b;
    c = c - mx_rotl(b, 16u);
    a = a ^ c;
    a = a - mx_rotl(c, 4u);
    b = b ^ a;
    b = b - mx_rotl(a, 14u);
    c = c ^ b;
    c = c - mx_rotl(b, 24u);
    return c;
}

fn mx_grad(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15u;
    let u = select(y, x, h < 8u);
    let v = select(select(z, x, h == 12u || h == 14u), y, h < 4u);
    return select(u, -u, (h & 1u) != 0u) + select(v, -v, (h & 2u) != 0u);
}

fn mx_fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// sf:AAA_BUILDINGS+
fn w_rh2(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(0.1031, 0.1030));
    q = q + dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}
fn w_rip2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(w_rh2(i), w_rh2(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(w_rh2(i + vec2<f32>(0.0, 1.0)), w_rh2(i + vec2<f32>(1.0, 1.0)), u.x), u.y) * 2.0 - 1.0;
}
// sf:end
// The three finite-difference samples of an octave usually share a
// lattice cell. Reuse its eight gradient choices, never the interpolated value.
struct MxCell {
    lo: vec4u,
    hi: vec4u,
}

fn mx_cell(i: vec3i) -> MxCell {
    return MxCell(
        vec4u(mx_hash3(i.x, i.y, i.z),
              mx_hash3(i.x + 1, i.y, i.z),
              mx_hash3(i.x, i.y + 1, i.z),
              mx_hash3(i.x + 1, i.y + 1, i.z)),
        vec4u(mx_hash3(i.x, i.y, i.z + 1),
              mx_hash3(i.x + 1, i.y, i.z + 1),
              mx_hash3(i.x, i.y + 1, i.z + 1),
              mx_hash3(i.x + 1, i.y + 1, i.z + 1)));
}

fn mx_sample(cell: MxCell, f: vec3f) -> f32 {
    let u = mx_fade(f.x);
    let v = mx_fade(f.y);
    let w = mx_fade(f.z);
    let g000 = mx_grad(cell.lo.x, f.x, f.y, f.z);
    let g100 = mx_grad(cell.lo.y, f.x - 1.0, f.y, f.z);
    let g010 = mx_grad(cell.lo.z, f.x, f.y - 1.0, f.z);
    let g110 = mx_grad(cell.lo.w, f.x - 1.0, f.y - 1.0, f.z);
    let g001 = mx_grad(cell.hi.x, f.x, f.y, f.z - 1.0);
    let g101 = mx_grad(cell.hi.y, f.x - 1.0, f.y, f.z - 1.0);
    let g011 = mx_grad(cell.hi.z, f.x, f.y - 1.0, f.z - 1.0);
    let g111 = mx_grad(cell.hi.w, f.x - 1.0, f.y - 1.0, f.z - 1.0);
    let s1 = 1.0 - u;
    let t1 = 1.0 - v;
    let r1 = 1.0 - w;
    let res = r1 * (t1 * (g000 * s1 + g100 * u) + v * (g010 * s1 + g110 * u)) + w * (t1 * (g001 * s1 + g101 * u) + v * (g011 * s1 + g111 * u));
    return 0.982 * res;
}

fn mx_noise(p: vec3f) -> f32 {
    let fl = floor(p);
    return mx_sample(mx_cell(vec3i(fl)), p - fl);
}

fn mx_nearby(p: vec3f, origin: vec3f, cell: MxCell) -> f32 {
    let fl = floor(p);
    var gradients = cell;
    if (any(fl != origin)) {
        gradients = mx_cell(vec3i(fl));
    }
    return mx_sample(gradients, p - fl);
}

// ---- tidewater's optics (ocean-water-optics.js) ----

fn wo_fresnel(cos_i: f32, eta: f32) -> f32 {
    let c = clamp(cos_i, 0.0, 1.0);
    let g2 = eta * eta - 1.0 + c * c;
    if (g2 < 0.0) {
        return 1.0;
    }
    let g = sqrt(g2);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return a * a * 0.5 * (b * b + 1.0);
}

// the Fresnel reflectance averaged over the visible facets of a surface whose
// unresolved slopes have standard deviation `sigma` in the view's plane
// (Bruneton, Neyret and Holzschuch 2010, their fit), over water's normal
// reflectance: a rough sea at a grazing view sees the facets tilted toward
// the eye, which reflect less (eo-water optics.rs `mean_fresnel`).
fn wo_mean_fresnel(cos_v: f32, sigma: f32) -> f32 {
    let c = clamp(cos_v, 0.0, 1.0);
    let m = pow(1.0 - c, 5.0 * exp(-2.69 * sigma)) / (1.0 + 22.7 * pow(max(sigma, 0.0), 1.5));
    return WO_F0 + (1.0 - WO_F0) * m;
}

// Smith's masking for a Beckmann surface of mean square slope m2 (the
// rational fit of Walter et al. 2007), seen at cosine c.
fn wo_beckmann_lambda(c: f32, m2: f32) -> f32 {
    let a = c / max(sqrt(m2 * max(1.0 - c * c, 1e-6)), 1e-6);
    if (a >= 1.6) {
        return 0.0;
    }
    return (1.0 - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a);
}

// the sun's specular lobe of a sea whose unresolved slopes are Gaussian of
// mean square slope m2 (Cox and Munk 1954: a Beckmann distribution of that
// variance), with height-correlated Smith masking: D G F / (4 n.v).
fn wo_beckmann_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, m2: f32) -> f32 {
    let h = normalize(l + v);
    let ndh = max(dot(n, h), 1e-4);
    let ndv = max(dot(n, v), 1e-4);
    let ndl = max(dot(n, l), 0.0);
    if (ndl <= 0.0) {
        return 0.0;
    }
    let c2 = ndh * ndh;
    let d = exp(-(1.0 - c2) / (c2 * m2)) / (WG_PI * m2 * c2 * c2);
    let g = 1.0 / (1.0 + wo_beckmann_lambda(ndv, m2) + wo_beckmann_lambda(ndl, m2));
    return d * g * wo_fresnel(max(dot(v, h), 0.0), WO_IOR) / (4.0 * ndv);
}

fn wo_phase(cos_t: f32) -> f32 {
    let g = WO_PHASE_G;
    let g2 = g * g;
    let hg = ((1.0 - g2) / (4.0 * WG_PI)) / pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5);
    return hg * 0.7 + 0.3 / (4.0 * WG_PI);
}

fn wo_refracted_sun_up(l: vec3<f32>) -> vec3<f32> {
    return -refract(-l, vec3<f32>(0.0, 1.0, 0.0), 1.0 / WO_IOR);
}

// `waterVolume`: transmitted = scene * exp(-sigT L) + single-scattered sun + sky.
struct Volume {
    tview: vec3<f32>,
    inscatter: vec3<f32>,
};

fn wo_volume(path: f32, tv: vec3<f32>, l: vec3<f32>, sun: vec3<f32>, sky_irr: vec3<f32>, sig_a: vec3<f32>, sig_s: vec3<f32>, bb_share: f32, daylight: f32, kd: f32) -> Volume {
    let sig_t = sig_a + sig_s;
    let ls = wo_refracted_sun_up(l);
    let mu_s = max(ls.y, 0.1);
    let mu_v = max(-tv.y, 0.15);
    let tview = exp(-sig_t * path);
    let sun_in = sun * (1.0 - wo_fresnel(max(l.y, 0.02), WO_IOR));
    let k_sun = sig_t * (mu_v / mu_s + 1.0);
    var k_amb = sig_t * (mu_v / 0.75 + 1.0);
    if (daylight > 0.0) {
        k_amb = mix(k_amb, sig_t * (mu_v * wo_daylight_ratio(sig_t, kd) + 1.0), daylight);
    }
    let ph = wo_phase(dot(tv, ls));
    let bb = sig_s * bb_share;
    let albedo_ms = bb * (0.33 * 4.0) / (sig_a + bb);
    let in_sun = sun_in * (sig_s * ph + albedo_ms * sig_t * (1.0 / WG_PI)) * (vec3<f32>(1.0) - exp(-k_sun * path)) / k_sun;
    let in_amb = sky_irr * (sig_s * 0.25 + albedo_ms * sig_t) * (vec3<f32>(1.0) - exp(-k_amb * path)) / k_amb;
    var o: Volume;
    o.tview = tview;
    o.inscatter = in_sun + in_amb;
    return o;
}

// `underwaterLightModulation` (sun share 0.6, no caustics), clear constants.
// Optical estimates for a sheltered, silty shoreline. Smoothly return to
// open-bay values beyond the sampled cove. Coordinates use the city's map scale.
fn wo_cove(xz: vec2<f32>) -> f32 {
    if (!W_COVE_DETAIL) { return 0.0; }
    return lk_cove_weight(xz / W_COVE_SCALE);
}
const WO_COVE_A = vec3<f32>(1.12, 0.93, 1.14);
const WO_COVE_S = vec3<f32>(0.16, 0.20, 0.15);

// Water-mass clarity (0 = turbid SF Bay estuary, 1 = open Pacific coastal water):
// keyed to geography across the Golden Gate (scale-aware via `W_COVE_SCALE`),
// so Pacific reefs sheltered behind a headland (`wb.kr < 1`) never inherit SF Bay mud.
fn wo_ocean_clarity(x: f32) -> f32 {
    return max(wg_ocean(x), wg_smooth(-4950.0 * W_COVE_SCALE, -6200.0 * W_COVE_SCALE, x));
}

// Optical constituents mix before conversion to radiance. Shore distance
// and exposure are proxies where the survey cannot resolve an offshore shelf.
// Do not use camera distance or screen depth to classify the water mass.
fn wo_profile(ocean: f32, shore: vec2f, cove: f32) -> WP_Profile {
    let b = wu.dive[1].xyz;
    let bb = vec3f(wu.dive[3].w, wu.dive[4].w, wu.dive[5].w);
    let coast = wp_resolve(wu.dive[0].xyz - b, b, bb);
    let shelf = mix(1.0, smoothstep(8.0, 40.0, wb.depth), wb.on);
    // INFERRED: some clear offshore water reaches the exposed coast in calm seas.
    let clear = 0.55 * shelf * smoothstep(90.0, 400.0, shore.x) * (1.0 - wu.wv_misc.x);
    let mass = wp_mix(WP_ESTUARY, wp_mix(coast, WP_OCEAN, clear), ocean);
    // A sandy shore supplies more suspended matter when storms stir the bed.
    let stirred = shore.y * (1.0 - smoothstep(0.0, 180.0, shore.x)) * (0.07 + 0.4 * wu.wv_misc.x);
    var water = wp_mix(mass, WP_SILT, stirred);
    // Preserve the local measured daylight constraint when it is available.
    water.kd *= mix(1.0, 0.80 / max(lk_luma(water.kd), 0.01), cove);
    return water;
}

// The mapped dive uses the existing regional spectral diffuse attenuation. Beam
// attenuation also includes light scattered out of the camera's narrow sightline.
fn wo_marine_kd(ocean:f32, cove:f32) -> vec3f {
    var regional = mix(WO_BAY2_FILL, WO_COAST2_FILL, ocean);
    if look.cove.w > 0.5 { regional = mix(WO_BAY_DIVE_KD, WO_COAST_DIVE_KD, ocean); }
    return mix(regional, regional*(0.80/max(lk_luma(regional), 0.01)), cove);
}
fn wo_marine_ext(ocean:f32,cove:f32,scatter:vec3f) -> vec3f {
    if look.cove.w > 0.5 {
        let absorption = mix(WO_BAY_DIVE_A, WO_COAST_DIVE_A, ocean);
        let regional_kd = mix(WO_BAY_DIVE_KD, WO_COAST_DIVE_KD, ocean);
        return absorption * mix(1., 0.80 / lk_luma(regional_kd), cove) + scatter;
    }
    return wo_marine_kd(ocean,cove) + scatter;
}

fn wo_underwater(depth: f32, l: vec3<f32>) -> vec3<f32> {
    let sig_t = vec3<f32>(0.432, 0.093, 0.059);
    let ls = refract(-l, vec3<f32>(0.0, 1.0, 0.0), 1.0 / WO_IOR);
    let mu = max(-ls.y, 0.15);
    let d = max(depth, 0.0);
    let direct = mix(vec3<f32>(1.0), exp(-sig_t * d / mu), wg_smooth(0.0, 0.08, d));
    let amb = mix(vec3<f32>(1.0), exp(-sig_t * d * 1.2) * 0.85 + vec3<f32>(0.0, 0.02, 0.04) * exp(-d * 0.1) * select(1.0, 0.0, TRUE_SOURCES), wg_smooth(0.0, 0.1, d));
    return mix(amb, direct, 0.6);
}

// Focus the direct beam where neighbouring refracted rays converge on a receiver.
// A finite aperture and a bounded gain soften the geometric focus at a fold.
fn w_caustic(receiver: vec3<f32>, depth: f32, sun_up: vec3<f32>) -> f32 {
    let entry = receiver.xz + sun_up.xz * (depth / max(sun_up.y, 0.1));
    if W_CAUSTIC_DETILE {
        return w_caustic_detiled(entry, depth);
    }
    let step = wu.sizes.w / 256.0 * 3.0;
    let uv = w_casc_uv(entry, 3u);
    let du = step / wu.sizes.w;
    let slope = textureSampleLevel(w_deriv, w_repeat, uv, 3u, 0.0).xy;
    let dx = textureSampleLevel(w_deriv, w_repeat, uv + vec2<f32>(du, 0.0), 3u, 0.0).xy - slope;
    let dz = textureSampleLevel(w_deriv, w_repeat, uv + vec2<f32>(0.0, du), 3u, 0.0).xy - slope;
    let k = depth * (1.0 - 1.0 / WO_IOR) * wg_cascade_amp(entry.x).w / step;
    let area = (1.0 + k * dx.x) * (1.0 + k * dz.y) - k * k * dx.y * dz.x;
    return clamp(1.0 / max(abs(area), 0.3), 0.45, 2.5);
}

// One cascade's surface curvature at a point: the Hessian of its height per
// metre, (d sx/dx, d sz/dx, d sx/dz, d sz/dz), differenced over `texels` of its grid.
fn w_cascade_curvature(xz: vec2<f32>, c: u32, texels: f32) -> vec4<f32> {
    let du = texels / 256.0;
    let uv = w_casc_uv(xz, c);
    let s = textureSampleLevel(w_deriv, w_repeat, uv, c, 0.0).xy;
    let along_x = textureSampleLevel(w_deriv, w_repeat, uv + vec2<f32>(du, 0.0), c, 0.0).xy - s;
    let along_z = textureSampleLevel(w_deriv, w_repeat, uv + vec2<f32>(0.0, du), c, 0.0).xy - s;
    return vec4<f32>(along_x, along_z) / (du * wu.sizes[c]);
}

// (`--no-caustic-detile` restores the single ripple read above) The ripple
// cascade alone repeats every 9.7 m, so its focus drew the same net of lines
// across the bed at that pitch. Sum the curvature of two decorrelated reads
// of the ripples (the second turned 63 degrees and offset; the pair scaled to
// one read's variance) and of the chop cascade, whose longer waves focus
// deeper. The sum does not repeat within any visible range. The Jacobian of
// the refracted beam over the bed is I + depth (1 - 1/n) H. `keep` scales
// each cascade's curvature (x the ripples, y the chop) for a blur of the focus.
fn w_caustic_curvature_sum(entry: vec2<f32>, keep: vec2<f32>) -> vec4<f32> {
    let amp = wg_cascade_amp(entry.x);
    let c = 0.4540; // cos 63 deg
    let s = 0.8910;
    let turned = vec2<f32>(c * entry.x - s * entry.y, s * entry.x + c * entry.y) + vec2<f32>(3.7, 5.3);
    let a = w_cascade_curvature(entry, 3u, 3.0);
    let b = w_cascade_curvature(turned, 3u, 3.0);
    // the second read's Hessian back in world axes: R^T B R
    let bxx = c * c * b.x + s * c * (b.y + b.z) + s * s * b.w;
    let bzz = s * s * b.x - s * c * (b.y + b.z) + c * c * b.w;
    let bxz = -s * c * b.x + c * c * b.z - s * s * b.y + s * c * b.w;
    let bzx = -s * c * b.x + c * c * b.y - s * s * b.z + s * c * b.w;
    let chop = w_cascade_curvature(entry, 2u, 3.0);
    return (a + vec4<f32>(bxx, bzx, bxz, bzz)) * (0.7071 * amp.w * keep.x) + chop * (amp.z * keep.y);
}

fn w_caustic_net(entry: vec2<f32>, depth: f32, keep: vec2<f32>) -> f32 {
    let h = w_caustic_curvature_sum(entry, keep);
    let k = depth * (1.0 - 1.0 / WO_IOR);
    let area = (1.0 + k * h.x) * (1.0 + k * h.w) - k * k * h.y * h.z;
    return clamp(1.0 / max(abs(area), 0.3), 0.45, 2.5);
}

fn w_caustic_detiled(entry: vec2<f32>, depth: f32) -> f32 {
    return w_caustic_net(entry, depth, vec2<f32>(1.0));
}

// (`--no-caustic-detile`: the ripple read blurred as one, `w_focus_coherence`)
// The focus on a submerged receiver, blurred per cascade: the sun's disc and
// the unresolved slopes (as `w_focus_coherence`) and the small-angle scatter
// along the beam (`scattered`, metres at the receiver) spread a focused spot,
// which erases the ripples' fine net within a few metres of depth while the
// chop's broader one, read over a 6x longer baseline, still breaks the light
// on a bed 5 to 10 m down. Each cascade keeps b^2 / (b^2 + spread^2) of its
// curvature, b its read's baseline.
fn w_caustic_soft(receiver: vec3<f32>, depth: f32, sun_up: vec3<f32>, cove: f32, scattered: f32) -> f32 {
    let entry = receiver.xz + sun_up.xz * (depth / max(sun_up.y, 0.1));
    var spread2 = scattered * scattered;
    if look.cove.w > 0.5 {
        let slope_rms = sqrt(wu.wv_mss.w) * wg_cascade_amp(entry.x).w;
        let g = depth / max(sun_up.y, 0.1) * (0.00465 + (1.0 - 1.0 / WO_IOR) * slope_rms);
        spread2 += g * g;
    }
    let b = vec2<f32>(wu.sizes.w, wu.sizes.z) * (3.0 / 256.0);
    // To first order the beam's footprint grows by depth (1 - 1/n) times the
    // curvature's trace, so the focus is 1 minus that: zero mean over the bed,
    // as a blurred caustic keeps the light it moves. (1 / |J| read at each
    // entry is not weighted by the area it lands on and brightens a deep bed.)
    let h = w_caustic_curvature_sum(entry, b * b / (b * b + spread2));
    let focus = clamp(1.0 - depth * (1.0 - 1.0 / WO_IOR) * (h.x + h.w), 0.45, 2.5);
    return mix(1.0, focus, exp(-cove * depth * 1.5));
}

// The finite sun and unresolved slopes spread a focused spot over its
// receiver. Both sides of the surface see the same footprint at the bed.
fn w_focus_coherence(x: f32, depth: f32, sun_y: f32, cove: f32) -> f32 {
    let cove_blur = exp(-cove * depth * 1.5);
    if look.cove.w < 0.5 { return cove_blur; }
    let slope_rms = sqrt(wu.wv_mss.w) * wg_cascade_amp(x).w;
    let spread = depth / max(sun_y, 0.1) * (0.00465 + (1.-1./WO_IOR)*slope_rms);
    let baseline = 3.0 * wu.sizes.w / 256.;
    return cove_blur * baseline*baseline / (baseline*baseline + spread*spread);
}

// ---- the look's cascaded sun shadow (look_light.wgsl `lk_shadow`) ----

fn w_shadow(world: vec3<f32>, ng: vec3<f32>) -> f32 {
    let vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    let split = look.cascade_split;
    if (look.key_dir.w <= 0.0) {
        return 1.0;
    }
    // past the cascades the far sun shadow map (far_shadow.wgsl, `--far-shadows`): the city's shadow on the bay.
    let far = lk_far_on();
    if (vd >= split.z) {
        if (!far) {
            return 1.0;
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
    let b = look.cascade_bias[c];
    let p = world + ng * b.x;
    let clip = look.cascade_vp[c] * vec4<f32>(p, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let z = clip.z + b.y;
    let texel = 1.0 / f32(textureDimensions(lk_shadow_map).x);
    let h = 0.5 * texel;
    let vis = 0.25 * (textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(-h, -h), c, z)
        + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(h, -h), c, z)
        + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(-h, h), c, z)
        + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(h, h), c, z));
    let fade = lk_smooth(split.w, split.z, vd);
    if (far && fade > 0.0) {
        return mix(1.0, mix(vis, lk_far_shadow(world, ng), fade), look.key_dir.w);
    }
    return mix(1.0, mix(vis, 1.0, fade), look.key_dir.w);
}

// The environment's irradiance (look_light.wgsl `lk_sh`).
fn w_sh(n: vec3<f32>) -> vec3<f32> {
    let x = n.x;
    let y = n.y;
    let z = n.z;
    var e = look.sh[0].xyz * 0.282095;
    e = e + look.sh[1].xyz * (0.488603 * y) + look.sh[2].xyz * (0.488603 * z) + look.sh[3].xyz * (0.488603 * x);
    e = e + look.sh[4].xyz * (1.092548 * x * y) + look.sh[5].xyz * (1.092548 * y * z) + look.sh[6].xyz * (0.315392 * (3.0 * z * z - 1.0));
    e = e + look.sh[7].xyz * (1.092548 * x * z) + look.sh[8].xyz * (0.546274 * (x * x - y * y));
    return max(e, vec3<f32>(0.0));
}

// ---- the scene probe (facade_age.wgsl `fa_probe_sample`) ----

fn w_probe_sample(d: vec3<f32>, lod: f32) -> vec3<f32> {
    let a = abs(d);
    var f = 0u;
    var fw = vec3<f32>(1.0, 0.0, 0.0);
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (a.x >= a.y && a.x >= a.z) {
        f = select(1u, 0u, d.x > 0.0);
        fw = vec3<f32>(sign(d.x), 0.0, 0.0);
    } else if (a.y >= a.z) {
        f = select(3u, 2u, d.y > 0.0);
        fw = vec3<f32>(0.0, sign(d.y), 0.0);
        up = vec3<f32>(0.0, 0.0, -sign(d.y));
    } else {
        f = select(5u, 4u, d.z > 0.0);
        fw = vec3<f32>(0.0, 0.0, sign(d.z));
    }
    let right = cross(fw, up);
    let k = 1.0 / max(dot(d, fw), 1e-6);
    let uv = vec2<f32>(dot(d, right) * k * 0.5 + 0.5, 0.5 - dot(d, up) * k * 0.5);
    return textureSampleLevel(w_probe, w_probe_samp, uv, f, lod).rgb;
}

// ---- screen helpers ----

fn w_to_screen(p: vec3<f32>) -> vec3<f32> {
    let c = wu.view_proj * vec4<f32>(p, 1.0);
    let ndc = c.xyz / max(c.w, 1e-4);
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, c.w);
}

// View depth (along the camera's forward axis) of what the frame holds at uv;
// 1e9 for the sky.
fn w_scene_depth(uv: vec2<f32>) -> f32 {
    let px = vec2<i32>(clamp(uv, vec2<f32>(0.0), vec2<f32>(0.99999)) * vec2<f32>(w_active_dims()));
    let d = textureLoad(w_depth, px, 0);
    if (d <= 0.0) {
        return 1e9;
    }
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = wu.inv_view_proj * ndc;
    let p = w.xyz / w.w;
    return max(dot(p - wu.cam.xyz, wu.fwd.xyz), 1e-9 / d); // past the far plane the far layer's depth is 1e-9 / view depth
}

fn w_view_depth(p: vec3<f32>) -> f32 {
    return dot(p - wu.cam.xyz, wu.fwd.xyz);
}

fn w_edge(uv: vec2<f32>) -> f32 {
    return wg_smooth(0.0, WS_UV_EDGE, uv.x) * wg_smooth(0.0, WS_UV_EDGE, 1.0 - uv.x) * wg_smooth(0.0, WS_UV_EDGE, uv.y) * wg_smooth(0.0, WS_UV_EDGE, 1.0 - uv.y);
}

// The reflection march (water-surface.js `buildReflectionMarch`, tidewater's
// `_waterSSR`): growing view-space steps scaled by the fragment's range, a
// thickness test over the last step, bisection, the touch test. Returns
// (uv, weight).
fn w_march(origin: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let range = w_view_depth(origin);
    let step_scale = max(range / WS_MARCH_REF, 1.0);
    var t = step_scale * WS_MARCH_START;
    var dt = step_scale * WS_MARCH_FIRST;
    var prev_t = 0.0;
    var hit = false;
    for (var i = 0u; i < WS_MARCH_STEPS; i = i + 1u) {
        prev_t = t;
        t = t + dt;
        dt = dt * WS_MARCH_GROWTH;
        let p = origin + dir * t;
        let s = w_to_screen(p);
        let rz = w_view_depth(p);
        if (s.x < 0.0 || s.x > 1.0 || s.y < 0.0 || s.y > 1.0 || rz < 0.1) {
            break;
        }
        let sz = w_scene_depth(s.xy);
        let thickness = max(dt * 1.3, max(t * 0.08, 0.3));
        if (rz > sz && rz - sz < thickness) {
            hit = true;
            break;
        }
    }
    if (!hit) {
        return vec3<f32>(0.5, 0.5, 0.0);
    }
    var a = prev_t;
    var b = t;
    for (var i = 0u; i < WS_MARCH_REFINE; i = i + 1u) {
        let m = (a + b) * 0.5;
        let p = origin + dir * m;
        if (w_view_depth(p) > w_scene_depth(w_to_screen(p).xy)) {
            b = m;
        } else {
            a = m;
        }
    }
    let hp = origin + dir * b;
    let s = w_to_screen(hp);
    let gap = abs(w_scene_depth(s.xy) - w_view_depth(hp));
    let touch = wg_smooth(max(b * 0.04, 0.4), max(b * 0.02, 0.2), gap);
    let above_sea = wg_smooth(wu.grid.z - 0.15, wu.grid.z + 0.35, hp.y);
    let facing = wg_smooth(0.5, 0.1, -dot(dir, wu.fwd.xyz));
    let span = step_scale * WS_MARCH_SPAN;
    let in_reach = wg_smooth(span, span * 0.8, b);
    return vec3<f32>(s.xy, w_edge(s.xy) * facing * touch * above_sea * in_reach);
}

// (brdf) the reflection march in even steps across the screen (the
// perspective-correct screen-space traversal of McGuire and Mara 2014, JCGT
// 3(4)): the mirror ray from the surface to where it leaves the frame, its
// depth carried as 1/w (linear on the screen), 20 steps started at a
// per-pixel offset that moves with the frame's jitter (the temporal resolve
// averages the step pattern away) and a bisection. The
// march above grows its steps with distance, so from a high eye a far shore
// was hit or missed by whole steps, and its mirror image stood in screen-aligned
// blocks; even screen steps find a hill or a tower wherever its image lies.
// Returns (uv, weight).
fn w_march2(origin: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
    let dir = normalize(vec3<f32>(r.x, max(r.y, 0.002), r.z)); // (a ray below the horizon meets the next wave, not the bottom)
    let range = w_view_depth(origin);
    let c0 = wu.view_proj * vec4<f32>(origin, 1.0);
    var c1 = wu.view_proj * vec4<f32>(origin + dir * (range * 40.0 + 4000.0), 1.0);
    if (c0.w <= 0.05) {
        return vec3<f32>(0.5, 0.5, 0.0);
    }
    // the segment clipped to the near side and to the frame (clip coordinates are linear along it)
    var u_end = 1.0;
    if (c1.w < 0.05) {
        u_end = (c0.w - 0.05) / max(c0.w - c1.w, 1e-6);
    }
    let dc = c1 - c0;
    for (var k = 0; k < 2; k = k + 1) {
        let a0 = select(c0.x, c0.y, k == 1);
        let da = select(dc.x, dc.y, k == 1);
        // a0 + u da = +-(c0.w + u dw)
        let up = (c0.w - a0) / (da - dc.w);
        let dn = (-c0.w - a0) / (da + dc.w);
        if (up > 0.0 && (da - dc.w) > 0.0) {
            u_end = min(u_end, up);
        }
        if (dn > 0.0 && (da + dc.w) < 0.0) {
            u_end = min(u_end, dn);
        }
    }
    let ce = c0 + dc * u_end;
    let k0 = 1.0 / c0.w;
    let k1 = 1.0 / ce.w;
    let n0 = c0.xy * k0;
    let n1 = ce.xy * k1;
    let steps = 20;
    // (interleaved gradient noise, Jimenez 2014, on the pixel, shifted by this frame's jitter)
    let px = floor(w_frag_px) + skyu.jitter.xy * 977.0;
    let jit = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
    var prev_s = 0.0;
    var hit_s = -1.0;
    for (var i = 1; i <= steps; i = i + 1) {
        let sp = min((f32(i) - jit) / f32(steps), 1.0);
        let nd = mix(n0, n1, sp);
        let uv = vec2<f32>(nd.x * 0.5 + 0.5, 0.5 - nd.y * 0.5);
        let rz = 1.0 / mix(k0, k1, sp);
        let sz = w_scene_depth(uv);
        let dz = rz - sz;
        // behind the surface there, by less than the surface's own spread over the step
        let thick = max(abs(rz - 1.0 / mix(k0, k1, prev_s)) * 1.5, rz * 0.03 + 0.5);
        if (sz < 1e8 && dz > 0.0 && dz < thick) {
            hit_s = sp;
            break;
        }
        prev_s = sp;
    }
    if (hit_s < 0.0) {
        return vec3<f32>(0.5, 0.5, 0.0);
    }
    var a = prev_s;
    var b = hit_s;
    for (var i = 0; i < 4; i = i + 1) {
        let m = 0.5 * (a + b);
        let nd = mix(n0, n1, m);
        let uv = vec2<f32>(nd.x * 0.5 + 0.5, 0.5 - nd.y * 0.5);
        if (1.0 / mix(k0, k1, m) > w_scene_depth(uv)) {
            b = m;
        } else {
            a = m;
        }
    }
    let nd = mix(n0, n1, b);
    let uv = vec2<f32>(nd.x * 0.5 + 0.5, 0.5 - nd.y * 0.5);
    // the point the ray reached (its view depth along the ray's own line), over the sea
    let kz = mix(k0, k1, b);
    let cp = mix(c0, ce, (b * k1) / mix(k0, k1, b) * 1.0); // (clip point at that screen place: u = s k1 / k(s))
    let hp = (wu.inv_view_proj * vec4<f32>(cp.xyz / cp.w, 1.0));
    let hy = hp.y / hp.w;
    let above_sea = wg_smooth(wu.grid.z - 0.15, wu.grid.z + 0.35, hy);
    let gap = abs(w_scene_depth(uv) - 1.0 / kz);
    let touch = wg_smooth(max(0.06 / kz, 1.0), max(0.03 / kz, 0.5), gap);
    return vec3<f32>(uv, w_edge(uv) * above_sea * touch);
}

// The frame at the reflected ray's vanishing point, depth-tested
// (`buildVanishingPointTap`).
fn w_far_tap(origin: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let c = wu.view_proj * vec4<f32>(dir, 0.0);
    let ndc = c.xy / max(c.w, 1e-4);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let inside = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let range = w_view_depth(origin);
    let scene_range = w_scene_depth(inside);
    let beyond = wg_smooth(range * WS_FAR_BEYOND.x + WS_FAR_BEYOND.y, range * WS_FAR_BEYOND.z + WS_FAR_BEYOND.w, scene_range);
    let ahead = wg_smooth(WS_FAR_AHEAD.x, WS_FAR_AHEAD.y, dot(dir, wu.fwd.xyz));
    let rising = wg_smooth(WS_FAR_RISE.x, WS_FAR_RISE.y, dir.y);
    // geometry only; where it lands on sky the drawn sky (`w_drawn_sky`) stands.
    let valid = select(0.0, 1.0, c.w > 1e-4 && scene_range < 1e8);
    return vec3<f32>(inside, beyond * ahead * rising * w_edge(uv) * valid);
}

// ---- (ppr) the projected reflection (water_ppr.wgsl) ----

// the source pixel of the mirror image at pixel q, or x -1
fn w_ppr_src(q: vec2<i32>) -> vec2<i32> {
    let dims = w_active_dims();
    if (any(q < vec2<i32>(0)) || any(q >= dims)) {
        return vec2<i32>(-1);
    }
    let stride = textureDimensions(w_depth).x;
    let v = w_ppr[u32(q.y) * stride + u32(q.x)];
    if (v == 0u) {
        return vec2<i32>(-1);
    }
    return vec2<i32>(q.x + i32(v & 1023u) - 512, q.y - i32((v >> 10u) & 2047u));
}

// the same with the one-pixel holes of a one-to-one projection filled from neighbours
fn w_ppr_src3(q: vec2<i32>) -> vec2<i32> {
    var s = w_ppr_src(q);
    if (s.x < 0) {
        s = w_ppr_src(q + vec2<i32>(0, 1));
    }
    if (s.x < 0) {
        s = w_ppr_src(q - vec2<i32>(0, 1));
    }
    return s;
}

// the world point the frame holds at a pixel (the far layer's depth form included)
fn w_px_world(q: vec2<i32>) -> vec3<f32> {
    let dims = vec2<f32>(w_active_dims());
    let d = max(textureLoad(w_depth, q, 0), 1e-30);
    let uv = (vec2<f32>(q) + 0.5) / dims;
    return w_world_at_depth(uv, d);
}

// A valid history tap supplies the entire colour, including last frame's haze.
fn w_ppr_colour(uv: vec2<f32>) -> vec3<f32> {
    if (skyu.flags.x != 0u && skyu.taa.y > 0.5) {
        let pu = w_prev_uv(uv);
        if (all(pu > vec2<f32>(0.0)) && all(pu < vec2<f32>(1.0))) {
            return w_mirror_history(pu);
        }
    }
    return textureSampleLevel(w_scene, w_clamp, w_scene_uv(uv), 0.0).rgb;
}

const W_PPR_SMEAR_WEIGHTS = array<f32, 4>(0.4, 0.27, 0.2, 0.13);

// a number in 0..1 that differs pixel by pixel and frame by frame (interleaved
// gradient noise, Jimenez 2014): where a mirror tap falls between its
// neighbours, so no source repeats as a stripe or ends on one row
fn w_ppr_ign(frag: vec2<f32>) -> f32 {
    let p = floor(frag) + skyu.jitter.xy * 977.0;
    return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
}
// What the mirror shows of the frame's geometry along the reflected ray r
// from the water at `world` (this fragment at `frag`): the flat mirror's
// source here gives the distance to what stands in the mirror; the wave-tilted
// ray carried that far and mirrored under the sea is where its image lies, and
// the source written there is what this facet reflects. Four taps down the
// frame from it over the reflection's smear (the chop the pixel does not
// resolve stretches an image down the water), each its own source, read in the
// resolved last frame (its haze and fog) as the march's taps are. Returns
// (rgb, coverage of the taps x the screen-edge fade).
fn w_ppr_reflect(world: vec3<f32>, r: vec3<f32>, frag: vec2<f32>, smear: f32) -> vec4<f32> {
    let dims = vec2<f32>(w_active_dims());
    let s0 = w_ppr_src3(vec2<i32>(frag));
    let rm = vec3<f32>(r.x, -max(r.y, 0.002), r.z);
    var c = wu.view_proj * vec4<f32>(rm, 0.0);
    if (s0.x >= 0) {
        let t0 = length(w_px_world(s0) - world);
        c = wu.view_proj * vec4<f32>(world + rm * t0, 1.0);
    }
    if (c.w <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let uvq = vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    var col = vec3<f32>(0.0);
    var hits = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let uk = uvq + vec2<f32>(0.0, smear * max(f32(k) + w_ppr_ign(frag) - 0.5, 0.0) * 0.5);
        let sk = w_ppr_src3(vec2<i32>(floor(uk * dims)));
        if (sk.x >= 0) {
            let su = (vec2<f32>(sk) + 0.5) / dims;
            let tap = w_ppr_colour(su);
            col = col + tap * W_PPR_SMEAR_WEIGHTS[k];
            hits = hits + W_PPR_SMEAR_WEIGHTS[k];
        }
    }
    if (hits <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(col / hits, hits * w_edge(uvq));
}

// (iteration 2, beach profiles) the diffuse attenuation the stirred-up sand
// adds over a beach's shallows (1/m): with the bay's own, the sand under a
// metre of swash water is about a tenth seen (both ways), as a Secchi depth of
// about a metre gives (Kd ~ 1.7 / Secchi depth, Poole and Atkins 1929, J. Mar.
// Biol. Assoc. UK 16, 297; the metre INFERRED for a beach's swash zone)
const WB_NEAR_KD: f32 = 1.2;

// (iteration 2, ppr blur) one facet's tap of the mirror: the reflected ray
// `r` from the water at `world` carried `t0` (the distance to what the flat
// mirror shows here, from the projected reflection's source) to the point it
// reaches there, read where the frame shows that point above the water when the
// frame's surface there stands at that distance (within a quarter of it: the
// facet's ray meets what the flat mirror met, a little higher or lower on it),
// in the resolved last frame. A ray that passes over it (a tower's top) or
// meets nothing in the frame is the sky's. The frame above the water holds
// what the mirror image under it may not (a tall tower's image runs off the
// bottom of the frame). Returns (rgb, cover x the screen-edge fade).
fn w_ppr_tap(world: vec3<f32>, r: vec3<f32>, t0: f32) -> vec4<f32> {
    if (t0 <= 0.0) {
        return vec4<f32>(0.0);
    }
    let q = world + vec3<f32>(r.x, max(r.y, 0.002), r.z) * t0;
    let c = wu.view_proj * vec4<f32>(q, 1.0);
    if (c.w <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let uvq = vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    if (any(uvq <= vec2<f32>(0.0)) || any(uvq >= vec2<f32>(1.0))) {
        return vec4<f32>(0.0);
    }
    let qd = w_view_depth(q);
    let sd = w_scene_depth(uvq);
// sf:LIQUID_PHYSICS_ALL-
    let near = 1.0 - wg_smooth(0.15, 0.3, abs(sd - qd) / max(qd, 1e-3));
// sf:end
// sf:LIQUID_PHYSICS_ALL+
    let near = 1.0 - wg_smooth(0.22, 0.45, abs(sd - qd) / max(qd, 1e-3));
// sf:end
    if (near <= 0.0) {
        return vec4<f32>(0.0);
    }
    let tap = w_ppr_colour(uvq);
    return vec4<f32>(max(tap, vec3<f32>(0.0)), near * w_edge(uvq));
}

// ---- the surface ----

struct Shade {
    // radiance leaving the surface toward the eye, the scene term excluded
    own: vec3<f32>,
    // what multiplies the scene behind (transmittance, Fresnel, foam, fog)
    through: vec3<f32>,
    // where the refracted bottom is read in the copy
    uv: vec2<f32>,
    // the scene's mirror image (copy pass only) weight and uv
    mirror_uv: vec2<f32>,
    mirror_w: f32,
    // the reflection's weight (Fresnel x (1 - foam) x (1 - fog)) and the sky it stands in for
    refl_k: f32,
    sky: vec3<f32>,
    smear: f32,
    // (iteration 2, ppr blur) 1 when the projected reflection is already in `sky` (each facet's own tap)
    ppr_in: f32,
    // this facet faces the eye enough to show a light above it (a column's dash)
    dash: f32,
    // the facet's tilt across the view (its normal's screen-sideways part)
    side: f32,
    // how near the mirror direction is to the sun (the glare round it)
    sun_near: f32,
    // (ppr) the reflected ray
    r: vec3<f32>,
    // (diagnostics, EO_WATER_DEBUG 6 to 8) the body's light, the glint, (Fresnel, reflection weight, fog)
    body: vec3<f32>,
    gl: vec3<f32>,
    terms: vec3<f32>,
};

fn w_capillary(p: vec2<f32>, bands: vec2f) -> vec2<f32> {
    let a0 = 0.63;
    let a1 = 2.14;
    let r0 = vec2<f32>(p.x * cos(a0) - p.y * sin(a0), p.x * sin(a0) + p.y * cos(a0)) * WC_RATE.x;
    let r1 = vec2<f32>(p.x * cos(a1) - p.y * sin(a1), p.x * sin(a1) + p.y * cos(a1)) * WC_RATE.y;
    let g0 = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(r0, 3u), 3u, 0.0).xy;
    let g1 = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(r1, 3u), 3u, 0.0).xy;
    let b0 = vec2<f32>(g0.x * cos(a0) + g0.y * sin(a0), -g0.x * sin(a0) + g0.y * cos(a0));
    let b1 = vec2<f32>(g1.x * cos(a1) + g1.y * sin(a1), -g1.x * sin(a1) + g1.y * cos(a1));
    return b0 * (WC_GAIN.x * bands.x) + b1 * (WC_GAIN.y * bands.y);
}

// (`--foam-lace`) Near foam as photographs of surf show what a breaker leaves:
// thin connected strands 1 to 4 cm wide, broken and varying, round holes of
// about 8 to 60 cm that are larger where the foam is old and thin, the cells
// drawn out along the current, bubbles clumped where strands gather, and
// closed soft mounds where it is fresh. Its outline tears within the foam
// mask and never follows the mask's edge. Mirrored on the CPU to judge it
// (work/WATER/lace/lace.py). Sizes INFERRED from photographs.
//
// An integer hash: fract(sin(x) 43758) lost all its precision at the world's
// cell numbers (tens of thousands) and put every cell's point in the same
// place, which drew a square net.
fn w_pcg2(c: vec2<i32>, seed: u32) -> vec2<f32> {
    var v = vec2<u32>(c) * 1664525u + vec2<u32>(1013904223u + seed, 1013904223u);
    v.x = v.x + v.y * 1664525u;
    v.y = v.y + v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x = v.x + v.y * 1664525u;
    v.y = v.y + v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    return vec2<f32>(v >> vec2<u32>(8u)) / 16777216.0;
}

fn w_vn(p: vec2<f32>, seed: u32) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let u = f * f * (3.0 - 2.0 * f);
    let i = vec2<i32>(fl);
    let a = w_pcg2(i, seed).x;
    let b = w_pcg2(i + vec2<i32>(1, 0), seed).x;
    let c = w_pcg2(i + vec2<i32>(0, 1), seed).x;
    let d = w_pcg2(i + vec2<i32>(1, 1), seed).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// the curl of value noise at `freq` per metre: a swirl with no sources
fn w_curl(q: vec2<f32>, freq: f32, seed: u32) -> vec2<f32> {
    let x = q * freq;
    let dx = (w_vn(x + vec2<f32>(0.1, 0.0), seed) - w_vn(x - vec2<f32>(0.1, 0.0), seed)) / 0.2;
    let dy = (w_vn(x + vec2<f32>(0.0, 0.1), seed) - w_vn(x - vec2<f32>(0.0, 0.1), seed)) / 0.2;
    return vec2<f32>(dy, -dx);
}

// strands of cells `size` m across, half width `h` (m): (cover, ridge);
// `dx`, `dy` the pixel's steps in the cells' frame
fn w_lace_cells(q: vec2<f32>, size: f32, h: f32, dx: vec2<f32>, dy: vec2<f32>) -> vec2<f32> {
    let g = q / size;
    let fl = floor(g);
    let f = g - fl;
    let i = vec2<i32>(fl);
    var d1 = 8.0;
    var d2 = 8.0;
    var r1 = vec2<f32>(0.0);
    var r2 = vec2<f32>(0.0);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let r = vec2<f32>(f32(x), f32(y)) + w_pcg2(i + vec2<i32>(x, y), 77u) - f;
            let d = length(r);
            if (d < d1) {
                d2 = d1;
                r2 = r1;
                d1 = d;
                r1 = r;
            } else if (d < d2) {
                d2 = d;
                r2 = r;
            }
        }
    }
    let across = normalize(r2 - r1 + vec2<f32>(1e-5, 0.0));
    let e = (d2 - d1) * 0.5 * size;
    let fw = max(abs(dot(across, dx)) + abs(dot(across, dy)), 1e-4);
    // softer on the lee side of a strand
    let soft = fw + h * 1.6 * clamp(-across.x, 0.0, 1.0);
    var s = clamp((h - e) / soft + 0.5, 0.0, 1.0) - clamp((-h - e) / soft + 0.5, 0.0, 1.0);
    // cells finer than the pixel: the mean
    s = mix(s, clamp(3.2 * h / size, 0.0, 1.0), wg_smooth(0.3 * size, 0.8 * size, fw));
    return vec2<f32>(s, 1.0 - clamp(e / max(h, 1e-4), 0.0, 1.0));
}

// (cover, relief) of the foam at `p` where its mask covers `cov`
fn w_foam_cells(p: vec2<f32>, t: f32, cov: f32) -> vec2<f32> {
    let cur = w_sea_wind_dir(p.x);
    let q = p - cur * (0.3 * t);
    // curl warp: bends about a metre long, tears of a decimetre, so no
    // strand runs straight for two holes
    let wq = q + w_curl(q, 1.3, 3u) * 0.20 + w_curl(q, 4.1, 5u) * 0.05 + w_curl(q, 13.0, 9u) * 0.012;
    // the current's frame, the cells drawn out 2.4 times along it
    let along = vec2<f32>(cur.x / 2.4, cur.y / 2.4);
    let cross_c = vec2<f32>(-cur.y, cur.x);
    let uv = vec2<f32>(dot(wq, along), dot(wq, cross_c));
    let dx = vec2<f32>(dot(w_wdx, along), dot(w_wdx, cross_c));
    let dy = vec2<f32>(dot(w_wdy, along), dot(w_wdy, cross_c));
    let wid = w_vn(q * 3.1, 11u);
    let h = 0.005 + 0.020 * wid * wid + 0.006 * w_vn(q * 11.0, 13u);
    let broken = wg_smooth(0.14, 0.34, w_vn(q * 6.3, 17u));
    let age = 1.0 - wg_smooth(0.15, 0.6, cov);
    // three sizes mixed by patch, larger where the foam is old
    let pick = w_vn(q * 1.7, 23u) * 0.75 + w_vn(q * 4.3, 59u) * 0.25 + 0.4 * (age - 0.5);
    let w1 = 1.0 - wg_smooth(0.34, 0.46, pick);
    let w3 = wg_smooth(0.54, 0.66, pick);
    let w2 = clamp(1.0 - w1 - w3, 0.0, 1.0);
    let thread = w3 * wg_smooth(0.55, 0.75, w_vn(q * 2.2, 29u));
    var small = vec2<f32>(0.0);
    var l = vec2<f32>(0.0);
    if (w1 > 0.0 || thread > 0.0) {
        small = w_lace_cells(uv, 0.11, h * 0.8, dx, dy);
        l += small * w1;
    }
    if (w2 > 0.0) {
        l += w_lace_cells(uv, 0.24, h, dx, dy) * w2;
    }
    if (w3 > 0.0) {
        l += w_lace_cells(uv + vec2<f32>(3.7, 1.3), 0.52, h * 1.25, dx, dy) * w3;
    }
    // a few fine threads inside the large holes
    let s = max(l.x, small.x * 0.55 * thread) * (0.25 + 0.75 * broken);
    // the patch's own outline: torn and gradual, never the mask's edge
    let tear = w_vn(wq * 2.6, 31u) * 0.6 + w_vn(wq * 7.0, 37u) * 0.4;
    let here = wg_smooth(tear * 0.55 - 0.12, tear * 0.55 + 0.18, cov);
    let veil = 0.22 * wg_smooth(0.05, 0.55, cov) * w_vn(uv * 9.0, 41u);
    var cover = clamp(s * here * wg_smooth(0.0, 0.2, cov) + veil * (1.0 - s), 0.0, 1.0);
    let raft = wg_smooth(0.60, 0.80, w_vn(wq * 3.3, 61u) * 0.7 + w_vn(wq * 9.0, 67u) * 0.3) * wg_smooth(0.15, 0.5, cov) * here;
    cover = mix(cover, 0.75, raft * clamp(s * 2.0 + 0.45, 0.0, 1.0));
    // fresh foam is closed: soft mounds
    let fresh = wg_smooth(0.55, 0.85, cov + 0.25 * (tear - 0.5));
    let px = max(abs(w_wdx.x) + abs(w_wdy.x), abs(w_wdx.y) + abs(w_wdy.y));
    let fine = 1.0 - wg_smooth(0.008, 0.025, px);
    let mound = w_vn(q * 14.0, 43u) * 0.6 + w_vn(q * 37.0, 47u) * 0.4 * fine;
    cover = mix(cover, 0.93 + 0.07 * mound, fresh);
    let bubble = w_vn(q * 75.0, 53u) * fine;
    let relief = select(clamp(l.y * 0.6 + bubble * 0.5, 0.0, 1.0), mound, fresh > 0.5);
    return vec2<f32>(cover, relief);
}

// (`--foam-lace`) capillary ripples of 2 to 5 cm: each kept while the pixel
// holds it along the wave's own direction, so at a grazing eye the crests
// running away from it stay where the one mip for both ways had dropped all.
fn w_ripples_cm(p: vec2<f32>, t: f32) -> vec2<f32> {
    var lengths = array<f32, 6>(0.048, 0.037, 0.029, 0.023, 0.041, 0.019);
    var turns = array<f32, 6>(-0.7, 0.4, -0.1, 0.9, 1.45, -1.35);
    let wind = w_sea_wind_dir(p.x);
    let warp = vec2<f32>(mx_noise(vec3<f32>(p * 7.0, t * 0.7)), mx_noise(vec3<f32>(p.yx * 7.0 + 3.0, t * 0.7))) * 0.035;
    var s = vec2<f32>(0.0);
    for (var i = 0; i < 6; i = i + 1) {
        let c = cos(turns[i]);
        let n = sin(turns[i]);
        let dir = vec2<f32>(wind.x * c - wind.y * n, wind.x * n + wind.y * c);
        let k = 6.2831853 / lengths[i];
        let px = (abs(dot(dir, w_wdx)) + abs(dot(dir, w_wdy))) / lengths[i];
        let keep = 1.0 - wg_smooth(0.25, 0.55, px);
        if (keep <= 0.0) {
            continue;
        }
        // omega^2 = g k + (sigma / rho) k^3
        let om = sqrt(9.81 * k + 7.3e-5 * k * k * k);
        s += dir * (0.045 * keep * cos(k * dot(dir, p + warp) - om * t + f32(i) * 1.9));
    }
    return s;
}

const WS_CHOP_OCTAVES = array<vec3<f32>, 3>(WS_OCT0, WS_OCT1, WS_OCT2);
fn w_chop(p: vec2<f32>, t: f32, footprint: f32, fine_fade: f32, rough: f32) -> vec2<f32> {
    var sx = 0.0;
    var sz = 0.0;
    // The chop (v15): three octaves of noise slope at non-harmonic spacings,
    // each turned off the wind and drifting at its own phase speed, scaled by
    // a travelling patchiness.
    if (fine_fade > 0.0) {
        let patchy = mx_noise(vec3<f32>((p.x - t * WS_WIND_DIR.x * 1.4) / WS_PATCH_M, (p.y - t * WS_WIND_DIR.y * 1.4) / WS_PATCH_M, t * 0.03));
        let ruffle = rough * mix(WS_PATCH_RANGE.x, WS_PATCH_RANGE.y, wg_smooth(-0.3, 0.35, patchy));
        for (var i = 0u; i < 3u; i = i + 1u) {
            let o = WS_CHOP_OCTAVES[i];
            let lam = 1.0 / (max(WS_CHOP_ALONG, WS_CHOP_CROSS) * o.x);
            let fade = fine_fade * (1.0 - wg_smooth(lam * WS_RESOLVE.x, lam * WS_RESOLVE.y, footprint));
            if (fade <= 0.0) {
                continue;
            }
            let ax = WS_WIND_DIR.x * cos(o.y) - WS_WIND_DIR.y * sin(o.y);
            let az = WS_WIND_DIR.x * sin(o.y) + WS_WIND_DIR.y * cos(o.y);
            let drift_v = WS_CHOP_DRIFT / sqrt(o.x);
            let dx0 = p.x - t * ax * drift_v;
            let dz0 = p.y - t * az * drift_v;
            let nt = t * 0.55 * sqrt(o.x) + f32(i) * 17.3;
            let step = WS_CHOP_STEP / o.x;
            let p0 = vec3<f32>((dx0 * ax + dz0 * az) * WS_CHOP_ALONG * o.x, (-dx0 * az + dz0 * ax) * WS_CHOP_CROSS * o.x, nt);
            let xs = dx0 + step;
            let p1 = vec3<f32>((xs * ax + dz0 * az) * WS_CHOP_ALONG * o.x, (-xs * az + dz0 * ax) * WS_CHOP_CROSS * o.x, nt);
            let zs = dz0 + step;
            let p2 = vec3<f32>((dx0 * ax + zs * az) * WS_CHOP_ALONG * o.x, (-dx0 * az + zs * ax) * WS_CHOP_CROSS * o.x, nt);
            let origin = floor(p0);
            let cell = mx_cell(vec3i(origin));
            let n0 = mx_sample(cell, p0 - origin);
            let n1 = mx_nearby(p1, origin, cell);
            let n2 = mx_nearby(p2, origin, cell);
            let gain = fade * (WS_CHOP_GAIN * sqrt(o.z) * WS_CHOP_UNDER_FFT / o.x) * ruffle;
            sx = sx + (n1 - n0) / step * gain;
            sz = sz + (n2 - n0) / step * gain;
        }
    }
    return vec2<f32>(sx, sz);
}

// (`--volumetric-clouds`) Unclamped cloud-shadow transmittance over water:
// x: raw direct-beam transmittance (0..1, without the 0.10 diffuse ground floor so solar glitter
//    fully extinguishes under thick cumulus cores);
// y: broken-cumulus shadow depth (0..1, fading cleanly to 0 under continuous overcast/storm or night).
fn w_vc_cloud_shadow(world: vec3<f32>, l: vec3<f32>) -> vec2<f32> {
    if (!sky_on(skyu.flags.x, SKY_CLOUD_SHADOWS) || l.y <= 0.02 || skyu.cloud0.z <= 0.0) {
        return vec2<f32>(1.0, 0.0);
    }
    let stratus = clamp((skyu.cloud0.z - 0.72) / 0.22, 0.0, 1.0);
    if (stratus >= 0.999) {
        return vec2<f32>(skyu.beam.x, 0.0);
    }
    let span = SKY_CSHADOW_RES * SKY_CSHADOW_TEXEL;
    let g = world.xz - l.xz * (world.y - SKY_SEA_Y) / max(l.y, 0.02);
    let raw = textureSampleLevel(sky_cshadow, sky_rep, g / span, 0.0).r;
    let fade = (1.0 - smoothstep(0.42, 0.48, length(g - look.cam_pos.xz) / span)) * smoothstep(0.04, 0.14, l.y);
    let tr = mix(1.0, clamp(raw, 0.0, 1.0), fade);
    let day_w = 1.0 - smoothstep(0.35, 0.75, skyu.night.z);
    let sh_depth = (1.0 - tr) * (1.0 - stratus) * day_w;
    return vec2<f32>(mix(tr, skyu.beam.x, stratus), sh_depth);
}

const W_WALL_TAPS = array<f32, 3>(3.0, 9.0, 20.0);
const W_FACET_NODES = array<f32, 6>(-2.0, -1.2, -0.4, 0.4, 1.2, 2.0);
// (`--bay-colour`) remote-sensing reflectance (1/sr) of the bay at the render's
// 610, 550 and 460 nm (eo-water optics.rs `RGB_NM`), about 20 g/m3 of
// suspended matter.
// - SPECTRUM SHAPE, measured: Fichot et al. 2016 (Environ. Sci. Technol. 50,
//   573, doi 10.1021/acs.est.5b03518), the airborne PRISM spectrum at station 2
//   of the San Francisco Bay-Delta (21 FNU, 3.4 mg/L DOC, 1.2 ug/L chlorophyll),
//   read off the figure to about 0.0005: 0.0214, 0.0229, 0.0128, and 0.0189 at
//   665 nm. That station is in the eastern estuary, not the central bay.
// - LEVEL: Nechad, Ruddick and Park 2010 (Remote Sens. Environ. 114, 854),
//   SPM = A rw / (1 - rw / C) + B at 665 nm with A 355.85, B 1.74 g/m3 and
//   C 0.1728 (the values as later papers and ACOLITE-style processing list
//   them): SPM 20 gives rw 0.0396, Rrs 0.0126. The spectrum is scaled to that,
//   by 0.666. SPM 20 is the middle of the 10-30 mg/L eo-water optics.rs takes
//   from USGS at Alcatraz.
// ESTIMATES: carrying the shape to the central bay; the shallows' plume (the
// same hue, at the old plume's brightness) and the silt's fifth more.
const W_BAY_SPM_RRS: vec3<f32> = vec3<f32>(0.0143, 0.0153, 0.0085);
const W_BAY_SPM_PLUME: vec3<f32> = vec3<f32>(0.076, 0.082, 0.046);
fn w_shade(world: vec3<f32>, base: vec2<f32>, frag: vec4<f32>, with_copy: bool) -> Shade {
    let t = wu.cam.w;
    w_frag_px = frag.xy;
    if (wv_feat(8192u)) {
        w_fm = vec4<f32>(0.0, 0.5, 0.0, 0.5);
        w_fm_frame = vec4<f32>(0.0);
        w_fm_speed = 0.0;
        w_lace_fm = vec4<f32>(0.0);
    }
    let wdx = dpdx(world.xz);
    let wdy = dpdy(world.xz);
    w_wdx = wdx;
    w_wdy = wdy;
    let footprint = clamp(max(length(wdx), length(wdy)), 0.0, 64.0);
    let wave_pixel = wc_footprint(world.xz - wu.cam.xz, wdx, wdy);
    let fwd_h = wave_pixel.xy;
    let crs_h = vec2f(-fwd_h.y, fwd_h.x);
    w_fp_lat = wave_pixel.z;
    w_fp_along = wave_pixel.w;
    w_expo_set(base); // (exposure)
    let fs = w_field_at(base);
    let signed = fs.x;
    let beach = fs.y;
    // The mask (ocean-open-sea.js): past the zero line by FAR_SHORE_REACH_M,
    // by 60 m where the nearest shore is a beach. Land above the sea hides
    // the rest by depth.
    var mask = select(wu.flags.z, wu.probe.w, beach > 0.5);
    if (wv_feat(64u)) {
        // (shore) the field's land at a wall, a pier or a rocky shore is cut
        // WS_WALL_REACH_M in, not 4 m: a pier's footprint (Torpedo Wharf's head
        // off Crissy Field) is land in the field, but what the survey raster
        // holds there is the pier's deck smeared under the sea, and a 4 m cut
        // showed it as a bare sand blob in the open water. Land standing above
        // the sea still hides the water by depth.
        mask = select(WS_WALL_REACH_M, wu.probe.w, beach > 0.5);
    }
    let reach = wg_reach(); // past the terrain grid over open water
    // (sea r8: past the shore field's region its clamped edge texels hold the coast's
    // cut as long stripes; the skirt there is open sea)
    let in_field = all(world.xz > wu.field.xy) && all(world.xz < wu.field.xy + wu.field.zw);
    let cut_land = (signed < mask && in_field) || world.x < reach.x || world.x > reach.z || world.z < reach.y || world.z > reach.w;
    if (cut_land) {
        discard;
    }
    // (dry hulls) no sea inside a floating hull: a wave over its waterline stays out of its cockpit
    if (wv_feat(4096u) && w_in_hull(world)) {
        discard;
    }
    let sf_hand = 1.0 - surf_cover(base, fs); // the surf strip draws here (water_surf.wgsl), the sea stands down
    let cut_surf = sf_inj.on < 0.5 && sf_hand <= 0.001;
    if (cut_surf) {
        discard;
    }
    let to_cam = wu.cam.xyz - world;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 1e-4);
    let view_dist = max(w_view_depth(world), 1e-3);
    let fine_fade = 1.0 - wg_smooth(WS_FINE_FADE.x, WS_FINE_FADE.y, view_dist);
    let swell_fade = 1.0 - wg_smooth(400.0, 2500.0, view_dist);
    let p = world.xz;
    // The water column under this pixel: the frame's depth behind the surface
    // along the view ray, made vertical (water-surface.js `column`).
    let uv_here = frag.xy / vec2<f32>(w_active_dims());
    let ray_scale = dist / view_dist;
    let straight = max(w_scene_depth(uv_here) - view_dist, 0.0) * ray_scale;
    var column = min(straight, 400.0) * max(abs(v.y), 0.02);
    // (shore) past the earlier 4 m cut into a wall's land the sea draws only
    // over a sunken pier footprint (eo-water field.rs `PIERS_OVER_WATER`, the
    // ground pressed to the seabed under it), never over the land the press
    // holds 10 cm above the sea along a seawall, where a wave crest would poke through
    let cut_wall = wv_feat(64u) && beach <= 0.5 && signed < wu.flags.z && column < 0.8;
    if (cut_wall) {
        discard;
    }
    // The collar's shore distance. The JS reads the shoreline rings' distance
    // (its ground is pressed to the seabed under the rings' water and a wall
    // stands on the ring line, so ring, ground and wall agree there). Here what
    // stands at the waterline is the surveyed ground and the street world's
    // banks, whose waterline can lie metres off the rings', so the wash runs
    // where the water actually meets something: the column under the pixel,
    // as a distance on a 1:15 face (a wall or a steep bank).
    let shore = column * 15.0;
    var det = w_sea_detail(p, t);
    let storm = w_storm(); // a storm roughens the whole sea
    // (wind texture) cat's paws: the gusts also come in patches of tens of
    // metres running downwind over the sea detail's hundreds-of-metres field,
    // and the tidal jet through the Golden Gate is rougher water with current lines
    let wind_tex = wv_feat(512u);
    var tide = vec2<f32>(0.0);
    if (wind_tex) {
        let wd = w_sea_wind_dir(p.x);
        let pg = p - wd * (t * wv_u10(p.x) * 0.8);
        let paws = mx_noise(vec3<f32>(pg / 95.0, t * 0.011)) * 0.62 + mx_noise(vec3<f32>(pg / 38.0 + vec2<f32>(5.3, 1.9), t * 0.023)) * 0.38;
        det.y = clamp(det.y + 0.55 * paws, 0.0, 1.0);
        tide = w_tidal(p, t);
        det.x = det.x * mix(0.75, 1.25, wg_smooth(-0.35, 0.35, paws)) * (1.0 + 0.22 * tide.x + 0.30 * tide.y);
    }
    if (wg_gg2(64u)) {
        // (iteration 2, far calm: water-11) the gust patches' contrast fades with
        // range (the far strait from a height read as kilometre blotches: each
        // patch's roughness and darkening is averaged over the many a far pixel
        // spans), and the slicks lie as long narrow current lines along the
        // Golden Gate's tidal axis (heading 255 degrees through the bridge's
        // mid-span, as `w_tidal`), a few tens of metres across and kilometres long,
        // where the wind leaves them
        if (wv_feat(16384u)) {
            // (`FEAT_AERIAL_OCEAN`) Preserve macro 300-1000 m wind-gust & slick contrast across
            // 200-2200 m aerial altitudes so open ocean and bay straits never flatten into uniform matte.
            let far_k = wg_smooth(900.0, 5500.0, view_dist);
            det.y = mix(det.y, 0.5, 0.42 * far_k);
            det.x = mix(det.x, 1.0, 0.35 * far_k);
        } else {
            let far_k = wg_smooth(250.0, 2500.0, view_dist);
            det.y = mix(det.y, 0.5, 0.75 * far_k);
            det.x = mix(det.x, 1.0, 0.6 * far_k);
        }
        let far_sl = wg_smooth(250.0, 2500.0, view_dist);
        let ax = vec2<f32>(-0.966, 0.259);
        let d0 = p * wu.bay.w - vec2<f32>(-6478.0, -5791.0);
        let al = dot(d0, ax);
        let wob = mx_noise(vec3<f32>(al / 1800.0, 0.7, t * 0.001)) * 120.0;
        let ac = dot(d0, vec2<f32>(-ax.y, ax.x)) + wob;
        let ln = textureSampleLevel(w_detail, w_repeat, vec2<f32>(al / 2600.0, ac / 28.0) + vec2<f32>(0.37, 0.11), 0.0).z;
        let lines = wg_smooth(0.66, 0.78, ln) * (1.0 - det.y * 0.7) * wg_smooth(9.0, 3.0, wv_u10(p.x));
        det.z = max(det.z * (1.0 - far_sl), lines);
    }
    // (`--sea-patches`) The wind lays the small waves unevenly: patches 20 to
    // 200 m across, drawn out along it, where the ripples stand or lie down.
    if (W_SEA_PATCHES) {
        let pw = w_sea_wind_dir(p.x);
        let pm = p - pw * (t * wv_u10(p.x) * 0.5);
        let q = vec2<f32>(dot(pm, pw) * 0.45, dot(pm, vec2<f32>(-pw.y, pw.x)));
        let pn = mx_noise(vec3<f32>(q / 90.0, t * 0.008)) * 0.6 + mx_noise(vec3<f32>(q / 33.0 + vec2<f32>(7.3, 2.1), t * 0.02)) * 0.4
            + mx_noise(vec3<f32>(q / 13.0 + vec2<f32>(1.7, 9.4), t * 0.05)) * 0.2;
        let patch_k = wg_smooth(-0.3, 0.3, pn);
        // a patch is lost once it is smaller than a few pixels
        let keep = 1.0 - wg_smooth(400.0, 1600.0, view_dist);
        det.x = det.x * mix(1.0, mix(0.35, 1.5, patch_k), keep);
        det.y = clamp(det.y + (patch_k - 0.5) * 0.7 * keep, 0.0, 1.0);
    }
    // (`FEAT_AERIAL_OCEAN`) Non-periodic macro wind-squall envelope & octave cross-fade weight
    // at incommensurate scales (~830 m and rotated 31 deg ~370 m) to shatter FFT tile repetition
    // and modulate rain/storm roughness contrast across aerial views.
    var ae_blend = 0.5;
    var ae_sq = det.y;
    var ae_cluster = 1.0;
    let ae_alt = select(0.0, wg_smooth(50.0, 240.0, wu.cam.y - wu.grid.z), wv_feat(16384u));
    if (wv_feat(16384u)) {
        let wd_ae = w_sea_wind_dir(p.x);
        let pae = p - wd_ae * (t * wv_u10(p.x) * 0.55);
        let rp_ae = vec2<f32>(pae.x * 0.8572 - pae.y * 0.5150, pae.x * 0.5150 + pae.y * 0.8572);
        let sq_a = textureSampleLevel(w_detail, w_repeat, pae / 830.0 + vec2<f32>(0.19, 0.73), 0.0).x;
        let sq_b = textureSampleLevel(w_detail, w_repeat, rp_ae / 370.0 + vec2<f32>(0.61, 0.27), 0.0).y;
        ae_blend = wg_smooth(0.22, 0.78, sq_a);
        ae_sq = clamp(det.y * 0.58 + (sq_a * 0.45 + sq_b * 0.55) * 0.62 - 0.11, 0.0, 1.0);
        det.y = mix(det.y, ae_sq, 0.48);
        if (ae_alt > 0.0) {
            // Wind-elongated non-periodic cluster envelope (~240 m x 90 m) so aerial breaking crests
            // form organic patchy wind squalls rather than isolated repeating lattice ticks.
            let wa_al = dot(pae, wd_ae);
            let wa_ac = dot(pae, vec2<f32>(-wd_ae.y, wd_ae.x));
            let cl_a = textureSampleLevel(w_detail, w_repeat, vec2<f32>(wa_al / 290.0, wa_ac / 105.0) + vec2<f32>(0.33, 0.81), 0.0).z;
            let cl_b = textureSampleLevel(w_detail, w_repeat, rp_ae / 175.0 + vec2<f32>(0.47, 0.13), 0.0).w;
            ae_cluster = wg_smooth(0.28, 0.78, cl_a * 0.58 + cl_b * 0.42) * wg_smooth(0.18, 0.76, ae_sq);
        }
    }
    // the sun-keyed westerly, the swell banding and the storm's noise caps are
    // retired: the waves simulation carries the wind, the swell and the whitecaps
    let rough = det.x * wv_ripple(p.x); // x the wind's ripples (glassy in a calm)

    // (shore) detect visible above-water walls/piers and submerged pier DEM footprints
    // (`in_land` / `PIERS_OVER_WATER`) BEFORE collar & obstacle foam so sunken pier footprints
    // in open Bay water (e.g. Ferry Plaza) never trigger a phantom 90-deg L-shaped white foam line.
    let shore_feat = wv_feat(64u);
    var contact_occ = 0.0;
    var wall_near = 0.0;
    if (shore_feat && view_dist < 400.0) {
        let dimsi = w_active_dims();
        for (var k = 0; k < 3; k = k + 1) {
            let q = vec2<i32>(frag.xy + vec2<f32>(0.0, W_WALL_TAPS[k]));
            if (q.y >= dimsi.y) {
                break;
            }
            if (textureLoad(w_depth, q, 0) <= 0.0) {
                continue;
            }
            let pw = w_px_world(q);
            if (pw.y > wu.grid.z + 0.1 && w_view_depth(pw) < view_dist) {
                wall_near = max(wall_near, wg_smooth(3.5, 0.3, length(pw.xz - world.xz)));
            }
        }
    }
    // (and round whatever stands out of open water: a tower's footing, a pile, a pier's head)
    let emergent = wg_smooth(15.0, 30.0, signed);
    // Suppress foam & depth-collar triggers across submerged pier footprints (`PIERS_OVER_WATER`,
    // `signed <= 1.5 m` on non-beach) AND submerged open-bay pier-apron DEM shelves lacking any
    // above-water wall/fender (`open_bay_no_wall`), eliminating phantom 90-deg L-lines & tint splits.
    let in_land = wg_smooth(1.5, -2.5, signed) * (1.0 - beach);
    let exposed_coast_pre = wg_smooth(0.18, 0.42, max(wg_ocean(p.x), clamp(wb.kr, 0.0, 1.0)));
    let ob = wb_obstacle(p);
    let open_bay_no_wall = (1.0 - exposed_coast_pre)
        * (1.0 - beach)
        * (1.0 - wg_smooth(0.05, 0.25, wall_near))
        * wg_smooth(12.0, 22.0, ob.x)
        * wg_smooth(1.5, 4.0, signed);
    if (open_bay_no_wall > 0.005 && column < 4.2) {
        // Prevent submerged Ferry Plaza apron DEM shelves in open sheltered Bay water from
        // triggering shallow Beer-Lambert lightening or white contact collars.
        column = mix(column, max(column, 4.2), open_bay_no_wall);
    }

    // --- the shore collar (water-surface.js): a wandering break line, grain
    // scrolling shoreward on the shore distance, dissolve, spindrift.
    var relief = 0.0;
    var collar = 0.0;
    var drift = 0.0;
    let collar_land_ok = (1.0 - in_land) * (1.0 - open_bay_no_wall) * select(1.0, mix(wg_smooth(0.55, 0.12, column), 1.0, max(beach, wg_smooth(0.05, 0.25, wall_near))), shore_feat);
    let wall = max(1.0 - beach, emergent) * (1.0 - in_land) * (1.0 - open_bay_no_wall);
    let wall_contact = shore_feat && ((wall > 0.01 && column < 1.2) || wall_near > 0.0);
    // The surge is clamped to [0, 1]. Even at its peak the drift ends here.
    let runup = WS_RUNUP * WS_HS;
    let max_break = runup + runup * 0.5;
    var surge = 0.0;
    if (wall_contact || (collar_land_ok > 0.002 && shore < max_break + 8.0 * WS_DRIFT_CARRY)) {
        let surge_a = sin(p.x * 0.085 - p.y * 0.062 + t * 0.62) * 0.5;
        let surge_b = sin(p.x * 0.031 + p.y * 0.043 - t * 0.37) * 0.5;
        let surge_n = mx_noise(vec3<f32>(p.x * 0.021, p.y * 0.021, t * 0.13)) * 0.5;
        surge = clamp(surge_a * 0.62 + surge_b * 0.5 + surge_n * 0.55 + 0.5, 0.0, 1.0);
    }
    let break_line = surge * runup + runup * 0.5;
    if (shore < break_line + 8.0 * WS_DRIFT_CARRY && collar_land_ok > 0.002) {
        relief = mx_noise(vec3<f32>(p.x * WS_GRAIN_FREQ, p.y * WS_GRAIN_FREQ, shore * 0.9 - t * 1.2));
        let grain = (mx_noise(vec3<f32>(p.x * 0.115, p.y * 0.115, shore * 0.42 - t * 1.05)) * 0.5 + 0.5) * 0.62 + (relief * 0.5 + 0.5) * 0.38;
        let wash = clamp(1.0 - shore / break_line, 0.0, 1.0);
        collar = wg_smooth(WS_COLLAR.x, WS_COLLAR.y, wash * (grain * 0.86 + 0.42));
        // slap foam against a wall comes and goes in patches (it read as a
        // glowing ruled line along the seawall and the pier)
        collar = collar * wg_smooth(-0.1, 0.45, mx_noise(vec3<f32>(p * 0.22, t * 0.35))) * 0.7 * collar_land_ok;
        let shore_foam = wg_smooth(WS_COLLAR.x, WS_COLLAR.y, grain * 0.86 + 0.42);
        let torn = wg_smooth(WS_DRIFT_TEAR.x, WS_DRIFT_TEAR.y, grain);
        drift = torn * shore_foam * exp(-max(shore - break_line, 0.0) / WS_DRIFT_CARRY) * WS_DRIFT_TAKE * collar_land_ok;
    }

    if (wall_contact) {
        let reach = 0.28 + 0.24 * surge;
        let cov = max(wg_smooth(reach, 0.0, column) * wall * select(1.0, 0.0, column >= 1.2), wall_near * mix(0.35, 0.72, surge));
        if (cov > 0.002) {
            let near_c = 1.0 - wg_smooth(0.08, 0.5, w_fp_lat);
            let tex = clamp((w_foam_tex(p * 1.7 + vec2<f32>(t * 0.21, -t * 0.13), t * 1.3, near_c) - 0.18) / 0.62, 0.0, 1.0);
            // Multi-frequency organic patch breakup along pier/fender faces so no uniform pale waterline ribbon forms.
            let patches = wg_smooth(-0.25, 0.45, mx_noise(vec3<f32>(p * 0.12, t * 0.15)));
            let patches_hi = wg_smooth(-0.22, 0.52, mx_noise(vec3<f32>(p * 0.36 + vec2<f32>(t * 0.14, -t * 0.11), t * 0.24)));
            let face_break = mix(0.28, 1.0, patches * (0.45 + 0.55 * patches_hi));
            let cf = mix(wg_smooth(1.0 - cov - 0.12, 1.0 - cov + 0.12, tex) * face_break, cov * 0.32 * patches * face_break, 1.0 - near_c);
            collar = max(collar, cf * 0.82);
        }
        contact_occ = max(wg_smooth(1.1, 0.0, column) * wall * select(1.0, 0.0, column >= 1.2), wall_near);
    }
    // (iteration 3, obstacle foam) white water where the waves meet what stands
    // out of the water: the surveyed land's distance (eo-water bathymetry.rs,
    // the field's A: the south pier's fender, the rocks and rocky shores B1
    // resolves, and the obstacles registered in eo-water obstacles.rs) inside
    // a band that grows with the waves arriving there.
    let on_beach = beach * wg_smooth(80.0, 30.0, signed);
    let pier_clear = 1.0 - wg_smooth(4.0, -1.5, signed) * (1.0 - beach) * (1.0 - wg_smooth(0.05, 0.25, wall_near));
    let over_ground = wg_smooth(0.3, 1.0, column) * wg_smooth(-0.6, 0.0, wb.depth) * pier_clear;
    if (wg_gg3(2048u) && wb.on > 0.0 && on_beach < 0.6 && view_dist < 3000.0 && over_ground > 0.0) {
        let cur = wu.wv_gg2.x;
        var wake = 0.0;
        if (wg_gg2(2u) && abs(cur) > 0.3) {
            wake = select(ob.z, ob.y, cur > 0.0) * wg_smooth(0.3, 1.5, abs(cur));
        }
        // In sheltered Bay harbors (no Pacific swell), suppress CUDEM phantom pier-footprint
        // outlines unless a registered obstacle (e.g. Golden Gate South Pier fender) or actual
        // visible above-water structure (`wall_near` / shallow contact) stands at the waterline.
        let exposed_coast = exposed_coast_pre;
        let real_obs = max(exposed_coast, max(wg_smooth(18.0, 6.0, ob.x), max(wg_smooth(0.05, 0.25, wall_near), wg_smooth(0.75, 0.25, column) * (1.0 - open_bay_no_wall))));
        if ((wb.land < 60.0 && real_obs > 0.005) || wake > 0.002) {
            let h_sw = WB_HS_CLEAR * clamp(wb.kr, 0.0, 1.5) * (1.0 + 0.67 * storm);
            let u10 = wv_u10(p.x);
            let h_ws = min(0.0246 * u10 * u10, 0.6);
            let h = h_sw + h_ws;
            let band = 2.0 + 3.0 * h;
            let fp = clamp(w_fp_along, 0.05, 40.0);
            let resolved = 1.0 - wg_smooth(0.5 * band, 2.0 * band, fp);
            let crest = 0.5 + 0.5 * cos(6.2831853 * (t / WB_PERIOD_S - wb.t));
            let pulse = mix(0.8, mix(1.0, mix(0.45, 1.0, crest), clamp(h_sw / max(h, 1e-3), 0.0, 1.0)), resolved);
            let reach = band * pulse;
            let near_o = (1.0 - wg_smooth(0.15, 2.0, w_fp_lat)) * (1.0 - wg_smooth(0.3 * reach, reach, fp));
            let tex = clamp((w_foam_tex(p * 0.9 + vec2<f32>(t * 0.17, -t * 0.11), t * 1.1, near_o) - 0.12) / 0.66, 0.0, 1.0);
            let patches = wg_smooth(-0.35, 0.35, mx_noise(vec3<f32>(p * 0.08, t * 0.07)));
            let lo = max(wb.land - 0.5 * fp, 0.0);
            let hi = min(wb.land + 0.5 * fp, reach);
            let cover = clamp((hi - lo) / fp, 0.0, 1.0);
            let k = max(wg_smooth(reach, reach * 0.25, wb.land), cover) * wg_smooth(0.05, 0.3, h) * wb.on * (1.0 - wg_smooth(0.35, 0.6, on_beach)) * over_ground * real_obs;
            let kc = k * 0.6;
            var obf = mix(wg_smooth(1.0 - kc, 1.0 - kc + 0.3, tex), kc, 1.0 - near_o) * mix(0.55, 1.0, patches);
            if (wake > 0.002) {
                let flow = vec2<f32>(0.966, -0.259) * sign(cur);
                let across = vec2<f32>(-flow.y, flow.x);
                let fp_x = max(abs(dot(w_wdx, across)), abs(dot(w_wdy, across)));
                let streaks = mix(wg_smooth(-0.2, 0.5, mx_noise(vec3<f32>(dot(p, flow) * 0.02, dot(p, across) * 0.15, t * 0.05))), 0.45, wg_smooth(1.5, 6.0, fp_x));
                let wk = wake * (0.4 + 0.6 * streaks) * wb.on * over_ground;
                obf = max(obf, mix(wg_smooth(1.0 - wk * 0.5, 1.0 - wk * 0.5 + 0.3, tex), wk * 0.5, 1.0 - near_o));
            }
            collar = max(collar, obf * 0.85);
            w_dbg_obs = vec3<f32>(obf, k, h);
        }
    }

    // the swash sheet on a beach: a lacy foam front where the film runs
    // out on the sand, the bore's foam carried up in the uprush and left as
    // lace while it drains; `film` where the water lies thin over sand.
    var fr = vec3<f32>(0.0);
    var lace = 0.0;
    var swash_foam = 0.0;
    var film = 0.0;
    var lq_w_fs = 0.0;
    var lq_st = vec4<f32>(0.0);
    var lq_ph = vec4<f32>(0.0);
    var lq_near_w = 0.0;
// sf:LIQUID_PHYSICS_ALL+
    // Tight distance early-out (`dist < 135 m`, matching the 192 m camera window) avoids
    // wasting texture bandwidth/registers on distant open water while enabling SWE phase
    // & wake foam across BOTH beaches AND open-Bay harbors/marinas/Golden Gate!
    if (w_lq_active() && signed > -48.0 && dist < 135.0) {
        lq_w_fs = w_lq_window_w(p);
        if (lq_w_fs > 0.005) {
            lq_st = w_lq_state(p);
            lq_ph = w_lq_phase(p);
            lq_near_w = lq_w_fs * wg_smooth(52.0, 8.0, signed);
        }
    }
// sf:end
    if (beach > 0.01) {
        fr = w_shore_frame(base);
        if (signed < 420.0 && signed > -120.0) {
            // Advect foam texture slightly along live 2D SWE fluid velocity so bubbles stretch & flow
            let adv_p = p - lq_st.yz * (0.28 * lq_near_w);
            lace = w_lace(adv_p, fr.xy, t, footprint);
        }
        if (signed < 40.0 && signed > -120.0) {
            let sw = w_swash(fr.z, t, sf_amp_scale(base.x));
            var front = wg_smooth(0.022, 0.002, column);
            if (wv_feat(64u)) {
                front = wg_smooth(0.04, 0.004, column) * 0.55 * wg_smooth(-0.3, 0.3, mx_noise(vec3<f32>(p * 0.35, t * 0.2)));
            }
            let carried = (1.0 - wg_smooth(0.04, 0.45, sw.y)) * 0.5;
            let cover = clamp(front * 0.7 + carried, 0.0, 1.0);
            let near_shore = wg_smooth(30.0, 4.0, signed) * beach;
            let sw_blend = wg_smooth(0.04, 0.96, lq_near_w);
            var sw_an = 0.0;
            var sw_an_th = 0.0;
            var sw_an_pl = 0.0;
            if (sw_blend < 0.995) {
                if (wv_feat(8192u)) {
                    let near_sw = 1.0 - wg_smooth(0.22, 1.4, w_fp_lat);
                    let sw_taper = wg_smooth(0.015, 0.085, column) * wg_smooth(-2.0, 2.5, signed);
                    let sw_du = w_foam_dual(lace, w_lace_fm.w, cover, near_sw, 0.088);
                    sw_an = sw_du.x * cover * near_shore * sw_taper;
                    if (sw_an > 0.005) {
                        let depth_k = mix(0.24, 1.0, wg_smooth(0.012, 0.16, column));
                        sw_an_th = sw_du.y * wg_smooth(1.0 - cover + 0.02, 1.0 - cover + 0.35, lace) * (0.42 + 0.58 * w_lace_fm.y) * near_shore * sw_taper * depth_k;
                        sw_an_pl = pow(w_lace_fm.z, 1.35) * cover * 0.45 * near_shore * sw_taper;
                    }
                } else {
                    sw_an = wg_smooth(1.0 - cover, 1.1 - cover, lace) * cover * near_shore;
                }
            }
            var sw_lq = 0.0;
            var sw_lq_th = 0.0;
            var sw_lq_pl = 0.0;
// sf:LIQUID_PHYSICS_ALL+
            if (sw_blend > 0.005) {
// sf:LIQUID_PHYSICS_ALL&WAVE_OPTICS+
                // The solver carries *area* in foam and retreat memory. Resolve
                // that area into strands once. Reapplying the lace mask or its
                // coverage erases the connected whitewater at the back of a bore.
                let depth_foam = wg_smooth(0.018, 0.18, column);
                let bubbles = sf_swash_bubbles(lq_ph, lq_st, column, fr.xy, wg_ocean_surf(base.x), lace);
                let lq_cov = min(mix(0.42, 0.84, depth_foam), bubbles * wg_smooth(0.006, 0.042, column));
                // When the foam network becomes subpixel, preserve its average
                // area even when the atlas mip has averaged below the lace threshold.
                let near_sw = 1.0 - wg_smooth(0.22, 1.4, footprint);
// sf:LIQUID_PHYSICS_ALL&!WAVE_OPTICS+
                // Lacy turbulence & advected phase memory: shallow wading and swash puddles produce
                // delicate translucent bubble lace rather than opaque solid white paint eggs on wet sand.
                let lace_break = mix(0.14, 1.0, wg_smooth(0.30, 0.78, lace));
                let lq_turb_lace = lq_st.w * (0.22 * wg_smooth(0.28, 0.78, lace) + 0.10 * w_lace_fm.w);
                let lq_f_raw = clamp((lq_ph.b * 0.80 + lq_ph.a * 0.48) * lace_break + lq_turb_lace, 0.0, 0.86);
                let boil_n = mx_noise(vec3<f32>(p * 0.52 - lq_st.yz * 0.35, t * 0.45));
                let boil_cut = wg_smooth(0.42, 0.84, boil_n) * 0.34 * lq_st.w;
                let depth_foam = wg_smooth(0.018, 0.18, column);
                let film_cap = mix(0.36 * lace_break, 0.84, wg_smooth(0.025, 0.12, column));
                let lq_cov = clamp((lq_f_raw - boil_cut) * wg_smooth(0.015, 0.11, column), 0.0, film_cap);
                let near_sw = 1.0 - wg_smooth(0.22, 1.4, w_fp_lat);
// sf:LIQUID_PHYSICS_ALL+
                if (wv_feat(8192u)) {
                    let sw_du = w_foam_dual(lace, w_lace_fm.w, lq_cov, near_sw, 0.082);
// sf:LIQUID_PHYSICS_ALL&WAVE_OPTICS+
                    // Cull the high tail of the atlas as the last foam decays.
                    sw_lq = sw_du.x * wg_smooth(0.0, 0.09, lq_cov) * beach;
// sf:LIQUID_PHYSICS_ALL&!WAVE_OPTICS+
                    sw_lq = sw_du.x * lq_cov * beach;
// sf:LIQUID_PHYSICS_ALL+
                    if (sw_lq > 0.004) {
                        sw_lq_th = sw_du.y * wg_smooth(1.0 - lq_cov + 0.02, 1.0 - lq_cov + 0.35, lace) * (0.42 + 0.58 * w_lace_fm.y) * beach * mix(0.14, 1.0, depth_foam);
                        sw_lq_pl = pow(w_lace_fm.z, 1.35) * lq_cov * 0.42 * beach * mix(0.22, 1.0, depth_foam);
                    }
                } else {
                    sw_lq = wg_smooth(1.0 - lq_cov, 1.14 - lq_cov, lace) * lq_cov * beach;
                }
            }
// sf:end
            swash_foam = mix(sw_an, sw_lq, sw_blend);
            if (wv_feat(8192u) && swash_foam > 0.004) {
                let sw_th = mix(sw_an_th, sw_lq_th, sw_blend);
                let sw_pl = mix(sw_an_pl, sw_lq_pl, sw_blend);
                w_fm = vec4<f32>(max(w_fm.x, sw_th), w_lace_fm.y, max(w_fm.z, sw_pl), w_lace_fm.w);
                w_fm_frame = vec4<f32>(W_FOAM_SURF_AX.x, W_FOAM_SURF_AX.y, 1.12, 16.5);
                w_fm_speed = 0.68;
            }
            film = near_shore * wg_smooth(0.35, 0.0, column);
            // The sheet's edge is ragged: it runs out where the sand stands
            // within a few millimetres to centimetres of its level.
            let rag = mx_noise(vec3<f32>(p * 0.7, 3.3)) * 0.6 + mx_noise(vec3<f32>(p * 2.3, 1.1)) * 0.4;
            // (shore: no cut; the sheet fades into the sand over its last 25 cm
            // below, and a cut edge, ragged and jittered under the temporal
            // resolve, drew the waterline as a dark hairline)
            if (film > 0.5 && column < 0.012 * (rag + 0.9) && !wv_feat(64u)) {
                // Past the edge the sand shows as the frame drew it: wholly see-through
                // (fs_copy draws the copy there, fs_blend's alpha is 0), not a discard,
                // which left these pixels black (a black rim along the swash's edge).
                var bare: Shade;
                bare.through = vec3<f32>(1.0);
                bare.uv = uv_here;
                bare.mirror_uv = uv_here;
                return bare;
            }
        }
    }

    // --- slopes: the FFT cascades, the capillary taps, the chop octaves.
    var sx = 0.0;
    var sz = 0.0;
    var amp = wg_cascade_amp(world.x);
    if (wg_gg2(2u)) {
        // (iteration 2, current) the wind sea on the tidal jet: steepened running
        // against the ebb, eased on the flood (water.rs `doppler_gain`)
        if (wu.transport.w > 0.) {
            amp *= wg_action(world.xz);
        } else {
            amp = amp * mix(vec4<f32>(1.0), wu.wv_dop, tide.x);
        }
    }
    var whitecap = 0.0;
    var crest_film = 0.0;
    // the spectrum's slope variance (all of it, and what this pixel's normal carries)
    var wv_var_all = 0.0;
    var cap_resolved = 0.0;
    var wv_var_res = 0.0;
    // (ppr blur) the share of the cascades' slope variance across the view the pixel does not resolve
    var wv_var_lat_un = 0.0;
    // Soften excessive high-frequency sheltered-harbor chop very close to piers/seawalls
    // so crisp PPR/RT reflections of Ferry Building arches read cleanly in Embarcadero water.
    let harbor_lee = (1.0 - wg_ocean(p.x)) * (1.0 - beach) * wg_smooth(45.0, 6.0, signed) * (1.0 - 0.7 * storm);
    let brdf = wv_feat(1u);
    if (wu.flags.w > 0.5) {
        // The gusts and slicks scale the two finest cascades, the third finest by 40 % of it.
        let rg = rough / wv_ripple(p.x); // the cascades carry the wind themselves
        let fb = wg_band(footprint); // waves
        var wv_raw = 0.0; // the whitecap foam and the fine chop that tears it
        var wv_fine = 0.0;
        let lee_c2 = mix(1.0, 0.72, harbor_lee);
        let lee_c3 = mix(1.0, 0.52, harbor_lee);
        let ab = amp * vec4<f32>(1.0, mix(1.0, rg, 0.4), rg * lee_c2, rg * lee_c3);
        let wb = fb * ab;
        // (iteration 2, lean: water-4) each band fades on the pixel's own
        // footprint across the view and along it, not on the larger of the two:
        // at a grazing view a pixel is centimetres across and metres along, so a
        // band whose waves the pixel still resolves across the view keeps the
        // slopes it shows there (the dense horizontal dashes of wind chop seen
        // from the shore), its slopes along the view fading on the long footprint;
        // the variance neither keeps goes to the BRDF below (`wv_var_res`).
        let lean = wg_gg2(4u);
        let fb_lat = wg_band(w_fp_lat);
        let fp_alg = w_fp_along;
        // (lean) along the view a pixel spans N = footprint / wavelength crests of
        // a band: their mean slope is not zero but varies from pixel to pixel by
        // the band's spread over the square root of N (independent crests), the
        // dashes chop draws in a grazing view; that share of the slopes along the
        // view stays (at least the band's own fade).
// sf:AAA_BUILDINGS-
        let fb_alg = max(wg_band(fp_alg), min(vec4<f32>(1.0), sqrt(WV_MID_M / fp_alg)));
// sf:end
// sf:AAA_BUILDINGS+
        // Under AAA quality, band-limit unresolved grazing slopes against Nyquist and sample
        // the `w_deriv` mipmap pyramid with `textureSampleGrad` so grazing Bay water transfers
        // unresolved variance into `m2` instead of moiré aliasing.
        let alg_res = vec4<f32>(
            1.0 - wg_smooth(WV_MID_M.x * 1.2, WV_MID_M.x * 4.5, fp_alg),
            1.0 - wg_smooth(WV_MID_M.y * 1.2, WV_MID_M.y * 4.5, fp_alg),
            1.0 - wg_smooth(WV_MID_M.z * 1.2, WV_MID_M.z * 4.5, fp_alg),
            1.0 - wg_smooth(WV_MID_M.w * 1.2, WV_MID_M.w * 4.5, fp_alg),
        );
        let fb_alg = max(wg_band(fp_alg), min(vec4<f32>(1.0), sqrt(WV_MID_M / fp_alg)) * alg_res * fb_lat);
// sf:end
        let wb_s = select(wb, max(fb_lat, fb) * ab, lean);
        // (foam cover: each cascade's foam only while the pixel spans under
        // about two of its texels; past that its mean cover, not one texel's foam)
        let foam_mean = wv_feat(4u);
        var kres = 0.0;
        for (var c = 0u; c < 4u; c = c + 1u) {
            // the slope variance this cascade carries here and the share the normal keeps
            // (cascades 0 and 1 stand in from the vertex where the pixel's own fade)
            let vc = ab[c] * ab[c] * wu.wv_mss[c];
            let kept = select(fb[c] * swell_fade, fb[c] * swell_fade + (1.0 - fb[c]), c < 2u);
            wv_var_all = wv_var_all + vc;
            if (lean) {
                // (lean) half the slope variance in each axis, each kept as far as its footprint resolves it
                let vtx = select(0.0, 1.0 - fb[c], c < 2u);
                let kl = min(fb_lat[c] * swell_fade + vtx, 1.0);
                let ka = min(fb_alg[c] * swell_fade + vtx, 1.0);
                wv_var_res = wv_var_res + vc * 0.5 * (kl * kl + ka * ka);
                wv_var_lat_un = wv_var_lat_un + vc * 0.5 * (1.0 - kl * kl);
            } else {
                wv_var_res = wv_var_res + vc * min(kept * kept, 1.0);
                wv_var_lat_un = wv_var_lat_un + vc * 0.5 * (1.0 - min(kept * kept, 1.0));
            }
            var kc = 1.0;
            if (foam_mean && c < 3u) {
                kc = 1.0 - wg_smooth(0.5, 2.0, wv_lod(footprint, c));
                kres = kres + kc * (1.0 / 3.0);
            }
            if (wb_s[c] > 0.0) {
                let uv = w_casc_uv(p, c);
// sf:AAA_BUILDINGS-
                let d = textureSampleLevel(w_deriv, w_repeat, uv, c, 0.0);
// sf:end
// sf:AAA_BUILDINGS+
                let d = textureSampleGrad(w_deriv, w_repeat, uv, c, wdx / wu.sizes[c], wdy / wu.sizes[c]);
// sf:end
                var dsl = d.xy;
                var d2_full = d;
                var has_d2 = false;
                var d2_rp = p;
                var d2_rot = vec2<f32>(1.0, 0.0);
                var d2_inv_s = 1.0;
                if (wind_tex && c == 1u) {
                    // (wind texture) a share of the wind sea's cascade re-read turned 24 degrees
                    // off the wind at 0.37 of its scale (a 147 m tile, prime to the 397 m one):
                    // its slopes in the same proportions (0.75^2 + 0.66^2 ~ 1, the variance kept),
                    // so the crests stop running in one ribbon and the tile's rhythm breaks.
                    let ca = 0.9135;
                    let sa = 0.4067;
                    let rp = vec2<f32>(p.x * ca - p.y * sa, p.x * sa + p.y * ca) / 0.37;
                    let fr = wg_band(footprint / 0.37).y;
                    if (fr > 0.0) {
// sf:AAA_BUILDINGS-
                        let d2v = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(rp, 1u), 1u, 0.0);
// sf:end
// sf:AAA_BUILDINGS+
                        let r_dx = vec2<f32>(wdx.x * ca - wdx.y * sa, wdx.x * sa + wdx.y * ca) / (0.37 * wu.sizes.y);
                        let r_dy = vec2<f32>(wdy.x * ca - wdy.y * sa, wdy.x * sa + wdy.y * ca) / (0.37 * wu.sizes.y);
                        let d2v = textureSampleGrad(w_deriv, w_repeat, w_casc_uv(rp, 1u), 1u, r_dx, r_dy);
// sf:end
                        let d2 = d2v.xy;
                        d2_full = d2v;
                        has_d2 = true;
                        d2_rp = rp;
                        d2_rot = vec2<f32>(ca, sa);
                        d2_inv_s = 1.0 / 0.37;
                        let d2r = vec2<f32>(d2.x * ca + d2.y * sa, -d2.x * sa + d2.y * ca);
                        dsl = wc_cross_sea(d.xy, d2r, 0.66 * fr);
                    }
                    if (wv_feat(16384u) && !has_d2) {
                        // At high aerial altitudes where 0.37x faded out, take a 0.61x / 37 deg
                        // incommensurate tap (242 m) so cascade 1 (397 m) never stamps a periodic grid.
                        let ca_h = 0.7986;
                        let sa_h = 0.6018;
                        let rp_h = vec2<f32>(p.x * ca_h - p.y * sa_h, p.x * sa_h + p.y * ca_h) / 0.61 + vec2<f32>(13.7, -23.1);
                        d2_full = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(rp_h, 1u), 1u, 0.0);
                        has_d2 = true;
                        d2_rp = rp_h;
                        d2_rot = vec2<f32>(ca_h, sa_h);
                        d2_inv_s = 1.0 / 0.61;
                    }
// sf:AAA_BUILDINGS+
                } else if (c == 2u) {
                    // Break 61 m cascade-2 periodic wave-cell repetition on open Bay water with
                    // a variance-preserving rotated incommensurate octave (37 deg, 0.63x = 38.4 m;
                    // 0.76^2 + 0.65^2 ~ 1.0).
                    let ca2 = 0.7986;
                    let sa2 = 0.6018;
                    let rp2 = vec2<f32>(p.x * ca2 - p.y * sa2, p.x * sa2 + p.y * ca2) / 0.63 + vec2<f32>(17.3, -29.1);
                    let fr2 = wg_band(footprint / 0.63).z;
                    if (fr2 > 0.0) {
                        let r_dx2 = vec2<f32>(wdx.x * ca2 - wdx.y * sa2, wdx.x * sa2 + wdx.y * ca2) / (0.63 * wu.sizes.z);
                        let r_dy2 = vec2<f32>(wdy.x * ca2 - wdy.y * sa2, wdy.x * sa2 + wdy.y * ca2) / (0.63 * wu.sizes.z);
                        let d2v = textureSampleGrad(w_deriv, w_repeat, w_casc_uv(rp2, 2u), 2u, r_dx2, r_dy2);
                        let d2 = d2v.xy;
                        d2_full = d2v;
                        has_d2 = true;
                        d2_rp = rp2;
                        d2_rot = vec2<f32>(ca2, sa2);
                        d2_inv_s = 1.0 / 0.63;
                        let d2r = vec2<f32>(d2.x * ca2 + d2.y * sa2, -d2.x * sa2 + d2.y * ca2);
                        dsl = wc_cross_sea(d.xy, d2r, 0.65 * fr2);
                    }
// sf:end
                }
                if (wv_feat(16384u) && c == 2u && !has_d2 && fb[c] * kc > 0.02) {
                    let ca2 = 0.7986;
                    let sa2 = 0.6018;
                    let rp2 = vec2<f32>(p.x * ca2 - p.y * sa2, p.x * sa2 + p.y * ca2) / 0.63 + vec2<f32>(17.3, -29.1);
                    d2_full = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(rp2, 2u), 2u, 0.0);
                    has_d2 = true;
                    d2_rp = rp2;
                    d2_rot = vec2<f32>(ca2, sa2);
                    d2_inv_s = 1.0 / 0.63;
                }
                if (lean) {
                    // (lean) the slope along the view on that footprint, across it on the narrow one
                    let al = dot(dsl, fwd_h);
                    let sl = ((dsl - fwd_h * al) * fb_lat[c] + fwd_h * (al * fb_alg[c])) * ab[c] * swell_fade;
                    sx = sx + sl.x;
                    sz = sz + sl.y;
                } else {
                    sx = sx + dsl.x * wb[c] * swell_fade;
                    sz = sz + dsl.y * wb[c] * swell_fade;
                }
                var dop_foam = 1.0;
                if (wg_gg2(2u)) {
                    // (current) crests steepened against the ebb break more (capped smoothly to avoid isolated confetti flecks)
                    dop_foam = mix(1.0, min(wu.wv_dop.y * wu.wv_dop.y, 2.2), tide.x);
                }
// sf:WAVE_OPTICS+
                // Only three FFT cascades inject foam. The plan already includes
                // the area in the wake, so filter it before mixing wave trains.
                if (c < 3u && fb[c] * kc > 0.0) {
                    let wind = w_sea_wind_dir(p.x);
                    let gust = select(det.y, ae_sq, wv_feat(16384u));
                    let crest = w_wind_foam(d, uv, c, wind, p.x, gust);
                    var caps = crest;
                    if (wv_feat(16384u)) {
                        if (has_d2) {
                            let axis = vec2f(wind.x * d2_rot.x - wind.y * d2_rot.y, wind.x * d2_rot.y + wind.y * d2_rot.x);
                            let second = w_wind_foam(d2_full, w_casc_uv(d2_rp, c), c, axis, p.x, gust);
                            // A pixel spans more of a shrunken, rotated copy.
                            let resolved = 1.0 - wg_smooth(0.5, 2.0, wv_lod(footprint * d2_inv_s, c));
                            caps = wf_coverage(crest, second, ae_blend * resolved, ae_alt);
                        }
                        let bay_calm = mix(0.28 + 0.72 * clamp(tide.x * 1.4 + storm * 1.2, 0.0, 1.0), 1.0, wg_ocean(p.x));
                        caps *= mix(1.0, ae_cluster * bay_calm, ae_alt * 0.92);
                    }
                    wv_raw = max(wv_raw, caps * fb[c] * kc * dop_foam);
                }
// sf:WAVE_OPTICS-
                if (wv_feat(16384u)) {
                    // (`FEAT_AERIAL_OCEAN`) Require incommensurate-octave consensus + wind-squall
                    // cluster gating at aerial altitudes so isolated single-tile 397 m / 61 m FFT
                    // peaks never stamp diagonal lattices across the Bay or Pacific.
                    let bay_calm = mix(0.28 + 0.72 * clamp(tide.x * 1.4 + storm * 1.2, 0.0, 1.0), 1.0, wg_ocean(p.x));
                    let ae_gate = mix(1.0, ae_cluster * bay_calm, ae_alt * 0.92);
                    let f1 = wv_foam(d, p.x, ae_sq);
                    var f_comb = f1;
                    if (has_d2) {
                        let f2 = wv_foam(d2_full, p.x, ae_sq);
                        f_comb = mix(f1, f2, ae_blend) * mix(0.68, 0.22, ae_alt) + sqrt(max(f1 * f2, 0.0)) * mix(0.72, 1.22, ae_alt);
                    }
                    wv_raw = max(wv_raw, f_comb * ae_gate * fb[c] * kc * dop_foam);
                } else {
                    wv_raw = max(wv_raw, wv_foam(d, p.x, det.y) * fb[c] * kc * dop_foam); // the place's whitecap foam of this cascade
                }
                if (wg_gg2(32u) && (c == 1u || c == 2u) && fb[c] * kc > 0.02) {
                    // (iteration 2, streak caps: water-10) a whitecap's foam is combed
                    // downwind into a streak four to eight times as long as it is wide
                    // (the residual foam of a breaking crest trails the crest): the
                    // crest foam read upwind of here over 2 of the cascade's middle
                    // wavelengths in six steps, fading along the trail
                    let wdc = w_sea_wind_dir(p.x);
                    if (wv_feat(16384u) && wv_feat(8192u)) {
                        // (`FEAT_AERIAL_OCEAN`) Gate downwind whitecap wakes by the non-periodic
                        // squall cluster & octave consensus so periodic 397 m dashes vanish on the Bay,
                        // while genuine ocean wind-squall wakes stretch smoothly downwind.
                        let bay_calm_s = mix(0.22 + 0.78 * clamp(tide.x * 1.4 + storm * 1.2, 0.0, 1.0), 1.0, wg_ocean(p.x));
                        let st_gate = mix(1.0, ae_cluster * bay_calm_s, ae_alt * 0.94);
                        if (st_gate > 0.04) {
                            let st_step = clamp(max(wu.sizes[c] * 0.0028, w_fp_lat * 1.8), wu.sizes[c] * 0.0028, wu.sizes[c] * 0.026);
                            let pri_w = mix(1.0, 1.0 - 0.65 * ae_blend, select(0.0, 1.0, has_d2)) * st_gate * mix(1.0, 0.62, ae_alt);
                            for (var k = 1; k <= 5; k = k + 1) {
                                let fk = f32(k);
                                let dk = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(p - wdc * (fk * st_step), c), c, 0.0);
                                wv_raw = max(wv_raw, wv_foam(dk, p.x, ae_sq) * pri_w * fb[c] * kc * dop_foam * (1.0 - fk * 0.16));
                            }
                            if (has_d2 && ae_blend > 0.12) {
                                let wdc_r = vec2<f32>(wdc.x * d2_rot.x - wdc.y * d2_rot.y, wdc.x * d2_rot.y + wdc.y * d2_rot.x) * d2_inv_s;
                                let rot_w = 0.85 * ae_blend * st_gate * mix(1.0, 0.62, ae_alt);
                                for (var k = 1; k <= 3; k = k + 1) {
                                    let fk = f32(k);
                                    let dkr = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(d2_rp - wdc_r * (fk * st_step * 1.2), c), c, 0.0);
                                    wv_raw = max(wv_raw, wv_foam(dkr, p.x, ae_sq) * rot_w * fb[c] * kc * dop_foam * (1.0 - fk * 0.24));
                                }
                            }
                        }
                    } else if (wv_feat(8192u)) {
                        // (`FEAT_FOAM_LACE`) step at 0.72 texels of the 256^2 cascade (sizes[1]=397 m,
                        // sizes[2]=61 m) so adjacent bilinear taps overlap continuously into an unbroken
                        // wind-combed wake envelope (zero polka-dot / caterpillar ribs); the fluid-advected
                        // foam atlas provides the organic curling lace and gossamer tendrils inside it.
                        let st_step = wu.sizes[c] * 0.0028;
                        for (var k = 1; k <= 5; k = k + 1) {
                            let fk = f32(k);
                            let dk = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(p - wdc * (fk * st_step), c), c, 0.0);
                            wv_raw = max(wv_raw, wv_foam(dk, p.x, det.y) * fb[c] * kc * dop_foam * (1.0 - fk * 0.16));
                        }
                    } else {
                        for (var k = 1; k <= 6; k = k + 1) {
                            let dk = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(p - wdc * (f32(k) * WV_MID_M[c] * 0.33), c), c, 0.0);
                            wv_raw = max(wv_raw, wv_foam(dk, p.x, det.y) * fb[c] * kc * dop_foam * (1.0 - f32(k) * 0.12));
                        }
                    }
                }
// sf:end
                wv_fine = wv_fine + select(0.0, (d.x + d.y) * wb[c], c >= 2u);
            }
        }
        if (shore_feat && signed > 0.0 && signed < 30.0 && beach < 0.35) {
            // (shore) clapotis off a seawall: smoothly tapered to 0 at `signed -> 0` (eliminating
            // any 90-deg chop cliff at submerged pier boundaries) and gently attenuated in calm
            // sheltered harbors so pier reflections remain readable.
            let g2 = vec2<f32>(w_field_at(base + vec2<f32>(1.0, 0.0)).x - signed, w_field_at(base + vec2<f32>(0.0, 1.0)).x - signed);
            let gl = length(g2);
            if (gl > 0.2) {
                let gn = g2 / gl;
                let pm = p - gn * (2.0 * signed);
                let clap_env = mix(0.32, 1.0, clamp(wg_ocean(p.x) + storm * 0.7, 0.0, 1.0));
                let kr = 0.45 * clap_env * wg_smooth(30.0, 8.0, signed) * wg_smooth(0.2, 5.5, signed) * wg_smooth(0.35, 0.1, beach) * swell_fade;
                for (var c = 1u; c < 3u; c = c + 1u) {
                    if (wb[c] > 0.0) {
                        let d = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(pm, c), c, 0.0).xy;
                        let dr = d - 2.0 * dot(d, gn) * gn;
                        sx = sx + dr.x * wb[c] * kr;
                        sz = sz + dr.y * wb[c] * kr;
                    }
                }
            }
        }
        // the far slope from the vertex where the pixel's own cascades 0-1 have faded
        sx = sx + wv_far_slope.x * (1.0 - fb.x) + wv_far_slope.z * (1.0 - fb.y);
        sz = sz + wv_far_slope.y * (1.0 - fb.x) + wv_far_slope.w * (1.0 - fb.y);
        if (wv_feat(16384u)) {
            // (`FEAT_AERIAL_OCEAN`) Band-limited macro WNW Pacific groundswell ridges at aerial
            // altitudes (200-2200 m; zero at eye level, cleanly faded inside the beach surf zone).
            let ae_sw_w = wg_ocean(p.x) * (1.0 - beach * (1.0 - wg_smooth(160.0, 420.0, signed))) * ae_alt * (1.0 - wg_smooth(12.0, 45.0, footprint));
            if (ae_sw_w > 0.005) {
                let d_sw1 = vec2<f32>(0.961, 0.276);
                let d_sw2 = vec2<f32>(0.914, 0.407);
                let p_sw1 = dot(p, d_sw1);
                let c_sw1 = dot(p, vec2<f32>(-d_sw1.y, d_sw1.x));
                let p_sw2 = dot(p, d_sw2);
                let c_sw2 = dot(p, vec2<f32>(-d_sw2.y, d_sw2.x));
                let ph1 = p_sw1 * (6.2832 / 185.0) - t * 0.58 + 0.75 * sin(c_sw1 * 0.0045 + 0.8);
                let ph2 = p_sw2 * (6.2832 / 128.0) - t * 0.70 + 0.65 * sin(c_sw2 * 0.0062 + 2.3);
                let sl1 = cos(ph1) * 0.068;
                let sl2 = cos(ph2) * 0.044;
                let sw_env = 0.68 + 0.55 * ae_sq;
                sx = sx + (d_sw1.x * sl1 + d_sw2.x * sl2) * ae_sw_w * sw_env;
                sz = sz + (d_sw1.y * sl1 + d_sw2.y * sl2) * ae_sw_w * sw_env;
            }
        }
        // the whitecap: a fresh core, lace as it ages, the mean cover far off
        var wv_farness = wg_smooth(2.0, 3.5, wv_lod(footprint, 1u)); // (r2b: as cascade 1 fades with the footprint)
        if (foam_mean) {
            wv_farness = 1.0 - kres; // (the share of the foam's cascades the pixel no longer resolves)
        }
        var wv_lace = 0.0;
        if (wv_raw > 0.02 && wv_farness < 0.98 && !wv_feat(128u)) {
            wv_lace = mx_noise(vec3<f32>(p * 0.9, t * 0.05)) * 0.65 + mx_noise(vec3<f32>(p * 2.6, t * 0.11 + 3.0)) * 0.35;
        }
        whitecap = wv_edge(wv_raw, wv_fine, wv_lace * 1.6, wv_farness, p.x, foam_mean);
        if (wv_feat(128u)) {
            if (wv_feat(65536u) && wv_feat(8192u) && wv_raw > 0.002) {
                // Fade to the original coverage once a pixel spans a whole strand.
                crest_film = 1.0 - wg_smooth(0.045, 0.14, footprint);
            }
            if (crest_film < 1.0) {
                whitecap = w_whitecap(wv_raw, wv_fine, p, t, det.y, wv_farness);
            }
            if (crest_film > 0.0) {
                let cover = w_crest_film(base, t, wv_raw, wv_fine, crest_film);
                whitecap = mix(whitecap, cover, crest_film);
            }
        }
        // Near-field capillary ripples: band-limited along grazing footprint and calmed in sheltered harbors.
        let fp_cap = max(footprint, w_fp_along * 0.35);
        let near = wg_smooth(0.04, 0.01, fp_cap) * rough * mix(1.0, 0.45, harbor_lee);
        if (near > 0.0) {
            var bands = vec2f(1.0);
            if W_SURF_OPTICS && WC_FILTER {
                bands = wc_bands(fp_cap, WC_SHORTEST_M).xy;
                let weights = WC_GAIN * bands * near;
                cap_resolved = wu.wv_mss.w * dot(weights, weights);
            }
            let g = w_capillary(p, bands);
            sx = sx + g.x * near;
            sz = sz + g.y * near;
        }
        if (wu.particles.w > 0.5) {
            let cm = (1.0 - wg_smooth(9.0, 18.0, length(p - wu.cam.xz))) * min(rough, 1.0) * mix(1.0, 0.45, harbor_lee);
            if (cm > 0.0) {
                let g = w_ripples_cm(p, t);
                sx = sx + g.x * cm;
                sz = sz + g.y * cm;
            }
        }
    }
    let crest_cover = whitecap;
    // rain on the water: rings where a pixel resolves them (+ splash crowns & sparkles under `--weather-fx`).
    let rain = select(0.0, wg_smooth(0.2, 8.0, skyu.wet.z), sky_on(skyu.flags.x, SKY_RAIN));
    var rain_spark = 0.0;
    if (rain > 0.0) {
        if (sky_weather_fx_on(skyu.cirrus)) {
            let imp = w_rain_impacts(p, skyu.wet.w, rain, v, footprint);
            let near_r = wg_smooth(0.28, 0.04, footprint) * rain;
            sx = sx + imp.x * near_r;
            sz = sz + imp.y * near_r;
            rain_spark = imp.z;
        } else {
            let near_r = wg_smooth(0.15, 0.04, footprint) * rain;
            if (near_r > 0.0) {
                let g = w_rain_rings(p, skyu.wet.w);
                sx = sx + g.x * near_r;
                sz = sz + g.y * near_r;
            }
        }
    }
    if (wv_feat(16384u)) {
        // (`FEAT_AERIAL_OCEAN`) Langmuir wind-circulation convergence foam rows (`det.w`) +
        // Golden Gate tidal-shear lines, giving open water and rainy/storm bays organic wind scale.
        let u_loc = wv_u10(p.x) * (1.0 + 0.45 * storm + 0.45 * rain);
        let lang_wind = wg_smooth(4.8, 10.5, u_loc) * (1.0 - wo_cove(p)) * wg_smooth(15.0, 95.0, signed);
        let tide_rip = tide.y * wg_smooth(0.15, 0.65, ae_sq) * 0.55;
        let lang_raw = ((det.w / 0.3) * (0.45 + 0.75 * ae_sq) + tide_rip) * lang_wind * (0.55 + 0.65 * wg_ocean(p.x) + 0.70 * tide.x + 0.45 * rain);
        if (lang_raw > 0.03) {
            let fm_lg = w_foam_atlas_eval(p, W_FOAM_WIND_AX, 3.4, 0.24, t, 28.0);
            let lg_cov = clamp(lang_raw * (0.14 + 0.22 * storm + 0.16 * rain) * wg_smooth(0.26, 0.80, fm_lg.x), 0.0, 0.40);
            whitecap = max(whitecap, lg_cov);
            if (wv_feat(8192u)) {
                w_fm.x = max(w_fm.x, lg_cov * 0.50);
                w_fm.z = max(w_fm.z, clamp(lang_raw * 0.32 * fm_lg.z, 0.0, 0.38));
                if (w_fm_frame.w <= 0.0) {
                    w_fm_frame = vec4<f32>(W_FOAM_WIND_AX.x, W_FOAM_WIND_AX.y, 3.4, 28.0);
                    w_fm_speed = 0.24;
                }
            }
        }
    }
    let fp_chop = max(footprint, w_fp_along * 0.35);
    let chop = clamp(w_chop(p, t, fp_chop, fine_fade, rough), vec2<f32>(-0.42), vec2<f32>(0.42)) * mix(1.0, 0.40, harbor_lee);
    sx += chop.x;
    sz += chop.y;
    // The breaking surf where the nearest shore is a beach (ocean-surf.js via
    // ocean-open-sea.js): its foam (with the whitecaps, over the surf zone),
    // its face's slope one step shoreward; the collar stands down there.
    // w_lace already filters the bubble network over the whole pixel.
    // Use the same footprint when deciding if it can be thresholded.
    let foam_span = select(w_fp_lat, footprint, W_SURF_OPTICS);
    var surf_cov = 0.0;
    // the breaker under this pixel: its face, its fresh whitewater, its break
    var surf_face = 0.0;
    var surf_ww = 0.0;
    var surf_bored = 0.0;
    if (beach > 0.01 && signed > min(-4.0, w_surf_inland()) && signed < 420.0) {
        let sa = sf_amp_scale(base.x);
        let s0 = w_surf(t, signed, fr.z, beach, sa);
        w_dbg_surf = vec3<f32>(s0.whitewater, s0.bored, sa);
        let s1 = w_surf(t, signed - 0.6, fr.z, beach, sa);
        var dhds = (s1.height - s0.height) / 0.6;
// sf:LIQUID_PHYSICS_ALL+
        // Prevent steep 1D corduroy troughs from turning dark olive-black; inside the 128 m
        // SWE window hand slope ownership over to the real 2D SWE surface gradient.
        let dhds_lim = select(0.38, mix(0.38, 0.16, ae_alt), wv_feat(16384u));
        dhds = clamp(dhds, -dhds_lim, dhds_lim) * (1.0 - lq_near_w * 0.92);
// sf:end
        sx = sx + fr.x * dhds;
        sz = sz + fr.y * dhds;
        // fresh whitewater nearly solid; the foam a bore leaves behind
        // torn into lace that thins as it ages (most of it gone before the
        // next bore, so the lines of breakers stand apart over darker water).
        // (in the last metres the bore is a thin sheet: its foam a lace, no solid band)
        var inner = mix(0.45, 1.0, wg_smooth(2.0, 18.0, signed));
        // (iteration 3, surf break) on the measured bed: the thin sheet over its last 0.1-0.6 m of depth
        let bed_surf = wb.on > 0.0 && wg_gg3(512u);
        if (bed_surf) {
            inner = mix(inner, mix(0.45, 1.0, wg_smooth(0.1, 0.6, wb.depth)), wb.on);
        }
        // (sea r2: as much foam as the waves have height: a sheltered bay beach
        // keeps a thin swash line, not the Pacific's surf lace)
        var sized = wg_smooth(0.12, 0.7, sa);
        if (bed_surf) {
            // on the measured bed a breaker's foam follows its own height: sheltered bay ripples
            // under ~18 cm break without air entrainment; full white bores ramp up over 18-60 cm.
            sized = mix(sized, wg_smooth(0.10, 0.32, SF_AMPLITUDE * sa), wb.on);
        }
        let fresh = sf_fresh_foam(s0.whitewater, lace, p, fr.xy, t, inner) * sized; // broken behind the roller, torn into lace near the sand (water_surf.wgsl)
        // (in a storm the whole surf zone churns: whitewater stays dense between the bores)
        let churn = storm * sized * wg_smooth(-2.0, 25.0, signed) * wg_smooth(520.0, 260.0, signed) * 0.95; // (denser, wider)
        var old = 0.0;
        var torn = 0.0;
        var torn_core = 0.0;
        if (wv_feat(8192u)) {
            // (`FEAT_FOAM_LACE`) never hijack open-ocean `whitecap` into beach `old`/`torn`
            // outside active breaking surf: aged surf lace belongs solely to broken bores & storm churn.
            old = clamp(max(sf_aged_patches(s0.bored * (0.88 * exp(-s0.age / 3.8) + 0.14) * sized * inner, p, fr.xy, t), churn), 0.0, 1.0);
            if (old > 0.003) {
                let near_l = 1.0 - wg_smooth(0.32, 1.8, foam_span);
                let l_du = w_foam_dual(lace, w_lace_fm.w, old, near_l, 0.082);
                torn = l_du.x;
                torn_core = l_du.y;
            }
        } else {
            old = clamp(max(sf_aged_patches((s0.bored * (0.8 * exp(-s0.age / 2.6) + 0.06) * sized + whitecap * (0.3 + 0.5 * storm)) * inner, p, fr.xy, t), churn), 0.0, 1.0); // aged foam in rafts and clearings (water_surf.wgsl)
            torn = wg_smooth(1.0 - old, 1.14 - old, lace);
        }
        if (bed_surf) {
            // (iteration 3, surf break) the foam a dissipative surf zone keeps between
            // its bores (INFERRED: a quarter of the water inside the broken zone)
            // lies in rafts tens of metres across drifting shoreward with clear
            // water between them, each raft a foam sheet with irregular holes
            // (the foam texture's blobs, not the lace's cells: a constant share
            // through the lace's cell walls drew a regular net)
            let q = p - fr.xy * (t * 0.6);
            let raft = wg_smooth(-0.15, 0.35, mx_noise(vec3<f32>(q * 0.04, t * 0.02)));
            let res = s0.bored * sized * inner * 0.25 * raft * wb.on;
            if (res > 0.002) {
                let near_r = 1.0 - wg_smooth(0.15, 2.0, foam_span);
                // (the texture spread over 0..1 as the obstacle foam's, so the share
                // above the threshold 1 - res is about res, the far mean's)
                let ftex = clamp((w_foam_tex(q * 1.3, t * 0.9, near_r) - 0.12) / 0.66, 0.0, 1.0);
                torn = max(torn, mix(wg_smooth(1.0 - res - 0.1, 1.0 - res + 0.1, ftex), res, 1.0 - near_r));
            }
        }
        var landward = select(wg_smooth(-4.0, 0.5, signed), wg_smooth(-1.5, 2.5, signed), wv_feat(8192u));
        if (bed_surf) {
            // (iteration 3, surf break) to the surveyed waterline, wherever the ring lies
            landward = mix(landward, wg_smooth(-40.0, -20.0, signed) * wg_smooth(-0.2, 0.1, wb.depth), wb.on);
        }
        if (wv_feat(8192u)) {
            // Always apply shallow column taper *after* bed_surf so dry-sand cusp pockets stay clean.
            landward = landward * wg_smooth(0.025, 0.14, column);
        }
// sf:LIQUID_PHYSICS_ALL+
        // Inside the live 2D SWE swash zone, hand shallow (< 28 cm) swash foam cleanly over to
        // advected SWE lace (`sw_lq`) so analytic surf rollers never stamp opaque white eggs onto
        // isolated shallow sand depressions poking above wet sand.
        if (lq_near_w > 0.005) {
            landward = landward * mix(1.0, wg_smooth(0.08, 0.30, column), lq_near_w);
        }
// sf:end
        surf_cov = max(fresh, torn) * landward * sf_hand; // x sf_hand
        surf_face = clamp(s0.face * 1.5, 0.0, 1.0) * sized;
        surf_ww = s0.whitewater * sized;
        surf_bored = s0.bored * sized;
        if (wv_feat(8192u)) {
            // Preserve open-ocean whitecaps across the 420 m beach-field transition (no seam/erasure).
            let surf_vis = surf_cov * beach;
            let surf_act = clamp(max(fresh, max(old * 1.12, churn)), 0.0, 1.0) * landward * sf_hand * beach;
            // Cloudy turbulent subsurface plume haloing real foam mats & rollers (atlas B is 0 in clear dark bays!).
            let surf_plume = wg_smooth(0.06, 0.64, surf_act) * pow(w_lace_fm.z, 1.12) * 0.96;
            let near_sf = 1.0 - wg_smooth(0.32, 1.8, foam_span);
            let surf_th = clamp(
                max(fresh * (0.62 + 0.38 * w_lace_fm.y), torn_core * wg_smooth(1.0 - old + 0.02, 1.0 - old + 0.40, lace) * (0.42 + 0.58 * w_lace_fm.y) * landward * sf_hand),
                0.0, 1.0
            ) * beach;
            if (surf_vis > whitecap * 0.85 && surf_vis > 0.005) {
                w_fm = vec4<f32>(max(w_fm.x, mix(surf_vis * 0.70, surf_th, near_sf)), w_lace_fm.y, max(w_fm.z, surf_plume), w_lace_fm.w);
                w_fm_frame = vec4<f32>(W_FOAM_SURF_AX.x, W_FOAM_SURF_AX.y, 1.12, 16.5);
                w_fm_speed = 0.68;
            } else {
                w_fm.z = max(w_fm.z, surf_plume);
            }
            whitecap = max(whitecap, surf_vis);
        } else {
            whitecap = mix(whitecap, surf_cov, beach * sf_hand); // x sf_hand
        }
        collar = collar * (1.0 - beach);
        drift = drift * (1.0 - beach);
    }
    if (wv_feat(8192u)) {
        // Suppress seawall slap collar/drift on beach swash cusps inland of signed = -4 m
        // (where the beach surf block above was skipped, leaking hard-cut speckled triangles onto dry sand!).
        collar = collar * (1.0 - beach);
        drift = drift * (1.0 - beach);
    }
    sf_inject(&sx, &sz, &whitecap, &surf_cov, &surf_face, &surf_ww, &surf_bored, &swash_foam, base, fs, column); // the strip's own surf (water_surf.wgsl)
    // Foam: the collar under the spray and the whitecaps (`foamCoverage`).
    let spray = clamp(drift + whitecap, 0.0, 1.0);
    // + the swash's foam (opaque, as the surf's).
    var foam = max(clamp(collar + spray * (1.0 - collar), 0.0, 1.0), swash_foam);
    surf_cov = max(surf_cov, swash_foam);
    // a thin sheet over sand is nearly flat (its ripples are millimetres).
// sf:LIQUID_PHYSICS_ALL-
    // (0.35, not 0.75: the glassy sheet mirrored the bright sky as a column the eye read as a phantom glint)
    let calm = 1.0 - 0.35 * film;
    sx = sx * calm;
    sz = sz * calm;
// sf:end
// sf:LIQUID_PHYSICS_ALL+
    // Shallow-water normal calm damping (meniscusCalm * shallowCalm * Marangoni surfactantCalm)
    // removes noisy olive chop/capillary static in thin beach swash, then adds the real 2D SWE
    // free-surface gradient & interactive shoe/boat/rock wake slopes.
    let shallow_calm = mix(1.0, wg_smooth(0.03, 0.58, column), beach);
    let foam_calm = 1.0 - 0.62 * clamp(foam, 0.0, 1.0);
    let calm = (1.0 - 0.45 * film) * mix(0.22, 1.0, shallow_calm) * foam_calm;
    sx = sx * calm;
    sz = sz * calm;
    if (lq_w_fs > 0.005) {
        let g_eta = w_lq_grad_eta_from(p, lq_st.r);
        let grad_w = lq_w_fs * mix(1.18, wg_smooth(52.0, 8.0, signed), beach);
        sx = sx + g_eta.x * grad_w;
        sz = sz + g_eta.y * grad_w;
        // Interactive boat Kelvin wakes & turbulent splash foam trails on open Bay, Embarcadero,
        // marinas, and Golden Gate water (no longer gated on `beach > 0.01`).
        if (beach < 0.25) {
            let wk_raw = clamp(lq_ph.b * 1.18 + lq_st.w * 0.56, 0.0, 0.95) * lq_w_fs * (1.0 - beach * 4.0);
            if (wk_raw > 0.025) {
                let near_wk = 1.0 - wg_smooth(0.20, 1.5, foam_span);
                var wk_cov = 0.0;
                if (wv_feat(8192u)) {
                    let adv_wk = p - lq_st.yz * 0.32;
                    let wk_fm = w_foam_atlas_eval(adv_wk, W_FOAM_WIND_AX, 1.45, 0.36, t, 6.5);
                    let wk_du = w_foam_dual(wk_fm.x, wk_fm.w, wk_raw, near_wk, 0.085);
                    wk_cov = wk_du.x * wg_smooth(0.025, 0.18, wk_raw);
                    if (wk_cov > 0.004) {
                        let wk_th = wk_du.y * wg_smooth(1.0 - wk_raw + 0.02, 1.0 - wk_raw + 0.34, wk_fm.x) * (0.45 + 0.55 * wk_fm.y) * 0.78;
                        let wk_pl = pow(wk_fm.z, 1.25) * wk_raw * 0.62;
                        w_fm = vec4<f32>(max(w_fm.x, wk_th), mix(w_fm.y, wk_fm.y, 0.75), max(w_fm.z, wk_pl), wk_fm.w);
                        if (w_fm_frame.w <= 0.0) {
                            w_fm_frame = vec4<f32>(W_FOAM_WIND_AX.x, W_FOAM_WIND_AX.y, 1.45, 6.5);
                            w_fm_speed = 0.36;
                        }
                    }
                } else {
                    let wk_tex = clamp((w_foam_tex(p * 1.35 - lq_st.yz * 0.32, t, near_wk) - 0.16) / 0.68, 0.0, 1.0);
                    wk_cov = wg_smooth(1.0 - wk_raw - 0.12, 1.0 - wk_raw + 0.14, wk_tex) * wg_smooth(0.025, 0.18, wk_raw);
                }
                swash_foam = max(swash_foam, wk_cov);
                foam = max(foam, wk_cov);
                surf_cov = max(surf_cov, wk_cov);
            }
        }
    }
// sf:end
    var film_opacity = 1.0;
    var n_foam = vec3<f32>(0.0, 1.0, 0.0);
    if (wv_feat(8192u)) {
        if (foam > 0.005) {
            // Ensure seawall slap / obstacle wash / drift / Bay swash foam also carry valid
            // thickness, plume, mound height & spatially-constant relief frame.
            let col_dom = max(collar, drift);
            if (col_dom > max(whitecap, swash_foam) && col_dom > 0.005) {
                w_fm.x = max(w_fm.x, col_dom * (0.55 + 0.45 * w_fm.y));
                w_fm.z = max(w_fm.z, wg_smooth(0.03, 0.55, col_dom) * 0.65);
                if (w_fm_frame.w <= 0.0) {
                    w_fm_frame = vec4<f32>(W_FOAM_WIND_AX.x, W_FOAM_WIND_AX.y, 1.55, 8.5);
                    w_fm_speed = 0.28;
                }
            }
            if (w_fm_frame.w <= 0.0) {
                // Bay beach swash edge (from sf_inject) or fallback foam without an explicit frame.
                let has_lace = w_lace_fm.x + w_lace_fm.y > 0.001;
                w_fm = vec4<f32>(
                    max(w_fm.x, foam * 0.68),
                    select(w_fm.y, w_lace_fm.y, has_lace),
                    max(w_fm.z, select(foam * 0.25, w_lace_fm.z * foam * 0.42, has_lace)),
                    select(w_fm.w, w_lace_fm.w, has_lace)
                );
                w_fm_frame = vec4<f32>(W_FOAM_SURF_AX.x, W_FOAM_SURF_AX.y, 1.12, 16.5);
                w_fm_speed = 0.68;
            }
            // Dedicated 3D sculpted foam normal with bounded gentle relief so sunlit foam pillows
            // stay softly modeled without turning steep crevices back-facing dark.
            // A thin film follows the wave slope. Only use the larger foam
            // mounds for the remainder (surf, wash, wakes and distant foam).
            let film_share = crest_film * min(1.0, crest_cover / foam);
            var slope = vec2f(sx, sz) * mix(0.55, 1.0, film_share);
            if (film_share < 1.0) {
                let fg = clamp(w_foam_relief_grad(p, t, w_fm.y) * 0.68, vec2f(-1.25), vec2f(1.25));
                slope += (1.0 - film_share) * fg * (0.50 + 0.50 * wg_smooth(0.06, 0.55, foam));
            }
            if (wv_feat(65536u) && footprint < 0.12) {
                // Follow the breaking crest or wash in material space. Keep gaps
                // between clusters visible after the individual films are subpixel.
                let q = base - w_fm_frame.xy * (w_fm_speed * t);
                var clusters = vec4f(1.0, 0.5, 0.5, 0.5);
                if (film_share < 1.0) {
                    clusters = textureSampleGrad(w_foam_atlas, w_repeat, q * 0.58, 0, wdx * 0.58, wdy * 0.58);
                }
                let fill = mix(wg_smooth(0.17, 0.65, clusters.r), 1.0, film_share);
                let nearby = 1.0 - wg_smooth(0.024, 0.12, footprint);
                film_opacity = mix(1.0, 0.13 + 0.75 * fill, nearby);
                if (footprint < 0.022) {
                    // Curved films have opposed slopes at the two rims. Fade
                    // their life cycle before mip filtering averages the phases.
                    let uv = q * 2.0 + (clusters.gb - vec2<f32>(0.5)) * 0.04;
                    let cap = textureSampleGrad(w_foam_atlas, w_repeat, uv, 1, wdx * 2.0, wdy * 2.0);
                    let resolved = 1.0 - wg_smooth(0.002, 0.022, footprint);
                    let age = fract(cap.a + t * 0.24);
                    let live = wg_smooth(0.0, 0.17, age) * (1.0 - wg_smooth(0.89, 1.0, age));
                    let scatter = cap.b * mix(1.0, live, 1.0 - wg_smooth(0.001, 0.004, footprint));
                    film_opacity = mix(film_opacity, (0.20 + 0.80 * fill) * (0.13 + 0.87 * scatter), resolved);
                    slope -= (cap.rg * 2.0 - vec2<f32>(1.0)) * (0.86 * resolved);
                }
            }
            n_foam = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));
        }
    } else if (foam > 0.001) {
        // Foam relief: its own light and shade (0.30 RMS slope at full foam).
        let rs = 0.2 / WS_GRAIN_FREQ;
        let r1 = mx_noise(vec3<f32>((p.x + rs) * WS_GRAIN_FREQ, p.y * WS_GRAIN_FREQ, shore * 0.9 - t * 1.2));
        let r2 = mx_noise(vec3<f32>(p.x * WS_GRAIN_FREQ, (p.y + rs) * WS_GRAIN_FREQ, shore * 0.9 - t * 1.2));
        let rg = foam * 0.30 / (0.976 * WS_GRAIN_FREQ);
        sx = sx + (r1 - relief) / rs * rg;
        sz = sz + (r2 - relief) / rs * rg;
    }
    // (brdf) the facets a grazing eye sees: a slope turned away from the eye
    // past the view's own elevation is hidden behind the crest in front of it,
    // and what the pixel sees there is that crest's face, turned toward the
    // eye. Slopes turned away by more than a quarter of the view's elevation
    // are mirrored about that line (continuous, the spread of slopes kept), so
    // no back-facing normal mirrors the bright horizon as a pale dash on every
    // crest at a grazing view (Bruneton et al. 2010 weigh the facets by what
    // the eye sees the same way); the lowest sky a facet then mirrors is half
    // the view's own elevation.
    let vlen = length(v.xz);
    if (brdf && vlen > 1e-3) {
        let vh = v.xz / vlen;
        let lim = -0.25 * v.y / vlen;
        let ta = -(sx * vh.x + sz * vh.y); // the slope toward the eye
        if (ta < lim) {
            let d = 2.0 * (lim - ta);
            sx = sx - d * vh.x;
            sz = sz - d * vh.y;
        }
    }
    // the groundswell's slope (it tilts whole patches of the wind sea)
    let n = normalize(vec3<f32>(-sx, 1.0, -sz));
    var ndf_aa = 0.0;
    if (brdf || wv_feat(16384u)) {
        // Projected-space Tokuyoshi-Kaplanyan NDF specular anti-aliasing folds sub-pixel wave
        // normal variance into m2/alpha2, eliminating shadow-zone & aerial capillary glitter static.
        let dndx = dpdx(n);
        let dndy = dpdy(n);
        ndf_aa = min(1.05 * (dot(dndx, dndx) + dot(dndy, dndy)), 0.28);
    }

    // --- the sun lobe's roughness (Cox-Munk unresolved slope variance).
    let kpx = WG_PI / max(footprint, 1e-4);
    let unresolved = clamp(log2(110.0 / kpx) / 9.0, 0.0, 1.0);
    // (+ rain's splashes freckle the surface matte)
    let rain_m2 = select(rain * 0.08, rain * mix(0.028, 0.082, ae_sq) * (1.0 - 0.38 * det.z), wv_feat(16384u));
    var alpha2 = WO_ROUGHNESS * WO_ROUGHNESS + unresolved * rough * rough * WS_MSS * 2.0 + foam * 0.2 + rain_m2 + storm * 0.03 + ndf_aa; // (rain and storm matte) // (rain's splashes make the far water matte)
    var sigma_unres = sqrt(unresolved * rough * rough * WS_MSS);
    // (brdf) the slope variance the pixel does not resolve, from the sea
    // itself (Bruneton et al. 2010's split of one slope distribution between
    // the geometry and the BRDF): the Cox-Munk total for the wind here
    // (clean 0.003 + 0.00512 U, under a slick 0.008 + 0.00156 U; Cox and Munk
    // 1954) is conserved at every range. What the cascades carry and the
    // pixel's normal no longer shows (faded with the footprint) joins the
    // capillary slopes under the spectrum's 10 cm cut (the total less the
    // spectrum, at least a quarter of it, as the gusts and slicks modulate
    // it); foam, rain and a storm's spray make it matte as before.
    var m2 = alpha2;
    if (brdf) {
        // (the gusts carry the wind 40 % either side of its mean; Cox and Munk's
        // slick law where the sea detail lays a slick)
        var u10 = wv_u10(p.x) * mix(0.6, 1.4, det.y);
        if (wind_tex) {
            // (wind texture: the paws darker and lighter than the sea detail alone; over the tidal jet the slopes steepen)
            u10 = wv_u10(p.x) * mix(0.45, 1.6, wg_smooth(0.1, 0.9, det.y)) * (1.0 + 0.5 * tide.x + 0.7 * tide.y);
        }
        let cm = mix(0.003 + 0.00512 * u10, 0.008 + 0.00156 * u10, det.z);
        let near_taps = wg_smooth(0.04, 0.01, footprint) * rough; // (the capillary taps resolve a share of it near the eye)
        var sub = max(cm - wv_var_all, 0.25 * cm) * (1.0 - 0.5 * near_taps) * mix(1.0, 0.62, harbor_lee);
        if W_SURF_OPTICS && WC_FILTER {
            // The spectrum can already carry the entire local wind budget.
            // Only the residual after the resolved taps can widen the lobe.
            sub = max(0.0, max(0.0, cm - wv_var_all) * mix(1.0, 0.62, harbor_lee) - cap_resolved);
        }
        let unres = sub + max(wv_var_all - wv_var_res, 0.0);
        m2 = max(unres + foam * 0.2 + rain_m2 + storm * 0.03 + ndf_aa, 4e-4);
        sigma_unres = sqrt(unres);
        alpha2 = m2; // (the probe's blur follows it too)
    }
    let water_opt = op_at(world, 0u, vec2u(0u), false);
    var roughness = clamp(sqrt(sqrt(alpha2)), 0.02, 0.95);
    if (water_opt != 0u && op_load(water_opt + 2u).x >= 0.) { roughness = op_load(water_opt + 2u).x; }

    // --- Fresnel and the reflected sky (raised by the unresolved slope, the
    // below-horizon share faded to the dark sea).
    let dot_nv = clamp(dot(n, v), 0.0, 1.0);
    // a rough sea at grazing angles shadows and masks its own facets,
    // so its reflectance near the horizon stays under about 0.72: the far band
    // reads darker than the sky over it instead of a clipped white strip.
    // (the cap only far out: near the eye a grazing view is a mirror, the bottom unseen)
    var fres = min(wo_fresnel(max(dot_nv, 1e-4), WO_IOR), mix(0.97, 0.72, wg_smooth(150.0, 1500.0, dist)));
    if (brdf) {
        // (the mean over the visible facets, the unresolved slopes' spread in the view's plane: half the variance)
        fres = wo_mean_fresnel(dot_nv, sqrt(0.5 * m2));
    }
    let r = reflect(-v, n);
    let rise = sigma_unres * 1.3 * (1.0 - max(r.y, 0.0));
    let rup = normalize(vec3<f32>(r.x, max(r.y, 0.004) + rise, r.z));
    // The sky as the frame draws it (the graded dome), so the mirror's sky
    // matches the sky pixels the screen-space march reads elsewhere; the scene
    // probe for what stands in it (buildings round the viewer), told apart
    // from its sky as fa_glazing tells them apart.
    let dome_main = w_atmo_dome(rup);
    let base_dome = w_vc_cloud_dome(rup, dome_main); // atmosphere sky + off-screen volumetric cloud dome
    var dome = w_drawn_sky(rup, base_dome); // the sky as drawn (the atmosphere sky + volumetric clouds)
    var ppr_in = 0.0; // (ppr blur) the projected reflection read per facet below
    if (brdf) {
        if (!(with_copy && wv_feat(256u))) {
            dome = fs_far_mirror2(r, dome, view_dist); // the far land in the mirror under it, by its distance (ppr: the projected reflection carries it)
        }
    } else {
        dome = fs_far_mirror(r, dome); // the far land (1e-9 / view depth, DEPTH_K) in the mirror under it
    }
    // At full sky weight neither probe can contribute to the mirror.
    let sky_height = wg_smooth(0.12, 0.35, rup.y);
    if (sky_height < 1.0 && wu.flags.y > 0.5) {
        let lod = clamp(log2(128.0) + 2.0 * log2(max(1.16 * roughness, 1e-4)), 0.0, 4.0);
        let pr = w_probe_sample(rup, lod);
        let an = lk_sky_sample(rup);
        let lp = lk_luma(pr);
        let la = lk_luma(an);
        // what stands in the mirror off the screen stands low over the
        // water; higher up the cube's texels are sky, and the drawn sky is the
        // one to show (a cube from another hour read as "geometry" and painted
        // the sea a stale blue).
        let sky_like = max(wg_smooth(0.55, 0.85, min(lp, la) / max(max(lp, la), 1e-6)), sky_height);
        // (`--wave-reflections`) One cube, taken where the viewer stands and
        // read by direction alone, stands for the mirror only near that point:
        // farther out, the shore it saw beside the viewer was reflected by the
        // sea at every distance, ending in a straight vertical edge across the
        // water. 16-64 m: parallax under a twentieth of a shore hundreds of
        // metres off (ESTIMATE). Past it the drawn sky and far land stand.
        let near = select(1.0, 1.0 - wg_smooth(16.0, 64.0, length(world.xz - wu.probe.xz)), W_WAVE_REFL);
        dome = mix(dome, mix(pr, dome, sky_like), near);
    } else if (sky_height < 1.0 && pg_live()) {
        // the probe grid (`--probe-grid`, probe_grid.wgsl) in the single probe's
        // place: the probes round this point of the water, the same test of
        // its sky, the drawn dome where no probe reaches.
        let ps = pg_select(world);
        if (ps.cover > 0.0) {
            let lod = clamp(lx_probe_table[0].y + 2.0 * log2(max(1.16 * roughness, 1e-4)), 0.0, lx_probe_table[0].z - 1.0);
            let pr = pg_sample(ps, rup, lod);
            let an = lk_sky_sample(rup);
            let lp = lk_luma(pr);
            let la = lk_luma(an);
            let sky_like = max(wg_smooth(0.55, 0.85, min(lp, la) / max(max(lp, la), 1e-6)), sky_height);
            dome = mix(dome, mix(pr, dome, sky_like), ps.cover);
        }
    }
// sf:UNIFIED_REFLECT_ALL+
    dome = w_skyline_reflect(world, rup, dome, roughness, dist);
// sf:end
    // the dark sea a below-horizon ray stands in for, from the sky this mirror shows.
    var sky0 = mix(dome * 0.35, dome, wg_smooth(-0.12, 0.08, r.y));
    if (brdf && wv_feat(1024u)) {
        // (grazing) the reflection integrated over the unresolved facets the
        // eye sees, in the view's plane (where the tilt changes what the mirror
        // shows; across it the sky barely changes): six tilts of the resolved
        // normal toward and away from the eye at -2 .. 2 of the slopes' spread
        // in that plane (Gaussian weights), each weighted by the area the eye
        // sees of it (n.v, a facet turned away is hidden) and by its own exact
        // Fresnel, reflecting the sky in its own direction (a ray under the
        // horizon meets the next wave: the dark sea's stand-in, as above). So a
        // grazing view's facets that mirror the bright low sky at nearly
        // total reflection count as much as they should, instead of one mean
        // Fresnel times the sky one raised direction shows (Bruneton et al.
        // 2010 integrate the same product over the slope distribution).
        // The drawn sky's ratio to the dome at the main direction (its clouds,
        // haze and far land) carries over to every tilt.
        var spread = wc_reflection_spread(m2, max(wv_var_all - wv_var_res, 0.0), wv_var_lat_un);
        let vh = normalize(v.xz + vec2<f32>(1e-5, 0.0));

        let carry = dome / max(dome_main, vec3<f32>(1e-5));
        let spec_sky_g = at_spectral_sky_on(skyu.atmo_g.w);
        let dm_l = max(lk_luma(dome_main), 1e-5);
        let d_l = max(lk_luma(dome), 1e-5);
        let w_ov = smoothstep(0.10, 0.45, length(dome / d_l - dome_main / dm_l));
        let lum_ratio = d_l / dm_l;
        var acc = vec3<f32>(0.0);
        var acc_f = 0.0;
        var acc_w = 0.0;
        // (iteration 2, ppr blur: water-5) the frame's geometry in the mirror read
        // per facet too: each tilt's own reflected ray carried to the distance of
        // what the flat mirror shows here and read in the projected reflection, so
        // the mirror image is filtered by the slopes the pixel does not resolve
        // (sharp on glassy water, a broken streak in chop, nothing coherent where
        // the facets spread it over the sky), each facet turned across the view
        // too, by the spread across the view the pixel does not resolve (the
        // footprint across a grazing view is centimetres, so most of the
        // sideways slopes are the normal's own and break the image into dashes
        // pixel by pixel): a fixed kernel, the tilts alternately that spread to
        // either side (zero mean, the spread's variance, no reseeding from frame
        // to frame for the temporal resolve to average)
        let ppr_blur = with_copy && wv_feat(256u) && wg_gg2(8u) && sf_inj.rough < 0.5;
        var t0 = -1.0;
        var acc_ppr_w = 0.0;
        if (ppr_blur) {
            let s0 = w_ppr_src3(vec2<i32>(frag.xy));
            if (s0.x >= 0) {
                t0 = length(w_px_world(s0) - world);
            }
// sf:LIQUID_PHYSICS_ALL-
            ppr_in = 1.0;
// sf:end
        }
        // (`--wave-reflections`) The waves turn a ray up and down by twice their
        // slope, so water beyond the flat mirror's outline still finds what
        // stands there on some facet: look for it up and down the frame by that
        // much, and read with the whole of the slopes' spread. Without this the
        // image ended in the flat mirror's straight edge.
        // how far from the image's own rows its source was found (1: here), so
        // the image thins toward the search's reach and ends on no row
        var ppr_fade = 1.0;
        if (W_WAVE_REFL && ppr_blur) {
            let sig = clamp(sqrt(max(wv_var_all, m2)), 0.03, 0.18);
            if (t0 < 0.0) {
                let flat_r = vec3<f32>(-v.x, max(v.y, 0.002), -v.z);
                let c0 = wu.view_proj * vec4<f32>(world + flat_r * 200.0, 1.0);
                let c1 = wu.view_proj * vec4<f32>(world + (flat_r + vec3<f32>(0.0, 2.0 * sig, 0.0)) * 200.0, 1.0);
                if (c0.w > 1e-3 && c1.w > 1e-3) {
                    let step_px = (c1.y / c1.w - c0.y / c0.w) * -0.5 * f32(w_active_dims().y);
                    // the nearest first, on a slant that differs pixel by pixel
                    // so the search's own steps do not show
                    let jit = 0.75 + 0.5 * fract(52.9829189 * fract(dot(frag.xy, vec2<f32>(0.06711056, 0.00583715))));
                    for (var j = 0; j < 8; j = j + 1) {
                        let away = f32(j / 2 + 1) * 0.3 * jit * select(1.0, -1.0, (j & 1) == 1);
                        let s1 = w_ppr_src3(vec2<i32>(frag.xy + vec2<f32>(0.0, step_px * away)));
                        if (s1.x >= 0) {
                            t0 = length(w_px_world(s1) - world);
                            ppr_fade = 1.0 - f32(j / 2) * 0.25;
                            break;
                        }
                    }
                }
            }
            if (t0 > 0.0) {
                spread.x = max(spread.x, 0.7 * sig);
                ppr_in = 1.0;
            }
        }
        let crs = vec2<f32>(-vh.y, vh.x);
        // the unresolved spread across the view: half the isotropic part (under the spectrum's cut, foam, rain) and the cascades' own
        for (var k = 0; k < 6; k = k + 1) {
            // (under a mirror tap each node is spread over its share of the
            // slopes, so six points do not draw six copies)
            let jit = w_ppr_ign(frag.xy + vec2<f32>(f32(k) * 17.0, f32(k) * 29.0));
            let a = (W_FACET_NODES[k] + select(0.0, (jit - 0.5) * 0.9, ppr_blur && t0 > 0.0)) * spread.x;
            let nk = normalize(vec3<f32>(n.x + vh.x * a * n.y, n.y, n.z + vh.y * a * n.y));
            let cv = dot(nk, v);
            if (cv <= 0.0) {
                continue;
            }
            let wk = exp(-0.5 * W_FACET_NODES[k] * W_FACET_NODES[k]) * cv;
            let fk = wo_fresnel(cv, WO_IOR);
            let rk = reflect(-v, nk);
            let dk = normalize(vec3<f32>(rk.x, max(rk.y, 0.004), rk.z));
            let sky_k = w_atmo_dome(dk);
            // (`--spectral-sky`) Avoid per-channel `dome / dome_main` channel explosion (which turns
            // white cloud reflections pink and blue-hour reflections purple whenever saturated sky
            // has tiny linear R): keep exact `sky_k` gradient on open sky and scalar-scaled `dome`
            // on clouds / drawn-sky overrides.
            let lk_base = select(
                sky_k * carry,
                mix(sky_k * lum_ratio, dome * clamp(lk_luma(sky_k) / dm_l, 0.25, 2.5), w_ov),
                spec_sky_g,
            );
            var lk = lk_base * mix(0.35, 1.0, wg_smooth(-0.12, 0.08, rk.y));
            let ppr_rk_min = select(-0.02, -0.06, SF_LIQUID_PHYSICS);
            if (ppr_blur && t0 > 0.0 && rk.y > ppr_rk_min) {
                // (ppr blur) the sideways turn: + and - the spread across the view on alternate tilts
                let jl = spread.y * (2.0 * w_ppr_ign(frag.xy + vec2<f32>(f32(k) * 41.0, 7.0)) - 1.0) * 1.4;
                let nj = normalize(vec3<f32>(nk.x + crs.x * jl * nk.y, nk.y, nk.z + crs.y * jl * nk.y));
                let tap = w_ppr_tap(world, reflect(-v, nj), t0);
                if (tap.w > 0.0) {
                    lk = mix(lk, min(tap.rgb, max(lk * WS_SCENE_CEIL, vec3<f32>(WS_SCENE_CEIL_FLOOR))), tap.w * ppr_fade);
                    acc_ppr_w = acc_ppr_w + tap.w * ppr_fade * wk * fk;
                }
                w_dbg_ppr = w_dbg_ppr + vec2<f32>(tap.w * wk * fk, select(0.0, 1.0, t0 > 0.0));
            }
            acc = acc + lk * (wk * fk);
            acc_f = acc_f + wk * fk;
            acc_w = acc_w + wk;
        }
        if (acc_w > 1e-6 && acc_f > 1e-7) {
            sky0 = acc / acc_f;
            fres = acc_f / acc_w;
            w_dbg_ppr.x = w_dbg_ppr.x / acc_f;
// sf:LIQUID_PHYSICS_ALL+
            if (ppr_blur) {
                if (t0 > 0.0 && (W_WAVE_REFL || acc_ppr_w > 0.04 * acc_f)) {
                    ppr_in = 1.0;
                } else if (t0 <= 0.0) {
                    // Signal `fs_copy` that flat PPR already missed (skip redundant 5-tap `w_ppr_reflect`
                    // loop, keeping only the lean 1-tap `w_far_tap` for distant headlands).
                    ppr_in = 2.0;
                }
            }
// sf:end
        }
    }
    // a wind-roughened surface mixes each pixel's mirror with the paler
    // sky around it: the reflected sky a fifth less saturated (the bay read pool-blue)
    // (more at dusk, when the low sky's belt and afterglow turned the bay magenta)
    let dusk_d = wg_smooth(0.25, 0.0, look.sun.y) * (1.0 - wg_smooth(0.6, 0.95, skyu.night.z));
    var grey_k = 0.28 + 0.3 * dusk_d; // (0.28: the Embarcadero read clean cobalt)
    if (wg_gg3(4096u) && brdf && wv_feat(1024u)) {
        // (iteration 3, water body) the constant 0.28 grey on the reflected sky
        // was a look value with no source (round 2 set it so the Embarcadero read
        // clean cobalt), so it goes (rule 7: every constant cites its source or
        // is INFERRED with a reason). The dusk share, the same kind of value, is
        // kept as round 2 had it (INFERRED, uncited: the low sky's belt and
        // afterglow turned the bay magenta), pending a cited replacement.
        grey_k = 0.3 * dusk_d;
    }
    if (at_spectral_sky_on(skyu.atmo_g.w)) {
        // (`--spectral-sky`) 12-band Chappuis optics resolve true blue-hour sapphire & coral sunset
        // without the 3-band magenta floor, so drop the legacy 58% grey desaturation wash on Bay water.
        grey_k = 0.06;
    }
    var sky = mix(sky0, vec3<f32>(lk_luma(sky0)), grey_k);
    // what the mirror cannot see in the frame but stands over the
    // water (the pier deck over its own shade): the reflected ray a few metres
    // up hidden behind nearer geometry is inside it, so the sky is not there.
    if (with_copy && r.y > 0.0 && sf_inj.rough < 0.5) { // not in the strip's churned water (nothing stands over the surf; its mirror is blurred)
        // a short march up the mirror ray (0.5 m to about 20 m, eight
        // growing steps) for what stands over the water at its foot (a wall face, a
        // deck), then a bisection to its surface, the frame there as the mirror
        // image (not the first step's point, which is off the true image)
        var hid = 0.0;
        var hcol = sky * 0.12;
        var a = 0.0;
        var b = 0.5;
        for (var k = 0; k < 8; k = k + 1) {
            let q = world + r * b;
            let sq = w_to_screen(q);
            if (sq.x <= 0.0 || sq.x >= 1.0 || sq.y <= 0.0 || sq.y >= 1.0) {
                break;
            }
            let sdp = w_scene_depth(sq.xy);
            let qd = w_view_depth(q);
            if (sdp < qd - 0.2 && qd - sdp < max(2.0, b * 0.6)) {
                hid = 1.0 - smoothstep(8.0, 20.0, b);
                break;
            }
            a = b;
            b = b * 1.6;
        }
        if (hid > 0.0) {
            for (var k = 0; k < 5; k = k + 1) {
                let m = 0.5 * (a + b);
                let q = world + r * m;
                if (w_view_depth(q) > w_scene_depth(w_to_screen(q).xy)) {
                    b = m;
                } else {
                    a = m;
                }
            }
            let sq = w_to_screen(world + r * b);
            hcol = textureSampleLevel(w_scene, w_clamp, w_scene_uv(sq.xy), 0.0).rgb * 0.9;
        }
        sky = mix(sky, min(hcol, sky * 2.0), hid);
    }
    // at night the city's glow on the low sky stands in the water
    // between the lamp columns (never darker than half the horizon's glow)
    // (`--true-sources`: the sky the water mirrors, never raised)
    let night_floor_on = !TRUE_SOURCES && skyu.night.z > 0.6 && (!at_spectral_sky_on(skyu.atmo_g.w) || skyu.atmo.y < -0.105);
    if (night_floor_on) {
        // (night only: at blue hour the pink horizon band floored the bay magenta)
        let hg = w_atmo_dome(normalize(vec3<f32>(r.x, 0.03, r.z)));
// sf:AAA_BUILDINGS-
        sky = max(sky, vec3<f32>(lk_luma(hg)) * 0.5 * wg_smooth(0.6, 0.95, skyu.night.z));
// sf:end
// sf:AAA_BUILDINGS+
        let n_floor = mix(vec3<f32>(lk_luma(hg)), hg * vec3<f32>(0.88, 0.94, 1.16), 0.82);
        sky = max(sky, n_floor * 0.5 * wg_smooth(0.6, 0.95, skyu.night.z));
// sf:end
    }

    // --- the sun glint (GGX D V F NdL, clamped as tidewater clamps it) under the cascades.
    let l = look.key_dir.xyz;
    let ndl = max(dot(n, l), 0.0);
    let vc_on = sky_vol_clouds_on(skyu.cirrus);
    var vc_tr = 1.0;
    var vc_sh = 0.0;
    if (vc_on) {
        let vc_cs = w_vc_cloud_shadow(world, l);
        vc_tr = vc_cs.x;
        vc_sh = vc_cs.y;
        if (vc_sh > 0.001) {
            // Wind-roughened water facets inside a cumulus shadow reflect the darker, cooler cloud
            // underside by day and warm dusk plum-slate at golden hour (never cooling golden Bay water icy blue).
            let gold_sh = 1.0 - wg_smooth(0.06, 0.22, l.y);
            let sh_tint = mix(vec3<f32>(0.56, 0.63, 0.74), vec3<f32>(0.74, 0.70, 0.72), gold_sh);
            let refl_sh = vc_sh * mix(0.80, 1.0, wg_smooth(0.03, 0.28, roughness));
            sky = sky * mix(vec3<f32>(1.0), sh_tint, refl_sh);
        }
    }
    // The cascaded sun shadow at the surface: on the glint, the foam and the
    // sun the water body scatters (buildings and piers shade the water).
    let cloud_t = sky_cloud_transmittance(world); // + the cloud decks' shadow
    let geo_shadow = w_shadow(world, vec3<f32>(0.0, 1.0, 0.0));
    let shadow = geo_shadow * cloud_t;
    // Overhead structures (bridge decks, piers) partially occlude the bright sky dome too,
    // calming high-contrast grazing capillary specular sparkle static inside bridge shadows.
    let shadow_grazing = (1.0 - geo_shadow) * wg_smooth(0.36, 0.06, dot_nv);
    sky = mix(sky, dome * 0.74, shadow_grazing * 0.42) * mix(0.84, 1.0, geo_shadow);
    var glint_shadow = shadow;
    if (vc_on) {
        // Forward-scattered cloud light spreads over a broad cone and extinguishes coherent
        // solar glitter steeply under thick cumulus cores; at grazing golden hour preserve a soft
        // warm solar sheen when the sun glows visibly through thin sunset clouds.
        let gold_gl = 1.0 - wg_smooth(0.06, 0.22, l.y);
        let vc_glint_day = vc_tr * smoothstep(0.06, 0.65, vc_tr);
        let vc_glint_t = mix(vc_glint_day, pow(clamp(vc_tr, 0.0, 1.0), 0.78), 0.55 * gold_gl);
        glint_shadow = geo_shadow * vc_glint_t;
    }
    var glint = vec3<f32>(0.0);
    // the sun as it reaches the sea through the atmosphere (the sky slice's
    // `sun_glint`), past the rig's horizon envelope: the glitter path lasts until the
    // sun's upper limb sets
    // (r11b: its strength from `sun_glint`, its colour the key's while the sun is above
    // about 5 degrees, turning to `sun_glint`'s own colour only over the last 2-5 degrees:
    // morning and golden paths warm white-gold, only the sunset path red)
    let sg_l = lk_luma(skyu.sun_glint.xyz);
    let k_l = lk_luma(look.key.xyz);
    let sg_warm = select(skyu.sun_glint.xyz, look.key.xyz * (sg_l / max(k_l, 1e-6)), k_l > 1e-6);
    let sg_rgb = mix(skyu.sun_glint.xyz, sg_warm, wg_smooth(0.035, 0.087, skyu.sun_glint.w));
    let key_g = select(look.key.xyz, sg_rgb, skyu.flags.x != 0u);
    // Reflect the apparent disc drawn by the sky. Its refracted elevation
    // also governs which piece of the skyline can block it.
    let sun_axis = normalize(look.sun.xz + vec2f(1e-7, 0.0));
    let sun_y = skyu.sun_glint.w;
    let apparent = sun_axis * sqrt(max(1.0 - sun_y * sun_y, 0.0));
    let lg = select(l, vec3f(apparent.x, sun_y, apparent.y), skyu.flags.x != 0u && sg_l > 0.0);
    let ndl_g = max(dot(n, lg), 0.0);
    if (ndl_g > 0.0 && lg.y > -0.05) {
        let h = normalize(lg + v);
        let ndh = max(dot(n, h), 0.0);
        let vdh = max(dot(v, h), 0.0);
        let ndv = max(dot(n, v), 1e-4);
        let dd = ndh * ndh * (alpha2 - 1.0) + 1.0;
        let dggx = alpha2 / (dd * dd * WG_PI);
        let gv = ndl_g * sqrt(ndv * ndv * (1.0 - alpha2) + alpha2);
        let gl = ndv * sqrt(ndl_g * ndl_g * (1.0 - alpha2) + alpha2);
        let vis = 0.5 / max(gv + gl, 1e-5);
        var spec = dggx * vis * wo_fresnel(vdh, WO_IOR) * ndl_g;
        if (brdf) {
// sf:WAVE_OPTICS+
            // Integrate a uniform solar disc into the unresolved slope lobe.
            // Its angular variance per axis is radius²/4. Mapping into the
            // half vector scales the axes by 1/2 and 1/(2 V.H). Keep the
            // second moment finite as the light falls below the horizon.
            let disc_m2 = (WO_SUN_SR / (16.0 * WG_PI)) * (1.0 + 1.0 / max(vdh * vdh, 0.0025));
            spec = wo_beckmann_spec(n, v, lg, m2 + WO_ROUGHNESS * WO_ROUGHNESS + select(0.0, disc_m2, wv_feat(16u)));
// sf:WAVE_OPTICS-
            spec = wo_beckmann_spec(n, v, lg, m2 + WO_ROUGHNESS * WO_ROUGHNESS); // the glitter path's width is the sea's own slope spread
// sf:end
        }
        if (wv_feat(16u)) {
// sf:WAVE_OPTICS+
            // Resolved crests already move the highlight with the spectrum.
            // The unresolved contribution is its expectation, independent of
            // the camera heading and the phase of a discrete sampling clock.
            spec = min(spec, WO_SPEC_CEILING);
// sf:WAVE_OPTICS-
            // (glint) the mean lobe times this pixel's count of glinting facets
            // over the count expected: the probability that one of the
            // unresolved facets (Beckmann, the lobe's own slope variance about the
            // resolved normal) has its normal inside the sun's disc as seen in
            // half-vector space, D cos(theta_h) x the disc's solid angle / (4 v.h),
            // times the facets per square metre.
            let mg = select(alpha2, m2 + WO_ROUGHNESS * WO_ROUGHNESS, brdf);
            let ch = max(ndh, 1e-3);
            let ch2 = ch * ch;
            let d_b = exp(-(1.0 - ch2) / (ch2 * mg)) / (WG_PI * mg * ch2 * ch2);
            let dens = WS_GLINT_FACETS * d_b * ch * WO_SUN_SR / (4.0 * max(vdh, 0.05));
            var g_mul = w_glints(world.xz, sun_axis, w_fp_lat, w_fp_along, dens, t);
            if (wv_feat(16384u)) {
                // (`FEAT_AERIAL_OCEAN`) Converge stochastic Poisson draws smoothly to their
                // analytical Cox-Munk mean (1.0) at aerial pixel footprints and steep downward
                // angles so high-altitude water never speckles with isolated white confetti dots.
                let ae_glint_s = wg_smooth(0.10, 0.45, w_fp_lat) * (0.68 + 0.32 * wg_smooth(0.22, 0.62, v.y));
                let g_cap = mix(14.0, 2.2, ae_glint_s);
                g_mul = mix(min(g_mul, g_cap), 1.0, ae_glint_s);
            }
            // (`--foam-lace`) a pixel flashes only for the facets it does not
            // resolve: near the eye the drawn normal carries the slopes, and
            // the count's square world cells showed as confetti
            if (wu.particles.w > 0.5) {
                let unres = clamp(max(wv_var_all - wv_var_res, 0.0) / max(wv_var_all, 1e-6), 0.0, 1.0);
                g_mul = min(g_mul, 1.0 + 10.0 * unres * unres);
            }
            spec = min(spec, WO_SPEC_CEILING) * g_mul;
// sf:end
        } else if (W_OPTICS) {
            // (water optics) resolved crests move the highlight. The GGX lobe already
            // integrates unresolved facets over the pixel footprint.
            spec = min(spec, WO_SPEC_CEILING);
        } else {
            // the share of the glint from facets finer than a pixel lands on a
            // few of them, each a sharp point (same mean): sparkles over dark water,
            // not a smooth sheen.
            let cell = floor(world.xz / max(footprint * 1.2, 0.012));
            let spark = select(0.0, 1.0 / 0.2, w_hash(cell, floor(t * 6.0)) < 0.2);
            // (sea r2: only where a glint is about a pixel; where a pixel holds
            // metres of sea its many glints average to a smooth sheen, not confetti)
            let sparkle = 0.9 * clamp(unresolved * 1.6, 0.0, 1.0) * (1.0 - wg_smooth(0.06, 0.35, footprint));
            // inside the glitter path (where the glint is bright) every
            // pixel is a few facets: about a third of them flash, clipped, and the
            // rest are dark water, at any range (outside the path, where the glint
            // is faint, the smooth sheen stays: no confetti off the path).
            // (by how bright the glint stands against the low sky, not by the raw lobe:
            // under a low sun the sun is so bright that a faint lobe was the whole strip)
            // (r11b: a wide soft envelope; toward its sides the sparkles thin out rather
            // than dim, so the path has no hard edge)
            var path_lum = lk_luma(key_g) * spec;
            if (vc_on) {
                path_lum = path_lum * glint_shadow;
            }
            let in_path = wg_smooth(0.05, 1.5, path_lum / max(lk_luma(look.horizon.xyz), 1e-6));
            // (world cells about three pixels wide, so the temporal resolve keeps them: one-pixel flashes averaged out)
            let gh = w_hash(floor(world.xz / max(footprint * 1.5, 0.02)), floor(t * 8.0) + 3.0);
            let fp = 0.01 + 0.156 * in_path;
            let flash = select(0.0, 1.0 / fp, gh < fp); // (fewer, brighter; r11b: thinning at the envelope's edge)
            // (not under the moon: they read as grey noise on the night water)
            spec = min(spec * mix(mix(1.0, spark, sparkle * (1.0 - skyu.night.z)), flash, wg_smooth(0.0, 0.15, in_path) * (1.0 - skyu.night.z)), WO_SPEC_CEILING);
        }
        // past the shadow cascades, a sun the frame shows hidden behind the
        // skyline (geometry at the sun's own screen point) is hidden from the far water too
        let sc = wu.view_proj * vec4<f32>(lg, 0.0);
        var sun_hidden = 0.0;
        if (sc.w > 1e-4) {
            let su = vec2<f32>(sc.x / sc.w * 0.5 + 0.5, 0.5 - sc.y / sc.w * 0.5);
            if (all(su > vec2<f32>(0.0)) && all(su < vec2<f32>(1.0)) && w_scene_depth(su) < 1e8) {
                sun_hidden = wg_smooth(look.cascade_split.z * 0.8, look.cascade_split.z, view_dist);
            }
        }
        // what stands between this water and the sun in the frame
        // (the skyline at the city's waterline): six steps up the sun's
        // direction (2 m to 400 m), a step hidden behind nearer geometry is in
        // the way (screen-space sun shadow past the cascades).
        if (spec > 0.05 && view_dist > look.cascade_split.y) {
            var occ = 0.0;
            var dd = 2.0;
            for (var k = 0; k < 6; k = k + 1) {
                let q = world + lg * dd;
                let sq = w_to_screen(q);
                if (sq.x > 0.0 && sq.x < 1.0 && sq.y > 0.0 && sq.y < 1.0) {
                    let sdp = w_scene_depth(sq.xy);
                    let qd = w_view_depth(q);
                    if (sdp < qd - 1.0 && sdp > view_dist * 0.7) {
                        occ = 1.0;
                    }
                }
                dd = dd * 2.8;
            }
            sun_hidden = max(sun_hidden, occ);
        }
        // HOOK: the key's envelope is zero at 0 degrees (eo-look rig.rs
        // `key_envelope`), so the glitter path ends at sunset while the clouds are still
        // lit; drive this (and the low-sun body light) from the sky slice's sun radiance
        // through the atmosphere when it lands as a sky uniform.
        let glint_foam_cut = select(
            sf_glint_cut(foam, sf_foam_share(foam, surf_cov, beach, p.x)),
            1.0 - wg_smooth(0.05, 0.45, foam),
            wv_feat(8192u)
        );
        glint = key_g * spec * glint_shadow * (1.0 - sun_hidden) * (1.0 - sf_inj.spec_cut) * glint_foam_cut; // no glint on the surf's foam (water_surf.wgsl); the sea's own foam is a diffuser too, and foam drawn over the strip takes no mirror glint
        if (wv_feat(16u)) {
            // (glint) no firefly: the pixel's glint under the display ceiling
            let gl = lk_luma(glint) * max(look.key.w, 1e-4);
            glint = glint * min(1.0, WS_GLINT_DISPLAY_MAX / max(gl, 1e-6));
        }
    }

    // --- the water column: refracted view ray, path to the bottom in the frame.
    var ocean = wg_ocean(world.x);
    if (wv_feat(16384u) && !W_PROFILES) {
        // (`FEAT_AERIAL_OCEAN`) Organic Golden Gate tidal-exchange plume: warp the Pacific-blue vs.
        // turbid-Bay-jade mixing front with large-scale ebb eddies along the strait axis (~360 m).
        let gg_eddy = (textureSampleLevel(w_detail, w_repeat, world.xz / 920.0 + vec2<f32>(0.41, 0.17), 0.0).x - 0.5) * 720.0
            + (textureSampleLevel(w_detail, w_repeat, world.xz / 340.0 + vec2<f32>(0.13, 0.67), 0.0).y - 0.5) * 280.0;
        ocean = wg_ocean(world.x + gg_eddy * (0.45 + 0.55 * tide.x));
    }
    if W_PROFILES { ocean = wo_ocean_clarity(world.x); }
    let cove = wo_cove(world.xz);
    var sig_a = mix(mix(WO_BAY_A, WO_COAST_A, ocean), WO_COVE_A, cove);
    var sig_s = mix(mix(WO_BAY_S, WO_COAST_S, ocean), WO_COVE_S, cove);
    if look.cove.z > 0.5 {
        sig_a = wo_marine_kd(ocean,cove);
        if look.cove.w > 0.5 { sig_a = wo_marine_ext(ocean,cove,sig_s) - sig_s; }
    }
    var bb = mix(mix(WO_BAY_BB, WO_COAST_BB, ocean), 0.045, cove);
    // a beach's surf zone carries churned sand: opaque grey-green to
    // tan, never clear blue (strongest inside the break, gone past 450 m).
    // (sea r3: not in a wave's rising face, which is clearer green-grey water drawn up from outside the break)
    var silt = beach * wg_smooth(450.0, 120.0, signed) * (1.0 - 0.75 * surf_face) * surf_silt(base.x, column); // x surf_silt (water_surf.wgsl)
    if (wv_feat(16384u)) {
        // (`FEAT_AERIAL_OCEAN`) Confine surf-zone sediment to the active breaking zone (~0..260 m)
        // with organic rip-current plume fingers rather than a broad 450 m uniform olive smear,
        // and soften outer-face silt cutout so shoaling shoulders blend smoothly.
        let sp1 = textureSampleLevel(w_detail, w_repeat, p / 210.0 + vec2<f32>(0.23, 0.61), 0.0).x;
        let sp2 = textureSampleLevel(w_detail, w_repeat, p / 82.0 + vec2<f32>(0.71, 0.19), 0.0).y;
        let plume_edge = mix(175.0, 310.0, clamp(sp1 * 0.65 + sp2 * 0.35, 0.0, 1.0));
        let active_silt = 0.48 + 0.52 * clamp(surf_bored + surf_cov * 1.15, 0.0, 1.0);
        let face_cut = 1.0 - mix(0.75, 0.32, ae_alt) * surf_face;
        silt = beach * wg_smooth(plume_edge, 48.0, signed) * face_cut * surf_silt(base.x, column) * active_silt;
    }
    sig_a = mix(sig_a, vec3<f32>(0.42, 0.34, 0.55), silt);
    sig_s = mix(sig_s, vec3<f32>(1.5, 1.5, 1.5), silt);
    bb = mix(bb, 0.03, silt);
    let tr = refract(-v, n, 1.0 / WO_IOR);
    let tv = normalize(vec3<f32>(tr.x, min(tr.y, -0.08), tr.z));
    let t_down = max(-tv.y, 0.04);
    let l0 = column / t_down;
    var uv_f = uv_here;
    if (with_copy) {
        let p_end = world + tv * min(l0, 80.0);
        let s_end = w_to_screen(p_end);
        if (s_end.x > 0.0 && s_end.x < 1.0 && s_end.y > 0.0 && s_end.y < 1.0 && w_scene_depth(s_end.xy) - view_dist > 0.05) {
            uv_f = s_end.xy;
        }
    }
    let hit_path = max(w_scene_depth(uv_f) - view_dist, 0.0) * ray_scale;
    let path = clamp(min(l0, hit_path), 0.0, 400.0);
    let p_bottom = world + tv * path;
    let bottom_depth = max(wu.grid.z - p_bottom.y, 0.0);
    // the sun the body scatters entered the surface above the scattering
    // depth, not at this pixel: the shadow averaged over where the refracted
    // sun reaches 1 m and 3 m down the view ray, so a shadow on turbid water
    // has a soft edge, never a ruled one.
    var vol_shadow = shadow;
    let ls_up = wo_refracted_sun_up(l);
    if (look.key_dir.w > 0.0 && ls_up.y > 0.05) {
        let up = vec3<f32>(0.0, 1.0, 0.0);
        let e1 = world + tv * (1.0 / t_down) + ls_up * (1.0 / ls_up.y);
        let e2 = world + tv * (3.0 / t_down) + ls_up * (3.0 / ls_up.y);
        vol_shadow = shadow * 0.34 + (w_shadow(vec3<f32>(e1.x, world.y, e1.z), up) + w_shadow(vec3<f32>(e2.x, world.y, e2.z), up)) * 0.33 * cloud_t;
        // (turbid water carries light sideways under a shadow: the body keeps 40 %
        // of its sunlit glow there, so a bridge's shadow darkens it, not turns it cobalt)
        vol_shadow = max(vol_shadow, 0.4 * cloud_t);
    }
    if (vc_on) {
        // Replace the 0.10 diffuse ground shadow floor with unclamped cloud transmittance so
        // deep cumulus shadows truly dim sunlit water-body scatter.
        vol_shadow = vol_shadow * (max(vc_tr, 0.03) / max(cloud_t, 1e-4));
    }
    let sun = look.key.xyz * vol_shadow;
    // One diffuse field for the column and bubbles. Specular light,
    // surface Fresnel, refraction and the direct sun stay independent.
    let downwelling = wi_read(world.xz, wu.cam.xz, w_clamp);
    var sky_irr = wi_fill(look.hemi_sky.xyz, downwelling, 1.) / WG_PI;
    if (vc_on && vc_sh > 0.001) {
        // Overhead cumulus deck blocks bright zenith/circumsolar skylight, shifting shadowed
        // Bay water from luminous sunlit teal to deep cool slate-navy.
        sky_irr = sky_irr * mix(vec3<f32>(1.0), vec3<f32>(0.52, 0.59, 0.72), vc_sh);
    }
    let daylight = max(select(0.0, cove, look.cove.y > 0.0), look.cove.z);
    var vol = wo_volume(path, tv, l, sun, sky_irr, sig_a, sig_s, bb, daylight, select(look.cove.y, lk_luma(wo_marine_kd(ocean,cove)), look.cove.z > 0.5));
    // the bay is turbid (visibility under a metre): the bottom through
    // it fades within about a metre of water, so Crissy's sand is not seen
    // through the strait.
    vol.tview = vol.tview * exp(-vec3<f32>(2.5 * (1.0 - cove)) * path * (1.0 - wg_ocean(world.x))); // (2.5 / m: a wall under 0.5 m of bay water is barely seen)
    // under an overcast the light the body sends up is a dull grey
    // (the weather's overcast weight desaturates it and takes a third off).
    let ovc = clamp(look.wx.x, 0.0, 1.0);
    if (wv_feat(16384u)) {
        // (`FEAT_AERIAL_OCEAN`) Preserve cold slate-teal stormy depth and wind-squall value separation
        // under rain/overcast instead of flattening the Bay to uniform grey.
        vol.inscatter = mix(vol.inscatter, vec3<f32>(lk_luma(vol.inscatter)) * vec3<f32>(0.88, 0.98, 1.06), 0.46 * ovc)
            * (1.0 - 0.30 * ovc) * (1.0 - 0.22 * rain * ae_sq);
    } else {
        vol.inscatter = mix(vol.inscatter, vec3<f32>(lk_luma(vol.inscatter)), 0.6 * ovc) * (1.0 - 0.35 * ovc);
    }
    // a low sun puts little light into the water (it glances off and
    // crosses the turbid bay on a long slant): the body dims toward a third by
    // 3 degrees (the aerial bay read as bronze mud at golden hour)
    vol.inscatter = vol.inscatter * mix(0.35, 1.0, wg_smooth(0.05, 0.45, l.y));
    var e_d_body = sun * max(l.y, 0.0) + sky_irr * WG_PI;
    if (wv_feat(2u)) {
        // (body) the light the water body sends up, as ocean optics measures
        // it: the deep body's remote-sensing reflectance (eo-water optics.rs
        // `deep_rrs`: Gordon et al. 1988 and Lee et al. 2002 on the bay's and the
        // coast's absorption and backscatter, the surf zone's silt) times the
        // downwelling irradiance the city's diffuse surfaces get (the sun
        // through its entry Fresnel and the body's soft shadow, the sky as the
        // city's ambient terms), filling in over the first metres of column
        // (2 (a + bb) per metre). Leaving the surface at this angle it is
        // carried by (1 - F) below, so it is divided by the normal transmission
        // its Rrs already holds.
        var rrs = mix(WO_BAY_RRS, WO_COAST_RRS, ocean);
        var fill_k = mix(WO_BAY_FILL, WO_COAST_FILL, ocean);
        rrs = mix(rrs, WO_SILT_RRS, silt);
        fill_k = mix(fill_k, WO_SILT_FILL, silt);
        if (wv_feat(32u)) {
            // (turbid) the bay with its sediment and the coast, over the whole
            // spectrum; the fill rate the diffuse attenuation (eo-water optics.rs
            // `deep_rrs_spectral`, `fill_rate_spectral`)
            let silt_rrs = select(WO_SILT2_RRS, WO_SILT2_RRS * vec3<f32>(0.76, 1.04, 1.18), wv_feat(16384u));
            rrs = mix(mix(WO_BAY2_RRS, WO_COAST2_RRS, ocean), silt_rrs, silt);
            fill_k = mix(mix(WO_BAY2_FILL, WO_COAST2_FILL, ocean), WO_SILT2_FILL, silt);
        }
        let t_in = (1.0 - wo_fresnel(max(l.y, 0.0), WO_IOR)) / (1.0 - WO_F0);
        let up = vec3<f32>(0.0, 1.0, 0.0);
        var e_sky = look.hemi_sky.xyz + look.ambient.xyz + w_sh(up) * look.ambient.w * look.env_class.w;
        // The field already tests each probe against the shore geometry.
        e_sky = wi_fill(e_sky * (1.0 - 0.45 * contact_occ), downwelling, 1.);
        let e_d = look.key.xyz * max(l.y, 0.0) * vol_shadow * t_in + e_sky;
        e_d_body = e_d;
        w_dbg_ed = vec3<f32>(lk_luma(look.key.xyz) * max(l.y, 0.0), lk_luma(e_sky), vol_shadow);
        // (the ground under open water is the carpet pressed to the seabed 2 m
        // down, not the bay's 10-100 m: past the waterline the column is taken as
        // at least the shore's slope gives, a sandy foreshore's 1:20 at a beach
        // (Bascom 1951: 1:10 to 1:50 with grain size) and 5 m plus 1:4 off a
        // seawall or a rocky shore; under it the drawn column)
        var deep = max(column, mix(5.0 + 0.25 * max(signed, 0.0), 0.05 * max(signed, 0.0), beach));
        if (shore_feat) {
            // (shore) within the last 20 m of the mapped shore the drawn column is the
            // water's own (the waterline, a wall's foot): the floor off a rocky shore
            // there, mixed in where the beach weight is fractional, drew the
            // waterline as an ink line; past it the open water's floor as before (the
            // carpet under the drawn ground, a pier's ridge in the survey raster)
            deep = max(column, mix(5.0 + 0.25 * max(signed, 0.0), 0.05 * max(signed, 0.0), beach) * wg_smooth(4.0, 20.0, signed));
            // off a wall, a pier or a rocky shore (the beach weight under about
            // a third, so no beach's waterline takes it) the water stands at least
            // WS_WALL_FLOOR_M deep from the line out, and inside the field's land
            // where the sea now draws over a pier's footprint: the raster's ridge
            // under it is not a bottom anyone sees
            let wall_w = wg_smooth(0.35, 0.1, beach);
            // and wherever the drawn bottom is the carpet pressed under open
            // water (a column of nearly WO_CARPET_DEPTH_M: past the beach's 1:55
            // foreshore, round a pier's footprint the field calls a shore) it is
            // the open bay's floor, not sand 2 m down; between 60 and 100 % of
            // that depth (the foreshore's last 40 m) it hands over
            let carpet_w = wg_smooth(0.6, 0.97, column / WO_CARPET_DEPTH_M);
            deep = max(deep, (WS_WALL_FLOOR_M + 0.25 * max(signed, 0.0)) * max(wall_w, carpet_w));
        }
        if (wg_gg2(16u)) {
            // (iteration 2, beach profiles: water-3) on a beach the ground is the
            // measured foreshore down to the seabed (eo-water beaches.rs), so the
            // column is the water's own: no 1:20 floor and no carpet hand-over
            // (its seam drew a line across the shallows); the nearshore water
            // carries the sand the swash stirs up, so the bottom fades within
            // about a metre (`WB_NEAR_KD`)
            let bk = wg_smooth(0.35, 0.6, beach);
            deep = mix(deep, column, bk);
// sf:LIQUID_PHYSICS_ALL-
            fill_k = fill_k + vec3<f32>(WB_NEAR_KD * bk);
// sf:end
// sf:LIQUID_PHYSICS_ALL+
            // Crystal-clear Beer-Lambert thin swash: keep < 40 cm water translucent over warm wet sand
            // so shoreline sheets read as clean sea water rather than muddy olive silt.
            let clear_shallow = wg_smooth(0.08, 0.55, column);
            fill_k = fill_k * mix(0.38, 1.0, clear_shallow) + vec3<f32>(WB_NEAR_KD * bk * clear_shallow * 0.65);
// sf:end
        }
        var fill = vec3<f32>(1.0) - exp(-2.0 * fill_k * deep);
        if W_PROFILES {
            var mass = wo_profile(ocean, fs, cove);
            // Additional local sediment from a breaking wave. Avoid re-solving
            // the measured cove's diffuse attenuation outside the surf.
            if silt > 0.0 { mass = wp_mix(mass, WP_SILT, silt); }
            rrs = mass.rrs;
            // Downwelling light travels vertically. The returning image loses
            // contrast over the longer refracted path, including out-scattering.
            let up = deep / t_down;
            fill = vec3f(1.0) - exp(-mass.kd * (deep + up));
            vol.tview = wp_bottom_transmission(mass, deep, up);
        }
        // (`--bay-colour`) the estuary's measured reflectance in place of the
        // model's green, the silt-stirred shallows a fifth brighter
        if (W_BAY_SPM && !W_PROFILES) {
            rrs = mix(rrs, W_BAY_SPM_RRS * (1.0 + 0.2 * silt), 1.0 - ocean);
        }
        vol.inscatter = rrs * e_d * fill / (1.0 - WO_F0);
        // the bottom through the same water, down and back up (what it does
        // not send back, the body above has); the clear constants' underwater
        // light stands down below
        if !W_PROFILES { vol.tview = vec3<f32>(1.0) - fill; }
    }
    if (wv_feat(8192u) && w_fm.z > 0.002 && sf_inj.on < 0.5) {
        // (`FEAT_FOAM_LACE`) Layer 1 — subsurface aerated bubble plume (Stage A / submerged cloud):
        // physically injected into the water body *before* dielectric Fresnel so sky reflections
        // stay intact over the plume while shallow red absorption produces luminous cyan/turquoise
        // scatter in the Pacific and natural seafoam-teal in the turbid Bay.
        let pac_plume_rrs = vec3<f32>(0.038, 0.148, 0.182);
        let bay_plume_rrs = vec3<f32>(0.032, 0.092, 0.092);
        let silt_plume_rrs = vec3<f32>(0.052, 0.146, 0.156);
        var p_rrs = mix(mix(bay_plume_rrs, pac_plume_rrs, ocean), silt_plume_rrs, silt * 0.65);
        if (W_BAY_SPM) {
            p_rrs = mix(W_BAY_SPM_PLUME, p_rrs, ocean);
        }
        p_rrs = mix(p_rrs, vec3<f32>(lk_luma(p_rrs)) * vec3<f32>(0.88, 1.00, 1.05), 0.68 * ovc);
        let p_cov = clamp(w_fm.z * (1.0 - 0.18 * ovc), 0.0, 0.88);
        let p_rad = p_rrs * e_d_body / (1.0 - WO_F0);
        vol.inscatter = mix(vol.inscatter, max(vol.inscatter, p_rad), p_cov);
        vol.tview = vol.tview * (1.0 - 0.85 * p_cov);
    }
    // Crest translucency: sun through thin wave tips.
    let vh = normalize(v.xz + vec2<f32>(1e-5, 0.0));
    let lh = normalize(l.xz + vec2<f32>(1e-5));
    let back = pow(clamp(dot(vh, -lh) * 0.6 + 0.4, 0.0, 1.0), 2.5);
    let crest = clamp((world.y - wu.grid.z) * 0.9 + 0.1, 0.0, 1.0) * (clamp((1.0 - n.y) * 4.0, 0.0, 1.0) + 0.25);
    // (sea r3: a breaker's thin face near its crest glows bottle-green against the light)
    // (the face's glow held under half the sky's brightness: a single crest pixel flared green)
    let sss = min(sun * vec3<f32>(0.22, 0.42, 0.36) * 0.06 * back * crest * WO_SSS * wg_smooth(0.0, 0.25, l.y) * (1.0 + 3.0 * surf_face) * (1.0 - clamp(look.wx.x, 0.0, 1.0)), vec3<f32>(lk_luma(look.horizon.xyz) * 0.5));

    // --- foam: a diffuse scatterer under the key, the hemisphere, the ambient
    // and the sky's irradiance (the JS lights it with the standard model).
    // The 0.75 ceiling, opaque where the foam is the surf's (tidewater draws it so).
    // thin foam lets the water show through; only thick foam is opaque.
    var foam_w = foam * mix(0.75, 1.0, beach * clamp(surf_cov / max(foam, 1e-3), 0.0, 1.0)) * mix(mix(0.4, 0.75, storm), 1.0, foam);
    let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
    var foam_rad = vec3<f32>(0.0);
    if (wv_feat(8192u)) {
        // (`FEAT_FOAM_LACE`) Layer 2 — crisp 3D sculpted floating surface foam:
        // thick heaped crests opaque (~0.96) blocking Fresnel; thin shallow swash & wispy lace
        // stay translucent so wet sand and glowing oceanic teal plumes breathe through the foam;
        // multiple-scattering foam crevices stay soft cool sky-blue (never dark-indigo/black holes).
        let shallow_op = mix(0.32, 0.96, wg_smooth(0.018, 0.24, column));
        let thick_op = wg_smooth(0.10, 0.66, w_fm.x);
        foam_w = clamp(foam * mix(0.26, shallow_op, max(thick_op, clamp(surf_cov * 0.68 * thick_op, 0.0, 1.0))), 0.0, shallow_op);
        foam_w *= film_opacity;
        if (foam_w > 0.001) {
            let deck = clamp(max(look.wx.x, storm), 0.0, 1.0);
            let fm_ao = mix(0.74, 1.0, wg_smooth(0.06, 0.78, w_fm.y)) * mix(0.88, 1.0, wg_smooth(0.04, 0.48, w_fm.x));
// sf:WAVE_OPTICS+
            let alb_rgb = vec3f(wf_albedo(w_fm.x));
// sf:WAVE_OPTICS-
            let alb_base = mix(0.80, 0.96, wg_smooth(0.06, 0.68, w_fm.x)) * mix(0.92, 1.05, w_fm.w) * (1.0 - 0.12 * storm);
            let alb_rgb = vec3<f32>(0.94, 0.98, 1.03) * alb_base;
// sf:end
            let nf = n_foam;
            let ndl_f = max(dot(nf, l), 0.0);
            let wrap_f = clamp((dot(nf, l) + 0.42) / 1.42, 0.0, 1.0);
            let sun_fac = mix(ndl_f, wrap_f, 0.48);
            let low_sun = wg_smooth(0.24, 0.03, l.y);
            // White bubbles scatter direct sun and overhead blue sky isotropically: keep sunlit seafoam
            // dazzling crisp neutral-white in afternoon sun (zero warm-pink/beige tint!).
            let sun_col = mix(look.key.xyz, vec3<f32>(lk_luma(look.key.xyz)) * vec3<f32>(0.95, 0.99, 1.04), 0.68 * (1.0 - low_sun));
            let cos_fwd = dot(-v, l);
            let fwd_hg = 0.72 / (4.0 * WG_PI * pow(max(1.26 - cos_fwd, 1e-3), 1.5));
            let fwd_glow = min(
                sun_col * shadow * wg_smooth(-0.02, 0.08, l.y) * fwd_hg * 0.14 * (1.0 - 0.55 * w_fm.x) * (1.0 - 0.85 * clamp(look.wx.x, 0.0, 1.0)),
                vec3<f32>(lk_luma(look.horizon.xyz) * 0.9)
            );
            let e_sun = sun_col * sun_fac * shadow * (1.0 - 0.85 * clamp(look.wx.x, 0.0, 1.0));
// sf:LIQUID_PHYSICS_ALL+
            // Subtle directional sun foam pillow shading (bounded >= 0.86 so sunlit foam never develops dark holes)
            var pillow_sh = 1.0;
            if (lq_near_w > 0.15 && w_fm.x > 0.25 && dist < 85.0) {
                let l_horiz = normalize(l.xz + vec2<f32>(1e-4, 0.0));
                let f_sun = w_lq_phase(p + l_horiz * 0.45).b;
                let slope_sh = clamp((f_sun - lq_ph.b) * 0.65, -0.08, 0.14);
                pillow_sh = clamp(1.0 - slope_sh * lq_near_w, 0.86, 1.08);
            }
            let e_sun_lit = e_sun * pillow_sh;
// sf:end
// sf:LIQUID_PHYSICS_ALL-
            let e_sun_lit = e_sun;
// sf:end
            let sky_fill = look.hemi_sky.xyz * (0.78 + 0.22 * clamp(nf.y, 0.0, 1.0)) + look.ambient.xyz * 0.86 + w_sh(nf) * look.ambient.w * look.env_class.x * 0.78;
            var sky_cool = mix(vec3<f32>(lk_luma(sky_fill)) * vec3<f32>(0.86, 0.95, 1.08), sky_fill, 0.52);
            sky_cool = mix(sky_cool, vec3<f32>(lk_luma(sky_cool)) * vec3<f32>(0.95, 0.99, 1.04), 0.72 * deck);
            let crevice_tint = mix(vec3<f32>(0.86, 0.93, 1.04), vec3<f32>(1.0), fm_ao);
            var e_amb = wi_foam(sky_cool, downwelling, 1., nf) * fm_ao * crevice_tint;
            if (vc_on && vc_sh > 0.001) {
                e_amb = e_amb * mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.75, 0.86), vc_sh);
            }
            let ovc_lift = select(mix(1.0, 1.38 * (1.0 - 0.16 * storm), deck), 1.0, W_SURF_OPTICS);
            var flit = alb_rgb * (e_sun_lit + e_amb * ovc_lift) / WG_PI + fwd_glow;
            let fl_luma = lk_luma(flit);
            flit = mix(flit, vec3<f32>(fl_luma) * vec3<f32>(1.03, 1.00, 0.94), 0.28 * low_sun * (1.0 - deck));
            foam_rad = flit;
        }
    } else {
        // (thin, old foam is greyer than a fresh, thick crest)
        let foam_tone = mix(vec3<f32>(0.80, 0.86, 0.87), vec3<f32>(0.96, 0.98, 0.97), foam) * (relief * 0.2 + 0.9) * mix(0.72, 1.0, foam * foam);
        // foam is a diffuser: its sky-lit part never brighter than the
        // sky it sees (the sky in this pixel's mirror, a stand-in for the low
        // sky), whatever the ambient terms add up to; the sun's part only where
        // the sun reaches it. Albedo 0.85 fresh, about 0.6 old.
        // (the cap on its brightness only, keeping the ambient's own hue)
        let amb_raw = (hemi + look.ambient.xyz + w_sh(n) * look.ambient.w * look.env_class.w) / WG_PI;
        // (against the brighter of the mirror's sky and the horizon: at a low sun the mirror can be dark and the foam went black)
        // (a white diffuser under the whole sky sits near the sky's own brightness, a little under it)
        // (under an overcast the zenith is brighter than the horizon, so foam lit by the whole dome sits a little over the horizon sky)
        var foam_amb = amb_raw * (mix(0.92, 1.2, clamp(look.wx.x, 0.0, 1.0)) * max(lk_luma(dome), lk_luma(look.horizon.xyz)) / max(lk_luma(amb_raw), 1e-6));
        if (vc_on && vc_sh > 0.001) {
            foam_amb = foam_amb * mix(vec3<f32>(1.0), vec3<f32>(0.70, 0.75, 0.84), vc_sh);
        }
        foam_amb = wi_foam(foam_amb, downwelling, 1. / WG_PI, n);
        var foam_own = foam_tone * 0.88 * (look.key.xyz * ndl * shadow * (1.0 - 0.85 * clamp(look.wx.x, 0.0, 1.0)) / WG_PI + foam_amb);
        if (wv_feat(128u)) {
            // (foam lit) foam is a diffuser lit as the city's surfaces are: the
            // key through the shadows and the sky's irradiance (hemisphere, ambient,
            // the environment's SH) on its lumpy top, over pi, at measured foam
            // reflectance: about 0.55 in the visible for fresh dense whitecap foam
            // (Whitlock, Bartlett and Gurganus 1982, Geophys. Res. Lett. 9(6), 719),
            // 0.4 as it thins (Frouin, Schwindling and Deschamps 1996, J. Geophys.
            // Res. 101(C6), 14361). Never brighter than what lights it, so at
            // golden hour it takes the low sun's warmth and in shade the sky's.
            let alb = mix(0.4, 0.58, wg_smooth(0.3, 0.9, foam)) * (relief * 0.2 + 0.9);
            let nf = normalize(vec3<f32>(n.x * 0.5, 1.0, n.z * 0.5));
            let e_sun = look.key.xyz * max(dot(nf, l), 0.0) * shadow * (1.0 - 0.85 * clamp(look.wx.x, 0.0, 1.0));
            let e_amb = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, nf.y * 0.5 + 0.5) + look.ambient.xyz + w_sh(nf) * look.ambient.w * look.env_class.x;
            foam_own = alb * (e_sun + wi_foam(e_amb, downwelling, 1., nf)) / WG_PI;
        }
        foam_rad = sf_foam_light(foam_own, foam, sf_foam_share(foam, surf_cov, beach, p.x), n, shadow, relief, v, downwelling); // the surf's foam lit by the light it receives (water_surf.wgsl)
    }

    // (`--foam-lace`) near the eye the foam's cover is its lace
    if (wu.particles.w > 0.5 && foam_w > 0.004) {
        let near_f = 1.0 - wg_smooth(12.0, 24.0, view_dist);
        if (near_f > 0.0) {
            let cells = w_foam_cells(p, t, clamp(foam_w * 1.3, 0.0, 1.0));
            foam_w = mix(foam_w, 0.85 * cells.x, near_f);
            foam_rad = foam_rad * mix(1.0, 0.78 + 0.34 * cells.y, near_f);
        }
    }

    // --- the fog (three's range fog on view depth).
    let fog = lk_smooth(look.fog.x, look.fog.y, sky_fog_depth(view_dist, world.y - look.cam_pos.y)); // the city's aerial path density

    // The cuts above once more, after the shading: a no-op for the frame (those
    // fragments are discarded already), but it keeps the pipeline's last
    // discard here. Apple's GPU compiler aborts on fs_copy and fs_blend
    // (XPC_ERROR_CONNECTION_INTERRUPTED, an LLVM error in its code emission;
    // measured on an M-series GPU) when their last discard comes before nearly
    // all of this function, as it did once the swash edge's cut became a
    // see-through return; with the last discard here they compile.
    if (cut_land || cut_surf || cut_wall) {
        discard;
    }
    var s: Shade;
    if (W_DEBUG > 0.5 && W_DEBUG < 2.5) {
        // EO_WATER_DEBUG=1: r foam, g column (0..2 m), b signed shore distance (0..20 m); =2: r beach, g surf foam, b collar.
        var dbg = vec3<f32>(foam, clamp(column / 2.0, 0.0, 1.0), clamp(signed / 20.0, 0.0, 1.0));
        if (W_DEBUG > 1.5) {
            dbg = vec3<f32>(beach, surf_cov, collar);
        }
        s.own = dbg;
        s.through = vec3<f32>(0.0);
        s.uv = uv_here;
        s.refl_k = 0.0;
        s.sky = vec3<f32>(0.0);
        s.mirror_w = 0.0;
        s.mirror_uv = uv_here;
        s.smear = 0.0;
        s.dash = 0.0;
        s.side = 0.0;
        return s;
    }
    if (W_DEBUG > 16.5 && W_DEBUG < 17.5) {
        // (iteration 3) EO_WATER_DEBUG=17: r the obstacle foam, g its band weight, b the wave height there (0..1 m; 0 where not evaluated)
        s.own = vec3<f32>(w_dbg_obs.x, w_dbg_obs.y, max(w_dbg_obs.z, 0.0)) * 0.25 / max(look.key.w, 1e-6);
        s.through = vec3<f32>(0.0);
        s.uv = uv_here;
        s.refl_k = 0.0;
        s.sky = vec3<f32>(0.0);
        s.mirror_w = 0.0;
        s.mirror_uv = uv_here;
        s.smear = 0.0;
        s.dash = 0.0;
        s.side = 0.0;
        return s;
    }
    if (W_DEBUG > 15.5 && W_DEBUG < 16.5) {
        // (iteration 3) EO_WATER_DEBUG=16: r the surf's whitewater, g its bore, b its amplitude scale / 2
        s.own = vec3<f32>(w_dbg_surf.x, w_dbg_surf.y, w_dbg_surf.z * 0.5) * 0.25 / max(look.key.w, 1e-6);
        s.through = vec3<f32>(0.0);
        s.uv = uv_here;
        s.refl_k = 0.0;
        s.sky = vec3<f32>(0.0);
        s.mirror_w = 0.0;
        s.mirror_uv = uv_here;
        s.smear = 0.0;
        s.dash = 0.0;
        s.side = 0.0;
        return s;
    }
    if (W_DEBUG > 14.5 && W_DEBUG < 15.5) {
        // (iteration 3) EO_WATER_DEBUG=15: the bathymetry here: r depth (0..10 m), g K_r (0..1), b nearness to surveyed land (1 at it, 0 from 20 m)
        s.own = vec3<f32>(clamp(wb.depth / 10.0, 0.0, 1.0), clamp(wb.kr, 0.0, 1.0), 1.0 - clamp(wb.land / 20.0, 0.0, 1.0)) * wb.on * 0.25 / max(look.key.w, 1e-6);
        s.through = vec3<f32>(0.0);
        s.uv = uv_here;
        s.refl_k = 0.0;
        s.sky = vec3<f32>(0.0);
        s.mirror_w = 0.0;
        s.mirror_uv = uv_here;
        s.smear = 0.0;
        s.dash = 0.0;
        s.side = 0.0;
        return s;
    }
    if (W_DEBUG > 13.5 && W_DEBUG < 14.5) {
        // EO_WATER_DEBUG=14: r the projected reflection's facet-weighted cover, g the flat mirror's source found
        s.own = vec3<f32>(w_dbg_ppr.x, min(w_dbg_ppr.y, 1.0), 0.0) * 0.25 / max(look.key.w, 1e-6);
        s.through = vec3<f32>(0.0);
        s.uv = uv_here;
        s.refl_k = 0.0;
        s.sky = vec3<f32>(0.0);
        return s;
    }
    if (W_DEBUG > 12.5 && W_DEBUG < 13.5) {
        // EO_WATER_DEBUG=13: thresholds: r the slope along the view over 0.03, g across it over 0.03, b the unresolved spread over 0.08
        let fh = normalize(wu.fwd.xz + vec2<f32>(1e-5, 0.0));
        let sl = vec2<f32>(-n.x, -n.z) / max(n.y, 1e-3);
        let al = dot(sl, fh);
        let ac = dot(sl, vec2<f32>(-fh.y, fh.x));
        s.own = vec3<f32>(select(0.0, 1.0, abs(al) > 0.03), select(0.0, 1.0, abs(ac) > 0.03), select(0.0, 1.0, sigma_unres > 0.08)) * 0.25 / max(look.key.w, 1e-6);
        s.through = vec3<f32>(0.0);
        s.uv = uv_here;
        s.refl_k = 0.0;
        s.sky = vec3<f32>(0.0);
        s.mirror_w = 0.0;
        s.mirror_uv = uv_here;
        s.smear = 0.0;
        s.dash = 0.0;
        s.side = 0.0;
        return s;
    }
    if (W_DEBUG > 11.5 && W_DEBUG < 12.5) {
        // EO_WATER_DEBUG=12: the shading normal's slopes (r x, g z, 0.5 flat, 0.1 per 0.02 of slope) and the unresolved spread (b)
        s.own = vec3<f32>(clamp(0.5 - n.x * 5.0, 0.0, 1.0), clamp(0.5 - n.z * 5.0, 0.0, 1.0), clamp(sigma_unres * 5.0, 0.0, 1.0)) * 0.25 / max(look.key.w, 1e-6);
        s.through = vec3<f32>(0.0);
        s.uv = uv_here;
        s.refl_k = 0.0;
        s.sky = vec3<f32>(0.0);
        s.mirror_w = 0.0;
        s.mirror_uv = uv_here;
        s.smear = 0.0;
        s.dash = 0.0;
        s.side = 0.0;
        return s;
    }
    if (water_opt != 0u) {
        let r0 = op_load(water_opt + 2u).z;
        let tint = op_load(water_opt + 3u).xyz;
        if (r0 >= 0.) { fres = mix(r0, 1., pow(1. - dot_nv, 5.)); }
        if (tint.x >= 0.) { dome *= tint; }
        if (!op_reflects(water_opt, v.y >= 0.)) { fres = 0.; }
    }
    let water = 1.0 - foam_w;
    let k_t = (1.0 - fres) * water;
    var rain_splash_rad = vec3<f32>(0.0);
    if (rain_spark > 0.001) {
        let sky_s = max(dome, look.horizon.xyz) * 0.95 + look.key.xyz * ndl * shadow * 0.75 + vec3<f32>(1.0, 0.78, 0.52) * skyu.night.x * select(0.32, 0.0, TRUE_SOURCES);
        rain_splash_rad = sky_s * min(rain_spark, 1.1) * water;
    }
    s.own = ((vol.inscatter + sss) * k_t + foam_rad * foam_w + glint + rain_splash_rad + w_lamp_light(world, n, m2, max(0.003 + 0.00512 * wv_u10(p.x), m2)) * water) * (1.0 - fog) + look.fog_color.xyz * fog;
    s.body = (vol.inscatter + sss) * k_t;
    s.gl = glint;
    s.terms = vec3<f32>(fres, fres * water * (1.0 - fog), fog);
    // sand under a thin sheet is wet sand (darker: water fills its pores).
    s.through = vol.tview * select(wo_underwater(bottom_depth, l), vec3<f32>(1.0), wv_feat(2u)) * k_t * (1.0 - fog) * (1.0 - 0.4 * film);
    var bed_focus = 1.0;
    if (W_OPTICS && wu.flags.w > 0.5 && lk_luma(s.through) > 0.015 && l.y > 0.0) {
        let direct = shadow * (1.0 - ovc) * wg_smooth(0.0, 0.2, l.y);
        bed_focus = w_caustic(p_bottom, bottom_depth, ls_up);
        s.through *= mix(1.0, bed_focus, 0.6 * direct);
    }
    // The profile path already accounts for downwelling loss above.
    if (daylight > 0.0 && !(W_PROFILES && wv_feat(2u))) {
        let entering_sun = sun * (1.0 - wo_fresnel(l.y, WO_IOR)) * smoothstep(0.0, 0.08, l.y);
        let ambient = w_sh(vec3<f32>(0.0, 1.0, 0.0)) * look.ambient.w * look.env_class.w + look.hemi_sky.xyz + look.ambient.xyz;
        let share = lk_luma(entering_sun) / max(lk_luma(entering_sun + ambient), 1e-5);
        let focus = mix(1.0, bed_focus, w_focus_coherence(p_bottom.x, bottom_depth, ls_up.y, cove));
        let light = wo_daylight_bed(bottom_depth, sig_a + sig_s, ls_up.y, share, focus, select(look.cove.y, lk_luma(wo_marine_kd(ocean,cove)), look.cove.z > 0.5));
        s.through = mix(s.through, vol.tview * light * k_t * (1.0 - fog) * (1.0 - 0.4 * film), daylight);
    }
    s.uv = uv_f;
    s.refl_k = fres * water * (1.0 - fog);
    // wind patches and slicks read from afar: a slick (its capillaries
    // damped) mirrors more of the sky, a gust patch less and is darker.
    if (!brdf) {
        s.refl_k = s.refl_k * (1.0 + 0.3 * det.z - 0.12 * det.y); // (brdf: the slick's and the gust's slopes set the mean Fresnel instead)
    }
    // rain-pocked water scatters the grey sky back from every angle: about
    // twice the mirror's share near the eye (the near water read twice too dark in rain)
    if (wv_feat(16384u)) {
        // (`FEAT_AERIAL_OCEAN`) In rainy/stormy aerial views, calm slicks mirror bright silver-grey
        // overcast sky while wind-whipped squalls drop reflectance to expose dark stormy pewter-teal
        // troughs, creating natural stormy wave-field contrast instead of uniform flat grey mist.
        let rain_gust_k = mix(1.42, 0.52, wg_smooth(0.16, 0.84, ae_sq)) * (1.0 + 0.32 * det.z);
        let rain_boost = mix(1.0 + 0.9 * rain, mix(1.0, rain_gust_k, rain), ae_alt);
        s.refl_k = min(s.refl_k * rain_boost, 0.85);
    } else {
        s.refl_k = min(s.refl_k * (1.0 + 0.9 * rain), 0.85);
    }
    // the salt haze over the distant sea: the water fades toward the
    // sky at its own horizon over the kilometres (no hard cut at the sea's
    // edge); kept out where the look's own fog already lies.
    // (thinner with height, as the look's aerial path density: from the air the haze is over the far water only)
    // (the skirt past the grid's radius is horizon colour only: its stretched quads alias)
    let skirt = wg_smooth(wu.fwd.w * 0.98, wu.fwd.w * 1.25, length(world.xz - wu.cam.xz));
    // With the atmosphere tables on, the far sea fades only through the sky volume's aerial
    // perspective (to the sea's own distance) into the same sky drawn above it: the salt haze
    // would fade it a second time toward the raw tables' horizon, drawing a pale seam along the
    // sea horizon. The skirt past the grid stays (its stretched quads alias).
    let salt = select(1.0 - exp(-dist * sky_path_density(world.y - wu.cam.y) / 9000.0), 0.0, skyu.atmo2.x > 0.5);
    let hz_far = max(salt, skirt) * (1.0 - fog);
    if (hz_far > 0.002) {
        var hsky = w_atmo_dome(normalize(vec3<f32>(-v.x, 0.01, -v.z)));
        if (vc_on && vc_sh > 0.001) {
            hsky = hsky * mix(vec3<f32>(1.0), vec3<f32>(0.58, 0.64, 0.75), vc_sh * 0.85);
        }
        s.own = mix(s.own, hsky, hz_far);
        s.through = s.through * (1.0 - hz_far);
        s.refl_k = s.refl_k * (1.0 - hz_far);
    }
    s.own = s.own * (1.0 - 0.08 * det.y);
    // (no rim fade into the sky: the skirt carries the sea to
    // the horizon and the salt haze fades it; the fade drew a bright band in
    // front of the far shore from the air)
    // spray and salt haze over a surf zone: thick over a breaking
    // crest and its fresh whitewater, a thin veil over the sea seen past the
    // break (the eye looks through the surf's spray), more in a storm; lit by
    // the sky as foam is (no brighter than the sky in its mirror).
    if (beach > 0.01) {
        let lift = wg_smooth(0.0, 1.6, world.y - wu.grid.z);
        let over = sf_spray_amount(surf_ww, surf_bored * lift, signed, p, wu.cam.w, v.y); // in puffs, none over the last bores, halved at grazing views (water_surf.wgsl)
        let veil = (0.16 + 0.3 * storm) * wg_smooth(60.0, 260.0, signed) * wg_smooth(1200.0 + 2000.0 * storm, 600.0, signed) * surf_veil(signed); // x surf_veil
        let hz = clamp((over + veil) * beach * (1.0 + 1.5 * storm), 0.0, 0.75) * (1.0 - fog);
        let haze_col = sf_spray_colour(min((hemi + look.ambient.xyz) / WG_PI * 0.85, dome * 0.95) + look.key.xyz * shadow * 0.012, over * beach, veil * beach, shadow, v, p.x); // the spray over the crests lit as the foam is (water_surf.wgsl)
        s.own = mix(s.own, haze_col, hz);
        s.through = s.through * (1.0 - hz);
        s.refl_k = s.refl_k * (1.0 - hz);
    }
    if (shore_feat && beach > 0.01) {
// sf:LIQUID_PHYSICS_ALL-
        // (shore) the waterline on a beach: over the last 25 cm of column the
        // water's own light, its mirror and its veil fade into the sand under
        // it (a soft wet edge, no ink line where the thin sheet's ragged edge is
        // cut), the swash's foam front kept.
        let e = mix(1.0, wg_smooth(0.0, 0.25, column), beach);
        let sw_k = swash_foam * (1.0 - e) * (1.0 - fog);
        s.own = s.own * e + foam_rad * sw_k;
        s.refl_k = s.refl_k * e;
        s.through = mix(vec3<f32>(1.0), s.through, e) * (1.0 - sw_k);
// sf:end
// sf:LIQUID_PHYSICS_ALL+
        // (`--liquid-physics`) Thin beach swash stays optically translucent over wet sand
        // while retaining physical dielectric Fresnel reflections all the way down to a
        // 2-25 mm meniscus so the water mirror hands off seamlessly into glossy wet sand.
        // Outside the camera-local SWE window (`--aerial-ocean`), feather coarse-grid water edges
        // gently into the beach DEM over 26 cm so aerial coastlines never show polygonal water rims.
        let body_span = select(0.085, mix(0.28, 0.085, lq_near_w), wv_feat(16384u));
// sf:LIQUID_PHYSICS_ALL&WAVE_OPTICS+
        // Dry solver cells follow the bed, 3 cm below it. Where that grid
        // crosses the coarser terrain triangles, a positive depth difference
        // alone can draw a mirror on dry sand. Require film in the swash zone.
        let live = lq_near_w * wg_smooth(-46.0, -34.0, signed) * wg_smooth(6.0, 0.0, signed);
        let sheet = mix(1.0, wg_smooth(0.04, 0.78, lq_ph.g), live);
        let refl_span = select(0.055, mix(0.14, 0.055, lq_near_w), wv_feat(16384u));
        let e_body = mix(1.0, wg_smooth(0.002, body_span, column) * sheet, beach);
        let e_refl = mix(1.0, wg_smooth(0.002, refl_span, column) * sheet, beach);
        let sw_k = min(swash_foam, foam_w) * wg_smooth(0.004, 0.028, column) * sheet * (1.0 - e_body) * (1.0 - fog);
        // A thin sheet reflects before it obscures the sand. Deduct this
        // additional Fresnel share from transmission to conserve energy.
        let clear_share = max(0.0, 1.0 - e_body - sw_k - s.refl_k * (e_refl - e_body));
        s.own = s.own * e_body + foam_rad * sw_k;
        s.refl_k = s.refl_k * e_refl;
        s.through = s.through * e_body + vec3<f32>(clear_share);
        s.uv = mix(uv_here, s.uv, e_body);
// sf:LIQUID_PHYSICS_ALL&!WAVE_OPTICS+
        let refl_span = select(0.022, mix(0.14, 0.022, lq_near_w), wv_feat(16384u));
        let e_body = mix(1.0, wg_smooth(0.002, body_span, column), beach);
        let e_refl = mix(1.0, wg_smooth(0.002, refl_span, column), beach);
        let sw_edge_fade = wg_smooth(0.008, 0.055, column) * mix(0.32, 1.0, wg_smooth(0.28, 0.74, lace));
        let sw_k = min(swash_foam, foam_w) * sw_edge_fade * (1.0 - e_body) * (1.0 - fog);
        s.own = s.own * e_body + foam_rad * sw_k;
        s.refl_k = s.refl_k * e_refl;
        s.through = mix(vec3<f32>(1.0), s.through, e_body) * (1.0 - sw_k);
// sf:end
    }
    s.sky = sky;
    s.ppr_in = ppr_in;
    s.r = r;
    s.mirror_w = 0.0;
    s.mirror_uv = uv_here;
    s.smear = min(sigma_unres * WS_SMEAR_GAIN, WS_SMEAR_MAX);
// sf:AAA_BUILDINGS-
    s.dash = wg_smooth(-0.02, 0.04, dot(n.xz, normalize(v.xz + vec2<f32>(1e-5, 0.0))));
// sf:end
// sf:AAA_BUILDINGS+
    let dash_dot = dot(n.xz, normalize(v.xz + vec2<f32>(1e-5, 0.0)));
    let dash_raw = wg_smooth(-0.02, 0.04, dash_dot);
    // Integrate eye-facing wave facet probability smoothly as the grazing pixel footprint
    // spans multiple wave crests so night reflection columns never moiré-clip to 0/1 bands.
    let graz_avg = wg_smooth(0.9, 4.5, w_fp_along);
    let dash_soft = wg_smooth(-0.08, 0.08, dash_dot);
    s.dash = mix(dash_raw, mix(0.30, 0.84, dash_soft), graz_avg * 0.78);
// sf:end
    s.side = dot(n.xz, normalize(vec2<f32>(-v.z, v.x) + vec2<f32>(1e-5, 0.0)));
    s.sun_near = wg_smooth(0.9, 0.995, dot(rup, normalize(look.sun.xyz))) * wg_smooth(-0.03, 0.02, look.sun.y) * (1.0 - wg_smooth(0.3, 0.6, skyu.night.z));
    if (vc_on && vc_sh > 0.001) {
        s.sun_near = s.sun_near * (1.0 - smoothstep(0.08, 0.58, vc_sh));
    }
    if (with_copy && r.y < WS_MARCH_MAX_SIN && fres > WS_MARCH_MIN_F && sf_inj.rough < 0.5 && !wv_feat(256u)) { // no mirror march in the strip's churned water (ppr: the projected reflection instead, fs_copy)
        var m = vec3<f32>(0.0);
        if (brdf) {
            m = w_march2(world, r);
        } else {
            m = w_march(world, r);
        }
        let far = w_far_tap(world, r);
        if (m.z >= far.z) {
            s.mirror_uv = m.xy;
        } else {
            s.mirror_uv = far.xy;
        }
        s.mirror_w = max(m.z, far.z);
    }
    return s;
}

// where this frame's point at `uv` stood in the previous frame.
fn w_prev_uv(uv: vec2<f32>) -> vec2<f32> {
    let px = vec2<i32>(clamp(uv, vec2<f32>(0.0), vec2<f32>(0.99999)) * vec2<f32>(w_active_dims()));
    let d = textureLoad(w_depth, px, 0);
    if (W_REPROJECT) {
        return w_history_uv(uv, d);
    }
    let w = wu.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(d, 1e-7), 1.0);
    let c = skyu.prev_vp * vec4<f32>(w.xyz / w.w, 1.0);
    return vec2<f32>(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
}

@fragment
fn fs_copy(i: VsOut) -> @location(0) vec4<f32> {
    w_atmo_g = i.atmo_g;
    wv_far_slope = i.wv_far;
    let fpx = max(length(dpdx(i.world.xz)), length(dpdy(i.world.xz)));
    let s = w_shade(i.world, i.base, i.clip, true);
    var bottom = vec3<f32>(0.0);
    if (any(s.through != vec3<f32>(0.0))) {
        bottom = textureSampleLevel(w_scene, w_clamp, w_scene_uv(s.uv), 0.0).rgb;
    }
    var refl = s.sky;
    if (wv_feat(256u) && s.refl_k > 0.002 && sf_inj.rough < 0.5 && s.ppr_in < 0.5 && (!SF_LIQUID_PHYSICS || s.r.y < 0.38)) {
        // (ppr) the frame's own geometry in the mirror
        let pr = w_ppr_reflect(i.world, s.r, i.clip.xy, s.smear);
        if (W_DEBUG > 10.5) {
            // EO_WATER_DEBUG=11: the projected reflection's coverage (r) over its image (g, b)
            return vec4<f32>(pr.w, lk_luma(pr.rgb) * 0.3, 0.0, 1.0);
        }
        if (pr.w > 0.0) {
            let scene = min(max(pr.rgb, vec3<f32>(0.0)), max(s.sky * WS_SCENE_CEIL, vec3<f32>(WS_SCENE_CEIL_FLOOR)));
            refl = mix(s.sky, scene, pr.w);
        }
// sf:LIQUID_PHYSICS_ALL+
        if (pr.w < 0.2 && s.r.y < 0.24 && s.r.y > -0.02) {
            let far = w_far_tap(i.world, vec3<f32>(s.r.x, max(s.r.y, 0.003), s.r.z));
            if (far.z > 0.01) {
                let ftap = textureSampleLevel(w_scene, w_clamp, w_scene_uv(far.xy), 0.0).rgb;
                let fscene = min(max(ftap, vec3<f32>(0.0)), max(s.sky * WS_SCENE_CEIL, vec3<f32>(WS_SCENE_CEIL_FLOOR)));
                refl = mix(refl, fscene, far.z * (1.0 - pr.w));
            }
        }
// sf:end
    }
// sf:LIQUID_PHYSICS_ALL+
    else if (wv_feat(256u) && s.refl_k > 0.002 && sf_inj.rough < 0.5 && s.ppr_in > 1.5 && s.r.y < 0.24 && s.r.y > -0.02) {
        // Lean 1-tap far-horizon fallback (restoring distant Marin Headlands reflections when flat PPR misses)
        // without re-running the expensive 5-call `w_ppr_reflect` loop on open-Bay water.
        let far = w_far_tap(i.world, vec3<f32>(s.r.x, max(s.r.y, 0.003), s.r.z));
        if (far.z > 0.01) {
            let ftap = textureSampleLevel(w_scene, w_clamp, w_scene_uv(far.xy), 0.0).rgb;
            let fscene = min(max(ftap, vec3<f32>(0.0)), max(s.sky * WS_SCENE_CEIL, vec3<f32>(WS_SCENE_CEIL_FLOOR)));
            refl = mix(refl, fscene, far.z);
        }
    }
// sf:end
    if (s.mirror_w > 0.0) {
        // A short vertical smear up the frame (the chop the eye cannot resolve).
        let u = s.mirror_uv;
        let sm = s.smear;
        var tap = textureSampleLevel(w_scene, w_clamp, w_scene_uv(u), 0.0).rgb * 0.4
            + textureSampleLevel(w_scene, w_clamp, w_scene_uv(u - vec2<f32>(0.0, sm * 0.5)), 0.0).rgb * 0.25
            + textureSampleLevel(w_scene, w_clamp, w_scene_uv(u - vec2<f32>(0.0, sm)), 0.0).rgb * 0.2
            + textureSampleLevel(w_scene, w_clamp, w_scene_uv(u - vec2<f32>(0.0, sm * 1.5)), 0.0).rgb * 0.1
            + textureSampleLevel(w_scene, w_clamp, w_scene_uv(u - vec2<f32>(0.0, sm * 2.0)), 0.0).rgb * 0.05;
        // what the mirror shows, as the frame finally drew it: the
        // same point in the sky slice's resolved previous frame, so the fog and
        // haze that hide a tower hide its reflection too.
        if (skyu.flags.x != 0u && skyu.taa.y > 0.5) {
            let pu = w_prev_uv(u);
            if (all(pu > vec2<f32>(0.0)) && all(pu < vec2<f32>(1.0))) {
                tap = w_mirror_history(pu) * 0.4
                    + w_mirror_history(pu - vec2<f32>(0.0, sm * 0.5)) * 0.25
                    + w_mirror_history(pu - vec2<f32>(0.0, sm)) * 0.2
                    + w_mirror_history(pu - vec2<f32>(0.0, sm * 1.5)) * 0.1
                    + w_mirror_history(pu - vec2<f32>(0.0, sm * 2.0)) * 0.05;
            }
        }
        let scene = min(max(tap, vec3<f32>(0.0)), max(s.sky * WS_SCENE_CEIL, vec3<f32>(WS_SCENE_CEIL_FLOOR)));
        let live = wg_smooth(0.0, WS_SCENE_FLOOR, lk_luma(scene));
        let w = s.mirror_w * live * WS_SCENE_TAKE;
        refl = mix(s.sky, scene, w);
    }
    // the sun's glare in the mirror (the drawn sky round the sun, far
    // brighter than the horizon) is seen, like the glint, on a few facets per
    // pixel: flashes over dark water, not a smooth strip.
    // (r11b: gated by the direction to the sun alone, its soft envelope: a brightness
    // threshold cut a hard-edged block where the mirror read the drawn sky's glare)
    let glare = select(s.sun_near, 0.0, wv_feat(16u)); // (glint: the sun's own glints are counted; the glare round it mirrors smooth)
    if (glare > 0.0 && !W_OPTICS) { // (water optics: the resolved crests carry the glare)
        // (fewer, smaller, brighter: one cell in six, 1.5 px, at six times; between
        // them the water keeps the plain low sky, not the sun's glare)
        let gh = w_hash(floor(i.world.xz / max(fpx * 1.5, 0.02)), floor(wu.cam.w * 8.0) + 3.0);
        // (fewer, brighter flashes far off, where a pixel holds more sea: same mean)
        let prob = 0.166 * mix(1.0, 0.4, wg_smooth(300.0, 3000.0, length(i.world - wu.cam.xyz)));
        let base = refl * min(1.0, 0.5 * lk_luma(look.horizon.xyz) / max(lk_luma(refl), 1e-6));
        refl = mix(refl, base + max(refl - base, vec3<f32>(0.0)) * select(0.0, 1.0 / prob, gh < prob), glare);
    }
    // at night a bright light stands in the bay as a long broken
    // column reaching toward the eye. For a pixel of water the flat mirror
    // shows the frame as far above the horizon as the pixel is below it; a
    // facet tilted toward the eye shows what lies between that point and the
    // horizon. Sixteen taps down that span in the last resolved frame (the
    // lamps' heads are drawn after the water), what is brighter than 0.8 at
    // the exposure, weighted by how likely the chop tilts a facet that far
    // (Gaussian, 0.13 rad), on the facets that face the eye.
    // (with every far lamp's column drawn from its place, nothing of a lamp is
    // read off the screen here: no taps, no pattern, no screen edge)
    if (!W_LAMP_COLUMNS && skyu.night.z > 0.05 && s.dash > 0.0 && skyu.taa.y > 0.5) {
        let dims_f = vec2<f32>(w_active_dims());
        let px = i.clip.xy / dims_f;
        let hc = wu.view_proj * vec4<f32>(normalize(vec3<f32>(wu.fwd.x, 0.0, wu.fwd.z) + vec3<f32>(1e-5, 0.0, 0.0)), 0.0);
        let yh = 0.5 - hc.y / max(hc.w, 1e-4) * 0.5;
        let ym = max(2.0 * yh - px.y, 0.0);
        let v_fs = normalize(wu.cam.xyz - i.world);
        let ae_night_w = select(0.0, wg_smooth(12.0, 55.0, wu.cam.y - wu.grid.z) * wg_smooth(0.01, 0.04, px.y - yh), wv_feat(16384u));
        // (`--far-shore-lights`) a facet tilted the other way shows what stands
        // above the flat mirror's point (a bridge's light strings), so the taps
        // start that much higher
        let y_top = select(select(ym, max(ym - 0.07, 0.0), W_FAR_LAMP_WATER), max(min(ym, yh), px.y - 0.46), ae_night_w > 0.005);
        let y_bot = mix(yh, max(yh, px.y - 0.010), ae_night_w);
        let alpha_v = atan2(max(v_fs.y, 0.01), max(length(v_fs.xz), 0.05));
        var col = vec3<f32>(0.0);
        var twr = vec3<f32>(0.0);
        let ex = look.key.w;
        // (only what stands out of the sky: a lamp is far brighter than the low
        // sky round it; at dusk the bright sky itself drew a phantom column)
        let hor_l = select(
            lk_luma(look.horizon.xyz),
            max(lk_luma(look.horizon.xyz), lk_luma(w_atmo_dome(normalize(vec3<f32>(-v_fs.x, 0.025, -v_fs.z))))),
            at_spectral_sky_on(skyu.atmo_g.w),
        );
        // (the far lamps' rule takes all that stands out of the sky, lit tower
        // faces too: the mirrored sky itself is counted by the sky's term)
        let thr = select(max(0.8, 3.0 * hor_l * ex), max(0.05, 1.5 * hor_l * ex), W_FAR_LAMP_WATER);
        // (each facet tilted sideways shifts the column across: wavy, not a ruled bar)
// sf:AAA_BUILDINGS-
        let xw_base = px.x + s.side * 0.05;
// sf:end
// sf:AAA_BUILDINGS+
        let side_k = mix(0.042, 0.016, wg_smooth(1.0, 6.0, w_fp_along));
        let xw_base = px.x + s.side * mix(side_k, 0.014, ae_night_w);
        // Stratified IGN+frame jitter eliminates 16 discrete vertical dot-comb images of
        // point tower beacons while TAA integrates them into smooth shimmering columns.
        let col_jit = sky_ign(i.clip.xy + vec2<f32>(f32(skyu.flags.y & 63u) * 5.588238, f32(skyu.flags.y & 63u) * 3.171573));
// sf:end
        let twr_thr = mix(1.1, 2.35, ae_night_w) * hor_l * ex;
        for (var k = 0; k < 16; k = k + 1) {
// sf:AAA_BUILDINGS-
            let fk = (f32(k) + 0.5) / 16.0;
// sf:end
// sf:AAA_BUILDINGS+
            let fk = (f32(k) + col_jit) / 16.0;
// sf:end
            // Quadratic spacing when aerial packs dense taps right above the water pixel (capturing
            // thin Bay Bridge decks & LED light strands cleanly) while tapering upward to tall towers.
            var fk_u = mix(fk, 1.0 - (1.0 - fk) * (1.0 - fk), ae_night_w);
            // (`--far-shore-lights`) the taps stand the same from frame to frame:
            // shifted by the pixel's column alone. A shift per pixel and frame
            // wove a dot pattern and shimmered; by column each lamp's streak
            // is a steady vertical one.
            var fk_s = fk;
            if (W_FAR_LAMP_WATER) {
                let col_h = (u32(i.clip.x) * 2654435761u) >> 8u;
                fk_s = (f32(k) + f32(col_h) / 16777216.0) / 16.0;
                fk_u = mix(fk_s, 1.0 - (1.0 - fk_s) * (1.0 - fk_s), ae_night_w);
            }
            var yy = mix(y_top, y_bot, fk_u);
            // (`--far-shore-lights`) half the taps in the band just over the
            // horizon where the far shores' lamps stand, so every shore light
            // with water before it is found; spread over the whole span, a
            // 3 pixel row of lamps was missed by most
            var lamp_span = abs(y_bot - y_top);
            var lamp_taps = 16.0;
            if (W_FAR_LAMP_WATER && ae_night_w <= 0.005) {
                let band = max(yh - 0.025, 0.0);
                // (from the frame's top: a bridge's light strings stand far over
                // the flat mirror's point of the water near the eye)
                let high = min(0.0, band);
                if (k < 8) {
                    yy = mix(band, yh, fk_s * 2.0);
                    lamp_span = yh - band;
                } else {
                    yy = mix(high, band, fk_s * 2.0 - 1.0);
                    lamp_span = band - high;
                }
                lamp_taps = 8.0;
            }
            let dy_s = max(px.y - yy, 0.0);
            let xw = xw_base + select(0.0, s.side * dy_s * 0.075, ae_night_w > 0.005);
            var wk = 0.0;
            let uv_tap = clamp(vec2<f32>(xw, yy), vec2<f32>(0.001), vec2<f32>(0.999));
            var c = vec3<f32>(0.0);
            var lum = 0.0;
            if (W_FAR_LAMP_WATER) {
                // One rule for all far water with the far shore lit: each tap is
                // weighted by the share of facets tilted to show it (a Gaussian
                // that sums to one over the tilt), so a lamp is diluted by its
                // streak and can never wash the bay. Water is never a source (a
                // bright reflection re-reflected ran down the whole column).
                let tap_px = vec2<i32>(clamp(uv_tap * dims_f, vec2<f32>(0.0), dims_f - vec2<f32>(1.0)));
                if (textureLoad(w_depth, tap_px, 0) <= 0.0) {
                    continue;
                }
                let rel = w_px_world(tap_px) - i.world;
                if (rel.y + i.world.y <= wu.grid.z + 0.65 || dot(rel.xz, -v_fs.xz) < -25.0) {
                    continue;
                }
                let tau = 0.5 * (alpha_v - atan2(max(rel.y, 0.0), max(length(rel.xz), 5.0)));
                let p11 = length(vec3<f32>(wu.view_proj[0].y, wu.view_proj[1].y, wu.view_proj[2].y));
                let dtau = lamp_span / max(p11, 0.1) / lamp_taps * mix(1.0, 2.0 * (1.0 - fk), ae_night_w);
                // The facets' tilt along the view as Cox and Munk (1954, J. Opt.
                // Soc. Am. 44, 838) measured it: mean square slope 0.003 +
                // 0.00512 U, 0.029 at 5 m/s, 0.12 rad one sigma an axis. (0.025
                // left a lamp no streak: from 144 m up the water halfway to it
                // needs 0.11 rad.) No gain: a lamp's light times the share of
                // facets that show it, and Fresnel outside.
                wk = min(exp(-tau * tau / (2.0 * W_STREAK_SIGMA * W_STREAK_SIGMA)) / (W_STREAK_SIGMA * 2.5066) * dtau, 1.0);
                let pu = w_prev_uv(uv_tap);
                if (wk < 0.002 || (W_REPROJECT && !w_uv_valid(pu))) {
                    continue;
                }
                c = w_mirror_history(clamp(pu, vec2<f32>(0.001), vec2<f32>(0.999)));
                lum = lk_luma(c) * ex;
            } else if (ae_night_w > 0.005 && yy > yh) {
                // (`FEAT_AERIAL_OCEAN`) At aerial altitudes bridges, lamps and downtown skylines
                // project below the geometric horizon `yh`. Sample solid above-water emitters and
                // blazing cable/deck lights while rejecting water-surface pixels to avoid self-feedback,
                // weighted by physical 3D facet-tilt Gaussian, smooth distance taper, and tilted Fresnel.
                let tap_px = vec2<i32>(clamp(uv_tap * dims_f, vec2<f32>(0.0), dims_f - vec2<f32>(1.0)));
                let d_tap = textureLoad(w_depth, tap_px, 0);
                let p_tap = w_px_world(tap_px);
                let pu = w_prev_uv(uv_tap);
                if (W_REPROJECT && !w_uv_valid(pu)) {
                    continue;
                }
                c = w_mirror_history(clamp(pu, vec2<f32>(0.001), vec2<f32>(0.999)));
                lum = lk_luma(c) * ex;
                let above_sea = d_tap <= 1e-7 || p_tap.y > wu.grid.z + 0.65;
                if (!above_sea && lum < thr * 1.15) {
                    continue;
                }
                // Jacobian for quadratic sampling + smooth exponential distance decay (zero hard box cutoff)
                let jac = 2.0 * max(1.0 - fk, 0.14);
                let dist_decay = exp(-dy_s * 3.8) * wg_smooth(0.46, 0.24, dy_s);
                if (d_tap > 1e-7 && p_tap.y > wu.grid.z + 0.65) {
                    let rel_tap = p_tap - i.world;
                    if (dot(rel_tap.xz, -v_fs.xz) < -25.0) {
                        continue;
                    }
                    let dh_tap = max(length(rel_tap.xz), 5.0);
                    let beta_t = atan2(max(rel_tap.y, 0.0), dh_tap);
                    let half_tilt = 0.5 * (alpha_v - beta_t);
                    let f_tilt = wo_fresnel(max(sin(0.5 * (alpha_v + beta_t)), 0.06), WO_IOR);
                    let f_boost = clamp(f_tilt / max(s.refl_k, 0.04), 1.0, 6.2);
                    wk = exp(-half_tilt * half_tilt / (2.0 * 0.036)) * mix(1.0, f_boost, ae_night_w) * jac * dist_decay * 2.25;
                } else {
                    // Blazing post-water point lamps / Bay Lights LED strands standing above dark water
                    let tilt_s = abs(dy_s - 0.12) * 0.65;
                    wk = exp(-tilt_s * tilt_s / (2.0 * 0.042)) * mix(1.0, 5.8, ae_night_w) * jac * exp(-dy_s * 3.2) * 2.6;
                }
                if (wk < 0.015) {
                    continue;
                }
            } else {
                let tilt = (yy - ym) * 0.45;
                wk = exp(-tilt * tilt / (2.0 * 0.0169));
                if (wk < 0.02) {
                    continue;
                }
                let pu = w_prev_uv(uv_tap);
                if (W_REPROJECT && !w_uv_valid(pu)) {
                    continue;
                }
                c = w_mirror_history(clamp(pu, vec2<f32>(0.001), vec2<f32>(0.999)));
                lum = lk_luma(c) * ex;
            }
// sf:AAA_BUILDINGS-
            col = col + c * (max(lum - thr, 0.0) / max(lum, 1e-4)) * wk;
// sf:end
// sf:AAA_BUILDINGS+
            var c_col = c * (max(lum - thr, 0.0) / max(lum, 1e-4));
            // (no cap on a lamp under the far lamps' rule: it would cut its light)
            let tap_cap = select(mix(2.2, 4.2, ae_night_w), 64.0, W_FAR_LAMP_WATER) / max(ex, 0.15);
            c_col = c_col * min(1.0, tap_cap / max(lk_luma(c_col), 1e-5));
            col = col + c_col * wk;
// sf:end
            // (lit windows too, dimmer: towers stand in the bay as faint broken columns)
            twr = twr + c * (max(lum - twr_thr, 0.0) / max(lum, 1e-4)) * wk;
        }
// sf:AAA_BUILDINGS-
        // (broken across the column by the chop: a slow along-view wobble)
        // (no per-cell hash: it stamped the columns into a barcode)
        let brk = 0.55 + 0.45 * sin(i.world.z * 0.7 + i.world.x * 0.23 + mx_noise(vec3<f32>(i.world.xz * 0.15, wu.cam.w * 0.3)) * 4.0);
// sf:end
// sf:AAA_BUILDINGS+
        // Band-limited multi-scale anisotropic wind-chop reflection shimmer with off-axis
        // swell domain warp and 3 incommensurate chop angles using lean 2D value noise (`w_rip2`)
        // to stay well under Metal LLVM IR limits with zero periodic grid or moiré folding.
        let e1 = vec2<f32>(0.96, 0.28);
        let e2 = vec2<f32>(0.84, -0.54);
        let e3 = vec2<f32>(-0.37, 0.93);
        let r3 = vec2<f32>(0.891, 0.454);
        let r3b = vec2<f32>(-0.545, 0.839);
        let k1 = 1.0 - wg_smooth(1.2, 4.2, w_fp_along);
        let k2 = 1.0 - wg_smooth(0.35, 1.4, w_fp_along);
        let k3m = 1.0 - wg_smooth(0.8, 2.8, w_fp_along);
        let k3 = 1.0 - wg_smooth(6.0, 22.0, w_fp_along);
        let p3 = vec2<f32>(dot(i.world.xz, r3), dot(i.world.xz, vec2<f32>(-r3.y, r3.x)));
        let p3b = vec2<f32>(dot(i.world.xz, r3b), dot(i.world.xz, vec2<f32>(-r3b.y, r3b.x)));
        let n3 = w_rip2(p3 * 0.048 + vec2<f32>(wu.cam.w * 0.14, 3.1));
        let n3b = w_rip2(p3b * 0.039 + vec2<f32>(11.7 - wu.cam.w * 0.11, -5.3));
        let pw = i.world.xz + vec2<f32>(n3, n3b) * 5.8;
        let n1 = w_rip2(vec2<f32>(dot(pw, e1) * 0.22 + wu.cam.w * 0.32, dot(pw, vec2<f32>(-e1.y, e1.x)) * 0.072));
        let n2 = w_rip2(vec2<f32>(dot(pw, e2) * 0.64 - wu.cam.w * 0.52, dot(pw, vec2<f32>(-e2.y, e2.x)) * 0.20 + 7.3));
        let n4 = w_rip2(vec2<f32>(dot(pw, e3) * 0.37 + wu.cam.w * 0.39, dot(pw, vec2<f32>(-e3.y, e3.x)) * 0.115 + 13.7));
        var brk = clamp(0.76 + 0.11 * (n3 + 0.7 * n3b) * k3 + 0.14 * n1 * k1 + 0.13 * n2 * k2 + 0.12 * n4 * k3m, 0.32, 1.15);
        if (ae_night_w > 0.005) {
            // (`FEAT_AERIAL_OCEAN`) Break aerial night reflection columns into high-contrast
            // horizontally striated bay-chop glints (bright eye-facing crests separated by dark
            // troughs, never solid vertical curtain stripes).
            let vf_al = normalize(v_fs.xz + vec2<f32>(1e-5, 0.0));
            let vf_ac = vec2<f32>(-vf_al.y, vf_al.x);
            let pal = dot(pw, vf_al);
            let pac = dot(pw, vf_ac);
            let c_a = w_rip2(vec2<f32>(pal * 0.16 + wu.cam.w * 0.28, pac * 0.032 + 1.9));
            let c_b = w_rip2(vec2<f32>(pal * 0.34 - wu.cam.w * 0.36, pac * 0.068 + 9.4));
            let c_c = w_rip2(vec2<f32>(pal * 0.075 + wu.cam.w * 0.14, pac * 0.018 + 5.2));
            let rib = clamp(0.52 + 0.38 * c_a + 0.26 * c_b * (1.0 - wg_smooth(2.5, 9.0, w_fp_along)) + 0.22 * c_c, 0.0, 1.0);
            let brk_ae = mix(0.08, 1.85, pow(rib, 1.42)) * mix(0.60, 1.30, wg_smooth(0.18, 0.78, s.dash));
            brk = mix(brk, brk_ae, ae_night_w);
        }
// sf:end
        // (the normalised sum is the whole reflection: no gains, windows once)
        let col_w = select(mix(0.4, 0.75, ae_night_w), 1.0, W_FAR_LAMP_WATER);
        let twr_w = select(mix(0.6, 0.30, ae_night_w), 0.0, W_FAR_LAMP_WATER);
        // (a lamp's mirror does not dim with the hour: in full from early dusk)
        let hour_w = select(skyu.night.z, min(1.0, 4.0 * skyu.night.z), W_FAR_LAMP_WATER);
        refl = refl + (col * col_w + twr * twr_w) * (s.dash * hour_w * brk);
    }
    // EO_WATER_DEBUG=3: the water's own light only; 4: the reflection only; 5: the bottom only; 6 the body's light; 7 the glint;
    // 8 (Fresnel, the reflection's weight before haze, the fog) as colour; 9 the reflected radiance unweighted.
    if (W_DEBUG > 2.5 && W_DEBUG < 11.5) {
        let parts = array<vec3<f32>, 8>(s.own, refl * s.refl_k, bottom * s.through, s.body, s.gl, s.terms, refl, w_dbg_ed * 0.01);
        return vec4<f32>(parts[min(max(u32(W_DEBUG + 0.5), 3u) - 3u, 7u)], 1.0); // (W_DEBUG is a constant: no u32 underflow to evaluate)
    }
    refl = w_mirror_grade(refl);
    var out = s.own + refl * s.refl_k + bottom * s.through;
    if (wv_feat(16u)) {
        // (glint) never a NaN or an infinity into the frame (min / max keep the finite operand)
        out = min(max(out, vec3<f32>(0.0)), vec3<f32>(6.0e4));
    }
    return vec4<f32>(out, 1.0);
}

@fragment
fn fs_blend(i: VsOut) -> @location(0) vec4<f32> {
    w_atmo_g = i.atmo_g;
    wv_far_slope = i.wv_far;
    let s = w_shade(i.world, i.base, i.clip, false);
    // Premultiplied: own + reflection, the frame behind through one scalar.
    let through = clamp(dot(s.through, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    var out = s.own + w_mirror_grade(s.sky) * s.refl_k;
    if (wv_feat(16u)) {
        out = min(max(out, vec3<f32>(0.0)), vec3<f32>(6.0e4));
    }
    return vec4<f32>(out, 1.0 - through);
}
