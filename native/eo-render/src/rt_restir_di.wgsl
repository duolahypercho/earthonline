// NVIDIA ReSTIR DI (Bitterli et al. 2020 / RTXDI) Spatiotemporal Reservoir
// Resampling for Direct Illumination (`--restir-di` / `--realtime-pt`,
// rt_restir_di.rs).
//
// Evaluates ray-traced, physically shadowed direct lighting from ALL active
// scene lights (up to 1,024 `rt_local_lights` — streetlamps, shop windows,
// neon signs, moving vehicle headlights/taillights, station practicals — plus
// up to 64 `rt_int_lights` interior fixtures) in ~2 hardware ray-query
// visibility rays per half-resolution texel, eliminating raster wall light
// leaking and producing soft area-light penumbrae.
//
// Composed via `rt_scene::module_source(...)` (group 0 = `RtScene`):
//  * `di_build_cdf`:      single-workgroup power-weighted CDF over all lights
//  * `di_initial`:        12-candidate RIS + 1 hardware visibility ray
//  * `di_temporal`:       motion-reprojected temporal reservoir combine (with
//                         16-bit light-position tag validation so index shifts
//                         never cross-talk)
//  * `di_spatial_shade`:  4-neighbor unbiased pairwise-MIS spatial reuse +
//                         1 final area-jittered visibility ray + BRDF shade
//  * `di_atrous`:         2-pass edge-aware plane-distance + normal filter

const RT_PASS_GI: bool = false;

struct RtRestirDi {
    // xyz: camera eye (m), w: frame index
    cam: vec4<f32>,
    // xyz: camera forward, w: ray reach (m)
    fwd: vec4<f32>,
    // previous frame view-projection (world -> clip)
    prev_vp: mat4x4<f32>,
    // xyz: prev eye, w: 1.0 if temporal history valid
    prev_cam: vec4<f32>,
    // xyz: prev forward, w: 1.0 if stationary
    prev_fwd: vec4<f32>,
    // x: origin normal offset (m), y: origin per m depth, z: max temporal M, w: spatial radius (px)
    params: vec4<f32>,
    // x: fade start (m), y: fade end (m), z: firefly luma clamp, w: reference mode (1/0)
    limits: vec4<f32>,
    // xy: half-res active size, zw: full-res active size
    size: vec4<u32>,
    // xy: prev half-res active size, z: compact_ab flag (1u = B scaled by 3.0 in Rgba8Unorm), w: spare
    prev_size: vec4<u32>,
};

// Compact 16-byte reservoir (8.3 MiB at 960x540 half-res).
struct DiReservoir {
    // low 16 bits: light index (0xFFFF = empty), high 16 bits: spatial pos hash tag
    light_tag: u32,
    // unbiased contribution weight W (or running w_sum prior to finalize)
    w: f32,
    // effective candidate count M
    m: f32,
    // target PDF p_hat(y) at owning pixel
    target_pdf: f32,
};

struct DiLightMeta {
    count: u32,
    frame_count: u32,
    total_weight: f32,
    is_active: u32,
};

// Frame inputs (`@group(1)`): uniform, depth, G-buffer N, B, C, D, pre-composite agent velocity.
@group(1) @binding(0) var<uniform> di: RtRestirDi;
@group(1) @binding(1) var di_depth: texture_depth_2d;
@group(1) @binding(2) var di_gb_n: texture_2d<f32>;
@group(1) @binding(3) var di_gb_b: texture_2d<f32>;
@group(1) @binding(4) var di_gb_c: texture_2d<f32>;
@group(1) @binding(5) var di_gb_d: texture_2d<f32>;
@group(1) @binding(6) var di_vel: texture_2d<f32>;

// Stage bindings (`@group(2)`).
@group(2) @binding(0) var<storage, read_write> di_cdf_rw: array<f32>;
@group(2) @binding(1) var<storage, read_write> di_pdf_rw: array<f32>;
@group(2) @binding(2) var<storage, read_write> di_meta_rw: DiLightMeta;

@group(2) @binding(3) var<storage, read> di_cdf_ro: array<f32>;
@group(2) @binding(4) var<storage, read> di_pdf_ro: array<f32>;
@group(2) @binding(5) var<storage, read> di_meta_ro: DiLightMeta;

@group(2) @binding(6) var<storage, read_write> di_res_out: array<DiReservoir>;
@group(2) @binding(7) var<storage, read> di_res_in_a: array<DiReservoir>;
@group(2) @binding(8) var<storage, read> di_res_in_b: array<DiReservoir>;

@group(2) @binding(9) var di_g_out: texture_storage_2d<rgba32float, write>;
@group(2) @binding(10) var di_g_cur: texture_2d<f32>;
@group(2) @binding(11) var di_g_prev: texture_2d<f32>;

@group(2) @binding(12) var di_tex_in: texture_2d<f32>;
@group(2) @binding(13) var di_tex_out: texture_storage_2d<rgba16float, write>;
@group(2) @binding(14) var di_z_out: texture_storage_2d<r32float, write>;
@group(2) @binding(15) var<uniform> di_step: vec4<u32>;
@group(2) @binding(16) var di_hist_in: texture_2d<f32>;
@group(2) @binding(17) var di_mom_in: texture_2d<f32>;
@group(2) @binding(18) var di_mom_out: texture_storage_2d<rgba16float, write>;

const DI_NONE: f32 = -1.0;
const DI_EMPTY_IDX: u32 = 0xFFFFu;
const DI_MAX_LIGHTS: u32 = 1088u; // 1024 frame lights + 64 interior practicals
const DI_INITIAL_CANDIDATES: u32 = 12u;
const DI_SPATIAL_NEIGHBORS: u32 = 4u;

fn di_empty_reservoir() -> DiReservoir {
    return DiReservoir(DI_EMPTY_IDX, 0.0, 0.0, 0.0);
}

fn di_light_index(r: DiReservoir) -> u32 {
    return r.light_tag & 0xFFFFu;
}

fn di_light_pos_hash16(pos: vec3<f32>) -> u32 {
    let q = vec3<i32>(round(pos * 4.0));
    var h = bitcast<u32>(q.x) * 0x9e3779b1u ^ bitcast<u32>(q.y) * 0x85ebca77u ^ bitcast<u32>(q.z) * 0xc2b2ae3du;
    h = (h ^ (h >> 16u)) * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    return (h & 0xFFFFu) | 1u;
}

fn di_pack_tag(idx: u32, pos: vec3<f32>) -> u32 {
    return (idx & 0xFFFFu) | (di_light_pos_hash16(pos) << 16u);
}

fn di_fetch_unified_light(idx: u32, frame_count: u32) -> RtLocalLight {
    if (idx < frame_count) {
        return rt_fetch_local_light(idx);
    }
    var li: RtLocalLight;
    li.pos = vec3<f32>(0.0);
    li.intensity = 0.0;
    li.color = vec3<f32>(0.0);
    li.range = 0.0;
    li.dir = vec3<f32>(0.0, -1.0, 0.0);
    li.cos_outer = -1.0;
    li.cos_inner = 1.0;
    li.kind = 4u;
    li.size = 0.4;
    li.pad = 0.0;
// sf:INTERIOR_PBR+
    let j = idx - frame_count;
    let n_int = min(u32(rt_int.light_scale.w + 0.5), 64u);
    if (j < n_int && rt_int.y_active.z > 0.5) {
        let il = rt_int_lights[j];
        let k_int = rt_int.light_scale.x * max(rt_int.light_scale.y, 0.55);
        li.pos = il.pos_range.xyz;
        li.range = il.pos_range.w;
        li.color = il.color_intensity.rgb;
        li.intensity = il.color_intensity.w * k_int;
        li.dir = vec3<f32>(0.0, -1.0, 0.0);
        li.cos_outer = -0.5;
        li.cos_inner = 0.2;
        li.kind = 4u;
        li.size = 0.5;
    }
// sf:end
    return li;
}

fn di_pos(px: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(di.size.zw);
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(di_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    return vec4<f32>(w.xyz / w.w, d);
}

fn di_ray_rel(hp: vec2<i32>, vd: f32) -> vec3<f32> {
    let dims = vec2<f32>(di.size.zw);
    let uv = (vec2<f32>(hp * 2) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    let w = look.inv_view_proj * ndc;
    let dir = w.xyz / w.w;
    return dir * (vd / max(dot(dir, di.fwd.xyz), 1e-6));
}

fn di_gb_b_decode(gb_rgb: vec3<f32>) -> vec3<f32> {
    return gb_rgb * select(1.0, 1.0 / 3.0, di.prev_size.z != 0u);
}

// Recover base reflectance F0 from `GSlot::D.rgb` (`F(n, v) * spec_occ * rg_keep_s`) via
// Schlick inversion, eliminating the need for a dedicated `GSlot::L` MRT attachment.
fn di_recover_f0(gd_rgb: vec3<f32>, n: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let nv = clamp(dot(n, v), 0.05, 1.0);
    let p = pow(1.0 - nv, 5.0);
    return clamp((gd_rgb - vec3<f32>(p)) / max(1.0 - p, 0.20), vec3<f32>(0.04), vec3<f32>(1.0));
}

// 9-tap dilated dynamic agent motion detector (`di_vel` populated by `sky.encode_pre_velocity`).
// Returns reactive strength in [0, 1] when a moving vehicle or pedestrian (screen velocity
// differing from static camera motion by > 0.25 px) overlaps or borders `px` (including wake).
fn di_dyn_reactive(px: vec2<i32>, cam_mv: vec2<f32>) -> f32 {
    let vel_dims = textureDimensions(di_vel, 0);
    if (vel_dims.x <= 1u || vel_dims.y <= 1u) {
        return 0.0;
    }
    let vmax = vec2<i32>(vel_dims) - 1;
    let dims_f = vec2<f32>(di.size.zw);
    let offs = array<vec2<i32>, 9>(
        vec2<i32>(0, 0),
        vec2<i32>(-6, 0), vec2<i32>(6, 0), vec2<i32>(0, -6), vec2<i32>(0, 6),
        vec2<i32>(-16, 0), vec2<i32>(16, 0), vec2<i32>(0, -16), vec2<i32>(0, 16),
    );
    var react = 0.0;
    for (var k = 0; k < 9; k++) {
        let vp = clamp(px + offs[k], vec2<i32>(0), vmax);
        let mv = textureLoad(di_vel, vp, 0).xy;
        if (abs(mv.x) < 100.0 && abs(mv.y) < 100.0) {
            let dyn_px = length((mv - cam_mv) * dims_f);
            if (dyn_px > 0.25) {
                let w = select(0.65, 1.0, k < 5);
                react = max(react, w * smoothstep(0.25, 1.5, dyn_px));
            }
        }
    }
    return react;
}

fn di_ggx_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 1e-4);
    if (nl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(v, h), 0.0);
    let r = clamp(rough, 0.06, 1.0);
    let a = r * r;
    let a2 = a * a;
    let d_den = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / max(LK_PI * d_den * d_den, 1e-6);
    let vis_v = nl * sqrt(nv * nv * (1.0 - a2) + a2);
    let vis_l = nv * sqrt(nl * nl * (1.0 - a2) + a2);
    let vis = 0.5 / max(vis_v + vis_l, 1e-5);
    let f = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
    return f * (d * vis);
}

struct DiEval {
    rad: vec3<f32>,
    target_pdf: f32,
    dir: vec3<f32>,
    dist: f32,
    radius: f32,
    pad: f32,
    head: vec3<f32>,
    valid: bool,
};

// Physical luminaire head position matching `rt_scene.wgsl::rt_lamp_head`:
// lifted spot luminaires (`kind == 3u && size > 0`) use `li.pos` as a virtual cone apex
// `li.size` m above the actual lens; aiming shadow rays at `head` avoids hitting the housing/roof.
fn di_lamp_head(li: RtLocalLight) -> vec3<f32> {
    return select(li.pos, li.pos - vec3<f32>(0.0, li.size, 0.0), li.kind == 3u && li.size > 0.0);
}

// Non-physical virtual entries handled elsewhere (pavement bounce kind 5, signal streak kind 6,
// garage deck trapezoid kind 10) are excluded from ReSTIR DI point/area light resampling.
fn di_skip_kind(kind: u32) -> bool {
    return kind == 5u || kind == 6u || kind == 10u;
}

// Evaluate unshadowed direct local-light contribution matching `sky_light.wgsl`
// photometry (streetlamps, headlights, shops, neon signs, interior diffusers).
// `gb_b_rgb` already holds `diffuse / PI * diffuse_share * s.ao * rg_keep`.
fn di_eval_light(
    li: RtLocalLight,
    world: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    gb_b_rgb: vec3<f32>,
    f0: vec3<f32>,
    rough: f32,
) -> DiEval {
    var out = DiEval(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0.0, 0.0, 0.35, li.pos, false);
    if (li.intensity <= 0.0 || li.range <= 0.05 || di_skip_kind(li.kind)) {
        return out;
    }
    let dv = li.pos - world;
    let d2_raw = dot(dv, dv);
    let r_max = max(li.range, 1e-4);
    if (d2_raw >= r_max * r_max) {
        return out;
    }
    let is_neon = li.kind == RT_NEON_LIGHT_KIND;
    let is_shop = li.kind == 4u && li.cos_outer >= 0.0;
    let is_int_diff = (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0;
    if (!is_neon && dot(n, dv) <= 0.0) {
        return out;
    }
    let d2 = max(d2_raw, 0.04);
    let dist = sqrt(max(d2_raw, 1e-8));
    let l = dv / dist;
    let r2 = d2 / (r_max * r_max);
    let w = clamp(1.0 - r2 * r2, 0.0, 1.0);
    let w2 = w * w;
    if (w2 <= 1e-5) {
        return out;
    }

    let ca = dot(-l, li.dir);
    var shape = smoothstep(li.cos_outer, li.cos_inner, ca);
    if (li.kind == 0u) {
        shape = (1.0 + 1.5 * max(1.0 - ca * ca, 0.0)) * shape;
    } else if (li.kind == 1u) {
        // Tighter lateral low-beam cutoff matching `--look cinematic` so passing vehicles
        // don't over-blast adjacent sidewalks off-axis.
        let c_out = max(li.cos_outer, 0.72);
        let c_in = max(li.cos_inner, c_out + 0.14);
        shape = rt_headlight_shape(l, li.dir, c_out, c_in, dist);
    } else if (li.kind == 2u) {
        shape = smoothstep(-0.35, 0.65, ca);
    } else if (li.kind == 3u && li.size > 0.0 && li.dir.y < -0.99) {
        // Hanging streetlamp cone penumbra softening matching `sky_light.wgsl` (`--night-light`).
        shape = smoothstep(li.cos_outer, mix(li.cos_outer, 1.0, 0.72), ca);
    } else if (is_int_diff) {
        if (ca <= li.cos_outer) {
            return out;
        }
        shape = smoothstep(li.cos_outer, li.cos_inner, ca);
    }

    let nl_raw = dot(n, l);
    var nl = max(nl_raw, 0.0);
    var d2_eff = d2;
    if (is_neon) {
        let area = max(li.size, 0.12);
        let sin_a = clamp(0.5 * sqrt(area) / max(dist, 0.25), 0.0, 0.85);
        nl = clamp((nl_raw + 0.35 * sin_a) / (1.0 + 0.35 * sin_a), 0.0, 1.0);
        d2_eff = d2 + 0.35 * area;
    } else if (is_shop) {
        let area = max(li.size, 0.5);
        let transom = 1.0 - 0.30 * smoothstep(0.28, 0.78, max(-l.y, 0.0));
        shape = smoothstep(-0.22, 0.62, ca) * transom * 0.66;
        d2_eff = d2 + 2.40 * area + 4.80;
    } else if (is_int_diff) {
        let diff_r = clamp(li.size, 0.25, 1.2);
        d2_eff = d2 + 0.45 * diff_r + 0.22;
    }

    let irr = li.intensity * shape * w2 / d2_eff * nl;
    if (irr <= 1e-6) {
        return out;
    }

    // Match `rt_scene.wgsl` / `sky_light.wgsl` warm San Francisco night streetlamp & storefront CCT.
    var lcol = li.color;
// sf:PHOTOREAL&!SOURCE_LIGHTING+
    let night_w = 1.0 - smoothstep(-0.06, 0.06, look.sun.y);
    if (night_w > 0.01) {
        if (is_shop) {
            let l_in = max(lk_luma(lcol), 1e-4);
            let warm_s = vec3<f32>(1.34, 0.78, 0.25);
            lcol = mix(lcol, warm_s * (l_in / max(lk_luma(warm_s), 1e-4)), 0.86 * night_w);
        } else if (li.kind == 0u || li.kind == 3u) {
            let l_in = max(lk_luma(lcol), 1e-4);
            let warm_l = lcol * vec3<f32>(1.30, 0.84, 0.36);
            lcol = mix(lcol, warm_l * (l_in / max(lk_luma(warm_l), 1e-4)), 0.78 * night_w);
        }
    }
// sf:end

    // Finite-emitter lobe broadening + cap matching `sky_light.wgsl:1176-1207` so wet bumpy
    // asphalt micro-normals never explode into point-light fireflies, and hand off wet-film
    // specular ribbons to `sky_cine_streaks` (preserved via `sky_local_keep`).
    let src_r = select(
        select(0.22, 0.10, li.kind == 1u),
        0.5 * sqrt(max(li.size, 0.12)),
        is_neon || is_shop || is_int_diff
    );
    let re = sqrt(min(rough * rough + src_r / max(2.0 * dist, 0.5), 1.0));
    var spec = min(di_ggx_spec(n, v, l, f0, re), vec3<f32>(4.0));
    if (n.y > 0.65 && rough < 0.35) {
        // Wet-film upward pavement hands sharp grazing reflection streaks to `sky_cine_streaks`.
        spec *= smoothstep(0.08, 0.35, rough);
    }
    let rad = lcol * irr * (gb_b_rgb + spec);
    let pdf = lk_luma(rad);
    if (pdf <= 1e-6) {
        return out;
    }
    let emitter_r = clamp(select(0.08, sqrt(max(li.size, 0.04)) * 0.25, li.size > 0.05 && li.kind != 3u), 0.04, 0.32);
    // Emitter self-clearance pad matching `rt_scene.wgsl:1845` (lantern housings, neon blades,
    // and shop glazing need clearance so their own mesh never self-blocks adjacent illumination).
    let pad = select(
        select(
            select(select(0.50, 0.68, li.kind == 3u), 0.36, li.kind == 1u || li.kind == 2u),
            max(0.55, sqrt(max(li.size, 0.12)) * 0.75),
            is_neon
        ),
        0.65,
        is_shop
    );
    out.rad = rad;
    out.target_pdf = pdf;
    out.dir = l;
    out.dist = dist;
    out.radius = emitter_r;
    out.pad = pad;
    out.head = di_lamp_head(li);
    out.valid = true;
    return out;
}

// Soft area-light shadow ray against `rt_acc` using a jittered disk on the emitter.
fn di_visibility(origin: vec3<f32>, light_pos: vec3<f32>, radius: f32, pad: f32, u2: vec2<f32>) -> f32 {
    let dv0 = light_pos - origin;
    let d0 = length(dv0);
    if (d0 <= pad + 0.05) {
        return 1.0;
    }
    let l0 = dv0 / d0;
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(l0.y) > 0.9);
    let tx = normalize(cross(up, l0));
    let ty = cross(l0, tx);
    let r_disk = radius * sqrt(u2.x);
    let ang = 6.28318530718 * u2.y;
    let aim_pos = light_pos + (tx * cos(ang) + ty * sin(ang)) * r_disk;
    let dv = aim_pos - origin;
    let dist = length(dv);
    if (dist <= pad + 0.05) {
        return 1.0;
    }
    let dir = dv / dist;
    return rt_local_vis(origin, dir, dist - pad);
}

// ---------------------------------------------------------------------------
// Stage 1: Single-workgroup power-weighted CDF over all active lights.
// ---------------------------------------------------------------------------

var<workgroup> di_wg_weights: array<f32, 256>;
var<workgroup> di_wg_prefix: array<f32, 256>;

@compute @workgroup_size(256)
fn di_build_cdf(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let max_frame = min(u32(rt_water.lights.z + 0.5), 1024u);
    let frame_count = select(0u, min(rt_local_count[0], max_frame), rt_water.lights.x > 0.5);
    var extra = 0u;
// sf:INTERIOR_PBR+
    if (rt_int.y_active.z > 0.5) {
        extra = min(u32(rt_int.light_scale.w + 0.5), 64u);
    }
// sf:end
    let total = min(frame_count + extra, DI_MAX_LIGHTS);
    let focus = di.cam.xyz + di.fwd.xyz * 25.0;

    // Each of 256 threads handles up to 5 lights (256 * 5 = 1280 >= 1088).
    let per_thread = 5u;
    let start = tid * per_thread;
    var local_sum = 0.0;
    var w_local: array<f32, 5>;
    for (var k = 0u; k < per_thread; k = k + 1u) {
        let idx = start + k;
        var w = 0.0;
        if (idx < total) {
            let li = di_fetch_unified_light(idx, frame_count);
            if (li.intensity > 0.0 && li.range > 0.05 && !di_skip_kind(li.kind)) {
                let d_focus = max(length(li.pos - focus), 4.0);
                let r2 = li.range * li.range;
                let power = lk_luma(li.color) * li.intensity * r2 / (d_focus * d_focus + r2 * 0.35);
                w = max(power, 1e-4);
            }
        }
        w_local[k] = w;
        local_sum += w;
    }
    di_wg_weights[tid] = local_sum;
    workgroupBarrier();

    // Inclusive scan across 256 thread buckets (Hillis-Steele in shared memory).
    var acc = di_wg_weights[tid];
    di_wg_prefix[tid] = acc;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset = offset << 1u) {
        let prev = select(0.0, di_wg_prefix[tid - offset], tid >= offset);
        workgroupBarrier();
        di_wg_prefix[tid] = di_wg_prefix[tid] + prev;
        workgroupBarrier();
    }

    let total_w = di_wg_prefix[255];
    let bucket_base = select(0.0, di_wg_prefix[tid - 1u], tid > 0u);
    let inv_total = select(0.0, 1.0 / total_w, total_w > 1e-8);

    var run = bucket_base;
    for (var k = 0u; k < per_thread; k = k + 1u) {
        let idx = start + k;
        if (idx < DI_MAX_LIGHTS) {
            run += w_local[k];
            di_cdf_rw[idx] = select(1.0, run * inv_total, idx + 1u < total);
            di_pdf_rw[idx] = w_local[k] * inv_total;
        }
    }

    if (tid == 0u) {
        di_meta_rw.count = total;
        di_meta_rw.frame_count = frame_count;
        di_meta_rw.total_weight = total_w;
        di_meta_rw.is_active = select(0u, 1u, total > 0u && total_w > 1e-8);
    }
}

// Binary search the power-weighted light CDF (`u` in [0, 1)).
fn di_sample_cdf(u: f32, count: u32) -> u32 {
    var lo = 0u;
    var hi = count - 1u;
    for (var it = 0u; it < 11u; it = it + 1u) {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi) >> 1u;
        if (di_cdf_ro[mid] < u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ---------------------------------------------------------------------------
// Stage 2: Initial RIS candidate sampling (12 candidates) + 1 visibility ray.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn di_initial(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= di.size.x || gid.y >= di.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let lin = gid.y * di.size.x + gid.x;
    let px = min(hp * 2, vec2<i32>(di.size.zw) - 1);
    let gn = textureLoad(di_gb_n, px, 0);
    let c = di_pos(px);
    let vd = dot(c.xyz, di.fwd.xyz);

    if (gn.a < 0.5 || c.w <= 0.0 || vd >= di.limits.y || di_meta_ro.is_active == 0u) {
        di_res_out[lin] = di_empty_reservoir();
        textureStore(di_g_out, hp, vec4<f32>(0.0, 1.0, 0.0, DI_NONE));
        return;
    }

    let v = normalize(-c.xyz);
    var n = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    let gb = textureLoad(di_gb_b, px, 0);
    let gb_rgb = di_gb_b_decode(gb.rgb);
    let gc = textureLoad(di_gb_c, px, 0);
    let gd = textureLoad(di_gb_d, px, 0);
    // Skip `rg_gl_skip` enclosed garage / car-wash surfaces (which keep 100% raster local lights).
    if (max(gb_rgb.r, max(gb_rgb.g, gb_rgb.b)) < 1e-4 && max(gd.r, max(gd.g, gd.b)) < 1e-4) {
        di_res_out[lin] = di_empty_reservoir();
        textureStore(di_g_out, hp, vec4<f32>(0.0, 1.0, 0.0, DI_NONE));
        return;
    }
    textureStore(di_g_out, hp, vec4<f32>(n, vd));

    let rough = abs(gc.a);
    let gd_f = select(gd.rgb, vec3<f32>(gd.r), gc.a < 0.0);
    let f0 = di_recover_f0(gd_f, n, v);
    let world = c.xyz + di.cam.xyz;
    let frame = u32(di.cam.w);
    let count = di_meta_ro.count;
    let frame_count = di_meta_ro.frame_count;

    var w_sum = 0.0;
    var best_idx = DI_EMPTY_IDX;
    var best_tag = DI_EMPTY_IDX;
    var best_pdf = 0.0;
    var best_pos = vec3<f32>(0.0);
    var best_rad = 0.08;
    var best_pad = 0.45;

    let m_cand = DI_INITIAL_CANDIDATES;
    for (var k = 0u; k < m_cand; k = k + 1u) {
        let u2 = rt_rand2(gid.xy, frame, 0x9e3779b9u + k * 0x85ebca6bu);
        let idx = di_sample_cdf(u2.x, count);
        let p_src = max(di_pdf_ro[idx], 1e-7);
        let li = di_fetch_unified_light(idx, frame_count);
        let ev = di_eval_light(li, world, n, v, gb_rgb, f0, rough);
        if (ev.valid) {
            let wi = ev.target_pdf / p_src;
            w_sum += wi;
            if (u2.y * w_sum <= wi) {
                best_idx = idx;
                best_tag = di_pack_tag(idx, li.pos);
                best_pdf = ev.target_pdf;
                best_pos = ev.head;
                best_rad = ev.radius;
                best_pad = ev.pad;
            }
        }
    }

    var res = di_empty_reservoir();
    res.m = f32(m_cand);
    if (best_idx != DI_EMPTY_IDX && best_pdf > 1e-7) {
        var W = w_sum / (f32(m_cand) * best_pdf);
        // Unbiased visibility test on initial RIS winner (Bitterli et al. Algorithm 4).
        let ray_o = world + n * (di.params.x + di.params.y * vd);
        let u_vis = rt_rand2(gid.xy, frame, 0x517cc1b7u);
        let vis = di_visibility(ray_o, best_pos, best_rad, best_pad, u_vis);
        if (vis < 0.5) {
            W = 0.0;
            best_tag = DI_EMPTY_IDX;
            best_pdf = 0.0;
        }
        res.light_tag = best_tag;
        res.w = min(W, 1e4);
        res.target_pdf = best_pdf;
    }
    di_res_out[lin] = res;
}

// ---------------------------------------------------------------------------
// Stage 3: Temporal reservoir reuse with motion-vector reprojection & tag check.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn di_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= di.size.x || gid.y >= di.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let lin = gid.y * di.size.x + gid.x;
    let cur = di_res_in_a[lin];
    let g = textureLoad(di_g_cur, hp, 0);

    // Reference mode skips biased reuse or uses pure temporal unbiased merge.
    if (g.w < 0.0 || di_meta_ro.is_active == 0u || di.prev_cam.w <= 0.5 || di.limits.w > 0.5) {
        di_res_out[lin] = cur;
        return;
    }

    let px = min(hp * 2, vec2<i32>(di.size.zw) - 1);
    let c = di_pos(px);
    let world = c.xyz + di.cam.xyz;
    let prev_dims = vec2<i32>(di.prev_size.xy);
    let prev_dims_f = vec2<f32>(prev_dims);

    // Exact static-city camera reprojection `prev_vp * world` (G-buffer holds opaque static
    // city; moving vehicles/pedestrians live in `CityPart::Rest` and `di_vel`).
    var prev_uv = vec2<f32>(-1.0);
    let clip = di.prev_vp * vec4<f32>(world, 1.0);
    if (clip.w > 1e-4) {
        prev_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
    }

    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0))) {
        di_res_out[lin] = cur;
        return;
    }

    let cur_uv = (vec2<f32>(px) + 0.5) / vec2<f32>(di.size.zw);
    let react = di_dyn_reactive(px, cur_uv - prev_uv);

    let q = clamp(vec2<i32>(floor(prev_uv * prev_dims_f)), vec2<i32>(0), prev_dims - 1);
    let pg = textureLoad(di_g_prev, q, 0);
    let expect_z = dot(world - di.prev_cam.xyz, di.prev_fwd.xyz);
    let z_tol = 0.04 * expect_z + 0.12;
    let nd_min_t = select(0.85, 0.65, g.y > 0.75);
    if (pg.w < 0.0 || abs(pg.w - expect_z) > z_tol || dot(pg.xyz, g.xyz) < nd_min_t) {
        di_res_out[lin] = cur;
        return;
    }

    let prev_lin = u32(q.y) * di.prev_size.x + u32(q.x);
    var prev = di_res_in_b[prev_lin];
    let p_idx = di_light_index(prev);
    let frame_count = di_meta_ro.frame_count;
    let count = di_meta_ro.count;

    // Validate that the previous light index still maps to the same physical light
    // (16-bit spatial position tag check guards against per-frame list re-sorting).
    var prev_valid = false;
    var p_hat_prev = 0.0;
    if (p_idx < count && prev.w > 0.0 && prev.m > 0.0) {
        let li = di_fetch_unified_light(p_idx, frame_count);
        if (di_pack_tag(p_idx, li.pos) == prev.light_tag) {
            let gb = textureLoad(di_gb_b, px, 0);
            let gb_rgb = di_gb_b_decode(gb.rgb);
            let gc = textureLoad(di_gb_c, px, 0);
            let gd = textureLoad(di_gb_d, px, 0);
            let v = normalize(-c.xyz);
            let rough = abs(gc.a);
            let gd_f = select(gd.rgb, vec3<f32>(gd.r), gc.a < 0.0);
            let f0 = di_recover_f0(gd_f, g.xyz, v);
            let ev = di_eval_light(li, world, g.xyz, v, gb_rgb, f0, rough);
            if (ev.valid) {
                p_hat_prev = ev.target_pdf;
                prev_valid = true;
            }
        }
    }

    if (!prev_valid) {
        di_res_out[lin] = cur;
        return;
    }

    var max_m = max(di.params.z, 1.0);
    if (react > 0.01) {
        max_m = min(max_m, mix(8.0, 3.0, react));
    }
    prev.m = min(prev.m, max_m * f32(DI_INITIAL_CANDIDATES));

    // Unbiased 2-reservoir RIS combine.
    let w_cur = cur.target_pdf * cur.w * cur.m;
    let w_prev = p_hat_prev * prev.w * prev.m;
    let w_sum = w_cur + w_prev;
    let m_total = cur.m + prev.m;
    let u = rt_rand2(gid.xy, u32(di.cam.w), 0x27d4eb2du).x;

    var out = cur;
    out.m = m_total;
    if (w_sum <= 1e-8) {
        out.light_tag = DI_EMPTY_IDX;
        out.w = 0.0;
        out.target_pdf = 0.0;
    } else if (u * w_sum < w_prev) {
        out.light_tag = prev.light_tag;
        out.target_pdf = p_hat_prev;
        out.w = min(w_sum / max(m_total * p_hat_prev, 1e-7), 1e4);
    } else {
        out.w = min(w_sum / max(m_total * cur.target_pdf, 1e-7), 1e4);
    }
    di_res_out[lin] = out;
}

// ---------------------------------------------------------------------------
// Stage 4: Unbiased Pairwise-MIS Spatial Reuse (4 neighbors) + Final Visibility
//          Ray + Direct Local-Light Shading.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn di_spatial_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= di.size.x || gid.y >= di.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let lin = gid.y * di.size.x + gid.x;
    let g0 = textureLoad(di_g_cur, hp, 0);
    if (g0.w < 0.0 || di_meta_ro.is_active == 0u) {
        textureStore(di_tex_out, hp, vec4<f32>(0.0));
        return;
    }

    let dims = vec2<i32>(di.size.xy);
    let px = min(hp * 2, vec2<i32>(di.size.zw) - 1);
    let c0 = di_pos(px);
    let world0 = c0.xyz + di.cam.xyz;
    let v0 = normalize(-c0.xyz);
    let n0 = g0.xyz;
    let gb0 = textureLoad(di_gb_b, px, 0);
    let gb0_rgb = di_gb_b_decode(gb0.rgb);
    let gc0 = textureLoad(di_gb_c, px, 0);
    let gd0 = textureLoad(di_gb_d, px, 0);
    let rough0 = abs(gc0.a);
    let gd0_f = select(gd0.rgb, vec3<f32>(gd0.r), gc0.a < 0.0);
    let f0_0 = di_recover_f0(gd0_f, n0, v0);

    let center = di_res_in_a[lin];
    let frame = u32(di.cam.w);
    let count = di_meta_ro.count;
    let frame_count = di_meta_ro.frame_count;

    var chosen_tag = center.light_tag;
    var chosen_w = center.w;
    var chosen_pdf = center.target_pdf;

    // Pairwise MIS spatial reuse (disabled in `--pt-reference` for zero spatial correlation).
    if (di.limits.w <= 0.5) {
        let p0 = di_ray_rel(hp, g0.w);
        let plane_tol = 0.14 + 0.015 * g0.w;
        let radius = max(di.params.w, 4.0);

        let c_idx = di_light_index(center);
        let c_valid = c_idx < count && center.w > 0.0 && center.target_pdf > 1e-7;
        var c_li: RtLocalLight;
        if (c_valid) {
            c_li = di_fetch_unified_light(c_idx, frame_count);
        }

        var w_sum = 0.0;
        var canonical_m_w = 0.0;
        var valid_neighbors = 0.0;
        var win_tag = DI_EMPTY_IDX;
        var win_pdf = 0.0;
        var m_sum = center.m;

        for (var k = 0u; k < DI_SPATIAL_NEIGHBORS; k = k + 1u) {
            let u2 = rt_rand2(gid.xy, frame, 0x165667b1u + k * 0x2545f491u);
            let ang = 6.28318530718 * u2.x;
            let rad = radius * sqrt(u2.y);
            let q = hp + vec2<i32>(round(vec2<f32>(cos(ang), sin(ang)) * rad));
            if (any(q < vec2<i32>(0)) || any(q >= dims) || all(q == hp)) {
                continue;
            }
            let gq = textureLoad(di_g_cur, q, 0);
            let nd_min_s = select(0.85, 0.65, n0.y > 0.75);
            if (gq.w < 0.0 || dot(n0, gq.xyz) < nd_min_s) {
                continue;
            }
            let pq = di_ray_rel(q, gq.w);
            if (abs(dot(pq - p0, n0)) > plane_tol) {
                continue;
            }
            let qpx = min(q * 2, vec2<i32>(di.size.zw) - 1);
            let q_gc_a = textureLoad(di_gb_c, qpx, 0).a;
            let q_rough = abs(q_gc_a);
            if (abs(q_rough - rough0) > 0.25) {
                continue;
            }

            let qlin = u32(q.y) * di.size.x + u32(q.x);
            let r_q = di_res_in_a[qlin];
            if (r_q.m <= 0.0) {
                continue;
            }
            valid_neighbors += 1.0;
            m_sum += r_q.m;

            let q_idx = di_light_index(r_q);
            // Pairwise MIS weight for neighbor `q`'s sample evaluated at center `p0`.
            if (q_idx < count && r_q.w > 0.0) {
                let q_li = di_fetch_unified_light(q_idx, frame_count);
                let ev_at_0 = di_eval_light(q_li, world0, n0, v0, gb0_rgb, f0_0, rough0);
                if (ev_at_0.valid) {
                    let m_i = max(center.m, 1.0);
                    let m_j = r_q.m;
                    let p_q_at_q = max(r_q.target_pdf, 1e-7);
                    let p_q_at_0 = ev_at_0.target_pdf;
                    let mis_q = (m_j * p_q_at_q) / max(m_j * p_q_at_q + m_i * p_q_at_0, 1e-7);
                    let wi = mis_q * p_q_at_0 * r_q.w;
                    w_sum += wi;
                    let u_sel = rt_rand2(gid.xy, frame, 0x94d049bbu + k * 0x9e3779b9u).x;
                    if (u_sel * w_sum <= wi) {
                        win_tag = r_q.light_tag;
                        win_pdf = p_q_at_0;
                    }
                }
            }

            // Pairwise MIS canonical weight contribution from center's sample evaluated at `q`.
            if (c_valid) {
                let qc = di_pos(qpx);
                let q_world = qc.xyz + di.cam.xyz;
                let q_v = normalize(-qc.xyz);
                let q_gb = textureLoad(di_gb_b, qpx, 0);
                let q_gb_rgb = di_gb_b_decode(q_gb.rgb);
                let q_gd = textureLoad(di_gb_d, qpx, 0);
                let q_gd_f = select(q_gd.rgb, vec3<f32>(q_gd.r), q_gc_a < 0.0);
                let q_f0 = di_recover_f0(q_gd_f, gq.xyz, q_v);
                let ev_c_at_q = di_eval_light(c_li, q_world, gq.xyz, q_v, q_gb_rgb, q_f0, q_rough);
                let p_c_at_q = select(0.0, ev_c_at_q.target_pdf, ev_c_at_q.valid);
                let m_i = max(center.m, 1.0);
                let m_j = r_q.m;
                canonical_m_w += (m_i * center.target_pdf) / max(m_i * center.target_pdf + m_j * p_c_at_q, 1e-7);
            }
        }

        // Canonical center sample enters with pairwise balance weight `(1 + canonical_m_w)`.
        if (c_valid) {
            let wc = (1.0 + canonical_m_w) * center.target_pdf * center.w;
            w_sum += wc;
            let u_c = rt_rand2(gid.xy, frame, 0x68bc21ebu).x;
            if (u_c * w_sum <= wc) {
                win_tag = center.light_tag;
                win_pdf = center.target_pdf;
            }
        }

        let norm = 1.0 + valid_neighbors;
        chosen_tag = win_tag;
        chosen_pdf = win_pdf;
        chosen_w = select(0.0, min(w_sum / max(norm * win_pdf, 1e-7), 1e4), win_tag != DI_EMPTY_IDX && win_pdf > 1e-7);
    }

    // Final shading with 1 area-jittered hardware visibility ray.
    var direct_rgb = vec3<f32>(0.0);
    let final_idx = chosen_tag & 0xFFFFu;
    if (final_idx < count && chosen_w > 0.0) {
        let li = di_fetch_unified_light(final_idx, frame_count);
        let ev = di_eval_light(li, world0, n0, v0, gb0_rgb, f0_0, rough0);
        if (ev.valid) {
            let ray_o = world0 + n0 * (di.params.x + di.params.y * g0.w);
            let u_vis = rt_rand2(gid.xy, frame, 0x3c6ef372u);
            let vis = di_visibility(ray_o, ev.head, ev.radius, ev.pad, u_vis);
            if (vis > 0.5) {
                direct_rgb = ev.rad * chosen_w;
            }
        }
    }

    // Gentle firefly protection (disabled in `--pt-reference`).
    if (di.limits.w <= 0.5) {
        let cap = di.limits.z / max(look.key.w, 0.15);
        let lum = lk_luma(direct_rgb);
        if (lum > cap) {
            direct_rgb *= cap / max(lum, 1e-5);
        }
    }

    textureStore(di_tex_out, hp, vec4<f32>(direct_rgb, 1.0));
}

// ---------------------------------------------------------------------------
// Stage 5: NRD-style Temporal Radiance Accumulation + Variance Moments.
//
// ReSTIR DI outputs an unbiased 1-light-sample shade per half-res pixel; in
// scenes with 10+ overlapping night lamps/headlights/taillights, accumulating
// shaded radiance temporally with motion-clamped variance tracking removes
// ~90% of multi-light Monte Carlo noise at zero extra rays before a-trous.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn di_rad_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= di.size.x || gid.y >= di.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let g = textureLoad(di_g_cur, hp, 0);
    let cur = textureLoad(di_tex_in, hp, 0);
    if (g.w < 0.0) {
        textureStore(di_tex_out, hp, vec4<f32>(0.0));
        textureStore(di_mom_out, hp, vec4<f32>(0.0));
        return;
    }

    let dims = vec2<i32>(di.size.xy);
    let prev_dims = vec2<i32>(di.prev_size.xy);
    let px = min(hp * 2, vec2<i32>(di.size.zw) - 1);
    let is_ref = di.limits.w > 0.5;
    let stationary = di.prev_fwd.w > 0.5 && di.prev_cam.w > 0.5 && all(dims == prev_dims);
    let nd_stat = select(0.92, 0.72, g.y > 0.75);
    let nd_move = select(0.84, 0.64, g.y > 0.75);

    var hist = vec3<f32>(0.0);
    var mom = vec4<f32>(0.0);
    var hist_valid = false;
    var cam_mv = vec2<f32>(0.0);

    if (stationary) {
        let pg = textureLoad(di_g_prev, hp, 0);
        if (pg.w >= 0.0 && abs(pg.w - g.w) < 0.02 * g.w + 0.05 && dot(pg.xyz, g.xyz) > nd_stat) {
            hist = textureLoad(di_hist_in, hp, 0).rgb;
            mom = textureLoad(di_mom_in, hp, 0);
            hist_valid = true;
        }
    } else if (di.prev_cam.w > 0.5) {
        let c = di_pos(px);
        let world = c.xyz + di.cam.xyz;
        var prev_uv = vec2<f32>(-1.0);
        let clip = di.prev_vp * vec4<f32>(world, 1.0);
        if (clip.w > 1e-4) {
            prev_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        }
        if (all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv < vec2<f32>(1.0))) {
            let cur_uv = (vec2<f32>(px) + 0.5) / vec2<f32>(di.size.zw);
            cam_mv = cur_uv - prev_uv;
            let f = prev_uv * vec2<f32>(prev_dims) - 0.25;
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(world - di.prev_cam.xyz, di.prev_fwd.xyz);
            let z_tol = 0.04 * expect + 0.14;
            var wsum = 0.0;
            for (var k = 0; k < 4; k++) {
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
                if (any(q < vec2<i32>(0)) || any(q >= prev_dims)) {
                    continue;
                }
                let pg = textureLoad(di_g_prev, q, 0);
                if (pg.w < 0.0 || abs(pg.w - expect) > z_tol || dot(pg.xyz, g.xyz) < nd_move) {
                    continue;
                }
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                hist += textureLoad(di_hist_in, q, 0).rgb * bw;
                mom += textureLoad(di_mom_in, q, 0) * bw;
                wsum += bw;
            }
            if (wsum > 0.05) {
                hist /= wsum;
                mom /= wsum;
                hist_valid = true;
            } else {
                hist = vec3<f32>(0.0);
                mom = vec4<f32>(0.0);
            }
        }
    }

    let react = select(di_dyn_reactive(px, cam_mv), 0.0, is_ref);
    if (hist_valid && (!stationary || react > 0.01)) {
        // 3x3 neighborhood variance clamp so moving camera & moving vehicle headlights/shadows never ghost.
        var m1 = vec3<f32>(0.0);
        var m2 = vec3<f32>(0.0);
        var cnt = 0.0;
        let p0 = di_ray_rel(hp, g.w);
        let ptol = 0.14 + 0.015 * g.w;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let nq = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
                let ng = textureLoad(di_g_cur, nq, 0);
                if (ng.w >= 0.0 && dot(ng.xyz, g.xyz) > nd_move) {
                    let pq = di_ray_rel(nq, ng.w);
                    if (abs(dot(pq - p0, g.xyz)) <= ptol) {
                        let s = textureLoad(di_tex_in, nq, 0).rgb;
                        m1 += s;
                        m2 += s * s;
                        cnt += 1.0;
                    }
                }
            }
        }
        if (cnt >= 3.0) {
            let mean = m1 / cnt;
            let sigma = max(sqrt(max(m2 / cnt - mean * mean, vec3<f32>(0.0))), mean * 0.15);
            let k_clip = mix(2.2, 1.25, react);
            hist = clamp(hist, max(mean - sigma * k_clip, vec3<f32>(0.0)), mean + sigma * k_clip);
        }
    }

    let stat_cap = select(48.0, 1024.0, is_ref);
    let move_cap = select(10.0, 1.0, is_ref);
    var max_n = select(move_cap, stat_cap, stationary);
    if (react > 0.01) {
        max_n = min(max_n, mix(8.0, 3.0, react));
    }
    let n = min(mom.x + 1.0, max_n);
    let alpha = 1.0 / n;

    var cur_rgb = cur.rgb;
    if (!is_ref && mom.x >= 4.0 && react <= 0.01) {
        let l_c = lk_luma(cur_rgb);
        let spike = max(mom.y * 5.0, 0.35);
        if (l_c > spike) {
            cur_rgb *= spike / max(l_c, 1e-5);
        }
    }
    let l_cur = lk_luma(cur_rgb);
    let out_rgb = mix(hist, cur_rgb, alpha);
    textureStore(di_tex_out, hp, vec4<f32>(out_rgb, 1.0));
    textureStore(di_mom_out, hp, vec4<f32>(n, mix(mom.yz, vec2<f32>(l_cur, l_cur * l_cur), alpha), select(0.0, 1.0, stationary)));
}

// ---------------------------------------------------------------------------
// Stage 6: Variance-guided 3-pass a-trous denoiser for soft area-light penumbrae.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn di_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= di.size.x || gid.y >= di.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let last = di_step.y == 1u;
    let g0 = textureLoad(di_g_cur, hp, 0);
    let c0 = textureLoad(di_tex_in, hp, 0);
    if (g0.w < 0.0) {
        textureStore(di_tex_out, hp, vec4<f32>(0.0));
        if (last) {
            textureStore(di_z_out, hp, vec4<f32>(DI_NONE));
        }
        return;
    }

    let step = i32(di_step.x);
    if (step == 0 || di.limits.w > 0.5) {
        textureStore(di_tex_out, hp, c0);
        if (last) {
            textureStore(di_z_out, hp, vec4<f32>(g0.w));
        }
        return;
    }

    let dims = vec2<i32>(di.size.xy);
    let p0 = di_ray_rel(hp, g0.w);
    let tol = 0.08 * (1.0 + 0.02 * g0.w) * f32(step);
    let mom0 = textureLoad(di_mom_in, hp, 0);
    let l0 = lk_luma(c0.rgb);
    let sd = sqrt(max(mom0.z - mom0.y * mom0.y, 0.0)) / (1.0 + f32(di_step.z));
    let lstop = 4.0 * sd + 0.30 * max(max(l0, mom0.y), 0.08);
    let nd_min_a = select(0.75, 0.50, g0.y > 0.75);
    let n_pow_a = select(24.0, 5.0, g0.y > 0.75);
    let kern = array<f32, 3>(0.25, 0.5, 0.25);

    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = hp + vec2<i32>(dx, dy) * step;
            if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                continue;
            }
            let gq = textureLoad(di_g_cur, q, 0);
            if (gq.w < 0.0) {
                continue;
            }
            let nd = dot(g0.xyz, gq.xyz);
            if (nd < nd_min_a) {
                continue;
            }
            let pq = di_ray_rel(q, gq.w);
            let dist = abs(dot(pq - p0, g0.xyz));
            let wp = exp(-dist / tol);
            let wn = pow(nd, n_pow_a);
            let cq = textureLoad(di_tex_in, q, 0);
            let wl = exp(-abs(lk_luma(cq.rgb) - l0) / lstop);
            let w = kern[dx + 1] * kern[dy + 1] * wp * wn * wl;
            sum += cq.rgb * w;
            wsum += w;
        }
    }

    let out_rgb = select(c0.rgb, sum / wsum, wsum > 1e-6);
    textureStore(di_tex_out, hp, vec4<f32>(out_rgb, 1.0));
    if (last) {
        textureStore(di_z_out, hp, vec4<f32>(g0.w));
    }
}
