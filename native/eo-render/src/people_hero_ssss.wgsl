// Jimenez Screen-Space Separable Subsurface Scattering (`--people-sss`).
//
// Two-pass bilateral depth-and-normal-aware sum-of-Gaussians diffusion filter
// in linear HDR space (split into H compute + V render stages via `#ifdef_h` /
// `#ifdef_v`, matching `props_wires.wgsl`):
//   Pass 1 (`ssss_h_cs`, 8x8 tile-culled compute):
//     Early-outs entire 8x8 tiles containing zero hero skin pixels (`mask.r <= 0.001`),
//     paying near-zero cost when no close-up face is on screen. Active tiles filter
//     horizontally from `src_hdr` into `dst_temp.rgb` and stash crisp achromatic
//     specular peak excess in `dst_temp.a` (zero HDR read/write hazard in Pass 2!).
//   Pass 2 (`ssss_v_vs` + `ssss_v_fs`, full-screen render pass into `hdr` with LoadOp::Load):
//     Immediately `discard`s every non-skin pixel (`mask.r <= 0.001`) so buildings,
//     cars, eyes, hair, and clothing stay bit-for-bit untouched. Active skin pixels
//     filter vertically from `sss_temp`, restore crisp specular glints from `.a`,
//     and conserve energy identically per RGB channel (sum of active weights == 1.0).
//
// Kernel calibration (Jensen 2001 skin1 / Jimenez 2015 epidermis + dermis):
//   - Red   (3.67 mm MFP): wide warm crimson scatter across cheeks, nose, and terminator
//   - Green (1.37 mm MFP): medium epidermal softening
//   - Blue  (0.68 mm MFP): tight center weight preserving pore micro-detail & crispness

const SSSS_TAPS: u32 = 11u;
const SSSS_MASK_EPS: f32 = 0.001;

// Normalized offsets in scatter-radius units (symmetric around 0).
// Mirrored in `people_hero.rs::SSSS_OFFSETS` for energy-conservation unit tests.
const SSSS_OFFSETS: array<f32, 11> = array<f32, 11>(
    -3.0, -2.0, -1.2, -0.65, -0.25, 0.0, 0.25, 0.65, 1.2, 2.0, 3.0
);

// Per-channel calibrated sum-of-Gaussians weights (each RGB channel sums to 1.000000).
// Mirrored in `people_hero.rs::SSSS_WEIGHTS`.
const SSSS_WEIGHTS: array<vec3<f32>, 11> = array<vec3<f32>, 11>(
    vec3<f32>(0.0150, 0.0020, 0.0002),
    vec3<f32>(0.0420, 0.0100, 0.0013),
    vec3<f32>(0.0880, 0.0360, 0.0075),
    vec3<f32>(0.1250, 0.0840, 0.0280),
    vec3<f32>(0.1200, 0.1480, 0.0880),
    vec3<f32>(0.2200, 0.4400, 0.7500),
    vec3<f32>(0.1200, 0.1480, 0.0880),
    vec3<f32>(0.1250, 0.0840, 0.0280),
    vec3<f32>(0.0880, 0.0360, 0.0075),
    vec3<f32>(0.0420, 0.0100, 0.0013),
    vec3<f32>(0.0150, 0.0020, 0.0002)
);

struct SsssParams {
    // x = width (px), y = height (px), z = 1/width, w = 1/height
    screen: vec4<f32>,
    // x = focal_px_x (px at 1m), y = focal_px_y (px at 1m),
    // z = world_scatter_radius_m (default 0.0042 m -> +-3*R = +-12.6 mm),
    // w = max_radius_px (clamp for extreme close-ups, default 16.0)
    proj: vec4<f32>,
    // x = depth_falloff_m (default 0.018 m), y = normal_power (default 4.0),
    // z = spec_guard_strength (default 1.0), w = sss_mix (default 1.0)
    bilateral: vec4<f32>,
    // Conservative screen-space bounding rect of active close-up SSSS heroes (pixels, padded):
    // x = min_x, y = min_y, z = max_x, w = max_y
    rect: vec4<f32>,
};

fn ssss_oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), v.xy >= vec2<f32>(0.0));
        v = vec3<f32>((vec2<f32>(1.0) - abs(v.yx)) * s, v.z);
    }
    return normalize(v);
}

fn ssss_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn ssss_finite_hdr(c: vec3<f32>) -> vec3<f32> {
    return select(vec3<f32>(0.0), clamp(c, vec3<f32>(0.0), vec3<f32>(48.0)), all(c == c));
}

// Compute bilateral weight between center skin pixel and a neighbor tap.
fn ssss_bilateral(
    mask_c: vec4<f32>,
    n_c: vec3<f32>,
    luma_c: f32,
    mask_t: vec4<f32>,
    col_t: vec3<f32>,
    p: SsssParams,
) -> f32 {
    // Reject non-skin pixels (hair, eyes, teeth, cloth, background) strictly.
    if (mask_t.r <= SSSS_MASK_EPS) {
        return 0.0;
    }
    // Depth discontinuity edge-stop (prevents bleed across jawlines, nose bridge, neck, background).
    let dz = abs(mask_t.g - mask_c.g);
    let z_sigma = max(p.bilateral.x, 0.008 * mask_c.g);
    let wz = exp(-(dz * dz) / max(2.0 * z_sigma * z_sigma, 1e-6));
    if (wz < 0.02) {
        return 0.0;
    }
    // Normal discontinuity edge-stop (prevents bleed across sharp eyelid/lip/nostril creases).
    let n_t = ssss_oct_decode(mask_t.ba);
    let nd = dot(n_c, n_t);
    if (nd < 0.25) {
        return 0.0;
    }
    let wn = pow(nd, p.bilateral.y);
    // Specular spike guard: damp very bright sharp glints from bleeding into adjacent matte skin.
    let luma_t = ssss_luma(col_t);
    let excess = max(luma_t - luma_c * 1.35, 0.0);
    let ws = exp(-excess / max(luma_c * 0.75, 0.06) * p.bilateral.z);
    return wz * wn * ws;
}

#ifdef_h
// ---- Pass 1: Tile-Culled Horizontal Compute Filter ----

@group(0) @binding(0) var<uniform> ssss_p: SsssParams;
@group(0) @binding(1) var ssss_src: texture_2d<f32>;
@group(0) @binding(2) var ssss_mask: texture_2d<f32>;
@group(0) @binding(3) var ssss_dst: texture_storage_2d<rgba16float, write>;

var<workgroup> ssss_wg_any: atomic<u32>;

@compute @workgroup_size(8, 8)
fn ssss_h_cs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    if (lidx == 0u) {
        atomicStore(&ssss_wg_any, 0u);
    }
    workgroupBarrier();

    let dims = vec2<i32>(i32(ssss_p.screen.x), i32(ssss_p.screen.y));
    let r_min = vec2<i32>(i32(ssss_p.rect.x), i32(ssss_p.rect.y));
    let r_max = vec2<i32>(i32(ssss_p.rect.z), i32(ssss_p.rect.w));
    let px = r_min + vec2<i32>(gid.xy);
    let in_bounds = px.x < r_max.x && px.y < r_max.y && px.x < dims.x && px.y < dims.y;
    var mask_c = vec4<f32>(0.0);
    if (in_bounds) {
        mask_c = textureLoad(ssss_mask, px, 0);
        if (mask_c.r > SSSS_MASK_EPS) {
            atomicOr(&ssss_wg_any, 1u);
        }
    }
    workgroupBarrier();

    // Entire 8x8 tile has zero hero skin pixels -> instant early-out!
    if (atomicLoad(&ssss_wg_any) == 0u || !in_bounds) {
        return;
    }

    let col_c = ssss_finite_hdr(textureLoad(ssss_src, px, 0).rgb);
    if (mask_c.r <= SSSS_MASK_EPS) {
        textureStore(ssss_dst, px, vec4<f32>(col_c, 0.0));
        return;
    }

    let z_c = max(mask_c.g, 0.12);
    let step_px = min(ssss_p.proj.z * ssss_p.proj.x / z_c * mask_c.r, ssss_p.proj.w);
    if (step_px < 0.22) {
        textureStore(ssss_dst, px, vec4<f32>(col_c, 0.0));
        return;
    }

    let n_c = ssss_oct_decode(mask_c.ba);
    let luma_c = ssss_luma(col_c);

    var acc = col_c * SSSS_WEIGHTS[5];
    var wsum = SSSS_WEIGHTS[5];

    for (var k = 0u; k < SSSS_TAPS; k = k + 1u) {
        if (k == 5u) {
            continue;
        }
        let dx = i32(round(SSSS_OFFSETS[k] * step_px));
        if (dx == 0) {
            acc = acc + col_c * SSSS_WEIGHTS[k];
            wsum = wsum + SSSS_WEIGHTS[k];
            continue;
        }
        let q = vec2<i32>(clamp(px.x + dx, 0, dims.x - 1), px.y);
        let mask_t = textureLoad(ssss_mask, q, 0);
        let raw_t = ssss_finite_hdr(textureLoad(ssss_src, q, 0).rgb);
        let tap_cap = max(luma_c * 2.0, 1.2);
        let raw_l = ssss_luma(raw_t);
        let col_t = raw_t * min(1.0, tap_cap / max(raw_l, 1e-4));
        let bw = ssss_bilateral(mask_c, n_c, luma_c, mask_t, col_t, ssss_p);
        let w = SSSS_WEIGHTS[k] * bw;
        acc = acc + col_t * w;
        wsum = wsum + w;
    }

    let out_rgb = acc / max(wsum, vec3<f32>(1e-5));
    // `ssss_src` holds pure diffuse-only skin irradiance when `HF_SSS` is active,
    // so horizontal diffusion stays 100% specular-free (`sss_spec` adds crisp
    // unblurred 2-octave pore specular + peach-fuzz cleanly in Pass 2!).
    textureStore(ssss_dst, px, vec4<f32>(out_rgb, 1.0));
}
#endif_h

#ifdef_v
// ---- Pass 2: Vertical Render Pass Direct Into HDR (LoadOp::Load + Non-Skin Discard) ----

@group(0) @binding(0) var<uniform> ssss_p: SsssParams;
@group(0) @binding(1) var ssss_temp_in: texture_2d<f32>;
@group(0) @binding(2) var ssss_mask_in: texture_2d<f32>;
@group(0) @binding(3) var ssss_spec_in: texture_2d<f32>;

struct SsssVertOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn ssss_v_vs(@builtin(vertex_index) vi: u32) -> SsssVertOut {
    // Bounded 2-triangle quad tightly covering `[rect.xy .. rect.zw]` in pixel space.
    let x0 = ssss_p.rect.x * ssss_p.screen.z * 2.0 - 1.0;
    let x1 = ssss_p.rect.z * ssss_p.screen.z * 2.0 - 1.0;
    let y0 = 1.0 - ssss_p.rect.y * ssss_p.screen.w * 2.0;
    let y1 = 1.0 - ssss_p.rect.w * ssss_p.screen.w * 2.0;
    let right = vi == 1u || vi == 2u || vi == 4u;
    let bottom = vi == 2u || vi == 4u || vi == 5u;
    let x = select(x0, x1, right);
    let y = select(y0, y1, bottom);
    var out: SsssVertOut;
    out.clip = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

@fragment
fn ssss_v_fs(in: SsssVertOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(ssss_p.screen.x), i32(ssss_p.screen.y));
    let px = clamp(vec2<i32>(in.clip.xy), vec2<i32>(0), dims - vec2<i32>(1));
    let mask_c = textureLoad(ssss_mask_in, px, 0);

    // Hardware early discard for all non-skin pixels (leaves cloth, eyes, hair, background untouched).
    if (mask_c.r <= SSSS_MASK_EPS) {
        discard;
    }

    let col_h = ssss_finite_hdr(textureLoad(ssss_temp_in, px, 0).rgb);
    let spec_unblurred = ssss_finite_hdr(textureLoad(ssss_spec_in, px, 0).rgb);

    let z_c = max(mask_c.g, 0.12);
    let step_px = min(ssss_p.proj.z * ssss_p.proj.y / z_c * mask_c.r, ssss_p.proj.w);
    if (step_px < 0.22) {
        return vec4<f32>(max(col_h + spec_unblurred, vec3<f32>(0.0)), 1.0);
    }

    let n_c = ssss_oct_decode(mask_c.ba);
    let luma_c = ssss_luma(col_h);

    var acc = col_h * SSSS_WEIGHTS[5];
    var wsum = SSSS_WEIGHTS[5];

    for (var k = 0u; k < SSSS_TAPS; k = k + 1u) {
        if (k == 5u) {
            continue;
        }
        let dy = i32(round(SSSS_OFFSETS[k] * step_px));
        if (dy == 0) {
            acc = acc + col_h * SSSS_WEIGHTS[k];
            wsum = wsum + SSSS_WEIGHTS[k];
            continue;
        }
        let q = vec2<i32>(px.x, clamp(px.y + dy, 0, dims.y - 1));
        let mask_t = textureLoad(ssss_mask_in, q, 0);
        let raw_t = ssss_finite_hdr(textureLoad(ssss_temp_in, q, 0).rgb);
        let tap_cap = max(luma_c * 2.0, 1.2);
        let raw_l = ssss_luma(raw_t);
        let col_t = raw_t * min(1.0, tap_cap / max(raw_l, 1e-4));
        let bw = ssss_bilateral(mask_c, n_c, luma_c, mask_t, col_t, ssss_p);
        let w = SSSS_WEIGHTS[k] * bw;
        acc = acc + col_t * w;
        wsum = wsum + w;
    }

    let scattered_diffuse = acc / max(wsum, vec3<f32>(1e-5));
    // Recombine velvety diffused dermis with razor-sharp unblurred 2-octave pore specular + peach-fuzz!
    let final_rgb = max(scattered_diffuse + spec_unblurred, vec3<f32>(0.0));
    return vec4<f32>(final_rgb, 1.0);
}
#endif_v
