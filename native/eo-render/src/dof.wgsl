// Subtle real-time gameplay depth of field (`--dof` / `--no-dof`; dof.rs).
// Composed after sky_common.wgsl (`Sky`, `sky_ign`). Runs after sky_resolve
// (and wire overlays) on the non-history HDR target, strictly before motion
// blur, bloom, tone mapping, and HUD.
//
// Units: signed circle of confusion (CoC) radius in HALF-resolution pixels:
//   positive = behind the focus plane (far background)
//   negative = in front of the focus plane (near foreground)
//
// Preserves input `.a` (resolve view-distance encoding for `--cine-camera`
// white-balance / sky detection) verbatim in `dof_out`.

struct DofUniform {
    // x: full W, y: full H, z: 1/W, w: 1/H
    size: vec4<f32>,
    // x: half W, y: half H, z: tiles W, w: tiles H
    half: vec4<f32>,
    // x: near_m, y: far_m, z: focal_scale ((f_mm / 24.6)^2), w: explicit focus override dioptres (<= 0 = AF)
    lens: vec4<f32>,
    // x: max_radius_half_px, y: deadzone_half_px, z: nightness (0..1), w: enabled (1/0)
    cfg: vec4<f32>,
};

struct DofState {
    // Smoothed lens focus (dioptres = 1 / focus_m, 0 at infinity).
    focus_d: f32,
    // Effective CoC radius in half-resolution pixels per dioptre of |focus_d - pixel_d|.
    half_px_per_d: f32,
    // 1.0 once initialized.
    init: f32,
    pad: f32,
};

const DOF_FOCUS_RATE: f32 = 3.5;
const DOF_TAPS: i32 = 16;
const DOF_GOLDEN_ANGLE: f32 = 2.39996323;
const DOF_TILE_EPS: f32 = 0.12;

@group(0) @binding(0) var<uniform> dof: DofUniform;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var dof_depth: texture_depth_2d;
@group(0) @binding(3) var<storage, read_write> dof_state_rw: DofState;
@group(0) @binding(4) var<storage, read> dof_state: DofState;
@group(0) @binding(5) var dof_src: texture_2d<f32>;
@group(0) @binding(6) var dof_prep_far_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var dof_prep_near_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var dof_tiles_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(9) var dof_tiles_in: texture_2d<f32>;
@group(0) @binding(10) var dof_prep_far: texture_2d<f32>;
@group(0) @binding(11) var dof_prep_near: texture_2d<f32>;
@group(0) @binding(12) var dof_far_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var dof_near_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var dof_far_in: texture_2d<f32>;
@group(0) @binding(15) var dof_near_in: texture_2d<f32>;
@group(0) @binding(16) var dof_out: texture_storage_2d<rgba16float, write>;

// True reversed-Z depth -> positive linear view depth (metres).
fn dof_view_depth(d: f32) -> f32 {
    let n = dof.lens.x;
    let f = dof.lens.y;
    return n * f / max(d * (f - n) + n, 1e-6);
}

// Map a full-resolution output pixel to the (possibly TAAU-scaled) depth texture.
fn dof_depth_at(p: vec2<i32>) -> f32 {
    let ddims = vec2<i32>(textureDimensions(dof_depth));
    let fdims = vec2<i32>(dof.size.xy);
    var dp = p;
    if (ddims.x != fdims.x || ddims.y != fdims.y) {
        let uv = (vec2<f32>(p) + 0.5) * dof.size.zw;
        dp = clamp(vec2<i32>(uv * vec2<f32>(ddims)), vec2<i32>(0), ddims - 1);
    } else {
        dp = clamp(p, vec2<i32>(0), ddims - 1);
    }
    return textureLoad(dof_depth, dp, 0);
}

// Signed CoC radius in half-resolution pixels (+ far behind focus, - near in front).
fn dof_coc_half(d: f32) -> f32 {
    let view_z = clamp(dof_view_depth(d), 0.35, 1e5);
    let dioptre = select(1.0 / view_z, 0.0, d <= 1e-7);
    var raw = (dof_state.focus_d - dioptre) * dof_state.half_px_per_d;
// sf:HOUSE_CYCLES_PBR_ALL+
    // (`--house-cycles-pbr`) Inside an InteriorVolume keep near-field foreground (< 4.5 m)
    // razor-sharp at 4K (f/11 architectural focus) so lamps, vases, and sofa cushions never
    // smear out of focus.
    if (dof.cfg.w > 1.5 && raw < 0.0 && view_z < 4.5) {
        raw = 0.0;
    }
// sf:end
    let mag = min(max(abs(raw) - dof.cfg.y, 0.0), dof.cfg.x);
    return select(-mag, mag, raw >= 0.0);
}

// ---------------------------------------------------------------------------
// Pass 0: Center-Gaussian weighted 30th-percentile near-distance autofocus
//         (prevents sky from pulling focus behind near subjects).
// ---------------------------------------------------------------------------

var<workgroup> wg_af_d: array<f32, 64>;
var<workgroup> wg_af_w: array<f32, 64>;

@compute @workgroup_size(64)
fn dof_autofocus(@builtin(local_invocation_index) li: u32) {
    let ddims = vec2<i32>(textureDimensions(dof_depth));
    let gx = (f32(li % 8u) + 0.5) / 8.0 - 0.5;
    let gy = (f32(li / 8u) + 0.5) / 8.0 - 0.5;
    let uv = vec2<f32>(0.5 + gx * 0.44, 0.50 + gy * 0.42);
    let dp = clamp(vec2<i32>(uv * vec2<f32>(ddims)), vec2<i32>(0), ddims - 1);
    let d = textureLoad(dof_depth, dp, 0);
    let dioptre = select(1.0 / clamp(dof_view_depth(d), 0.35, 1e5), 0.0, d <= 1e-7);
    let r2 = gx * gx + gy * gy;
    let w = exp(-r2 / (2.0 * 0.28 * 0.28));
    wg_af_d[li] = dioptre;
    wg_af_w[li] = w;
    workgroupBarrier();

    if (li == 0u) {
        var total_w = 0.0;
        var geom_w = 0.0;
        for (var k = 0u; k < 64u; k = k + 1u) {
            total_w = total_w + wg_af_w[k];
            if (wg_af_d[k] > 1e-4) {
                geom_w = geom_w + wg_af_w[k];
            }
        }
        // Sort descending by dioptre (nearest subjects first, sky 0.0 D last).
        for (var a = 1u; a < 64u; a = a + 1u) {
            let kd = wg_af_d[a];
            let kw = wg_af_w[a];
            var b = a;
            while (b > 0u && wg_af_d[b - 1u] < kd) {
                wg_af_d[b] = wg_af_d[b - 1u];
                wg_af_w[b] = wg_af_w[b - 1u];
                b = b - 1u;
            }
            wg_af_d[b] = kd;
            wg_af_w[b] = kw;
        }
        var target_d = 0.0;
        if (dof.lens.w > 0.0) {
            target_d = dof.lens.w;
        } else if (geom_w > 0.15 * total_w) {
            // 30th-percentile distance (= 70th-percentile dioptre from infinity):
            // locks cleanly onto close subjects without sky pull, while ignoring tiny foreground slivers.
            let thresh = 0.30 * total_w;
            var acc = 0.0;
            target_d = wg_af_d[63u];
            for (var k = 0u; k < 64u; k = k + 1u) {
                acc = acc + wg_af_w[k];
                if (acc >= thresh) {
                    target_d = wg_af_d[k];
                    break;
                }
            }
        }
        let cut = skyu.taa.y < 0.5 || dof_state_rw.init < 0.5 || dof.lens.w > 0.0 || !(dof_state_rw.focus_d == dof_state_rw.focus_d);
        var focus_d = target_d;
        if (!cut) {
            let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
            focus_d = dof_state_rw.focus_d + (target_d - dof_state_rw.focus_d) * (1.0 - exp(-dt * DOF_FOCUS_RATE));
        }
        focus_d = clamp(focus_d, 0.0, 3.0);
        // Subtle distance-eased aperture: crisp mid/far street walk & drive, creamy close-up & foreground bokeh.
        let close_t = smoothstep(0.08, 0.35, focus_d);
        let night_boost = 1.0 + 0.15 * clamp(dof.cfg.z, 0.0, 1.0);
        let scale_y = dof.size.y / 1080.0;
// sf:ANAMORPHIC|OPTICS_PBR_ALL+
        let full_px_per_d = mix(7.2, 12.2, close_t) * night_boost * dof.lens.z * scale_y;
// sf:ANAMORPHIC|OPTICS_PBR_ALL-
        let full_px_per_d = mix(6.5, 11.0, close_t) * night_boost * dof.lens.z * scale_y;
// sf:end
        dof_state_rw.focus_d = focus_d;
        dof_state_rw.half_px_per_d = 0.5 * full_px_per_d;
        dof_state_rw.init = 1.0;
    }
}

// ---------------------------------------------------------------------------
// Pass 1: Half-res depth-aware CoC downsample + 8x8 tile max near/far CoC.
// ---------------------------------------------------------------------------

var<workgroup> wg_tile_near: array<f32, 64>;
var<workgroup> wg_tile_far: array<f32, 64>;

@compute @workgroup_size(8, 8)
fn dof_coc_down(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let hs = vec2<u32>(dof.half.xy);
    var local_near = 0.0;
    var local_far = 0.0;

    if (gid.x < hs.x && gid.y < hs.y) {
        let full_max = vec2<i32>(dof.size.xy) - vec2<i32>(1);
        let base = vec2<i32>(gid.xy) * 2;
        var cs: array<vec3<f32>, 4>;
        var ks: array<f32, 4>;
        var kf = -1e9;
        var kn = 1e9;
        for (var i = 0; i < 4; i = i + 1) {
            let p = min(base + vec2<i32>(i & 1, i >> 1), full_max);
            var c = textureLoad(dof_src, p, 0).rgb;
            if (any(c != c)) {
                c = vec3<f32>(0.0);
            }
            cs[i] = clamp(c, vec3<f32>(0.0), vec3<f32>(65000.0));
            let k = dof_coc_half(dof_depth_at(p));
            ks[i] = k;
            kf = max(kf, k);
            kn = min(kn, k);
        }
        var cf = vec3<f32>(0.0);
        var wf = 0.0;
        var cn = vec3<f32>(0.0);
        var wn = 0.0;
        let tolf = max(0.35, 0.25 * abs(kf));
        let toln = max(0.35, 0.25 * abs(kn));
        for (var i = 0; i < 4; i = i + 1) {
            let a = 1.0 - saturate(abs(ks[i] - kf) / tolf);
            let b = 1.0 - saturate(abs(ks[i] - kn) / toln);
            cf = cf + cs[i] * a;
            wf = wf + a;
            cn = cn + cs[i] * b;
            wn = wn + b;
        }
        let hq = vec2<i32>(gid.xy);
        textureStore(dof_prep_far_out, hq, vec4<f32>(cf / max(wf, 1e-6), kf));
        textureStore(dof_prep_near_out, hq, vec4<f32>(cn / max(wn, 1e-6), kn));
        local_near = max(-kn, 0.0);
        local_far = max(kf, 0.0);
    }

    wg_tile_near[li] = local_near;
    wg_tile_far[li] = local_far;
    workgroupBarrier();

    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (li < s) {
            wg_tile_near[li] = max(wg_tile_near[li], wg_tile_near[li + s]);
            wg_tile_far[li] = max(wg_tile_far[li], wg_tile_far[li + s]);
        }
        workgroupBarrier();
    }

    if (li == 0u) {
        let nt = vec2<u32>(dof.half.zw);
        if (wid.x < nt.x && wid.y < nt.y) {
            textureStore(dof_tiles_out, vec2<i32>(wid.xy), vec4<f32>(wg_tile_near[0], wg_tile_far[0], 0.0, 0.0));
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 2a: 3x3 tile dilation of near-CoC reach.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn dof_dilate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nt = vec2<i32>(dof.half.zw);
    if (i32(gid.x) >= nt.x || i32(gid.y) >= nt.y) {
        return;
    }
    let tc = vec2<i32>(gid.xy);
    var near_max = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let q = clamp(tc + vec2<i32>(dx, dy), vec2<i32>(0), nt - vec2<i32>(1));
            near_max = max(near_max, textureLoad(dof_tiles_in, q, 0).x);
        }
    }
    let own_far = textureLoad(dof_tiles_in, tc, 0).y;
    textureStore(dof_tiles_out, tc, vec4<f32>(near_max, own_far, 0.0, 0.0));
}

// ---------------------------------------------------------------------------
// Pass 2b: Half-res 16-tap rotated Vogel disc separated Near + Far gather
//          (proper foreground bleed over sharp background, zero background bleed).
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn dof_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hs = vec2<u32>(dof.half.xy);
    if (gid.x >= hs.x || gid.y >= hs.y) {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let hmax = vec2<i32>(hs) - vec2<i32>(1);
    let nt = vec2<i32>(dof.half.zw) - vec2<i32>(1);
    let tile = textureLoad(dof_tiles_in, min(q / 8, nt), 0).xy;
    let cf = textureLoad(dof_prep_far, q, 0);

    // Tile early-out when completely in focus.
    if (tile.x < DOF_TILE_EPS && tile.y < DOF_TILE_EPS) {
        textureStore(dof_far_out, q, vec4<f32>(cf.rgb, 0.0));
        textureStore(dof_near_out, q, vec4<f32>(0.0));
        return;
    }

    let is_fg_blur = cf.a < -DOF_TILE_EPS;
    let r_far = select(max(cf.a, 0.0), min(-cf.a, dof.cfg.x), is_fg_blur);
    let r_near = select(0.0, tile.x, tile.x >= DOF_TILE_EPS);
    let r_all = max(r_far, r_near);

    var far_rgb = cf.rgb;
    var far_valid = 0.0;
    var near_pm = vec4<f32>(0.0);

    if (r_all >= DOF_TILE_EPS) {
        let centre = vec2<f32>(q) + 0.5;
        // Static spatial IGN rotation: smooth bokeh with zero temporal flicker post-TAA.
        let base_ang = sky_ign(vec2<f32>(q)) * 6.2831853;
        var far_c = vec3<f32>(0.0);
        var far_w = 0.0;
        var near_c = vec3<f32>(0.0);
        var near_w = 0.0;
        let want_far = r_far >= DOF_TILE_EPS;
        let want_near = r_near >= DOF_TILE_EPS;

        for (var i = 0; i < DOF_TAPS; i = i + 1) {
            let fi = f32(i);
            let frac = sqrt((fi + 0.5) / f32(DOF_TAPS));
            let ang = base_ang + fi * DOF_GOLDEN_ANGLE;
// sf:ANAMORPHIC|OPTICS_PBR_ALL+
            // A 1.65x cylindrical anamorphic squeeze narrows both layers' horizontal pupil
            // footprint (0.606x) into authentic vertical oval bokeh while measuring reach in
            // original pupil coordinates so depth clipping and sampled-to-blur area stay exact.
            let dir = vec2<f32>(0.606 * cos(ang), sin(ang));
// sf:ANAMORPHIC|OPTICS_PBR_ALL-
            let dir = vec2<f32>(cos(ang), sin(ang));
// sf:end

            if (want_far) {
                let rr = frac * r_far;
                let tq = clamp(vec2<i32>(floor(centre + dir * rr)), vec2<i32>(0), hmax);
                let sf = textureLoad(dof_prep_far, tq, 0);
                if (is_fg_blur) {
                    // Reconstruct background visible through blurred foreground edge.
                    if (sf.a >= -DOF_TILE_EPS) {
                        far_c = far_c + sf.rgb;
                        far_w = far_w + 1.0;
                    }
                } else if (sf.a > DOF_TILE_EPS) {
                    // Far gather: min(tap_r, center_r) prevents sharp foreground haloing into far blur.
                    let reach = min(sf.a, r_far);
                    let cov = smoothstep(rr - 0.5, rr + 0.5, reach);
                    if (cov > 0.0) {
                        let w = cov / max(sf.a * sf.a, 0.25);
                        far_c = far_c + sf.rgb * w;
                        far_w = far_w + w;
                    }
                }
            }

            if (want_near) {
                let rr = frac * r_near;
                let tq = clamp(vec2<i32>(floor(centre + dir * rr)), vec2<i32>(0), hmax);
                let sn = textureLoad(dof_prep_near, tq, 0);
                let rn = -sn.a;
                if (rn >= DOF_TILE_EPS) {
                    // Near scatter-as-gather: foreground taps bleed cleanly over sharp background.
                    let cov = smoothstep(rr - 0.5, rr + 0.5, rn);
                    if (cov > 0.0) {
                        let w = cov / max(rn * rn, 0.25);
                        near_c = near_c + sn.rgb * w;
                        near_w = near_w + w;
                    }
                }
            }
        }

        if (far_w > 1e-6) {
            far_rgb = far_c / far_w;
            far_valid = 1.0;
        }
        if (near_w > 1e-6) {
            // Exact area-normalized coverage: each tap covers (pi * r_near^2 / N) / (pi * rn^2).
            let alpha = saturate(near_w * (r_near * r_near) / f32(DOF_TAPS));
            let near_rgb = near_c / near_w;
            near_pm = vec4<f32>(near_rgb * alpha, alpha);
        }
    }

    textureStore(dof_far_out, q, vec4<f32>(far_rgb, far_valid));
    textureStore(dof_near_out, q, near_pm);
}

// ---------------------------------------------------------------------------
// Pass 3: Full-res bilateral far upsample + premultiplied near overlay
//         with tile early-out and exact `.a` preservation.
// ---------------------------------------------------------------------------

fn dof_far_up(p: vec2<i32>, k: f32) -> vec4<f32> {
    let h = (vec2<f32>(p) + 0.5) * 0.5 - 0.5;
    let b = floor(h);
    let f = h - b;
    let hmax = vec2<i32>(dof.half.xy) - vec2<i32>(1);
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    var vsum = 0.0;
    let tol = 0.45 + 0.25 * abs(k);
    for (var i = 0; i < 4; i = i + 1) {
        let o = vec2<i32>(i & 1, i >> 1);
        let t = clamp(vec2<i32>(b) + o, vec2<i32>(0), hmax);
        let bw = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let kt = textureLoad(dof_prep_far, t, 0).a;
        let fl = textureLoad(dof_far_in, t, 0);
        let lw = bw * exp(-abs(kt - k) / tol) * max(fl.a, 0.01) + 1e-5 * bw;
        acc = acc + fl.rgb * lw;
        vsum = vsum + fl.a * lw;
        wsum = wsum + lw;
    }
    return vec4<f32>(acc / max(wsum, 1e-8), vsum / max(wsum, 1e-8));
}

fn dof_near_up(p: vec2<i32>) -> vec4<f32> {
    let h = (vec2<f32>(p) + 0.5) * 0.5 - 0.5;
    let b = floor(h);
    let f = h - b;
    let hmax = vec2<i32>(dof.half.xy) - vec2<i32>(1);
    var c = vec4<f32>(0.0);
    for (var i = 0; i < 4; i = i + 1) {
        let o = vec2<i32>(i & 1, i >> 1);
        let t = clamp(vec2<i32>(b) + o, vec2<i32>(0), hmax);
        let bw = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        c = c + textureLoad(dof_near_in, t, 0) * bw;
    }
    return c;
}

@compute @workgroup_size(8, 8)
fn dof_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fs = vec2<u32>(dof.size.xy);
    if (gid.x >= fs.x || gid.y >= fs.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let src_px = textureLoad(dof_src, p, 0);
    let nt = vec2<i32>(dof.half.zw) - vec2<i32>(1);
    let tile = textureLoad(dof_tiles_in, min(p / 16, nt), 0).xy;

    // Fast tile early-out when completely in focus (bit-exact passthrough).
    if (tile.x < DOF_TILE_EPS && tile.y < DOF_TILE_EPS) {
        textureStore(dof_out, p, src_px);
        return;
    }

    var sharp = max(src_px.rgb, vec3<f32>(0.0));
    if (any(sharp != sharp)) {
        sharp = vec3<f32>(0.0);
    }
    let k = dof_coc_half(dof_depth_at(p));
    var base = sharp;
    if (k > DOF_TILE_EPS) {
        let far_s = dof_far_up(p, k);
        let t_far = smoothstep(DOF_TILE_EPS, 0.75, k) * saturate(far_s.a);
        base = mix(sharp, far_s.rgb, t_far);
    } else if (k < -DOF_TILE_EPS) {
        // Under a blurred foreground edge, expose reconstructed background fill where near alpha feathers.
        let far_s = dof_far_up(p, k);
        let t_fill = smoothstep(DOF_TILE_EPS, 0.75, -k) * saturate(far_s.a);
        base = mix(sharp, far_s.rgb, t_fill);
    }

    var out_rgb = base;
    if (tile.x >= DOF_TILE_EPS) {
        let nl = dof_near_up(p);
        let na = saturate(nl.a);
        let n_rgb = nl.rgb * select(1.0, na / nl.a, nl.a > 1.0);
        out_rgb = base * (1.0 - na) + n_rgb;
    }
    textureStore(dof_out, p, vec4<f32>(max(out_rgb, vec3<f32>(0.0)), src_px.a));
}
