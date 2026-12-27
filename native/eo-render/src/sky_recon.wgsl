// the volume's full-resolution reconstruction (appended to look_common.wgsl).
// The volume pass traces one pixel of each 2 x 2 block a frame (the block's
// pixels in turn: (0,0), (1,1), (1,0), (0,1)), at that pixel's own position, not
// the block's corner. This pass rebuilds every full-resolution pixel from:
//  * its fresh sample, when it is the pixel traced this frame;
//  * its own history (last frame's reconstruction at the same world point:
//    the sky by direction, the ground by depth), clamped to the range of the
//    four nearest traced samples so a moved cloud does not leave a ghost;
//  * a depth-aware blend of the four nearest traced samples, where the
//    history is missing (a cut, a disocclusion, the edge of the screen).
// Every pixel is traced every fourth frame and keeps its own value between, so
// the clouds come out at full resolution (crisp rims, near clouds sharp) for the
// cost of a quarter-resolution trace, and the march's grain averages out.
// Output: radiance (rgb) and transmittance (a), the view distance (-1 - the
// share of the sun's disc that gets through, over the sky), as the volume pass.

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var rc_depth: texture_depth_2d;
@group(0) @binding(3) var rc_vol: texture_2d<f32>;
@group(0) @binding(4) var rc_volz: texture_2d<f32>;
@group(0) @binding(5) var rc_prev: texture_2d<f32>;
@group(0) @binding(6) var rc_prevz: texture_2d<f32>;
@group(0) @binding(7) var rc_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var rc_zout: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var rc_lin: sampler;

/// The block pixel the volume pass traces this frame (sky.rs `trace_offset`, the same order).
fn rc_offset(frame: u32) -> vec2<i32> {
    var offs = array<vec2<i32>, 4>(vec2<i32>(0, 0), vec2<i32>(1, 1), vec2<i32>(1, 0), vec2<i32>(0, 1));
    return offs[frame % 4u];
}

@compute @workgroup_size(8, 8)
fn rc_main(@builtin(global_invocation_id) gid: vec3<u32>) {
// sf:DRS-
    let od = vec2<i32>(textureDimensions(rc_out));
    let p = vec2<i32>(gid.xy);
    if (p.x >= od.x || p.y >= od.y) {
        return;
    }
    let dd = vec2<i32>(textureDimensions(rc_depth));
// sf:DRS+
    let od_alloc = vec2<i32>(textureDimensions(rc_out));
    let od = select(od_alloc, clamp(max(vec2<i32>(skyu.drs.xy), vec2<i32>(1)), vec2<i32>(1), od_alloc), skyu.drs.x > 0.5);
    let p = vec2<i32>(gid.xy);
    if (p.x >= od.x || p.y >= od.y) {
        return;
    }
    let dd_alloc = vec2<i32>(textureDimensions(rc_depth));
    let dd = select(dd_alloc, clamp(max(vec2<i32>(skyu.drs.xy), vec2<i32>(1)), vec2<i32>(1), dd_alloc), skyu.drs.x > 0.5);
// sf:end
    let pd = min(p, dd - 1);
    let d = textureLoad(rc_depth, pd, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(od);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let fp = look.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let dir = normalize(fp.xyz / fp.w);
    var dist = 1e9;
    if (d > 0.0) {
        let w = look.inv_view_proj * vec4<f32>(ndc, d, 1.0);
        dist = length(w.xyz / w.w);
        dist = max(dist, 1e-9 / d / max(dot(dir, look.cam_fwd.xyz), 1e-3));
    }
    let eye = look.cam_pos.xyz;
    dist = sky_air_end(eye.y, dir.y, dist);
    let geo = dist < 1e8;

    // The four nearest traced samples (the volume texels round this pixel), by depth.
// sf:DRS-
    let vd = vec2<i32>(textureDimensions(rc_vol));
// sf:DRS+
    let vd_alloc = vec2<i32>(textureDimensions(rc_vol));
    let vd = select(vd_alloc, clamp(max(od / 2, vec2<i32>(1)), vec2<i32>(1), vd_alloc), skyu.drs.x > 0.5);
// sf:end
    let hv = (vec2<f32>(p) + 0.5) * vec2<f32>(vd) / vec2<f32>(od) - 0.5;
    let b = vec2<i32>(floor(hv));
    let f = fract(hv);
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    var lo = vec4<f32>(1e9);
    var hi = vec4<f32>(-1e9);
    var nbox = 0.0;
    var disc = 0.0;
    var dn = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(b + o, vec2<i32>(0), vd - 1);
        let bw = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let z = textureLoad(rc_volz, q, 0).r;
        var dw = 0.001;
        let s = textureLoad(rc_vol, q, 0);
        if (!geo) {
            dw = select(0.001, 1.0, z < 0.0);
            if (skyu.cirrus.z > 2.5 && z > 120000.0 && s.a < 0.05) {
                dw = max(dw, 0.5);
            }
        } else if (z >= 0.0) {
            dw = exp(-abs(z - dist) / (0.04 * dist + 0.5)) + 0.001;
            // and only within a factor of 2 of the pixel's own depth, as in sky_resolve, so a tower
            // 3-5 km off does not take the land 10+ km behind it
            if (dist > 3000.0 && z > 3000.0 && ((z < 2.0 * dist && dist < 2.0 * z) || (skyu.cirrus.z > 2.5 && dist > 25000.0 && z > 25000.0))) {
                dw = max(dw, 0.5);
            }
        } else if (skyu.cirrus.z > 2.5 && dist > 120000.0 && s.a < 0.05) {
            dw = max(dw, 0.5);
        }
        let w = (bw + 0.05) * dw;
        acc = acc + s * w;
        wsum = wsum + w;
        if (dw > 0.05) {
            lo = min(lo, s);
            hi = max(hi, s);
            nbox = nbox + 1.0;
        }
        if (z < 0.0) {
            disc = disc + clamp(-z - 1.0, 0.0, 1.0);
            dn = dn + 1.0;
        }
    }
    var spatial = acc / max(wsum, 1e-6);
    if (any(spatial != spatial)) {
        spatial = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // This pixel's own fresh sample.
    let off = rc_offset(skyu.flags.y);
    let fresh = all((p % 2) == off);
    let vc_on = sky_vol_clouds_on(skyu.cirrus);
    var cur = spatial;
    var own_s = spatial;
    let edge = smoothstep(0.02, 0.15, 1.0 - spatial.a) * (1.0 - smoothstep(0.5, 0.85, 1.0 - spatial.a));
    if (fresh) {
        own_s = textureLoad(rc_vol, clamp(p / 2, vec2<i32>(0), vd - 1), 0);
        // `--volumetric-clouds` preserves razor-crisp native 1080p fluid billows & wispy edges
        // on every traced pixel, plus zero-ringing contrast refinement bounded inside `[lo, hi]`.
        let cs_on = skyu.cirrus.z > 2.5;
        let blend = select(mix(0.5, 0.8, edge), select(mix(0.02, 0.10, edge), mix(0.012, 0.06, edge), cs_on), vc_on);
        // (`taa.x` 2: a fast clock) the new samples are filtered over space
        cur = mix(own_s, spatial, select(blend, 0.85, skyu.taa.x > 1.5));
        if (vc_on && skyu.taa.x <= 1.5 && nbox > 1.5 && (1.0 - spatial.a) > 0.02) {
            let crisp = own_s + (own_s - spatial) * select(0.16, 0.19, cs_on);
            cur = clamp(mix(cur, crisp, 0.85), lo, hi);
        }
    }

    var res = cur;
    if (skyu.taa.y > 0.5) {
        let wp = select(eye + dir * 1e5, eye + dir * min(dist, select(dist, 1e5, skyu.cirrus.z > 2.5)), geo);
        let pc = skyu.prev_vp * vec4<f32>(wp, 1.0);
        if (pc.w > 1e-3) {
            let puv = vec2<f32>(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
            if (all(puv >= vec2<f32>(0.0)) && all(puv <= vec2<f32>(1.0))) {
// sf:DRS-
                let hd = vec2<i32>(textureDimensions(rc_prevz));
                let hz = textureLoad(rc_prevz, clamp(vec2<i32>(puv * vec2<f32>(hd)), vec2<i32>(0), hd - 1), 0).r;
                var same = select((hz < 0.0), (hz >= 0.0) && (abs(hz - dist) < 0.05 * dist + 1.0), geo);
                if (skyu.cirrus.z > 2.5 && !same) {
                    // Near an elevated sea horizon (`eye.y > 500 m`), grazing sea distance
                    // `eye.y / (-dir.y)` swings >5% per sub-pixel jitter and crosses `dir.y = -1e-4`
                    // between frames; keep temporal history locked across far-horizon (>25 km) sea/sky.
                    if (geo && hz > 25000.0 && dist > 25000.0) {
                        same = true;
                    } else if ((geo && dist > 120000.0 && hz < 0.0) || (!geo && hz > 120000.0)) {
                        same = true;
                    }
                }
                if (same) {
                    var h = textureSampleLevel(rc_prev, rc_lin, puv, 0.0);
// sf:DRS+
                let hd_alloc = vec2<i32>(textureDimensions(rc_prevz));
                let hd = select(hd_alloc, clamp(max(vec2<i32>(skyu.drs.zw), vec2<i32>(1)), vec2<i32>(1), hd_alloc), skyu.drs.z > 0.5);
                let hz = textureLoad(rc_prevz, clamp(vec2<i32>(puv * vec2<f32>(hd)), vec2<i32>(0), hd - 1), 0).r;
                let same = select((hz < 0.0), (hz >= 0.0) && (abs(hz - dist) < 0.05 * dist + 1.0), geo);
                if (same) {
                    var h = textureSampleLevel(rc_prev, rc_lin, drs_clamp_uv(puv, vec2<f32>(hd), vec2<f32>(hd_alloc)), 0.0);
// sf:end
                    if (all(h == h)) {
                        let h_raw = h;
                        // how far the history moved on screen (pixels): a still view keeps
                        // averaging its samples instead of being pulled back to this frame's noisy
                        // neighbourhood every frame (that clamp is what left the rims' grain).
                        // (this frame's sub-pixel jitter taken out: the rays are jittered, `prev_vp` is not)
                        let mv = puv - uv + vec2<f32>(skyu.jitter.x * 0.5, -skyu.jitter.y * 0.5);
                        let mv_px = length(mv * vec2<f32>(od));
                        let still = 1.0 - smoothstep(0.15, 0.6, mv_px);
                        if (vc_on && fresh && still < 0.99) {
                            // Under fast pans, gently blend fresh edge pixels toward spatial to suppress
                            // 1-frame blue-noise shimmer while keeping still frames razor-sharp 1080p.
                            let move_blend = mix(mix(0.24, 0.42, edge), mix(0.06, 0.18, edge), still);
                            cur = mix(own_s, spatial, select(move_blend, max(move_blend, 0.85), skyu.taa.x > 1.5));
                        }
                        if (nbox > 0.0) {
                            // The traced samples' range, widened a little (the march's grain); wider
                            // on a still view, tighter during camera motion so cloud silhouettes never trail.
                            let m_lo = select(0.15, 0.05, vc_on);
                            let m_rel = select(0.02, 0.01, vc_on);
                            let m = mix(m_lo, 0.5, still) * (hi - lo) + mix(m_rel, 0.06, still) * abs(hi);
                            h = clamp(h, lo - m, hi + m);
                        }
                        // A pixel is traced every fourth frame: its fresh sample weighs as one of
                        // the samples it has had since the cut (`taa.y` frames), then 0.2 (clouds:
                        // 0.08 on a still view, ~24 samples).
                        let n = max(skyu.taa.y / 4.0, 1.0);
                        // Under `--volumetric-clouds`:
                        //  * Still frames keep non-fresh pixels locked at 0.008 so full-res 1080p rims stay crisp.
                        //  * Panning frames accelerate both non-fresh (`0.34..0.54`) and fresh (`0.38`) convergence
                        //    and reject cloud-edge alpha disocclusions to eliminate 2x2 checkerboard ghosting.
                        let fast = smoothstep(2.0, 8.0, mv_px);
                        let vc_stale = mix(mix(0.34, 0.54, fast), 0.008, still);
                        let stale_a = select(0.06, vc_stale, vc_on);
                        let fresh_move = select(0.2, mix(0.38, 0.52, fast), vc_on);
                        var a = select(stale_a, max(mix(fresh_move, 0.08, still), 1.0 / (n + 1.0)), fresh);
                        if (vc_on && still < 0.7) {
                            let alpha_jump = smoothstep(0.18, 0.45, abs(h.a - spatial.a)) * (1.0 - still);
                            a = max(a, alpha_jump * 0.72);
                        }
                        res = mix(h, cur, a);
                        // (`taa.x` 2: a fast clock) the shapes hardly move in a frame, the light on
                        // them does: keep the history and scale its colour by the change in the
                        // light, the new samples' mean over the history's round the pixel (nine of
                        // each, 8 px apart, so one noisy march does not set it)
                        if (skyu.taa.x > 1.5) {
                            var now = vec3<f32>(0.0);
                            var then = vec3<f32>(0.0);
                            for (var k = 0; k < 9; k = k + 1) {
                                let o = vec2<i32>(k % 3 - 1, k / 3 - 1);
                                now = now + textureLoad(rc_vol, clamp(p / 2 + o * 4, vec2<i32>(0), vd - 1), 0).rgb;
                                then = then + textureSampleLevel(rc_prev, rc_lin, puv + vec2<f32>(o * 8) / vec2<f32>(od), 0.0).rgb;
                            }
                            let light = clamp((now + vec3<f32>(1e-6)) / (then + vec3<f32>(1e-6)), vec3<f32>(0.7), vec3<f32>(1.4));
                            var kept = vec4<f32>(h_raw.rgb * light, h_raw.a);
                            if (nbox > 0.0) {
                                let wide = hi - lo + 0.1 * abs(hi);
                                kept = clamp(kept, lo - wide, hi + wide);
                            }
                            res = mix(kept, cur, select(0.04, 0.2, fresh));
                        }
                    }
                }
            }
        }
    }
    if (any(res != res) || any(abs(res) > vec4<f32>(1e5))) {
        res = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    // (`--cloud-sculpt`) Thin full-resolution geometry (bridge cables, lattice bars, poles, spires)
    // whose 4 half-res volume texels all hit sky (`nbox < 0.5`) must not write sky radiance at
    // `z = dist` (which prevents `sky_resolve.wgsl::rs_volume` from falling back to exact analytical
    // aerial fog and halos thin sunset cables in bright sky). Mark sentinel `z = 0.0` so sky pixels
    // ignore it (`z >= 0`) while `rs_volume` sees `agree < 0.05` and calls `rs_fallback_fog`.
    let thin_miss = skyu.cirrus.z > 2.5 && geo && nbox < 0.5 && dist > 3.0;
    textureStore(rc_out, p, select(max(res, vec4<f32>(0.0)), vec4<f32>(0.0, 0.0, 0.0, 1.0), thin_miss));
    let tdisc = select(0.0, disc / max(dn, 1.0), dn > 0.0);
    textureStore(rc_zout, p, vec4<f32>(select(select(-1.0 - tdisc, dist, geo), 0.0, thin_miss)));
}
