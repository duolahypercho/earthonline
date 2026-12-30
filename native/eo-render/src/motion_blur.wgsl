// Per-pixel camera & object motion blur (`--motion-blur` / `--no-motion-blur`; motion_blur.rs).
// Composed after look_common_source() (`Look`, `Sky`, `sky_ign`).
// Runs on the non-history post-resolve HDR target, after DoF and strictly before
// bloom, tone mapping, and HUD.
//
// 3-pass McGuire/Guertin tile-based velocity reconstruction:
// - Pass 1 (`mb_vel_tile`, 16x16 tiles): reconstruct screen velocity (`mb_vel` if < 1000,
//   else unjittered camera motion from `depth` + `skyu.vp`/`skyu.prev_vp`, 180 deg shutter
//   0.25 each side, clamped to `MB_MAX_PX = 20 px` at 1080p, zeroed on camera cuts `skyu.taa.y < 0.5`),
//   pack per-pixel velocity into `r32uint` (`pack2x16float`) and reduce tile max velocity.
// - Pass 2 (`mb_neighbor_max`): 3x3 tile neighborhood dominant velocity max.
// - Pass 3 (`mb_blur`): full-res HDR reconstruction with lossless `< 0.5 px` tile early-out,
//   symmetric IGN-jittered 9-tap (`high`) / 13-tap (`hyper`) depth-aware gather, and exact
//   `.a` preservation (for downstream `--cine-camera` distance/sky detection).

struct MotionBlurUniform {
    // x: full W, y: full H, z: 1/W, w: 1/H
    size: vec4<f32>,
    // x: tiles W, y: tiles H, z: shutter_scale (0.5 = 180 deg), w: max_blur_px (20 * H / 1080)
    tiles: vec4<f32>,
    // x: tap count (9 or 13), y: near_m, z: far_m, w: 2 under `--blur-even`, else 1
    cfg: vec4<f32>,
};

const MB_MIN_SPEED_PX: f32 = 0.5;
const MB_VEL_NONE: f32 = 1000.0;
// (`--blur-even`) the most samples a side of one direction
const MB_EVEN_SIDE: i32 = 48;

@group(0) @binding(0) var<uniform> mb: MotionBlurUniform;
@group(0) @binding(1) var<uniform> look: Look;
@group(0) @binding(2) var<uniform> skyu: Sky;
@group(0) @binding(3) var mb_depth: texture_depth_2d;
@group(0) @binding(4) var mb_vel: texture_2d<f32>;
@group(0) @binding(5) var mb_vel_px_out: texture_storage_2d<r32uint, write>;
@group(0) @binding(6) var mb_tile_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(7) var mb_tile_in: texture_2d<f32>;
@group(0) @binding(8) var mb_src: texture_2d<f32>;
@group(0) @binding(9) var mb_vel_px_in: texture_2d<u32>;
@group(0) @binding(10) var mb_out: texture_storage_2d<rgba16float, write>;

// Map native output pixel coordinate to a possibly TAAU-scaled texture dimension.
fn mb_map_coord(p: vec2<i32>, tdims: vec2<i32>) -> vec2<i32> {
    let fdims = vec2<i32>(mb.size.xy);
    if (tdims.x != fdims.x || tdims.y != fdims.y) {
        let uv = (vec2<f32>(p) + 0.5) * mb.size.zw;
        return clamp(vec2<i32>(uv * vec2<f32>(tdims)), vec2<i32>(0), tdims - vec2<i32>(1));
    }
    return clamp(p, vec2<i32>(0), tdims - vec2<i32>(1));
}

// Reversed-Z depth -> positive linear view depth (metres).
fn mb_view_depth(p: vec2<i32>) -> f32 {
    let ddims = vec2<i32>(textureDimensions(mb_depth));
    let d = textureLoad(mb_depth, mb_map_coord(p, ddims), 0);
    let n = mb.cfg.y;
    let f = mb.cfg.z;
    if (d <= 1e-7) {
        return f;
    }
    return n * f / max(d * (f - n) + n, 1e-6);
}

// ---------------------------------------------------------------------------
// Pass 1: Per-pixel velocity reconstruction + 16x16 tile max reduction.
// ---------------------------------------------------------------------------

var<workgroup> wg_mb_vel: array<vec2<f32>, 256>;

@compute @workgroup_size(16, 16)
fn mb_vel_tile(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let fs = vec2<u32>(mb.size.xy);
    var v_px = vec2<f32>(0.0);

    if (gid.x < fs.x && gid.y < fs.y) {
        let p = vec2<i32>(gid.xy);
        // 1 where the speed is a moving thing's own (the velocity pass wrote it), not the camera's on still ground.
        var own = 0u;
        // Zero motion blur on camera cuts / teleports / first frame.
        if (skyu.taa.y >= 0.5) {
            // The picture blurred here is resolved over the jitter; this frame's depth and speeds are not. A
            // silhouette pixel holds some of the nearer surface, so it takes the nearest of its 3 x 3 (closest-depth
            // dilation): without it a driven car's edge got the road's speed and was smeared out as scraps.
            var near = p;
            var near_z = mb_view_depth(p);
            for (var k = 0; k < 9; k = k + 1) {
                let q = clamp(p + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), vec2<i32>(fs) - vec2<i32>(1));
                let z = mb_view_depth(q);
                if (z < near_z) {
                    near_z = z;
                    near = q;
                }
            }
// sf:DRS-
            let vdims = vec2<i32>(textureDimensions(mb_vel));
// sf:DRS+
            let vdims_alloc = vec2<i32>(textureDimensions(mb_vel));
            let vdims = select(vdims_alloc, clamp(max(vec2<i32>(skyu.drs.xy), vec2<i32>(1)), vec2<i32>(1), vdims_alloc), skyu.drs.x > 0.5);
// sf:end
// sf:FOLIAGE_VEL+
            let raw_t = textureLoad(mb_vel, mb_map_coord(near, vdims), 0);
            let raw_v = select(raw_t.xy, vec2<f32>(2.0 * MB_VEL_NONE), raw_t.z > 0.5);
// sf:FOLIAGE_VEL-
            let raw_v = textureLoad(mb_vel, mb_map_coord(near, vdims), 0).xy;
// sf:end
            if (abs(raw_v.x) < MB_VEL_NONE && raw_v.x == raw_v.x && raw_v.y == raw_v.y) {
                // Moving agent/object screen velocity (already unjittered cur_uv - prev_uv).
                v_px = raw_v * mb.size.xy * mb.tiles.z;
                own = 1u;
            } else {
                // Static world point: unjittered camera motion from depth + skyu.vp / skyu.prev_vp.
                let uv = (vec2<f32>(near) + 0.5) * mb.size.zw;
                let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
                let ddims = vec2<i32>(textureDimensions(mb_depth));
                let d = textureLoad(mb_depth, mb_map_coord(near, ddims), 0);
                var rel = vec3<f32>(0.0);
                var rel_ok = false;
                if (d > 0.0) {
                    let w = look.inv_view_proj * vec4<f32>(ndc, d, 1.0);
                    if (abs(w.w) > 1e-6) {
                        rel = w.xyz / w.w;
                        rel_ok = true;
                    }
                } else {
                    let w = look.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
                    if (abs(w.w) > 1e-6) {
                        let rw = w.xyz / w.w;
                        let rlen = length(rw);
                        if (rlen > 1e-6) {
                            rel = (rw / rlen) * 1e5;
                            rel_ok = true;
                        }
                    }
                }
                if (rel_ok) {
                    let world = skyu.eye.xyz + rel;
                    let cc = skyu.vp * vec4<f32>(world, 1.0);
                    let pc = skyu.prev_vp * vec4<f32>(world, 1.0);
                    if (cc.w > 1e-4 && pc.w > 1e-4) {
                        let cur_uv = vec2<f32>(cc.x / cc.w * 0.5 + 0.5, 0.5 - cc.y / cc.w * 0.5);
                        let prev_uv = vec2<f32>(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
                        v_px = (cur_uv - prev_uv) * mb.size.xy * mb.tiles.z;
                    }
                }
            }
            if (any(v_px != v_px)) {
                v_px = vec2<f32>(0.0);
            }
            let len = length(v_px);
            if (len > mb.tiles.w) {
                v_px = v_px * (mb.tiles.w / len);
            }
        }
        // `own` rides in the last bit of the x speed (a half float: under 0.1 percent of it).
        v_px.x = unpack2x16float((pack2x16float(vec2<f32>(v_px.x, 0.0)) & 0xfffeu) | own).x;
        textureStore(mb_vel_px_out, p, vec4<u32>(pack2x16float(v_px), 0u, 0u, 0u));
    }

    wg_mb_vel[li] = v_px;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li < s) {
            let a = wg_mb_vel[li];
            let b = wg_mb_vel[li + s];
            if (dot(b, b) > dot(a, a)) {
                wg_mb_vel[li] = b;
            }
        }
        workgroupBarrier();
    }

    if (li == 0u) {
        let nt = vec2<u32>(mb.tiles.xy);
        if (wid.x < nt.x && wid.y < nt.y) {
            textureStore(mb_tile_out, vec2<i32>(wid.xy), vec4<f32>(wg_mb_vel[0], 0.0, 0.0));
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 2: 3x3 tile neighborhood dominant velocity max.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn mb_neighbor_max(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nt = vec2<i32>(mb.tiles.xy);
    if (i32(gid.x) >= nt.x || i32(gid.y) >= nt.y) {
        return;
    }
    let tc = vec2<i32>(gid.xy);
    var best = vec2<f32>(0.0);
    var best_l2 = 0.0;
    // (`--blur-even`) as many tiles as the longest streak reaches, so that none stops at a tile edge
    var reach = 1;
    if (mb.cfg.w > 1.5) {
        reach = clamp(i32(ceil(mb.tiles.w / 16.0)), 1, 4);
    }
    for (var dy = -reach; dy <= reach; dy = dy + 1) {
        for (var dx = -reach; dx <= reach; dx = dx + 1) {
            let q = clamp(tc + vec2<i32>(dx, dy), vec2<i32>(0), nt - vec2<i32>(1));
            let v = textureLoad(mb_tile_in, q, 0).xy;
            let l2 = dot(v, v);
            if (l2 > best_l2) {
                best = v;
                best_l2 = l2;
            }
        }
    }
    textureStore(mb_tile_out, tc, vec4<f32>(best, 0.0, 0.0));
}

// ---------------------------------------------------------------------------
// Pass 3: Depth-aware McGuire/Guertin symmetric motion blur reconstruction.
// ---------------------------------------------------------------------------

// Returns 1 when `z_a` is in front of `z_b` (smaller linear metres), 0 when behind.
fn mb_soft_depth(z_a: f32, z_b: f32) -> f32 {
    let extent = max(0.15, 0.06 * min(z_a, z_b));
    return clamp(1.0 - (z_a - z_b) / extent, 0.0, 1.0);
}

fn mb_cone(dist: f32, speed: f32) -> f32 {
    if (speed < MB_MIN_SPEED_PX) {
        return 0.0;
    }
    return clamp(1.0 - dist / speed, 0.0, 1.0);
}

fn mb_cylinder(dist: f32, speed: f32) -> f32 {
    if (speed < MB_MIN_SPEED_PX) {
        return 0.0;
    }
    return 1.0 - smoothstep(0.95 * speed, 1.05 * speed, dist);
}

// (`--blur-even`) How far a motion of `v` runs along `off`: 1 within 18 degrees, 0 past 45.
fn mb_along(v: vec2<f32>, off: vec2<f32>) -> f32 {
    let n = length(v) * length(off);
    if (n < 1e-6) {
        return 0.0;
    }
    return smoothstep(0.707, 0.95, abs(dot(v, off)) / n);
}

// (`--blur-even`) One sample at `off` px from `p`: its colour times its weight, and the weight.
// A sample smears onto `p` only if it moves along the line to `p`; `p`'s own motion gathers only
// on its own line (`own`). So a streak has one direction, and what another thing does beside a
// pixel (a leg, a blade in the wind) does not smear it sideways.
fn mb_tap(p: vec2<i32>, off: vec2<f32>, z_x: f32, center_speed: f32, full_max: vec2<i32>, own: bool) -> vec4<f32> {
    let q = clamp(vec2<i32>(round(vec2<f32>(p) + off)), vec2<i32>(0), full_max);
    let dist = length(vec2<f32>(q - p));
    if (dist < 0.5) {
        return vec4<f32>(0.0);
    }
    let y_rgb = max(textureLoad(mb_src, q, 0).rgb, vec3<f32>(0.0));
    if (any(y_rgb != y_rgb)) {
        return vec4<f32>(0.0);
    }
    let y_v = unpack2x16float(textureLoad(mb_vel_px_in, q, 0).r);
    let y_speed = length(y_v);
    let z_y = mb_view_depth(q);
    let along = mb_along(y_v, off);
    var alpha = mb_soft_depth(z_y, z_x) * mb_cone(dist, y_speed) * along;
    if (own) {
        alpha = alpha + mb_soft_depth(z_x, z_y) * mb_cone(dist, center_speed)
            + 2.0 * mb_cylinder(dist, y_speed) * mb_cylinder(dist, center_speed) * along;
    }
    return vec4<f32>(y_rgb * alpha, alpha);
}

// (`--blur-even`) About one sample a pixel along the tile's direction, and along the pixel's
// own where it goes another way: stratified, so the noise is at most one step and no sample
// column stands alone.
fn mb_even(p: vec2<i32>, center_rgb: vec3<f32>, center_v: vec2<f32>, tile_v: vec2<f32>, z_x: f32, jitter: f32, full_max: vec2<i32>) -> vec3<f32> {
    let center_speed = length(center_v);
    let tile_speed = length(tile_v);
    let n = clamp(i32(ceil(max(tile_speed, center_speed))), 4, MB_EVEN_SIDE);
    let apart = center_speed >= MB_MIN_SPEED_PX
        && (abs(dot(center_v, tile_v)) < 0.97 * center_speed * tile_speed || center_speed < 0.7 * tile_speed);
    let dirs = select(1, 2, apart);
    var wsum = f32(n * dirs) * 0.5 / max(center_speed, 1.0);
    var acc = center_rgb * wsum;
    // at a sample a pixel or closer the jitter only dithers the streak: it is kept for sparser ones
    let shake = select(0.0, jitter, max(tile_speed, center_speed) > f32(n) + 0.5);
    for (var i = 0; i < n; i = i + 1) {
        let frac = (f32(i) + 0.5 + shake) / f32(n);
        for (var k = 0; k < dirs; k = k + 1) {
            let v = select(tile_v, center_v, k == 1);
            let own = k == 1 || !apart;
            let a = mb_tap(p, v * frac, z_x, center_speed, full_max, own);
            let b = mb_tap(p, -v * frac, z_x, center_speed, full_max, own);
            acc = acc + a.rgb + b.rgb;
            wsum = wsum + a.a + b.a;
        }
    }
    return max(acc / max(wsum, 1e-6), vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8)
fn mb_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fs = vec2<u32>(mb.size.xy);
    if (gid.x >= fs.x || gid.y >= fs.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let src_px = textureLoad(mb_src, p, 0);
    let nt = vec2<i32>(mb.tiles.xy) - vec2<i32>(1);
    let tile_v = textureLoad(mb_tile_in, min(p / 16, nt), 0).xy;

    // Fast lossless early-out when tile is static (< 0.5 px motion).
    if (dot(tile_v, tile_v) < MB_MIN_SPEED_PX * MB_MIN_SPEED_PX) {
        textureStore(mb_out, p, src_px);
        return;
    }

    let full_max = vec2<i32>(fs) - vec2<i32>(1);
    let center_bits = textureLoad(mb_vel_px_in, p, 0).r;
    let center_v = unpack2x16float(center_bits);
    let center_speed = length(center_v);
    let center_own = (center_bits & 1u) != 0u;
    let z_x = mb_view_depth(p);

    let total_taps = clamp(i32(mb.cfg.x + 0.5), 5, 17);
    // Fast pixels take up to 14 a side, so samples stay about 1.5 px apart over the longest way (20 px at
    // 1080p). Wider steps let the jitter show: at 5 px a checker along a shadow's edge on the road under a
    // followed car, at 2.5 px dots where leaves pass a bright sky, whose gaps a sample met or missed.
    let fastest = max(length(tile_v), center_speed);
    let half_taps = max(max(total_taps / 2, 2), min(i32(ceil(fastest / 1.5)), 14));

    var center_rgb = max(src_px.rgb, vec3<f32>(0.0));
    if (any(center_rgb != center_rgb)) {
        center_rgb = vec3<f32>(0.0);
    }
    // Scale-invariant center weight so 9-tap (high) and 13-tap (hyper) match blur density.
    var wsum = f32(half_taps) * 0.5 / max(center_speed, 1.0);
    var acc = center_rgb * wsum;

    // Interleaved gradient noise jitter along the shutter vector.
    let phase = f32(skyu.flags.y & 15u) * 5.588238;
    let jitter = sky_ign(vec2<f32>(p) + vec2<f32>(phase)) - 0.5;
    if (mb.cfg.w > 1.5) {
        textureStore(mb_out, p, vec4<f32>(mb_even(p, center_rgb, center_v, tile_v, z_x, jitter, full_max), src_px.a));
        return;
    }
    let inv_half = 1.0 / f32(half_taps);

    for (var i = 1; i <= half_taps; i = i + 1) {
        // Dual-direction sampling (Guertin 2014): alternate tile dominant velocity and pixel velocity.
        let use_center = ((i & 1) == 0) && center_speed >= MB_MIN_SPEED_PX;
        let dir_v = select(tile_v, center_v, use_center);
        let frac = clamp((f32(i) - 0.5 + jitter) * inv_half, 0.05, 1.0);

        for (var side = -1; side <= 1; side = side + 2) {
            let off = dir_v * (f32(side) * frac);
            let q = clamp(vec2<i32>(round(vec2<f32>(p) + off)), vec2<i32>(0), full_max);
            let dist = length(vec2<f32>(q - p));
            if (dist < 0.5) {
                continue;
            }
            var y_rgb = max(textureLoad(mb_src, q, 0).rgb, vec3<f32>(0.0));
            if (any(y_rgb != y_rgb)) {
                continue;
            }
            let y_bits = textureLoad(mb_vel_px_in, q, 0).r;
            let y_v = unpack2x16float(y_bits);
            let y_speed = length(y_v);
            let y_own = (y_bits & 1u) != 0u;
            // A car the camera follows stands in the picture: it takes nothing from the ground streaming past
            // it, and the ground takes none of its colour. A quarter of the pixel's speed marks "followed".
            if (center_own && center_speed < MB_MIN_SPEED_PX && !y_own) {
                continue;
            }
            if (!center_own && y_own && y_speed < 0.25 * center_speed) {
                continue;
            }
            let z_y = mb_view_depth(q);

            // Soft depth comparison:
            // - b = 1 when tap y is in front of center x (moving foreground blurs over static bg).
            // - f = 1 when center x is in front of tap y (static fg pole rejects moving bg behind it).
            let b = mb_soft_depth(z_y, z_x);
            let f = mb_soft_depth(z_x, z_y);
            let alpha = b * mb_cone(dist, y_speed)
                + f * mb_cone(dist, center_speed)
                + 2.0 * mb_cylinder(dist, y_speed) * mb_cylinder(dist, center_speed);
            if (alpha > 1e-5) {
                acc = acc + y_rgb * alpha;
                wsum = wsum + alpha;
            }
        }
    }

    let out_rgb = max(acc / max(wsum, 1e-6), vec3<f32>(0.0));
    textureStore(mb_out, p, vec4<f32>(out_rgb, src_px.a));
}
