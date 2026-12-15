// MetalFX Temporal Scaler input preparation pass (`--metalfx`; metalfx.rs).
// Composed after `look::look_common_source()` (`Look`, `Sky`, `SKY_SEA_Y`, `sky_air_end`).
//
// Converts Earth Online's `sky-velocity` (`Rg16Float`, carrying `cur_uv - prev_uv` for dynamic
// geometry, `2000 + reactive * 1000` for water/rain reactive masks, and `VEL_NONE = 65000` for
// static city/sky pixels) + reverse-Z `Depth32Float` into Apple `MTLFXTemporalScaler`'s exact
// per-pixel inputs at active render resolution (`0..active_w x 0..active_h`):
// - `@location(0)` (`Rg16Float`): pixel-space motion vectors pointing current -> previous
//   (`prev_px - cur_px`, matching `motionVectorScaleX = 1.0, motionVectorScaleY = 1.0`).
// - `@location(1)` (`R8Unorm`): per-pixel reactive mask in `[0.0, 1.0]` for water/rain pixels.

struct MetalFxPrepUniform {
    // x: active_w, y: active_h, z: 1.0 / active_w, w: 1.0 / active_h
    active_dims: vec4<f32>,
    // x: flags (bit 0 = reset frame -> zero motion vectors), y/z/w: unused
    cfg: vec4<u32>,
};

@group(0) @binding(0) var<uniform> mfx: MetalFxPrepUniform;
@group(0) @binding(1) var<uniform> look: Look;
@group(0) @binding(2) var<uniform> skyu: Sky;
@group(0) @binding(3) var mfx_depth: texture_depth_2d;
@group(0) @binding(4) var mfx_vel: texture_2d<f32>;

struct MetalFxPrepOut {
    @location(0) motion: vec4<f32>,
    @location(1) reactive: vec4<f32>,
};

@vertex
fn mfx_prep_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn mfx_prep_fs(@builtin(position) pos: vec4<f32>) -> MetalFxPrepOut {
    let p_raw = vec2<i32>(pos.xy);
    let d_max = max(vec2<i32>(textureDimensions(mfx_depth)) - vec2<i32>(1), vec2<i32>(0));
    let v_max = max(vec2<i32>(textureDimensions(mfx_vel)) - vec2<i32>(1), vec2<i32>(0));
    let p_d = clamp(p_raw, vec2<i32>(0), d_max);
    let p_v = clamp(p_raw, vec2<i32>(0), v_max);

    let raw_v = textureLoad(mfx_vel, p_v, 0).xy;
    let raw_ok = (raw_v.x == raw_v.x) && (raw_v.y == raw_v.y) && (abs(raw_v.x) < 1e20) && (abs(raw_v.y) < 1e20);

    var mv_px = vec2<f32>(0.0);
    var reactive = 0.0;

    if (raw_ok && raw_v.x > 1000.0 && raw_v.x < 60000.0) {
        reactive = clamp((raw_v.x - 2000.0) * 0.001, 0.0, 1.0);
    }

    if ((mfx.cfg.x & 1u) == 0u) {
        if (raw_ok && abs(raw_v.x) <= 1000.0) {
            // Dynamic object wrote unjittered `cur_uv - prev_uv`; MetalFX expects `prev_px - cur_px`.
            mv_px = -raw_v * mfx.active_dims.xy;
        } else {
            // Static geometry, sky, or water/rain: reconstruct world offset from reverse-Z depth
            // (matching `sky_resolve.wgsl`: far-land `1e-9 / d / fwd_cos` and sea surface `sky_air_end`),
            // then project through unjittered `skyu.vp` and `skyu.prev_vp` in full `f32` precision.
            let uv = pos.xy * mfx.active_dims.zw;
            let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
            let d = textureLoad(mfx_depth, p_d, 0);
            var rel = vec3<f32>(0.0);
            var dist = -1.0;
            var rel_ok = false;

            if (d > 0.0) {
                let w = look.inv_view_proj * vec4<f32>(ndc, d, 1.0);
                if (abs(w.w) > 1e-6) {
                    rel = w.xyz / w.w;
                    dist = length(rel);
                    if (dist > 1e-5) {
                        let dir = rel / dist;
                        let fwd_cos = max(dot(dir, look.cam_fwd.xyz), 1e-3);
                        let far_d = 1e-9 / d / fwd_cos;
                        if (far_d > dist) {
                            dist = far_d;
                            rel = dir * far_d;
                        }
                        rel_ok = true;
                    }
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
                let ray = normalize(rel);
                let sea_t = sky_air_end(skyu.eye.y, ray.y, 1e9);
                if (sea_t < 1e8 && (dist < 0.0 || sea_t < dist)) {
                    rel = ray * sea_t;
                }
                let world = skyu.eye.xyz + rel;
                let cc = skyu.vp * vec4<f32>(world, 1.0);
                let pc = skyu.prev_vp * vec4<f32>(world, 1.0);
                if (cc.w > 1e-4 && pc.w > 1e-4) {
                    let cur_uv = vec2<f32>(cc.x / cc.w * 0.5 + 0.5, 0.5 - cc.y / cc.w * 0.5);
                    let prev_uv = vec2<f32>(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
                    mv_px = (prev_uv - cur_uv) * mfx.active_dims.xy;
                }
            }
        }
    }

    let mv_ok = (mv_px.x == mv_px.x) && (mv_px.y == mv_px.y) && (abs(mv_px.x) < 1e20) && (abs(mv_px.y) < 1e20);
    let mv_safe = select(vec2<f32>(0.0), clamp(mv_px, vec2<f32>(-65000.0), vec2<f32>(65000.0)), mv_ok);
    let reactive_safe = select(0.0, clamp(reactive, 0.0, 1.0), reactive == reactive);

    return MetalFxPrepOut(
        vec4<f32>(mv_safe, 0.0, 1.0),
        vec4<f32>(reactive_safe, 0.0, 0.0, 1.0),
    );
}
