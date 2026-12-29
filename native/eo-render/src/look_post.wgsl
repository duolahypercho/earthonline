// The image pipeline after the scene (src/render/post-chain.js, in its order):
// highlight shoulder on the tone mapper's input, three's ACES filmic with
// toneMappingExposure, sRGB encode, the display-referred grade (CSS-order
// saturate, power S-curve contrast pivoted on 0.5, brightness), the look's
// finish (density shoulder, split tone, vibrance, vignette) and the display
// dither. CPU reference: eo-look `tone::display`.
// Not here: GTAO, the post aerial-path and sun-veil stages, bloom, SMAA.

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var hdr: texture_2d<f32>;
// the bloom pyramid's result (added before the highlight shoulder, as
// post-chain.js adds its BloomNode), and the sky uniform it is switched by.
@group(0) @binding(2) var<uniform> skyu: Sky;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;
@group(0) @binding(4) var bloom_samp: sampler;

@vertex
fn post_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

/// (`--rcas`, `SF_RCAS`) standalone robust contrast-adaptive sharpen on range-compressed
/// exposed luminance before bloom & tone-map (compiled out when `SF_RCAS == false`).
/// Scale-adaptive & AA-mode-aware: boosts cleanly under upscaling (`< 1.0x`), keeps the
/// calibrated `0.707` at native `1.0x` TSR/TAA, moderates under crisp spatial `CMAA2`, uses
/// gentle micro-contrast sharpening under `MetalFX` (`P5_BIT_METALFX`, preventing double-sharpen
/// halos), and tapers smoothly toward `0.0` under supersampled SSAA (`1.0x..2.0x`).
fn post_rcas(p: vec2<i32>, c: vec3<f32>, e: f32) -> vec3<f32> {
    let rscale = clamp(look.cam_pos.w, 0.5, 2.0);
    let p5_bits = u32(look.fog_color.w + 0.5);
    let cmaa2_on = (p5_bits & 2048u) != 0u;
    let metalfx_on = (p5_bits & 4096u) != 0u;
    var sharp_gain: f32;
    if (metalfx_on) {
        sharp_gain = mix(0.38, 0.22, smoothstep(0.55, 1.0, rscale));
    } else if (cmaa2_on) {
        if (rscale <= 1.0) {
            sharp_gain = mix(0.75, 0.42, smoothstep(0.60, 1.0, rscale));
        } else {
            sharp_gain = 0.42 * (1.0 - smoothstep(1.02, 1.65, rscale));
        }
    } else if (rscale <= 1.0) {
        sharp_gain = mix(0.90, 0.70710678, smoothstep(0.60, 1.0, rscale));
    } else {
        sharp_gain = 0.70710678 * (1.0 - smoothstep(1.02, 1.85, rscale));
    }
    if (sharp_gain <= 1e-4) {
        return c;
    }
    let dims = vec2<i32>(textureDimensions(hdr));
    let lc0 = lk_luma(c) * e;
    let ec = lc0 / (1.0 + lc0);
    let o = array<vec2<i32>, 4>(vec2<i32>(0, -1), vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, 1));
    var mn4 = 1.0;
    var mx4 = 0.0;
    var gradient = vec2f(0.);
    var sum = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let v = max(textureLoad(hdr, clamp(p + o[k], vec2<i32>(0), dims - 1), 0).rgb, vec3<f32>(0.0));
        let l0 = lk_luma(v) * e;
        let l = select(l0 / (1.0 + l0), ec, l0 != l0);
        mn4 = min(mn4, l);
        mx4 = max(mx4, l);
        gradient += vec2f(o[k]) * l;
        sum = sum + l;
    }
    let mn = min(mn4, ec);
    let mx = max(mx4, ec);
    let hit_min = mn / max(4.0 * mx4, 1e-6);
    let hit_max = (1.0 - mx) / min(4.0 * mn4 - 4.0, -1e-6);
    let nz = 1.0 - 0.5 * clamp(abs(0.25 * sum - ec) / max(mx - mn, 1e-6), 0.0, 1.0);
    let gate = smoothstep(0.012, 0.05, (mx - mn) / max(mx, 1e-5))
        * edge_sharpen_weight(gradient, mx - mn);
    let lobe = max(-0.1875, min(max(-hit_min, hit_max), 0.0)) * sharp_gain * nz * gate;
    let ls = clamp((lobe * sum + ec) / (4.0 * lobe + 1.0), 0.0, 0.999);
    let resolved = edge_luma(hdr, p, dims, e, gradient, mn, mx, ec, ls);
    let ratio = (resolved / (1.0 - resolved)) / max(lc0, 1e-9);
    return c * select(1.0, clamp(ratio, 0.5, 2.0), lc0 > 1e-9);
}

@fragment
fn post_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(hdr));
    var c = textureLoad(hdr, vec2<i32>(pos.xy), 0).rgb;
    c = max(c, vec3<f32>(0.0));
    if (SF_RCAS && look.ao_params.z <= 9.5 && (u32(look.fog_color.w + 0.5) & 4u) != 0u) {
        c = post_rcas(vec2<i32>(pos.xy), c, max(look.key.w, 1e-6));
    }
    if (skyu.bloom.w > 0.) {
        c = c + skyu.bloom.w * max(textureSampleLevel(bloom_tex, bloom_samp, pos.xy / dims, 0.0).rgb, vec3<f32>(0.0)); // sky
    }
    if (AGX_ACTIVE && look.ao_params.z <= 9.5) {
        return finish_agx(c * look.key.w, pos.xy);
    }
    if (SF_AAA_BRDF && look.ao_params.z <= 9.5) {
        // Photographic coastal white-balance & tonal clarity:
        // - Daytime (`sun.y > 0.16`, fading cleanly out at golden hour so `07` stays golden):
        //   removes subtle khaki/olive wash from neutral stone, concrete & shadows for crisp coastal air.
        // - Nighttime (`night.z > 0.55`): preserves deep midnight-indigo sky/shadows & crisp 5500K
        //   cool-white LEDs against warm tungsten/amber without shifting everything toward muddy brown.
        let exp_l = lk_luma(c) * max(look.key.w, 0.05);
        let day_wb = smoothstep(0.14, 0.30, look.sun.y) * (1.0 - clamp(look.wx.x, 0.0, 1.0) * 0.6);
        if (day_wb > 0.001) {
            let shadow_m = 1.0 - smoothstep(0.08, 0.55, exp_l);
            let wb_clean = mix(vec3<f32>(0.992, 0.996, 1.032), vec3<f32>(0.945, 0.985, 1.095), shadow_m);
            c = c * mix(vec3<f32>(1.0), wb_clean, day_wb * 0.68);
        }
        let night_wb = smoothstep(0.55, 0.95, skyu.night.z) * (1.0 - smoothstep(-0.08, 0.02, look.sun.y));
        if (night_wb > 0.001) {
            let dark_m = 1.0 - smoothstep(0.04, 0.32, exp_l);
            let n_clean = mix(vec3<f32>(0.97, 0.99, 1.05), vec3<f32>(0.84, 0.94, 1.24), dark_m);
            c = c * mix(vec3<f32>(1.0), n_clean, night_wb * 0.72);
        }
    }
    // the camera look (look_camera.wgsl) in place of the filmic or the ACES-fit chain
    // (the playable house's source camera, `--blender-camera`, in place of both: `finish_color`)
    if (look.tone2.z > 0.5 && !finish_blender_camera()) {
        return finish_camera(c, pos);
    }
    return finish_color(c, pos, dims);
}
