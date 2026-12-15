// Lightweight Dual-Kawase 1/4-resolution backdrop blur for frosted glass UI panels.
// Downsample: 5-tap center-weighted tent (4 * center + 4 diagonal corners) / 8.
// Upsample: 8-tap tent filter (4 cardinal * 1 + 4 diagonal * 2) / 12.

struct BlurUniform {
    // (texel_x * offset, texel_y * offset, 0, 0)
    step: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BlurUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_tri(@builtin(vertex_index) i: u32) -> VsOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VsOut;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

// The preview and subsequent blur levels hold encoded SDR. Only the first
// read of a linear window or capture needs to cross that boundary.
fn preview_color(rgb: vec3<f32>) -> vec3<f32> {
    if (u.step.z < 0.5) { return rgb; }
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_down(i: VsOut) -> @location(0) vec4<f32> {
    let d = u.step.xy;
    var sum = textureSampleLevel(src_tex, samp, i.uv, 0.0).rgb * 4.0;
    sum += textureSampleLevel(src_tex, samp, i.uv - d, 0.0).rgb;
    sum += textureSampleLevel(src_tex, samp, i.uv + d, 0.0).rgb;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(d.x, -d.y), 0.0).rgb;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(-d.x, d.y), 0.0).rgb;
    return vec4<f32>(preview_color(sum * 0.125), 1.0);
}

@fragment
fn fs_up(i: VsOut) -> @location(0) vec4<f32> {
    let d = u.step.xy;
    var sum = textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(-d.x * 2.0, 0.0), 0.0).rgb;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(d.x * 2.0, 0.0), 0.0).rgb;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(0.0, -d.y * 2.0), 0.0).rgb;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(0.0, d.y * 2.0), 0.0).rgb;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(-d.x, -d.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(d.x, -d.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(-d.x, d.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(src_tex, samp, i.uv + vec2<f32>(d.x, d.y), 0.0).rgb * 2.0;
    return vec4<f32>(sum * (1.0 / 12.0), 1.0);
}

@fragment
fn fs_copy(i: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(preview_color(textureSampleLevel(src_tex, samp, i.uv, 0.0).rgb), 1.0);
}
