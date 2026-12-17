// building the hierarchical Z from the early pass's depth.
//
// Level 0 is half the depth target, padded to a power of two so every level
// is exactly half the one below it; each texel is the minimum (reverse Z: the
// farthest) depth of the 2 x 2 texels (or depth pixels, every MSAA sample)
// under it. Texels past the depth target's edge hold 1.0 ("no pixel"), which
// the minimum ignores, so the padding never makes a texel nearer than the
// pixels it covers.

struct HzbInfo {
    screen: vec4<f32>,
};

@group(0) @binding(1) var hzb_out: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var<uniform> hzb_info: HzbInfo;

#ifdef_single
@group(0) @binding(0) var hzb_depth: texture_depth_2d;

@compute @workgroup_size(8, 8)
fn hzb_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hzb_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let sd = min(textureDimensions(hzb_depth), vec2<u32>(max(hzb_info.screen.xy, vec2<f32>(1.0))));
    var m = 1.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let q = gid.xy * 2u + vec2<u32>(k & 1u, k >> 1u);
        if (q.x < sd.x && q.y < sd.y) {
            m = min(m, textureLoad(hzb_depth, q, 0));
        }
    }
    textureStore(hzb_out, gid.xy, vec4<f32>(m, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn hzb_first4(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let dims = textureDimensions(hzb_out);
    var m = 1.0;
    if (gid.x < dims.x && gid.y < dims.y) {
        let sd = min(textureDimensions(hzb_depth), vec2<u32>(max(hzb_info.screen.xy, vec2<f32>(1.0))));
        for (var k = 0u; k < 4u; k = k + 1u) {
            let q = gid.xy * 2u + vec2<u32>(k & 1u, k >> 1u);
            if (q.x < sd.x && q.y < sd.y) {
                m = min(m, textureLoad(hzb_depth, q, 0));
            }
        }
        textureStore(hzb_out, gid.xy, vec4<f32>(m, 0.0, 0.0, 0.0));
    }
    hzb_chain(lid.xy, wid.xy, m);
}
#endif_single

#ifdef_msaa
@group(0) @binding(2) var hzb_depth_ms: texture_depth_multisampled_2d;

@compute @workgroup_size(8, 8)
fn hzb_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hzb_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let sd = min(textureDimensions(hzb_depth_ms), vec2<u32>(max(hzb_info.screen.xy, vec2<f32>(1.0))));
    let n = textureNumSamples(hzb_depth_ms);
    var m = 1.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let q = gid.xy * 2u + vec2<u32>(k & 1u, k >> 1u);
        if (q.x < sd.x && q.y < sd.y) {
            for (var s = 0u; s < n; s = s + 1u) {
                m = min(m, textureLoad(hzb_depth_ms, q, i32(s)));
            }
        }
    }
    textureStore(hzb_out, gid.xy, vec4<f32>(m, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn hzb_first4(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let dims = textureDimensions(hzb_out);
    var m = 1.0;
    if (gid.x < dims.x && gid.y < dims.y) {
        let sd = min(textureDimensions(hzb_depth_ms), vec2<u32>(max(hzb_info.screen.xy, vec2<f32>(1.0))));
        let n = textureNumSamples(hzb_depth_ms);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let q = gid.xy * 2u + vec2<u32>(k & 1u, k >> 1u);
            if (q.x < sd.x && q.y < sd.y) {
                for (var s = 0u; s < n; s = s + 1u) {
                    m = min(m, textureLoad(hzb_depth_ms, q, i32(s)));
                }
            }
        }
        textureStore(hzb_out, gid.xy, vec4<f32>(m, 0.0, 0.0, 0.0));
    }
    hzb_chain(lid.xy, wid.xy, m);
}
#endif_msaa

@group(0) @binding(3) var hzb_src: texture_2d<f32>;

// Up to four levels a dispatch (`hzb_first4`, `hzb_down4`): the workgroup's 8 x 8
// texels of its first level, then 4 x 4, 2 x 2 and 1 x 1 of the next three from
// workgroup memory (the same minimum of the same texels as one dispatch a level).
// Outputs past the last level are a 1 x 1 stand-in.
@group(0) @binding(5) var hzb_out1: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var hzb_out2: texture_storage_2d<r32float, write>;
@group(0) @binding(7) var hzb_out3: texture_storage_2d<r32float, write>;
var<workgroup> hzb_s0: array<f32, 64>;
var<workgroup> hzb_s1: array<f32, 16>;
var<workgroup> hzb_s2: array<f32, 4>;

fn hzb_chain(lid: vec2<u32>, wid: vec2<u32>, m0: f32) {
    hzb_s0[lid.y * 8u + lid.x] = m0;
    workgroupBarrier();
    if (lid.x < 4u && lid.y < 4u) {
        let i = lid.y * 16u + lid.x * 2u;
        let m = min(min(hzb_s0[i], hzb_s0[i + 1u]), min(hzb_s0[i + 8u], hzb_s0[i + 9u]));
        hzb_s1[lid.y * 4u + lid.x] = m;
        let q = wid * 4u + lid;
        let d = textureDimensions(hzb_out1);
        if (q.x < d.x && q.y < d.y) {
            textureStore(hzb_out1, q, vec4<f32>(m, 0.0, 0.0, 0.0));
        }
    }
    workgroupBarrier();
    if (lid.x < 2u && lid.y < 2u) {
        let i = lid.y * 8u + lid.x * 2u;
        let m = min(min(hzb_s1[i], hzb_s1[i + 1u]), min(hzb_s1[i + 4u], hzb_s1[i + 5u]));
        hzb_s2[lid.y * 2u + lid.x] = m;
        let q = wid * 2u + lid;
        let d = textureDimensions(hzb_out2);
        if (q.x < d.x && q.y < d.y) {
            textureStore(hzb_out2, q, vec4<f32>(m, 0.0, 0.0, 0.0));
        }
    }
    workgroupBarrier();
    if (lid.x == 0u && lid.y == 0u) {
        let m = min(min(hzb_s2[0], hzb_s2[1]), min(hzb_s2[2], hzb_s2[3]));
        let d = textureDimensions(hzb_out3);
        if (wid.x < d.x && wid.y < d.y) {
            textureStore(hzb_out3, wid, vec4<f32>(m, 0.0, 0.0, 0.0));
        }
    }
}

@compute @workgroup_size(8, 8)
fn hzb_down4(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let dims = textureDimensions(hzb_out);
    var m = 1.0;
    if (gid.x < dims.x && gid.y < dims.y) {
        let p = gid.xy * 2u;
        m = min(
            min(textureLoad(hzb_src, p, 0).r, textureLoad(hzb_src, p + vec2<u32>(1u, 0u), 0).r),
            min(textureLoad(hzb_src, p + vec2<u32>(0u, 1u), 0).r, textureLoad(hzb_src, p + vec2<u32>(1u, 1u), 0).r),
        );
        textureStore(hzb_out, gid.xy, vec4<f32>(m, 0.0, 0.0, 0.0));
    }
    hzb_chain(lid.xy, wid.xy, m);
}

@compute @workgroup_size(8, 8)
fn hzb_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hzb_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = gid.xy * 2u;
    let m = min(
        min(textureLoad(hzb_src, p, 0).r, textureLoad(hzb_src, p + vec2<u32>(1u, 0u), 0).r),
        min(textureLoad(hzb_src, p + vec2<u32>(0u, 1u), 0).r, textureLoad(hzb_src, p + vec2<u32>(1u, 1u), 0).r),
    );
    textureStore(hzb_out, gid.xy, vec4<f32>(m, 0.0, 0.0, 0.0));
}
