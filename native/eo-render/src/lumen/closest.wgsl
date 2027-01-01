// Earth reversed-Z depth is 1 at the near plane and 0 at infinity.
// Use the closest sample for screen intersection, independently of the
// earlier farthest-depth pyramid used for conservative occlusion culling.
@group(0) @binding(0) var frame_depth: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> extent: vec2u;
@group(0) @binding(3) var src: texture_2d<f32>;
@group(0) @binding(4) var history: texture_storage_2d<r32float, write>;

// Each invocation owns one closest-depth texel and the corresponding
// full-resolution history pixels. Reduce while the samples are in registers.
// The hierarchy is padded, history is not, and the active view can be smaller
// than either allocation. Write sky outside the view to discard stale depth.
@compute @workgroup_size(8, 8)
fn save_depth(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= textureDimensions(dst))) { return; }
    let size = textureDimensions(history);
    let base = gid.xy * 2u;
    var nearest = 0.;
    if (all(base < size)) {
        for (var j = 0u; j < 4u; j++) {
            let xy = base + vec2u(j & 1u, j >> 1u);
            if (all(xy < size)) {
                var z = 0.;
                if (all(xy < extent)) { z = textureLoad(frame_depth, xy, 0); }
                textureStore(history, xy, vec4f(z));
                nearest = max(nearest, z);
            }
        }
    }
    textureStore(dst, gid.xy, vec4f(nearest));
}

@compute @workgroup_size(8, 8)
fn reduce_depth(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= textureDimensions(dst))) { return; }
    let size = textureDimensions(src);
    let base = gid.xy * 2u;
    var z = 0.;
    for (var j = 0u; j < 4u; j++) {
        let xy = base + vec2u(j & 1u, j >> 1u);
        if (all(xy < size)) { z = max(z, textureLoad(src, xy, 0).x); }
    }
    textureStore(dst, gid.xy, vec4f(z));
}
