// (`--sea-near-fine`; water/near_fine.rs) The pyramid test again, at a finer level, for a sea
// patch near enough to keep the FFT running (`SN_NEAR_M`, the gate's distance).
// `hzb_occluded` (occlusion.wgsl) reads at most 2 x 2 texels, so one far pixel anywhere in a
// block much wider than the box keeps the box. Here the same screen rectangle is read with up to
// 8 x 8 texels. A box is dropped only when every texel that touches its rectangle is nearer than
// its nearest point, so the answer is as safe; the texels only reach less far past the rectangle.
// The pyramid is read through sn_levels / sn_dims / sn_depth (given by the module).

const SN_TEXELS: u32 = 8u;

// lo/hi/zmax: the box's eight corners in clip space over w (none at or behind the eye).
fn sn_rect_hidden(lo: vec2<f32>, hi: vec2<f32>, zmax: f32, screen: vec2<f32>) -> bool {
    if (zmax >= 1.0) {
        return false;
    }
    let lim = screen - vec2<f32>(1.0, 1.0);
    let p0 = clamp(vec2<f32>((lo.x * 0.5 + 0.5) * screen.x, (0.5 - hi.y * 0.5) * screen.y) - 0.5, vec2<f32>(0.0), lim);
    let p1 = clamp(vec2<f32>((hi.x * 0.5 + 0.5) * screen.x, (0.5 - lo.y * 0.5) * screen.y) + 0.5, vec2<f32>(0.0), lim);
    let a = vec2<u32>(floor(p0));
    let b = vec2<u32>(floor(p1));
    let top = sn_levels() - 1u;
    var level = 0u;
    loop {
        let sh = level + 1u;
        let n = (b >> vec2<u32>(sh, sh)) - (a >> vec2<u32>(sh, sh));
        if (level >= top || max(n.x, n.y) < SN_TEXELS) {
            break;
        }
        level = level + 1u;
    }
    let dims = sn_dims(level) - vec2<u32>(1u, 1u);
    let sh = level + 1u;
    let t0 = min(a >> vec2<u32>(sh, sh), dims);
    let t1 = min(b >> vec2<u32>(sh, sh), dims);
    var d = 1.0;
    for (var y = t0.y; y <= t1.y; y = y + 1u) {
        for (var x = t0.x; x <= t1.x; x = x + 1u) {
            d = min(d, sn_depth(vec2<u32>(x, y), level));
        }
    }
    return zmax < d * (1.0 - HZB_MARGIN);
}

// The corners as `hzb_occluded` takes them: a box that reaches the eye plane stays.
fn sn_box_hidden(mn: vec3<f32>, mx: vec3<f32>, view_proj: mat4x4<f32>, screen: vec2<f32>) -> bool {
    var lo = vec2<f32>(1e30, 1e30);
    var hi = vec2<f32>(-1e30, -1e30);
    var zmax = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let p = vec3<f32>(
            select(mn.x, mx.x, (k & 1u) != 0u),
            select(mn.y, mx.y, (k & 2u) != 0u),
            select(mn.z, mx.z, (k & 4u) != 0u),
        );
        let c = view_proj * vec4<f32>(p, 1.0);
        if (c.w <= 1e-4) {
            return false;
        }
        let ndc = c.xyz / c.w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        zmax = max(zmax, ndc.z);
    }
    return sn_rect_hidden(lo, hi, zmax, screen);
}
