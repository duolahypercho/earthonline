
// (`--thin-edges-keep-light`, thin_edges.rs) The bounce light for pixel `p` that no half-resolution
// sample round it fits: that of the sample nearest in depth, within `reach` metres, that faces the
// same side as `n`; with none on that side the nearest at all; w 0 with none in reach. Written a
// second time for the sun's shadow (`te_sunlit`).
fn te_bounce(p: vec2<i32>, vd: f32, n: vec3<f32>, reach: f32) -> RcSample {
    let fd = vec2<i32>(rc_view.size.zw);
    let hd = vec2<i32>(rc_view.size.xy);
    var best = vec2<i32>(-1);
    var cost = 1e9;
    for (var k = 0; k < 9; k++) {
        let q = clamp(p / 2 + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), hd - 1);
        let z = textureLoad(rc_gi_z, q, 0).r;
        let dz = abs(z - vd);
        if (z < 0.0 || dz > reach) {
            continue;
        }
        let gn = textureLoad(rc_gb_n, min(q * 2, fd - 1), 0);
        let c = dz + select(1e5, 0.0, gn.a >= 0.25 && dot(n, gn.xyz * 2.0 - 1.0) > 0.0);
        if (c < cost) {
            cost = c;
            best = q;
        }
    }
    if (best.x < 0) {
        return rc_value(vec4<f32>(0.0), 0.0);
    }
    return rc_value(textureLoad(rc_gi, best, 0), 1.0);
}
