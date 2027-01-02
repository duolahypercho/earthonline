// Every weighted sample accepted by rc_upsample_restir also meets its
// nearest-surface test. Coverage is geometric even when all taps are black.
fn rdi_edge_covered(p: vec2i, vd: f32, n: vec3f) -> bool {
    let hd = vec2i(rdi.size.xy);
    let tol = 2. * (0.05 * vd + 0.08);
    for (var k = 0; k < 4; k++) {
        let q = min(p / 2 + vec2i(k & 1, k >> 1), hd - 1);
        let fp = q * 2;
        let gn = textureLoad(rdi_gb_n, fp, 0);
        if (gn.a < 0.25 || gn.a >= 0.85) { continue; }
        let d = textureLoad(rdi_depth, fp, 0);
        if (d <= 0.) { continue; }
        let z = dot(rdi_pos_from_depth(fp, d), look.cam_fwd.xyz);
        if (z > 0. && abs(z - vd) <= tol && dot(n, normalize(gn.xyz * 2. - 1.)) > 0.5) {
            return true;
        }
    }
    return false;
}

fn rdi_edge_sample(p: vec2i) -> vec4f {
    let gn = textureLoad(rdi_gb_n, p, 0);
    if (gn.a < 0.25 || gn.a >= 0.85) { return vec4f(0.); }
    let d = textureLoad(rdi_depth, p, 0);
    if (d <= 0.) { return vec4f(0.); }
    let rel = rdi_pos_from_depth(p, d);
    let vd = dot(rel, look.cam_fwd.xyz);
    let n = normalize(gn.xyz * 2. - 1.);
    if (vd <= 0. || rdi_edge_covered(p, vd, n)) { return vec4f(0.); }
    let response = textureLoad(rdi_gb_b, p, 0).rgb;
    if (!any(response > vec3f(0.))) { return vec4f(0.); }

    // This surface was absent from the initial workgroup's bounds. Reuse
    // the split draw's complete roster route, including the live light
    // count, room and storey exclusions, and at most two visibility rays.
    let s = RdiSurface(rel + rdi.cam_pos_valid.xyz, n, length(rel), 1., true);
    let draw = rdi_split_draw(s, RDI_TILE_MAX_LIGHTS + 1u, vec2u(p));
    let rgb = rdi_split_light(s, draw).visible;
    let peak = max(rgb.x, max(rgb.y, rgb.z));
    return vec4f(rgb * (65504. / max(65504., peak)), 1.);
}

fn rdi_edge_samples(hp: vec2i) {
    if (any(textureDimensions(rdi_rad_out) < rdi.size.zw)) { return; }
    let fd = vec2i(rdi.size.zw);
    let first = hp * 2;
    // The existing dispatch rounds down, except for a one-pixel axis.
    // Its final lane owns the trailing row, column and corner as well.
    let end = select(first + 2, fd, hp == vec2i(rdi.size.xy) - 1);
    for (var y = first.y; y < end.y; y++) {
        for (var x = first.x; x < end.x; x++) {
            let p = vec2i(x, y);
            if (all(p == first)) { continue; }
            let q = p / 2 + (p % vec2i(2)) * ((fd + 1) / 2);
            textureStore(rdi_rad_out, q, rdi_edge_sample(p));
        }
    }
}
