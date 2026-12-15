// (`--lens-flare`, camera track) the lens's diffraction spikes from the frame's
// point sources. Composed into the camera model's post pass only with the
// switch (cine_post.rs `shader_source`; a stub `cam_spikes` stands in without
// it), after the meter's list (`cam_stars`, cine_camera.wgsl `cam_find_source`)
// and cine_post.rs's `CAM_FLARE_*` constants.

/// The spikes at `pos` (exposed scene units, added before the curve): for each
/// of the meter's sources (its centre, the spikes' intensity at the core, their
/// drawn length, its colour at unit luminance), six spikes along three axes
/// (a hexagonal aperture's three pairs of edges, turned `CAM_FLARE_ANGLE`), a
/// pixel wide at the core and fanning out (`CAM_FLARE_WIDTH`; their energy along a
/// unit of length kept as they widen), falling as (r0 / (r0 + r))^p; each colour
/// at its own wavelength's scale (`CAM_FLARE_DISPERSION`: the long red reaches
/// furthest, a spike's tip warms), tapered over the last 60 % of the drawn
/// length (it fades out, it is not cut). A source further than its length is
/// skipped at the cost of one test.
fn cam_spikes(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    // (`--anamorphic-lens`) Vintage 2x cylindrical anamorphic prime point-source optics:
    // chroma-preserving multi-coated horizontal streaks with outer-feather spectral dispersion,
    // compact short cross-glints, and filled translucent 1.90x vertical oval counter-ghosts
    // (zero hollow O-rings). Compiled out completely when `--no-anamorphic-lens` sets
    // `SF_CAM_ANAMORPHIC = false`.
    if (SF_CAM_ANAMORPHIC) {
        return cam_anam_prime_point(pos, dims);
    }
    let n = min(cam_stars.count, CAM_FLARE_SOURCES);
    if (n == 0u) {
        return vec3<f32>(0.0);
    }
    let px = dims.y / 1080.0;
    let r0 = CAM_FLARE_SPIKE.z;
    var acc = vec3<f32>(0.0);
    for (var i = 0u; i < n; i = i + 1u) {
        let a = cam_stars.s[2u * i];
        let d = pos - a.xy;
// sf:ANAMORPHIC_FLARE+
        // Use the same contrast-tested HDR glints and lamps as the normal
        // camera. Screen-space sources are already visibility tested.
        let reach = min(560.0, 6.5 * a.w / px);
        if (abs(d.x) > reach * px || abs(d.y) > 14.0 * px) { continue; }
        let col = cam_stars.s[2u * i + 1u].rgb;
        let flux = 0.32 * a.z / (1.0 + 0.25 * a.z);
        acc += anamorphic_streak(d / px, reach, col, flux);
// sf:ANAMORPHIC_FLARE-
        if (max(abs(d.x), abs(d.y)) > a.w + 2.0 * px) {
            continue;
        }
        var sp = vec3<f32>(0.0);
        for (var k = 0; k < 3; k = k + 1) {
            let ang = CAM_FLARE_ANGLE + f32(k) * 1.0471976;
            let dir = vec2<f32>(cos(ang), sin(ang));
            let along = abs(dot(d, dir)) / px;
            let across = abs(dot(d, vec2<f32>(-dir.y, dir.x))) / px;
            let w = CAM_FLARE_WIDTH.x + CAM_FLARE_WIDTH.y * along;
            let prof = exp(-(across * across) / (w * w)) / w;
            let r = vec3<f32>(along) / CAM_FLARE_DISPERSION;
            let f = pow(vec3<f32>(r0) / (vec3<f32>(r0) + r), vec3<f32>(CAM_FLARE_SPIKE.y)) / CAM_FLARE_DISPERSION;
            let taper = 1.0 - smoothstep(0.4, 1.0, along * px / max(a.w, 1e-3));
            sp = sp + f * (prof * taper);
        }
        acc = acc + cam_stars.s[2u * i + 1u].rgb * sp * a.z;
// sf:end
    }
    return select(acc, vec3<f32>(0.0), any(acc != acc));
}
