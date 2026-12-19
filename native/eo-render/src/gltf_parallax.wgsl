// Use the transformed ORM chart for the ray. Reconstruct the screen
// displacement so UV0, UV1 and every independently transformed texture
// are evaluated at the same surface point, including coat and emission.
fn pom_gltf(record: u32, eye: vec3f, sun: vec3f) {
    let offset = materials[record].flags;
    if (offset == 0u) { return; }
    let desc = materials[record + offset];
    let m = mat2x2f(desc.base.xz, desc.base.yw);
    let second = desc.params.w == 1.;
    let st = m * select(pbr_uv, pbr_uv1, second) + desc.emissive.xy;
    // Trace in the addressed tile, reflecting derivatives on odd repeats.
    let wrap = desc.params.yz;
    if (any((wrap == vec2f(1.)) & (st != clamp(st, vec2f(0.), vec2f(1.))))) { return; }
    let flip = (wrap == vec2f(2.)) & (fract(st * .5) >= vec2f(.5));
    let dir = select(vec2f(1.), vec2f(-1.), flip);
    let dx = (m * select(pbr_dx, pbr_dx1, second)) * dir;
    let dy = (m * select(pbr_dy, pbr_dy1, second)) * dir;
    let uv = select(fract(st), 1. - fract(st), flip);
    let hit = pom_surface(pbr_maps, kit_sampler, i32(desc.params.x), 3u, uv, dx, dy,
                          pbr_px, pbr_py, eye, sun, desc.thin_absorption, true);
    if (all(hit == uv)) { return; }
    let delta = hit - uv;
    let shift = vec2f(delta.x * dy.y - delta.y * dy.x, delta.y * dx.x - delta.x * dx.y)
              / (dx.x * dy.y - dx.y * dy.x);
    pbr_uv += pbr_dx * shift.x + pbr_dy * shift.y;
    pbr_uv1 += pbr_dx1 * shift.x + pbr_dy1 * shift.y;
}
