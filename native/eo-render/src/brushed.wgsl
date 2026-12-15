// Across-grain tangent and GGX anisotropy for this fragment. Set only by
// explicitly brushed opaque surfaces, read by the existing shared lighting.
var<private> brushed_lobe: vec4f;

fn brushed_tag(lane: f32) -> bool {
    return lane <= -256. && lane >= -261.;
}

// Two independently filtered scales of surface variation. Interpolation in material
// space keeps the slope continuous as a highlight crosses a cell boundary.
fn brushed_band(p: vec2f) -> f32 {
    let cell = bitcast<vec2u>(vec2i(floor(p)));
    let k = cell.x + 65537u * cell.y;
    let t = smoothstep(vec2f(0.), vec2f(1.), fract(p));
    return mix(mix(sky_hash1(k), sky_hash1(k + 1u), t.x),
               mix(sky_hash1(k + 65537u), sky_hash1(k + 65538u), t.x), t.y) - 0.5;
}

// p is in metres (across, along). Use a fixed phase at all distances.
// Fade at two pixels per cell. Subpixel marks remain in the anisotropic
// distribution, never as a per-frame dither or a second reflection ray.
fn brushed_finish(s: ptr<function, Surface>, p: vec2f, footprint: f32, axis: vec3f) {
    let metal = saturate((*s).metal);
    let weight = metal * smoothstep(0.05, 0.30, metal);
    let projected = axis - (*s).n * dot((*s).n, axis);
    let len2 = dot(projected, projected);
    if (weight <= 0. || len2 < 1e-6 || (*s).alpha < 0.95) { return; }
    let t = projected * inverseSqrt(len2);
    brushed_lobe = vec4f(t, 0.34 * weight);
    if (footprint >= 0.020) { return; }
    // Wiping polishes exposed steel but leaves dull patches of residue.
    // Keep this separate from corrosion, which needs a susceptible substrate
    // and exposure in finish_layer. Avoid recoating paint or polished chrome.
    let wipe_uv = vec2f(16. * p.x + 4. * p.y, 26. * p.y - 7. * p.x);
    let wipe = brushed_band(wipe_uv);
    let satin = smoothstep(0.13, 0.29, (*s).rough) * (1. - smoothstep(0.48, 0.68, (*s).rough));
    let handling = satin * weight * (1. - smoothstep(0.009, 0.020, footprint));
    // Keep the finer mill lines in their own frequency range. Fade them
    // from four pixels per 10 mm cell to two, before they alias.
    var stroke = 0.;
    if (footprint < 0.005) {
        stroke = brushed_band(p * vec2f(100., 9.) + vec2f(0.6 * wipe, 0.)) *
                 (1. - smoothstep(0.0025, 0.005, footprint));
    }
    let mark = weight * stroke;
    let film = 0.72 * wipe + 0.39 * stroke;
    let residue = smoothstep(0.025, 0.48, film);
    let polished = max(0.15, (*s).rough * 0.815);
    let local_rough = polished + 0.086 * residue + 0.020 * wipe;
    (*s).rough = clamp(mix((*s).rough, local_rough, handling) + mark * 0.038, 0.04, 1.);
    // Only the heaviest deposits tint the surface at close range. Elsewhere
    // the visible marks come from how sharply the environment is reflected.
    let stain = smoothstep(0.085, 0.36, film) * handling * (1. - smoothstep(0.0045, 0.0075, footprint));
    (*s).albedo *= (1. + 0.055 * mark) * (vec3f(1.) - vec3f(0.105, 0.136, 0.17) * stain);
    (*s).n = normalize((*s).n + t * (0.0075 * mark));
}

fn brushed_local(s: ptr<function, Surface>, local: vec3f, footprint: f32, normal: vec3f, up: vec3f, right: vec3f) {
    // Horizontal marks on upright sheets. The long coordinate only modulates
    // the stroke, so round sections do not need a cylindrical seam.
    let top = abs(dot(normal, up)) > 0.9;
    let axis = select(up, right, top);
    let p = select(vec2f(local.y, local.x + local.z), local.xz, top);
    brushed_finish(s, p, footprint, axis - normal * dot(normal, axis));
}
