// Lead-coated copper with a dull grey weathering layer, distinct from
// the adjoining gold leaf. Thomasen & Searls (1997), sec. 5.4.1,
// doi:10.2495/STR970331. Coverage and lobe widths are estimates. The
// survey describes exposure-related wear, not current BRDF measurements.
fn cladding_plane(h: u32, t: vec2f) -> f32 {
    let a = mix(sky_hash1(h), sky_hash1(h + 1u), t.x);
    let b = mix(sky_hash1(h + 65537u), sky_hash1(h + 65538u), t.x);
    return mix(a, b, t.y);
}

fn cladding_weather(world: vec3f) -> f32 {
    // Sample in space so no projection pole or section boundary can
    // interrupt the weathering. Rotate the field away from building axes.
    let p = (world - 2. * dot(world, vec3f(2., 3., 1.)) * vec3f(2., 3., 1.) / 14.) / 4.3;
    let cell = bitcast<vec3u>(vec3i(floor(p)));
    let t = smoothstep(vec3f(0.), vec3f(1.), fract(p));
    let h = cell.x + cell.y * 65537u + cell.z * 2654435761u;
    return mix(cladding_plane(h, t.xy), cladding_plane(h + 2654435761u, t.xy), t.z);
}

// The registry finish is the dull end of the range. Intact coated sheet
// shows a broader, less saturated specular response than nearby gilding.
// Rain drains down the convex shell. It wets the finish without introducing
// horizontal pond normals or pavement ripples into the upper panels.
fn cladding_response(base: vec2f, weather: f32, up: f32, rain: f32) -> vec2f {
    let intact = 1. - smoothstep(0.28, 0.93, weather);
    let metal = mix(base.y, 0.64, intact);
    let dry = mix(base.x, 0.44, intact);
    let wet = clamp(rain, 0., 1.) * (0.28 + 0.52 * smoothstep(0.45, 0.90, up));
    return vec2f(mix(dry, min(dry, 0.35), wet), metal);
}
