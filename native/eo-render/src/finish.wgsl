// One perceptual roughness / metalness convention for cooked maps, scalar finishes
// and ray hits. ORM is linear. The importer has already baked glTF multipliers.
fn finish_bounds(rm: vec2f) -> vec2f {
    return clamp(rm, vec2f(0.04, 0.), vec2f(1.));
}

fn finish_orm(orm: vec4f, base: vec2f, flatten: f32) -> vec2f {
    return finish_bounds(vec2f(mix(orm.g, base.x, saturate(flatten)), orm.b));
}

// Kit ORM alpha is 255 even for a black finish. A zero layer has not landed.
// Identity glTF multipliers are invalid as a fallback for an unknown surface.
fn finish_streamed(orm: vec4f, base: vec2f, flatten: f32, mapped: bool) -> vec2f {
    let fallback = select(finish_bounds(base), vec2f(0.65, 0.), mapped && all(base == vec2f(1.)));
    return select(fallback, finish_orm(orm, base, flatten), orm.a > 0.5);
}

// Only a dielectric roof needs the dry mineral floor. Keep the scan's
// roughness on conductors, including upward-facing cladding and trim.
fn finish_roof_roughness(rough: f32, metal: f32, minimum: f32) -> f32 {
    return select(max(rough, minimum), rough, metal >= 0.25);
}

const FINISH_IRON: f32 = -1.;
const FINISH_PAINTED_STEEL: f32 = -2.;
const FINISH_STAINLESS: f32 = -3.;
const FINISH_COPPER: f32 = -4.;
const FINISH_ALUMINIUM: f32 = -5.;
const FINISH_COATED: vec2f = vec2f(0.3, 0.5); // under the first an aluminium is coated, over the second bare

// See finish::Finish::apply. Other special-purpose materials own their existing values.
fn finish_code(lane: f32) -> f32 {
    // A brushed finish adds a second, disjoint range to the same substrate codes.
    let code = lane + select(128., 256., lane <= -256.);
    return select(0., code, code >= FINISH_ALUMINIUM && code <= FINISH_IRON && floor(code) == code);
}

struct FinishLayer {
    color: vec3f,
    rm: vec2f,
};

// Continuous, world-anchored value noise. The long axis follows gravity on walls.
fn finish_grain(p: vec3f) -> f32 {
    let i = bitcast<vec3u>(vec3i(floor(p)));
    let h = i.x + 65537u*i.y + 2654435761u*i.z;
    let t = smoothstep(vec3f(0.), vec3f(1.), fract(p));
    let a = mix(sky_hash1(h), sky_hash1(h+1u), t.x);
    let b = mix(sky_hash1(h+65537u), sky_hash1(h+65538u), t.x);
    let k = h + 2654435761u;
    let c = mix(sky_hash1(k), sky_hash1(k+1u), t.x);
    let d = mix(sky_hash1(k+65537u), sky_hash1(k+65538u), t.x);
    return mix(mix(a,b,t.y), mix(c,d,t.y), t.z);
}

// Beyond the spray band the distance field has zero influence. Stainless
// and fully sheltered surfaces only need the rain term.
const FINISH_SPRAY_HEIGHT: f32 = 5.;
fn finish_needs_shore(code: f32, height: f32, shelter: f32) -> bool {
    return code != FINISH_STAINLESS && shelter < 1. && abs(height - SKY_SEA_Y) < FINISH_SPRAY_HEIGHT;
}

// Estimated long-term exposure, independent of the current rain. Signed distance
// is positive over water. Inland or missing fields never imply salt exposure.
fn finish_exposure(p: vec3f, up: f32, shore: f32, shelter: f32) -> f32 {
    let spray = smoothstep(-35., 0., shore) * (1. - smoothstep(0.3, FINISH_SPRAY_HEIGHT, abs(p.y - SKY_SEA_Y)));
    return saturate((0.30 + 0.22 * max(up, 0.) + 0.65 * spray) * (1. - saturate(shelter)));
}

fn finish_layer(color: vec3f, rm: vec2f, code: f32, p: vec3f, up: f32,
                exposure: f32, rain: f32) -> FinishLayer {
    var result = FinishLayer(color, finish_bounds(rm));
    if (code >= 0. || code < FINISH_ALUMINIUM) { return result; }
    let pooling = saturate(up);
    let wet = saturate(rain) * (0.32 + 0.68 * pooling);
    // The film narrows the lobe without exposing metal through intact paint.
    if (exposure > 0. && code != FINISH_STAINLESS) {
        let streak = finish_grain(p * vec3f(4.2, 1.3, 4.2));
        let pit = finish_grain(p * 23.);
        let wear = mix(streak, pit, 0.32) + 0.39 * exposure;
        let paint = code == FINISH_PAINTED_STEEL;
        let chipped = smoothstep(0.91, 1.04, wear) * exposure;
// sf:COATED_ALUMINIUM-
        let bare = select(saturate(rm.y), chipped, paint);
// sf:COATED_ALUMINIUM+
        // (`--coated-aluminium`, finish.rs) a dark aluminium wears a dyed coat, and only bare metal turns grey
        let coat = select(1., smoothstep(FINISH_COATED.x, FINISH_COATED.y, dot(color, vec3f(0.2126, 0.7152, 0.0722))), code == FINISH_ALUMINIUM);
        let bare = select(saturate(rm.y) * coat, chipped, paint);
// sf:end
        let oxide = smoothstep(0.68, 0.95, wear) * exposure * bare;
        if (paint) {
            result.color = mix(color, vec3f(0.54, 0.55, 0.56), chipped);
            result.rm = mix(result.rm, vec2f(0.39, 1.), chipped);
        }
        var patina = mix(vec3f(0.095, 0.037, 0.018), vec3f(0.36, 0.115, 0.038), pit);
        if (code == FINISH_COPPER) { patina = vec3f(0.075, 0.235, 0.166); }
        if (code == FINISH_ALUMINIUM) { patina = vec3f(0.42, 0.44, 0.45); }
        result.color = mix(result.color, patina, oxide);
        result.rm = mix(result.rm, vec2f(0.76 + 0.16 * pit, 0.), oxide);
    }
    result.rm.x = mix(result.rm.x, min(result.rm.x, 0.13), wet);
    return result;
}
