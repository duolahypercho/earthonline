// The four fans of Nereocystis grow from one float. Integrate a quadratic
// direction field rather than sampling the blade again for its tangent.
// All motion is relative to the float, in metres. The bend and flutter
// weights are inferred from the range of shapes in exposed bull kelp.
struct KfBlade {
    offset: vec3f,
    axis: vec3f,
    span: vec3f,
};

fn kf_strap(a: f32, len: f32, fan: vec2f, bulb: vec3f, flow: vec2f,
            phase: f32, time: f32, canopy: f32, above: f32, below: f32) -> KfBlade {
    let up = vec3f(0., 1., 0.);
    let radial = vec3f(fan.x, 0., fan.y);
    // At the float, separate the four branches. The trailing ends share
    // the direction of the stream. Keep a component along the flow even
    // for the fan growing towards the oncoming water.
    let speed2 = dot(flow, flow);
    let stream = select(radial, vec3f(flow.x, 0., flow.y) * inverseSqrt(max(speed2, 1e-6)), speed2 > 1e-6);
    let guide = normalize(stream + 0.65 * radial);
    let side = vec3f(-guide.z, 0., guide.x);
    let spread = 0.5 + 0.5 * sin(phase);
    let start = normalize(guide + 0.45 * bulb + 0.32 * radial + 0.31 * up);
    let bend = normalize(guide + 0.33 * radial + up * (0.33 - 0.94 * spread));
    let sag = (0.44 + 1.33 * spread) * mix(1., 0.48, canopy);
    let end = normalize(0.58 * stream + 0.25 * guide - up * sag);
    let b = 1. - a;
    var tangent = b*b*start + 2.*a*b*bend + a*a*end;
    let third = a*a / 3.;
    var q = len*a*((b + third)*start + (a - 2.*third)*bend + third*end);

    // Two components of a travelling bend with a fixed root. A longer
    // strap admits more of the wave before the phase reaches the tip.
    let k = len * 2.2;
    let ph = phase + k*a - (3.5 + 0.45 * sin(phase)) * time;
    let flutter = 0.022 * len;
    q += flutter * a * (side * cos(ph) + up * sin(ph));
    tangent += 0.022 * (side * (cos(ph) - k*a*sin(ph)) + up * (sin(ph) + k*a*cos(ph)));

    // Approach the surface or the holdfast smoothly. The derivative
    // follows the compressed curve and the float attachment stays fixed.
    let room = max(0.06, select(below, above, q.y >= 0.));
    let scale = room / (room + abs(q.y));
    q.y *= scale;
    tangent.y *= scale * scale;
    let axis = normalize(tangent + 1e-5 * radial);
    // Rotate the width by the shortest turn from guide to tangent.
    // Projecting side onto the normal plane flips a strap when the
    // tangent approaches side. All three directions above retain forward
    // motion, so the antipodal case of this rotation cannot occur.
    let width_axis = side - (axis + guide) * (dot(axis, side) / (1. + dot(guide, axis)));
    let twist = 0.96 * sin(phase + 2.3*a) + 0.46 * sin(0.66*ph + a);
    return KfBlade(q, axis, width_axis*cos(twist) + cross(axis, width_axis)*sin(twist));
}

struct KfPigment {
    reflection: vec3f,
    transmission: vec3f,
};

// The template's linear olive-brown pigment is the starting point. The
// moving lamina filters the light from either side. Partition the energy
// here before the underwater pass applies the water's spectral losses.
fn kf_pigment(colour: vec3f, thin: f32, age: f32) -> KfPigment {
    let patina = mix(vec3f(0.96, 0.64, 0.74), vec3f(1.12, 0.40, 0.53), age);
    let albedo = clamp(colour * patina, vec3f(0.), vec3f(0.74));
    let through = thin * mix(vec3f(0.67, 0.35, 0.045), vec3f(0.83, 0.23, 0.024), age);
    return KfPigment(albedo, (1. - albedo) * through);
}

// A thin, rough blade sends some of its transmitted light on along the
// incoming ray. For normal incidence the cosine-weighted integral of
// cos^5(theta) is 2*pi/7. At oblique incidence less reaches the eye side.
// Both lobes here are relative to Lambert, with the common 1/pi outside.
fn kf_forward_scatter(alignment: f32) -> f32 {
    let c = clamp(alignment, 0., 1.);
    let c2 = c*c;
    return mix(1., 3.5*c2*c2*c, 0.48);
}
