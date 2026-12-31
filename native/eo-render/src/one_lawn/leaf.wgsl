// Group 2 belongs to the existing city clump draw. No new draw or vertex stream.
@group(2) @binding(2) var ol_atlas: texture_2d<f32>;
@group(2) @binding(3) var ol_sampler: sampler;

// Surface detail follows the blade through bending and wind. Grass and
// clover use the first row of the atlas. Other species keep their own material.
fn ol_leaf(s: ptr<function, Surface>, leaf: LbOut, face: vec3f,
           dx: vec2f, dy: vec2f, strength: f32) {
    let kind = leaf.blade.w;
    let clover = kind >= 3.5 && kind < 4.5;
    let span = distance(frame.cam_pos.xyz, leaf.world);
    let px = abs(dx.x) + abs(dy.x);
    if (strength <= 0. || span >= 1.95 || px >= 1.08 || (kind >= .5 && !clover)) {
        return;
    }
    let seed = leaf.blade.z;
    let height = clamp(leaf.blade.x, 0., 1.);
    let side = leaf.extra.x;
    let breadth = select(max(.19, 1. - height * height - .49 * height * (1. - height)), 1., clover);
    let u = side / breadth;
    let footprint = px / breadth;
    let weight = strength * (1. - smoothstep(.44, 1.95, span)) * (1. - smoothstep(.41, 1.08, px));

    // Fade the flutes before the broader central crease becomes subpixel.
    let a = abs(u);
    let mid = 1. - smoothstep(.025, .162 + footprint * .36, a);
    let lateral = abs(fract((a + .01) * (2.66 + .68 * seed) + .018 * height) - .5);
    let flutes = .68 - smoothstep(.042, .28, lateral);
    let ribs = (.235 * mid - .084 * a + .13 * smoothstep(.77, .96, a))
             * (1. - smoothstep(.15, .62, footprint))
             + .142 * flutes * (1. - smoothstep(.054, .25, footprint));
    let close = 1. - smoothstep(.43, 1.50, span);
    var pigment = 1. + weight * close * select(ribs, .044 * mid, clover);
    var bump = vec2f(0.);
    if (textureDimensions(ol_atlas, 0).x > 1u) {
        // Normalized inset and scale match the padded 4K working field.
        let flip = select(1., -1., fract(seed * 379.7) > .5);
        let width = select(.076 + .034 * fract(seed * 19.3), 1., clover);
        let start = (1. - width) * fract(729.83 * seed);
        let uv = vec2f(start + width * (.5 + .5 * u * flip), .93 * height + .068 * fract(seed * 311.1));
        let scale = 1919. / 4096.;
        let tile = vec2f(select(0., .5, clover), 0.);
        let coord = tile + vec2f(64.5 / 4096.) + saturate(uv) * scale;
        let grad = vec2f(.5 * width * flip / breadth, .93) * (.78 * scale * select(.837, 1., clover));
        let sample_leaf = textureSampleGrad(ol_atlas, ol_sampler, coord, dx * grad, dy * grad);
        pigment *= 1. + weight * (sample_leaf.r - .5) * select(2.20, 1.32, clover);
        (*s).rough = mix((*s).rough, clamp(sample_leaf.g, .33, .78), weight);
        bump = (sample_leaf.ba - vec2f(.5)) * vec2f(flip, 1.) * select(1.06, .54, clover);
    }
    let fold = clamp(u * 4.6, -1., 1.) * (.165 + .15 * a) * (1. - smoothstep(.16, .71, footprint));
    let across = cross(face, vec3f(0., 1., 0.));
    let tangent = across * inverseSqrt(max(.025, dot(across, across)));
    let slope = tangent * (select(fold, 0., clover) + bump.x) + cross(tangent, face) * bump.y;
    (*s).n = normalize((*s).n + weight * slope);
    (*s).albedo *= max(.1, pigment);
}
