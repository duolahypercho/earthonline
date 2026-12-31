
// Poly Haven Park Dirt. One 3 m repeat, sRGB color and linear displacement.
// The mip chain ends at 4x4. A 1x1 binding selects the original relief.
@group(0) @binding(43) var ol_soil_map: texture_2d<f32>;

fn ol_soil_hit(uv: vec2f, delta: vec2f, lod: f32, jitter: f32, steps: u32) -> f32 {
    // Bracket the first intersection and interpolate the last interval.
    var prev = 0.;
    var above = 1. - textureSampleLevel(ol_soil_map, street_sampler, uv, lod).a;
    for (var i = 1u; i <= steps; i++) {
        let t = select((f32(i) - jitter) / f32(steps), 1., i == steps);
        let gap = 1. - textureSampleLevel(ol_soil_map, street_sampler, uv + delta * t, lod).a - t;
        if (gap <= 0.) {
            return mix(prev, t, above / max(above - gap, .0001));
        }
        prev = t;
        above = gap;
    }
    return 1.;
}

fn ol_soil(base: OlBed, world: vec3f, n: vec3f, dx: vec3f, dy: vec3f,
           fw: f32, field: CsField, cover: f32, cavity: f32) -> OlBed {
    var soil = base;
    // Keep occlusion at the transition from the grass crown to the soil.
    // Only the ambient term receives the contact mask. The sun uses the blade map.
    let roots = smoothstep(.25, .81, field.clump) * (1. - field.bare) * (.35 + .65 * cover);
    let contact = saturate(.21 * roots + .12 * smoothstep(.12, .45, 1. - cavity));
    soil.ao *= 1. - contact;
    let bare = 1. - smoothstep(.18, .96, cover);
    if (bare < .01 || textureDimensions(ol_soil_map, 0).x <= 1u) { return soil; }
    let texel = 3. / 8192.;
    let footprint = max(texel, fw);
    let lod = log2(footprint / texel);
    let view = normalize(frame.cam_pos.xyz - world);
    let nv = max(.23, dot(n, view));
    let travel = (n * nv - view).xz * (.0048 * bare / nv);
    let span = length(travel) / footprint;
    var uv = fract(world.xz / 3.);
    if (span > .5) {
        let cell = vec2u(vec2i(floor(world.xz * 840.)));
        let jitter = f32(cs_pcg(cell.x ^ (cell.y * 0x85ebca6bu)) & 65535u) / 65536.;
        let delta = travel * (smoothstep(.5, 1.5, span) / 3.);
        uv += delta * ol_soil_hit(uv, delta, lod, jitter, select(3u, 5u, nv < .53));
    }
    let sample_soil = textureSampleGrad(ol_soil_map, street_sampler, uv, dx.xz / 3., dy.xz / 3.);
    // Reuse two neighbouring heights for filtered slope and sheltered crevices.
    let step_uv = footprint / 3.;
    let x = textureSampleLevel(ol_soil_map, street_sampler, uv + vec2f(step_uv, 0.), lod).a;
    let y = textureSampleLevel(ol_soil_map, street_sampler, uv + vec2f(0., step_uv), lod).a;
    let slope = (sample_soil.a - vec2f(x, y)) * (.0032 / footprint);
    soil.slope = normalize(soil.slope + vec3f(slope.x, 0., slope.y) * bare);
    soil.color = mix(soil.color, sample_soil.rgb, .84 * bare);
    soil.ao *= 1. - bare * min(.18, max(0., x + y - 2. * sample_soil.a));
    return soil;
}
