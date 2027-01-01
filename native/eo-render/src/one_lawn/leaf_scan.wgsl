        // Eight rectified blade strips and eight leaflets. Map each clover
        // lobe independently so that the midrib runs away from its junction.
        let index = floor(fract(seed * 19.3) * 8.);
        let flip = select(1., -1., fract(seed * 379.7) > .5);
        var origin = vec2f(index * 64., 0.);
        var size = vec2f(64., 1024.);
        var local = vec2f(.5 + .5 * u * flip, height);
        var transform = mat2x2f(.5 * flip / breadth, 0., 0., 1.);
        var basis = mat2x2f(flip, 0., 0., 1.);
        if (clover) {
            let p = vec2f(side, height * 2. - 1.);
            let sign_x = select(-1., 1., side >= 0.);
            let top = p.y > abs(p.x) * 1.12 - .20;
            let center = select(vec2f(.56 * sign_x, -.14), vec2f(0., .36), top);
            let axis = select(vec2f(sign_x, 0.), vec2f(0., 1.), top);
            basis = mat2x2f(vec2f(axis.y, -axis.x) * flip, axis);
            transform = transpose(basis) * mat2x2f(1.22, 0., 0., 2.44);
            local = vec2f(.5) + transpose(basis) * (p - center) * 1.22;
            let tile = (u32(index) + select(select(1u, 2u, side >= 0.), 0u, top)) % 8u;
            origin = vec2f(512., 0.) + vec2f(f32(tile % 2u), f32(tile / 2u)) * 256.;
            size = vec2f(256.);
        }
        let scale = (size - 9.) / 1024.;
        let coord = (origin + 4.5) / 1024. + saturate(local) * scale;
        let sample_leaf = textureSampleGrad(ol_atlas, ol_sampler, coord,
            (transform * dx) * scale, (transform * dy) * scale);
        pigment *= 1. + weight * (sample_leaf.r - .5) * select(1.5, 1.27, clover);
        (*s).rough = mix((*s).rough, clamp(sample_leaf.g, .42, .89), weight);
        bump = basis * (sample_leaf.ba - vec2f(.5)) * select(.91, .62, clover);
