    // (`--bluff-relief`, eo-render bluff_relief.rs)
    if (cc0_terrain && !cc0_sand && !surveyed_landing && in.world.y > LM_SEA_LEVEL_Y + 4.0) {
        let br_d = distance(frame.cam_pos.xyz, in.world);
        let br_slope = 1.0 - smoothstep(0.91, 0.965, in.normal.y);
        let br_w = br_slope * smoothstep(80.0, 200.0, br_d) * smoothstep(1.02, 1.2, s.albedo.r / max(s.albedo.b, 1e-4));
        // the pixel's size on the ground: the two derivatives' geometric mean, so a face seen
        // edge-on does not lose its bushes to its one long axis
        let fw = sqrt(max(length(dpx) * length(dpy), 1e-8));
        if (br_w > 0.003 && fw < 7.0) {
            let ng = normalize(in.normal);
            let sun = look.key_dir.xyz;
            // the face's own frame: along the contour, and up the slope (the ground plane where level)
            let ax = abs(ng.x) > abs(ng.z);
            let along = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), ax);
            let level = ng.y > 0.93;
            let q2 = select(vec2<f32>(dot(in.world, along), in.world.y / 0.55), in.world.xz, level);
            let up_s = select(normalize(vec3<f32>(0.0, 1.0, 0.0) - ng * ng.y), vec3<f32>(0.0, 0.0, 1.0), level);
            let side_s = select(along, vec3<f32>(1.0, 0.0, 0.0), level);
            // the sun on the face: the shadow of a thing of height h lies h / sun-height away
            let sun_f = vec2<f32>(dot(sun, side_s), dot(sun, up_s));
            let cast_dir = -sun_f / max(length(sun_f), 1e-3);
            let cast_len = min(length(sun_f) / max(dot(sun, ng), 0.3), 2.0);
            var alb = s.albedo;
            var nrm = s.n;

            // gullies down the fall: 11 m apart near, 34 m apart to the far end
            let bend = st_noise(vec2<f32>(q2.x + q2.y, q2.y) / 41.0) * 9.0;
            for (var k = 0; k < 2; k = k + 1) {
                let gap = select(11.0, 34.0, k == 1);
                let keep = br_w * (1.0 - smoothstep(gap * 0.12, gap * 0.3, fw)) * select(1.0, 0.0, level);
                if (keep <= 0.003) { continue; }
                let cu = vec2<f32>((q2.x + bend) / gap + f32(k) * 17.3, in.world.y / (gap * 5.0));
                let g0 = abs(st_noise(cu) - 0.5);
                let g1 = abs(st_noise(cu + vec2<f32>(0.09, 0.0)) - 0.5);
                let gully = 1.0 - smoothstep(0.02, 0.13, g0);
                let wall = clamp((g1 - g0) * 9.0, -1.0, 1.0) * (1.0 - smoothstep(0.12, 0.2, g0));
                let sand = vec3<f32>(0.25, 0.17, 0.095) * (0.75 + 0.5 * st_noise(vec2<f32>(q2.x, q2.y * 2.0) / 2.3));
                alb = mix(alb, sand, gully * 0.7 * keep);
                nrm = normalize(nrm - along * wall * 1.0 * keep);
                alb *= 1.0 - 0.55 * clamp(wall * dot(along, sun) * 2.4, 0.0, 1.0) * keep;
            }

            // rock bands along the strata, each ledge shading the ground under its lip
            let kr = br_w * (1.0 - smoothstep(1.8, 4.5, fw)) * (1.0 - smoothstep(0.86, 0.93, ng.y));
            if (kr > 0.003) {
                let h = in.world.y + 4.0 * st_noise(in.world.xz / 23.0);
                let bed = vec2<f32>(q2.x / 38.0, h / 4.5);
                let brk = st_noise(vec2<f32>(q2.x, h) / 1.7);
                let here = smoothstep(0.63, 0.69, st_noise(bed) + 0.12 * (brk - 0.5));
                let above = smoothstep(0.63, 0.69, st_noise(bed + vec2<f32>(0.0, 1.6 / 4.5)) + 0.12 * (brk - 0.5));
                var stone = mix(vec3<f32>(0.085, 0.098, 0.078), vec3<f32>(0.17, 0.125, 0.092), st_noise(in.world.xz / 61.0 + 4.0));
                stone *= 0.55 + 0.9 * brk;
                alb = mix(alb, stone, here * kr);
                alb *= 1.0 - 0.6 * clamp(above - here, 0.0, 1.0) * kr;
                nrm = normalize(nrm + up_s * (here - above) * 0.7 * kr + along * (brk - 0.5) * here * 1.1 * kr);
            }

            // shrubs: bushes 1 to 2.6 m, and stands 3.5 to 7 m that still read at a kilometre and more
            for (var layer = 0; layer < 2; layer = layer + 1) {
                let far = layer == 1;
                let cell_m = select(2.8, 9.0, far);
                let keep = br_w * (1.0 - smoothstep(select(1.3, 4.0, far), select(2.8, 7.0, far), fw));
                if (keep <= 0.003) { continue; }
                var body = 0.0;
                var cast_on = 0.0;
                var lean = vec2<f32>(0.0);
                var tone = 0.0;
                let here = floor(q2 / cell_m);
                for (var k = 0; k < 4; k = k + 1) {
                    let o = vec2<f32>(f32(k & 1), f32(k >> 1));
                    let cell = here + o * select(vec2<f32>(-1.0), vec2<f32>(1.0), fract(q2 / cell_m) > vec2<f32>(0.5));
                    let h = fract(sin(vec4<f32>(dot(cell, vec2<f32>(12.99, 78.23)), dot(cell, vec2<f32>(39.35, 11.14)), dot(cell, vec2<f32>(73.16, 52.24)), dot(cell, vec2<f32>(26.65, 90.34)))) * 43758.5453);
                    let stand = smoothstep(0.34, 0.58, st_noise(cell * cell_m / 31.0 + 5.1) + 0.3 * (h.w - 0.5) + select(0.0, -0.06, far));
                    if (h.z > stand * 0.92) { continue; }
                    let c = (cell + 0.2 + 0.6 * h.xy) * cell_m;
                    let r = cell_m * (0.18 + 0.22 * h.w);
                    let rel = q2 - c;
                    let q = rel / r;
                    let in_it = 1.0 - smoothstep(0.75, 1.1, dot(q, q) + 0.5 * (st_noise(q2 / (r * 0.4)) - 0.5));
                    if (in_it > body) {
                        body = in_it;
                        lean = q;
                        tone = h.z / max(stand, 0.05);
                    }
                    let t = clamp(dot(rel, cast_dir), 0.0, r * cast_len);
                    cast_on = max(cast_on, 1.0 - smoothstep(0.75 * r, 1.05 * r, length(rel - cast_dir * t)));
                }
                // coyote brush dark green, lupine grey-blue, ceanothus deep green
                var leaf = vec3<f32>(0.030, 0.047, 0.020);
                if (tone > 0.6) { leaf = vec3<f32>(0.072, 0.092, 0.072); }
                else if (tone < 0.22) { leaf = vec3<f32>(0.015, 0.027, 0.014); }
                leaf *= 0.55 + 0.9 * st_noise(q2 / select(0.35, 1.1, far));
                alb *= 1.0 - 0.6 * cast_on * (1.0 - body) * keep;
                alb = mix(alb, leaf, body * keep);
                let dome = normalize(ng * 0.6 + side_s * lean.x + up_s * lean.y);
                nrm = normalize(mix(nrm, dome, body * keep * 0.85));
            }
            s.albedo = alb;
            s.n = nrm;
            s.rough = mix(s.rough, 0.94, br_w);
        }
    }
