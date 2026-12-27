    // (`--bluff-relief`, eo-render bluff_relief.rs)
    if (cc0_terrain && !cc0_sand && !surveyed_landing && in.world.y > LM_SEA_LEVEL_Y + 4.0) {
        let br_d = distance(frame.cam_pos.xyz, in.world);
        let br_slope = 1.0 - smoothstep(0.86, 0.94, in.normal.y);
        let br_w = br_slope * smoothstep(80.0, 200.0, br_d) * smoothstep(1.02, 1.2, s.albedo.r / max(s.albedo.b, 1e-4));
        let fw = max(length(dpx.xz), length(dpy.xz));
        let br_k = br_w * (1.0 - smoothstep(1.4, 3.5, fw));
        if (br_k > 0.003) {
            let ng = normalize(in.normal);
            let sun = look.key_dir.xyz;
            let p = in.world.xz;
            // gullies run down the slope: noise along the contour, stretched in height, taken on the
            // two world planes and mixed by which way the face looks
            let ax = abs(ng.x) / max(abs(ng.x) + abs(ng.z), 1e-4);
            let bend = st_noise(vec2<f32>(p.x + p.y, in.world.y * 3.0) / 41.0) * 9.0;
            let cu = vec2<f32>((p.y + bend) / 11.0, in.world.y / 55.0);
            let cv = vec2<f32>((p.x + bend) / 11.0, in.world.y / 55.0 + 7.3);
            let du = vec2<f32>(0.09, 0.0);
            let g0 = mix(abs(st_noise(cv) - 0.5), abs(st_noise(cu) - 0.5), ax);
            let g1 = mix(abs(st_noise(cv + du) - 0.5), abs(st_noise(cu + du) - 0.5), ax);
            let gully = 1.0 - smoothstep(0.02, 0.13, g0);
            let along = normalize(mix(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), ax));
            let wall = clamp((g1 - g0) * 9.0, -1.0, 1.0) * (1.0 - smoothstep(0.12, 0.2, g0));
            // the gully's bed is bare sand and earth, its wall away from the sun in shadow
            let sand = vec3<f32>(0.27, 0.19, 0.105) * (0.75 + 0.5 * st_noise(vec2<f32>(p.x + p.y, in.world.y * 4.0) / 2.3));
            var alb = mix(s.albedo, sand, gully * 0.75 * br_k);
            s.n = normalize(s.n - along * wall * 0.9 * br_k);
            let shade_wall = clamp(wall * dot(along, sun) * 2.2, 0.0, 1.0);
            alb *= 1.0 - 0.45 * shade_wall * br_k;
            // bushes 1 to 2.6 m across, one to a 2.8 m cell where scrub stands: each a dome with its
            // own shadow on the ground away from the sun
            let flat_len = max(length(sun.xz), 1e-4);
            let to_sun = sun.xz / flat_len;
            let rise = max(sun.y, 0.08) / flat_len;
            var body = 0.0;
            var cast_on = 0.0;
            var lean = vec2<f32>(0.0);
            var tone = 0.0;
            let here = floor(p / 2.8);
            for (var k = 0; k < 4; k = k + 1) {
                let o = vec2<f32>(f32(k & 1), f32(k >> 1));
                let cell = here + o * select(vec2<f32>(-1.0), vec2<f32>(1.0), fract(p / 2.8) > vec2<f32>(0.5));
                let h = fract(sin(vec4<f32>(dot(cell, vec2<f32>(12.99, 78.23)), dot(cell, vec2<f32>(39.35, 11.14)), dot(cell, vec2<f32>(73.16, 52.24)), dot(cell, vec2<f32>(26.65, 90.34)))) * 43758.5453);
                let stand = smoothstep(0.42, 0.62, st_noise(cell * 2.8 / 23.0 + 5.1) + 0.25 * (h.w - 0.5) - 0.35 * gully);
                if (h.z > stand * 0.9) { continue; }
                let c = (cell + 0.2 + 0.6 * h.xy) * 2.8;
                let r = 0.5 + 0.8 * h.w;
                let q = (p - c) / r;
                let in_it = 1.0 - smoothstep(0.75, 1.05, dot(q, q) + 0.35 * (st_noise(p / 0.45) - 0.5));
                if (in_it > body) {
                    body = in_it;
                    lean = q;
                    tone = h.z;
                }
                // its shadow: the point lies within the bush's reach, drawn out away from the sun
                let reach = min(r / rise, 4.0 * r);
                let rel = p - c;
                let t = clamp(-dot(rel, to_sun), 0.0, reach);
                let off = length(rel + to_sun * t);
                cast_on = max(cast_on, (1.0 - smoothstep(0.7 * r, 1.05 * r, off)) * step(0.01, t));
            }
            // coyote brush dark green, lupine grey-blue, ceanothus deep green
            var leaf = vec3<f32>(0.033, 0.052, 0.022);
            if (tone > 0.55) { leaf = vec3<f32>(0.082, 0.102, 0.082); }
            else if (tone < 0.2) { leaf = vec3<f32>(0.018, 0.032, 0.017); }
            leaf *= 0.65 + 0.7 * st_noise(p / 0.35);
            alb *= 1.0 - 0.55 * cast_on * (1.0 - body) * br_k;
            alb = mix(alb, leaf, body * br_k);
            let dome = normalize(vec3<f32>(lean.x, 0.8, lean.y));
            s.n = normalize(mix(s.n, dome, body * br_k * 0.8));
            s.albedo = alb;
            s.rough = mix(s.rough, 0.94, br_k);
        }
    }
