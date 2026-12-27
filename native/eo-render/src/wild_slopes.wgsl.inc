    // (`--wild-slopes`, eo-render wild_slopes.rs)
    if (cc0_terrain && !cc0_sand && !surveyed_landing && in.world.y > LM_SEA_LEVEL_Y + 3.0) {
        let hc_alb = s.albedo;
        // grown ground: green or brown, never the city's greys; a slope anywhere, or across the strait
        let hc_green = smoothstep(1.08, 1.25, hc_alb.g / max(hc_alb.b, 1e-4));
        let hc_slope = 1.0 - smoothstep(0.90, 0.955, in.normal.y);
        let hc_marin = 1.0 - smoothstep(HC_MARIN_Z - 250.0, HC_MARIN_Z + 50.0, in.world.z);
        let hc_far = smoothstep(60.0, 180.0, distance(frame.cam_pos.xyz, in.world));
        let hc_w = hc_green * max(hc_slope, hc_marin) * hc_far;
        if (hc_w > 0.003) {
            let p = in.world.xz;
            let fw = max(length(dpx.xz), length(dpy.xz));
            let ng = normalize(in.normal);
            // moisture: shaded north faces (world z runs south) and broad hollows of the noise
            let north = clamp(-ng.z / max(length(ng.xz), 1e-4), -1.0, 1.0) * clamp(length(ng.xz) * 2.0, 0.0, 1.0);
            let warp = vec2<f32>(st_noise(p / 61.0), st_noise(p / 61.0 + 17.3)) * 46.0;
            let wet = 0.5 + 0.26 * north + 0.8 * (st_noise((p + warp) / 140.0 + 3.7) - 0.5);
            let f1 = st_noise((p + warp) / 37.0);
            let f2 = st_noise((p + warp * 0.4) / 11.0 + 9.1);
            let f3 = mix(st_noise(p / 3.4 + 5.0), 0.5, smoothstep(1.2, 4.0, fw));
            // scrub gathers in the wet ground, its edge ragged with single bushes
            let scrub = smoothstep(0.47, 0.57, 0.52 * f1 + 0.30 * f2 + 0.18 * f3 + 0.55 * (wet - 0.5));
            let dry = clamp(1.0 - wet + 0.5 * (f2 - 0.5), 0.0, 1.0);
            var grass = mix(vec3<f32>(0.072, 0.098, 0.032), vec3<f32>(0.19, 0.145, 0.066), smoothstep(0.3, 0.7, dry));
            grass *= 0.82 + 0.36 * f3;
            // coyote brush, darker where wettest; grey-green sage and lizard tail in the drier stands
            var bush = mix(vec3<f32>(0.040, 0.056, 0.024), vec3<f32>(0.021, 0.033, 0.016), smoothstep(0.45, 0.75, wet));
            bush = mix(bush, vec3<f32>(0.085, 0.096, 0.064), smoothstep(0.62, 0.74, st_noise(p / 19.0 + 31.0)) * smoothstep(0.3, 0.7, dry));
            bush *= 0.72 + 0.56 * f3;
            var cover = mix(grass, bush, scrub);
            // thin soil and slides on the steep dry faces; rock where steeper still, in ribs
            let steep = 1.0 - ng.y;
            let soil = smoothstep(0.14, 0.34, steep + 0.22 * (f1 - 0.5) + 0.16 * (f2 - 0.5) - 0.06 * north);
            let rock = smoothstep(0.24, 0.45, steep + 0.30 * (st_noise((p + warp) / 14.0 + 71.0) - 0.5)) * smoothstep(0.36, 0.60, f2);
            let strata = st_noise(vec2<f32>(dot(p, vec2<f32>(0.08, 0.05)), in.world.y / 2.2));
            let earth = mix(vec3<f32>(0.17, 0.105, 0.062), vec3<f32>(0.24, 0.175, 0.105), strata) * (0.85 + 0.3 * f3);
            let stone = mix(vec3<f32>(0.082, 0.095, 0.078), vec3<f32>(0.155, 0.125, 0.098), st_noise(p / 53.0 + 11.0)) * (0.7 + 0.6 * strata);
            cover = mix(cover, earth, soil * (1.0 - 0.75 * scrub) * 0.9);
            cover = mix(cover, stone, rock);
            // the plants' height: mounds 3 m across and clumps 9 m across, each gone before it
            // would be finer than the pixels
            let k3 = 1.0 - smoothstep(0.9, 2.4, fw);
            let k9 = 1.0 - smoothstep(3.0, 7.0, fw);
            let tall = max(scrub, rock * 0.6);
            let h0 = st_noise(p / 3.1) * 1.5 * k3 + st_noise(p / 9.0 + 2.2) * 2.8 * k9;
            let hx = st_noise((p + vec2<f32>(0.8, 0.0)) / 3.1) * 1.5 * k3 + st_noise((p + vec2<f32>(0.8, 0.0)) / 9.0 + 2.2) * 2.8 * k9;
            let hz = st_noise((p + vec2<f32>(0.0, 0.8)) / 3.1) * 1.5 * k3 + st_noise((p + vec2<f32>(0.0, 0.8)) / 9.0 + 2.2) * 2.8 * k9;
            let relief = vec2<f32>(hx - h0, hz - h0) / 0.8 * (0.25 + 0.75 * tall);
            // and their shadows on the ground toward the sun
            let sun = look.key_dir.xyz;
            let flat_len = max(length(sun.xz), 1e-4);
            let toward = sun.xz / flat_len;
            let rise = max(sun.y, 0.02) / flat_len;
            let hs = st_noise((p + toward * 2.4) / 3.1) * 1.5 * k3 + st_noise((p + toward * 2.4) / 9.0 + 2.2) * 2.8 * k9;
            let shade = smoothstep(0.0, 0.9, hs - h0 - rise * 2.4) * tall;
            let pit = clamp(1.0 - h0 / max(1.5 * k3 + 2.8 * k9, 0.1), 0.0, 1.0) * tall;
            cover *= (1.0 - 0.45 * shade) * (1.0 - 0.3 * pit);
            s.albedo = mix(hc_alb, cover, hc_w);
            s.rough = mix(s.rough, 0.93, hc_w);
            s.n = normalize(s.n + vec3<f32>(-relief.x, 0.0, -relief.y) * 0.75 * hc_w);
        }
    }
