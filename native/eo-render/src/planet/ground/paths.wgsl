@group(2) @binding(0) var<storage, read> ground_paths: GroundPaths;
@group(2) @binding(1) var<uniform> path_layers: vec4i;

struct PathSample {
    albedo: vec3f,
    slope: vec3f,
    rough: f32,
    ao: f32,
    cover: f32,
}

fn path_sample(point: vec3f, dx: vec3f, dy: vec3f, height: f32, distance_m: f32) -> PathSample {
    let plane = mat2x3f(ground_paths.east.xyz, ground_paths.south.xyz);
    let to_sea = 1. / (1. + height / 6371000.);
    let table = PathTable(0u, 0u);
    let uv_m = path_uv_m(table, point, height);
    let du = (transpose(plane) * dx) * to_sea;
    let dv = (transpose(plane) * dy) * to_sea;
    let aa = clamp(0.5 * max(length(du), length(dv)), 0.01, 1.);
    let weights = path_mask(table, uv_m, aa, path_layers);
    let paved = path_paving(uv_m, du, dv, plane, weights);
    // SURVEYED_TURF_BEGIN
    if (paved.cover < 1. && cc0_on(GROUND_TURF)) {
        let grass = path_turf_cover(table, uv_m, aa);
        if (grass > 0.) {
            let t = cc0_sward_material(uv_m, du, dv, max(length(dx), length(dy)),
                distance_m, GROUND_LUSH, GROUND_WORN, 1., 0.);
            let nz = sqrt(max(1. - dot(t.n, t.n), 0.04));
            let slope = plane * (t.n * vec2f(1., -1.)) / nz;
            // One geometric fade for both layers. Keep the measured path
            // above the grass, including at a partially covered edge.
            let cover = paved.cover + (1. - paved.cover) * grass;
            let w = paved.cover / max(1e-6, cover);
            return PathSample(mix(t.alb.rgb, paved.albedo, w), mix(slope, paved.slope, w),
                mix(t.rough, paved.rough, w), mix(t.ao, paved.ao, w), cover);
        }
    }
    // SURVEYED_TURF_END
    return paved;
}

fn path_paving(uv_m: vec2f, du: vec2f, dv: vec2f, plane: mat2x3f, weights: PathMask) -> PathSample {
    var out: PathSample;
    let layer = weights.layer;
    // Keep the linear finish above the pavement. Only the subpixel fringe
    // needs both taps. Missing scan IDs leave the original terrain intact.
    let asphalt = path_layers.x;
    if (weights.use_asphalt) {
        let road = path_finish(uv_m, du, dv, plane, asphalt);
        let road_weight = weights.asphalt;
        if (layer < 0 || layer == asphalt) {
            out = road;
            out.cover = max(road_weight, weights.line);
            return out;
        }
        let line = path_finish(uv_m, du, dv, plane, layer);
        let line_weight = weights.line;
        out.cover = line_weight + (1. - line_weight) * road_weight;
        let t = line_weight / max(1e-6, out.cover);
        out.albedo = mix(road.albedo, line.albedo, t);
        out.slope = mix(road.slope, line.slope, t);
        out.rough = mix(road.rough, line.rough, t);
        out.ao = mix(road.ao, line.ao, t);
        return out;
    }
    if (layer < 0) { return out; }
    out = path_finish(uv_m, du, dv, plane, layer);
    out.cover = weights.line;
    return out;
}

fn path_finish(uv_m: vec2f, du: vec2f, dv: vec2f, plane: mat2x3f, layer: i32) -> PathSample {
    var out: PathSample;
    // One continuous metric atlas for all connected ways, tangent east,
    // bitangent north. Keep the pavers aligned across bends and cell seams.
    let scale = cc0_linv(layer);
    let uv = uv_m * scale;
    let texel = ground_tap(uv, du * scale, dv * scale, layer);
    let misc = cc0_lmisc(layer);
    var detail = 1.;
    if (misc.w < 0.) {
        let edge = 0.5 - abs(fract(uv) - 0.5);
        let radius = max(1e-5, max(length(du * scale), length(dv * scale)) * cc0_grad_scale());
        detail = smoothstep(radius, 2. * radius, min(edge.x, edge.y));
    }
    let nz = sqrt(max(1. - dot(texel.n, texel.n), 0.04));
    out.slope = plane * (texel.n * vec2f(1., -1.)) * (detail / nz);
    out.albedo = mix(cc0_lmean(layer).rgb, texel.alb.rgb, detail);
    out.rough = clamp(mix(misc.x, texel.rough, detail), 0.65, 0.95);
    out.ao = mix(misc.y, texel.ao, detail);
    return out;
}
