// The grid is static for this cut. Its rows project the very same terrain
// fragment that received the depth, sun ray and collision height.
struct GroundStroke {
    ends: vec4f,
    data: vec4f,
}
struct GroundPaths {
    east: vec4f,
    south: vec4f,
    grid: vec4f,
    cells: array<vec2u, PATH_CELLS>,
    strokes: array<GroundStroke>,
}
@group(2) @binding(0) var<storage, read> ground_paths: GroundPaths;
@group(2) @binding(1) var<uniform> path_layers: vec4i;

struct PathSample {
    albedo: vec3f,
    slope: vec3f,
    rough: f32,
    ao: f32,
    cover: f32,
}

fn path_sample(point: vec3f, dx: vec3f, dy: vec3f, height: f32) -> PathSample {
    var out: PathSample;
    let east = ground_paths.east;
    let south = ground_paths.south;
    let plane = mat2x3f(east.xyz, south.xyz);
    // The survey projects each node at sea level.
    let to_sea = 1. / (1. + height / 6371000.);
    let uv_m = (transpose(plane) * point + vec2f(east.w, south.w)) * to_sea;
    let cell = floor((uv_m - ground_paths.grid.xy) * ground_paths.grid.z);
    if (any(cell < vec2f(0.)) || any(cell >= vec2f(f32(PATH_SIDE)))) { return out; }
    let span = ground_paths.cells[u32(cell.y) * PATH_SIDE + u32(cell.x)];
    if (span.y == 0u) { return out; }
    let du = (transpose(plane) * dx) * to_sea;
    let dv = (transpose(plane) * dy) * to_sea;
    let aa = clamp(0.5 * max(length(du), length(dv)), 0.01, 1.);
    var best = -aa;
    var layer = -1;
    var winding = 0.;
    var edge_d2 = aa * aa;
    var exclusion = 0.;
    var mask_d2 = aa * aa;
    for (var j = 0u; j < span.y; j++) {
        let s = ground_paths.strokes[span.x + j];
        let a = uv_m - s.ends.xy;
        if (s.data.w != 0.) {
            // Area records carry absolute endpoints. The half-open crossing
            // test counts a vertex shared by two edges exactly once.
            let d = s.ends.zw - s.ends.xy;
            let delta = a - d * clamp(dot(a, d) * s.data.y, 0., 1.);
            let masked = s.data.z != 0.;
            if (masked) {
                mask_d2 = min(mask_d2, dot(delta, delta));
            } else {
                edge_d2 = min(edge_d2, dot(delta, delta));
            }
            if ((s.ends.y > uv_m.y) != (s.ends.w > uv_m.y)) {
                let cross_z = d.x * a.y - d.y * a.x;
                if ((cross_z > 0.) == (d.y > 0.)) {
                    let turn = s.data.w * sign(d.y);
                    if (masked) { exclusion += turn; } else { winding += turn; }
                }
            }
            continue;
        }
        let t = clamp(dot(a, s.ends.zw) * s.data.y, 0., 1.);
        let d = s.data.x - length(a - s.ends.zw * t);
        let id = path_layers[u32(s.data.z)];
        if (id >= 0 && d > best) { best = d; layer = id; }
    }
    // Keep the linear finish above the pavement. Only the subpixel fringe
    // needs both taps. Missing scan IDs leave the original terrain intact.
    let asphalt = path_layers.x;
    // Never paint a relation interior, even where its outer shares a road
    // edge. Feather towards exclusions only from the admissible side.
    if (asphalt >= 0 && best < aa && exclusion == 0. && (winding != 0. || edge_d2 < mask_d2)) {
        let road = path_finish(uv_m, du, dv, plane, asphalt);
        let road_weight = smoothstep(-aa, aa, select(-1., 1., winding != 0.) * sqrt(edge_d2))
            * smoothstep(0., aa, sqrt(mask_d2));
        if (layer < 0 || layer == asphalt) {
            out = road;
            out.cover = max(road_weight, smoothstep(-aa, aa, best));
            return out;
        }
        let line = path_finish(uv_m, du, dv, plane, layer);
        let line_weight = smoothstep(-aa, aa, best);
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
    out.cover = smoothstep(-aa, aa, best);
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
