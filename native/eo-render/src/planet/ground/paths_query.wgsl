// The grid is static for this cut. Its rows project the very same terrain
// fragment that received the depth, sun ray and collision height.
struct GroundStroke {
    ends: vec4f,
    data: vec4f,
}
// The raster and ray tracer supply different storage accessors for the
// same immutable table. The latter carries its word offset and row count.
struct PathTable {
    word: u32,
    refs: u32,
}
// Bare mask query, no CC0/VT taps. Supply the same logical layer IDs
// as raster, -1 for unavailable scans. Linear paths have first priority.
struct PathMask {
    layer: i32,
    line: f32,
    asphalt: f32,
    use_asphalt: bool,
}

// For secondary hits use the terrain primitive's barycentric cut-local
// position and interpolated MSL mask in metres, never the hit's local Y.
// Call only on dry terrain, subject to the same distance and height fade.
fn path_uv_m(table: PathTable, point: vec3f, height: f32) -> vec2f {
    let east = path_east(table);
    let south = path_south(table);
    let plane = mat2x3f(east.xyz, south.xyz);
    let to_sea = 1. / (1. + height / 6371000.);
    return (transpose(plane) * point + vec2f(east.w, south.w)) * to_sea;
}

// aa is the half footprint in survey metres. With an asphalt line or
// no line, asphalt gets max(line, asphalt). Otherwise the line gets line,
// the asphalt gets (1 - line) * asphalt and the rest stays terrain.
fn path_mask(table: PathTable, uv_m: vec2f, aa: f32, layers: vec4i) -> PathMask {
    var out = PathMask(-1, 0., 0., false);
    let grid = path_grid(table);
    let cell = floor((uv_m - grid.xy) * grid.z);
    if (any(cell < vec2f(0.)) || any(cell >= vec2f(f32(PATH_SIDE)))) { return out; }
    let span = path_cell(table, u32(cell.y) * PATH_SIDE + u32(cell.x));
    if (span.y == 0u) { return out; }
    var best = -aa;
    var layer = -1;
    var winding = 0.;
    var edge_d2 = aa * aa;
    var exclusion = 0.;
    var mask_d2 = aa * aa;
    for (var j = 0u; j < span.y; j++) {
        let s = path_stroke(table, span.x + j);
        if (grid.w != 0. && (s.data.z < 0. || (s.data.w != 0. && s.data.z >= 2.))) {
            continue;
        }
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
        let id = layers[u32(s.data.z)];
        if (id >= 0 && d > best) { best = d; layer = id; }
    }
    out.layer = layer;
    out.line = smoothstep(-aa, aa, best);
    // Feather towards exclusions only from the admissible side.
    if (layers.x >= 0 && best < aa && exclusion == 0. && (winding != 0. || edge_d2 < mask_d2)) {
        out.use_asphalt = true;
        out.asphalt = smoothstep(-aa, aa, select(-1., 1., winding != 0.) * sqrt(edge_d2))
            * smoothstep(0., aa, sqrt(mask_d2));
    }
    return out;
}


// Positive grass on the read-only material grid. Scope and positive rings
// feather inward only. Any overlap with an explicit ground finish or an
// exclusion stays with the existing ground, even when that scan is missing.
fn path_turf_cover(table: PathTable, uv_m: vec2f, requested_aa: f32) -> f32 {
    let grid = path_grid(table);
    if (grid.w != 1.) { return 0.; }
    let cell = floor((uv_m - grid.xy) * grid.z);
    if (any(cell < vec2f(0.)) || any(cell >= vec2f(f32(PATH_SIDE)))) { return 0.; }
    let span = path_cell(table, u32(cell.y) * PATH_SIDE + u32(cell.x));
    let aa = clamp(requested_aa, 0.01, 1.);
    // asphalt, asphalt veto, grass, grass veto, source survey clip
    var winding: array<f32, 5>;
    var edge: array<f32, 5>;
    for (var i = 0u; i < 5u; i++) { edge[i] = aa * aa; }
    var blocked = 0.;
    for (var j = 0u; j < span.y; j++) {
        let s = path_stroke(table, span.x + j);
        let p = uv_m - s.ends.xy;
        if (s.data.w == 0.) {
            // Existing measured lines and exclusion-only uncertain lines.
            let t = clamp(dot(p, s.ends.zw) * s.data.y, 0., 1.);
            let distance = length(p - s.ends.zw * t);
            blocked = max(blocked, 1. - smoothstep(s.data.x, s.data.x + aa, distance));
            continue;
        }
        let kind = u32(s.data.z);
        if (kind >= 5u) { return 0.; }
        let d = s.ends.zw - s.ends.xy;
        let delta = p - d * clamp(dot(p, d) * s.data.y, 0., 1.);
        edge[kind] = min(edge[kind], dot(delta, delta));
        if ((s.ends.y > uv_m.y) != (s.ends.w > uv_m.y)) {
            let cross_z = d.x * p.y - d.y * p.x;
            if ((cross_z > 0.) == (d.y > 0.)) {
                winding[kind] += s.data.w * sign(d.y);
            }
        }
    }
    if (winding[2] == 0. || winding[3] != 0. || winding[4] == 0.) { return 0.; }
    // Existing asphalt eligibility and its anti-aliased boundary take
    // precedence independent of the layer IDs currently available.
    if (winding[1] == 0.) {
        blocked = max(blocked, smoothstep(-aa, aa, select(-1., 1., winding[0] != 0.) * sqrt(edge[0]))
            * smoothstep(0., aa, sqrt(edge[1])));
    }
    let inner = min(sqrt(edge[2]), min(sqrt(edge[3]), sqrt(edge[4])));
    return smoothstep(0., aa, inner) * (1. - blocked);
}
