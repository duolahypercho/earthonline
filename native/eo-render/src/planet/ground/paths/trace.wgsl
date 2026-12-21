// Raw u32 accessors for the regional BLAS index binding's material tail.
// These read identical packed rows to the primary GroundPaths binding.
fn rt_path_vec4(at: u32) -> vec4f {
    return bitcast<vec4f>(vec4u(rt_idx[at], rt_idx[at + 1u], rt_idx[at + 2u], rt_idx[at + 3u]));
}
fn path_east(table: PathTable) -> vec4f { return rt_path_vec4(table.word); }
fn path_south(table: PathTable) -> vec4f { return rt_path_vec4(table.word + 4u); }
fn path_grid(table: PathTable) -> vec4f { return rt_path_vec4(table.word + 8u); }
fn path_cell(table: PathTable, cell: u32) -> vec2u {
    let at = table.word + 12u + cell * 2u;
    let span = vec2u(rt_idx[at], rt_idx[at + 1u]);
    if (span.y > PATH_MAX_PER_CELL || span.x > table.refs || span.y > table.refs - span.x) {
        return vec2u(0u);
    }
    return span;
}
fn path_stroke(table: PathTable, row: u32) -> GroundStroke {
    let at = table.word + RT_PATH_GRID_FIXED + row * 8u;
    return GroundStroke(rt_path_vec4(at), rt_path_vec4(at + 4u));
}

struct RtPathFinish {
    mean: vec4f,
    cover: f32,
}

fn rt_terrain_finish(ids: vec3u, p0: vec3f, p1: vec3f, p2: vec3f, bary: vec2f, eye: vec3f) -> RtPathFinish {
    var out: RtPathFinish;
    // The index binding belongs solely to this cut. An ordinary regional
    // buffer has no tail. Bounds below also keep malformed offsets out of
    // the BLAS index prefix, height table and finish means.
    let end = arrayLength(&rt_idx);
    if (end < RT_PATH_TRAILER + RT_PATH_MEANS) { return out; }
    let footer = end - RT_PATH_TRAILER;
    if (rt_idx[footer] != RT_PATH_MAGIC) { return out; }
    let version = rt_idx[footer + 1u];
    let turf_version = version == RT_PATH_TURF_VERSION;
    if (version != RT_PATH_VERSION && !turf_version) { return out; }
    let mean_words = select(RT_PATH_MEANS, RT_PATH_TURF_MEANS, turf_version);
    if (footer < mean_words) { return out; }
    let heights = rt_idx[footer + 2u];
    let vertex_count = rt_idx[footer + 3u];
    let grid_words = rt_idx[footer + 4u];
    let means_at = footer - mean_words;
    if (heights > means_at || vertex_count > means_at - heights || any(ids >= vec3u(vertex_count))) { return out; }
    let grid_at = heights + vertex_count;
    if (grid_words != means_at - grid_at || grid_words < RT_PATH_GRID_FIXED) { return out; }
    let row_words = grid_words - RT_PATH_GRID_FIXED;
    if (row_words % 8u != 0u || row_words / 8u > PATH_MAX_REFS) { return out; }
    if (bitcast<f32>(rt_idx[grid_at + 11u]) != select(0., 1., turf_version)) { return out; }

    let layers = vec4i(
        select(-1, 0, bitcast<f32>(rt_idx[means_at + 3u]) > 0.),
        select(-1, 1, bitcast<f32>(rt_idx[means_at + 7u]) > 0.),
        select(-1, 2, bitcast<f32>(rt_idx[means_at + 11u]) > 0.),
        select(-1, 3, bitcast<f32>(rt_idx[means_at + 15u]) > 0.)
    );
    var turf_mean = vec4f(0.);
    if (turf_version) {
        turf_mean = rt_path_vec4(means_at + RT_PATH_MEANS);
    }
    let has_turf = turf_version && all(turf_mean.xyz >= vec3f(0.001))
        && all(turf_mean.xyz <= vec3f(1.)) && turf_mean.w >= 0.001 && turf_mean.w <= 1.;
    if (all(layers < vec4i(0)) && !has_turf) { return out; }

    // Interpolate the resident terrain chord and its stitched MSL mask.
    // Neither the ray's start nor the tangent-frame Y is a survey height.
    let point = p0 + (p1 - p0) * bary.x + (p2 - p0) * bary.y;
    let h0 = bitcast<f32>(rt_idx[heights + ids.x]);
    let h1 = bitcast<f32>(rt_idx[heights + ids.y]);
    let h2 = bitcast<f32>(rt_idx[heights + ids.z]);
    let height = h0 + (h1 - h0) * bary.x + (h2 - h0) * bary.y;
    let fade = smoothstep(0., RT_PATH_DRY_M, height) * (1. - smoothstep(512., 1536., distance(point, eye)));
    if (fade <= 0.) { return out; }
    let table = PathTable(grid_at, row_words / 8u);
    let uv_m = path_uv_m(table, point, height);
    // There are no fragment derivatives on a secondary ray. Use the
    // primary query's minimum one-centimetre half footprint.
    let mask = path_mask(table, uv_m, 0.01, layers);
    if (mask.use_asphalt) {
        let road = rt_path_vec4(means_at);
        if (mask.layer < 0 || mask.layer == 0) {
            out.mean = road;
            out.cover = fade * max(mask.asphalt, mask.line);
        } else {
            let line = rt_path_vec4(means_at + 4u * u32(mask.layer));
            let cover = mask.line + (1. - mask.line) * mask.asphalt;
            out.mean = mix(road, line, mask.line / max(1e-6, cover));
            out.cover = fade * cover;
        }
    } else if (mask.layer >= 0) {
        out.mean = rt_path_vec4(means_at + 4u * u32(mask.layer));
        out.cover = fade * mask.line;
    }
    if (has_turf) {
        let turf_cover = path_turf_cover(table, uv_m, 0.01);
        if (turf_cover > 0.) {
            // Apply the same order as the primary finish: existing pavement
            // lies above turf; a single geometric fade applies to both.
            let ordinary = clamp(out.cover / fade, 0., 1.);
            let combined = ordinary + (1. - ordinary) * turf_cover;
            out.mean = mix(turf_mean, out.mean, ordinary / max(1e-6, combined));
            out.cover = fade * combined;
        }
    }
    return out;
}
