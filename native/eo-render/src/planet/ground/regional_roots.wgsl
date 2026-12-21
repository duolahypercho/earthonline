// GroundPaths is the bound raster grid, including ambiguous corridors.
// Only the triangle bins are new. Vertex w is the *same* stitched MSL
// attribute carried by the ground draw, never the chart-local ordinate.
struct TurfFace {
    a: vec4f,
    b: vec4f,
    c: vec4f,
}
struct TurfBins {
    cells: array<vec2u, PATH_CELLS>,
    triangles: array<TurfFace>,
}
@group(0) @binding(13) var<storage, read> ground_paths: GroundPaths;
@group(0) @binding(14) var<storage, read> turf_bins: TurfBins;

fn turf_cross(a: vec2f, b: vec2f) -> f32 { return a.x*b.y - a.y*b.x; }

// At fixed UV the inverse projection is linear in (xyz, MSL).
// Inverting an affine map of already divided UVs would lift and slide
// roots along a sloping face when a cut changes.
fn turf_delta(v: vec4f, uv: vec2f) -> vec2f {
    let p = vec4f(v.xyz, 1.);
    return vec2f(dot(ground_paths.east, p), dot(ground_paths.south, p))
        - uv * (1. + v.w / 6371000.);
}

@compute @workgroup_size(64)
fn regional_roots(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= lb.grid_dims.w) { return; }
    let side = u32(lb.ring0.w);
    let cell = vec2i(lb.ring0.xy) + vec2i(i32(gid.x % side), i32(gid.x / side));
    let jitter = vec2f(lb_hash_cell(cell.x, cell.y, 0x61e1u), lb_hash_cell(cell.x, cell.y, 0x27d4u));
    let uv = (vec2f(cell) + 0.08 + 0.84*jitter) * lb.ring0.z;
    let table = PathTable(0u,0u);
    let grid = path_grid(table);
    let bin = floor((uv - grid.xy) * grid.z);
    if (any(bin < vec2f(0.)) || any(bin >= vec2f(f32(PATH_SIDE)))) { return; }
    let span = turf_bins.cells[u32(bin.y) * PATH_SIDE + u32(bin.x)];
    for (var i = 0u; i < span.y; i++) {
        let f = turf_bins.triangles[span.x + i];
        let a = turf_delta(f.a, uv);
        let b = turf_delta(f.b, uv);
        let c = turf_delta(f.c, uv);
        let det = turf_cross(b - a, c - a);
        if (abs(det) < 1e-5) { continue; }
        let w = vec3f(turf_cross(b,c), turf_cross(c,a), turf_cross(a,b)) / det;
        if (any(w < vec3f(0.))) { continue; }
        let t = (f.a*w.x + f.b*w.y + f.c*w.z) / dot(w,vec3f(1.));
        if (t.w <= TURF_DRY_M) { return; }
        let dist = distance(t.xyz, lb.cam.xyz);
        if (dist >= lb.radii.y) { return; }
        for (var j = 0u; j < 6u; j++) {
            if (dot(lb.planes[j], vec4f(t.xyz,1.)) < -0.36) { return; }
        }
        let n0 = normalize(cross(f.b.xyz - f.a.xyz, f.c.xyz - f.a.xyz));
        let n = select(n0, -n0, n0.y < 0.);
        if (n.y < 0.78) { return; }
        turf_uv = path_uv_m(table,t.xyz,t.w);
        // Erode the original admission inward for leaf spread and wind.
        if (distance(turf_uv,uv) > 0.01 || path_turf_cover(table,turf_uv,0.30) < 1.) { return; }
        let field = cs_field(turf_uv);
        let tex = cs_sample_pbr_at(turf_uv, field, mix(1.4,3.6,smoothstep(7.,26.,dist)));
        if (tex.valid < 0.5 || lb_hash_cell(cell.x,cell.y,0x517cc1b7u) >= smoothstep(0.10,0.42,tex.grass_cover)) { return; }
        let vigour = clamp(0.86 + 0.16*field.moisture + 0.12*field.clump - 0.10*field.thin, 0.68,1.18);
        let fade = 1. - smoothstep(lb.radii.x,lb.radii.y,dist);
        let seed = lb_hash_cell(cell.x,cell.y,0x8b2du);
        var height = mix(0.066,0.116,lb_hash_cell(cell.x,cell.y,0x7853u)) * vigour * fade
            * mix(0.62,1.14,smoothstep(0.14,0.72,tex.grass_cover));
// sf:NATURAL_GRASS+
        lb_growth = grass_field(turf_uv);
        if (lb_hash_cell(cell.x,cell.y,0xe7037ed1u) > grass_keep(lb_growth,0.)) { return; }
        height *= grass_height(lb_growth,0.);
// sf:end
        if (height < 0.014) { return; }
        let packed = select(pack2x16snorm(n.xz),pack4x8snorm(vec4f(n.xz,0.,0.)),LB_LAWN_PHOTOREAL);
        let tuft = lb_make_tuft(vec4f(t.xyz,height),packed,0.,1. + 0.044*max(dist-5.,0.),seed);
        // One invocation per candidate, one publication at most, no
        // first-N overflow and no dependency on atomic allocation order.
        let dst = atomicAdd(&lb_args[1],1u);
        lb_tufts[dst] = tuft;
        return;
    }
}
