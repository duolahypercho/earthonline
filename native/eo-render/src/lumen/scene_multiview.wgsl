// The vertices and absolute index ranges are the exact source held for
// the ray scene, independent of camera residency. Each instance projects
// one geometry into another physical page of the visibility atlas.
struct View {
    center: vec3f, page: u32,
    extent: vec3f, side: u32,
    owner: u32, pad: u32, clear_blocks: vec2u,
}
@group(0) @binding(0) var<storage, read> views: array<View>;
@group(0) @binding(1) var<storage, read> vertices: array<u32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> geometries: array<vec4u>;
struct Pixel {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) tile: vec2u,
    @location(1) @interpolate(flat) ids: vec2u,
    @location(2) bary: vec2f,
    @location(3) @interpolate(flat) clear_blocks: vec2u,
}
@vertex fn project(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Pixel {
    let view = views[i & 511u];
    let geom = i >> 9u;
    let g = geometries[view.owner + geom];
    let base = 5u * (g.x + indices[g.y + v]);
    let p = bitcast<vec3f>(vec3u(vertices[base], vertices[base+1u], vertices[base+2u])) - view.center;
    let axis = view.side / 2u;
    let a = (axis + 1u) % 3u;
    let b = (axis + 2u) % 3u;
    let side = select(-1., 1., (view.side & 1u) != 0u);
    let depth = .5 * (1. - side * p[axis] / (view.extent[axis] + .01));
    let xy = vec2f(p[a] / view.extent[a], p[b] / view.extent[b]);
    let tile = vec2u(view.page % LC_COLS, view.page / LC_COLS);
    let clip = (xy + 1. + 2.*vec2f(tile)) / vec2f(f32(LC_COLS), f32(LC_ROWS)) - 1.;
    let bary = vec2f(select(0.,1., v % 3u == 1u), select(0.,1., v % 3u == 2u));
    return Pixel(vec4f(clip.x, -clip.y, depth, 1.), tile,
        vec2u(geom + 1u, v / 3u), bary, view.clear_blocks);
}
@fragment fn identify(p: Pixel) -> @location(0) vec4u {
    // Interior projections can cut through a mesh. Never spill beyond a tile.
    if (any(vec2u(p.pos.xy) / LC_RES != p.tile)) { discard; }
    // A bit certifies a complete, unobstructed 2x2 region. The resolve
    // still checks barycentrics, depth and moving occlusion independently.
    let block = (vec2u(p.pos.xy) % LC_RES) / 2u;
    let bit = block.x + 8u * block.y;
    let clear = (p.clear_blocks[bit / 32u] & (1u << (bit % 32u))) != 0u;
    return vec4u(p.ids.x | select(0u, 0x80000000u, clear), p.ids.y, bitcast<vec2u>(p.bary));
}
// lc:resolve
@group(1) @binding(0) var lc_triangles: texture_2d<u32>;
@group(1) @binding(1) var lc_depth: texture_depth_2d;
fn lc_multiview(id: vec3u, m: LcMesh, o: vec3f, d: vec3f, limit: f32) -> RayIntersection {
    let coord = vec2i(id.xy + LC_RES * vec2u(id.z % LC_COLS, id.z / LC_COLS));
    let row = textureLoad(lc_triangles, coord, 0);
    if (row.x == 0u) {
        lc_observe(73u);
        return rt_hit_trace(o,d,0.,limit);
    }
    lc_observe(76u);
    let geom = (row.x & 0x7fffffffu) - 1u;
    let bary = bitcast<vec2f>(row.zw);
    let t = textureLoad(lc_depth, coord, 0) * limit;
    let inside = all(bary > vec2f(0.)) && bary.x + bary.y < 1. && t > 0. && t < limit;
    var h: RayIntersection;
    // Exterior blockers, partial source ranges and shared edges still
    // need the complete scene to establish the winning triangle.
    if (!inside || (row.x & 0x80000000u) == 0u) {
        lc_observe(73u);
        h = rt_hit_trace(o,d,0.,limit);
        if (!inside || h.kind != RAY_QUERY_INTERSECTION_TRIANGLE ||
            h.instance_index + 1u != m.owner.x || h.instance_custom_data != m.owner.y ||
            h.geometry_index != geom || h.primitive_index != row.y) {
            lc_observe(79u);
            return h;
        }
        lc_observe(78u);
    } else {
        lc_observe(77u);
        h.kind = RAY_QUERY_INTERSECTION_TRIANGLE;
        h.instance_index = m.owner.x - 1u;
        h.instance_custom_data = m.owner.y;
        h.t = t;
    }
    h.geometry_index = geom;
    h.primitive_index = row.y;
    h.barycentrics = bary;
    return h;
}
