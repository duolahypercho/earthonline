// A contiguous span of the original object keeps its primitive order,
// base vertex and material. Each view tests the same immutable leaf boxes.
// The main camera's transient slot addresses never enter this buffer.
@group(0) @binding(6) var<storage, read> view_leaves: array<vec4u>;

fn view_span(id: u32, first: u32, count: u32, view: u32) -> vec2u {
    let original = vec2u(first, count);
    if (id >= view_leaves[0].x) { return original; }
    let header = view_leaves[id + 1u];
    if (header.y == 0u || any(header.zw != original)) { return original; }

    // The caller has already rejected disjoint objects. Whole objects
    // inside all six planes need no second traversal.
    let o = objects[id];
    var crossing = 0u;
    for (var k = 0u; k < 6u; k++) {
        let pl = view_plane(view, k);
        let v = select(o.max, o.min, pl.xyz >= vec3f(0.));
        if (dot(v, pl.xyz) + pl.w < 0.) { crossing |= 1u << k; }
    }
    if (crossing == 0u) { return original; }
    var start = count;
    var end = 0u;
    for (var n = 0u; n < header.y; n++) {
        let a = view_leaves[header.x + 2u*n];
        let b = view_leaves[header.x + 2u*n + 1u];
        let lo = bitcast<vec3f>(a.xyz);
        let hi = bitcast<vec3f>(b.xyz);
        var visible = true;
        for (var mask = crossing; mask != 0u; mask &= mask - 1u) {
            let pl = view_plane(view, firstTrailingBit(mask));
            let v = select(lo, hi, pl.xyz >= vec3f(0.));
            let margin = (dot(abs(v), abs(pl.xyz)) + abs(pl.w)) * 9.53674316e-7 + 1.e-5;
            if (dot(v, pl.xyz) + pl.w < -margin) {
                visible = false;
                break;
            }
        }
        if (visible) {
            start = min(start, a.w);
            end = max(end, b.w);
            if (start == 0u && end == count) { return original; }
        }
    }
    if (end <= start) { return vec2u(0u); }
    return vec2u(first + start, end - start);
}
