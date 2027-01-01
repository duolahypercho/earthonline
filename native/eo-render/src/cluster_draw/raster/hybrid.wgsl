// Projected vertices use a 1/256 pixel grid. The admission step must
// retain clipped triangles, large footprints and moving geometry on the
// hardware path. A lane visits one triangle, at most 16 x 16 samples.
const WINDOW = false;
fn edge(a: vec2i, b: vec2i, p: vec2i) -> i32 {
    let e = b - a;
    let q = p - a;
    return e.x * q.y - e.y * q.x;
}
fn inside(v: i32, d: vec2i) -> bool {
    return v > 0 || (v == 0 && (d.y < 0 || (d.y == 0 && d.x > 0)));
}

fn emit_tiny(a: vec4f, b0: vec4f, c0: vec4f, primitive: u32) {
    var b = b0;
    var c = c0;
    let lo = max(vec2i(0), vec2i(ceil(min(a.xy, min(b.xy, c.xy)) - .5)));
    let hi = min(vec2i(vis_size.xy) - 1, vec2i(floor(max(a.xy, max(b.xy, c.xy)) - .5)));
    if (any(hi < lo) || any(hi - lo >= vec2i(16))) { return; }
    let u = vec2i(round(a.xy * 256.));
    var v = vec2i(round(b.xy * 256.));
    var w = vec2i(round(c.xy * 256.));
    let area = edge(u,v,w);
    if (area == 0) { return; }
    if (area < 0) {
        let old = v;
        v = w;
        w = old;
        let tmp = b;
        b = c;
        c = tmp;
    }
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            let p = vec2i(x,y) * 256 + 128;
            let e0 = edge(v,w,p);
            let e1 = edge(w,u,p);
            let e2 = edge(u,v,p);
            if (!inside(e0,w-v) || !inside(e1,u-w) || !inside(e2,v-u)) { continue; }
            let z = a.z + (f32(e1)*(b.z-a.z) + f32(e2)*(c.z-a.z))/f32(abs(area));
            if (WINDOW && z > .5) {
                let local = (x + 8 - i32((z - .75) * 32.)) & 7;
                let row = y & 7;
                if (local > 0 && local < 7 && row > 0 && row < 7) { continue; }
            }
            let hit = RasterVertex(vec4f(f32(x),f32(y),z,1.), bitcast<u32>(a.w));
            // WRITE_WINNER
        }
    }
}

// PREPROJECTED FIXTURE
@group(0) @binding(2) var<storage, read> projected: array<vec4f>;
@compute @workgroup_size(64)
fn tiny(@builtin(global_invocation_id) id: vec3u) {
    let base = id.x * 3u;
    if (base + 2u >= arrayLength(&projected)) { return; }
    emit_tiny(projected[base], projected[base + 1u], projected[base + 2u], id.x % 128u);
}
