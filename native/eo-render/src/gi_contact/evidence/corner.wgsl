// Evidence only. Use normals fetched by the four-axis coarse stencil.
// Two nearby faces must face the receiver and be mutually distinct.
var<private> gc_corner_first: vec3f;
var<private> gc_corner_second: vec3f;
var<private> gc_corner_collect: bool;

fn gc_corner_begin() {
    gc_corner_first = vec3f(0.);
    gc_corner_second = vec3f(0.);
    gc_corner_collect = lc.settings.y != 0u && arrayLength(&lc.corner_tail) % 128u == 12u;
}
fn gc_corner_tap(delta: vec3f, n: vec3f, height: f32, raw: vec4f) {
    if (!gc_corner_collect || height <= 0. || raw.a < .5) { return; }
    let facing = raw.xyz * 2. - 1.;
    if (dot(facing, facing) < .25 || dot(facing, delta) >= 0.) { return; }
    let side = normalize(facing);
    if (abs(dot(side, n)) > .5) { return; }
    if (all(gc_corner_first == vec3f(0.))) {
        gc_corner_first = side;
    } else if (abs(dot(side, gc_corner_first)) <= .5 &&
               abs(dot(n, cross(side, gc_corner_first))) >= .5) {
        gc_corner_second = side;
        gc_corner_collect = false;
    }
}
fn gc_corner_covered() {
    if (any(gc_corner_second != vec3f(0.))) {
        atomicAdd(&lc.corner_tail[arrayLength(&lc.corner_tail) - 10u], 1u);
    }
}
fn gc_corner_result(pixel: vec2i, n: vec3f, bent: vec3f, residual: f32,
                    a: f32, b: f32, loss: f32, tilt: f32) {
    if (all(gc_corner_second == vec3f(0.))) { return; }
    let at = arrayLength(&lc.corner_tail) - 12u;
    atomicAdd(&lc.corner_tail[at], 1u);
    if (tilt <= 1e-4) { return; }
    atomicAdd(&lc.corner_tail[at + 1u], 1u);
    let face = pack4x8snorm(vec4f(n, 0.));
    let moved = pack4x8snorm(vec4f(bent, 0.));
    // Keep one example whose angular and brightness change survives
    // quantization. One invocation claims and writes the entire tuple.
    let pair = pack2x16unorm(vec2f(residual, saturate(loss)));
    if (face == moved || b >= a || (pair & 65535u) == 0u || (pair >> 16u) == 0u) { return; }
    if (atomicAdd(&lc.corner_tail[at + 3u], 1u) != 0u) { return; }
    atomicStore(&lc.corner_tail[at + 4u], u32(pixel.x) | (u32(pixel.y) << 16u));
    atomicStore(&lc.corner_tail[at + 5u], face);
    atomicStore(&lc.corner_tail[at + 6u], moved);
    atomicStore(&lc.corner_tail[at + 7u], pack4x8snorm(vec4f(gc_corner_first, 0.)));
    atomicStore(&lc.corner_tail[at + 8u], pack4x8snorm(vec4f(gc_corner_second, 0.)));
    atomicStore(&lc.corner_tail[at + 9u], pair);
    atomicStore(&lc.corner_tail[at + 10u], bitcast<u32>(a));
    atomicStore(&lc.corner_tail[at + 11u], bitcast<u32>(b));
}
