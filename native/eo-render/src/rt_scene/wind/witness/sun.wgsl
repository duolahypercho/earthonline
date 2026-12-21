// The committed blocker belongs to this compute invocation. Only rs_trace
// reads it. rs_refine runs separately and never writes the evidence buffer.
var<private> sun32_committed: vec4u;

struct Sun32Example {
    pixel: vec4u,     // full-resolution pixel, primitive, visibility bits
    owner: vec4u,     // actual TLAS instance, custom data, geometry, shadow tick
    point: vec4f,     // surface, blocker distance
    facing: vec4f,    // facing geometric normal, cosine to centre of sun
    beam: vec4f,      // sampled solar direction, proxy crossing
    origin: vec4f,    // biased origin, view depth
}

struct Sun32Buffer {
    wanted: vec4u, // TLAS instance, custom data, geometry, triangle count (zero disarms)
    stamp: vec4u,  // renderer, build and submission low words, expected shadow tick
    rays: atomic<u32>,
    lit: atomic<u32>,
    blocked: atomic<u32>,
    upward: atomic<u32>,
    bins: array<atomic<u32>, 64>,
    examples: array<Sun32Example, 8>,
}
@group(2) @binding(10) var<storage,read_write> sun32: Sun32Buffer;

fn sun32_store(px: vec2i, full: vec2u, tick: u32, world: vec3f, n: vec3f, nl: f32,
               origin: vec3f, beam: vec3f, vd: f32, vis: f32, dist: f32, fol: f32) {
    let want = sun32.wanted;
    if (want.w == 0u || sun32.stamp.w != tick) { return; }
    atomicAdd(&sun32.rays, 1u);
    if (vis == 1.) { atomicAdd(&sun32.lit, 1u); }
    let hit = sun32_committed;
    if (vis != 0. || any(hit.xyz != want.xyz) || hit.w >= want.w) { return; }
    let id = atomicAdd(&sun32.blocked, 1u);
    let xy = vec2u(px);
    let tile = xy * 8u / full;
    atomicAdd(&sun32.bins[tile.y * 8u + tile.x], 1u);
    if (n.y > .8 && nl > 0.) { atomicAdd(&sun32.upward, 1u); }
    if (id < 8u) {
        sun32.examples[id] = Sun32Example(vec4u(xy, hit.w, bitcast<u32>(vis)),
            vec4u(hit.xyz, tick), vec4f(world, dist), vec4f(n, nl), vec4f(beam, fol), vec4f(origin, vd));
    }
}
