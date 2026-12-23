// (`--lumen-adaptive-probes`; adaptive.rs) One extra screen probe for a 16 px tile whose
// receivers the uniform grid refuses, placed on one of them, after Unreal Engine's adaptive
// probe placement (SIGGRAPH 2021, "Radiance Caching for Real-Time Global Illumination";
// written for this renderer, no engine source used). A probe's place in the atlas and its
// buffers is its tile, never a position in a list, so a still frame gives the same bits.
// la:probe
// The probe trace under these: a tile's probe stands on the pixel its mark names.
@group(2) @binding(35) var<storage, read> la_marks: array<u32>;
// la:mark
// A tile's elected receiver: the higher the word, the nearer this frame's jittered point of
// the tile (ties to the lower pixel). 0 is a tile without a refused receiver.
fn la_word(tile: vec2u, hp: vec2u, frame: u32) -> u32 {
    let at = vec2i(hp * 2u);
    let aim = vec2i(tile * 16u + lp_jitter(frame));
    let far = min(u32(abs(at.x - aim.x) + abs(at.y - aim.y)), 255u);
    let local = hp - tile * 8u;
    return ((255u - far) << 6u) | (63u - (local.y * 8u + local.x));
}
// la:pixel
fn la_probe_pixel(tile: vec2u, word: u32) -> vec2i {
    let local = 63u - (word & 63u);
    return vec2i(min(tile * 16u + 2u * vec2u(local % 8u, local / 8u), rt.size.zw - 1u));
}
// la:place
struct LaList { count: u32, items: array<u32> }
struct LaCounts { probes: atomic<u32> }
@group(2) @binding(35) var<storage, read_write> la_elect: array<atomic<u32>>;
@group(2) @binding(36) var<storage, read> la_in: LaList;
@compute @workgroup_size(LA_GROUP)
fn la_place(@builtin(global_invocation_id) item: vec3<u32>) {
    if (item.x >= la_in.count) { return; }
    let listed = la_in.items[item.x];
    let hp = vec2u(listed & 0xffffu, listed >> 16u);
    let tile = hp / 8u;
    let grid = lp_grid(rt.size.zw);
    if (any(tile >= grid)) { return; }
    atomicMax(&la_elect[tile.y * grid.x + tile.x], la_word(tile, hp, u32(rt.cam.w)));
}
// la:count
@group(2) @binding(37) var<storage, read_write> la_counts: LaCounts;
@compute @workgroup_size(64)
fn la_count(@builtin(global_invocation_id) item: vec3<u32>) {
    let grid = lp_grid(rt.size.zw);
    if (item.x >= grid.x * grid.y) { return; }
    if (atomicLoad(&la_elect[item.x]) != 0u) { atomicAdd(&la_counts.probes, 1u); }
}
// la:resolve
struct LaList { count: u32, items: array<u32> }
@group(2) @binding(36) var<storage, read> la_in: LaList;
// The four tiles around a receiver, bilinear between their centres, the uniform grid's
// plane weights, and one visibility ray to each probe that keeps a weight. A probe the
// receiver cannot see is left out; what is left is renormalized. `tile` is the atlas tile.
fn la_select(pixel: vec2i, c: vec3f, n: vec3f, depth: f32) -> LpStencil {
    let grid = lp_grid(rt.size.zw);
    let last = grid - 1u;
    let coord = max(vec2u(pixel), vec2u(8u)) - 8u;
    let base = min(coord / 16u, last);
    let f = vec2f(coord - base * 16u + 1u) / 18.;
    let tiles = array<vec2u, 4>(base, min(base + vec2u(1, 0), last),
        min(base + vec2u(0, 1), last), min(base + 1u, last));
    let w = vec4f(1.-f.x, f.x, 1.-f.x, f.x) * vec4f(1.-f.y, 1.-f.y, f.y, f.y);
    var distances = vec4f(0.);
    var valid = vec4f(0.);
    var at: array<vec2i, 4>;
    for (var i = 0u; i < 4u; i++) {
        let word = la_marks[tiles[i].y * grid.x + tiles[i].x];
        if (word == 0u) { continue; }
        at[i] = la_probe_pixel(tiles[i], word);
        distances[i] = abs(dot(rt_pos(at[i]).xyz - c, n));
        valid[i] = 1.;
    }
    var stencil = lp_resolve(LpStencil(tiles, w, 0u), depth, distances, valid);
    if (stencil.reason > 2u) { return stencil; }
    let start = lp_origin(c, n, depth);
    for (var i = 0u; i < 4u; i++) {
        if (stencil.weights[i] == 0. || all(at[i] == pixel)) { continue; }
        let normal = normalize(textureLoad(rt_gb_n, at[i], 0).xyz * 2. - 1.);
        let q = rt_pos(at[i]).xyz;
        let segment = lp_origin(q, normal, dot(q, rt.fwd.xyz)) - start;
        let span = length(segment);
        if (!(span > 0.) || rt_blocked(start, segment / span, 0., span)) { stencil.weights[i] = 0.; }
    }
    let total = dot(stencil.weights, vec4f(1.));
    if (total >= .01) {
        stencil.weights /= total;
    } else {
        stencil.weights = vec4f(0.);
        stencil.reason = 5u;
    }
    return stencil;
}
// Every lane takes its share of the 64 directions before any of them leaves.
fn la_prepare(lane: u32) {
    for (var i = lane; i < 64u; i += LA_GROUP) {
        lp_directions[i] = lp_direction(vec2u(i % 8u, i / 8u));
    }
    workgroupBarrier();
}
@compute @workgroup_size(LA_GROUP)
fn la_resolve(@builtin(global_invocation_id) item: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    la_prepare(lane);
    if (item.x >= la_in.count) { return; }
    let listed = la_in.items[item.x];
    let hp = vec2i(i32(listed & 0xffffu), i32(listed >> 16u));
    let px = min(hp * 2, vec2<i32>(rt.size.zw) - 1);
    let gn = textureLoad(rt_gb_n, px, 0);
    let c = rt_pos(px);
    let n = normalize(gn.xyz * 2.0 - 1.0);
    let vd = dot(c.xyz, rt.fwd.xyz);
    if (vd > 0. && la_receiver(px, hp, c.xyz, n, vd)) { return; }
    lp_defer(hp);
}
