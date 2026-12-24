// (`--drop-replaced-light`; old_light.rs, appended to city_bins.wgsl) Which triangles may run
// a near shader, and the second sort: the near triangles over pixels that keep old light.

const NONE: u32 = 0xffffffffu;

// `list`: 0 general-free .. 4 landmark, 5 special only while `p.near_top.x` says so, and none
// whose bit is in `p.near_top.y` (no old-light shader makes up for it); the glass stays as it is.
// Terrain, sea and seabed hold the lakes and water, which stay too.
fn near_ok(object: u32, triangle: u32, kind: u32, list: u32) -> bool {
    let k = kind & 255u;
    // (an object without marks may be listed twice, and the small pass adds)
    if (p.near.w <= 0.0 || list > p.near_top.x || ((p.near_top.y >> list) & 1u) != 0u || k == 1u || k == 3u || k == 13u || records[object].y == NO_MARKS) {
        return false;
    }
    let slot = records[object].x;
    var lo = vec3<f32>(1e30);
    var hi = vec3<f32>(-1e30);
    for (var c = 0u; c < 3u; c++) {
        let at = 5u * (indices[draws[slot * 5u + 2u] + triangle * 3u + c] + draws[slot * 5u + 3u]);
        let v = bitcast<vec3<f32>>(vec3<u32>(vertices[at], vertices[at + 1u], vertices[at + 2u]));
        if (!(distance(v, p.near.xyz) < p.near.w)) { return false; }
        lo = min(lo, v);
        hi = max(hi, v);
    }
    // (the porch lamp's clamp is not of the form `old x t`)
    let d = clamp(p.porch.xyz, lo, hi) - p.porch.xyz;
    return !(p.porch.w > 0.0 && dot(d, d) <= p.porch.w);
}

@group(2) @binding(0) var old_kept: texture_2d<f32>;
@group(2) @binding(1) var old_a: texture_2d<f32>;
@group(2) @binding(2) var old_c: texture_2d<f32>;

// The list of a face whose pixel keeps some of the old light, or NONE. A near shader wrote
// A.rgb = -t; t = 1 with the composite's whole weight leaves nothing.
fn old_list(at: vec2<i32>, object: u32) -> u32 {
    let a = textureLoad(old_a, at, 0).xyz;
    if (!(a.x < 0.0)) { return NONE; }
    let region = records[object].x / p.object_count;
    let list = p.classes[region >> 2u][region & 3u];
    let kept = textureLoad(old_kept, at, 0).xy;
    var keeps = kept.x > 0.0 || any(a != vec3<f32>(-1.0));
    // (general-free and street-free drop the reflection too)
    if (list == 0u || list == 2u) { keeps = keeps || kept.y > 0.0 || textureLoad(old_c, at, 0).x != -1.0; }
    return select(NONE, list, keeps);
}

fn old_same(at: vec2<i32>, face: vec2<u32>, object: u32) -> bool {
    return all(textureLoad(ids, at, 0).xy == face) && old_list(at, object) != NONE;
}

// `args` without the frame's count, which the city's own sort keeps.
@compute @workgroup_size(1)
fn args_old() {
    var at = 0u;
    for (var b = 0u; b < BINS; b++) {
        let n = atomicLoad(&state.count[b]);
        state.first[b] = at;
        commands[b * 4u] = 3u * n;
        commands[b * 4u + 1u] = 1u;
        commands[b * 4u + 2u] = 3u * at;
        commands[b * 4u + 3u] = 0u;
        at += n;
    }
    commands[BINS * 4u] = (at + 63u) / 64u;
    commands[BINS * 4u + 1u] = 1u;
    commands[BINS * 4u + 2u] = 1u;
}

// `mark` over the pixels that keep something, a bin a list.
@compute @workgroup_size(8, 8)
fn mark_old(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) k: u32) {
    if (id.x < p.width && id.y < p.height) {
        let at = vec2<i32>(id.xy);
        let face = textureLoad(ids, at, 0).xy;
        if (face.x != 0u) {
            let object = face.x - 1u;
            let list = old_list(at, object);
            if (list != NONE) {
                var fresh = (id.x == 0u || !old_same(at - vec2<i32>(1, 0), face, object))
                    && (id.y == 0u || !old_same(at - vec2<i32>(0, 1), face, object));
                if (fresh) {
                    let first = records[object].y;
                    if (first != NO_MARKS) {
                        let bit = 1u << (face.y & 31u);
                        fresh = (atomicOr(&marks[first + (face.y >> 5u)], bit) & bit) == 0u;
                    }
                }
                if (fresh) {
                    found[atomicAdd(&found_count, 1u)] = vec2<u32>(object | (list << BIN_SHIFT), face.y);
                    atomicAdd(&bin_count[list], 1u);
                }
            }
        }
    }
    workgroupBarrier();
    let n = atomicLoad(&found_count);
    if (k == 0u && n > 0u) { found_at = atomicAdd(&state.total, n); }
    let mine = atomicLoad(&bin_count[k]);
    if (mine > 0u) { atomicAdd(&state.count[k], mine); }
    workgroupBarrier();
    if (k < n) { faces[found_at + k] = found[k]; }
}
