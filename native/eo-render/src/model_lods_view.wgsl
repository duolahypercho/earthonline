
// The camera's choice, from the object's bounding sphere and this frame's
// view alone. `z` is the sphere's nearest view depth and `z / (d + r)` the
// least cosine to the view axis of anything in it, so an error of
// `allowed` metres anywhere in the sphere covers no more than the limit.
fn ml_view(i: u32, o: Object, first: u32, count: u32) -> vec2<u32> {
    let k = bitcast<f32>(ml_word(0u));
    if (k <= 0.0) {
        return vec2<u32>(first, count);
    }
    let row = ml_row(i, first, count);
    if (row == 0u) {
        return vec2<u32>(first, count);
    }
    let vp = params.view_proj;
    let fwd = vec3<f32>(vp[0].w, vp[1].w, vp[2].w);
    let focal = length(vec3<f32>(vp[0].y, vp[1].y, vp[2].y));
    let rel = (o.min + o.max) * 0.5 - params.cam.xyz;
    let r = length(o.max - o.min) * 0.5;
    let z = dot(rel, fwd) - r;
    if (z <= 0.0) {
        return vec2<u32>(first, count);
    }
    let allowed = k * z * (z / (length(rel) + r)) / focal;
    return ml_pick(row, allowed, first, count);
}

// Triangles and objects the camera draws, by level (0: the full mesh).
fn ml_count(i: u32, o: Object, count: u32) {
    if (count == 0u || ml_row(i, o.first_index, o.index_count) == 0u) {
        return;
    }
    let row = 24u + i * 12u;
    var level = 0u;
    for (var k = 0u; k < 3u; k = k + 1u) {
        if (ml_word(row + 5u + k) == count) {
            level = k + 1u;
        }
    }
    atomicAdd(&ml[4u + level], count / 3u);
    atomicAdd(&ml[8u + level], 1u);
}
