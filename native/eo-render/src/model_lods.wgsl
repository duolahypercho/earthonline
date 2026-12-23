
// (`--model-lods`) model_lods.rs: a Model object's coarser index ranges, and
// which the camera's cull or a sun cascade's takes. Words: [0] the view's
// allowed metres per metre of depth times the vertical focal scale, [1..4) per
// cascade the allowed metres, [4..24) counts, then 12 a object from 24:
// full first and count, three firsts, three counts, three errors.
@group(0) @binding(ML_BINDING) var<storage, read_write> ml: array<atomic<u32>>;

fn ml_word(at: u32) -> u32 {
    return atomicLoad(&ml[at]);
}

// Object i's row, or 0: it has none, or its range is no longer the one the
// levels were made from (hidden, replaced).
fn ml_row(i: u32, first: u32, count: u32) -> u32 {
    let at = 24u + i * 12u;
    if (at + 12u > arrayLength(&ml) || ml_word(at + 1u) != count || ml_word(at) != first) {
        return 0u;
    }
    return at;
}

// (first index, index count) of the coarsest level whose error is allowed.
fn ml_pick(row: u32, allowed: f32, first: u32, count: u32) -> vec2<u32> {
    var out = vec2<u32>(first, count);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let n = ml_word(row + 5u + k);
        if (n != 0u && bitcast<f32>(ml_word(row + 8u + k)) <= allowed) {
            out = vec2<u32>(ml_word(row + 2u + k), n);
        }
    }
    return out;
}
