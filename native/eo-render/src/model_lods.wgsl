
// (`--model-lods`) model_lods.rs: a Model object's coarser index ranges, and
// which the camera's cull or a sun cascade's takes. Words: [0] the view's
// allowed metres per metre of depth times the vertical focal scale, [1..4) per
// cascade the allowed metres, [4] the glass's view limit, then counts, then ML_ROW words a object from
// ML_HEAD: full first and count, ML_LEVELS firsts, counts and errors.
@group(0) @binding(ML_BINDING) var<storage, read_write> ml: array<atomic<u32>>;

fn ml_word(at: u32) -> u32 {
    return atomicLoad(&ml[at]);
}

// Object i's row, or 0: it has none, or its range is no longer the one the
// levels were made from (hidden, replaced).
fn ml_row(i: u32, first: u32, count: u32) -> u32 {
    let at = ML_HEAD + i * ML_ROW;
    if (at + ML_ROW > arrayLength(&ml) || ml_word(at + 1u) != count || ml_word(at) != first) {
        return 0u;
    }
    return at;
}

// (first index, index count) of the coarsest level whose error is allowed.
fn ml_pick(row: u32, allowed: f32, first: u32, count: u32) -> vec2<u32> {
    var out = vec2<u32>(first, count);
    for (var k = 0u; k < ML_LEVELS; k = k + 1u) {
        let n = ml_word(row + 2u + ML_LEVELS + k);
        if (n != 0u && bitcast<f32>(ml_word(row + 2u + 2u * ML_LEVELS + k)) <= allowed) {
            out = vec2<u32>(ml_word(row + 2u + k), n);
        }
    }
    return out;
}

// The level whose count this is (0: the full mesh).
fn ml_level(row: u32, count: u32) -> u32 {
    var level = 0u;
    for (var k = 0u; k < ML_LEVELS; k = k + 1u) {
        if (ml_word(row + 2u + ML_LEVELS + k) == count) {
            level = k + 1u;
        }
    }
    return level;
}
