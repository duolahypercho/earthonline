
// A sun cascade's choice, from its texel alone: the same for any camera, so
// kept maps and pages stay right.
fn ml_shadow(i: u32, c: u32, caster: bool, first: u32, count: u32) -> vec2<u32> {
    let allowed = bitcast<f32>(ml_word(1u + c));
    if (!caster || allowed <= 0.0) {
        return vec2<u32>(first, count);
    }
    let row = ml_row(i, first, count);
    if (row == 0u) {
        return vec2<u32>(first, count);
    }
    let out = ml_pick(row, allowed, first, count);
    var level = 0u;
    for (var k = 0u; k < 3u; k = k + 1u) {
        if (ml_word(row + 5u + k) == out.y) {
            level = k + 1u;
        }
    }
    atomicAdd(&ml[12u + c * 4u + level], out.y / 3u);
    return out;
}
