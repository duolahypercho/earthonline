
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
    atomicAdd(&ml[ML_SHADOW_TRIANGLES + c * (ML_LEVELS + 1u) + ml_level(row, out.y)], out.y / 3u);
    return out;
}
