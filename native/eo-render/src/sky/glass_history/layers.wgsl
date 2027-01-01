// Camera-space distance and mirror-image distance from the inline trace.
// The path is the existing dielectric slab's displacement in metres. Thin
// sheets leave it at zero. A parallel exit ray has the original direction.
var<private> lr_pane_hit: vec2f;
var<private> lr_slab_path: vec3f;

// Positive half floats sort as unsigned integers. Every payload carries
// the same 16-bit depth key, inverted for the nearest sheet. Equal keys
// have no order, so the reader refuses that pair instead of mixing fields.
fn lr_pane_store(p: vec2i, size: vec2i, hit: vec2f, shift: vec2f, through: f32, backing: vec4f) {
    let depth = pack2x16float(vec2f(0., hit.x)) & 0xffff0000u;
    let data = vec4f(hit.y, through, shift);
    for (var i = 0; i < 4; i++) {
        let word = pack2x16float(vec2f(data[i], 0.));
        textureAtomicMax(lk_glass_hit, p + size * vec2i(1, i), (depth ^ 0xffff0000u) | word);
        textureAtomicMax(lk_glass_hit, p + size * vec2i(2, i), depth | word);
    }
    // Both fragments sample the same pre-glass texel and opaque depth.
    textureAtomicMax(lk_glass_hit, p + size * vec2i(0, 1), pack2x16float(backing.rg));
    textureAtomicMax(lk_glass_hit, p + size * vec2i(0, 3), pack2x16float(backing.ba));
}

// In clip space a parallel shift d changes x/w by (dx - x/w * dw)/w
// on the original backing plane. Keep both paths for the rear crossing.
// inv_w comes from the actual opaque depth, including jitter and DRS.
fn lr_pane_shift(clip_delta: vec4f, ndc: vec2f, inv_w: f32, dims: vec2f) -> vec2f {
    return (clip_delta.xy - ndc * clip_delta.w) * inv_w * dims * vec2f(0.5, -0.5);
}

fn lr_pane_record(p: vec2i, alpha: f32) {
    let size = vec2i(textureDimensions(lk_glass_depth));
    if (any(vec2i(textureDimensions(lk_glass_hit)) != size * vec2i(3, 4))) { return; }
    let dims = vec2i(textureDimensions(op_backdrop));
    let invalid = p + size * vec2i(0, 3);
    if (any(dims <= vec2i(1)) || any(p >= dims) || !(lr_pane_hit.x > 0.) ||
        !(alpha >= 0. && alpha <= 1.)) {
        // Another blended surface, missing backdrop or untraced glass.
        // This sentinel wins against all pairs of positive finite halves.
        textureAtomicMax(lk_glass_hit, invalid, 0xffffffffu);
        return;
    }
    let z = textureLoad(lk_glass_depth, p, 0);
    let ndc = ((vec2f(p) + 0.5) / vec2f(dims) - 0.5) * vec2f(2., -2.);
    let rel = look.inv_view_proj * vec4f(ndc, z, 1.);
    if (!(z > 0. && rel.w > 0.)) {
        textureAtomicMax(lk_glass_hit, invalid, 0xffffffffu);
        return;
    }
    let backing = vec4f(textureLoad(op_backdrop, p, 0).rgb, length(rel.xyz / rel.w));
    let shift = lr_pane_shift(look.view_proj_rel * vec4f(lr_slab_path, 0.), ndc, rel.w, vec2f(dims));
    if (!all(backing >= vec4f(0.)) || !all(backing <= vec4f(65504.)) ||
        !all(abs(shift) <= vec2f(65504.)) || !(lr_pane_hit.y > 0. && lr_pane_hit.y <= 65504.)) {
        textureAtomicMax(lk_glass_hit, invalid, 0xffffffffu);
        return;
    }
    lr_pane_store(p, size, lr_pane_hit, shift, 1. - alpha, backing);
}
