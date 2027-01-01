// X tiles hold camera data, front and rear respectively. The two
// original words (exact mirror distance and count) still work when a
// device can fit only the smaller single-image history.
struct LrPanePair {
    depth: vec2f,
    mirror: vec2f,
    through: vec2f,
    front_shift: vec2f,
    rear_shift: vec2f,
    backing: vec4f,
}

fn lr_pane_word(p: vec2i, size: vec2i, tile: vec2i) -> u32 {
    return textureLoad(rs_glass_hit, p + size * tile, 0).r;
}

fn lr_pane_pair(p: vec2i, size: vec2i) -> LrPanePair {
    var pair: LrPanePair;
    if (any(vec2i(textureDimensions(rs_glass_hit)) != size * vec2i(3, 4)) ||
        lr_pane_word(p, size, vec2i(0, 2)) != 2u) { return pair; }
    let bg = lr_pane_word(p, size, vec2i(0, 3));
    if (bg == 0xffffffffu) { return pair; }
    let a = unpack2x16float(lr_pane_word(p, size, vec2i(1, 0)) ^ 0xffff0000u);
    let b = unpack2x16float(lr_pane_word(p, size, vec2i(2, 0)));
    let z = unpack2x16float(bg);
    if (!(a.y > 0. && a.y < b.y && b.y < z.y)) { return pair; }
    pair.depth = vec2f(a.y, b.y);
    pair.mirror = vec2f(a.x, b.x);
    pair.through = vec2f(unpack2x16float(lr_pane_word(p, size, vec2i(1, 1))).x,
                         unpack2x16float(lr_pane_word(p, size, vec2i(2, 1))).x);
    for (var i = 0; i < 2; i++) {
        pair.front_shift[i] = unpack2x16float(lr_pane_word(p, size, vec2i(1, i + 2))).x;
        pair.rear_shift[i] = unpack2x16float(lr_pane_word(p, size, vec2i(2, i + 2))).x;
    }
    pair.backing = vec4f(unpack2x16float(lr_pane_word(p, size, vec2i(0, 1))), z);
    return pair;
}

// A history pixel has one motion vector. Follow the dominant reflected
// coverage, accounting for the front pane's attenuation of the back pane.
// The existing history matcher still compares it against the room.
fn lr_pane_mirror(pair: LrPanePair) -> f32 {
    let reflected = (vec2f(1.) - pair.through) * vec2f(1., pair.through.x);
    if (max(reflected.x, reflected.y) <= 0.) { return 0.; }
    return select(pair.mirror.x, pair.mirror.y, reflected.y > reflected.x);
}

// The live HDR already contains reflection, attenuation and any prefiltered
// material lobes. Only replace the straight framebuffer contribution:
// C = surfaces + T0*T1*B, independent of the draw order for this term.
// Every nonzero bilinear tap must have two visible layers and a valid
// opaque receiver behind both sheets, or the original pixel wins.
fn lr_refract_pair(p: vec2i, dims: vec2i, size: vec2i, current: vec3f) -> vec3f {
    let pair = lr_pane_pair(p, size);
    let transmission = pair.through.x * pair.through.y;
    if (!(transmission > 0.)) { return current; }

    // The first slab displaces a parallel ray. At the second surface its
    // screen displacement scales by the ratio of distances on the same
    // camera ray. Take the rear optical path there, not at the entry pixel.
    var rear = pair.rear_shift;
    var rear_depth = pair.depth.y;
    if (any(pair.front_shift != vec2f(0.))) {
        let cross_at = vec2f(p) + pair.front_shift * (pair.backing.w / pair.depth.y);
        if (any(cross_at < vec2f(0.)) || any(cross_at > vec2f(dims - 1))) { return current; }
        let cell = vec2i(floor(cross_at));
        let f = fract(cross_at);
        rear = vec2f(0.);
        for (var i = 0; i < 4; i++) {
            let o = vec2i(i & 1, i >> 1);
            let w = select(1. - f, f, o == vec2i(1));
            let weight = w.x * w.y;
            if (weight == 0.) { continue; }
            let tap = lr_pane_pair(cell + o, size);
            // Require an ordered crossing in front of both opaque receivers.
            // A silhouette, third layer or foreground object needs the
            // original blended pixel instead of an invented continuation.
            if (!(tap.depth.y > pair.depth.x && tap.depth.x < pair.depth.y &&
                  tap.depth.y < pair.backing.w && tap.backing.w > pair.depth.y)) {
                return current;
            }
            rear_depth = max(rear_depth, tap.depth.y);
            rear += weight * tap.rear_shift * (tap.backing.w / pair.backing.w);
        }
    }
    let shift = pair.front_shift + rear;
    if (all(shift == vec2f(0.))) { return current; }
    let at = vec2f(p) + shift;
    if (any(at < vec2f(0.)) || any(at > vec2f(dims - 1))) { return current; }
    let base = vec2i(floor(at));
    let f = fract(at);
    var behind = vec3f(0.);
    for (var i = 0; i < 4; i++) {
        let o = vec2i(i & 1, i >> 1);
        let w = select(1. - f, f, o == vec2i(1));
        let weight = w.x * w.y;
        if (weight == 0.) { continue; }
        let tap = lr_pane_pair(base + o, size);
        if (!(tap.backing.w > rear_depth)) { return current; }
        behind += weight * tap.backing.rgb;
    }
    return max(current + transmission * (behind - pair.backing.rgb), vec3f(0.));
}
