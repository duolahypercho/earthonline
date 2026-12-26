// (`--car-hud`) The centre screen's navigation picture: the real streets round the car, its nose
// up, the next street over the top edge, this street and the time along the foot. A dark screen
// by day and dimmer by night. The rows are written by the host (eo-ui nav.rs) into the last
// AG_NAV_SLOTS slots of `ag_agents`; without its mark the old picture stays.

const AG_NAV_MAGIC: f32 = 30519.0;
const AG_NAV_HEADER: u32 = 8u;
const AG_NAV_SLOTS: u32 = 56u;
// metres from the screen's middle to its side
const AG_NAV_RANGE: f32 = 130.0;

// Row `i`: a slot is four rows, its sixteen words in order.
fn ag_nav_row(i: u32) -> vec4f {
    let at = arrayLength(&ag_agents) - AG_NAV_SLOTS + i / 4u;
    let k = i % 4u;
    if (k == 0u) {
        return vec4f(ag_agents[at].pos, bitcast<f32>(ag_agents[at].model));
    }
    if (k == 1u) {
        return ag_agents[at].rot;
    }
    if (k == 2u) {
        return vec4f(bitcast<f32>(ag_agents[at].color), bitcast<f32>(ag_agents[at].flags), ag_agents[at].anim, ag_agents[at].steer);
    }
    return vec4f(ag_agents[at].speed, ag_agents[at].scale, ag_agents[at].clip_phase, bitcast<f32>(ag_agents[at].clip));
}

// Whether the rows are written, and for the car standing at `at` (world x, z).
fn ag_nav_ready(at: vec2f) -> bool {
    return arrayLength(&ag_agents) > AG_NAV_SLOTS && ag_nav_row(0u).x == AG_NAV_MAGIC
        && distance(ag_nav_row(1u).yz, at) < 4.0;
}

// A letter as nav.rs `glyph` numbers it: the plates' font, and I, O and Q of our own.
fn ag_nav_char(p: vec2f, c: vec2f, h: vec2f, k: u32, f: f32) -> f32 {
    if (k > 35u) {
        return 0.;
    }
    if (k < 33u) {
        return ag_screen_char(p, c, h, k, f);
    }
    let q = (p - c) / (2. * h) + 0.5;
    if (any(q < vec2f(0.)) || any(q > vec2f(1.))) {
        return 0.;
    }
    // 5 by 7 dots, the top four rows in x, as the plates' font packs them
    var bits = vec2u(135327u, 31876u); // I
    if (k == 34u) {
        bits = vec2u(575022u, 14897u);
    }
    if (k == 35u) {
        bits = vec2u(575022u, 13909u);
    }
    return ag_car_font_ink(bits, q, vec2f(f) / (2. * h));
}

// `n` letters from row `first` (up to 12), centred on `c`, each of half size `h`.
fn ag_nav_word(p: vec2f, c: vec2f, h: vec2f, first: u32, f: f32) -> f32 {
    var len = 0u;
    for (var i = 0u; i < 12u; i++) {
        if (ag_nav_row(first + i / 4u)[i % 4u] < 200.) {
            len = i + 1u;
        }
    }
    let step = h.x * 2.5;
    let left = c.x - 0.5 * step * f32(len) + 0.5 * step;
    let i = i32(floor((p.x - left) / step + 0.5));
    if (i < 0 || i >= i32(len)) {
        return 0.;
    }
    let k = u32(ag_nav_row(first + u32(i) / 4u)[u32(i) % 4u]);
    return ag_nav_char(p, vec2f(left + f32(i) * step, c.y), h, k, f);
}

// `uv` -1..1 across the screen as the driver reads it and up, `f` a pixel's footprint across,
// `light` 1 by day and 0 by night. Shares of the screen's own glow.
fn ag_nav_screen(uv: vec2f, f: f32, light: f32) -> vec3f {
    let head = ag_nav_row(0u);
    let aspect = max(head.w, 0.2);
    // in half widths: x right, y up; the car below the middle so more road shows ahead
    let p = vec2f(uv.x, uv.y * aspect);
    let car = vec2f(0., -0.3 * aspect);
    let at = (p - car) * AG_NAV_RANGE;
    let px = max(f * AG_NAV_RANGE, 0.5);
    let majors = AG_NAV_HEADER + u32(head.y);
    let count = AG_NAV_HEADER + min(u32(head.z), AG_NAV_SLOTS * 4u - AG_NAV_HEADER);
    var near = vec2f(1e4, 1e4);
    for (var i = AG_NAV_HEADER; i < count; i++) {
        let s = ag_nav_row(i);
        let e = s.zw - s.xy;
        let t = clamp(dot(at - s.xy, e) / max(dot(e, e), 1e-4), 0., 1.);
        let d = distance(at, s.xy + t * e);
        if (i < majors) {
            near.x = min(near.x, d);
        } else {
            near.y = min(near.y, d);
        }
    }
    let minor = 1. - smoothstep(3.6, 3.6 + px, near.y);
    let case_ = 1. - smoothstep(7.6, 7.6 + px, near.x);
    let major = 1. - smoothstep(6.0, 6.0 + px, near.x);
    var col = vec3f(0.006, 0.009, 0.015);
    col = mix(col, vec3f(0.085, 0.105, 0.14), minor);
    col = mix(col, vec3f(0.004, 0.006, 0.01), case_);
    col = mix(col, vec3f(0.30, 0.34, 0.40), major);
    // the car: an arrow with a soft ring
    let q = (p - car) * 10.;
    let ring = length(q);
    col = mix(col, vec3f(0.55, 0.30, 0.10), (1. - smoothstep(0.55, 1.0, ring)) * 0.55);
    let arrow = step(-0.45, q.y) * step(q.y, 0.65) * step(abs(q.x), (0.65 - q.y) * 0.45) * step(-0.45 + 0.6 * (0.3 - abs(q.x)), q.y);
    col = mix(col, vec3f(1.), arrow);
    // the next street in a band along the top, this one and the time along the foot
    let top = aspect - 0.11;
    let foot = -aspect + 0.09;
    if (p.y > aspect - 0.22) {
        col = vec3f(0.018, 0.024, 0.036);
        col = mix(col, vec3f(0.95), ag_nav_word(p, vec2f(0., top), vec2f(0.028, 0.055), 2u, f));
        // an arrow ahead, before the name
        let a = (p - vec2f(-0.87, top)) * 14.;
        col = mix(col, vec3f(0.95, 0.62, 0.25), step(abs(a.x), 0.8 - a.y) * step(-0.1, a.y) * step(a.y, 0.8)
            + step(abs(a.x), 0.22) * step(-0.8, a.y) * step(a.y, -0.1));
    }
    if (p.y < -aspect + 0.18) {
        col = vec3f(0.012, 0.016, 0.026);
        col = mix(col, vec3f(0.62, 0.68, 0.76), ag_nav_word(p, vec2f(-0.3, foot), vec2f(0.022, 0.045), 5u, f));
        let hour = ag_nav_row(1u).x;
        let h = (u32(hour) + 11u) % 12u + 1u;
        let m = u32(fract(hour) * 60.);
        let size = vec2f(0.024, 0.048);
        var ink = 0.;
        if (h >= 10u) {
            ink = ag_screen_char(p, vec2f(0.60, foot), size, h / 10u, f);
        }
        ink += ag_screen_char(p, vec2f(0.66, foot), size, h % 10u, f)
            + ag_screen_char(p, vec2f(0.77, foot), size, m / 10u, f)
            + ag_screen_char(p, vec2f(0.83, foot), size, m % 10u, f);
        let dots = vec2f(abs(p.x - 0.715), abs(abs(p.y - foot) - 0.022));
        ink += 1. - smoothstep(0.006, 0.006 + f, max(dots.x, dots.y));
        col = mix(col, vec3f(0.95), min(ink, 1.));
    }
    return col * mix(0.45, 1.0, light);
}
