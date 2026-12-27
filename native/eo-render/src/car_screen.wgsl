// (`--car-hud`) The centre screen's navigation picture: the real streets round the car, its nose
// up, the next street over the top edge, this street and the time along the foot. A light map by
// day and a dark, dimmer one by night, as car screens change by themselves. The rows are written by the host (eo-ui nav.rs) into the last
// AG_NAV_SLOTS slots of `ag_agents`; without its mark the old picture stays.

const AG_NAV_MAGIC: f32 = 30519.0;
const AG_NAV_HEADER: u32 = 12u;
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
    let car = vec2f(0.15, -0.12 * aspect);
    let at = (p - car) * AG_NAV_RANGE;
    let px = max(f * AG_NAV_RANGE, 0.5);
    let majors = AG_NAV_HEADER + u32(head.y);
    let count = AG_NAV_HEADER + min(u32(head.z), AG_NAV_SLOTS * 4u - AG_NAV_HEADER);
    let way = count + min(u32(ag_nav_row(1u).w), AG_NAV_SLOTS * 4u - count);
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
    var route = 1e4;
    for (var i = count; i < way; i++) {
        let s = ag_nav_row(i);
        let e = s.zw - s.xy;
        let t = clamp(dot(at - s.xy, e) / max(dot(e, e), 1e-4), 0., 1.);
        route = min(route, distance(at, s.xy + t * e));
    }
    let minor = 1. - smoothstep(3.6, 3.6 + px, near.y);
    let case_ = 1. - smoothstep(7.6, 7.6 + px, near.x);
    let major = 1. - smoothstep(6.0, 6.0 + px, near.x);
    var col = mix(vec3f(0.010, 0.015, 0.026), vec3f(0.56, 0.57, 0.53), light);
    col = mix(col, mix(vec3f(0.22, 0.27, 0.35), vec3f(0.92, 0.93, 0.94), light), minor);
    col = mix(col, mix(vec3f(0.004, 0.006, 0.01), vec3f(0.42, 0.36, 0.22), light), case_);
    col = mix(col, mix(vec3f(0.62, 0.66, 0.72), vec3f(0.95, 0.78, 0.36), light), major);
    col = mix(col, mix(vec3f(0.10, 0.45, 0.95), vec3f(0.03, 0.22, 0.85), light), 1. - smoothstep(4.5, 4.5 + px, route));
    // the car: an arrow with a soft ring
    let q = (p - car) * 10.;
    let ring = length(q);
    col = mix(col, vec3f(0.55, 0.30, 0.10), (1. - smoothstep(0.55, 1.0, ring)) * 0.55);
    let arrow = step(-0.45, q.y) * step(q.y, 0.65) * step(abs(q.x), (0.65 - q.y) * 0.45) * step(-0.45 + 0.6 * (0.3 - abs(q.x)), q.y);
    col = mix(col, mix(vec3f(1.), vec3f(0.02, 0.05, 0.16), light), arrow);
    // the next street in a band along the top, this one and the time along the foot
    let top = aspect - 0.11;
    let foot = -aspect + 0.09;
    let turn = ag_nav_row(8u);
    if (p.y > aspect - 0.22) {
        // (the band stays dark by day: the turn to take is read at a glance)
        col = mix(vec3f(0.018, 0.024, 0.036), vec3f(0.02, 0.09, 0.16), light);
        let code = u32(turn.x);
        col = mix(col, vec3f(0.95), ag_nav_word(p, vec2f(select(0., 0.27, code > 0u), top), vec2f(0.028, 0.055), 2u, f));
        // the way to turn: ahead, or the marked way's next turn with its distance
        var a = (p - vec2f(-0.87, top)) * 14.;
        // (the mark's point is at +y; turning the pixel clockwise turns the point left)
        if (code == 1u) {
            a = vec2f(a.y, -a.x);
        }
        if (code == 2u) {
            a = vec2f(-a.y, a.x);
        }
        if (code == 3u) {
            a = -a;
        }
        var mark = step(abs(a.x), 0.8 - a.y) * step(-0.1, a.y) * step(a.y, 0.8) + step(abs(a.x), 0.22) * step(-0.8, a.y) * step(a.y, -0.1);
        if (code == 4u) {
            mark = 1. - step(0.55, length(a));
        }
        col = mix(col, vec3f(0.95, 0.62, 0.25), min(mark, 1.));
        if (code > 0u) {
            col = mix(col, vec3f(0.95, 0.62, 0.25), ag_nav_distance(p, vec2f(-0.66, top), turn.y, u32(turn.z), f));
        }
    }
    if (p.y < -aspect + 0.18) {
        col = mix(vec3f(0.012, 0.016, 0.026), vec3f(0.86, 0.87, 0.88), light);
        col = mix(col, mix(vec3f(0.62, 0.68, 0.76), vec3f(0.05, 0.06, 0.08), light), ag_nav_word(p, vec2f(0.12, foot), vec2f(0.022, 0.045), 5u, f));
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
        col = mix(col, mix(vec3f(0.95), vec3f(0.02), light), min(ink, 1.));
    }
    return col;
}

// The next turn's distance from `c`: up to three digits, one decimal for miles and kilometres,
// and the unit (0 ft, 1 mi, 2 m, 3 km).
fn ag_nav_distance(p: vec2f, c: vec2f, value: f32, unit: u32, f: f32) -> f32 {
    let size = vec2f(0.022, 0.044);
    let tenth = unit == 1u || unit == 3u;
    var v = u32(select(value, value * 10., tenth) + 0.5);
    var ink = 0.;
    var x = c.x + 0.12;
    for (var i = 0u; i < 4u; i++) {
        ink += ag_screen_char(p, vec2f(x, c.y), size, v % 10u, f);
        v /= 10u;
        x -= 0.052;
        if (tenth && i == 0u) {
            ink += 1. - smoothstep(0.006, 0.006 + f, max(abs(p.x - x - 0.014), abs(p.y - c.y + 0.038)));
            x -= 0.022;
        }
        if (v == 0u && (!tenth || i > 0u)) {
            break;
        }
    }
    // F T, M I, M, K M as `ag_nav_char` numbers the letters
    var units = array<vec2u, 4>(vec2u(15u, 26u), vec2u(21u, 33u), vec2u(21u, 255u), vec2u(19u, 21u));
    let u = units[min(unit, 3u)];
    ink += ag_nav_char(p, vec2f(c.x + 0.18, c.y), size * 0.8, u.x, f) + ag_nav_char(p, vec2f(c.x + 0.222, c.y), size * 0.8, u.y, f);
    return min(ink, 1.);
}

// The cluster's tell-tales, lit from the car's own flags (eo-player car_lights): arrows that
// flash, and the side (green), low (green) and high (blue) beam lamps. `p` is -1..1 across and
// up a dial's face or a cluster screen; `place` 0 the speed dial (arrows), 1 the engine dial
// (lamps), 2 a screen (both). The colour is a share of the tell-tale's own light.
fn ag_tell(p: vec2f, flags: u32, place: u32, f: f32) -> vec3f {
    let green = vec3f(0.05, 0.85, 0.20);
    var col = vec3f(0.);
    let y = select(-0.68, 0.72, place == 2u);
    let e = max(f, 0.01);
    if (place != 1u && (flags & (1u << 17u)) != 0u) {
        for (var i = 0u; i < 2u; i++) {
            let right = i == 1u;
            if ((flags & select(AG_FLAG_TURN_LEFT, AG_FLAG_TURN_RIGHT, right)) != 0u) {
                // mirrored so that each arrow points outwards
                var a = (p - vec2f(select(-0.24, 0.24, right), y)) / 0.11;
                a.x *= select(-1., 1., right);
                let head = step(0., a.x) * step(a.x + abs(a.y), 1.);
                let stem = step(-0.9, a.x) * step(a.x, 0.) * step(abs(a.y), 0.36);
                col += green * max(head, stem);
            }
        }
    }
    if (place != 0u && (flags & (1u << 20u)) != 0u) {
        let low = (flags & (1u << 21u)) != 0u;
        let high = (flags & (1u << 22u)) != 0u;
        let side = (flags & (1u << 23u)) != 0u;
        if (low || high || side) {
            let c = select(green, vec3f(0.10, 0.30, 1.0), high);
            let a = (p - vec2f(0., y)) / 0.12;
            // a lamp's D, and its rays: level for the high beam, falling for the low
            let lamp = step(0., a.x) * (1. - smoothstep(0.75, 0.75 + e * 8., length(a * vec2f(1.3, 1.))));
            var rays = 0.;
            for (var i = -1; i <= 1; i++) {
                let slope = select(0., 0.35, low && !high);
                let line = a.y - f32(i) * 0.42 - (a.x + 0.3) * slope;
                rays = max(rays, step(-1.2, a.x) * step(a.x, -0.2) * (1. - step(0.11, abs(line))));
            }
            col += c * max(lamp, rays);
        }
    }
    return min(col, vec3f(1.));
}

// The fuel (part 30) or temperature (31) needle of the car at `at`: its pivot in the body and
// its turn from the empty or cold end, clockwise as the driver sees it; w below 0: none. The
// cook parks both needles at that end (eo-agents cockpit.rs `add_dial_faces`).
fn ag_nav_needle(part: u32, at: vec2f) -> vec4f {
    if (!ag_nav_ready(at)) {
        return vec4f(-1.);
    }
    let temp = part == 31u;
    let share = ag_nav_row(9u)[select(0u, 1u, temp)];
    let pivot = ag_nav_row(select(10u, 11u, temp));
    return vec4f(pivot.xyz, select(-1., clamp(share, 0., 1.) * 4.71239, pivot.w > 0.));
}

// Light levels of the car's displays in cd/m2, day and night, after real cars' (screens 500 to
// 1000 by day, 5 to 30 dimmed at night; a cluster's numerals the brightest part of it, its
// needles a little more). Between the two by the sun's height, in even ratios.
const AG_SCREEN_NITS: vec2f = vec2f(900., 20.);
const AG_DIAL_NITS: vec2f = vec2f(600., 30.);
const AG_NEEDLE_NITS: vec2f = vec2f(800., 45.);
const AG_TELL_NITS: vec2f = vec2f(900., 40.);

fn ag_display_units(nits: vec2f) -> f32 {
    let light = smoothstep(-0.05, 0.12, look.sun.y);
    return nits.y * pow(nits.x / nits.y, light) * ag_screen_unit();
}

// The screen's picture as light: its white (0.95) at the screen's level.
fn ag_screen_light(picture: vec3f) -> vec3f {
    return picture * (ag_display_units(AG_SCREEN_NITS) / 0.95);
}

// A dial's marks; kind 4 is a needle, lit all over (eo-agents cockpit.rs `lit_needles`).
fn ag_dial_marks(p: vec2f, par: vec4f, f: f32) -> vec2f {
    if (u32(par.x * 4. + 0.5) == 4u) {
        return vec2f(1., 0.);
    }
    return ag_dial_face(p, par, f);
}

// A colour at `nits`: scaled to unit brightness first.
fn ag_lit(c: vec3f, nits: vec2f) -> vec3f {
    return c * (ag_display_units(nits) / max(dot(c, vec3f(0.2126, 0.7152, 0.0722)), 0.05));
}

// What a dial's face or a needle gives off: numerals and marks, the red line, and on the two
// large dials their tell-tales: indicators on the speed dial, the lamps and the handbrake on the
// engine's, a car with something open under the speed dial's hub.
fn ag_dial_light(p: vec2f, par: vec4f, marks: vec2f, a: AgAgent, parked: bool, f: f32) -> vec3f {
    if (parked) {
        return vec3f(0.);
    }
    let kind = u32(par.x * 4. + 0.5);
    if (kind == 4u) {
        return ag_lit(vec3f(1.0, 0.36, 0.10), AG_NEEDLE_NITS);
    }
    var out = ag_lit(vec3f(1.), AG_DIAL_NITS) * marks.x * (1. - marks.y) + ag_lit(vec3f(1.0, 0.05, 0.03), AG_DIAL_NITS) * marks.y;
    if (kind > 1u) {
        return out;
    }
    let tell = ag_tell(p, a.flags, kind, f);
    if (dot(tell, vec3f(1.)) > 0.01) {
        out = ag_lit(tell, AG_TELL_NITS);
    }
    if (!ag_nav_ready(a.pos.xz)) {
        return out;
    }
    let state = ag_nav_row(9u);
    let at = p - vec2f(0., 0.34);
    if (kind == 1u && state.z > 0.5) {
        // the handbrake: a P in a ring, red
        let ring = 1. - smoothstep(0.015, 0.015 + f, abs(length(at) - 0.16));
        let letter = ag_screen_char(at, vec2f(0.), vec2f(0.055, 0.085), 23u, f);
        let ink = min(ring + letter, 1.);
        if (ink > 0.01) {
            out = ag_lit(vec3f(1.0, 0.04, 0.02), AG_TELL_NITS) * ink;
        }
    }
    // the engine lamp: the block, its cap and its two ends, amber
    if (kind == 1u && (u32(state.w) & 64u) != 0u) {
        let e = p - vec2f(0., -0.36);
        let box = max(abs(e.x) - 0.12, abs(e.y) - 0.07);
        let cap = min(max(abs(e.x) - 0.07, abs(e.y - 0.12) - 0.014), max(abs(e.x) - 0.018, abs(e.y - 0.09) - 0.03));
        let ends = min(max(abs(e.x + 0.165) - 0.016, abs(e.y) - 0.06), max(abs(e.x - 0.175) - 0.022, abs(e.y + 0.01) - 0.075));
        let ink = 1. - smoothstep(0., f, min(box, min(cap, ends)));
        if (ink > 0.01) {
            out = ag_lit(vec3f(1.0, 0.45, 0.0), AG_TELL_NITS) * ink;
        }
    }
    let open = u32(state.w) & 63u;
    if (kind == 0u && open != 0u) {
        // the car from above, and what stands open swung out of it
        let q = vec2f(abs(at.x), at.y);
        let body = 1. - smoothstep(0.014, 0.014 + f, abs(length(max(abs(at) - vec2f(0.035, 0.11), vec2f(0.))) - 0.045));
        var leaf = 0.;
        for (var i = 0u; i < 6u; i++) {
            if ((open & (1u << i)) == 0u) {
                continue;
            }
            if (i < 4u) {
                // FL, FR, RL, RR: the car's left is the driver's left as they sit
                let side = select(1., -1., (i & 1u) == 0u);
                let hinge = vec2f(0.082 * side, select(-0.02, 0.085, i < 2u));
                let tip = hinge + vec2f(0.085 * side, -0.075);
                let e = tip - hinge;
                let t = clamp(dot(at - hinge, e) / dot(e, e), 0., 1.);
                leaf = max(leaf, 1. - smoothstep(0.018, 0.018 + f, distance(at, hinge + t * e)));
            } else {
                // the boot behind, the bonnet ahead
                let y = select(0.205, -0.205, i == 4u);
                leaf = max(leaf, (1. - smoothstep(0.018, 0.018 + f, abs(at.y - y))) * step(q.x, 0.07));
            }
        }
        if (leaf > 0.01) {
            out = ag_lit(vec3f(1.0, 0.33, 0.02), AG_TELL_NITS) * leaf;
        } else if (body > 0.01) {
            out = ag_lit(vec3f(1.), AG_DIAL_NITS) * body;
        }
    }
    return out;
}

// A fuel or temperature needle's vertex `p` (body space) of the agent `i`, turned by the reading
// about the face's axis (the speedometer's).
fn ag_nav_turn(p: vec3f, part: u32, i: u32) -> vec3f {
    let a = ag_agents[i];
    let n = ag_nav_needle(part, a.pos.xz);
    let head = ag_bones[arrayLength(&ag_bones) - 1u];
    if (n.w < 0. || head.z != 27041.0 || f32(a.model) >= head.y) {
        return p;
    }
    let axis = ag_bones[u32(head.x) + a.model * 8u + 3u].xyz;
    if (dot(axis, axis) < 0.5) {
        return p;
    }
    return n.xyz + ag_rotate_axis(p - n.xyz, axis, cos(n.w), sin(n.w));
}
