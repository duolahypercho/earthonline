fn skin_real_bump(n: vec3<f32>, q: vec3<f32>, strength: f32) -> vec3<f32> {
    let t = normalize(cross(n, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-4, 0.0, 0.0));
    let b = cross(n, t);
    let h = pp_real_vnoise(q);
    let slope = vec2<f32>(pp_real_vnoise(q + t * 0.35), pp_real_vnoise(q + b * 0.35)) - vec2<f32>(h);
    return normalize(n - (t * slope.x + b * slope.y) * strength);
}

// Colour, shine and relief that change from place to place, all from the bind pose's place
// (metres). `footprint` the pixel's size on it (m): each size of detail leaves before it
// would shimmer. `cooked` the swatch's roughness: a nail keeps its own shine.
fn skin_real(given: Surface, p: vec3<f32>, footprint: f32, cooked: f32) -> Surface {
    var s = given;
    let fine = 1.0 - smoothstep(0.0007, 0.002, footprint);
    let middle = 1.0 - smoothstep(0.002, 0.006, footprint);
    let broad = 1.0 - smoothstep(0.008, 0.03, footprint);
    let blood = (pp_real_vnoise(p * 55.0) - 0.5) * broad;
    let freckle = (pp_real_vnoise(p * 190.0 + vec3<f32>(7.1, 3.3, 9.7)) - 0.5) * middle;
    s.albedo *= vec3<f32>(1.0) + blood * vec3<f32>(0.12, -0.03, -0.04) + freckle * vec3<f32>(0.10);
    if (cooked < 0.45) {
        return s;
    }
    let head = smoothstep(1.50, 1.54, p.y);
    let front = head * smoothstep(0.05, 0.09, p.z);
    let cheek = front * max(0.0, 1.0 - length((vec2<f32>(abs(p.x), p.y) - vec2<f32>(0.048, 1.622)) * vec2<f32>(36.0, 44.0)));
    let nose = front * max(0.0, 1.0 - length((p.xy - vec2<f32>(0.0, 1.628)) * vec2<f32>(55.0, 36.0)));
    let forehead = front * max(0.0, 1.0 - length((p.xy - vec2<f32>(0.0, 1.697)) * vec2<f32>(20.0, 30.0)));
    let ear = head * smoothstep(0.064, 0.074, abs(p.x)) * smoothstep(1.595, 1.615, p.y) * smoothstep(1.69, 1.665, p.y);
    // the hands, held out low in the bind pose
    let hand = smoothstep(0.50, 0.58, abs(p.x)) * (1.0 - head);
    let red = clamp(cheek + nose + ear + 0.6 * hand, 0.0, 1.0);
    s.albedo *= mix(vec3<f32>(1.0), vec3<f32>(1.035, 0.965, 0.965), red);

    // Smoother where it is oily (nose, forehead), rougher on the cheek, broken up pore by pore.
    let pore = pp_real_vnoise(p * 430.0) - 0.5;
    let oil = pp_real_vnoise(p * 120.0 + vec3<f32>(2.9, 8.3, 1.7)) - 0.5;
    let base = mix(0.53, 0.50, head) + 0.04 * cheek - 0.09 * nose - 0.07 * forehead;
    s.rough = clamp(base + oil * 0.12 * middle + pore * 0.16 * fine, mix(0.40, 0.47, hand), 0.62);
    s.n = skin_real_bump(s.n, p * 430.0, 0.12 * fine);
    s.n = skin_real_bump(s.n, p * 150.0, 0.07 * middle);
    // pores and creases hold their own shade
    s.ao *= 1.0 + 0.28 * min(pore, 0.0) * fine + 0.08 * min(oil, 0.0) * middle;
    return s;
}

fn skin_real_strands(round: vec2<f32>, down: f32) -> vec3<f32> {
    return vec3<f32>(
        pp_real_vnoise(vec3<f32>(round.x * 13.0, down * 42.0, round.y * 13.0)),
        pp_real_vnoise(vec3<f32>(round.x * 48.0, down * 85.0 + 5.0, round.y * 48.0)),
        pp_real_vnoise(vec3<f32>(round.x * 150.0, down * 120.0 + 9.0, round.y * 150.0)),
    ) - vec3<f32>(0.5);
}

fn skin_real_hair(given: Surface, p: vec3<f32>, footprint: f32) -> Surface {
    var s = given;
    // The view's contrast curve deepens a colour: an auburn six times as red as green came out so.
    let y = max(dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let paler = pow(max(s.albedo / y, vec3<f32>(1e-3)), vec3<f32>(0.55));
    s.albedo = paler * (y / dot(paler, vec3<f32>(0.2126, 0.7152, 0.0722)));
    let fade = vec3<f32>(1.0 - smoothstep(0.003, 0.009, footprint), 1.0 - smoothstep(0.0009, 0.0025, footprint), 1.0 - smoothstep(0.0003, 0.0009, footprint));
    if (fade.x <= 0.0) {
        return s;
    }
    let d = p - vec3<f32>(0.0, 1.66, -0.02);
    let r = length(d.xz);
    let down = r - d.y;
    let turn = 6.0 * (0.12 - min(down + 0.10, 0.12)) + 0.16 * (pp_real_vnoise(p * 30.0) - 0.5);
    let c = cos(turn);
    let q = sin(turn);
    let away = d.xz / max(r, 1e-3);
    let round = vec2<f32>(away.x * c - away.y * q, away.x * q + away.y * c);
    let here = skin_real_strands(round, down) * fade;
    let beside = skin_real_strands(round + vec2<f32>(-round.y, round.x) * 0.006, down) * fade;
    s.albedo *= max(0.3, 1.0 + dot(here, vec3<f32>(0.55, 0.75, 0.9)));
    s.rough = clamp(0.645 - 0.10 * (here.x + here.y), 0.56, 0.74);
    // each lock and strand is round across its run
    let across = cross(s.n, vec3<f32>(0.0, 1.0, 0.0));
    let slope = dot(beside - here, vec3<f32>(2.2, 1.1, 0.45));
    s.n = normalize(s.n - across / max(length(across), 1e-3) * slope);
    // between the locks it is darker
    s.ao *= 1.0 + 0.5 * min(here.x, 0.0) + 0.4 * min(here.y, 0.0);
    return s;
}
