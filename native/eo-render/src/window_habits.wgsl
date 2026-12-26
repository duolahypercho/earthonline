// (`--window-habits`) Lamps, coverings and televisions as people keep them (window_habits.rs, which
// writes the tables above with their sources). Shared by the painted rooms (rooms.wgsl) and the near
// 3D ones (hybrid_rooms_draw.wgsl). A room's own space, metres: x along it, y over its floor, z in
// from the glass.

// A home's lamp, kelvin, from two rolls. Measured on two licensed night photographs of facades
// (anchored on 2900 K for their median): 14 % under 2500 K, 69 % to 3300, 14 % to 4500, 3 % over.
// estimate: the last taken as 7 %, for the cold LED lamps sold since those were made.
fn wh_home_kelvin(roll: f32, sub: f32) -> f32 {
    if (roll < 0.14) { return mix(2200.0, 2500.0, sub); }
    if (roll < 0.78) { return mix(2550.0, 3200.0, sub); }
    if (roll < 0.93) { return mix(3300.0, 4400.0, sub); }
    return mix(4700.0, 6300.0, sub);
}

// The lamps of a room by its kind (0 home, 1 shop, 2 office, 3 lobby) and their draw `key`: the
// spreads of rooms.wgsl `rm_atlas_lamp_tint` (`--window-glass`), kelvin.
fn wh_kelvin(kind: u32, key: u32) -> f32 {
    let roll = bh_r(key, 122u);
    let sub = bh_r(key, 123u);
    if (kind == 1u) {
        return select(select(mix(3800.0, 4100.0, sub), mix(3300.0, 3600.0, sub), roll < 0.85), mix(2900.0, 3100.0, sub), roll < 0.55);
    }
    if (kind == 2u) {
        return select(select(mix(4000.0, 4300.0, sub), mix(2900.0, 3200.0, sub), roll < 0.90), mix(3500.0, 4000.0, sub), roll < 0.70);
    }
    if (kind == 3u) {
        return select(mix(3500.0, 4000.0, sub), mix(2800.0, 3100.0, sub), roll < 0.6);
    }
    return wh_home_kelvin(roll, sub);
}

// this hour's row of WH_HOURS
fn wh_now() -> vec3<f32> {
    let q = bh_hour();
    return mix(WH_HOURS[u32(q.x)], WH_HOURS[u32(q.y)], q.z);
}

// Whether lamps of the draw `key` are on by day: offices' and shops' by the hour, a lobby's all but
// always, no home's.
fn wh_by_day(kind: u32, key: u32) -> bool {
    let h = wh_now();
    return kind != 0u && bh_r(key, 131u) < select(select(h.x, h.y, kind == 1u), 0.98, kind == 3u);
}

// radiance units per cd/m2 this frame: the daylight's by day, the lamps' at night
// (garage_lights.rs `gl_units`)
fn wh_units() -> f32 {
    let w = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
    return WH_DAY_UNITS * pow(max(skyu.bloom_w2.z / WH_DAY_UNITS, 1.0), w);
}

// ---- coverings ----

struct WhCover {
    kind: u32,        // 0 none, 1 slats, 2 cloth (curtains, vertical blinds), 3 a shade, 4 a sheer
    drop: f32,        // slats, shade: how far down the window, 0 to 1
    lr: vec2<f32>,    // cloth: how far across from either side
    gap: f32,         // what is seen between the slats or through the weave
    tau: f32,         // the share of the room's light that comes through the material
    col: vec3<f32>,   // toward the street
};

// estimate: the room's light that comes through closed slats, lined or unlined cloth, a cellular or
// roller shade and a sheer, in a light colour; a dark one keeps most of it
const WH_THROUGH = array<f32, 5>(0.0, 0.05, 0.20, 0.30, 0.45);

// The covering of the window `key` at this hour. Everyone's stays as it was left; a few come down in
// the evening and go up in the morning.
fn wh_cover(key: u32) -> WhCover {
    var c: WhCover;
    let own = bh_r(key, 101u);
    if (own < WH_BARE) { return c; }
    let q = (own - WH_BARE) / (1.0 - WH_BARE);
    c.kind = 1u + select(0u, 1u, q > WH_KINDS.x) + select(0u, 1u, q > WH_KINDS.y) + select(0u, 1u, q > WH_KINDS.z);
    let h = look.rooms_work.w / 3600.0;
    let evening = max(smoothstep(17.0, 20.0, h), 1.0 - smoothstep(6.0, 9.0, h));
    let stand = mix(WH_BY_DAY, WH_BY_NIGHT, evening);
    let s = bh_r(key, 102u);
    // half drawn is anywhere from a fifth to most of the way. estimate
    let part = mix(0.2, 0.85, bh_r(key, 103u)) * smoothstep(stand.x, stand.x + 0.002, s);
    let drawn = mix(part, 1.0, smoothstep(stand.y, stand.y + 0.002, s));
    let v = bh_r(key, 104u);
    if (c.kind == 1u || c.kind == 3u) {
        c.drop = max(drawn, 0.06); // (raised, it hangs as a stack at the head)
    } else if (c.kind == 2u) {
        // each half goes its own way; pushed back, it stacks at the jambs
        let far = clamp(vec2<f32>(drawn) * mix(vec2<f32>(1.5, 0.5), vec2<f32>(0.5, 1.5), v), vec2<f32>(0.0), vec2<f32>(1.0));
        c.lr = mix(vec2<f32>(0.06, 0.12), vec2<f32>(0.505), select(far, vec2<f32>(1.0), drawn > 0.99));
    } else {
        c.drop = 1.0; // a sheer hangs across all day
    }
    // light, medium, dark
    let shade = bh_r(key, 105u);
    let light = mix(vec3<f32>(0.74, 0.73, 0.70), vec3<f32>(0.68, 0.63, 0.54), v);
    var medium = vec3<f32>(0.42, 0.36, 0.29);
    if (v > 0.35) { medium = vec3<f32>(0.33, 0.36, 0.38); }
    if (v > 0.7) { medium = vec3<f32>(0.40, 0.27, 0.22); }
    let dark = mix(vec3<f32>(0.12, 0.08, 0.05), vec3<f32>(0.06, 0.07, 0.10), step(0.5, v));
    c.col = select(select(dark, medium, shade < WH_SHADES.y), light, shade < WH_SHADES.x);
    c.tau = WH_THROUGH[c.kind] * mix(0.7, 1.3, bh_r(key, 106u)) * select(select(0.15, 0.5, shade < WH_SHADES.y), 1.0, shade < WH_SHADES.x);
    if (c.kind == 1u) {
        c.gap = mix(0.05, 0.55, bh_r(key, 107u)) * mix(1.0, 0.35, evening); // estimate: tilted open by day, shut at night
    } else if (c.kind == 4u) {
        c.gap = 0.45;
    }
    return c;
}

// ---- televisions ----

struct WhScreen {
    lm: f32,          // its light, lumens; 0: none on
    at: vec3<f32>,    // its middle, on the left or the right wall
    side: f32,        // the way it faces along x
    kelvin: f32,
};

// The television on in the room `key`, `lit` whether its lamps are on, `size` the room's.
fn wh_screen(key: u32, lit: f32, size: vec3<f32>) -> WhScreen {
    var s: WhScreen;
    let share = wh_now().z;
    let lamps = clamp(look.rooms_env.y, 0.05, 0.9);
    let odds = select(share * WH_IN_THE_DARK / (1.0 - lamps), share * (1.0 - WH_IN_THE_DARK) / lamps, lit > 0.5);
    if (bh_r(key, 111u) >= odds) { return s; }
    // a new shot every 3 to 5 s, each as bright and as cold as its picture. estimate: a third to
    // twice the mean, 6500 K (a set's own white) to 9000
    let t = floor(skyu.wet.w / mix(3.0, 5.0, bh_r(key, 112u)));
    let shot = bh_key(key, 1000u + u32(t));
    let r = bh_r(shot, 1u);
    s.lm = WH_SCREEN_LM * mix(0.35, 1.9, r * sqrt(r));
    s.kelvin = mix(6500.0, 9000.0, bh_r(shot, 2u));
    s.side = select(-1.0, 1.0, bh_r(key, 113u) < 0.5);
    s.at = vec3<f32>(select(size.x, 0.0, s.side > 0.0), 1.1, size.z * mix(0.4, 0.65, bh_r(key, 114u)));
    return s;
}

// its light on a surface, lux: straight from the screen (a flat, even emitter), and off the walls
fn wh_screen_e(s: WhScreen, size: vec3<f32>, p: vec3<f32>, n: vec3<f32>) -> f32 {
    let area = 2.0 * (size.x * size.y + size.y * size.z + size.z * size.x);
    let to = s.at - p;
    let d2 = max(dot(to, to), 0.3);
    let w = to * inverseSqrt(d2);
    // (half of the light a room's surfaces get goes on, rooms.rs RW_ROOM_R)
    return s.lm * (max(-w.x * s.side, 0.0) * max(dot(w, n), 0.0) / (3.14159265 * d2) + 1.0 / area);
}
