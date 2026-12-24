// (`--pane-weather`, pane_weather.rs) What the weather puts on window glass: rain on the outer face,
// condensation on the inner one. The constants (PW_*) and their sources are in pane_weather.rs.
//
//  * `pw_kit` or `pw_world` finds this pixel's sheet of glass and works out its water and its fog;
//  * `pw_room_dir` bends the look into a painted room (rooms.wgsl) through them;
//  * `pw_finish` puts them on the finished glass: what a see-through pane lets by, the drops' own
//    mirror, the mirror they break.
//
// `pw_rain`, `pw_beads`, `pw_runs`, `pw_bend` and `pw_margin` take plain numbers (metres on the sheet,
// an outward normal, a rate), so any other glass can call them.

// a sheet of glass and where the pixel is on it
struct PwPane {
    at: vec2<f32>,   // metres across and up from the sheet's lower corner
    size: vec2<f32>, // its width and height, m
    head: f32,       // metres under the head of its window (99: it runs on up the wall)
    seed: f32,       // the sheet's own roll
    window: f32,     // its window's
    area: f32,       // its window's area, m2
};

// what this pixel has, set by `pw_set`
var<private> pw_ready: bool = false;
var<private> pw_px: vec2<f32>;
var<private> pw_slope: vec2<f32> = vec2<f32>(0.0); // the slope of the water's surface: along the glass, up
var<private> pw_drop: f32 = 0.0;  // the share under drops drawn one by one
var<private> pw_fine: f32 = 0.0;  // the share under drops smaller than the pixel
var<private> pw_fog: f32 = 0.0;   // the share under condensation
var<private> pw_sky: vec4<f32> = vec4<f32>(0.5, 0.0, 0.5, 0.0); // the sky the pane sees (ambient.wgsl)

// three draws in [0, 1) for a cell (pcg3d, Jarzynski and Olano 2020)
fn pw_hash(cell: vec2<f32>, seed: f32) -> vec3<f32> {
    var q = vec3<u32>(u32(i32(cell.x)), u32(i32(cell.y)), u32(clamp(seed, 0.0, 64.0) * 65536.0));
    q = q * 1664525u + vec3<u32>(1013904223u);
    q.x = q.x + q.y * q.z;
    q.y = q.y + q.z * q.x;
    q.z = q.z + q.x * q.y;
    q = q ^ (q >> vec3<u32>(16u));
    q.x = q.x + q.y * q.z;
    q.y = q.y + q.z * q.x;
    q.z = q.z + q.x * q.y;
    return vec3<f32>(q >> vec3<u32>(8u)) / 16777216.0;
}

// ---- the rain that reaches the glass ----

// The open sky a wall point sees toward `from_sky`, against a wall with nothing before it (0 under a
// deck, in a tunnel or underground), and its height over the ground, m.
fn pw_open(pos: vec3<f32>, n: vec3<f32>, from_sky: vec3<f32>) -> vec2<f32> {
    var open = vec2<f32>(1.0, PW_Z_MIN);
    if (amb_on() && !lk_regional_view()) {
        let p = pos + n * PW_OUT_M;
        let pl = amb_plane(p.xz);
        let h = p.y - pl.z;
        if (h < -2.0) {
            return vec2<f32>(0.0, PW_Z_MIN);
        }
        var near = 0.0;
        if (AMB_SHADER_LEVELS > 1u) {
            near = amb_edge(amb_rect(look.lx[10].z, look.lx[10].w), p.xz);
        }
        var far = 0.0;
        if (AMB_SHADER_LEVELS > 0u && near < 1.0) {
            far = amb_edge(amb_rect(look.lx[10].x, look.lx[10].y), p.xz);
        }
        pw_sky = amb_sample_at(p.xz, h, pl, far, near);
        let overhead = smoothstep(0.04, 0.16, pw_sky.x + pw_sky.z);
        open = vec2<f32>(overhead * clamp(2.0 * amb_vis(pw_sky, from_sky), PW_HIDDEN, 1.0), h);
    }
// sf:PANE_WEATHER&INTERIOR_VOLUMES+
    // a pane between two rooms
    open.x = open.x * (1.0 - clamp(iv_eval(pos + n * 0.6).seal_sky, 0.0, 1.0));
// sf:PANE_WEATHER+
    return open;
}

// Whether something stands over the glass within a few metres, up the rain's path (an awning, a hood,
// a balcony). Only the traced panes know (look.rs `city_shader_source_blend_rt` gives this its ray).
fn pw_covered(p: vec3<f32>, from_sky: vec3<f32>) -> f32 {
    return 0.0; // PW_COVER_RAY
}

// Rain on a wall, litres a square metre an hour (ISO 15927-3): `rate` mm/h, `into` the wind's speed
// at the wall, m/s, `h` metres over the ground.
fn pw_wall_rain(rate: f32, into: f32, h: f32) -> f32 {
    return PW_ISO * PW_WALL * into * pow(max(rate, 1e-4), PW_RATE_POW) * PW_KR * log(max(h, PW_Z_MIN) / PW_Z0);
}

// ---- drops ----

// The slope of a drop's surface at `q` (0 its middle, 1 its rim): a cap, flatter above where the drop
// pulls away from the glass and steeper below where it leans.
fn pw_cap(q: vec2<f32>) -> vec2<f32> {
    let k = q * mix(PW_SIN_BELOW, PW_SIN_ABOVE, 0.5 + 0.5 * clamp(q.y, -1.0, 1.0));
    return k / sqrt(max(1.0 - dot(k, k), 0.1));
}

// Sitting drops, at most one to a cell of `cell` m, radii `r0` to `r1`: the slope (xy) and the share of
// the pixel under one (z). `level` 0 to 1 how much water stands, `falling` 0 to 1 whether more lands
// (a drop then grows as rain lands on it, runs off and starts again), `clock` seconds, `fw` the pixel, m.
fn pw_beads(at: vec2<f32>, cell: f32, r0: f32, r1: f32, share: f32, seed: f32, level: f32, falling: f32, clock: f32, fw: f32) -> vec3<f32> {
    let g = floor(at / cell);
    let h = pw_hash(g, seed);
    let there = clamp((share * level - h.z) * 8.0, 0.0, 1.0);
    if (there <= 0.0) {
        return vec3<f32>(0.0);
    }
    let k = pw_hash(g, seed + 7.0);
    let full = mix(r0, r1, k.x * k.x);
    let age = fract(clock / mix(PW_LIFE_S.x, PW_LIFE_S.y, k.y) + k.z);
    let r = full * there * mix(1.0, pow(age, 1.0 / 3.0), falling);
    let q = (at - (g + 0.5) * cell - (h.xy - 0.5) * (cell - 2.0 * full)) / max(r, 1e-5);
    let d = length(q);
    let cover = clamp((1.0 - d) * r / max(fw, 1e-5) + 0.5, 0.0, 1.0) * min(2.0 * r / max(fw, 1e-5), 1.0);
    if (cover <= 0.0) {
        return vec3<f32>(0.0);
    }
    return vec3<f32>(pw_cap(q / max(d, 1.0)), cover);
}

struct PwRun {
    water: vec3<f32>, // as `pw_beads`
    wiped: f32,       // the share of the drops it has taken with it here
};

// Drops that run: one at a time down each column of PW_RUN_M, sticking and slipping, taking the drops in
// its way and leaving a wet trail that breaks up into beads. `share` of the columns have one now; a
// trail lasts `trail_s` seconds; `clock` runs slower for a slower film.
fn pw_runs(at: vec2<f32>, height: f32, seed: f32, share: f32, clock: f32, trail_s: f32, fw: f32) -> PwRun {
    var o: PwRun;
    o.water = vec3<f32>(0.0);
    o.wiped = 0.0;
    let col = floor(at.x / PW_RUN_M);
    let h = pw_hash(vec2<f32>(col, -3.0), seed + 13.0);
    let period = mix(PW_RUN_S.x, PW_RUN_S.y, h.x);
    let turn = clock / period + h.y;
    let k = pw_hash(vec2<f32>(col, floor(turn)), seed + 17.0);
    let on = clamp((share - k.z) * 8.0, 0.0, 1.0);
    let top = height * mix(0.45, 1.0, k.x);
    if (on <= 0.0 || at.y > top) {
        return o;
    }
    let f = fract(turn);
    let slips = 6.2831853 * (2.0 + floor(k.y * 3.0));
    let fallen = f - 0.9 * sin(slips * f) / slips;
    let way = top + 0.06;
    let up = at.y - (top - way * fallen); // metres over the head
    let bend = 0.004 * sin(at.y * 17.0 + h.z * 40.0) + 0.0025 * sin(at.y * 41.0 + h.x * 30.0);
    let dx = at.x - (col + 0.5) * PW_RUN_M - (h.z - 0.5) * 0.016 - bend;
    let r = PW_RUN_R * mix(0.8, 1.15, k.y) * on;
    // the head, longer than it is wide
    let q = vec2<f32>(dx, up * 0.7) / r;
    let d = length(q);
    let head = clamp((1.0 - d) * r / max(fw, 1e-5) + 0.5, 0.0, 1.0);
    if (head > 0.0) {
        o.water = vec3<f32>(pw_cap(q / max(d, 1.0)), head);
        o.wiped = head;
        return o;
    }
    if (up < 0.0) {
        return o;
    }
    // the trail
    let age = up / way * period;
    let film = (1.0 - smoothstep(0.6 * r, 0.9 * r + fw, abs(dx))) * exp(-age / trail_s) * on;
    o.wiped = film;
    o.water = vec3<f32>(0.12 * dx / r, 0.0, 0.5 * film);
    let row = floor(at.y / PW_TRAIL_M);
    let b = pw_hash(vec2<f32>(col, row), seed + 19.0);
    let rb = PW_TRAIL_R * mix(0.5, 1.0, b.x) * smoothstep(0.4, 2.0, age) * exp(-age / (4.0 * trail_s)) * step(b.z, 0.7) * on;
    if (rb > 2e-4) {
        let qb = vec2<f32>(dx - (b.y - 0.5) * r, at.y - (row + 0.5) * PW_TRAIL_M) / rb;
        let db = length(qb);
        let bead = clamp((1.0 - db) * rb / max(fw, 1e-5) + 0.5, 0.0, 1.0);
        if (bead > o.water.z) {
            o.water = vec3<f32>(pw_cap(qb / max(db, 1.0)), bead);
        }
    }
    return o;
}

// What is left of a shower's water `up` metres from the foot of a sheet `tall` metres high, by how wet the
// street still is (0 to 1): the glass dries from the top; the bottom edge, where it gathers, last.
fn pw_left(up: f32, tall: f32, wet: f32) -> f32 {
    let y = 0.7 * clamp(up / tall, 0.0, 1.0);
    let foot = min(4.0 * wet, 1.0) * (1.0 - smoothstep(0.012, 0.022, up));
    return max(smoothstep(y + 0.15, y + 0.3, wet), foot) * smoothstep(0.12, 0.2, wet);
}

// the water on the outer face
fn pw_rain(p: PwPane, pos: vec3<f32>, n: vec3<f32>, t: vec3<f32>, reveal: f32, rate: f32, wet: f32, fw: f32) {
    // what the wind carries against this wall now, and what it carried in the shower the street is still
    // wet from (by now it may have dropped)
    let speed = length(skyu.wind.xy);
    let toward = -dot(skyu.wind.xy, n.xz);
    let into = max(toward, PW_LEE * speed);
    let into_then = max(into, PW_SHOWER_WIND * max(toward / max(speed, 0.5), PW_LEE));
    let fall = max(skyu.rain.z, 2.0);
    let from_sky = normalize(n * max(into, 0.3) + vec3<f32>(0.0, fall, 0.0));
    var open = pw_open(pos, n, from_sky);
    if (open.x > 0.0 && dot(pos - frame.cam_pos.xyz, pos - frame.cam_pos.xyz) < PW_RAY_M * PW_RAY_M) {
        // splash makes an awning's dry edge ragged
        let ragged = 0.3 * (st_noise(p.at * 9.0 + p.window * 31.0) - 0.5);
        open.x = open.x * (1.0 - pw_covered(pos + n * 0.05 + vec3<f32>(0.0, ragged, 0.0), from_sky));
    }
    if (open.x <= 0.0) {
        return;
    }
    // the head of the window keeps the rain off the top of the glass
    let lip = max(reveal, PW_FRAME_M) * fall;
    let now = open.x * smoothstep(0.6, 1.4, p.head * into / lip) * pw_wall_rain(rate, into, open.y) * step(0.01, rate);
    let then_rate = mix(PW_THEN_RATE.x, PW_THEN_RATE.y, clamp(skyu.wet.y, 0.0, 1.0));
    let before = open.x * smoothstep(0.6, 1.4, p.head * into_then / lip) * pw_wall_rain(then_rate, into_then, open.y);
    let left = pw_left(p.at.y, p.size.y, wet) * (1.0 - smoothstep(0.0, 0.4, rate));
    let level = max((1.0 - exp(-now / PW_FULL)) * smoothstep(0.0, 0.25, wet), (1.0 - exp(-before / PW_FULL)) * left);
    if (level < 0.01) {
        return;
    }
// sf:PANE_WEATHER&WINDOW_GLASS+
    wg_wash = mix(1.0, PW_WASHED, smoothstep(0.1, 0.6, level));
// sf:PANE_WEATHER+
    let clock = skyu.wet.w;
    let falling = smoothstep(0.0, 0.3, now);
    let big = 1.0 - smoothstep(0.25, 0.6, fw / PW_BEAD_A.x);
    let small = 1.0 - smoothstep(0.25, 0.6, fw / PW_BEAD_B.x);
    var run: PwRun;
    let near = 1.0 - smoothstep(0.5, 1.5, fw / PW_RUN_R);
    if (near > 0.0 && now > 0.02) {
        run = pw_runs(p.at, p.size.y, p.seed, min(PW_RUN_SHARE * now, 0.9), clock, PW_TRAIL_S, fw);
        run.wiped = run.wiped * near;
    }
    var w = vec3<f32>(run.water.xy, run.water.z * near);
    if (big > 0.0) {
        let a = pw_beads(p.at, PW_BEAD_A.x, PW_BEAD_A.y, PW_BEAD_A.z, PW_BEAD_A.w, p.seed, level, falling, clock, fw);
        let cover = a.z * big * (1.0 - run.wiped);
        if (cover > w.z) { w = vec3<f32>(a.xy, cover); }
    }
    if (small > 0.0) {
        let b = pw_beads(p.at, PW_BEAD_B.x, PW_BEAD_B.y, PW_BEAD_B.z, PW_BEAD_B.w, p.seed + 1.0, level, falling, clock, fw);
        let cover = b.z * small * (1.0 - run.wiped);
        if (cover > w.z) { w = vec3<f32>(b.xy, cover); }
    }
    pw_slope = w.xy;
    pw_drop = w.z;
    // past where the drops show one by one: their mean, in the long uneven streaks the runs leave
    let uneven = mix(1.0, mix(0.4, 1.6, st_noise(vec2<f32>(dot(pos, t) * 13.0 + p.window * 57.0, pos.y * 0.8))), 1.0 - smoothstep(0.02, 0.08, fw));
    // (while more falls, drops of every age: 3/5 of the cover)
    pw_fine = level * mix(1.0, 0.6, falling) * uneven * (1.0 - run.wiped) * (PW_COVER.x * (1.0 - big) + PW_COVER.y * (1.0 - small));
}

// ---- condensation ----

// the dew point of air at vapour pressure `e` hPa, deg C (Magnus, as eo-sky `saturation_vapour_hpa`)
fn pw_dew(e: f32) -> f32 {
    let g = log(max(e, 0.1) / 6.1094);
    return 243.04 * g / (17.625 - g);
}

// How far the inner face stands under the room's dew point, K (above 0: it fogs). `air` the outdoor
// temperature, deg C, and vapour pressure, hPa; `room` the indoor temperature, deg C, the moisture the
// room adds, g/m3, and the least relative humidity it is kept at; `r_glass` the glazing's own thermal
// resistance and `r_in` the inner surface's, m2K/W.
fn pw_margin(air: vec2<f32>, room: vec3<f32>, r_glass: f32, r_in: f32) -> f32 {
    let e = air.y * (room.x + 273.15) / (air.x + 273.15) + room.y * PW_VAPOUR * (room.x + 273.15);
    let held = room.z * 6.1094 * exp(17.625 * room.x / (room.x + 243.04));
    let face = room.x - (room.x - air.x) * r_in / (r_in + r_glass + PW_R_OUT);
    return pw_dew(max(e, held)) - face;
}

// The room behind a window (`pw_margin`'s `room`): a food shop, another shop, an office, or a flat's
// room, of which some are kitchens and bathrooms.
fn pw_indoors(p: PwPane, shop: bool, office: bool, group: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let u = fract(p.window * 7.13);
    let v = fract(p.window * 31.7);
    if (shop) {
        var food = u < PW_FOOD_SHARE;
        if (SF_SHOP_LIGHT && lx_shop_fronts[0].y != 0u) {
            let front = sr_front(group, pos, n);
            // eo-sky ShopKind: a restaurant, a café, a bar, a launderette
            if (front.found) { food = front.kind <= 2u || front.kind == 5u; }
        }
        return select(PW_IN_SHOP, vec3<f32>(PW_IN_FOOD.x, 0.0, mix(PW_IN_FOOD.y, PW_IN_FOOD.z, v)), food);
    }
    if (office) {
        return PW_IN_OFFICE;
    }
    let damp = u < select(PW_DAMP_SHARE.x, PW_DAMP_SHARE.y, p.area < PW_SMALL_M2);
    return vec3<f32>(PW_IN_HOME.x, select(max(PW_IN_HOME.y + PW_IN_HOME.z * 2.0 * (v + fract(p.window * 57.3) - 1.0), 0.0), mix(PW_IN_DAMP.x, PW_IN_DAMP.y, v), damp), 0.0);
}

// The share of the glass under condensation. The face is coldest where the still air of a corner or the
// bottom edge insulates it from the room, so it starts there.
fn pw_condensed(p: PwPane, air: vec2<f32>, room: vec3<f32>, r_glass: f32, clock: f32, fw: f32) -> f32 {
    if (pw_margin(air, room, min(r_glass, PW_R_SPACER), PW_R_IN.y) < -0.5) {
        return 0.0; // not even its coldest corner
    }
    let side = min(p.at.x, p.size.x - p.at.x);
    let rim = vec3<f32>(exp(-max(p.at.y, 0.0) / PW_EDGE_M), exp(-max(side, 0.0) / PW_EDGE_M), exp(-max(p.size.y - p.at.y, 0.0) / PW_EDGE_M));
    let still = clamp(rim.x + 0.6 * rim.y + 0.3 * rim.z, 0.0, 1.0);
    let low = 1.0 - clamp(p.at.y / p.size.y, 0.0, 1.0); // the cold air sinking down the pane
    let r_in = mix(PW_R_IN.x + PW_R_LOW * low, PW_R_IN.y, still);
    let r = mix(r_glass, min(r_glass, PW_R_SPACER), max(rim.x, max(rim.y, rim.z)));
    let over = pw_margin(air, room, r, r_in) + 0.9 * (st_noise(p.at * 7.0 + p.window * 43.0) - 0.5) * (1.0 - smoothstep(0.05, 0.15, fw));
    var fog = PW_FOG_COVER * smoothstep(0.0, PW_FOG_K, over);
    if (over > 2.0 && fw < PW_RUN_R) {
        // so much that it runs, and leaves clear tracks
        fog = fog * (1.0 - 0.8 * pw_runs(p.at, p.size.y, p.seed + 3.0, 0.35 * smoothstep(2.0, 5.0, over), clock * 0.15, 60.0, fw).wiped);
    }
    return fog;
}

// ---- this pixel ----

// whether rain falls, or enough of a shower is left to show on glass
fn pw_wet() -> bool {
    return sky_on(skyu.flags.x, SKY_WET) && (skyu.wet.x > 0.12 || (skyu.wet.x > 0.0 && skyu.wet.z > 0.01 && !sky_snow_on(skyu.rain)));
}

// nothing to do for any pane
fn pw_none() -> bool {
    return look.lx[27].w <= 0.0 && !pw_wet();
}

// `reveal` how deep the glass stands under its head, m; `built` 0 a room of a home, 1 a shop, 2 an
// office, 3 no room behind it
fn pw_set(p: PwPane, pos: vec3<f32>, ng: vec3<f32>, reveal: f32, built: u32, group: u32, px: vec2<f32>, fw: f32) {
    pw_ready = true;
    pw_px = px;
    let seen = 1.0 - smoothstep(0.15, 0.3, fw); // the far city's windows have none
    if (seen <= 0.0) {
        return;
    }
    let n = normalize(vec3<f32>(ng.x, 0.0, ng.z) + vec3<f32>(1e-5, 0.0, 0.0));
    if (pw_wet()) {
        let rate = select(skyu.wet.z, 0.0, sky_snow_on(skyu.rain));
        pw_rain(p, pos, n, vec3<f32>(-n.z, 0.0, n.x), reveal, rate, skyu.wet.x, fw);
        pw_fine = pw_fine * seen;
    }
    let air = look.lx[27].zw;
    if (air.y > 0.0 && built != 3u) {
        // the building's glass (rooms.wgsl `rw_glass`): a home's or a shop's single or double, an office's low-e
        let single = fract(f32(group % 4096u) * 0.6180339 + 0.31) < 0.5;
        let r_glass = select(select(PW_R_GLASS.y, PW_R_GLASS.x, single), PW_R_GLASS.z, built == 2u);
        pw_fog = pw_condensed(p, air, pw_indoors(p, built == 1u, built == 2u, group, pos, n), r_glass, skyu.wet.w, fw) * seen;
    }
}

// `air` the share of the pixel that has no glass to wet (an open window's gap)
fn pw_dry(air: f32) {
    pw_drop = pw_drop * (1.0 - air);
    pw_fine = pw_fine * (1.0 - air);
    pw_fog = pw_fog * (1.0 - air);
}

// a kit window's pixel (`pane` its vertex bytes, as rooms.wgsl `rm_kit_pane` reads them)
fn pw_kit(pane: vec4<f32>, pos: vec3<f32>, ng: vec3<f32>, reveal: f32, room: u32, group: u32, px: vec2<f32>, fw: f32) {
    if (pw_none()) {
        return;
    }
    let b = u32(round(pane.z * 255.0));
    let qw = f32(b & 127u);
    let nwq = round(pane.w * 127.0);
    var size = max(vec2<f32>(qw, abs(nwq)) / 8.0, vec2<f32>(0.05));
    var local = pane.xy * size;
    let n = normalize(ng + vec3<f32>(0.0, 0.0, 1e-5));
    let t = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
    // a frame at the packing's limit does not locate its window: sheets anchored in the world, as `rm_pane_normal`'s
    if (qw >= 127.0 || qw < 1.0) {
        let a = dot(pos, t);
        local.x = a - floor(a / 1.5) * 1.5;
        size.x = 1.5;
    }
    let tall = abs(nwq) >= 127.0 || abs(nwq) < 1.0;
    if (tall) {
        local.y = pos.y - floor(pos.y / 1.8) * 1.8;
        size.y = 1.8;
    }
    let cells = max(vec2<f32>(1.0), floor(size / vec2<f32>(1.25, 1.7) + 0.5));
    let sheet = size / cells;
    let ci = clamp(floor(local / sheet), vec2<f32>(0.0), cells - 1.0);
    var p: PwPane;
    p.at = local - ci * sheet;
    p.size = sheet;
    p.head = select(size.y - local.y, 99.0, tall);
    p.window = rm_pane_seed(floor((pos - t * local.x - vec3<f32>(0.0, local.y, 0.0)) * 2.0 + 0.5));
    p.seed = fract(p.window + ci.x * 0.37 + ci.y * 0.61);
    p.area = size.x * size.y;
    let shop = room == 2u || (b >> 7u) != 0u;
    pw_set(p, pos, ng, reveal, select(select(0u, 2u, nwq < -0.5 || room == 3u), 1u, shop), group, px, fw);
}

// glass that carries no window frame of its own (the Blender buildings, landmarks, screens and doors)
fn pw_world(pos: vec3<f32>, ng: vec3<f32>, room: u32, object: u32, px: vec2<f32>, fw: f32) {
    if (pw_none()) {
        return;
    }
    let ob = objects[object];
    let n = normalize(vec3<f32>(ng.x, 0.0, ng.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let t = vec3<f32>(-n.z, 0.0, n.x);
    var p: PwPane;
// sf:PANE_WEATHER&PANE_GRID+
    let g = rm_authored_pane(pos, t, ob.lod_group);
    p.size = g.size;
    p.at = vec2<f32>((g.q.x * 0.5 + 0.5) * g.size.x, g.ly);
    p.window = rm_pane_seed(vec3<f32>(g.cell, f32(ob.lod_group % 4093u)));
// sf:PANE_WEATHER&!PANE_GRID+
    // as `rm_blender_pane_normal`'s
    p.size = vec2<f32>(1.35, 1.85);
    let c = floor(vec2<f32>(dot(pos, t), pos.y) / p.size);
    p.at = vec2<f32>(dot(pos, t), pos.y) - c * p.size;
    p.window = rm_pane_seed(vec3<f32>(c, f32(ob.lod_group % 4093u)));
// sf:PANE_WEATHER+
    p.seed = p.window;
    p.head = 99.0;
    p.area = p.size.x * p.size.y;
    // tall buildings read as offices, as `rm_blender_pane` has them
    let office = room == 3u || ob.max.y - ob.min.y >= 22.0;
    pw_set(p, pos, ng, 0.0, select(select(select(0u, 2u, office), 1u, room == 2u), 3u, room == 0u), ob.lod_group, px, fw);
}

// ---- seeing through it ----

// The way a look `view` goes on past the glass at a drop of surface slope `slope`, from either side
// (`n` the glass's outward normal, `t` along it): in through the water and the flat inner face, or the
// other way round.
fn pw_bend(view: vec3<f32>, n: vec3<f32>, t: vec3<f32>, slope: vec2<f32>) -> vec3<f32> {
    let water = normalize(n + t * slope.x + vec3<f32>(0.0, slope.y, 0.0));
    var d = vec3<f32>(0.0);
    if (dot(view, n) > 0.0) {
        d = refract(refract(view, -n, 1.0 / PW_IOR), -water, PW_IOR);
    } else if (dot(view, water) < 0.0) {
        d = refract(refract(view, water, 1.0 / PW_IOR), n, PW_IOR);
    }
    return select(view, d, dot(d, d) > 0.5); // turned back inside the drop: its rim
}

// a point of a round blur of spread 1 about 0, another each pixel and frame
fn pw_jitter(i: f32) -> vec2<f32> {
    let step_f = f32(skyu.flags.y % 64u) * 0.618034 + i * 0.381966;
    let a = 6.2831853 * fract(sky_ign(pw_px) + step_f);
    return vec2<f32>(cos(a), sin(a)) * (1.41421 * sqrt(fract(sky_ign(pw_px + vec2<f32>(47.0, 17.0)) + step_f * 1.32472)));
}

// The look past this pixel's glass: bent by a drop, spread by `spread` radians.
fn pw_look(view: vec3<f32>, n: vec3<f32>, t: vec3<f32>, spread: f32, i: f32) -> vec3<f32> {
    var d = view;
    if (pw_drop > 0.0) {
        d = normalize(mix(view, pw_bend(view, n, t, pw_slope), pw_drop));
    }
    if (spread > 0.001) {
        let j = pw_jitter(i) * spread;
        d = normalize(d + t * j.x + vec3<f32>(0.0, j.y, 0.0));
    }
    return d;
}

// rooms.wgsl's look into a painted room: along the glass, up, into the room. Through fog and fine drops
// it is spread as far as their share of the pixel spreads it.
fn pw_room_dir(view: vec3<f32>, t: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (pw_drop + pw_fine + pw_fog <= 0.0) {
        return vec3<f32>(dot(view, t), view.y, -dot(view, n));
    }
    let d = pw_look(view, n, t, pw_fog * PW_SPREAD.x + pw_fine * PW_SPREAD.y, 0.0);
    return vec3<f32>(dot(d, t), d.y, max(-dot(d, n), min(-dot(view, n), 0.12)));
}

// What stands behind the glass along `d`, from the frame before (as pbr_glass.wgsl `pbr_behind`): w 0
// where that is off the picture or something stands before the glass there. `reach` metres.
fn pw_behind(pos: vec3<f32>, d: vec3<f32>, reach: f32) -> vec4<f32> {
    let clip = look.ao_vp * vec4<f32>(pos + d * reach, 1.0);
    if (clip.w <= 0.0) {
        return vec4<f32>(0.0);
    }
    let uv = clip.xy * vec2<f32>(0.5, -0.5) / clip.w + 0.5;
    if (any(uv <= vec2<f32>(0.002)) || any(uv >= vec2<f32>(0.998))) {
        return vec4<f32>(0.0);
    }
    let z = textureLoad(lk_ao_z, vec2<i32>(uv * vec2<f32>(sky_ao_z_dims())), 0).r;
    if (z >= 0.0 && z <= dot(pos - look.ao_cam.xyz, look.ao_fwd.xyz)) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(clamp(textureSampleLevel(sky_prev, lk_ao_samp, uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(24.0 / max(look.key.w, 0.1))), 1.0);
}

// How far behind the glass the scene stands at this pixel, m.
fn pw_reach(pos: vec3<f32>) -> f32 {
    let clip = look.ao_vp * vec4<f32>(pos, 1.0);
    let uv = clamp(clip.xy * vec2<f32>(0.5, -0.5) / max(clip.w, 1e-3) + 0.5, vec2<f32>(0.0), vec2<f32>(0.999));
    let z = textureLoad(lk_ao_z, vec2<i32>(uv * vec2<f32>(sky_ao_z_dims())), 0).r;
    return select(clamp(z - dot(pos - look.ao_cam.xyz, look.ao_fwd.xyz), 0.4, PW_REACH_M), PW_REACH_M, z < 0.0);
}

// the outdoors toward `d`, in the frame's radiance, dimmed where the street's walls hide the sky
fn pw_env(d: vec3<f32>, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
// sf:PANE_WEATHER&AAA_BUILDINGS|PANE_WEATHER&UNIFIED_REFLECT+
    let e = aaa_building_env(d, 0.2, pos, n, false);
// sf:PANE_WEATHER&!AAA_BUILDINGS&!UNIFIED_REFLECT+
    let e = lk_sh(d) / LK_PI;
// sf:PANE_WEATHER+
    return max(e, vec3<f32>(0.0)) * (mix(look.ambient.w, 1.0, lk_phys()) * mix(PW_WALL_LIGHT, 1.0, clamp(2.0 * amb_vis(pw_sky, d), 0.0, 1.0)));
}

// the opacity look_light.wgsl gives a see-through pane of opacity `alpha` that mirrors `mirror`
fn pw_opacity(alpha: f32, mirror: f32) -> f32 {
    return select(alpha, clamp(mix(alpha, 1.0, mirror), 0.08, 1.0), SF_GLASS_RT);
}

// what the pane mirrors at `nv`, as look_light.wgsl takes it
fn pw_mirror(nv: f32) -> f32 {
    var r = glass_igu(glass_schlick(0.04, nv, 5.0));
// sf:PANE_WEATHER&WINDOW_SUNLIGHT+
    if (lk_win_f0 > 0.0) { r = glass_igu(glass_schlick(lk_win_f0, nv, 4.0)); }
// sf:PANE_WEATHER+
    return select(r, rw_pane_r, RM_REAL_WIN && rw_pane_r > 0.0);
}

// Whether an object's glass takes the weather: the kit's and the authored buildings', the landmarks' and the
// structures', not the playable house's (its own optics) nor anything that is not a building.
fn pw_takes(kind: u32) -> bool {
    let k = kind & 255u;
    return k == 5u || (k == 4u && (!SF_HOUSE || (kind & 0xfffffe00u) == 0u)) || (k >= 9u && k <= 12u);
}

// The water and the fog on a finished pane. `ng` its outward normal, `np` the pane's own, toward the eye.
fn pw_finish(s: ptr<function, Surface>, flags: u32, pos: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, np: vec3<f32>, room: u32, object: u32, px: vec2<f32>, fw: f32) {
    if (abs(ng.y) >= 0.55) {
        return; // a roof light
    }
    if (!pw_ready) {
        pw_world(pos, ng, room, object, px, fw);
    }
    let bare = 1.0 - smoothstep(0.1, 0.5, (*s).rough); // 0 on a sash bar or a reveal
    let water = (1.0 - (1.0 - pw_drop) * (1.0 - pw_fine)) * bare;
    let fog = pw_fog * bare;
    if (water + fog <= 0.0) {
        return;
    }
    let n = normalize(vec3<f32>(ng.x, 0.0, ng.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let t = vec3<f32>(-n.z, 0.0, n.x);
    let indoors = dot(ng, v) < 0.0; // the eye is in the room
    let nv = max(dot(np, v), 1e-3);
    // the mirror: the face toward the eye makes about half of it, and what covers that face hides the other's too
    let mirror_was = pw_mirror(nv);
    let kept = (1.0 - select(water, fog, indoors)) * (1.0 - 0.5 * select(fog, water, indoors));
    rw_pane_r = rw_pane_r * max(kept, 0.01);
// sf:PANE_WEATHER&WINDOW_SUNLIGHT+
    lk_win_f0 = lk_win_f0 * max(kept, 0.05);
// sf:PANE_WEATHER+
    let mirror = pw_mirror(nv);
    // each drop mirrors the sky as a small dome does
    var shine = vec3<f32>(0.0);
    if (!indoors && water > 0.0) {
        if (pw_drop > 0.0) {
            let dome = normalize(n + t * pw_slope.x + vec3<f32>(0.0, pw_slope.y, 0.0));
            shine = pw_env(reflect(-v, dome), pos, n) * (pw_drop * glass_schlick(PW_WATER_F0, clamp(dot(dome, v), 0.0, 1.0), 5.0));
        }
        if (pw_fine > 0.0) {
            shine = shine + pw_env(normalize(n + vec3<f32>(0.0, 0.7, 0.0)), pos, n) * (pw_fine * PW_FINE_SHINE);
        }
        shine = shine * bare;
    }
    let scatter = vec3<f32>(PW_FOG_ALBEDO * fog);
    if ((flags & F_BLEND) == 0u) {
        // a painted room is already seen through the water (`pw_room_dir`)
        rm_emit = rm_emit + shine;
        (*s).albedo = (*s).albedo + scatter;
        return;
    }
    // a see-through pane: what stands behind it, moved and spread, in place of the straight view
    var behind = vec4<f32>(0.0);
    if (sky_on(skyu.flags.x, SKY_SSR) && skyu.flags.z != 0u && look.ao_params.x >= 0.5) {
        let soft = pw_fog + pw_fine;
        // the frame before already holds this pane's own spread, so each frame adds the rest of it
        let spread = (pw_fog * PW_SPREAD.x * sqrt(1.0 - pw_fog) + pw_fine * PW_SPREAD.y) / max(soft, 1e-4);
        let taps = select(1u, 3u, soft > 0.02);
        let reach = pw_reach(pos);
        for (var i = 0u; i < taps; i = i + 1u) {
            behind = behind + pw_behind(pos, pw_look(-v, n, t, select(0.0, spread, soft > 0.02), f32(i)), reach);
        }
        behind = vec4<f32>(behind.rgb / max(behind.w, 1.0), behind.w / f32(taps));
        if (!indoors) {
            // less this pane's mirror in that frame, which would add up from frame to frame
            behind = vec4<f32>(max(behind.rgb - pw_env(reflect(-v, np), pos, n) * mirror, behind.rgb * 0.25), behind.w);
        }
    }
    let cover = (1.0 - (1.0 - water) * (1.0 - fog)) * behind.w;
    // what is added lies under the pane's opacity: over the room it hides, and up by what the blend takes
    let hybrid = !SF_GLASS_RT && SF_HYBRID_ROOMS && (objects[object].kind & 511u) == 261u;
    let was = select(pw_opacity((*s).alpha, mirror_was), 1.0, hybrid);
    (*s).alpha = 1.0 - (1.0 - (*s).alpha) * (1.0 - cover);
    let is_now = select(max(pw_opacity((*s).alpha, mirror), 0.08), 1.0, hybrid);
    rm_emit = (rm_emit * (was * (1.0 - cover)) + behind.rgb * cover + shine) / is_now;
    (*s).albedo = (*s).albedo + scatter / is_now;
}
