// (`--mirrored-windows`, mirrored_windows.rs) What a mirror ray sees of a window across the street: the
// frame, the blind or curtain and the room that window has when it is looked at. It is the same window by
// the same draws (window_identity.wgsl `wi_painted`), so its blind is as far down in the mirror as it is
// in the street. The light on it is the hit's own.

struct MwPane {
    found: bool,
    albedo: vec3f,   // the share of the light on the facade that the window sends back: frame, cloth, room
    light: vec3f,    // its lamps' light toward the ray
    mirror: f32,     // what it reflects: the glass's share, less the frame over it
};

// The last static hit (rt_scene.wgsl `rt_hit_ex`): its row in the geometry table, its triangle's place in
// the indices, its material, and where in the triangle it is.
var<private> mw_tri: vec3u;
var<private> mw_bary: vec2f;
// The window the pane's own ray met.
var<private> mw_now: MwPane;

// The frame's share of the ray, what of that is its face, and how much of the reflection its depth leaves
// (window_joinery.wgsl `jn_cover`, without its normal).
fn mw_frame(j: JnWin, x: vec2f, size: vec2f, slant: vec2f, f: vec2f) -> vec3f {
    let slide = clamp(slant * j.lip, vec2f(-JN_REACH), vec2f(JN_REACH));
    let up = max(vec2f(j.bead), slide);
    let dn = max(vec2f(j.bead), -slide);
    let glass = jn_open(x.x, f.x, size.x, j.lo.x, j.hi.x, j.across, up.x, dn.x) * jn_open(x.y, f.y, size.y, j.lo.y, j.hi.y, j.up, up.y, dn.y);
    let face = jn_open(x.x, f.x, size.x, j.lo.x, j.hi.x, j.across, slide.x, -slide.x) * jn_open(x.y, f.y, size.y, j.lo.y, j.hi.y, j.up, slide.y, -slide.y);
    let far = max(vec2f(j.bead), abs(slide));
    let free = jn_open(x.x, f.x, size.x, j.lo.x, j.hi.x, j.across, far.x, far.x) * jn_open(x.y, f.y, size.y, j.lo.y, j.hi.y, j.up, far.y, far.y);
    let cov = 1.0 - glass;
    return vec3f(cov, clamp((1.0 - face) / max(cov, 1e-4), 0.0, 1.0), mix(1.0, clamp(free / max(glass, 1e-3), 0.0, 1.0), JN_LIP_LOSS));
}

// How much of the ray a covering's cloth is over at `u` (shares of the window), and that cloth's folds.
fn mw_cloth(c: WhCover, u: vec2f, q: vec2f, f: vec2f, size: vec2f, key: u32) -> vec2f {
    let soft = max(vec2f(0.015, 0.015), 0.5 * f / size);
    var on_it = rm_ss(1.0 - c.drop - soft.y, 1.0 - c.drop + soft.y, u.y);
    var fold = 1.0;
    if (c.kind == 1u) {
        fold = 0.92;
    } else if (c.kind == 2u) {
        on_it = max(1.0 - rm_ss(c.lr.x - soft.x, c.lr.x + soft.x, u.x), rm_ss(1.0 - c.lr.y - soft.x, 1.0 - c.lr.y + soft.x, u.x));
        fold = rw_pleat(q, bh_r(key, 141u), f.x);
    } else if (c.kind == 4u) {
        fold = mix(1.0, rw_pleat(q, bh_r(key, 141u), f.x), 0.6);
    }
    return vec2f(on_it, fold);
}

// The room behind a window of `size`: the light on the point of it that the ray meets, over the light on
// the facade, and that point's reflectance (z). `x` where the ray enters, `dir` its way (z into the room).
// The window seen from there, and what the room's surfaces pass on (rooms.wgsl `rw_room_light`).
fn mw_room(x: vec2f, size: vec2f, dir: vec3f, depth: f32, open: bool) -> vec4f {
    let lo = vec2f(-0.6, -MW_SILL);
    let hi = vec2f(size.x + 0.6, size.y + 1.4 - MW_SILL);
    let run = select(vec2f(1e-4), dir.xy, abs(dir.xy) > vec2f(1e-4));
    let to = (select(lo, hi, run > vec2f(0.0)) - x) / run;
    let side = max(to.x, 0.0);
    let level = max(to.y, 0.0);
    let back = depth / dir.z;
    let t = min(back, min(side, level));
    let p = vec3f(x, 0.0) + dir * t;
    var n = vec3f(0.0, 0.0, -1.0);
    var r = MW_WALL;
    if (t < back) {
        if (side <= level) {
            n = vec3f(-sign(dir.x), 0.0, 0.0);
        } else {
            n = vec3f(0.0, -sign(dir.y), 0.0);
            r = select(MW_FLOOR, MW_CEILING, dir.y > 0.0);
        }
    }
    let to_win = vec3f(size * 0.5 - p.xy, -max(p.z, 0.05));
    let d2 = dot(to_win, to_win);
    let dw = to_win * inverseSqrt(d2);
    let area = max(size.x * size.y, 0.2);
    let seen = max(dot(n, dw), 0.0) * abs(dw.z) * area / (LK_PI * d2 + area);
    let tall = size.y + 1.4;
    // (an open floor has no side walls of its own)
    let surf = select(2.0 * (size.x + 1.2) * (tall + depth) + 2.0 * tall * depth, 2.0 * size.x * (tall + depth), open);
    let spread = area * MW_ROOM_R / (surf * (1.0 - MW_ROOM_R));
    return vec4f(seen + spread, n.y, r, 0.0);
}

// The window the last ray (o, d) met at `h`, `wide` metres of it across the ray. `found` false: no kit
// window, and the glass stays as it was.
fn mw_window(h: RtHit, o: vec3f, d: vec3f, wide: f32) -> MwPane {
    var w: MwPane;
    let g = rt_geos[mw_tri.x];
    let more = (g.kind >> 8u) & 0x7fffffu;
    let mark = RT_F_GLASS | RT_HF_FACADE;
    if ((h.flags & mark) == mark && (g.kind & 255u) == 5u && more != 0u) {
        let row = rt_geos[mw_tri.x + more]; // (mirrored_windows.rs `Rows`)
        let i = vec3u(rt_idx[mw_tri.y], rt_idx[mw_tri.y + 1u], rt_idx[mw_tri.y + 2u]) + g.base_vertex;
        let a = unpack4x8unorm(rt_verts[i.x * 5u + 4u]);
        let b = unpack4x8unorm(rt_verts[i.y * 5u + 4u]);
        let c = unpack4x8unorm(rt_verts[i.z * 5u + 4u]);
        let bary = vec3f(1.0 - mw_bary.x - mw_bary.y, mw_bary);
        let at = a.xy * bary.x + b.xy * bary.y + c.xy * bary.z;
        let ends = mat3x2f(step(vec2f(0.5), a.xy), step(vec2f(0.5), b.xy), step(vec2f(0.5), c.xy));
        let live = abs(ends[0] - ends[1]) + abs(ends[1] - ends[2]);
        let packed = unpack4x8snorm(rt_verts[i.x * 5u + 3u]);
        let ng = select(h.n, normalize(packed.xyz + vec3f(0.0, 0.0, 1e-9)), dot(packed.xyz, packed.xyz) > 0.25);
        let flags = rt_fetch_mat(mw_tri.z).flags;
        let code = u32(round(a.z * 255.0));
        let nw = round(packed.w * 127.0);
        let bytes = vec2f(f32(code & 127u), abs(nw)) / 8.0;
        let room = (flags >> 8u) & 7u;
        let facing = -dot(d, ng);
        if (room != 0u && min(bytes.x, bytes.y) > 0.1 && facing > 0.0 && row.base_vertex != 0xffffffffu) {
            w = mw_seen(vec4f(at, a.z, packed.w), bytes, mw_whole(at, ends * bary, live, bytes), flags, room, row, ng, o + d * h.t, d, facing, wide);
        }
    }
    return w;
}

// A pane's size: its bytes round it to an eighth of a metre (window_joinery.wgsl `jn_true_size`).
fn mw_whole(at: vec2f, ends: vec2f, live: vec2f, bytes: vec2f) -> vec2f {
    return vec2f(jn_true_size(bytes.x, at.x, ends.x, live.x), jn_true_size(bytes.y, at.y, ends.y, live.y));
}

fn mw_seen(pane: vec4f, bytes: vec2f, whole: vec2f, flags: u32, room: u32, row: RtGeo, ng: vec3f, p: vec3f, d: vec3f, facing: f32, wide: f32) -> MwPane {
    var w: MwPane;
    w.found = true;
    let group = row.base_vertex;
    let base_y = bitcast<f32>(row.first_index);
    let mid = row.material == 0u; // the kit's middle rung leaves its frames and bars out
    let office = pane.w < 0.0;
    let shop = room == 2u || pane.z * 255.0 > 127.5;
    let along = wi_along(ng);
    let into = max(facing, 0.05);
    // the ray's width laid on the wall, along it and up it
    let s = normalize(cross(d, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-5, 0.0, 0.0));
    let u = cross(s, d);
    let qs = s + d * (dot(s, ng) / into);
    let qu = u + d * (dot(u, ng) / into);
    let f = max(wide * vec2f(abs(dot(qs, along)) + abs(dot(qu, along)), abs(qs.y) + abs(qu.y)), vec2f(0.0005));

    // the window: a ribbon or a curtain wall does not say where its panes are, and counts in the world's cells
    var front: SrFront; // (the shop's own front is not known to a ray)
    var win = wi_painted(pane, p, ng, room, group, base_y, front, vec4f(0.0));
    let located = bytes < vec2f(15.8);
    if (win.key == 0u) {
        let q = vec2f(dot(p, along), p.y - base_y);
        let cell = floor(q / 3.6);
        win.key = max(wi_key2(bh_key(group, 216u), cell.x, cell.y), 1u);
        win.kind = select(select(0u, 2u, office), 1u, shop);
        win.lamp = wi_key2(bh_key(group, 217u), floor(cell.x / 4.0), cell.y);
        win.at = select(q - cell * 3.6, pane.xy * bytes, located);
        win.size = select(vec2f(3.6), bytes, located);
        win.lit = step(bh_r(win.lamp, 130u), look.rooms_work.x);
    }
    let glass = rw_local(rw_glass_kind(flags, room, office), group, facing, p, win.key);
    let kind = win.kind;

    // what hangs in it: a home's own, an office's blind by the share people leave down
    var c: WhCover;
    if (kind == 0u) {
        c = wh_cover(win.key);
    } else if (kind == 2u) {
        c.drop = rw_blind_drop(bh_r(win.key, 101u), bh_r(win.lamp, 102u));
        c.kind = select(0u, 1u, c.drop > 0.04);
        let solar = bh_r(win.lamp, 103u) < FG_SOLAR_SCREENS;
        c.gap = select(0.18, FG_SCREEN_OPEN, solar);
        c.col = select(vec3f(0.70, 0.69, 0.67), FG_SCREEN_COL, solar);
        c.tau = 0.05;
    }
    let dir = vec3f(dot(d, along), d.y, max(facing, 0.2));
    let q = win.at + dir.xy / dir.z * 0.065;
    var hid = 0.0;
    var fold = 1.0;
    var open = 1.0;
    if (c.kind != 0u) {
        let cloth = mw_cloth(c, clamp(q / win.size, vec2f(0.0), vec2f(1.0)), q, f, win.size, win.key);
        hid = cloth.x * (1.0 - c.gap);
        fold = cloth.y;
        let closed = select(c.drop, min(c.lr.x + c.lr.y, 1.0), c.kind == 2u) * (1.0 - c.gap);
        open = 1.0 - closed * (1.0 - c.tau);
    }

    // by day: the light the glass lets in, off the cloth or off the room, and out through the glass again
    let behind = mw_room(win.at, win.size, dir, WI_DEPTH[kind], kind == 2u);
    let passed = glass.tv * glass.inside * glass.tint;
    let inside = c.col * (0.85 * fold * hid) + vec3f((1.0 - hid) * behind.z * behind.x * open);

    // its lamps, as the near rooms have them (hybrid_rooms_draw.wgsl): lux on the room, more or less by the window
    let dusk = clamp(look.rooms_env.x, 0.0, 1.0);
    let on = mix(select(0.0, 1.0, wh_by_day(kind, win.lamp) && !win.empty), win.lit, dusk);
    let roll = bh_r(win.lamp, 121u);
    let lux = on * WH_LUX[kind] * exp2(select(mix(-0.7, 0.6, roll), mix(-1.6, 0.9, roll), kind == 0u));
    let lamp = mix(vec3f(1.0), fg_lamp(wh_kelvin(kind, win.lamp)), 0.88) * (lux / LK_PI * MW_DAY_UNITS * rt_water.lamps.x);
    let hue = c.col / max(dot(c.col, vec3f(0.2126, 0.7152, 0.0722)), 0.02);
    let lit = behind.z * (1.0 - hid) * select(mix(0.2, 1.0, 0.5 + 0.5 * behind.y), 1.0, kind == 0u);
    let glow = mix(vec3f(1.0), hue, 0.6) * (c.tau * fold * hid * 0.5);

    // the frame over it all (window_joinery.wgsl `jn_kit`; a near shop front is the kit's own)
    var frame = vec3f(0.0, 1.0, 1.0);
    var paint = JN_PAINT;
    if (!shop || mid) {
        let what = select(select(JN_HOME, JN_OFFICE, office), JN_SHOP, shop);
        var size = whole;
        var x = pane.xy * bytes;
        var j = jn_window(size, located, what, select(JN_KIT_LAP, JN_KIT_FRAME, mid), mid);
        if (mid && j.metal && !located.x) {
            let a = dot(p, along);
            x.x = a - floor(a / JN_MODULE) * JN_MODULE + 4.0 * JN_MODULE;
            size.x = 10.0 * JN_MODULE;
            j.across = vec4f(9.0, JN_MODULE, JN_MODULE, JN_MULLION);
        }
        if (j.drawn) {
            frame = mw_frame(j, x, size, vec2f(dot(d, along), d.y) / max(facing, 0.2), f);
            paint = select(JN_PAINT * mix(JN_RABBET_LIGHT, 1.0, frame.y), mix(JN_GASKET, JN_ALUMINIUM * 0.5, frame.y), j.metal);
        }
    }
    let clear = 1.0 - frame.x;
    w.albedo = paint * frame.x + passed * inside * clear;
    w.light = lamp * (lit + glow) * glass.inside * glass.tint * clear;
    let coating = op_at(p, win.key, vec2u(0u), true);
    if (coating != 0u) {
        let bits = u32(op_data[coating+1u].w);
        let film = f32((bits >> 3u) & 255u) / 255.;
        let frost = f32(bits >> 11u) / 255.;
        let blocked = film + (1.-film) * frost;
        let dye = op_data[coating+3u].xyz;
        let backing = select(vec3f(0.36), dye, dye.x >= 0.);
        w.albedo = mix(w.albedo, paint * frame.x + backing * clear, blocked);
        w.light *= 1.-blocked;
    }
    w.mirror = glass.refl * clear * frame.z;
    return w;
}

// The hit as its light is worked out: the window's own surface in place of dark glass.
fn mw_lit(h: RtHit) -> RtHit {
    var seen = h;
    if (mw_now.found) {
        seen.albedo = mw_now.albedo;
        seen.flags = seen.flags & ~RT_F_GLASS;
    }
    return seen;
}
