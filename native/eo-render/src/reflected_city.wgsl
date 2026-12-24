// (`--reflected-city`, reflected_city.rs) What glass and other smooth surfaces mirror past the detailed
// traced scene: the far buildings themselves, with their own storeys, bays and glass. Appended to
// rt_reflect.wgsl with the far box's helpers (far_box.wgsl: FB_*, fb_h, fb_pulse) and the measured
// panes' angle curves (rooms.wgsl RW_R*, RW_T*).

// Rougher surfaces spread the ray over more than a building at this distance: the height field serves them.
const FC_ROUGH: f32 = 0.25;
// How far a far wall looks for what stands between it and the sun: 60 storeys at a sun of 20 degrees.
const FC_SHADE_M: f32 = 600.0;
// The variance of a facade's slopes, for its glint of the sun: panes sit within GGF Data Sheet 4.4's
// 3 mm a metre of flat (`GLASS_PANE_TILT`, and the bow over a pane's face), and the sun is 0.53 degrees wide.
const FC_SLOPE2: f32 = GLASS_PANE_TILT * GLASS_PANE_TILT / 3.0 + GLASS_PANE_BOW * GLASS_PANE_BOW / 3.0 + 0.0000014;
// The mean reflectance of a city's walls and streets (Oke 1987: 0.10 to 0.27, mean 0.15).
const FC_CITY: f32 = 0.15;
// A lit room by night against the screen's white (rt_reflect.wgsl `WG_NIGHT_ROOM`).
const FC_NIGHT_ROOM: f32 = 0.34;
// How many times a pane's bend may squeeze the reflection into a pixel before one ray misses what is in it.
const FC_BEND: f32 = 4.0;

// The bend of the pane under this ray, radians a pixel, and the turn off the pixel's own normal.
var<private> fc_spread: f32 = 0.0;
var<private> fc_tilt: vec3f = vec3f(0.0);

fn fc_on() -> bool { return rr.far_city.x > 0.5; }

fn fc_pixel() -> f32 {
    return 2.0 * length(look.inv_view_proj[1].xyz) / f32(rr.size.w);
}

// The detailed scene lies round the eye, so a ray from its far side crosses all of it.
fn fc_reach() -> f32 {
    return select(rr.fwd.w, max(rr.fwd.w, 2.0 * rr.far_city.y), fc_on());
}

struct FcWall {
    n: vec3f,
    opaque: vec3f,
    glass: f32,
    kind: u32,
    roll: f32,
    room: vec3f,   // what the room behind the glass gives back of the light on the wall
    night: vec3f,  // its own light by night
};

// The share a pane mirrors and the share it lets through at `c`, the angle's cosine (rooms.wgsl `rw_glass_at`).
fn fc_pane(kind: u32, roll: f32, c_raw: f32) -> vec2f {
    var m = look.lx[RW_GT_ROW + 2u * kind];
    // without `--real-windows` the rows are empty: one clear pane to a clear double one (glass/home)
    if (m.x <= 0.0) { m = vec4f(0.89, 0.78, 0.08, 0.14); }
    let r0 = mix(m.z, m.w, roll);
    var kt = mix(RW_TA, RW_TE, roll);
    var kr = mix(RW_RA, RW_RE, roll);
    if (kind == RW_GT_OFFICE) {
        kt = mix(RW_TF, RW_TH, roll);
        kr = mix(RW_RF, RW_RH, roll);
    } else if (kind == RW_GT_TINTED) {
        kt = RW_TI;
        kr = RW_RI;
    }
    let c = clamp(c_raw, 0.02, 1.0);
    let p = vec4f(c, c * c, c * c * c, c * c * c * c);
    let through = dot(kt, p);
    let rise = clamp(1.0 + dot(kr, p) - through, 0.0, 1.0);
    return vec2f(r0 + (1.0 - r0) * rise, mix(m.x, m.y, roll) * clamp(through, 0.0, 1.0));
}

// The pane of a near window (`wg_window_hit`): a home's low down, an office's higher up.
fn fc_window_r(y: f32, c: f32) -> f32 {
    return mix(fc_pane(RW_GT_HOME, 0.5, c).x, fc_pane(RW_GT_OFFICE, 0.5, c).x, smoothstep(9.0, 24.0, y));
}

// A far box's wall at a hit, from its own facade words (far_box.wgsl `fb_apply`, without its texture-like
// detail), averaged over `foot` metres so that a window smaller than the ray gives its share.
fn fc_wall(g: RtGeo, row: u32, prim: u32, bary: vec2f, p: vec3f, d: vec3f, foot: f32) -> FcWall {
    let at = g.first_index + 3u * prim;
    let i = vec3u(rt_idx[at], rt_idx[at + 1u], rt_idx[at + 2u]) + g.base_vertex;
    let p0 = rt_vpos(i.x);
    let p1 = rt_vpos(i.y);
    let p2 = rt_vpos(i.z);
    var w: FcWall;
    var n = cross(p1 - p0, p2 - p0);
    n = n * inverseSqrt(max(dot(n, n), 1e-30));
    w.n = select(n, -n, dot(n, d) > 0.0);
    n = w.n;
    let colour = unpack4x8unorm(rt_verts[i.x * 5u + 4u]);
    let wall = rt_srgb(colour.rgb);
    w.opaque = wall;
    w.kind = RW_GT_OFFICE;
    w.roll = fb_h(row, vec2i(0, 0), 7u);
    let own = rt_geos[row];
    let w0 = own.base_vertex;
    let w1 = own.first_index;
    let low = bitcast<f32>(own.material);
    let high = bitcast<f32>(own.kind);
    let cls = i32(round(colour.a * 255.0 - FB_ALPHA_BASE));
    let known = cls >= 0 && cls < i32(FB_PLANT) && w1 != 0u;
    if (n.y > 0.7) {
        if (known) {
            w.opaque = rt_srgb(vec3f(f32(w0 & 31u) / 31.0, f32((w0 >> 5u) & 63u) / 63.0, f32((w0 >> 11u) & 31u) / 31.0));
        }
        return w;
    }
    if (abs(n.y) > 0.3 || cls == i32(FB_PLANT)) { return w; }

    // estimate: a stand-in without facade words is an office of 3.6 m storeys and 1.5 m panes, 60 % glass
    // up each storey (rooms.wgsl's own sizes for a tower without a grid).
    let t = normalize(vec3f(-n.z, 0.0, n.x) + vec3f(1e-6, 0.0, 0.0));
    var facade = u32(max(cls, 0));
    var floor_y = low;
    var ground = 4.5;
    var storey = 3.6;
    var top_band = 1.0;
    var ww = 0.93;
    var wh = 0.6;
    var sill = 0.3;
    var bay_m = 1.5;
    var u = dot(p, t) / bay_m;
    var trim = wall * 0.72;
    var blind = false;
    var shop = false;
    if (known) {
        floor_y = low + f32((w0 >> 16u) & 255u) * 0.1;
        ground = 2.0 + f32((w0 >> 24u) & 63u) * 0.1;
        storey = 2.0 + f32(w1 & 255u) * 0.02;
        top_band = f32((w1 >> 8u) & 63u) * 0.1;
        ww = (f32((w1 >> 14u) & 15u) + 0.5) / 16.0;
        wh = (f32((w1 >> 18u) & 15u) + 0.5) / 16.0;
        sill = f32((w1 >> 22u) & 15u) / 16.0;
        trim = fb_trim((w1 >> 28u) & 7u, wall);
        shop = (w1 >> 31u) != 0u;
        let glass_kind = w0 >> 30u;
        w.kind = select(select(RW_GT_OFFICE, RW_GT_TINTED, glass_kind == FB_TINTED), RW_GT_HOME, glass_kind == FB_DOMESTIC);
        // whole bays from one corner of the wall to the other, in the corners' normal words
        let b = 127.0 * vec3f(unpack4x8snorm(rt_verts[i.x * 5u + 3u]).w, unpack4x8snorm(rt_verts[i.y * 5u + 3u]).w,
                              unpack4x8snorm(rt_verts[i.z * 5u + 3u]).w);
        u = b.x * (1.0 - bary.x - bary.y) + b.y * bary.x + b.z * bary.y;
        let bays = vec3f(abs(b.y - b.x), abs(b.z - b.x), abs(b.z - b.y));
        let metres = vec3f(abs(dot(p1 - p0, t)), abs(dot(p2 - p0, t)), abs(dot(p2 - p1, t)));
        let most = max(bays.x, max(bays.y, bays.z));
        blind = most < 0.5 || facade == FB_BLIND;
        bay_m = max(max(metres.x, max(metres.y, metres.z)) / max(most, 0.5), 0.3);
    } else {
        facade = FB_RIBBON;
    }
    let y = p.y - floor_y;
    if (y < 0.0 || y >= high - floor_y - top_band || blind) { return w; }

    let fu = foot / (bay_m * max(abs(dot(d, n)), 0.12));
    let fv = foot / storey;
    let vs = (y - ground) / storey;
    var cell = vec2i(i32(floor(u)), 0);
    var cov = 0.0;
    var frame = 0.0;
    var spandrel = 0.0;
    if (y < ground) {
        if (shop) {
            let pier = clamp(FB_SHOP_PIER_M / bay_m, 0.04, 0.4);
            cov = fb_pulse(u + 0.5 * pier, 1.0 - pier, fu) * fb_span(y, FB_RISER_M, max(ground - FB_SIGN_M, FB_RISER_M + 1.0), foot);
            w.kind = RW_GT_SHOP;
        } else {
            cov = fb_pulse(u - 0.5 * (1.0 - ww), ww, fu) * fb_pulse(y / ground - max(sill, 0.28), min(wh, 0.6), foot / ground);
        }
    } else {
        cell.y = 1 + i32(floor(vs));
        let band = fb_pulse(vs - sill, wh, fv);
        if (facade == FB_CURTAIN) {
            let mullion = fb_pulse(u + 0.5 * (1.0 - ww), 1.0 - ww, fu);
            cov = band * (1.0 - mullion);
            frame = mullion;
            spandrel = (1.0 - band) * (1.0 - mullion);
        } else if (facade == FB_RIBBON) {
            cov = band * (1.0 - fb_pulse(u + 0.5 * (1.0 - ww), 1.0 - ww, fu));
        } else if (facade == FB_SHED) {
            let top = high - floor_y - top_band - 0.35;
            cov = fb_span(y, top - wh * storey, top, foot) * (1.0 - fb_pulse(u, 0.08, fu));
        } else {
            cov = band * fb_pulse(u - 0.5 * (1.0 - ww), ww, fu);
        }
    }
    w.glass = clamp(cov, 0.0, 1.0);
    w.opaque = (wall * max(1.0 - cov - frame - spandrel, 0.0) + trim * frame + FB_SPANDREL * spandrel) / max(1.0 - cov, 0.02);
    // the lowest storeys see less sky
    w.opaque = min(w.opaque, vec3f(0.9)) * mix(0.78, 1.0, smoothstep(0.0, 12.0, y));

    // blinds and curtains: window by window in a home, a tenant's run of bays in an office
    let office = w.kind != RW_GT_HOME;
    if (office) { cell.x = i32(floor(u / 5.0)); }
    let a = smoothstep(0.3, 0.9, max(fu, fv));
    let share = select(FB_BLIND_SHARE_HOME, FB_BLIND_SHARE_OFFICE, office);
    let drawn = select(0.0, 0.35 + 0.65 * fb_h(row, cell, 4u), fb_h(row, cell, 3u) < share);
    w.room = mix(FB_ROOM, FB_BLIND_ALBEDO, mix(drawn, share * 0.675, a));
    let dusk = clamp(look.rooms_env.x, 0.0, 1.0);
    if (dusk > 0.0) {
        let lit_share = clamp(select(look.rooms_env.y, look.rooms_work.x, office), 0.0, 0.95);
        let lit = mix(step(fb_h(row, cell, 8u), lit_share), lit_share, a);
        let lamp = mix(vec3f(1.08, 0.84, 0.60), vec3f(1.0, 0.95, 0.84), fb_h(row, cell, 9u)); // 2700 to 3500 K
        w.night = lamp * (lit * dusk * FC_NIGHT_ROOM / max(look.key.w, 0.15));
    }
    return w;
}

// Whether the sun reaches a far wall, past the detailed scene and the far city both.
fn fc_sun(p: vec3f, n: vec3f) -> f32 {
    let l = look.key_dir.xyz;
    if (dot(n, l) <= 0.0 || look.sun.y < -0.04) { return 0.0; }
    if (look.key_dir.w <= 0.0) { return 1.0; }
    let mask = RT_MASK_SCENE | RT_MASK_FAR_CITY;
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, mask, 0.5, FC_SHADE_M, p + n * 0.3, l));
    while (rayQueryProceed(&rq)) {}
    return select(rt_solar_transmission(), 0.0, rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_TRIANGLE);
}

// What a far pane mirrors: the sky, or the buildings across its street (the height field, two looks).
fn fc_opposite(p: vec3f, r: vec3f, env_i: f32) -> vec3f {
    let sky = rr_miss_sky(r, 0.06, env_i);
    let run = length(r.xz);
    if (look.lx[15].z <= 0.0 || run < 0.05) { return sky; }
    var hidden = 0.0;
    for (var i = 0; i < 2; i++) {
        let far = select(30.0, 90.0, i == 1);
        let uv = (p.xz + r.xz * (far / run) - look.lx[15].xy) * look.lx[15].z;
        let top = textureSampleLevel(rr_skyline_field, rr_sky_samp, uv, 1.0).r;
        hidden = max(hidden, smoothstep(0.0, 8.0, top - (p.y + r.y * far / run)));
    }
    let face = -normalize(vec3f(r.x, 0.0, r.z));
    let lit = rt_rig_irradiance(face) * rr.params.z + look.key.xyz * (0.5 * max(dot(face, look.key_dir.xyz), 0.0) * step(0.0, look.sun.y));
    return mix(sky, lit * (FC_CITY / LK_PI), hidden);
}

// The nearest far building on a ray that left the detailed scene: its light and its distance, or -1.
fn fc_city(world: vec3f, o: vec3f, l: vec3f, rough: f32, env_i: f32) -> vec4f {
    let none = vec4f(0.0, 0.0, 0.0, -1.0);
    let run = length(l.xz);
    if (!fc_on() || rough > FC_ROUGH || run < 0.05) { return none; }
    // the far boxes start where the detailed scene ends, round the eye
    let out = length(world.xz - rr.cam.xz);
    let first = max(rr.far_city.y - out, 1.0) / run;
    if (look.lx[15].z > 0.0 && o.y + l.y * first > look.lx[15].w + 2.0) { return none; }
    let mask = RT_MASK_FAR_CITY;
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, mask, first, rr.far_city.z + out, o, l));
    while (rayQueryProceed(&rq)) {}
    let h = rayQueryGetCommittedIntersection(&rq);
    if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { return none; }
    let at = h.instance_custom_data + h.geometry_index;
    let g = rt_geos[at];
    let more = (g.kind >> 8u) & 0x7fffffu;
    if (more == 0u) { return none; }
    let p = o + l * h.t;
    let foot = length(world - rr.cam.xyz) * fc_pixel() + h.t * max(fc_pixel() + fc_spread, rough * rough);
    let w = fc_wall(g, at + more, h.primitive_index, h.barycentrics, p, l, foot);
    let sun = fc_sun(p, w.n);
    let e = rt_rig_irradiance(w.n) * rr.params.z + look.key.xyz * (max(dot(w.n, look.key_dir.xyz), 0.0) * sun);
    var rad = w.opaque * (e / LK_PI) * (1.0 - w.glass);
    if (w.glass > 0.004) {
        let nv = max(dot(w.n, -l), 0.02);
        let pane = fc_pane(w.kind, w.roll, nv);
        var mirrored = fc_opposite(p + w.n * 0.5, reflect(l, w.n), env_i);
        // the sun in its panes, spread by their slopes (a Gaussian of slopes, as a microfacet lobe)
        let half = normalize(look.key_dir.xyz - l);
        let c2 = max(dot(half, w.n), 1e-3) * max(dot(half, w.n), 1e-3);
        mirrored += look.key.xyz * (sun * exp(-(1.0 - c2) / (2.0 * c2 * FC_SLOPE2)) / (8.0 * LK_PI * FC_SLOPE2 * c2 * c2 * nv));
        // the room's own reflectances are behind clear double glazing (FB_ROOM: Tv 0.78)
        let through = pane.y / 0.78;
        rad += (mirrored * pane.x + w.room * (e / LK_PI) * (through * through) + w.night) * w.glass;
    }
    let haze = clamp(1.0 - exp(-h.t / 3600.0), 0.0, 0.68);
    let level = normalize(vec3f(l.x, clamp(l.y, 0.015, 0.3), l.z));
    return vec4f(mix(rad, rr_miss_sky(level, rough, env_i), haze), h.t);
}

// The height field where the far city's own boxes stand: only what they lack, the hills. The lowest of
// four texels, so a wall never grows a rim. As `rr_skyline_far_hit`: coverage, light and distance.
fn fc_hills(world: vec3f, l: vec3f, reach: f32) -> vec3f {
    let none = vec3f(0.0, 0.0, 1e6);
    let run = length(l.xz);
    if (look.lx[15].z <= 0.0 || run < 0.05) { return none; }
    var d = rr.fwd.w * 0.78;
    for (var i = 0; i < 10 && d < reach; i++) {
        let y = world.y + d * l.y / run;
        if (y > look.lx[15].w) { break; }
        let uv = (world.xz + l.xz * (d / run) - look.lx[15].xy) * look.lx[15].z;
        if (any(uv <= vec2f(0.001)) || any(uv >= vec2f(0.999))) { break; }
        let tops = textureGather(0, rr_skyline_field, rr_sky_samp, uv);
        let top = min(min(tops.x, tops.y), min(tops.z, tops.w));
        if (top > 4.0 && top - y > 2.0) {
            let open = textureSampleLevel(rr_skyline_field, rr_sky_samp, uv, 0.0).g;
            return vec3f(smoothstep(2.0, 6.0, top - y), clamp(0.55 + 0.45 * open, 0.0, 1.0), d);
        }
        d *= 1.22;
    }
    return none;
}

// The height field's part of the reflection, `city` metres off being the building the ray met, or -1.
fn fc_beyond(world: vec3f, l: vec3f, rough: f32, city: f32) -> vec3f {
    if (!fc_on() || rough > FC_ROUGH) { return rr_skyline_far_hit(world, l, rr.fwd.w * 0.78); }
    let near = select(rr.far_city.z, city * length(l.xz) - 60.0, city > 0.0);
    let hill = fc_hills(world, l, near);
    if (hill.x > 0.0 || city > 0.0) { return hill; }
    return rr_skyline_far_hit(world, l, rr.far_city.z);
}

fn fc_normal(gn: vec4f) -> vec3f {
// sf:PANE_BITS-
    return normalize(gn.xyz * 2.0 - 1.0);
// sf:PANE_BITS+
    return lk_pane_unpack(gn.xyz);
// sf:end
}

// How the pane turns from this pixel to the next along `axis`: the smaller of the two sides' steps, so
// the edge to another pane does not count as a bend.
fn fc_turn(px: vec2i, axis: vec2i, n: vec3f) -> vec3f {
    var turn = vec3f(0.0);
    var least = 1.0;
    for (var s = -1; s <= 1; s += 2) {
        let q = px + axis * s;
        if (any(q < vec2i(0)) || any(q >= vec2i(rr.size.zw))) { continue; }
        let other = textureLoad(rr_gb_n, q, 0);
        if (other.a < RR_GLASS_ALPHA) { continue; }
        let step_n = (fc_normal(other) - n) * f32(s);
        if (dot(step_n, step_n) < least) {
            least = dot(step_n, step_n);
            turn = step_n;
        }
    }
    return turn;
}

// `rr_glass_mirror`, and where the pane bends so much in one pixel that a street fits in it, three more
// rays across the pixel: their mean is what the eye gets there, one ray alone is a speckle.
fn fc_glass(px: vec2i, gn: vec4f, c: vec4f, gc: vec4f, gd: vec4f, vd: f32) -> vec4f {
    fc_spread = 0.0;
    fc_tilt = vec3f(0.0);
    if (!fc_on()) { return rr_glass_mirror(gn, c, gc, gd, vd); }
    let n = fc_normal(gn);
    let dx = fc_turn(px, vec2i(1, 0), n);
    let dy = fc_turn(px, vec2i(0, 1), n);
    let turn = 2.0 * max(length(dx), length(dy)); // the mirrored ray turns twice as far as the pane
    let many = turn > FC_BEND * fc_pixel();
    fc_spread = select(turn, 0.5 * turn, many);
    var seen = rr_glass_mirror(gn, c, gc, gd, vd);
    if (many) {
        var taps = array<vec2f, 3>(vec2f(0.0, 0.38), vec2f(0.33, -0.19), vec2f(-0.33, -0.19));
        var sum = seen.rgb;
        for (var i = 0; i < 3; i++) {
            fc_tilt = dx * taps[i].x + dy * taps[i].y;
            sum += rr_glass_mirror(gn, c, gc, gd, vd).rgb;
        }
        fc_tilt = vec3f(0.0);
        seen = vec4f(sum * 0.25, seen.a);
    }
    return vec4f(seen.rgb, min(seen.a, rr.fwd.w));
}
