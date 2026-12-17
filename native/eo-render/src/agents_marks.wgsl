// (`--car-damage`, CM11's marks; Docs/CAR-MATERIALS-PLAN.md 11.4; agents_dents.rs) What a hit
// leaves on a car besides its dent, drawn by the colour stage from the car's block of binding 16
// (eo-agents dent_stream `car_block`: its crash marks, eo-agents `feed::DamageMark`, four rows
// each). Appended after agents_dents.wgsl, and `ag_shade` spliced to call `ag_mk_surface` after
// the cars' own surface and CM3's and CM9's layers, CM5's `ag_cg_damage` to `ag_mk_glass`,
// only when the library holds dent weights; without them none of this is in any module. A car
// no hit has marked reads one word when another car is marked (none when no car is: the
// uniform bit), and changes nothing.
//
// - **Scuffs** (each entry of the record, a hit over the bumper threshold, 49 CFR 581.5): over
//   a band round the hit (as wide as the contact, when a dent of it says how wide), the clear
//   coat dulled, scratched in streaks along the other surface's slide (lighter: scratched
//   lacquer scatters white), the deeper streaks through to the primer or, on a bumper, its
//   plastic, and the other car's paint smeared on in streaks. Damage photographs 30-33, 38,
//   g29, g30 and m01-m07, m12.
// - **Dents** (each settled dent): the paint flakes off the face that took the hit where the
//   crush is deep; a lamp in the crush cracks its cover, then goes dark (partly lit at the
//   footprint's edge), pieces of its cover gone (photographs 35, 37, g32, m06-m09).
// - **Glass** (`ag_mk_glass`, CM5's hook): a laminated windscreen behind a deep front crush
//   cracks in a web round a point, still in place; a tempered side or rear pane in a deep crush
//   falls out whole (photographs 39-43, m10, m11).
//
// Sizes, colours and thresholds are estimates from the photographs (CM11's sheet sets them
// beside them): no source gives a scuff's size against the energy of the hit.

// eo-agents dent_stream `MARK_ROWS`; agents_dents.rs `MAX_MARKS`.
const AG_MK_ROWS: u32 = 4u;
const AG_MK_MAX: u32 = 16u;
// eo-agents feed `MARK_DENT`.
const AG_MK_DENT: u32 = 1u;
// A scuff's severity runs from the corner's bumper threshold (a 1.5 mph tap between sedans
// loses about 0.3 kJ) to a 50 km/h hit between sedans (about 76 kJ; CM11's record fixture), J.
const AG_MK_E: vec2<f32> = vec2<f32>(300.0, 80000.0);
// A scuff's band: its half height, m, at 500 J and how it grows with the energy (h = h0 (E /
// 500 J)^k, held between the two): about 6 cm at a parking tap, 10 cm at 15 km/h, 20 cm at 50
// km/h (estimates, photographs 31, 33, m01-m03, m12). Its half length is the larger of twice
// that and half the contact's width (the hit's dent's), and half the slide on top of either.
const AG_MK_H0_M: f32 = 0.055;
const AG_MK_H_POW: f32 = 0.3;
const AG_MK_H_M: vec2<f32> = vec2<f32>(0.04, 0.22);
// A slide shorter than this (a head-on hit's bumpers dive a few centimetres; eo-player
// `car_damage_records_the_slide_and_whom_it_was_with`) leaves the scratches level, m.
const AG_MK_SLID_M: f32 = 0.05;
// How far behind the hit's face a scuff reaches (round a corner, down a bumper's curve), m;
// how far in front of the hit's point a mark reaches, m (the record's point of a hard hit is
// in the crush, centimetres to decimetres inside the body as it stood: eo-player damage.rs).
const AG_MK_BEHIND_M: f32 = 0.25;
const AG_MK_AHEAD_M: f32 = 0.4;
// The streaks: three widths of band across the slide (each band a line or none), m; their
// runs along it, m; the share of bands with a line. Fine lines are the clear coat scratched;
// the wide ones gouges through it and the other paint's smears.
const AG_MK_FINE: vec3<f32> = vec3<f32>(0.0025, 0.04, 0.8);
const AG_MK_MID: vec3<f32> = vec3<f32>(0.008, 0.08, 0.6);
const AG_MK_WIDE: vec3<f32> = vec3<f32>(0.02, 0.22, 0.35);
// The band's core abraded whole: its share at the least and what the severity adds.
const AG_MK_ABRADE: vec2<f32> = vec2<f32>(0.3, 0.5);
// The clear coat dulled over the band: what is left of its gloss and its roughness.
const AG_MK_DULL_LEFT: f32 = 0.45;
const AG_MK_DULL_ROUGH: f32 = 0.3;
// Scratched: the paint screened toward a light grey (photographs m01, m02, m04), rougher, its
// coat gone in the line.
const AG_MK_SCRATCH: vec3<f32> = vec3<f32>(0.6, 0.6, 0.58);
const AG_MK_SCRATCH_SCREEN: f32 = 0.7;
const AG_MK_SCRATCH_ROUGH: f32 = 0.5;
// Scratched through: the primer (a light grey; photographs 30, 38, m06) and a bumper's bare
// plastic (near black, greyer where the scrape tore its skin; photographs 31, m07), linear.
const AG_MK_PRIMER: vec3<f32> = vec3<f32>(0.38, 0.38, 0.36);
const AG_MK_PRIMER_ROUGH: f32 = 0.7;
const AG_MK_PLASTIC: vec3<f32> = vec3<f32>(0.035, 0.035, 0.038);
const AG_MK_PLASTIC_TORN: vec3<f32> = vec3<f32>(0.12, 0.12, 0.12);
const AG_MK_PLASTIC_ROUGH: f32 = 0.75;
// The bumper covers: their band above the ground, m, and past the axles, m.
const AG_MK_BUMPER_M: vec2<f32> = vec2<f32>(0.12, 0.72);
const AG_MK_BUMPER_AXLE_M: f32 = 0.25;
// The other car's paint smeared on: its share of a smear at the most and its roughness.
const AG_MK_SMEAR: f32 = 0.85;
// Its smudges: their size, m, and their share of the band's core at the least and what the
// severity adds (photographs m04, m05: blotches and streaks, not a coat).
const AG_MK_SMUDGE_M: f32 = 0.07;
const AG_MK_SMUDGE_SHARE: vec2<f32> = vec2<f32>(0.3, 0.3);
const AG_MK_SMEAR_ROUGH: f32 = 0.55;
// A dent's crush (its depth at the point under the footprint's biweight fall, m) where a
// bumper's paint flakes off the face that took the hit (a panel's holds, creased: photographs
// 30, m07), a lamp's cover cracks and a lamp goes dark; how far behind the face the flaking
// reaches, m; the flakes' size, m, and their share of the bumper at the most.
const AG_MK_FLAKE_M: vec2<f32> = vec2<f32>(0.08, 0.2);
const AG_MK_FLAKE_FACE_M: f32 = 0.12;
const AG_MK_FLAKE_CELL_M: f32 = 0.04;
const AG_MK_FLAKE_SHARE: f32 = 0.35;
const AG_MK_LAMP_CRACK_M: vec2<f32> = vec2<f32>(0.02, 0.05);
const AG_MK_LAMP_DARK_M: vec2<f32> = vec2<f32>(0.05, 0.1);
// A cover's pieces gone (the lamp's dark inside seen) at the most, and the inside's colour;
// its cracks' scatter (white) and roughness.
const AG_MK_COVER_GONE: f32 = 0.5;
const AG_MK_LAMP_INSIDE: vec3<f32> = vec3<f32>(0.015, 0.015, 0.015);
const AG_MK_LAMP_CRACK: vec3<f32> = vec3<f32>(0.55, 0.55, 0.55);
// Glass: a front hit taking this much (the car's share, J) cracks the windscreen (to its whole
// web): the body round it bends at 40 km/h or so between sedans, about 20 kJ a car, cracked by
// 50 km/h, about 37 kJ (photographs 30, 39-41; an estimate: the crush zone ends before the
// screen); the web's centre below the glass's top, m; its reach on the glass, m, at its least
// and most; its cracks' width, m, roughness and scatter; the haze of the fine cracks round its
// centre. A rear crush this deep takes the rear window out, m.
const AG_MK_SCREEN_J: vec2<f32> = vec2<f32>(15000.0, 35000.0);
const AG_MK_WEB_DOWN_M: f32 = 0.3;
const AG_MK_WEB_M: vec2<f32> = vec2<f32>(0.2, 0.55);
const AG_MK_WEB_HALO: f32 = 0.35;
const AG_MK_REAR_GONE_M: f32 = 0.2;
// (a crack's line is as wide as the glass's split and the halo of its parted layers: photographs
// 39-41, m10) and the arcs' spacing, m, near the centre.
const AG_MK_CRACK_W_M: f32 = 0.003;
const AG_MK_CRACK_ROUGH: f32 = 0.6;
const AG_MK_CRACK_HAZE: f32 = 1.6;
const AG_MK_RING_M: f32 = 0.025;
// A tempered pane falls out when the crush at it is this deep, m.
const AG_MK_PANE_GONE_M: f32 = 0.08;

struct AgMk {
    kind: u32,
    point: vec3<f32>,
    depth: f32,
    dir: vec3<f32>,
    radius: f32,
    energy: f32,
    zone: f32,
    slide: vec3<f32>,
    paint: u32,
};

// The car's block (0: no mark), read only while some drawn car is marked.
fn ag_mk_block(agent: u32) -> u32 {
    if ((ag.misc.z & AG_DENTS_LIVE) == 0u) {
        return 0u;
    }
    let row = ag_dent_cars[agent >> 2u];
    let k = agent & 3u;
    return select(select(row.x, row.y, k == 1u), select(row.z, row.w, k == 3u), k >= 2u);
}

fn ag_mk_read(at: u32) -> AgMk {
    let a = ag_dent_cars[at];
    let b = ag_dent_cars[at + 1u];
    let c = ag_dent_cars[at + 2u];
    let d = ag_dent_cars[at + 3u];
    var m: AgMk;
    m.kind = a.y;
    m.point = bitcast<vec3<f32>>(vec3<u32>(a.z, a.w, b.x));
    m.depth = bitcast<f32>(b.y);
    m.dir = bitcast<vec3<f32>>(vec3<u32>(b.z, b.w, c.x));
    m.radius = bitcast<f32>(c.y);
    m.energy = bitcast<f32>(c.z);
    m.zone = bitcast<f32>(c.w);
    m.slide = bitcast<vec3<f32>>(d.xyz);
    m.paint = d.w;
    return m;
}

fn ag_mk_hash(n: u32) -> f32 {
    var h = n * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn ag_mk_hash2(x: i32, y: i32, seed: u32) -> f32 {
    return ag_mk_hash(bitcast<u32>(x) * 73856093u ^ bitcast<u32>(y) * 19349663u ^ seed * 83492791u);
}

// Value noise on the plane (0 to 1).
fn ag_mk_noise(p: vec2<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let w = f * f * (3.0 - 2.0 * f);
    let x = i32(i.x);
    let y = i32(i.y);
    let a = mix(ag_mk_hash2(x, y, seed), ag_mk_hash2(x + 1, y, seed), w.x);
    let b = mix(ag_mk_hash2(x, y + 1, seed), ag_mk_hash2(x + 1, y + 1, seed), w.x);
    return mix(a, b, w.y);
}

// The level line across the face a hit pushed along `n` (into the car).
fn ag_mk_level(n: vec3<f32>) -> vec3<f32> {
    let level = cross(vec3<f32>(0.0, 1.0, 0.0), n);
    return select(vec3<f32>(1.0, 0.0, 0.0), normalize(level), dot(level, level) > 1e-4);
}

// Streaks along `x` in bands across `y` (`b`: the bands' width, the runs' length, the share
// of bands with a line, m): 0 to 1, their mean where the pixel (`px` m) is wider.
fn ag_mk_band(x: f32, y: f32, b: vec3<f32>, px: f32, seed: u32) -> f32 {
    let k = floor(y / b.x);
    let ki = i32(k);
    let s = ag_mk_hash2(ki, 11, seed);
    let on = step(1.0 - b.z, ag_mk_hash2(ki, 13, seed));
    let runs = smoothstep(0.45, 0.55, ag_mk_noise(vec2<f32>(x / b.y + s * 37.0, k * 0.61), seed + 3u));
    let v = abs(fract(y / b.x) - 0.5) * 2.0;
    let thin = 0.3 + 0.5 * s;
    let aa = min(px / b.x, 1.0);
    let line = 1.0 - smoothstep(thin - aa, thin + aa, v);
    let fine = on * runs * line;
    // (the mean: the bands' share, half the runs, the lines' mean share of a band)
    return mix(fine, b.z * 0.5 * 0.55, smoothstep(0.5, 1.5, max(px / b.x, 3.0 * px / b.y)));
}

// Patches (flakes, pieces) over `q` at `cell` m covering about `share` of it: 0 or 1, their
// share where the pixel is wider.
fn ag_mk_patches(q: vec2<f32>, cell: f32, share: f32, px: f32, seed: u32) -> f32 {
    if (share <= 0.0) {
        return 0.0;
    }
    let n = 0.6 * ag_mk_noise(q / cell, seed) + 0.4 * ag_mk_noise(q / (0.37 * cell) + vec2<f32>(3.1, 7.7), seed + 1u);
    let edge = 0.02 + 0.6 * px / cell;
    let level = 1.0 - share;
    return mix(smoothstep(level - edge, level + edge, n), share, smoothstep(0.5 * cell, 1.5 * cell, px));
}

// Cracks over `q` at `cell` m (the ridges of a noise), lines about `w` m wide: 0 to 1.
fn ag_mk_cracks(q: vec2<f32>, cell: f32, w: f32, px: f32, seed: u32) -> f32 {
    let a = abs(ag_mk_noise(q / cell, seed) - 0.5);
    let b = abs(ag_mk_noise(q / (0.45 * cell) + vec2<f32>(5.2, 1.3), seed + 1u) - 0.5);
    let d = min(a * cell, b * 0.45 * cell * 1.4) * 2.5;
    let ww = max(w, 0.7 * px);
    return (1.0 - smoothstep(0.5 * ww, ww, d)) * min(w / ww, 1.0) * (1.0 - smoothstep(0.3 * cell, cell, px));
}

// A dent's crush at `p` of the undented body (the record's whole depth under the footprint's
// biweight fall; nothing past its crush zone).
fn ag_mk_crush(m: AgMk, p: vec3<f32>) -> f32 {
    let n = normalize(m.dir);
    let rel = p - m.point;
    let along = dot(rel, n);
    let across = length(rel - n * along);
    let t = saturate(across / max(m.radius, 1e-3));
    let fall = (1.0 - t * t) * (1.0 - t * t);
    let zone = max(m.zone, 0.1);
    let behind = smoothstep(-AG_MK_AHEAD_M - 0.1, -AG_MK_AHEAD_M, along) * (1.0 - smoothstep(zone, zone + 0.2, along));
    return m.depth * fall * behind;
}

// After the car's own surface: its scuffs, the other cars' paint, flaked paint and broken
// lamps.
fn ag_mk_surface(g: ptr<function, AgSurf>, k: ptr<function, AgCar>, in: AgOut, d: AgCarD, car: bool) {
    if (!car) {
        return;
    }
    let block = ag_mk_block(in.agent);
    if (block == 0u) {
        return;
    }
    let head = ag_dent_cars[block];
    let n_marks = min(head.y, AG_MK_MAX);
    if (n_marks == 0u) {
        return;
    }
    let flags = (*g).m.flags;
    let role = (flags >> AG_ROLE_SHIFT) & 15u;
    if (role == AG_ROLE_GLASS || role == AG_ROLE_GLASS_TINT || role == AG_ROLE_INTERIOR || role == AG_ROLE_TYRE || role == AG_ROLE_WHEEL) {
        return;
    }
    let a = ag_agents[in.agent];
    let md = ag_models[a.model];
    let p = in.local;
    let nb = normalize(ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), (*g).n));
    let px = max(d.px, 0.0015 * distance(in.world, frame.cam_pos.xyz));
    let lamp = role == AG_ROLE_LENS || role == AG_ROLE_REFLECTOR || (flags & (AG_M_TAIL | AG_M_BRAKE | AG_M_INDICATOR | AG_M_HEAD | AG_M_DRL | AG_M_REVERSE)) != 0u;
    let paint = (flags & AG_M_PAINT) != 0u || role == AG_ROLE_LIVERY;
    // the bumper covers: low, ahead of the front axle or behind the rear one
    let y = p.y - (md.wheel[0].y - md.wheel_radius);
    let ahead = max(max(md.wheel[0].z, md.wheel[1].z), max(md.wheel[2].z, md.wheel[3].z));
    let behind = min(min(md.wheel[0].z, md.wheel[1].z), min(md.wheel[2].z, md.wheel[3].z));
    let ends = select(0.0, 1.0, p.z > ahead + AG_MK_BUMPER_AXLE_M || p.z < behind - AG_MK_BUMPER_AXLE_M);
    let bumper = ends * smoothstep(AG_MK_BUMPER_M.x - 0.05, AG_MK_BUMPER_M.x, y) * (1.0 - smoothstep(AG_MK_BUMPER_M.y - 0.05, AG_MK_BUMPER_M.y, y));
    let first = block + head.z;
    // the dents first: the crush here (the scuffs are on the undented body), the flaking and
    // the lamps
    var crush = 0.0;
    var flake = 0.0;
    var crack = 0.0;
    var dark = 0.0;
    for (var i = 0u; i < n_marks; i = i + 1u) {
        let m = ag_mk_read(first + i * AG_MK_ROWS);
        if (m.kind != AG_MK_DENT) {
            continue;
        }
        let c = ag_mk_crush(m, p);
        crush = max(crush, c);
        if (c <= 0.0) {
            continue;
        }
        let n = normalize(m.dir);
        let face = 1.0 - smoothstep(AG_MK_FLAKE_FACE_M, AG_MK_FLAKE_FACE_M + 0.15, dot(p - m.point, n) - c);
        flake = max(flake, smoothstep(AG_MK_FLAKE_M.x, AG_MK_FLAKE_M.y, c) * face);
        crack = max(crack, smoothstep(AG_MK_LAMP_CRACK_M.x, AG_MK_LAMP_CRACK_M.y, c));
        dark = max(dark, smoothstep(AG_MK_LAMP_DARK_M.x, AG_MK_LAMP_DARK_M.y, c));
    }
    var dull = 0.0;
    var scratch = 0.0;
    var through = 0.0;
    var smear = 0.0;
    var smear_rgb = vec3<f32>(0.0);
    for (var i = 0u; i < n_marks; i = i + 1u) {
        let m = ag_mk_read(first + i * AG_MK_ROWS);
        if (m.kind == AG_MK_DENT) {
            continue;
        }
        let seed = i * 977u + 13u;
        let n = normalize(m.dir);
        let rel = p - m.point;
        let along = dot(rel, n) - crush;
        if (along < -AG_MK_AHEAD_M - 0.1 || along > AG_MK_BEHIND_M + 0.15) {
            continue;
        }
        // the band: level across the face, a contact's width long
        let h = normalize(ag_mk_level(n));
        let v = cross(n, h);
        let sev = saturate(log2(max(m.energy, 1.0) / AG_MK_E.x) / log2(AG_MK_E.y / AG_MK_E.x));
        let half_h = clamp(AG_MK_H0_M * pow(max(m.energy, 1.0) / 500.0, AG_MK_H_POW), AG_MK_H_M.x, AG_MK_H_M.y);
        let on_face = m.slide - n * dot(m.slide, n);
        let half_len = max(2.0 * half_h, m.radius) + 0.5 * min(abs(dot(on_face, h)), 1.5);
        let half_tall = half_h + 0.5 * min(abs(dot(on_face, v)), 0.5);
        let bx = dot(rel, h);
        let by = dot(rel, v);
        let e = (bx * bx) / (half_len * half_len) + (by * by) / (half_tall * half_tall);
        if (e > 2.5) {
            continue;
        }
        // a ragged edge, and only the faces turned to the hit
        let rag = ag_mk_noise(vec2<f32>(bx / (0.4 * half_tall), by / (0.25 * half_tall)), seed) - 0.5;
        let face = smoothstep(-0.25, 0.3, dot(nb, -n));
        let depth_w = smoothstep(-AG_MK_AHEAD_M - 0.1, -AG_MK_AHEAD_M, along) * (1.0 - smoothstep(AG_MK_BEHIND_M - 0.1, AG_MK_BEHIND_M + 0.1, along));
        let edge = 0.04 + 2.0 * px / half_tall;
        let cover = (1.0 - smoothstep(0.75 - edge, 0.75 + edge, e + 0.8 * rag)) * face * depth_w;
        if (cover <= 0.0) {
            continue;
        }
        let core = (1.0 - smoothstep(0.35 - edge, 0.35 + edge, e + 0.7 * rag)) * face * depth_w;
        // the streaks run along the slide (level when it hardly slid)
        let l = length(on_face);
        let t = select(h, on_face / max(l, 1e-6), l > AG_MK_SLID_M);
        let u = cross(n, t);
        let x = dot(rel, t);
        let yy = dot(rel, u);
        let fine = ag_mk_band(x, yy, AG_MK_FINE, px, seed);
        let mid = ag_mk_band(x, yy, AG_MK_MID, px, seed + 1u);
        let deep = ag_mk_band(x, yy, vec3<f32>(AG_MK_WIDE.xy, AG_MK_WIDE.z * (0.25 + 0.75 * sev)), px, seed + 2u);
        dull = max(dull, cover * (0.5 + 0.5 * sev));
        // the core abraded whole (its streaks lighter still), the fine lines out to the edge
        let patchy = smoothstep(0.3, 0.7, ag_mk_noise(vec2<f32>(x / 0.15, yy / 0.03), seed + 7u));
        let abraded = core * (AG_MK_ABRADE.x + AG_MK_ABRADE.y * sev) * mix(0.55, 1.0, mid) * mix(0.35, 1.0, patchy);
        scratch = max(scratch, max(abraded, cover * max(fine * (0.6 + 0.4 * sev), mid)));
        through = max(through, core * deep * (0.3 + 0.7 * sev));
        // the other car's paint, in streaks along the slide (not from the fixed world)
        if ((m.paint >> 24u) != 0u) {
            // smudges (where the other surface pressed hardest) textured by its streaks
            let streaks = ag_mk_band(x, yy, vec3<f32>(0.6 * AG_MK_WIDE.x, 0.5 * AG_MK_WIDE.y, 0.6), px, seed + 5u);
            let smudge = ag_mk_patches(vec2<f32>(x, 2.0 * yy), AG_MK_SMUDGE_M, AG_MK_SMUDGE_SHARE.x + AG_MK_SMUDGE_SHARE.y * sev, px, seed + 6u);
            let sm = core * smudge * mix(0.35 + 0.65 * streaks, 1.0, 0.3 * sev) * AG_MK_SMEAR;
            if (sm > smear) {
                smear = sm;
                smear_rgb = ag_unpack_srgb(m.paint & 0xffffffu);
            }
        }
    }
    if (dull <= 0.0 && flake <= 0.0 && crack <= 0.0) {
        return;
    }
    var s = (*g).s;
    if (lamp) {
        // a lens or a lamp: scratched, cracked, then dark and pieces of its cover gone
        let q = vec2<f32>(p.x + 0.7 * p.z, p.y + 0.3 * p.z);
        let lines = ag_mk_cracks(q, 0.05, 0.0012, px, 91u) * crack;
        let gone = ag_mk_patches(q, 0.035, AG_MK_COVER_GONE * dark, px, 92u);
        s.rough = mix(s.rough, AG_MK_SCRATCH_ROUGH, max(scratch, lines));
        s.albedo = mix(s.albedo, AG_MK_LAMP_CRACK, lines);
        s.albedo = mix(s.albedo, AG_MK_LAMP_INSIDE, gone);
        s.metal = s.metal * (1.0 - gone);
        let lit = (1.0 - dark) * (1.0 - 0.7 * lines) * (1.0 - gone);
        (*g).m.emissive = vec4<f32>((*g).m.emissive.rgb * lit, (*g).m.emissive.a);
        (*k).emit = (*k).emit * lit;
        sky_coat = sky_coat * (1.0 - max(lines, gone));
        sky_coat_rough = mix(sky_coat_rough, AG_MK_SCRATCH_ROUGH, max(scratch, lines));
        (*g).s = s;
        return;
    }
    // the clear coat dulled over the band
    sky_coat = sky_coat * (1.0 - dull * (1.0 - AG_MK_DULL_LEFT));
    sky_coat_rough = mix(sky_coat_rough, max(sky_coat_rough, AG_MK_DULL_ROUGH), dull);
    // scratched: lighter, its coat gone in the line
    let screen = vec3<f32>(1.0) - (vec3<f32>(1.0) - s.albedo) * (vec3<f32>(1.0) - AG_MK_SCRATCH * AG_MK_SCRATCH_SCREEN);
    s.albedo = mix(s.albedo, screen, scratch);
    s.rough = mix(s.rough, max(s.rough, AG_MK_SCRATCH_ROUGH), scratch);
    sky_coat = sky_coat * (1.0 - scratch);
    // through it, and the paint flaked off the crushed face: the primer on a panel, the bare
    // plastic on a bumper (greyer where torn)
    let flakes = ag_mk_patches(p.xy + p.zz * vec2<f32>(0.8, -0.5), AG_MK_FLAKE_CELL_M, AG_MK_FLAKE_SHARE * flake * bumper, px, 77u);
    let bare = mix(AG_MK_PLASTIC, AG_MK_PLASTIC_TORN, ag_mk_noise(p.xy * 40.0 + p.zz * 23.0, 78u));
    let under = select(mix(AG_MK_PRIMER, bare, bumper), vec3<f32>(0.25), !paint && role != 0u);
    let gone = max(through, flakes);
    s.albedo = mix(s.albedo, under, gone);
    s.rough = mix(s.rough, mix(AG_MK_PRIMER_ROUGH, AG_MK_PLASTIC_ROUGH, bumper), gone);
    s.metal = s.metal * (1.0 - gone);
    sky_coat = sky_coat * (1.0 - gone);
    // the other car's paint over it
    s.albedo = mix(s.albedo, smear_rgb, smear);
    s.rough = mix(s.rough, AG_MK_SMEAR_ROUGH, smear);
    s.metal = s.metal * (1.0 - smear);
    sky_coat = sky_coat * (1.0 - 0.8 * smear);
    (*g).s = s;
}

// A web's radial cracks: `n` round it (`a` the turn, 0 to 1), each of its own length (up to
// `reach` m) and angle, lines `w` m wide at `r` m out.
fn ag_mk_spokes(a: f32, r: f32, n: f32, reach: f32, w: f32, seed: u32) -> f32 {
    let ang = fract(a) * n;
    let sk = i32(floor(ang));
    let jit = 0.2 + 0.6 * ag_mk_hash2(sk, 3, seed);
    let len = reach * (0.35 + 0.65 * ag_mk_hash2(sk, 4, seed));
    let dist = abs(fract(ang) - jit) / n * 6.2831853 * r;
    return (1.0 - smoothstep(0.5 * w, w, dist)) * (1.0 - smoothstep(0.8 * len, len, r));
}

// CM5's hook (`ag_cg_damage`): x a laminated windscreen's cracks (their roughness; their
// scatter added to the glass's haze), y 1 where a tempered side or rear pane has fallen out.
// `fr` the body's glass frame (`ag_cg_frame`: x the B-pillar along the body, y the glass's
// top), `px` the pixel's footprint, m.
fn ag_mk_glass(k: ptr<function, AgCar>, agent: u32, local: vec3<f32>, screen: bool, fr: vec4<f32>, px: f32) -> vec2<f32> {
    let block = ag_mk_block(agent);
    if (block == 0u) {
        return vec2<f32>(0.0);
    }
    let head = ag_dent_cars[block];
    let n_marks = min(head.y, AG_MK_MAX);
    // a side pane's own place (one decision a pane: tempered glass goes whole): its side, ahead
    // of or behind the B-pillar, mid height of the glass
    let side_pane = abs(local.x) > 0.3;
    let pane = vec3<f32>(sign(local.x) * 0.75, fr.y - 0.25, select(fr.x - 0.5, fr.x + 0.5, local.z >= fr.x));
    var web = 0.0;
    var gone = 0.0;
    let first = block + head.z;
    for (var i = 0u; i < n_marks; i = i + 1u) {
        let m = ag_mk_read(first + i * AG_MK_ROWS);
        if (m.kind != AG_MK_DENT) {
            continue;
        }
        let n = normalize(m.dir);
        if (screen) {
            // a front crush (pushed back) deep enough: the windscreen cracks round a point low
            // on it, over the crush
            let deep = smoothstep(AG_MK_SCREEN_J.x, AG_MK_SCREEN_J.y, m.energy) * smoothstep(0.5, 0.8, -n.z);
            if (deep <= 0.0) {
                continue;
            }
            let centre = vec2<f32>(clamp(m.point.x * 0.6, -0.45, 0.45), fr.y - AG_MK_WEB_DOWN_M);
            let q = vec2<f32>(local.x - centre.x, (local.y - centre.y) * 1.6);
            let r = length(q);
            let reach = mix(AG_MK_WEB_M.x, AG_MK_WEB_M.y, deep);
            if (r > reach * 1.2) {
                continue;
            }
            let w = max(AG_MK_CRACK_W_M, 0.8 * px);
            let fade = min(AG_MK_CRACK_W_M / w, 1.0);
            // radial cracks (each its own length, two sets: long and short), arcs between them
            // (closer near the centre), a crushed core
            let ang0 = atan2(q.y, q.x) / 6.2831853 + 0.5;
            let radial = max(ag_mk_spokes(ang0, r, 18.0, reach, w, i), ag_mk_spokes(ang0 + 0.013, r, 41.0, 0.45 * reach, w, i + 9u));
            let ring_gap = AG_MK_RING_M * (0.6 + 0.8 * r / reach);
            let sk = i32(floor(ang0 * 18.0));
            let rk = floor(r / ring_gap);
            let rd = abs(fract(r / ring_gap) - 0.5) * ring_gap;
            let arc = (1.0 - smoothstep(0.5 * w, w, rd)) * step(0.45, ag_mk_hash2(sk, i32(rk) + 17, i)) * (1.0 - smoothstep(0.3 * reach, 0.75 * reach, r));
            // the crushed core, and round it the fine cracks too close to see one by one
            let core = 1.0 - smoothstep(0.02, 0.06, r);
            let halo = AG_MK_WEB_HALO * (1.0 - smoothstep(0.03, 0.35 * reach, r));
            web = max(web, max(max(max(radial, arc) * fade, core), halo) * deep);
        } else if (side_pane) {
            gone = max(gone, step(AG_MK_PANE_GONE_M, ag_mk_crush(m, pane)));
        } else {
            // the rear window: a deep rear crush (pushed forward)
            gone = max(gone, step(AG_MK_REAR_GONE_M, m.depth) * step(0.8, n.z));
        }
    }
    if (web > 0.0) {
        (*k).fx.z = (*k).fx.z + AG_MK_CRACK_HAZE * web;
    }
    return vec2<f32>(AG_MK_CRACK_ROUGH * web, gone);
}
