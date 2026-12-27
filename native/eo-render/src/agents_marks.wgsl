// (`--car-damage`, CM11's marks; Docs/CAR-MATERIALS-PLAN.md 11.4; agents_dents.rs) What a hit
// leaves on a car besides its dent, drawn by the colour stage from the car's block of binding 16
// (eo-agents dent_stream `car_block`: its crash marks, eo-agents `feed::DamageMark`, four rows
// each). Appended after agents_dents.wgsl, and `ag_shade` spliced to call `ag_mk_surface` after
// the cars' own surface and CM3's and CM9's layers, CM5's `ag_cg_damage` to `ag_mk_glass`, and
// `ag_mk_glints` after look_light, only when the library holds dent weights; without them none
// of this is in any module. A car no hit has marked reads one word when another car is marked
// (none when no car is: the uniform bit), and changes nothing.
//
// - **Scuffs** (each entry of the record, a hit over the bumper threshold, 49 CFR 581.5): over
//   a band round the hit (as wide as the contact, when a dent of it says how wide), the clear
//   coat a little dulled, and scrapes: thin (about 0.5 to 5 mm), long, sharp lines along the
//   other surface's slide, sparse with the paint between them, densest at the contact's core,
//   in sets turned a few degrees off the slide (each line its own slight angle and bow; they
//   bunch, and some cross). Where the coat is cut they are light (the cut scatters white); the
//   deeper ones go through to the primer or, on a bumper, its plastic; the other car's paint
//   lies in thin streaks of its one colour among them and, where lighter than the paint under
//   it, on the coat in opaque, matte bands 1 to 3 cm wide. A line thinner than the pixel keeps
//   its share of it; a band of lines finer than the pixel draws as their mean (a lighter,
//   rougher band). Damage photographs 30-33, 38, g29, g30 and m01-m05, m12.
// - **Dents** (each settled dent): the paint flakes off the face that took the hit where the
//   crush is deep, in big chips with hard edges (the primer or the bumper's plastic under
//   them); a lamp in the crush cracks its cover, then goes dark (partly lit at the footprint's
//   edge), pieces of its cover gone (photographs 35, 37, g32, m06-m09).
// - **Glass** (`ag_mk_glass`, CM5's hook): a laminated windscreen behind a deep front crush
//   cracks in a web round a point, still in place, its cracks scattering only the light that
//   reaches them (CM5's haze) and, by day, each crack's faces mirroring the sky and the sun in
//   glints along it (`ag_mk_glints`); a tempered side or rear pane in a deep crush falls out
//   whole (photographs 39-43, m10, m11).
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
// The scrapes: sets of lines along the slide, each in bands across it (a band holds a line by
// its chance): x the band's width, y and z the narrowest and widest line, m. Fine and wide
// scratches (the clear coat cut), the gouges through the paint, the other car's paint.
const AG_MK_FINE: vec3<f32> = vec3<f32>(0.005, 0.0004, 0.0015);
const AG_MK_SCRATCH_LINES: vec3<f32> = vec3<f32>(0.02, 0.001, 0.006);
const AG_MK_GOUGE: vec3<f32> = vec3<f32>(0.03, 0.0015, 0.006);
const AG_MK_STREAK: vec3<f32> = vec3<f32>(0.018, 0.0015, 0.007);
const AG_MK_SMEAR_LINES: vec3<f32> = vec3<f32>(0.045, 0.006, 0.02);
// Their chance at the core: at the least and what the severity adds.
const AG_MK_FINE_SHARE: vec2<f32> = vec2<f32>(0.35, 0.3);
const AG_MK_SCRATCH_SHARE: vec2<f32> = vec2<f32>(0.55, 0.3);
const AG_MK_GOUGE_SHARE: vec2<f32> = vec2<f32>(0.05, 0.45);
const AG_MK_STREAK_SHARE: vec2<f32> = vec2<f32>(0.45, 0.35);
const AG_MK_SMEAR_SHARE: vec2<f32> = vec2<f32>(0.2, 0.5);
// A line's runs along the slide, m (shortest, longest), and the share of runs missing; the
// length over which its width wanders (to about half), m.
const AG_MK_RUN_M: vec2<f32> = vec2<f32>(0.1, 0.6);
const AG_MK_GAP: f32 = 0.2;
const AG_MK_WANDER_M: f32 = 0.04;
// No comb (photographs m01-m04: the lines splay, bow and cross; the bodies turned and rocked
// as they slid): each set of lines turned off the slide by its own angle, up to this either
// way, rad (8.6 degrees), and bowed by up to this, 1/m (its offset at x m along it, this x
// x squared); each line in a set turned again by up to this slope (2.9 degrees) and bowed by
// up to this, 1/m, about its own middle (a line that wanders to its band's edge ends there,
// thinning); the lines bunch, their chance swinging over about this many bands.
const AG_MK_SPREAD: f32 = 0.15;
const AG_MK_SET_BOW: f32 = 0.12;
const AG_MK_TILT: f32 = 0.05;
const AG_MK_LINE_BOW: f32 = 0.25;
const AG_MK_BUNCH: f32 = 4.0;
// The clear coat dulled over the band's core (the scratches finer than a millimetre, seen as
// one): what is left of its gloss, its roughness and how much lighter the paint reads.
const AG_MK_DULL_LEFT: f32 = 0.6;
const AG_MK_DULL_ROUGH: f32 = 0.25;
const AG_MK_DULL_LIGHT: f32 = 0.1;
// Scratched: the paint screened toward a light grey (photographs m01, m02, m04), rougher, its
// coat gone in the line.
const AG_MK_SCRATCH: vec3<f32> = vec3<f32>(0.75, 0.75, 0.73);
const AG_MK_SCRATCH_SCREEN: f32 = 0.85;
const AG_MK_SCRATCH_ROUGH: f32 = 0.55;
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
// The other car's paint in its streaks: its cover at the most and its roughness (photographs
// m04, m05: thin streaks of one colour along the slide, not a coat).
const AG_MK_SMEAR: f32 = 0.9;
const AG_MK_SMEAR_ROUGH: f32 = 0.55;
// And laid on the coat in bands (photograph m04: white on a dark car, opaque and matte, 1 to 3
// cm wide with hard edges, thick where the contact began and thinning to its far end, there
// breaking into strands; more of the contact's core under it than under the scratches): x
// the band, y and z the narrowest and widest deposit, m; its chance at the core (at the least
// and what the severity adds); its cover and roughness (a dry, rough paint film, no coat over
// it); the strands' spacing, m. A deposit thinner than its middle is seen only where it is
// lighter than the paint under it (a thin light film scatters back over a dark coat; a thin
// dark one hardly darkens a light coat: m05, blue on a light bumper, thin streaks only): it
// takes this much more lightness (linear luminance) to show, from the least to the whole.
const AG_MK_DEPOSIT_M: vec3<f32> = vec3<f32>(0.055, 0.01, 0.03);
const AG_MK_DEPOSIT_SHARE: vec2<f32> = vec2<f32>(0.55, 0.4);
const AG_MK_DEPOSIT: f32 = 0.95;
const AG_MK_DEPOSIT_ROUGH: f32 = 0.8;
const AG_MK_STRAND_M: f32 = 0.004;
const AG_MK_DEPOSIT_LIGHTER: vec2<f32> = vec2<f32>(0.1, 0.35);
// A dent's crush (its depth at the point under the footprint's biweight fall, m) where a
// bumper's paint flakes off the face that took the hit (a panel's holds, creased: photographs
// 30, m07), a lamp's cover cracks and a lamp goes dark; how far behind the face the flaking
// reaches, m; the chips' size, m, and their share of the bumper at the most (photographs m06,
// m07: a few big pieces with hard edges); how much of a chip is bare to the plastic (the rest a
// rim of primer, where the paint broke back further than the layer under it).
const AG_MK_FLAKE_M: vec2<f32> = vec2<f32>(0.08, 0.2);
const AG_MK_FLAKE_FACE_M: f32 = 0.12;
const AG_MK_FLAKE_CELL_M: f32 = 0.09;
const AG_MK_FLAKE_SHARE: f32 = 0.16;
const AG_MK_FLAKE_CORE: f32 = 0.74;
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
// and most; its cracks' width, m, and roughness; the share of the fine cracks round its
// centre (too close to see one by one). A rear crush this deep takes the rear window out, m.
const AG_MK_SCREEN_J: vec2<f32> = vec2<f32>(15000.0, 35000.0);
const AG_MK_WEB_DOWN_M: f32 = 0.3;
const AG_MK_WEB_M: vec2<f32> = vec2<f32>(0.2, 0.55);
const AG_MK_WEB_HALO: f32 = 0.22;
const AG_MK_REAR_GONE_M: f32 = 0.2;
// (a crack's line, an estimate: over 200 crossings in photograph 41 it is 2.8 pixels wide at
// the median, near a millimetre a pixel if the flyer under the wiper is a letter sheet, some two
// of them the camera's blur; dozens of them round a point in 39 and m10), the concentric
// cracks' spacing near the centre, m, and their chance in a sector.
const AG_MK_CRACK_W_M: f32 = 0.002;
const AG_MK_CRACK_ROUGH: f32 = 0.6;
const AG_MK_RING_M: f32 = 0.018;
const AG_MK_RING_SHARE: f32 = 0.5;
// What a crack scatters of the light that reaches it (CM5's haze, `k.fx.z`, which
// `ag_cf_light` lights by the open sky and the sun round the glass, a little more than the
// body's own diffuse light): at a crushed core, white glass dust (photographs 39-41, m10),
// set so a cracked area reads no brighter on average than white paint beside it, by day or
// by night (CM11's sheet: the web's mean against the white hood). No crack glows of itself.
const AG_MK_CRACK_SCATTER: f32 = 0.45;
// A crack's faces (the glass split through, each side a face of glass to air): by day they
// mirror the sun and the sky in glints along the crack (photographs 39-41, m10). A face's
// tilt off the glass's own normal, across the crack, rad (each crack its own side and angle,
// 14 to 63 degrees), wandering along it by up to half this either way, rad, over about this
// length, m (the fracture twists); its reflectance (light inside the glass meets the gap past its critical
// angle, 42 degrees, and is all reflected; nearer the normal a few percent: a mean over a
// face's hackles) and its roughness (GGX alpha).
const AG_MK_FACE_TILT: vec2<f32> = vec2<f32>(0.25, 1.1);
const AG_MK_FACE_TWIST: f32 = 0.6;
const AG_MK_FACE_TWIST_M: f32 = 0.03;
const AG_MK_FACE_F: f32 = 0.6;
const AG_MK_FACE_A: f32 = 0.12;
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

// A set of lines' own frame (x along them, y across) from the slide's: turned off it by its
// own angle and bowed, so that the sets splay and cross.
fn ag_mk_set(x: f32, y: f32, seed: u32) -> vec2<f32> {
    let ang = AG_MK_SPREAD * (2.0 * ag_mk_hash(seed * 7u + 1u) - 1.0);
    let bow = AG_MK_SET_BOW * (2.0 * ag_mk_hash(seed * 7u + 2u) - 1.0);
    let cs = cos(ang);
    let sn = sin(ang);
    let xr = x * cs + y * sn;
    return vec2<f32>(xr, y * cs - x * sn + bow * xr * xr);
}

// The lines' chance in band `k`: `share` swung over a few bands (they bunch, leaving gaps),
// its mean kept.
fn ag_mk_bunch(k: f32, share: f32, seed: u32) -> f32 {
    return share * (0.3 + 1.4 * ag_mk_noise(vec2<f32>((k + 0.5) / AG_MK_BUNCH, 3.7), seed + 3u));
}

// A line's offset from its band's middle at `dx` m from its own middle along it: its place,
// its own slope and bow; `room` m the most it may wander (then it ends, thinning: the second
// value, its width's share left).
fn ag_mk_wander(ki: i32, dx: f32, room: f32, seed: u32) -> vec2<f32> {
    let off = 0.4 * room * (2.0 * ag_mk_hash2(ki, 3, seed) - 1.0) + AG_MK_TILT * (2.0 * ag_mk_hash2(ki, 10, seed) - 1.0) * dx + AG_MK_LINE_BOW * (2.0 * ag_mk_hash2(ki, 11, seed) - 1.0) * dx * dx;
    return vec2<f32>(off, 1.0 - smoothstep(0.6 * room, room, abs(off)));
}

// Thin lines along `x`, hashed across `y`: each band `c.x` m across holds one by the chance
// `share` (bunched), `c.y` to `c.z` m wide (more of them fine), at its own small slope and bow,
// reaching its own way along the scrape (up to `reach` m from its middle) in runs with gaps,
// thinning to nothing at a run's ends; each its own strength. 0 to 1: the share of the pixel
// (`px` m) a line covers (a line thinner than it fades), the lines' mean where the pixel is
// wider than a band.
fn ag_mk_lines(x: f32, y: f32, c: vec3<f32>, share: f32, reach: f32, px: f32, seed: u32) -> f32 {
    if (share <= 0.0) {
        return 0.0;
    }
    let k = floor(y / c.x);
    let ki = i32(k);
    let h_on = ag_mk_hash2(ki, 1, seed);
    let h_w = ag_mk_hash2(ki, 2, seed);
    let w = mix(c.y, c.z, h_w * h_w);
    // its own reach along the scrape, about its own middle, and its path there
    let ext = reach * mix(0.3, 1.0, ag_mk_hash2(ki, 4, seed));
    let x0 = 0.4 * reach * (ag_mk_hash2(ki, 5, seed) - 0.5);
    let ends = 1.0 - smoothstep(0.75 * ext, ext, abs(x - x0));
    let path = ag_mk_wander(ki, x - x0, 0.5 * (c.x - w), seed);
    let mid = (k + 0.5) * c.x + path.x;
    // its runs and the gaps between them
    let run = mix(AG_MK_RUN_M.x, AG_MK_RUN_M.y, ag_mk_hash2(ki, 6, seed));
    let xs = x / run + 31.0 * ag_mk_hash2(ki, 7, seed);
    let j = floor(xs);
    let f = xs - j;
    let live = step(AG_MK_GAP, ag_mk_hash2(ki, i32(j) + 101, seed + 1u));
    // (thinning only where a gap follows or went before)
    let after = step(AG_MK_GAP, ag_mk_hash2(ki, i32(j) + 102, seed + 1u));
    let before = step(AG_MK_GAP, ag_mk_hash2(ki, i32(j) + 100, seed + 1u));
    let taper = max(smoothstep(0.0, 0.25, f), before) * max(1.0 - smoothstep(0.7, 1.0, f), after);
    let wander = 0.55 + 0.45 * ag_mk_noise(vec2<f32>(x / AG_MK_WANDER_M + 7.0 * ag_mk_hash2(ki, 9, seed), k), seed + 2u);
    let ww = w * taper * ends * wander * path.y;
    // the pixel's share the line covers (a box across it)
    let d = abs(y - mid);
    let pw = max(px, 1e-5);
    let cover = saturate((min(d + 0.5 * pw, 0.5 * ww) - max(d - 0.5 * pw, -0.5 * ww)) / pw);
    let line = step(h_on, ag_mk_bunch(k, share, seed)) * live * cover * mix(0.6, 1.0, ag_mk_hash2(ki, 8, seed));
    // the mean: the chance, a mean line's share of its band, the runs, the tapers, the
    // wandering, the strengths, the lines' ends in their bands and the reaches
    let mean = share * (mix(c.y, c.z, 0.33) / c.x) * (1.0 - AG_MK_GAP) * 0.6 * 0.78 * 0.8 * 0.75 * (1.0 - smoothstep(0.3 * reach, reach, abs(x)));
    return mix(line, mean, smoothstep(0.5 * c.x, c.x, px));
}

// The other car's paint laid in bands (`AG_MK_DEPOSIT_M`) along `x`, hashed across `y` as the
// lines: each band its own start and length along the scrape (its end up to `reach` m out),
// thick at its start and thinning to its end, there breaking into strands; its edges hard
// (the pixel's share) and a little ragged. 0 to 1 as `ag_mk_lines`.
fn ag_mk_deposit(x: f32, y: f32, share: f32, reach: f32, px: f32, seed: u32) -> f32 {
    if (share <= 0.0) {
        return 0.0;
    }
    let c = AG_MK_DEPOSIT_M;
    let k = floor(y / c.x);
    let ki = i32(k);
    let w = mix(c.y, c.z, ag_mk_hash2(ki, 2, seed));
    // where it starts and how far it runs (along `x`), and its width along it
    let len = reach * mix(0.35, 1.1, ag_mk_hash2(ki, 4, seed));
    let xs = -reach * mix(0.25, 0.9, ag_mk_hash2(ki, 5, seed));
    let u = (x - xs) / len;
    let taper = smoothstep(0.0, 0.06, u) * sqrt(saturate(1.0 - u));
    let ragged = 0.8 + 0.2 * ag_mk_noise(vec2<f32>(x / 0.012, k * 3.1), seed + 4u);
    let path = ag_mk_wander(ki, x - xs - 0.3 * len, 0.5 * (c.x - w), seed);
    let ww = w * taper * ragged * path.y;
    let d = abs(y - (k + 0.5) * c.x - path.x);
    let pw = max(px, 1e-5);
    let cover = saturate((min(d + 0.5 * pw, 0.5 * ww) - max(d - 0.5 * pw, -0.5 * ww)) / pw);
    // its strands toward its end (their mean where the pixel is wider than one)
    let strands = mix(step(0.42, ag_mk_noise(vec2<f32>(y / AG_MK_STRAND_M, x / 0.15), seed + 5u)), 0.58, smoothstep(0.5 * AG_MK_STRAND_M, 1.5 * AG_MK_STRAND_M, px));
    let dep = step(ag_mk_hash2(ki, 1, seed), ag_mk_bunch(k, share, seed)) * cover * mix(1.0, strands, smoothstep(0.45, 0.85, u));
    // the mean: the chance, a mean deposit's share of its band (its taper and strands) and the
    // reaches
    let mean = share * (0.5 * (c.y + c.z) / c.x) * 0.5 * (1.0 - smoothstep(0.3 * reach, reach, abs(x)));
    return mix(dep, mean, smoothstep(0.5 * c.x, c.x, px));
}

// Chips (flaked paint, a lens's lost pieces) over `q`: a few big irregular pieces about `cell`
// m across covering about `share` of it, their edges hard (a pixel wide) and jagged: 0 or 1,
// their share where the pixel is wider than a piece.
fn ag_mk_chips(q: vec2<f32>, cell: f32, share: f32, px: f32, seed: u32) -> f32 {
    if (share <= 0.0) {
        return 0.0;
    }
    let p = q / cell;
    let warp = vec2<f32>(ag_mk_noise(p * 1.7, seed + 2u), ag_mk_noise(p * 1.7 + vec2<f32>(4.1, 1.7), seed + 3u)) - 0.5;
    let n = 0.85 * ag_mk_noise(p + 0.7 * warp, seed) + 0.15 * ag_mk_noise(p * 5.0, seed + 1u);
    // the level leaving about `share` above it (the noise gathers round its middle)
    let level = 1.0 - 0.75 * sqrt(0.5 * min(share, 1.0));
    let edge = max(0.6 * px / cell, 1e-3);
    return mix(smoothstep(level - edge, level + edge, n), share, smoothstep(0.4 * cell, 1.2 * cell, px));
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
    let p = in.local; // (agents_dents.rs: the undented body's, `in.rest`, as the marks' record is)
    let nb = normalize(ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), (*g).n));
    let px = max(d.px, 0.0015 * distance(in.world, frame.cam_pos.xyz));
    // (`--car-split`: a kind no material of this pipeline has compiles out)
    let lamp = (ag_fam_role(AG_ROLE_LENS) && role == AG_ROLE_LENS) || (ag_fam_role(AG_ROLE_REFLECTOR) && role == AG_ROLE_REFLECTOR) || (AG_FAM_LAMP && (flags & (AG_M_MARKER | AG_M_TAIL | AG_M_BRAKE | AG_M_INDICATOR | AG_M_HEAD | AG_M_DRL | AG_M_REVERSE)) != 0u);
    let paint = (AG_FAM_PAINT && (flags & AG_M_PAINT) != 0u) || (ag_fam_role(AG_ROLE_LIVERY) && role == AG_ROLE_LIVERY);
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
    var dep = 0.0;
    var dep_rgb = vec3<f32>(0.0);
    // (the paint under a deposit: how much lighter the deposit is)
    let own = dot((*g).s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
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
        // only the faces turned to the hit, near its depth
        let face = smoothstep(-0.25, 0.3, dot(nb, -n));
        let depth_w = smoothstep(-AG_MK_AHEAD_M - 0.1, -AG_MK_AHEAD_M, along) * (1.0 - smoothstep(AG_MK_BEHIND_M - 0.1, AG_MK_BEHIND_M + 0.1, along));
        let on = face * depth_w;
        if (on <= 0.0) {
            continue;
        }
        // the coat dulled over the band's core, evenly
        dull = max(dull, (1.0 - smoothstep(0.3, 1.0, e)) * on * (0.4 + 0.6 * sev));
        // the lines run along the slide (level when it hardly slid), each set its own way
        let l = length(on_face);
        let t = select(h, on_face / max(l, 1e-6), l > AG_MK_SLID_M);
        let u = cross(n, t);
        let x = dot(rel, t);
        let yy = dot(rel, u);
        // the band's reach along the lines and across them
        let th = vec2<f32>(dot(t, h), dot(u, h)) / half_len;
        let tv = vec2<f32>(dot(t, v), dot(u, v)) / half_tall;
        let reach = inverseSqrt(max(th.x * th.x + tv.x * tv.x, 1e-6));
        let across = inverseSqrt(max(th.y * th.y + tv.y * tv.y, 1e-6));
        // the chance of a line: the core's whole, fewer toward the band's edges
        let a = abs(yy) / across;
        let dens = (1.0 - smoothstep(0.35, 1.05, a)) * on;
        let dens_core = (1.0 - smoothstep(0.15, 0.75, a)) * on;
        // (the wide scratches in two sets, the second sparser, crossing the first)
        let scratches = dens * (AG_MK_SCRATCH_SHARE.x + AG_MK_SCRATCH_SHARE.y * sev);
        let f0 = ag_mk_set(x, yy, seed);
        let f1 = ag_mk_set(x, yy, seed + 1u);
        let f2 = ag_mk_set(x, yy, seed + 5u);
        let f3 = ag_mk_set(x, yy, seed + 2u);
        let fine = ag_mk_lines(f0.x, f0.y, AG_MK_FINE, dens * (AG_MK_FINE_SHARE.x + AG_MK_FINE_SHARE.y * sev), reach, px, seed);
        let wide = max(ag_mk_lines(f1.x, f1.y, AG_MK_SCRATCH_LINES, 0.7 * scratches, reach, px, seed + 1u), ag_mk_lines(f2.x, f2.y, AG_MK_SCRATCH_LINES * vec3<f32>(1.37, 1.0, 1.0), 0.35 * scratches, 0.8 * reach, px, seed + 5u));
        let gouge = ag_mk_lines(f3.x, f3.y, AG_MK_GOUGE, dens_core * (AG_MK_GOUGE_SHARE.x + AG_MK_GOUGE_SHARE.y * sev), 0.8 * reach, px, seed + 2u);
        scratch = max(scratch, max(fine, wide));
        through = max(through, gouge);
        // the other car's paint (not from the fixed world): thin streaks along the slide, and
        // laid on the coat in bands where it is lighter than the paint under it
        if ((m.paint >> 24u) != 0u) {
            let rgb = ag_unpack_srgb(m.paint & 0xffffffu);
            // (where the surfaces pressed: the core and a little past it)
            let dens_paint = (1.0 - smoothstep(0.2, 0.9, a)) * on;
            let f4 = ag_mk_set(x, yy, seed + 3u);
            let f5 = ag_mk_set(x, yy, seed + 4u);
            let streak = ag_mk_lines(f4.x, f4.y, AG_MK_STREAK, dens_paint * (AG_MK_STREAK_SHARE.x + AG_MK_STREAK_SHARE.y * sev), 0.85 * reach, px, seed + 3u);
            let broad = ag_mk_lines(f5.x, f5.y, AG_MK_SMEAR_LINES, dens_paint * (AG_MK_SMEAR_SHARE.x + AG_MK_SMEAR_SHARE.y * sev), 0.6 * reach, px, seed + 4u);
            let sm = max(streak, broad) * AG_MK_SMEAR;
            if (sm > smear) {
                smear = sm;
                smear_rgb = rgb;
            }
            let lighter = smoothstep(AG_MK_DEPOSIT_LIGHTER.x, AG_MK_DEPOSIT_LIGHTER.y, dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) - own);
            if (lighter > 0.0) {
                // (two sets, crossing)
                let laid = (1.0 - smoothstep(0.25, 0.85, a)) * on * (AG_MK_DEPOSIT_SHARE.x + AG_MK_DEPOSIT_SHARE.y * sev);
                let f6 = ag_mk_set(x, yy, seed + 6u);
                let f7 = ag_mk_set(x, yy, seed + 8u);
                let dp = max(ag_mk_deposit(f6.x, f6.y, laid, 0.8 * reach, px, seed + 6u), ag_mk_deposit(f7.x, f7.y, 0.6 * laid, 0.7 * reach, px, seed + 8u)) * AG_MK_DEPOSIT * lighter;
                if (dp > dep) {
                    dep = dp;
                    dep_rgb = rgb;
                }
            }
        }
    }
    if (max(max(dull, scratch), max(through, max(smear, dep))) <= 0.0 && flake <= 0.0 && crack <= 0.0) {
        return;
    }
    var s = (*g).s;
    if (lamp) {
        // a lens or a lamp: scratched, cracked, then dark and pieces of its cover gone
        let q = vec2<f32>(p.x + 0.7 * p.z, p.y + 0.3 * p.z);
        let lines = ag_mk_cracks(q, 0.05, 0.0012, px, 91u) * crack;
        let gone = ag_mk_chips(q, 0.035, AG_MK_COVER_GONE * dark, px, 92u);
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
    // the clear coat dulled over the band's core, the paint a little lighter there
    let screen = vec3<f32>(1.0) - (vec3<f32>(1.0) - s.albedo) * (vec3<f32>(1.0) - AG_MK_SCRATCH * AG_MK_SCRATCH_SCREEN);
    sky_coat = sky_coat * (1.0 - dull * (1.0 - AG_MK_DULL_LEFT));
    sky_coat_rough = mix(sky_coat_rough, max(sky_coat_rough, AG_MK_DULL_ROUGH), dull);
    s.albedo = mix(s.albedo, screen, AG_MK_DULL_LIGHT * dull);
    // scratched: light, its coat gone in the line
    s.albedo = mix(s.albedo, screen, scratch);
    s.rough = mix(s.rough, max(s.rough, AG_MK_SCRATCH_ROUGH), scratch);
    sky_coat = sky_coat * (1.0 - scratch);
    // through it, and the paint flaked off the crushed face in chips: the primer on a panel,
    // the bare plastic on a bumper, a rim of primer round it
    // (only paint, or a body part of no role, flakes or is cut through: a plate, a grille or
    // bare trim keeps its face)
    let painted = paint || (ag_fam_role(0u) && role == 0u);
    let chip = p.xy + p.zz * vec2<f32>(0.8, -0.5);
    let share = select(0.0, AG_MK_FLAKE_SHARE * flake * bumper, painted);
    let flakes = ag_mk_chips(chip, AG_MK_FLAKE_CELL_M, share, px, 77u);
    let bare = mix(AG_MK_PRIMER, AG_MK_PLASTIC, ag_mk_chips(chip, AG_MK_FLAKE_CELL_M, AG_MK_FLAKE_CORE * share, px, 77u) / max(flakes, 1e-3));
    let under = mix(AG_MK_PRIMER, mix(AG_MK_PLASTIC_TORN, bare, flakes), bumper);
    let gone = select(0.0, max(through, flakes), painted);
    s.albedo = mix(s.albedo, under, gone);
    s.rough = mix(s.rough, mix(AG_MK_PRIMER_ROUGH, AG_MK_PLASTIC_ROUGH, bumper), gone);
    s.metal = s.metal * (1.0 - gone);
    sky_coat = sky_coat * (1.0 - gone);
    // the other car's paint over it: its streaks, then its deposit on the coat (matte, no
    // coat's gloss over it)
    s.albedo = mix(s.albedo, smear_rgb, smear);
    s.rough = mix(s.rough, AG_MK_SMEAR_ROUGH, smear);
    s.metal = s.metal * (1.0 - smear);
    sky_coat = sky_coat * (1.0 - 0.8 * smear);
    s.albedo = mix(s.albedo, dep_rgb, dep);
    s.rough = mix(s.rough, AG_MK_DEPOSIT_ROUGH, dep);
    s.metal = s.metal * (1.0 - dep);
    sky_coat = sky_coat * (1.0 - dep);
    (*g).s = s;
}

// A web's radial crack `k` of `n` round it: where it is at `r` m out (in turns times `n`: it
// bends as it runs out) and its length (up to `reach` m).
fn ag_mk_spoke(k: f32, n: f32, r: f32, reach: f32, seed: u32) -> vec2<f32> {
    let ki = i32(k - n * floor(k / n));
    let at = k + 0.15 + 0.7 * ag_mk_hash2(ki, 3, seed) + 0.6 * (ag_mk_hash2(ki, 5, seed) - 0.5) * r / reach;
    return vec2<f32>(at, reach * (0.3 + 0.7 * ag_mk_hash2(ki, 4, seed)));
}

// A crack line `w` m wide, `d` m off it: its whole width counts as `w`.
fn ag_mk_crack(d: f32, w: f32) -> f32 {
    return 1.0 - smoothstep(0.25 * w, 0.75 * w, d);
}

// A crack's face (crack `id`, `s` m along it): its tilt off the glass's normal, across the
// crack, rad: its own side and angle, twisting along it.
fn ag_mk_tilt(id: i32, s: f32, seed: u32) -> f32 {
    let side = select(-1.0, 1.0, ag_mk_hash2(id, 72, seed) < 0.5);
    let twist = AG_MK_FACE_TWIST * (ag_mk_noise(vec2<f32>(s / AG_MK_FACE_TWIST_M, f32(id & 1023)), seed + 3u) - 0.5);
    return side * mix(AG_MK_FACE_TILT.x, AG_MK_FACE_TILT.y, ag_mk_hash2(id, 71, seed)) + twist;
}

// A web round `q` = 0 (m on the glass): `n` radial cracks, each its own length and bend, and
// between each two a concentric crack (a chord across the sector, at its own distance there:
// the rings broken into an uneven polygon), denser near the centre; lines `w` m wide. With
// `rings` false only the radial ones. x the crack's line (0 to 1), y and z its direction on
// the glass (in `q`'s frame), w its face's tilt (`ag_mk_tilt`), of the crack the point is on.
fn ag_mk_web(q: vec2<f32>, n: f32, reach: f32, w: f32, rings: bool, seed: u32) -> vec4<f32> {
    let r = length(q);
    let ang = (atan2(q.y, q.x) / 6.2831853 + 0.5) * n;
    let k = floor(ang);
    let s0 = ag_mk_spoke(k - 1.0, n, r, reach, seed);
    let s1 = ag_mk_spoke(k, n, r, reach, seed);
    let s2 = ag_mk_spoke(k + 1.0, n, r, reach, seed);
    // the sector the point is in: between which two
    let past = ang >= s1.x;
    let lo = select(s0, s1, past);
    let hi = select(s1, s2, past);
    let arc = 6.2831853 * r / n;
    let to_lo = ag_mk_crack(abs(ang - lo.x) * arc, w) * (1.0 - smoothstep(0.8 * lo.y, lo.y, r));
    let to_hi = ag_mk_crack(abs(hi.x - ang) * arc, w) * (1.0 - smoothstep(0.8 * hi.y, hi.y, r));
    // (a radial crack runs out along `q`)
    let lo_k = select(k - 1.0, k, past);
    let spoke = lo_k + select(0.0, 1.0, to_hi > to_lo);
    var web = vec4<f32>(max(to_lo, to_hi), q / max(r, 1e-6), ag_mk_tilt(i32(spoke - n * floor(spoke / n)), r, seed));
    if (rings) {
        let sector = i32(lo_k - n * floor(lo_k / n));
        let th = ((0.5 * (lo.x + hi.x)) / n - 0.5) * 6.2831853;
        let dir = vec2<f32>(cos(th), sin(th));
        let rp = dot(q, dir);
        let gap = AG_MK_RING_M * (0.6 + 0.9 * rp / reach);
        let j = floor(rp / gap);
        let ring = (j + 0.5 + 0.7 * (ag_mk_hash2(sector, i32(j) + 17, seed) - 0.5)) * gap;
        let chord = ag_mk_crack(abs(rp - ring), w) * step(1.0 - AG_MK_RING_SHARE, ag_mk_hash2(sector, i32(j) + 41, seed));
        let on = chord * (1.0 - smoothstep(0.35 * reach, 0.95 * reach, r));
        if (on > web.x) {
            // (a chord runs across its sector)
            let along = vec2<f32>(-dir.y, dir.x);
            web = vec4<f32>(on, along, ag_mk_tilt(sector * 64 + i32(j) + 1000, dot(q, along), seed + 5u));
        }
    }
    return web;
}

// The crack on the pixel, for `ag_mk_glints` after look_light: xyz its face's normal (the
// body's frame), w its line's share of the pixel over CM5's gain (0: no crack).
var<private> ag_mk_glint: vec4<f32>;

// CM5's hook (`ag_cg_damage`): x a laminated windscreen's cracks (their roughness; their
// scatter added to the glass's haze on the face that carries it, `outer`, over CM5's gain
// `cg`, which scales the lit colour for the second face's reflection and must not scale the
// cracks'; and there the crack on the pixel and its face, `ag_mk_glint`), y 1 where a tempered
// side or rear pane has fallen out. `nout` the face's normal out of the body (the body's
// frame), `fr` the body's glass frame (`ag_cg_frame`: x the B-pillar along the body, y the
// glass's top), `px` the pixel's footprint, m.
fn ag_mk_glass(k: ptr<function, AgCar>, agent: u32, local: vec3<f32>, nout: vec3<f32>, screen: bool, outer: bool, cg: f32, fr: vec4<f32>, px: f32) -> vec2<f32> {
    let block = ag_mk_block(agent);
    if (block == 0u) {
        return vec2<f32>(0.0);
    }
    let head = ag_dent_cars[block];
    let n_marks = min(head.y, AG_MK_MAX);
    // a side pane's own place (one decision a pane: tempered glass goes whole): its side, ahead
    // of or behind the B-pillar, mid height of the glass. Which pane by the way it faces, not by
    // how far out it lies: the rear window is as wide as the car.
    let side_pane = abs(nout.x) > 0.6;
    let pane = vec3<f32>(sign(local.x) * 0.75, fr.y - 0.25, select(fr.x - 0.5, fr.x + 0.5, local.z >= fr.x));
    var web = 0.0;
    var gone = 0.0;
    // (the strongest crack line here: its share of the pixel, its direction and its face)
    var line = vec4<f32>(0.0);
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
            // (the cracks wider near the centre, where the layers parted round them; one thinner
            // than the pixel keeps its share of it)
            let cw = AG_MK_CRACK_W_M * (1.3 - 0.6 * r / reach);
            let w = max(cw, px);
            let fade = min(cw / w, 1.0);
            // two webs: the long cracks with their rings, short radial ones between
            let wa = ag_mk_web(q, 37.0, reach, w, true, i);
            let wb = ag_mk_web(q, 97.0, 0.45 * reach, w, false, i + 9u);
            let cracks = select(wa, wb, wb.x > wa.x);
            // the crushed core, and round it the fine cracks too close to see one by one
            let core = 1.0 - smoothstep(0.0, 0.06, r);
            let halo = AG_MK_WEB_HALO * (1.0 - smoothstep(0.03, 0.35 * reach, r));
            // (each crack paler or brighter by how far its face leans, an estimate)
            let seen = cracks.x * fade * deep * (0.4 + 0.5 * abs(cracks.w));
            web = max(web, max(seen, max(core, halo) * deep));
            if (seen > line.x) {
                line = vec4<f32>(seen, cracks.yzw);
            }
        } else if (side_pane) {
            gone = max(gone, step(AG_MK_PANE_GONE_M, ag_mk_crush(m, pane)));
        } else {
            // the rear window: a deep rear crush (pushed forward)
            gone = max(gone, step(AG_MK_REAR_GONE_M, m.depth) * step(0.8, n.z) * step(nout.z, -0.1));
        }
    }
    if (web > 0.0 && outer) {
        (*k).fx.z = (*k).fx.z + AG_MK_CRACK_SCATTER * min(web, 1.0) / max(cg, 1.0);
        if (line.x > 0.0) {
            // the crack's face: the glass's normal turned across the crack (`q`'s frame on the
            // glass: x the body's across, y up the glass)
            let e1 = normalize(vec3<f32>(1.0, 0.0, 0.0) - nout * nout.x);
            let e2 = cross(nout, e1) * select(1.0, -1.0, cross(nout, e1).y < 0.0);
            let across = cross(nout, normalize(e1 * line.y + e2 * line.z));
            ag_mk_glint = vec4<f32>(nout * cos(line.w) + across * sin(line.w), min(line.x, 1.0) / max(cg, 1.0));
        }
    }
    return vec2<f32>(AG_MK_CRACK_ROUGH * web, gone);
}

// GGX's distribution times Smith's height-correlated visibility (the BRDF over its Fresnel),
// `a` its alpha.
fn ag_mk_ggx(nh: f32, nv: f32, nl: f32, a: f32) -> f32 {
    let a2 = a * a;
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let vis = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-5);
    return a2 / (LK_PI * dd * dd) * vis;
}

// After look_light (`ag_shade`, before CM5's gain): the light a windscreen's crack faces
// mirror (`ag_mk_glint`): the sky (or the ground) along each face's reflection and the sun's
// glint off it where the sun reaches the glass (look_light's `lk_key_vis`), fogged as the
// glass's own glints and over its alpha as they are (`ag_car_finish`). `open`: x the open
// sky's share over the glass, y the garages' light (as `ag_cf_light` lights the haze). By day
// only: no crack glows of itself, and the night's own light is the street's lamps.
fn ag_mk_glints(c: vec4<f32>, agent: u32, g: AgSurf, world: vec3<f32>, open: vec2<f32>) -> vec4<f32> {
    // (few pixels have a crack: both sides computed and selected, agents_draw.wgsl `ag_cp_settle`)
    let day = smoothstep(-0.03, 0.18, look.sun.y);
    let live = (ag_mk_glint.w > 0.0) & (day > 0.0);
    // the face turned to the eye (the crack's other face looks the other way)
    let n0 = normalize(ag_rotate(ag_agents[agent].rot, select(vec3<f32>(0.0, 1.0, 0.0), ag_mk_glint.xyz, live)));
    let n = select(-n0, n0, dot(n0, g.v) >= 0.0);
    let nv = max(dot(n, g.v), 1e-3);
    let r = reflect(-g.v, n);
    let sky = (mix(look.hemi_ground.xyz, look.hemi_sky.xyz, r.y * 0.5 + 0.5) + look.ambient.xyz) * (open.x * g.s.ao / LK_PI);
    let l = look.key_dir.xyz;
    let nl = dot(n, l);
    let h = (l + g.v) * inverseSqrt(max(dot(l + g.v, l + g.v), 1e-8));
    let nl0 = max(nl, 0.0);
    let sun = look.key.xyz * select(0.0, lk_key_vis * open.y * nl0 * ag_mk_ggx(max(dot(n, h), 0.0), nv, nl0, AG_MK_FACE_A), (nl > 0.0) & (dot(g.n, l) > 0.0) & (lk_key_vis > 0.0));
    let a = max(c.a, 0.02);
    let add = (sky + sun) * (AG_MK_FACE_F * ag_mk_glint.w * day * (1.0 - ag_car_fog(world, g.m)) / a);
    return vec4<f32>(c.rgb + select(vec3<f32>(0.0), add, live), c.a);
}
