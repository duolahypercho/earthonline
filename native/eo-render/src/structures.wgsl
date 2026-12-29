// The grade-separated roads' concrete (structures.rs, `ObjectKind::Structure`;
// appended to the city shader by look.rs after the SX_* constants).
//
// A concrete vertex carries its formwork coordinates (metres) and its wear
// (0 clean .. 1 stained) instead of a colour (structures.rs
// `encode_concrete`); its tint and finish are its material's (base colour,
// params.z). The vertex shader decodes the coordinates (`sx_decode`) into
// `ft` (u along the boards, v across them) and the wear into `aux.x`.
//
// What it draws, by face (reference sheet 5.10, Selby St under I-280; 1.5,
// 2.4, 6.A.8):
//  * undersides (soffit, overhang, cap undersides; normal down): form panel
//    joints along and across the boards, each panel's own tone, the boards'
//    grain; efflorescence and damp along the joints where the wear is high
//    (near deck joints);
//  * webs (sloped, facing down and out): the same panels, boards along;
//  * the edge band (the barrier's faces and the fascia flush below its back,
//    v within a metre and a half of the deck top): slip-formed, smooth, a faint
//    drag; grime toward the drip edge;
//  * walls (cap sides and ends, fill and abutment walls, end faces): panels;
//  * tops (barrier tops, cap tops): dirt;
//  * columns (`v` past SX_COLUMN_V: v - SX_COLUMN_V is the height above the
//    base, u the distance round): a smooth steel-formed shaft, lighter than
//    the rest, its form seams and lift joints, the splashed base and the
//    stained top under the cap; the Central Viaduct's banded rough/smooth
//    finish (SX_FINISH_BANDED).
// Stain streaks hang down every face but the undersides, as dark as the wear
// there says, broken by noise; a mottle in the surface's own coordinates
// varies the whole (and gives back the bents' brightness jitter). With the
// CC0 sets the board-formed concrete scan (wood_textured_concrete, 1.8 m)
// gives the fine texture and relief, its boards along the formwork; without
// them (or past SX_SCAN_FAR) a procedural board grain stands in.

// Form panels: 2.4 m along the boards, 1.2 m across, rows staggered by half
// a panel; their joints 12 mm wide. Boards 0.15 m. Column form segments 1.5 m
// round, lifts 3.66 m (12 ft). Banded finish bands 0.9 m. INFERRED (common
// US formwork sizes; the 597.6 m wrap of `u` is a multiple of each repeat
// along it).
const SX_PANEL_L: f32 = 2.4;
const SX_PANEL_W: f32 = 1.2;
const SX_JOINT_W: f32 = 0.012;
const SX_BOARD_W: f32 = 0.15;
const SX_SEAM_PITCH: f32 = 1.5;
const SX_LIFT_M: f32 = 3.66;
const SX_BAND_M: f32 = 0.9;
// the 4K board-formed scan's detail fades out over this distance.
const SX_SCAN_NEAR: f32 = 110.0;
const SX_SCAN_FAR: f32 = 180.0;
// efflorescence's colour (a white salt bloom over grey concrete).
const SX_BLOOM: vec3<f32> = vec3<f32>(0.62, 0.61, 0.58);

// The formwork coordinates of a concrete vertex (structures.rs `encode_concrete`).
fn sx_decode(color: vec4<f32>, w: f32) -> vec2<f32> {
    let b = round(color.rgb * 255.0);
    let hi = round(w * 127.0) + 127.0;
    return vec2<f32>((b.x + b.y * 256.0) * SX_QUANT, (b.z + hi * 256.0) * SX_QUANT - SX_V_BIAS);
}

// Coverage of a line `w` wide at distance `d`, box-filtered over a pixel `fw` wide.
fn sx_line(d: f32, w: f32, fw: f32) -> f32 {
    let f = max(fw, 1e-4);
    return clamp((0.5 * (w + f) - d) / f, 0.0, 1.0) * min(1.0, w / f);
}

// Distance from `x` to the nearest multiple of `pitch`.
fn sx_dist(x: f32, pitch: f32) -> f32 {
    return abs(fract(x / pitch + 0.5) - 0.5) * pitch;
}

fn sx_fbm(p: vec2<f32>) -> f32 {
    return st_noise(p) * 0.5 + st_noise(p * 2.03 + vec2<f32>(5.2, 1.3)) * 0.3 + st_noise(p * 4.11 + vec2<f32>(2.7, 9.1)) * 0.2;
}

struct SxFrame {
    t: vec3<f32>,
    b: vec3<f32>,
};

// The world directions of increasing (a, b) on the surface, from their
// screen derivatives (`da` = (d/dx, d/dy) of a): a cotangent frame.
fn sx_frame(n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, da: vec2<f32>, db: vec2<f32>) -> SxFrame {
    let p2 = cross(dpy, n);
    let p1 = cross(n, dpx);
    let t = p2 * da.x + p1 * da.y;
    let b = p2 * db.x + p1 * db.y;
    let k = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-24));
    return SxFrame(t * k, b * k);
}

// ---- weathering (stage A9, `--grime`; structures.rs SX_WX_*) -----------------
// Every term below runs only behind `wx_level() != 0u` at its call site
// (weathering.wgsl, the frame's grime bits): without `--grime` nothing here
// is reached. Albedo and roughness only.

// How weathered a structure's concrete is drawn: its era (structures.rs
// `ERA_SHIFT`: old 1955-1971 heavy, rebuilt 2005-2008 medium, new 2012-15
// nearly clean), a little more at the hyper level.
fn sx_era_k(object: u32) -> f32 {
    let e = (objects[object].kind >> SX_ERA_SHIFT) & 3u;
    let k = select(select(SX_ERA_OLD, SX_ERA_REBUILT, e == 1u), SX_ERA_NEW, e == 2u);
    return k * select(1.0, SX_WX_HYPER, wx_level() >= 2u);
}

// Run-off streaks hanging from a source line on a vertical face: `x` along
// the face (m), `dn` how far below the source (m), `len` their mean reach,
// `dens` the share of the face's columns streaked; once a column is under a
// few pixels (`fw`) their mean. Returns (cover, the streak's own hash).
fn sx_streaks(x: f32, dn: f32, len: f32, dens: f32, fw: f32, seed: f32) -> vec2<f32> {
    let cw = SX_WX_STREAK_COL_M;
    let col = floor(x / cw);
    let h = st_hash(vec2<f32>(col, seed));
    let cx = 0.5 + (st_hash(vec2<f32>(col, seed + 3.1)) - 0.5) * 0.5;
    let wdt = 0.12 + 0.3 * st_hash(vec2<f32>(col, seed + 5.7));
    let l = len * (0.3 + 1.0 * st_hash(vec2<f32>(col, seed + 7.3)));
    let wob = st_noise(vec2<f32>(x * 2.3 + seed, dn * 0.6)) - 0.5;
    let core = 1.0 - smoothstep(0.3, 1.0, abs(x / cw - col - cx + wob * 0.2) / wdt);
    let fall = (1.0 - smoothstep(0.15 * l, l, dn)) * smoothstep(-0.05, 0.1, dn);
    let body = 0.55 + 0.45 * st_noise(vec2<f32>(x * 6.0 + seed, dn * 1.7));
    let one = select(0.0, 1.0, h < dens) * core * fall * body;
    let mean = dens * 0.3 * (1.0 - smoothstep(0.0, len, dn)) * smoothstep(-0.05, 0.1, dn);
    return vec2<f32>(mix(mean, one, wx_keep(cw * 0.6, fw)), st_hash(vec2<f32>(col, seed + 11.9)));
}

// The freeway concrete aged (reference sheet 5.10: the Selby St viaduct's
// "darker vertical stain streaks on cap beam faces and column tops,
// efflorescence blotches on the soffit", Mariposa St's "grime streaks
// running down from deck joints and drains", heavy at the 1960s ramps, the
// Presidio Parkway's "very light, clean concrete"; sheet 1.5 AASHTO defect
// 1120: white efflorescence, build-up, then rust staining), driven by A2's
// wear (high at joints, drains, column tops and bases, cap faces under
// joints) and the face it is on: soiling in water-stained blotches; run-off
// streaks down the fascia from the barrier top and on down the girder from
// the drip edge, down cap faces and walls, down columns from under the caps
// (some rust-coloured under joints and bearings); efflorescence leaching
// white out of the soffit's joints and down the caps under the deck joints;
// splash-back and soil at column feet and wall feet; grime along the
// barrier's toe; dirt on what faces up.
struct SxFace {
    column: bool,
    under: bool,
    web: bool,
    top: bool,
    band: bool,
    wall: bool,
    along: f32,
    across: f32,
    f_al: f32,
    f_ac: f32,
    joint: f32,
};

fn sx_weather(albedo: ptr<function, vec3<f32>>, rough: ptr<function, f32>, in: VOut, n: vec3<f32>, f: SxFace, k: f32) {
    let wear = clamp(in.aux.x / 255.0, 0.0, 1.0);
    let v = in.ft.y;
    var a = *albedo;
    var r = *rough;
    // soiling, in broad water-stained blotches (a few metres), deeper with the wear.
    let blot = smoothstep(0.25, 0.75, sx_fbm(in.world.xz * 0.19 + vec2<f32>(in.world.y * 0.27, 1.7)));
    // (an underside, sheltered from the rain and already in the rig's shade, a third of it:
    // the soffit "is not black", reference sheet 5.10.)
    let soil = SX_WX_SOIL * k * (0.35 + 0.6 * blot + 0.35 * wear) * select(1.0, 0.33, f.under);
    a = a * (1.0 - min(soil, 0.6));
    a = mix(a, vec3<f32>(dot(a, CC0_LUMA)) * SX_WX_DIRT_TINT, 0.3 * k);
    var streak = vec2<f32>(0.0);
    var stain = vec3<f32>(0.0);
    var bloom = 0.0;
    if (f.band) {
        if (n.y > 0.08) {
            // the barrier's traffic face: road spray, tyre and brake dust along its toe.
            let toe = 1.0 - smoothstep(0.0, 0.3 + 0.15 * st_noise(vec2<f32>(f.along * 0.9, 2.1)), v);
            a = a * (1.0 - SX_WX_TOE * k * toe * (0.7 + 0.3 * st_noise(vec2<f32>(f.along * 4.0, v * 9.0))));
            r = min(r + 0.06 * toe, 1.0);
        } else {
            // the fascia and the barrier's back: run-off from the barrier's top
            // (more and longer where the wear says a drain or a joint is), grime
            // gathering toward the drip edge.
            streak = sx_streaks(f.along, SX_WX_BAND_TOP - v, 1.3 + 1.5 * wear, (0.35 + 0.7 * wear) * k, f.f_al, 3.7);
            let drip = 1.0 - smoothstep(-0.3, 0.35, v);
            a = a * (1.0 - SX_WX_DRIP * k * drip * (0.6 + 0.4 * st_noise(vec2<f32>(f.along * 1.3, 4.4))));
        }
    } else if (f.web) {
        // the girder's face under the drip edge: the run-off that got past it.
        streak = sx_streaks(f.along, -0.3 - v, 1.6 + 2.4 * wear, (0.25 + 0.65 * wear) * k, f.f_al, 9.1) * vec2<f32>(0.85, 1.0);
    } else if (f.wall) {
        // cap sides, walls, abutments: run-off from above, heavier under joints (wear).
        if (v < 0.0) {
            streak = sx_streaks(f.along, -v - 0.2, 2.5 + 3.5 * wear, (0.3 + 0.7 * wear) * k, f.f_al, 5.3);
        } else {
            // (a face whose `v` climbs from the road: a headwall, a cut's wall. Its
            // run-off comes from far above: long streaks broken into runs down it.)
            let runs = smoothstep(0.35, 0.6, st_noise(vec2<f32>(f.along * 0.8 + 2.0, in.world.y * 0.16)));
            streak = sx_streaks(f.along, 0.6 + 2.0 * fract(in.world.y * 0.071 + st_hash(vec2<f32>(floor(f.along / SX_WX_STREAK_COL_M), 4.0))), 3.0, (0.35 + 0.6 * wear) * k, f.f_al, 5.9) * vec2<f32>(runs, 1.0);
        }
        // splash and soil at a wall's foot (the wear the walls carry there).
        let sp = smoothstep(0.42, 0.62, wear) * (0.6 + 0.4 * st_noise(vec2<f32>(f.along * 1.4, in.world.y * 3.0)));
        a = a * mix(vec3<f32>(1.0), WX_SPLASH_TINT * (1.0 - WX_SPLASH_DARK), sp * k);
    } else if (f.column) {
        // from under the cap down the shaft: each streak reaches as far down as
        // the wear (rising toward the top) is past its own threshold.
        let cw = SX_WX_STREAK_COL_M * 0.6;
        let col = floor(f.across / cw);
        let t = 0.3 + 0.38 * st_hash(vec2<f32>(col, 2.9));
        let fx = f.across / cw - col - 0.5 - (st_hash(vec2<f32>(col, 4.3)) - 0.5) * 0.4;
        let wdt = 0.12 + 0.25 * st_hash(vec2<f32>(col, 6.1));
        let core = 1.0 - smoothstep(0.3, 1.0, abs(fx) / wdt);
        let one = core * smoothstep(t, t + 0.12, wear) * (0.55 + 0.45 * st_noise(vec2<f32>(f.across * 5.0, f.along * 1.3)));
        let dens = 0.55 + 0.4 * k;
        let on = select(0.0, 1.0, st_hash(vec2<f32>(col, 8.8)) < dens);
        streak = vec2<f32>(mix(dens * 0.35 * smoothstep(0.3, 0.7, wear), on * one, wx_keep(cw * 0.6, f.f_ac)) * k, st_hash(vec2<f32>(col, 1.3)));
        // splash-back over the ground (the column's base is buried 0.5 m): 0.3-1 m, soil-tinted, ragged.
        let h = f.along - 0.5;
        let reach = mix(WX_SPLASH_LO, WX_SPLASH_HI, k) * (0.75 + 0.5 * st_noise(vec2<f32>(f.across * 1.9, 5.5)));
        let sp = (1.0 - smoothstep(0.0, reach, h)) * smoothstep(-0.6, 0.0, h) * (0.65 + 0.35 * st_noise(vec2<f32>(f.across * 6.0, h * 8.0)));
        a = a * mix(vec3<f32>(1.0), WX_SPLASH_TINT * (1.0 - WX_SPLASH_DARK), sp * (0.5 + 0.5 * k));
        r = min(r + 0.06 * sp, 1.0);
    } else if (f.under) {
        // the soffit: salts leach white out of the form joints and round the
        // deck joints (the wear), damp darker patches between.
        let leach = f.joint * smoothstep(0.3, 0.6, wear) * (0.4 + 0.6 * st_noise(vec2<f32>(f.along * 1.7, f.across * 1.7)));
        let damp = smoothstep(0.5, 0.75, sx_fbm(vec2<f32>(f.along, f.across) * 0.35 + vec2<f32>(4.1, 0.3))) * smoothstep(0.35, 0.65, wear);
        bloom = max(bloom, (leach * 0.9 + damp * 0.5) * k);
        a = a * (1.0 - 0.1 * k * smoothstep(0.4, 0.7, sx_fbm(vec2<f32>(f.along, f.across) * 0.21 + 2.0)));
    } else if (f.top) {
        // dirt and windblown grit on what faces up, greener on old copings.
        let d = 0.6 + 0.4 * st_noise(in.world.xz * 1.3);
        a = a * (1.0 - SX_WX_TOP * k * d);
        a = mix(a, a * SX_WX_MOSS, 0.35 * k * smoothstep(0.55, 0.8, st_noise(in.world.xz * 0.7 + 9.0)));
    }
    // the streaks: grime, rust where a joint or a bearing bleeds (the wear high
    // there and the structure old), white efflorescence runs below joints.
    if (streak.x > 0.0) {
        let rusty = streak.y < SX_WX_RUST * k * smoothstep(0.55, 0.8, wear);
        let white = !rusty && streak.y > 1.0 - SX_WX_LEACH * k * smoothstep(0.6, 0.85, wear);
        let c = clamp(streak.x, 0.0, 1.0) * SX_WX_STREAK * (0.6 + 0.4 * min(k, 1.2));
        if (white) {
            bloom = max(bloom, c * 1.2);
        } else {
            a = a * mix(vec3<f32>(1.0), select(SX_WX_STREAK_TINT, WX_RUST_TINT, rusty), c);
            r = min(r + 0.05 * c, 1.0);
        }
    }
    a = mix(a, SX_BLOOM, clamp(bloom, 0.0, 0.75) * 0.65);
    r = mix(r, 0.97, clamp(bloom, 0.0, 1.0) * 0.5);
    *albedo = a;
    *rough = r;
}

// A tunnel bore's lining aged (`--grime` with `--tunnels`): soot in the
// grout, over the vault and round the luminaire (the exhaust rises and the
// lamps' warmth draws it), road spray dirtying the bottom metre of the walls,
// seepage streaks down from the vault, an uneven glaze (some tiles crazed and
// dull, a few stained or replaced). `v` the height over the roadway on the
// walls; `grout` the grout's cover; `cell` the tile's.
fn sx_tile_weather(albedo: ptr<function, vec3<f32>>, rough: ptr<function, f32>, in: VOut, n: vec3<f32>, grout: f32, cell: vec2<f32>, f_u: f32, k: f32) {
    let u = in.ft.x;
    let v = in.ft.y;
    var a = *albedo;
    var r = *rough;
    let wall = abs(n.y) < 0.6;
    let h3 = st_hash(cell + vec2<f32>(17.3, 2.2));
    let h4 = st_hash(cell * vec2<f32>(0.7, 1.9) + vec2<f32>(5.5, 13.1));
    // the glaze: crazed and dulled on some tiles, a few stained, a few replaced
    // (each tile its own only while tiles are a few pixels across).
    let res = clamp(2.0 - 6.0 * f_u / SX_TILE_M, 0.0, 1.0);
    r = r * (1.0 + (0.2 * h4 - 0.05) * res) + select(0.0, 0.08 * res, h4 > 1.0 - SX_WX_TILE_DULL * k);
    if (h3 < SX_WX_TILE_STAIN * k) {
        a = mix(a, a * SX_WX_TILE_STAIN_TINT, res);
    } else if (h3 > 1.0 - SX_WX_TILE_NEW) {
        a = mix(a, vec3<f32>(dot(a, CC0_LUMA)) * 1.04, 0.4 * res);
    }
    // soot: the grout first, then the vault and round the luminaire, streaky along the bore.
    let up = smoothstep(0.2, 0.95, -n.y);
    let along = 0.55 + 0.45 * st_noise(vec2<f32>(u * 0.07, v * 2.5 + 1.0));
    let soot = k * (SX_WX_SOOT * up * along + SX_WX_SOOT * 0.6 * smoothstep(0.96, 0.995, -n.y));
    a = a * (1.0 - min(soot, 0.7));
    a = mix(a, a * (1.0 - SX_WX_GROUT_SOOT * k * (0.6 + 0.4 * up)), grout);
    if (wall) {
        // road spray: the bottom metre, densest low, a ragged top and fine spatter.
        let top = 1.0 + 0.35 * st_noise(vec2<f32>(u * 0.45, 3.3));
        let spray = (1.0 - smoothstep(0.15, top, v)) * (0.6 + 0.4 * st_noise(vec2<f32>(u * 3.1, v * 5.0)));
        a = mix(a, a * SX_WX_SPRAY_TINT, clamp(spray * k, 0.0, 0.85));
        r = mix(r, 0.75, spray * k * 0.7);
        // seepage from the vault's joints down the walls (rust or salt).
        let s = sx_streaks(u, SX_WX_SPRING_M - v, 2.2, 0.12 * k, f_u, 21.7);
        let rusty = s.y < 0.5;
        a = mix(a, select(a * 1.2 + vec3<f32>(0.04), a * WX_RUST_TINT, rusty), clamp(s.x * 0.6, 0.0, 0.6));
    }
    *albedo = clamp(a, vec3<f32>(0.02), vec3<f32>(0.85));
    *rough = clamp(r, 0.08, 1.0);
}

// A tunnel bore's lining (stage A8, `--tunnels`; the material's finish
// SX_FINISH_TILE): glossy small cream-yellow glazed tiles over the whole wall
// and vault, slightly irregular (reference sheet 5.10, Broadway Tunnel
// interior; 1.7 "tiled walls and ceiling"). `u` runs along the bore (its
// station), `v` up the walls (height over the roadway) and across the vault's
// flatter part (its lateral offset), so the courses run along the bore. A
// stack-bonded grid of SX_TILE_M tiles (US 4-1/4 in wall tile, fitted to a
// whole number of tiles in SX's u period) in recessed grout lines, each tile's
// own glaze tone and a slight tilt (the glaze's waviness, so the luminaire's
// streak breaks up from tile to tile), a cushion edge into the grout, soot and
// road grime toward the walkway (the vertex wear) and over the luminaire.
// the luminaire's image in the lining's glaze (sx_tile; unit luminance x Fresnel x cover).
var<private> sx_glint: vec3<f32>;

fn sx_tile(in: VOut, m: Material, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, du: vec2<f32>, dv: vec2<f32>) -> Surface {
    var s: Surface;
    let u = in.ft.x;
    let v = in.ft.y;
    let wear = clamp(in.aux.x / 255.0, 0.0, 1.0);
    let f_u = abs(du.x) + abs(du.y);
    let f_v = abs(dv.x) + abs(dv.y);
    // the grout: lines SX_GROUT_M wide between the tiles, box-filtered over the pixel.
    let gu = sx_line(sx_dist(u, SX_TILE_M), SX_GROUT_M, f_u);
    let gv = sx_line(sx_dist(v, SX_TILE_M), SX_GROUT_M, f_v);
    var grout = max(gu, gv);
// sf:PROCEDURAL_AA+
    grout = aa_filtered_grid(vec2<f32>(u, v) / SX_TILE_M, vec2<f32>(SX_GROUT_M / SX_TILE_M), vec2<f32>(f_u, f_v) / SX_TILE_M);
// sf:end
    // a tile's own glaze tone and tilt (resolved only while its tiles are a few pixels across).
    let cell = vec2<f32>(floor(u / SX_TILE_M), floor(v / SX_TILE_M));
    let resolved = clamp(2.0 - 6.0 * max(f_u, f_v) / SX_TILE_M, 0.0, 1.0);
    let h1 = st_hash(cell + vec2<f32>(3.7, 1.9));
    let h2 = st_hash(cell * vec2<f32>(1.3, 2.1) + vec2<f32>(7.1, 4.4));
    var tone = 1.0 + (h1 - 0.5) * 0.07 * resolved;
    // slow variation over the lining (replacements, the glaze's batches) and grime with the wear.
    let mott = sx_fbm(vec2<f32>(u * 0.21, v * 0.9)) - 0.5;
    tone = tone * (1.0 + 0.06 * mott) * (1.0 - 0.32 * wear * (0.7 + 0.6 * st_noise(vec2<f32>(u * 0.37, v * 1.7))));
    // soot over the lamps: the vault's flat crown (facing down) darkens either side of the luminaire.
    let over = smoothstep(0.8, 0.97, -n.y);
    tone = tone * (1.0 - 0.12 * over);
    var albedo = m.base.rgb * tone;
    albedo = mix(albedo, SX_GROUT_RGB * (1.0 - 0.4 * wear), grout);
    // the glaze: glossy; the grout matte.
    var rough = mix(m.params.x * (0.85 + 0.3 * h2), 0.9, grout);
    rough = mix(rough, min(rough + 0.2, 1.0), wear * 0.6);
    if (wx_level() != 0u) {
        sx_tile_weather(&albedo, &rough, in, n, grout, cell, f_u, sx_era_k(in.object)); // stage A9, `--grime`
    }
    // each tile tilted a little, its cushion edge rolling into the grout.
    let ru = fract(u / SX_TILE_M) - 0.5;
    let rv = fract(v / SX_TILE_M) - 0.5;
    let edge = SX_TILE_EDGE_M / SX_TILE_M;
    let cu = sign(ru) * smoothstep(0.5 - edge, 0.5, abs(ru)) * clamp(1.0 - 2.0 * f_u / SX_TILE_M, 0.0, 1.0);
    let cv = sign(rv) * smoothstep(0.5 - edge, 0.5, abs(rv)) * clamp(1.0 - 2.0 * f_v / SX_TILE_M, 0.0, 1.0);
    var tn = vec2<f32>((h1 - 0.5) * 0.006 * resolved + cu * 0.12, (h2 - 0.5) * 0.006 * resolved + cv * 0.12);
// sf:STRUCTURE_WEATHER+
    if (SF_STRUCTURE_WEATHER) {
        // (`--structure-weather`) enhanced glazed ceramic tunnel tile: stronger pillowed cushion
        // bevel into soiled grout, height-stratified crown soot & lower-wall road spray even when
        // `--grime` is off, crazed/replaced tile gloss variance, and vault ring seepage streaks.
        let sw_k = select(1.0, 0.45, wx_level() != 0u) * sx_era_k(in.object);
        let h_sw = st_hash(cell * vec2<f32>(1.9, 0.7) + vec2<f32>(19.3, 6.1));
        // Crazed/matte tiles vs bright glazed intact tiles & occasional mismatched replacement
        let intact_r = mix(0.11, 0.21, h2);
        let crazed = select(0.0, 1.0, h_sw > 0.86);
        rough = mix(mix(intact_r, 0.38, crazed * resolved), 0.92, grout);
        if (h_sw < 0.05 && resolved > 0.05) {
            albedo = mix(albedo, albedo * vec3<f32>(1.06, 1.05, 1.02), 0.45 * resolved);
        }
        // Crown exhaust soot & darkened grout lines
        let crown = smoothstep(0.22, 0.94, -n.y);
        let soot_band = (0.55 + 0.45 * st_noise(vec2<f32>(u * 0.08, v * 2.1 + 1.7))) * crown;
        albedo = albedo * (1.0 - min(0.36 * sw_k * soot_band, 0.55));
        albedo = mix(albedo, albedo * (1.0 - 0.45 * sw_k * (0.5 + 0.5 * crown)), grout);
        // Lower-wall mineral road-spray band & vault-ring construction-joint seepage
        if (abs(n.y) < 0.6) {
            let spray_top = 1.05 + 0.30 * st_noise(vec2<f32>(u * 0.5, 4.1));
            let spray = (1.0 - smoothstep(0.12, spray_top, v)) * (0.55 + 0.45 * st_noise(vec2<f32>(u * 3.3, v * 5.2)));
            albedo = mix(albedo, albedo * SX_WX_SPRAY_TINT, clamp(spray * 0.62 * sw_k, 0.0, 0.65));
            rough = mix(rough, 0.68, spray * 0.55 * sw_k);
            // Periodic concrete vault ring construction joint seepage (every 12 m)
            let ring_d = sx_dist(u, 12.0);
            let ring_s = (1.0 - smoothstep(0.08, 0.65, ring_d)) * smoothstep(0.35, 0.78, st_noise(vec2<f32>(u * 1.4, v * 0.4 + 2.7)));
            let seep = ring_s * (0.35 + 0.65 * smoothstep(1.2, 4.2, v)) * sw_k;
            let rusty = st_hash(vec2<f32>(floor(u / 12.0 + 0.5), 9.7)) < 0.55;
            albedo = mix(albedo, select(SX_BLOOM, albedo * WX_RUST_TINT, rusty), clamp(seep * 0.42, 0.0, 0.48));
            rough = mix(rough, 0.55, seep * 0.4);
        }
        // Crisper pillow-bevel normal roll & per-tile glaze waviness so crown luminaires shimmer tile-by-tile
        tn = vec2<f32>((h1 - 0.5) * 0.011 * resolved + cu * 0.19, (h2 - 0.5) * 0.011 * resolved + cv * 0.19);
    }
// sf:end
    s.albedo = clamp(albedo, vec3<f32>(0.02), vec3<f32>(0.85));
    s.rough = clamp(rough, 0.08, 1.0);
    s.metal = 0.0;
    s.ao = 1.0 - 0.5 * grout;
    s.alpha = 1.0;
    s.env = -1;
    s.n = n;
    let tl = dot(tn, tn);
    if (tl > 1e-6) {
        let fr = sx_frame(n, dpx, dpy, du, dv);
        let tz = sqrt(max(0.0, 1.0 - min(tl, 0.9)));
        s.n = normalize(n * tz + fr.t * tn.x + fr.b * tn.y);
    }
    // the luminaire's image in the glaze: on a wall (`v` its height over the
    // roadway) where the reflected ray climbs to the crown's line,
    // SX_BORE_REACH_M across the bore, at the luminaire's face (sheet 5.10:
    // "its specular streak repeats down the glossy walls"); broken from tile to
    // tile by their tilt, none in the grout. sx_bore_light lights it.
    sx_glint = vec3<f32>(0.0);
    // Side-lit tile (params.w = 1) reflects the local lights without a crown strip.
    if (abs(n.y) < 0.6 && m.params.w == 0.0) {
        let vw = normalize(frame.cam_pos.xyz - in.world);
        let r = reflect(-vw, s.n);
        let rh = dot(r, normalize(vec3<f32>(n.x, 0.0, n.z)));
        if (rh > 0.02 && r.y > 0.0) {
            let t = SX_BORE_REACH_M / rh;
            let path = t + length(frame.cam_pos.xyz - in.world);
            let miss = (v + r.y * t - SX_LAMP_FACE_M) / path;
            // the diffuser's angular half size, widened by the glaze's lobe (GGX alpha):
            // a sharp line where the glaze is the smoother, spread and dimmer where not.
            let a = max(s.rough * s.rough, 1e-3);
            let size = SX_LAMP_HALF_M / path;
            var cover = min(1.0, size / a) * (1.0 - smoothstep(size, size + 2.0 * a, abs(miss)));
// sf:STRUCTURE_WEATHER+
            if (SF_STRUCTURE_WEATHER) {
                // Secondary softer ceramic glaze halo + subtle fixture-bay modulation down the wall
                let halo = min(1.0, size / (a * 3.5 + 0.015)) * (1.0 - smoothstep(size, size + 6.0 * a + 0.03, abs(miss))) * 0.28;
                let bay = 0.86 + 0.14 * smoothstep(0.08, 0.32, sx_dist(u, 2.4));
                cover = (cover + halo) * bay;
            }
// sf:end
            let fr = 0.04 + 0.96 * pow(1.0 - clamp(dot(s.n, vw), 0.0, 1.0), 5.0);
            sx_glint = SX_LAMP_RGB * (fr * cover * (1.0 - grout));
        }
    }
    return s;
}

// `du`, `dv`: the screen derivatives of in.ft.x and in.ft.y (taken in `shade`).
fn sx_concrete(in: VOut, m: Material, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, du: vec2<f32>, dv: vec2<f32>) -> Surface {
    var s: Surface;
    let u = in.ft.x;
    let v = in.ft.y;
    let wear = clamp(in.aux.x / 255.0, 0.0, 1.0);
    let finish = u32(m.params.z + 0.5);
    if (finish == SX_FINISH_TILE) {
        return sx_tile(in, m, n, dpx, dpy, du, dv); // a tunnel bore's lining
    }
    let stain = select(1.0, 0.4, finish == SX_FINISH_CLEAN);
    let dist = length(in.rel);
    let column = v > SX_COLUMN_V - 50.0;
    let under = !column && n.y < -0.6;
    let web = !column && n.y >= -0.6 && n.y < -0.15;
    let top = !column && n.y >= 0.6;
    let side = !column && !under && !web && !top;
    let band = side && v > -0.35 && v < 1.4;
    let wall = side && !band;
    // the surface's coordinates: `along` the boards and `across` them, and their pixel footprints.
    var along = u;
    var across = v;
    var d_al = du;
    var d_ac = dv;
    if (column) {
        along = v - SX_COLUMN_V;
        across = u;
        d_al = dv;
        d_ac = du;
    }
    let f_al = abs(d_al.x) + abs(d_al.y);
    let f_ac = abs(d_ac.x) + abs(d_ac.y);
    var tone = 1.0;
    var rough = m.params.x;
    var ao = 1.0;
    var tn = vec2<f32>(0.0);

    // Mottle (the pour's own variation), and a slow one across a few bents.
    let mott = sx_fbm(vec2<f32>(along, across) * 0.37) - 0.5;
    let slow = st_noise(in.world.xz * 0.021 + vec2<f32>(in.world.y * 0.013, 3.7)) - 0.5;
    tone = tone * (1.0 + 0.13 * mott + 0.08 * slow);
    // General grime with the wear (an underside is sheltered from the rain: half of it).
    tone = tone * (1.0 - select(0.24, 0.12, under) * wear * stain);

    // Form panels on the undersides, webs and walls.
    var joint = 0.0; // (its cover is kept for the weathering, stage A9)
    if (under || web || wall) {
        let row = floor(across / SX_PANEL_W);
        let stagger = select(0.0, 0.5 * SX_PANEL_L, (i32(row) & 1) == 1);
        let pa = along + stagger;
        joint = max(sx_line(sx_dist(across, SX_PANEL_W), SX_JOINT_W, f_ac), sx_line(sx_dist(pa, SX_PANEL_L), SX_JOINT_W, f_al));
// sf:PROCEDURAL_AA+
        joint = aa_filtered_grid(vec2<f32>(across / SX_PANEL_W, pa / SX_PANEL_L), vec2<f32>(SX_JOINT_W / SX_PANEL_W, SX_JOINT_W / SX_PANEL_L), vec2<f32>(f_ac / SX_PANEL_W, f_al / SX_PANEL_L));
// sf:end
        let cell = vec2<f32>(floor(pa / SX_PANEL_L), row);
        let resolved = clamp(2.0 - 4.0 * max(f_al / SX_PANEL_L, f_ac / SX_PANEL_W), 0.0, 1.0);
        tone = tone * (1.0 + (st_hash(cell * vec2<f32>(1.7, 3.1) + vec2<f32>(11.3, 4.9)) - 0.5) * 0.09 * resolved);
        tone = tone * (1.0 - joint * (0.16 + 0.3 * wear * stain));
    }
    // Columns: lighter smooth shafts (steel forms), their seams and lift joints.
    if (column) {
        let h = along;
        tone = tone * 1.07;
        rough = rough * 0.9;
        var seam = sx_line(sx_dist(across, SX_SEAM_PITCH), 0.008, f_ac);
        var lift = sx_line(sx_dist(h - 0.5, SX_LIFT_M), 0.015, f_al);
// sf:PROCEDURAL_AA+
        seam = aa_filtered_line(across / SX_SEAM_PITCH, 0.008 / SX_SEAM_PITCH, f_ac / SX_SEAM_PITCH);
        lift = aa_filtered_line((h - 0.5) / SX_LIFT_M, 0.015 / SX_LIFT_M, f_al / SX_LIFT_M);
// sf:end
        let pour = st_hash(vec2<f32>(floor((h - 0.5) / SX_LIFT_M), 7.0) + in.world.xz * 0.01) - 0.5;
        tone = tone * (1.0 - 0.07 * seam - 0.12 * lift) * (1.0 + 0.05 * pour * clamp(2.0 - 2.0 * f_al, 0.0, 1.0));
        if (finish == SX_FINISH_BANDED) {
            // the Central Viaduct's bands: rough (fractured-fin) bands between smooth ones.
            let b = fract((h - 0.5) / SX_BAND_M);
            let cover = clamp(f_al / (0.25 * SX_BAND_M), 0.0, 1.0);
            var rough_band = mix(smoothstep(0.46, 0.5, b) * (1.0 - smoothstep(0.96, 1.0, b)), 0.5, cover);
            var flute = mix(0.5 + 0.5 * sin(across * 6.2831853 / 0.05), 0.5, clamp(f_ac / 0.03, 0.0, 1.0));
            var flute_n = cos(across * 6.2831853 / 0.05) * 0.35 * rough_band * (1.0 - clamp(f_ac / 0.03, 0.0, 1.0));
// sf:PROCEDURAL_AA+
            rough_band = aa_filtered_stripe((h - 0.5) / SX_BAND_M - 0.48, 0.5, f_al / SX_BAND_M);
            let fl_phase = across * (6.2831853 / 0.05);
            let fl_fw = f_ac * (6.2831853 / 0.05);
            flute = 0.5 + 0.5 * aa_filtered_sin(fl_phase, fl_fw);
            flute_n = aa_filtered_sin(fl_phase + 1.5707963, fl_fw) * 0.35 * rough_band;
// sf:end
            tone = tone * (1.0 - rough_band * (0.07 + 0.06 * flute));
            rough = mix(rough, 0.96, rough_band);
            tn = tn + vec2<f32>(flute_n, 0.0);
        }
        // the splash zone just above the ground (the base is 0.5 m under it).
        let splash = (1.0 - smoothstep(0.5, 1.4, h)) * (0.6 + 0.4 * st_noise(vec2<f32>(across * 3.1, h * 5.0)));
        tone = tone * (1.0 - 0.22 * splash * stain);
    }
    // The edge band: slip-formed and smooth, a faint drag; darker toward the
    // drip edge below; the barrier's construction joint on the deck (v 0).
    if (band) {
        let drag = st_noise(vec2<f32>(along * 0.4, across * 23.0)) - 0.5;
        tone = tone * (1.0 + 0.035 * drag * clamp(1.0 - f_ac / 0.05, 0.0, 1.0));
        tone = tone * (1.0 - 0.14 * stain * (1.0 - smoothstep(-0.3, 0.6, v)));
        tone = tone * (1.0 - 0.18 * sx_line(abs(v + 0.01), 0.012, f_ac));
    }
    if (top) {
        tone = tone * (1.0 - 0.12 * stain); // dirt on what faces up
    }
    // Streaks down every face but the undersides: long, broken, as dark as the wear.
    if (!under) {
        let hz = select(u, across, column);
        let fh = select(f_al, f_ac, column);
        let y = in.world.y;
        // sparse where the face is clean, crowding in where the wear is high
        // (a drain's streak, a joint's run-off), never a regular stripe.
        let n1 = st_noise(vec2<f32>(hz * 0.9, y * 0.09));
        let n2 = st_noise(vec2<f32>(hz * 4.3 + 3.1, y * 0.3));
        var streak = smoothstep(0.6, 0.92, n1 * 0.6 + n2 * 0.4 + 0.45 * (wear - 0.45));
        streak = mix(streak, 0.12, clamp(fh / 0.3, 0.0, 1.0));
        // faint where the face is clean (a column's shaft), dark under joints, drains and caps.
        tone = tone * (1.0 - streak * (0.04 + 0.6 * max(wear - 0.15, 0.0)) * stain);
        rough = mix(rough, min(rough + 0.04, 1.0), streak);
    }
    var albedo = m.base.rgb * tone;
    // Undersides: efflorescence blooms and damp along the joints, where the wear is high.
    if (under) {
        let bloom = smoothstep(0.56, 0.84, sx_fbm(vec2<f32>(along, across) * 0.42 + vec2<f32>(7.0, 2.0))) * smoothstep(0.3, 0.75, wear) * stain;
        albedo = mix(albedo, SX_BLOOM, bloom * 0.42);
    }

    // The board-formed / 4K Geary weathered concrete scan (with the CC0 sets), else procedural board grain.
    let fade = 1.0 - smoothstep(SX_SCAN_NEAR, SX_SCAN_FAR, dist);
    // how much of the boards shows: most on the formed faces, little on the
    // slip-formed band and the steel-formed columns.
    var contrast = select(select(0.45, 0.5, under || web), 0.25, band || top);
    if (column) {
        contrast = 0.12;
    }
    contrast = contrast * select(1.0, 0.6, finish == SX_FINISH_CLEAN);
    if (fade > 0.0 && cc0_on(CC0_RUN_WALLS)) {
        if (CC0_L_GEARY_CONCRETE != 0xFFFFFFFFu) {
            // True 4K poured architectural board-formed concrete (`geary-concrete`) with dual-scale
            // world UV breakup so 100 m Geary retaining walls show calm formwork seams & fine mineral
            // grain with zero tile repeat and zero wet-night pebble/gravel static.
            let la = i32(CC0_L_GEARY_CONCRETE);
            let inv1 = vec2<f32>(1.0 / 3.6, 1.0 / 3.6);
            let q1 = vec2<f32>(along, -across) * inv1;
            let gx1 = vec2<f32>(d_al.x, -d_ac.x) * inv1;
            let gy1 = vec2<f32>(d_al.y, -d_ac.y) * inv1;
            let t1 = cc0_tap(q1, gx1, gy1, la);
            // Rotated macro anti-tiling tap (11.7 m pitch) breaks up large-span tonal repeats.
            let inv2 = vec2<f32>(1.0 / 11.7, 1.0 / 11.7);
            let u2 = along * 0.94 - across * 0.34;
            let v2 = along * 0.34 + across * 0.94;
            let q2 = vec2<f32>(u2, -v2) * inv2 + vec2<f32>(0.37, 0.61);
            let gx2 = vec2<f32>(d_al.x * 0.94 - d_ac.x * 0.34, -(d_al.x * 0.34 + d_ac.x * 0.94)) * inv2;
            let gy2 = vec2<f32>(d_al.y * 0.94 - d_ac.y * 0.34, -(d_al.y * 0.34 + d_ac.y * 0.94)) * inv2;
            let t2 = cc0_tap(q2, gx2, gy2, la);
            let w2 = 0.28 + 0.16 * st_noise(in.world.xz * 0.085 + vec2<f32>(in.world.y * 0.065, 4.1));
            let alb_mix = mix(t1.alb.rgb, t2.alb.rgb, w2);
            let mean = cc0_lmean(la).rgb;
            let rel_rgb = alb_mix / max(mean, vec3<f32>(1e-3));
            let rel_l = dot(alb_mix, CC0_LUMA) / max(dot(mean, CC0_LUMA), 1e-3);
            let detail = clamp(mix(vec3<f32>(rel_l), rel_rgb, 0.35), vec3<f32>(0.76), vec3<f32>(1.18));
            let k = clamp(contrast * 0.95, 0.16, 0.58) * fade;
            albedo = albedo * mix(vec3<f32>(1.0), detail, k);
            let r_scan = mix(t1.rough, t2.rough, w2 * 0.6);
            rough = mix(rough, clamp(r_scan, 0.72, 0.96), k * 0.80);
            ao = mix(1.0, clamp(mix(t1.ao, t2.ao, w2 * 0.35), 0.64, 1.0), k * 0.85);
            // `sx_frame` maps `tn.x` along `across` (+V_up of texture) and `tn.y` along `along` (+U of texture).
            // Restrained, footprint-attenuated normal relief keeps poured concrete calm at grazing angles.
            let n_aa = 1.0 - smoothstep(0.015, 0.085, max(f_al, f_ac));
            let n_wet_calm = select(1.0, mix(1.0, 0.52, smoothstep(0.05, 0.45, skyu.wet.x)), sky_on(skyu.flags.x, SKY_WET));
            tn = tn + (vec2<f32>(t1.n.y, t1.n.x) * (0.48 * k) + vec2<f32>(t2.n.y, t2.n.x) * (0.12 * k)) * (0.35 + 0.65 * n_aa) * n_wet_calm;
        } else {
            let la = CC0_L_WOOD_TEXTURED_CONCRETE;
            let inv = cc0_linv(la);
            // scan x across the boards, y along them (its boards run up the image).
            let q = vec2<f32>(across, along) * inv;
            let gx = vec2<f32>(d_ac.x, d_al.x) * inv;
            let gy = vec2<f32>(d_ac.y, d_al.y) * inv;
            let t = cc0_tap(q, gx, gy, la);
            let mean = cc0_lmean(la).rgb;
            // its luminance only (the scan is browner than SF's grey concrete), its bright flecks held in.
            let rl = dot(t.alb.rgb, CC0_LUMA) / max(dot(mean, CC0_LUMA), 1e-3);
            let detail = vec3<f32>(clamp(rl, 0.7, 1.2));
            let k = contrast * fade;
            albedo = albedo * mix(vec3<f32>(1.0), detail, k);
            rough = rough * mix(1.0, clamp(t.rough / max(cc0_lmisc(la).x, 0.05), 0.75, 1.25), k);
            ao = mix(1.0, clamp(t.ao / max(cc0_lmisc(la).y, 0.05), 0.5, 1.0), k);
// sf:MICRO_SHADOW+
            lk_mat_ao_set(ao); // (`--micro-shadow`) the formwork scan's occlusion over the key light
// sf:end
            tn = tn + vec2<f32>(t.n.x, -t.n.y) * (0.8 * k);
        }
    } else if (fade > 0.0) {
        // boards: their seams, each board's tone, a grain along it.
        let bi = floor(across / SX_BOARD_W);
        let seam = sx_line(sx_dist(across, SX_BOARD_W), 0.004, f_ac);
        let grain = st_noise(vec2<f32>(along * 1.3, across * 40.0)) - 0.5;
        let k = contrast * fade * clamp(1.5 - 6.0 * f_ac / SX_BOARD_W, 0.0, 1.0);
        albedo = albedo * (1.0 + k * ((st_hash(vec2<f32>(bi, 3.3)) - 0.5) * 0.07 + grain * 0.05 - seam * 0.1));
    }
    if (wx_level() != 0u) {
        // stage A9 (`--grime`): aged as its era says.
        sx_weather(&albedo, &rough, in, n, SxFace(column, under, web, top, band, wall, along, across, f_al, f_ac, joint), sx_era_k(in.object));
    }
// sf:STRUCTURE_WEATHER+
    if (SF_STRUCTURE_WEATHER) {
        // (`--structure-weather`) weathered concrete pour lifts, form tie cones,
        // damp fascia/scupper streaks, soffit joint seepage, and traffic-face barrier scuffs.
        let era_k = sx_era_k(in.object);
        let sw_k = select(1.0, 0.55, wx_level() != 0u) * era_k;
        let wet_k = select(0.0, smoothstep(0.02, 0.35, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));

        // 1. Weathered concrete pour lifts & snap-tie cone holes on walls, webs, columns.
        if (wall || web || column) {
            let lift_coord = select(across, along - 0.5, column);
            let lift_fw = select(f_ac, f_al, column);
            let lift_p = select(SX_SW_LIFT_M, SX_LIFT_M, column);
            let li = floor(lift_coord / lift_p);
            let hl = st_hash(vec2<f32>(li, floor(in.world.x * 0.05) + 3.7));
            let lift_seam = sx_line(sx_dist(lift_coord, lift_p), 0.018, lift_fw);
            let lift_res = clamp(2.0 - 4.0 * lift_fw / lift_p, 0.0, 1.0);
            // Subtle batch tone & cement hue per pour lift
            let batch_t = 1.0 + (hl - 0.5) * 0.09 * lift_res;
            let batch_h = mix(vec3<f32>(0.985, 0.995, 1.015), vec3<f32>(1.018, 1.0, 0.975), fract(hl * 5.7));
            albedo = albedo * batch_t * batch_h * (1.0 - 0.24 * lift_seam);
            ao = ao * (1.0 - 0.28 * lift_seam);
            // Recessed horizontal rustication lip normal lean
            let ld_s = fract(lift_coord / lift_p + 0.5) - 0.5;
            if (abs(ld_s) * lift_p < 0.035 && lift_res > 0.1) {
                let sgn = sign(ld_s);
                tn = tn + select(vec2<f32>(0.0, sgn * 0.24 * lift_seam), vec2<f32>(sgn * 0.24 * lift_seam, 0.0), column);
            }
            // Snap-tie / taper-tie cone holes on panel-formed walls & webs
            if (!column && dist < 55.0) {
                let tx = (fract(along / SX_SW_TIE_X) - 0.5) * SX_SW_TIE_X;
                let ty = (fract(across / SX_SW_TIE_Y) - 0.5) * SX_SW_TIE_Y;
                let tr = length(vec2<f32>(tx, ty));
                let tie_fw = max(f_al, f_ac);
                let hole = (1.0 - smoothstep(0.014, 0.022 + tie_fw, tr)) * clamp(1.5 - 3.0 * tie_fw / 0.04, 0.0, 1.0);
                albedo = albedo * (1.0 - 0.42 * hole);
                ao = ao * (1.0 - 0.45 * hole);
                // Faint vertical rust weep tail hanging under older tie holes
                let weep = (1.0 - smoothstep(0.0, 0.028 + f_al, abs(tx))) * smoothstep(0.0, -0.02, ty) * (1.0 - smoothstep(0.05, 0.26, -ty)) * sw_k * 0.55;
                albedo = mix(albedo, albedo * WX_RUST_TINT, clamp(weep, 0.0, 0.45));
            }
        }

        // 2. Damp fascia streaks & scupper-outlet drip curtains (works even without `--grime`).
        if ((band && n.y <= 0.08) || web) {
            let scup_d = sx_dist(along, SX_SW_SCUPPER_PITCH);
            let near_scup = 1.0 - smoothstep(0.18, 1.25, scup_d);
            let near_exp = 1.0 - smoothstep(0.25, 1.80, sx_dist(along, SX_SW_EXP_PITCH));
            let drop = select(-0.25 - v, SX_WX_BAND_TOP - v, band);
            let dens = clamp((0.30 + 0.55 * wear + 0.60 * near_scup + 0.50 * near_exp) * sw_k, 0.0, 1.0);
            let st_s = sx_streaks(along, drop, 1.6 + 2.0 * max(wear, near_scup), dens, f_al, 14.3);
            let damp_c = clamp(st_s.x * (0.65 + 0.45 * near_scup + 0.35 * wet_k), 0.0, 1.0);
            albedo = albedo * mix(vec3<f32>(1.0), vec3<f32>(0.52, 0.51, 0.48), damp_c * 0.65);
            // Damp fascia stays slightly glossier than dry powdery concrete
            rough = mix(rough, 0.54, damp_c * (0.45 + 0.35 * wet_k));
            // Calcium efflorescence fringe along heavy joint/scupper leaks
            let effl = near_exp * smoothstep(0.25, 0.72, st_s.x) * select(0.0, 1.0, st_s.y > 0.55) * sw_k;
            albedo = mix(albedo, SX_BLOOM, clamp(effl * 0.55, 0.0, 0.55));
        }

        // 3. Soffit expansion-joint damp & efflorescence bands.
        if (under) {
            let near_exp = 1.0 - smoothstep(0.25, 1.60, sx_dist(along, SX_SW_EXP_PITCH));
            let damp_n = sx_fbm(vec2<f32>(along, across) * 0.45 + vec2<f32>(2.3, 6.1));
            let seep = near_exp * smoothstep(0.32, 0.75, damp_n) * sw_k;
            albedo = albedo * (1.0 - 0.22 * seep);
            rough = mix(rough, 0.58, seep * 0.45);
            let salt = (joint * 0.8 + near_exp * 0.65) * smoothstep(0.50, 0.82, damp_n) * sw_k;
            albedo = mix(albedo, SX_BLOOM, clamp(salt * 0.52, 0.0, 0.55));
        }

        // 4. Traffic-face concrete barrier scuffs (rubber tyre rub along toe + bumper scrapes).
        if (band && n.y > 0.08) {
            // Sloped Jersey/Type-60 toe tyre rub (v ~ 0.04..0.38 m above deck)
            let toe_band = smoothstep(0.02, 0.08, v) * (1.0 - smoothstep(0.24, 0.42, v));
            let rub_run = smoothstep(0.42, 0.76, st_noise(vec2<f32>(along * 0.32, 3.7)) * 0.65 + st_noise(vec2<f32>(along * 1.4, v * 8.0)) * 0.35);
            let tyre_rub = toe_band * rub_run * (0.65 + 0.35 * sw_k);
            albedo = mix(albedo, vec3<f32>(0.045, 0.045, 0.048), clamp(tyre_rub * 0.68, 0.0, 0.72));
            rough = mix(rough, 0.52, tyre_rub * 0.45);
            // Higher glancing bumper/mirror scrapes (v ~ 0.46..0.88 m)
            let mid_band = smoothstep(0.44, 0.54, v) * (1.0 - smoothstep(0.76, 0.92, v));
            let sc_n = st_noise(vec2<f32>(along * 0.55 + 9.1, v * 14.0));
            let scrape = mid_band * smoothstep(0.66, 0.86, sc_n) * (0.5 + 0.5 * sw_k);
            let dark_scrape = scrape * smoothstep(0.4, 0.7, st_noise(vec2<f32>(along * 0.19, 1.3)));
            let chalk_scrape = scrape * (1.0 - dark_scrape);
            albedo = albedo * (1.0 - 0.38 * dark_scrape) + vec3<f32>(0.08) * chalk_scrape;
            // Lower exhaust / splash grime film along barrier base
            let splash = (1.0 - smoothstep(0.0, 0.34, v)) * (0.6 + 0.4 * st_noise(vec2<f32>(along * 1.8, v * 7.0))) * sw_k;
            albedo = albedo * (1.0 - 0.28 * splash);
        }

        // 5. Multi-scale hairline shrinkage & structural crack network + roughness-first urban patina
        //    (modulating albedo, roughness contrast, micro-cavity AO, and tangent-space normal relief).
        let ck_fw = max(f_al, f_ac);
        let ck_fade = (1.0 - smoothstep(32.0, 72.0, dist)) * (1.0 - smoothstep(0.012, 0.075, ck_fw));
        if (ck_fade > 0.005) {
            // Vertical/diagonal structural shrinkage cracks (2.6 m pitch) with domain-warped meandering path
            let c_warp = (st_noise(vec2<f32>(along * 0.65, across * 1.15) + vec2<f32>(3.1, 7.7)) - 0.5) * 0.75
                + (st_noise(vec2<f32>(along * 2.4, across * 3.8) + vec2<f32>(11.3, 2.9)) - 0.5) * 0.22;
            let cx = along / 2.6 + c_warp;
            let c_id = floor(cx);
            let c_prob = smoothstep(0.32, 0.72, st_hash(vec2<f32>(c_id, floor(in.world.y * 0.12) + 5.3)));
            let c_signed = (fract(cx) - 0.5) * 2.6;
            let c_w = max(0.009 + 0.008 * wear, ck_fw * 0.9);
            let c_span = smoothstep(0.28, 0.62, st_noise(vec2<f32>(c_id * 3.7, across * 0.35 + 1.9)));
            let crack_v = (1.0 - smoothstep(c_w * 0.35, c_w * 1.65, abs(c_signed))) * c_prob * c_span;
            // Secondary fine branching crazing hairlines (0.85 m scale)
            let b_warp = (st_noise(vec2<f32>(along * 2.8 + 4.7, across * 2.8 + 9.1)) - 0.5) * 0.45;
            let b_s = abs(fract((along * 0.72 + across * 0.68) / 0.85 + b_warp) - 0.5) * 0.85;
            let b_zone = smoothstep(0.45, 0.82, sx_fbm(vec2<f32>(along, across) * 0.42 + vec2<f32>(8.3, 2.1)));
            let crack_b = (1.0 - smoothstep(0.004, max(0.011, ck_fw * 0.95), b_s)) * b_zone * 0.65;
            let crack = clamp(max(crack_v, crack_b) * ck_fade * (0.65 + 0.35 * sw_k), 0.0, 1.0);
            albedo = albedo * (1.0 - 0.44 * crack);
            ao = ao * (1.0 - 0.48 * crack);
            rough = mix(rough, 0.95, crack * 0.85);
            // Crisp fracture-edge normal bevel so raking sun carves the crack lips
            let c_lip = smoothstep(c_w * 0.2, c_w * 1.0, abs(c_signed))
                * (1.0 - smoothstep(c_w * 1.0, c_w * 2.8, abs(c_signed)))
                * c_prob * c_span * ck_fade;
            tn = tn + vec2<f32>(0.0, sign(c_signed) * c_lip * 0.34);
            // Subtle aggregate micro-roughness breakup & sub-cm sand-cement normal relief
            let agg_n = st_noise(vec2<f32>(along * 18.0, across * 18.0) + in.world.xz * 0.25);
            let agg_n2 = st_noise(vec2<f32>(along * 46.0 + 3.7, across * 46.0 + 9.2));
            let agg_keep = (1.0 - smoothstep(0.004, 0.032, ck_fw)) * fade;
            rough = clamp(rough + (agg_n - 0.5) * 0.14 * ck_fade + (agg_n2 - 0.5) * 0.08 * agg_keep, 0.48, 0.97);
            tn = tn + vec2<f32>(agg_n2 - 0.5, agg_n - 0.5) * (0.14 * agg_keep);
        }

        // 6. Capillary damp base darkening + subtle slick runoff sheen + exhaust soot near underpass mouths
        //    + calibrated warm/cool urban concrete mineral breakup (avoiding dead flat chalk).
        let mineral_var = sx_fbm(in.world.xz * 0.065 + vec2<f32>(in.world.y * 0.09, 2.7));
        let urban_tint = mix(vec3<f32>(0.94, 0.95, 0.97), vec3<f32>(1.04, 1.01, 0.96), mineral_var);
        albedo = albedo * urban_tint;
        if (wall && v >= 0.0) {
            // Capillary dampness & curb-splash darkening along the lower 1.1 m of retaining walls
            let cap_h = 0.72 + 0.38 * st_noise(vec2<f32>(along * 0.55, 6.3));
            let cap = (1.0 - smoothstep(0.05, cap_h, v)) * (0.58 + 0.42 * st_noise(vec2<f32>(along * 3.1, v * 5.4)));
            let cap_w = clamp(cap * (0.48 + 0.32 * sw_k + 0.30 * wet_k), 0.0, 0.85);
            albedo = albedo * mix(vec3<f32>(1.0), vec3<f32>(0.64, 0.62, 0.59), cap_w * 0.58);
            // Damp mineral-slick lower concrete lowers roughness relative to dry chalky upper wall
            rough = mix(rough, mix(0.64, 0.46, wet_k), cap_w * 0.52);
            // Vertical rainwater runoff mineral streaks down retaining walls (roughness-first contrast)
            let w_st = sx_streaks(along, max(3.6 - v, 0.0), 3.4, (0.32 + 0.48 * wear) * sw_k, f_al, 27.1);
            let run_k = clamp(w_st.x, 0.0, 1.0);
            albedo = albedo * mix(vec3<f32>(1.0), vec3<f32>(0.70, 0.67, 0.62), run_k * 0.92);
            rough = mix(rough, 0.54, run_k * 0.52);
        }
        if (under || web || (wall && v >= 0.0 && v < 2.6)) {
            // Vehicle exhaust soot patina along recessed bridge soffits & lower underpass portals
            let soot_n = 0.55 + 0.45 * sx_fbm(vec2<f32>(along * 0.28, across * 0.55) + vec2<f32>(1.9, 8.4));
            let soot_h = select(1.0 - smoothstep(0.2, 2.4, v), 0.72, under || web);
            let soot = clamp(soot_n * soot_h * (0.14 + 0.24 * wear) * sw_k, 0.0, 0.38);
            albedo = albedo * mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.66, 0.63), soot);
            rough = mix(rough, 0.92, soot * 0.45);
        }

        // Wet darkened concrete surfaces when raining.
        if (wet_k > 0.01 && !under) {
            let exp_wet = select(0.45, 1.0, top || (band && n.y > 0.08));
            albedo = albedo * mix(1.0, 0.72, wet_k * exp_wet);
            rough = mix(rough, 0.44, wet_k * exp_wet * 0.65);
        }

        // NDF specular anti-aliasing using precomputed geometric curvature (`cc0_n_curv`)
        // plus micro-normal slope variance (`tn`) so grazed concrete never sparkles.
        let sx_nv = cc0_n_curv * cc0_n_curv + dot(tn, tn) * smoothstep(0.008, 0.06, max(f_al, f_ac));
        rough = sqrt(min(rough * rough + min(0.38 * sx_nv, 0.14), 0.96));
    }
// sf:end
    s.albedo = clamp(albedo, vec3<f32>(0.02), vec3<f32>(0.85));
    s.rough = clamp(rough, 0.3, 1.0);
    s.metal = 0.0;
    s.ao = ao;
    s.alpha = 1.0;
    s.env = -1;
    s.n = n;
    let tl = dot(tn, tn);
    if (tl > 1e-6) {
        let fr = sx_frame(n, dpx, dpy, d_ac, d_al);
        let tz = sqrt(max(0.0, 1.0 - min(tl, 0.9)));
        s.n = normalize(n * tz + fr.t * tn.x + fr.b * tn.y);
    }
    return s;
}

// ---- inside a tunnel's bore (stage A8, `--tunnels`) ------------------------
// A bore's parts (structures.rs `Part::Bore*`, `Part::Luminaire`: the object
// kind's SX_BORE_BIT) stand under the hill: neither the sun nor the open sky
// reach them, so `shade` (draw.wgsl) lights them here instead of with
// `look_light`. What lights them: the bore's own lamps, on round the clock
// (the clustered lights, sky_lights.wgsl, with any headlamps), the light the
// lined bore throws back of them (an even interreflection, and its image in
// the glaze), and the daylight its portal lets in by the depth in (the sky's
// share of the open fill; never the sun). The luminaire strip's housing
// glows. With the lights off (`--no-lights`) only the portal's daylight is left.

// SF_TUNNELS false (look.rs `ShaderFeatures`: no `--tunnels`, so no bore) compiles the bore's lighting out.
fn sx_in_bore(object: u32) -> bool {
    return SF_TUNNELS && (objects[object].kind & SX_BORE_BIT) != 0u;
}

// The share of the open sky's fill the bore's portal lets in at `world`
// (structures.rs `encode_portal`: the object's terrain-only words carry its
// portal; none: 0): half the open sky's at the face, falling off with the
// depth in as a mouth of radius SX_PORTAL_R2's root seen from its axis.
fn sx_portal_sky(object: u32, world: vec3<f32>) -> f32 {
    return sx_portal_sky_at(sx_portal_depth(object, world));
}

// phys::apply fades the rig's hemisphere and ambient to black as the
// physical sky takes over. Its diffuse irradiance resides in the SH field.
// The aperture below already accounts for the visible share of the sky.
// For downward-facing bridge soffits (`n.y < 0`) and lower vertical portal walls
// (`1 - |n.y|`) near open portals, add warm sunlit exterior concrete/asphalt ground
// bounce reflected upward (strictly zero on upward faces `n = (0, 1, 0)`).
fn sx_portal_fill(n: vec3f, physical: bool) -> vec3f {
    let rig = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5) + look.ambient.xyz;
    if (physical && lk_phys() > 0.) {
        let sky_sh = lk_sh(n) * lk_phys();
        let up_hemi = look.hemi_sky.xyz + lk_sh(vec3f(0., 1., 0.)) * lk_phys();
        let soffit_bounce = max(-n.y, 0.0) * up_hemi * vec3f(0.46, 0.38, 0.29);
        let wall_bounce = (1.0 - abs(n.y)) * up_hemi * vec3f(0.11, 0.095, 0.075);
        return rig + sky_sh + soffit_bounce + wall_bounce;
    }
    return rig;
}

fn sx_portal_sky_at(d: f32) -> f32 {
    if (d < 0.0) {
        return 0.0;
    }
    return SX_PORTAL_SKY * SX_PORTAL_R2 / (SX_PORTAL_R2 + d * d) * (1.0 - smoothstep(0.7 * SX_PORTAL_DAY_M, SX_PORTAL_DAY_M, d));
}

// How far in from its portal `world` lies (the object's terrain-only words,
// structures.rs `encode_portal`); -1 without a portal.
fn sx_portal_depth(object: u32, world: vec3<f32>) -> f32 {
    let o = objects[object];
    if ((o.far_index_count & SX_PORTAL_VALID) == 0u) {
        return -1.0;
    }
    let p = o.min.xz - vec2<f32>(SX_PORTAL_MARGIN_M) + vec2<f32>(f32(o.far_first_index & 0xffffu), f32(o.far_first_index >> 16u)) / SX_PORTAL_QUANT;
    let a = f32(o.far_index_count & 0xffffu) / 65536.0 * 6.2831853;
    return max(dot(world.xz - p, vec2<f32>(cos(a), sin(a))), 0.0);
}

// Stage A9: the threshold zone's lighting over the interior's at `d` in from
// the portal (structures.rs `threshold_share`, `threshold_over_interior`):
// by day the threshold and transition zones' level (CIE 88), by night 1.
fn sx_threshold(d: f32) -> f32 {
    if (d < 0.0 || SX_TH_OVER <= 1.0) {
        return 1.0;
    }
    let z = SX_TH_ZONE_M;
    var share = 1.0;
    if (d > z) {
        share = select(0.0, pow(1.9 + (d - z) / max(SX_TH_SPEED, 1e-3), -1.4), SX_TH_SPEED > 0.0);
    } else if (d > 0.5 * z) {
        share = 1.0 - 0.6 * (d - 0.5 * z) / (0.5 * z);
    }
    return mix(max(1.0, SX_TH_OVER * share), 1.0, clamp(skyu.night.x, 0.0, 1.0));
}

fn sx_bore_light(s: Surface, m: Material, v: vec3<f32>, world: vec3<f32>, object: u32) -> vec4<f32> {
    return sx_bore_light_at(s, m, v, world, objects[object].kind, sx_portal_depth(object, world));
}

// `sx_bore_light` for a surface of object kind word `kind` (its
// `SX_LUMINAIRE_BIT`) `d` in from its portal (-1: none in reach): what a
// pipeline without the city's object table calls (stage A9; for a car or a
// person in a bore, the agents' shader, with `d` from its feed).
fn sx_bore_light_at(s: Surface, m: Material, v: vec3<f32>, world: vec3<f32>, kind: u32, d: f32) -> vec4<f32> {
    let n = s.n;
    let rough = clamp(s.rough, 0.03, 1.0);
    let diffuse = s.albedo * (1.0 - s.metal);
    let f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);
    let nv = max(dot(n, v), 1e-4);
    let dfg = lk_dfg(nv, rough);
    let fss = f0 * dfg.x + vec3<f32>(dfg.y);
    // the bore's lamps (and headlamps), direct.
    var lit = sky_local_lights(world, n, v, diffuse, f0, rough);
// sf:BORE_PROBE+
    let bore_clustered = lit;
// sf:end
    // the interior's roadway irradiance in the rig's units (sky.rs `Sky.twi.w`:
    // structures.rs `bore_interior_units`; 0 with the lights off).
    let on = sky_on(skyu.flags.x, SKY_LIGHTS) && skyu.lights.x != 0u && frame.copy_step.z < 0.5;
    // (`lights_out`, true_sources.rs) the bore's tubes, and with them all they throw back
    let e_int = select(0.0, skyu.twi.w, on) * (1.0 - look.sources.x);
    // stage A9: by day the threshold zone's added luminaires near the portal
    // (an even light over the lamps' pools, most on the roadway), the
    // luminaire and its image in the glaze brighter with them.
    let th = sx_threshold(d);
    let extra = (th - 1.0) * e_int * (0.6 + 0.4 * max(n.y, 0.0));
    let threshold = extra * (diffuse / LK_PI * (vec3<f32>(1.0) - fss) + fss / LK_PI) * s.ao;
    lit = lit + threshold;
    // the lined bore's interreflection of the lamps: even, and mirrored in the glaze;
    // the luminaire's own image in the glaze (sx_tile's streak on the walls).
    let e = SX_BORE_BOUNCE * e_int * th;
    let wall_return = e * diffuse / LK_PI * (vec3<f32>(1.0) - fss) * s.ao;
    let glaze = vec3<f32>(e / LK_PI) * fss * s.ao;
    let fixture_image = sx_glint * (SX_LUMINAIRE_OVER * e_int * th);
    lit = lit + wall_return + glaze;
    lit = lit + fixture_image;
// sf:BORE_PROBE+
    let bore_lamps = lit;
// sf:end
    // the daylight through the portal: the sky's share of the open fill.
    // Always include physical SH irradiance when physical daylight is active (`lk_phys() > 0`).
    let day = select(0.0, sx_portal_sky_at(d), SX_BORE_DAYLIGHT);
    var bore_sky = vec3f(0.);
    if (day > 0.0) {
        let hemi = sx_portal_fill(n, SX_PHYSICAL_PORTAL_SKY || lk_phys() > 0.);
        bore_sky = day * hemi * diffuse / LK_PI * (vec3<f32>(1.0) - fss) * s.ao;
        lit = lit + bore_sky;
    }
// sf:STRUCTURE_WEATHER+
    if (SF_STRUCTURE_WEATHER) {
        let wet_b = select(0.0, smoothstep(0.02, 0.45, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));
        // 1. Directional warm sunlit exterior pavement bounce illuminating downward-facing
        //    concrete bridge soffits (`max(-n.y, 0.0)`) and lower portal retaining walls during
        //    clear daylight & golden hour (smoothly decaying into the dark bore interior).
        if (day > 0.0 && d >= 0.0 && n.y < 0.45) {
            let clear_k = 1.0 - 0.72 * clamp(look.wx.x, 0.0, 1.0);
            let sun_elev = pow(max(look.sun.y, 0.0), 0.55) * smoothstep(-0.02, 0.10, look.sun.y);
            let sun_ext = look.key.xyz * (sun_elev * clear_k);
            let soffit_w = max(-n.y, 0.0) * exp(-d / 16.5);
            let wall_w = (1.0 - smoothstep(0.12, 0.45, abs(n.y))) * exp(-d / 12.5) * 0.48;
            let bounce_w = soffit_w + wall_w;
            if (bounce_w > 0.001) {
                let ext_bounce = (sun_ext * vec3<f32>(0.42, 0.33, 0.24) + look.hemi_ground.xyz * vec3<f32>(0.48, 0.42, 0.34)) * bounce_w;
                lit = lit + ext_bounce * diffuse / LK_PI * (vec3<f32>(1.0) - fss) * s.ao;
            }
        }
        // 2. Real specular reflections from ceiling luminaires AND portal daylight onto the
        //    underpass asphalt roadway (`n.y > 0.55`: polished wheel tracks and wet pavement).
        if (n.y > 0.55) {
            let road_w = smoothstep(0.55, 0.88, n.y);
            let r_refl = reflect(-v, n);
            let a_r = max(rough * rough, 0.015);
            let fres = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - nv, 5.0);
            let gloss_k = smoothstep(0.92, 0.18, rough);
            if (e_int > 0.0 && r_refl.y > 0.02) {
                // Overhead continuous luminaire strip specular reflection on polished/wet roadway
                let up_align = pow(clamp(r_refl.y, 0.0, 1.0), mix(2.2, 6.0, gloss_k));
                let strip_lobe = up_align / (a_r * 3.8 + 0.18);
                let bay_mod = 0.88 + 0.12 * smoothstep(0.08, 0.35, sx_dist(world.x * 0.71 + world.z * 0.70, 2.4));
                let lum_spec = SX_LAMP_RGB * (e_int * th * (0.28 + 0.52 * wet_b) * strip_lobe * bay_mod * road_w) * fres * s.ao;
                lit = lit + lum_spec;
            }
            if (day > 0.0) {
                // Grazing portal daylight sky reflection on underpass wheel tracks & wet road
                let portal_sky = sx_portal_fill(normalize(vec3<f32>(r_refl.x, max(r_refl.y, 0.12), r_refl.z)), SX_PHYSICAL_PORTAL_SKY || lk_phys() > 0.);
                let graze = pow(1.0 - nv, 2.6) * (0.35 + 0.65 * gloss_k) * (0.38 + 0.62 * wet_b);
                let portal_spec = portal_sky * (day * graze * road_w / LK_PI) * fres * s.ao;
                lit = lit + portal_spec;
            }
        }
    }
// sf:end
    var diffuser = vec3f(0.);
    // the luminaire's diffuser.
    if ((kind & SX_LUMINAIRE_BIT) != 0u) {
        var lum_mod = 1.0;
// sf:STRUCTURE_WEATHER+
        if (SF_STRUCTURE_WEATHER) {
            // Discrete linear fixture segments separated by dark mounting/ballast collars every 2.4 m,
            // smoothly filtered by distance so they never shimmer down the bore.
            let dist_l = length(world - frame.cam_pos.xyz);
            let keep_l = 1.0 - smoothstep(35.0, 85.0, dist_l);
            let s_pos = world.x * 0.71 + world.z * 0.70;
            let collar = 1.0 - smoothstep(0.05, 0.14, sx_dist(s_pos, 2.4));
            let seg_h = st_hash(vec2<f32>(floor(s_pos / 2.4), 3.7));
            let flicker_age = 0.90 + 0.18 * seg_h;
            lum_mod = mix(1.0, (1.0 - 0.72 * collar) * flicker_age, keep_l);
        }
// sf:end
        diffuser = SX_LAMP_RGB * (SX_LUMINAIRE_OVER * e_int * th * lum_mod);
        lit = lit + diffuser;
    }
    // three's range fog on view depth, as look_light.
    var vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    if (frame.copy_step.z > 0.5) {
        vd = distance(world, frame.cam_pos.xyz);
    }
    if (frame.copy_step.z < 0.5 && skyu.flags.x != 0u) {
        let k = max(abs(world.y - look.cam_pos.y) - 20.0, 0.0) / 400.0;
        if (k > 1e-2) {
            vd = vd * (1.0 - exp(-k)) / k;
        }
    }
    // (the air in the bore is lit by its lamps, not by the day: it fades to the lined bore's own glow.)
    let fog = lk_smooth(look.fog.x, look.fog.y, lm_fog_depth(m, vd));
    let fog_light = vec3<f32>(e_int * th * (1.0 + SX_BORE_BOUNCE) * 0.5 / LK_PI) * SX_LAMP_RGB;
    lit = mix(lit, fog_light, fog);
// sf:BORE_PROBE+
    // The interior has no directional key. Use the same units as look_light
    // before interpolation at the mouth. Mode 24 partitions the final luma
    // including the lamp-lit fog, with the exterior in the other branch.
    let channel = i32(round(look.ao_params.z));
    let portal_y = lk_luma(bore_sky) * (1. - fog);
    let bounce = wall_return + glaze + fixture_image;
    if (channel == 18) { lit = s.albedo; }
    if (channel == 19) { lit = vec3f(s.metal, rough, 0.); }
    if (channel == 20) {
        lit = vec3f(0., lk_luma(wall_return + bore_sky), lk_luma(glaze + fixture_image));
    }
    if (channel == 21) { lit = vec3f(0.); }
    if (channel == 22) { lit = vec3f(0., lk_luma(bore_clustered + threshold), lk_luma(diffuser)); }
    if (channel == 23) { lit = vec3f(0., lk_luma(bounce), 0.); }
    if (channel == 24) { lit = vec3f(0., lk_luma(mix(bore_lamps + diffuser, fog_light, fog)), portal_y); }
    if (channel == 25) { lit = vec3f(lk_luma(bore_clustered), lk_luma(threshold), lk_luma(bounce)); }
// sf:end
    return vec4<f32>(lit, s.alpha);
}
// sf:STRUCTURE_WEATHER+

// Elevated bridge/viaduct & tunnel roadway weathering (`--structure-weather`, draw.wgsl `street_surface`):
// steel/elastomer deck expansion joints, cast-iron curb-toe drainage scuppers, deck wheel-path polish,
// and wet scupper/rut puddle pooling. Compiled out cleanly when `SF_STRUCTURE_WEATHER` is false.
fn sx_deck_weather(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    kd: f32,
    n_geom: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    in_bore: bool,
    is_concrete_deck: bool,
) {
    let fw = wx_fw(dpx, dpy);
    let dist = length(frame.cam_pos.xyz - world);
    let g = wx_kerb_grad();
    let gl = length(g);
    let framed = gl > 0.25;
    // When `kerb` has zero gradient (e.g. unified Fillmore Bridge concrete deck), orient `nrm`
    // across Fillmore (`E-W`: `(0.988, -0.155)`) and `tan` along Fillmore (`N-S`: `(0.155, 0.988)`)
    // so longitudinal tire tracks follow the 4 lanes and transverse expansion joints cross E-W!
    let nrm = select(vec2<f32>(0.988, -0.155), g / gl, framed);
    let tan = select(vec2<f32>(0.155, 0.988), vec2<f32>(-nrm.y, nrm.x), framed);
    let tile = floor(world.xz / CC0_TILE_M);
    let along = dot(world.xz - tile * CC0_TILE_M, tan);
    let wet = select(0.0, smoothstep(0.02, 0.35, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));

    var a = (*s).albedo;
    var rough = (*s).rough;
    var metal = (*s).metal;
    var ao = (*s).ao;
    var lean = vec2<f32>(0.0);
    var dip = 0.0;

    // 0. Unified 4K bridge deck PBR:
    //    - Concrete-paved bridge decks (`is_concrete_deck`, e.g. Fillmore Bridge):
    //      dedicated Nano Banana 4K weathered medium-cool grey transversely tined SF concrete deck
    //      (`CC0_L_BRIDGE_DECK`, fallback `CC0_L_GEARY_CONCRETE` / `CC0_L_CONCRETE_FLOOR_WORN_001`)
    //      + 4-lane longitudinal rubber tire-wear tracks, bus-curb oil patina, concrete pour joints
    //      & calibrated weathered concrete roughness (0.58..0.92, never flat smooth beige!).
    //    - Asphalt bridge decks & underpass bores (`!is_concrete_deck`):
    //      4K Geary expressway asphalt scan & sealed rubberized tar-crack network + aggregate breakup.
    let deck_fade = 1.0 - smoothstep(65.0, 125.0, dist);
    if (deck_fade > 0.005) {
        if (is_concrete_deck) {
            // Pull bright/warm tints directly into authentic USGS NAIP medium-cool weathered concrete (`#7b7d7c`).
            let deck_luma = dot(a, CC0_LUMA);
            let cool_base = mix(vec3<f32>(deck_luma), a, 0.25) * vec3<f32>(0.70, 0.72, 0.74);
            a = mix(a, cool_base, 0.92 * deck_fade);
            if (cc0_on(CC0_RUN_ON)) {
                let has_bd = CC0_L_BRIDGE_DECK != 0xFFFFFFFFu;
                let has_gc = CC0_L_GEARY_CONCRETE != 0xFFFFFFFFu;
                let la = select(
                    select(CC0_L_CONCRETE_FLOOR_WORN_001, i32(CC0_L_GEARY_CONCRETE), has_gc),
                    i32(CC0_L_BRIDGE_DECK),
                    has_bd,
                );
                if (la >= 0) {
                    let inv1 = select(select(cc0_linv(la).x, 1.0 / 3.8, has_gc), 1.0 / 3.4, has_bd);
                    let t1 = cc0_tap(world.xz * inv1, dpx.xz * inv1, dpy.xz * inv1, la);
                    let inv2 = inv1 * 0.37;
                    let r2 = vec2<f32>(world.x * 0.866 - world.z * 0.5, world.x * 0.5 + world.z * 0.866);
                    let gx2 = vec2<f32>(dpx.x * 0.866 - dpx.z * 0.5, dpx.x * 0.5 + dpx.z * 0.866) * inv2;
                    let gy2 = vec2<f32>(dpy.x * 0.866 - dpy.z * 0.5, dpy.x * 0.5 + dpy.z * 0.866) * inv2;
                    let t2 = cc0_tap(r2 * inv2 + vec2<f32>(0.37, 0.61), gx2, gy2, la);
                    let w2 = 0.28 + 0.16 * st_noise(world.xz * 0.09 + vec2<f32>(3.1, 6.7));
                    let alb_raw = mix(t1.alb.rgb, t2.alb.rgb, w2);
                    let mean = cc0_lmean(la).rgb;
                    // Amplify 4K mineral aggregate, tire stain & troweling micro-contrast so deck reads hyper-detailed.
                    let alb_s = clamp(mean + (alb_raw - mean) * 1.90, vec3<f32>(0.03), vec3<f32>(0.82));
                    let rel = dot(alb_s, CC0_LUMA) / max(dot(mean, CC0_LUMA), 1e-3);
                    let k_c = 0.92 * deck_fade;
                    let deck_rgb = select(a * clamp(rel, 0.55, 1.32), mix(a * clamp(rel, 0.55, 1.32), alb_s * 0.78, 0.78), has_bd);
                    a = mix(a, deck_rgb, k_c);
                    let r_s = mix(t1.rough, t2.rough, w2 * 0.5);
                    rough = mix(rough, clamp(r_s, 0.52, 0.94), k_c * 0.92);
                    ao = ao * mix(1.0, clamp(t1.ao, 0.42, 1.0), k_c * 0.92);
                    lean = lean + vec2<f32>(t1.n.x, -t1.n.y) * (0.92 * k_c) + vec2<f32>(t2.n.x, -t2.n.y) * (0.28 * k_c);
                }
            }
            // Longitudinal 4-lane rubber tire-wear darkening, bus-curb diesel patina, transverse slab
            // construction joints (4.25 m bays), hairline concrete cracks & fine tined aggregate grain!
            let across_m = dot(world.xz - vec2<f32>(-1191.05, -704.40), nrm);
            let along_m = dot(world.xz - vec2<f32>(-1191.05, -704.40), tan);
            let lane_phase = abs(fract((across_m + 0.50) / 3.25) - 0.5) * 3.25;
            let wheel_a = exp(-pow((lane_phase - 0.78) / 0.34, 2.0));
            let wheel_b = exp(-pow((lane_phase - 0.14) / 0.26, 2.0));
            let oil_center = exp(-pow(lane_phase / 0.45, 2.0)) * (0.45 + 0.55 * st_noise(world.xz * 0.42 + vec2<f32>(5.3, 1.7)));
            let tire_wear = clamp(wheel_a * 0.85 + wheel_b * 0.42 + oil_center * 0.55, 0.0, 1.0) * deck_fade;
            // Transverse concrete deck pour/contraction joints (`4.25 m` bay spacing) + longitudinal lane seam
            let j_dist = abs(fract(along_m / 4.25 + 0.5) - 0.5) * 4.25;
            let pour_j = (1.0 - smoothstep(0.008, 0.028 + fw, j_dist)) * (1.0 - smoothstep(0.030, 0.18, fw)) * deck_fade;
            let l_dist = abs(fract((across_m + 0.50) / 3.45 + 0.5) - 0.5) * 3.45;
            let long_j = (1.0 - smoothstep(0.006, 0.022 + fw, l_dist)) * (1.0 - smoothstep(0.025, 0.15, fw)) * deck_fade * 0.75;
            // Domain-warped fine concrete shrinkage cracks & aggregate mottling
            let cw = (st_noise(world.xz * 0.55 + vec2<f32>(4.2, 8.7)) - 0.5) * 0.65;
            let c_d = abs(fract((along_m * 0.42 + across_m * 0.28) / 2.9 + cw) - 0.5) * 2.9;
            let c_mask = smoothstep(0.42, 0.78, st_noise(world.xz * 0.24 + vec2<f32>(1.7, 6.9)));
            let deck_crack = (1.0 - smoothstep(0.006, 0.022 + fw, c_d)) * c_mask * (1.0 - smoothstep(0.02, 0.12, fw)) * deck_fade;
            let macro_c = st_noise(world.xz * 0.26 + vec2<f32>(1.9, 5.4));
            let mid_c = st_noise(world.xz * 1.65 + vec2<f32>(6.2, 2.8));
            let joint_k = max(pour_j, max(long_j, deck_crack * 0.85));
            a = a * (0.82 + 0.26 * macro_c) * (0.90 + 0.18 * mid_c) * (1.0 - 0.34 * tire_wear) * (1.0 - 0.38 * joint_k);
            ao = ao * (1.0 - 0.42 * joint_k - 0.14 * tire_wear);
            rough = clamp(rough - 0.20 * tire_wear + 0.10 * joint_k, 0.48, 0.95);
            let tine_k = (1.0 - smoothstep(0.008, 0.085, fw)) * deck_fade;
            if (tine_k > 0.005) {
                let tine = sin(along_m * 6.2831853 / 0.024) * 0.5 + 0.5;
                let sand_c = st_noise(world.xz * 26.0 + vec2<f32>(3.7, 8.1));
                a = a * mix(1.0, 0.88 + 0.20 * sand_c + 0.065 * (tine - 0.5), tine_k);
                rough = clamp(rough + (0.5 - sand_c) * 0.16 * tine_k, 0.48, 0.95);
                lean = lean + tan * ((tine - 0.5) * 0.22 * tine_k);
            }
        } else if (CC0_L_GEARY_ASPHALT != 0xFFFFFFFFu && cc0_on(CC0_RUN_ON)) {
            let la = i32(CC0_L_GEARY_ASPHALT);
            let inv1 = 1.0 / 3.8;
            let q1 = world.xz * inv1;
            let t1 = cc0_tap(q1, dpx.xz * inv1, dpy.xz * inv1, la);
            // Secondary rotated macro anti-tiling tap (11.3 m) eliminates visual repeat along expressways.
            let inv2 = 1.0 / 11.3;
            let r2 = vec2<f32>(world.x * 0.866 - world.z * 0.5, world.x * 0.5 + world.z * 0.866);
            let gx2 = vec2<f32>(dpx.x * 0.866 - dpx.z * 0.5, dpx.x * 0.5 + dpx.z * 0.866) * inv2;
            let gy2 = vec2<f32>(dpy.x * 0.866 - dpy.z * 0.5, dpy.x * 0.5 + dpy.z * 0.866) * inv2;
            let t2 = cc0_tap(r2 * inv2 + vec2<f32>(0.41, 0.73), gx2, gy2, la);
            let w2 = 0.25 + 0.15 * st_noise(world.xz * 0.08 + vec2<f32>(2.3, 5.1));
            let alb_s = mix(t1.alb.rgb, t2.alb.rgb, w2);
            let mean = cc0_lmean(la).rgb;
            let rel = dot(alb_s, CC0_LUMA) / max(dot(mean, CC0_LUMA), 1e-3);
            let k_a = 0.78 * deck_fade;
            a = a * mix(1.0, clamp(rel, 0.42, 1.32), k_a);
            let r_s = mix(t1.rough, t2.rough, w2 * 0.55);
            rough = mix(rough, clamp(r_s, 0.44, 0.94), k_a * 0.85);
            ao = ao * mix(1.0, clamp(t1.ao, 0.40, 1.0), k_a);
            lean = lean + vec2<f32>(t1.n.x, -t1.n.y) * (0.48 * k_a) + vec2<f32>(t2.n.x, -t2.n.y) * (0.12 * k_a);
        } else {
// sf:STRUCTURE_WEATHER&ASPHALT_CRACKS+
            // Optional 4K CC0 asphalt_04 scan blend when present, plus crisp procedural sealed tar cracks
            if (CC0_L_ASPHALT_04 >= 0 && cc0_on(CC0_RUN_STREET)) {
                let la = CC0_L_ASPHALT_04;
                let inv = cc0_linv(la);
                let t = cc0_tap(world.xz * inv, dpx.xz * inv, dpy.xz * inv, la);
                let rel = dot(t.alb.rgb, CC0_LUMA) / max(dot(cc0_lmean(la).rgb, CC0_LUMA), 1e-3);
                let k_s = 0.55 * deck_fade;
                a = a * mix(1.0, clamp(rel, 0.58, 1.25), k_s);
                rough = mix(rough, clamp(t.rough, 0.50, 0.94), k_s * 0.65);
                ao = ao * mix(1.0, clamp(t.ao, 0.55, 1.0), k_s);
                lean = lean + vec2<f32>(t.n.x, -t.n.y) * (0.34 * k_s);
            }
// sf:STRUCTURE_WEATHER+
            // Longitudinal & branching rubberized sealed tar cracks (matching Geary Blvd expressway asphalt)
            let cr_keep = wx_keep(0.035, fw) * deck_fade;
            if (cr_keep > 0.005) {
                let warp1 = (st_noise(world.xz * 0.55 + vec2<f32>(4.1, 8.7)) - 0.5) * 0.85
                    + (st_noise(world.xz * 2.1 + vec2<f32>(1.3, 6.9)) - 0.5) * 0.22;
                let p_long = dot(world.xz, nrm) / 2.2 + warp1;
                let l_id = floor(p_long);
                let l_on = smoothstep(0.28, 0.68, st_hash(vec2<f32>(l_id, floor(along * 0.08) + 3.1)));
                let l_dist = (fract(p_long) - 0.5) * 2.2;
                let c_hw = max(0.016, fw * 0.9);
                let tar_long = (1.0 - smoothstep(c_hw * 0.4, c_hw * 1.7, abs(l_dist))) * l_on;
                let warp2 = (st_noise(world.xz * 0.95 + vec2<f32>(11.7, 2.3)) - 0.5) * 0.65;
                let p_cross = (along * 0.82 + dot(world.xz, nrm) * 0.57) / 3.4 + warp2;
                let c_dist = (fract(p_cross) - 0.5) * 3.4;
                let c_on = smoothstep(0.42, 0.78, st_noise(world.xz * 0.16 + vec2<f32>(7.4, 1.8)));
                let tar_cross = (1.0 - smoothstep(c_hw * 0.35, c_hw * 1.5, abs(c_dist))) * c_on * 0.82;
                let tar = clamp(max(tar_long, tar_cross) * cr_keep, 0.0, 1.0);
                // Dark rubberized bitumen sealant ribbon: smooth slightly glossy roughness (~0.45) + groove AO
                a = mix(a, vec3<f32>(0.026, 0.027, 0.029), tar * 0.78);
                rough = mix(rough, 0.46, tar * 0.76 * (1.0 - wet * 0.5));
                ao = ao * (1.0 - 0.34 * tar);
                let lip = smoothstep(c_hw * 0.3, c_hw * 1.2, abs(l_dist))
                    * (1.0 - smoothstep(c_hw * 1.2, c_hw * 2.6, abs(l_dist))) * l_on * cr_keep;
                lean = lean + nrm * (sign(l_dist) * lip * 0.28);
            }
            // Fine crushed stone aggregate micro-roughness & grain breakup (visible inside bores too!)
            let agg_k = (1.0 - smoothstep(0.005, 0.045, fw)) * deck_fade;
            if (agg_k > 0.005) {
                let ag1 = st_noise(world.xz * 26.0 + vec2<f32>(2.1, 9.3));
                let ag2 = st_noise(world.xz * 74.0 + vec2<f32>(7.7, 3.4));
                let fleck = smoothstep(0.72, 0.94, ag2);
                a = a * mix(1.0, 0.90 + 0.18 * ag1 + 0.14 * fleck, agg_k * 0.65);
                rough = clamp(rough + (0.5 - ag1) * 0.14 * agg_k - 0.08 * fleck * agg_k, 0.44, 0.96);
                lean = lean + vec2<f32>(ag2 - 0.5, ag1 - 0.5) * (0.18 * agg_k);
            }
        }
    }

    // 1. Deck lane wheel-path polish & barrier-toe grime along elevated decks and tunnel bores.
    if (framed && kd >= 0.0) {
        let shoulder = 1.0 - smoothstep(0.0, 0.85, kd);
        let grime_n = 0.55 + 0.45 * st_noise(vec2<f32>(along * 0.45, kd * 3.1 + 1.7));
        a = a * (1.0 - 0.26 * shoulder * grime_n);
        rough = min(1.0, rough + 0.06 * shoulder);

        if (SP_LANE_M > 0.0 && SP_TRACK_M > 0.0) {
            let x = kd - ST_GUTTER_WIDTH; // offset inward from barrier/gutter toe (CaStandards)
            if (x > 0.0) {
                let lx = x - SP_LANE_M * floor(x / SP_LANE_M) - 0.5 * SP_LANE_M;
                let dt = abs(abs(lx) - 0.5 * SP_TRACK_M);
                let wp = exp(-0.5 * (dt / 0.32) * (dt / 0.32)) * smoothstep(0.0, 0.45, x);
                let p_k = select(1.0, 0.45, SF_STREET_PBR);
                if (is_concrete_deck) {
                    // Traffic rubber deposits darken light concrete decks softly in dual wheel tracks.
                    a = a * mix(vec3<f32>(1.0), vec3<f32>(0.88, 0.875, 0.86), wp * 0.65);
                    rough = mix(rough, 0.64, 0.45 * wp * (1.0 - wet));
                } else {
                    a = a * mix(vec3<f32>(1.0), vec3<f32>(1.07, 1.07, 1.08), wp * p_k);
                    // Inside bores the tyre polish picks up overhead crown luminaires crisply.
                    let target_r = select(sp_wheel_polish(), 0.32, in_bore);
                    rough = mix(rough, target_r, 0.62 * wp * p_k * (1.0 - wet));
                }
                dip = max(dip, SP_RUT_M * 0.65 * wp * (0.5 + 0.5 * st_noise(vec2<f32>(along / 4.2, kd * 0.4))));
            }
        }
    }

    // 2. Modular steel/elastomer expansion joints across bridges & viaducts (every SX_SW_EXP_PITCH).
    if (!in_bore && framed && dist < 110.0) {
        let far_j = 1.0 - smoothstep(70.0, 110.0, dist);
        let j_pos = fract(along / SX_SW_EXP_PITCH + 0.5) - 0.5;
        let dx = j_pos * SX_SW_EXP_PITCH;
        let adx = abs(dx);
        let header_w = SX_SW_EXP_HALF + 0.34;
        if (adx < header_w + fw) {
            // Elastomeric concrete header pour strips framing the steel armor plates
            let header = (1.0 - smoothstep(header_w - 0.02, header_w + 0.02 + fw, adx)) * far_j;
            let hdr_col = vec3<f32>(0.24, 0.235, 0.225) * (0.94 + 0.12 * st_noise(world.xz * 2.3 + 5.1));
            a = mix(a, hdr_col, header * 0.85);
            rough = mix(rough, 0.80, header * 0.8);
            let h_seam = wx_band(abs(adx - header_w), 0.012, fw) * far_j;
            a = a * (1.0 - 0.50 * h_seam);
            ao = ao * (1.0 - 0.42 * h_seam);

            // Twin weathered steel armor plates with subtle finger-joint serrations near camera
            let plate = (1.0 - smoothstep(SX_SW_EXP_HALF - 0.01, SX_SW_EXP_HALF + 0.01 + fw, adx)) * far_j;
            if (plate > 0.01) {
                let teeth_k = wx_keep(0.05, fw);
                var tooth = sin(kd * 6.2831853 / 0.14) * 0.018 * teeth_k;
// sf:STRUCTURE_WEATHER&PROCEDURAL_AA+
                tooth = aa_filtered_sin(kd * (6.2831853 / 0.14), fw * (6.2831853 / 0.14)) * 0.018;
// sf:STRUCTURE_WEATHER+
                let seal_d = abs(dx - tooth);
                let seal = (1.0 - smoothstep(0.020, 0.028 + 0.5 * fw, seal_d)) * plate;
                let steel_wear = 0.78 + 0.28 * st_noise(vec2<f32>(kd * 0.9, along * 0.2));
                let steel_col = vec3<f32>(0.22, 0.23, 0.245) * steel_wear;
                let rust_edge = smoothstep(0.65, 0.95, adx / SX_SW_EXP_HALF) * (0.5 + 0.5 * st_noise(world.xz * 5.0));
                let plate_col = mix(steel_col, steel_col * WX_RUST_TINT, rust_edge * 0.45);
                a = mix(a, plate_col, plate);
                metal = mix(metal, 0.78, plate * (1.0 - seal));
                rough = mix(rough, mix(0.34, 0.56, rust_edge), plate * (1.0 - seal));
                // Central neoprene compression seal groove
                a = mix(a, vec3<f32>(0.022, 0.023, 0.025), seal);
                metal = mix(metal, 0.0, seal);
                rough = mix(rough, 0.74, seal);
                ao = mix(ao, ao * 0.42, seal);
                // Normal lip on armor edges catching low sun
                let lip = wx_band(abs(adx - 0.032), 0.014, fw) * plate * wx_keep(0.03, fw);
                lean = lean + tan * (sign(dx) * 0.35 * lip);
            }
        }
    }

    // 3. Cast-iron bridge drainage scuppers along curb/barrier toe (offset half-pitch from expansion joints).
    if (!in_bore && framed && kd >= 0.0 && kd < 1.15 && dist < 85.0) {
        let far_s = 1.0 - smoothstep(55.0, 85.0, dist);
        let s_along = along + 0.5 * SX_SW_SCUPPER_PITCH;
        let ds_a = sx_dist(s_along, SX_SW_SCUPPER_PITCH);
        let scup_cx = 0.05 + 0.5 * SX_SW_SCUPPER_W;
        let ds_c = abs(kd - scup_cx);
        // Damp silt & iron-oxide drainage halo around scupper inlet
        let halo_r = length(vec2<f32>(ds_a / 1.15, (kd - 0.16) / 0.65));
        let halo = (1.0 - smoothstep(0.25, 1.0, halo_r)) * far_s;
        if (halo > 0.01) {
            a = a * mix(vec3<f32>(1.0), vec3<f32>(0.58, 0.54, 0.49), halo * 0.55);
            rough = mix(rough, 0.48, halo * 0.35);
            dip = max(dip, SP_GUTTER_DIP_M * 1.15 * halo);
        }
        // Cast-iron slotted grate frame
        let in_grate = (1.0 - smoothstep(0.5 * SX_SW_SCUPPER_LEN - 0.01, 0.5 * SX_SW_SCUPPER_LEN + 0.01 + fw, ds_a))
            * (1.0 - smoothstep(0.5 * SX_SW_SCUPPER_W - 0.01, 0.5 * SX_SW_SCUPPER_W + 0.01 + fw, ds_c))
            * far_s;
        if (in_grate > 0.01) {
            let rim = max(
                smoothstep(0.5 * SX_SW_SCUPPER_LEN - 0.04, 0.5 * SX_SW_SCUPPER_LEN - 0.01, ds_a),
                smoothstep(0.5 * SX_SW_SCUPPER_W - 0.035, 0.5 * SX_SW_SCUPPER_W - 0.01, ds_c),
            );
            let bar_p = 0.042;
            let bar_f = abs(fract(s_along / bar_p) - 0.5);
            let slot_k = wx_keep(bar_p, fw);
            var slot = mix(0.45, smoothstep(0.18, 0.30, bar_f), slot_k) * (1.0 - rim);
// sf:STRUCTURE_WEATHER&PROCEDURAL_AA+
            slot = aa_filtered_line(s_along / bar_p, 0.52, fw / bar_p) * (1.0 - rim);
// sf:STRUCTURE_WEATHER+
            let iron_col = mix(vec3<f32>(0.095, 0.09, 0.085), vec3<f32>(0.16, 0.095, 0.065), st_noise(world.xz * 7.0) * 0.55);
            a = mix(a, mix(iron_col, vec3<f32>(0.015, 0.015, 0.016), slot), in_grate);
            metal = mix(metal, mix(0.68, 0.05, slot), in_grate);
            rough = mix(rough, mix(0.46, 0.90, slot), in_grate);
            ao = mix(ao, ao * mix(0.75, 0.24, slot), in_grate);
        }
    }

    // 4. Wet deck scupper & wheel-rut puddle pooling (outdoor decks only).
    if (!in_bore && wet > 0.01) {
        let drain_dip = SP_GUTTER_DIP_M * 0.75 * (1.0 - smoothstep(0.0, 0.85, max(kd, 0.0)));
        dip = max(dip, drain_dip);
        sp_wet_relief(&a, &rough, world.xz, dip, fw, select(select(SP_WET_DARKEN, 1.0, SF_STREET_PBR), SP_CONCRETE_WET_DARKEN, is_concrete_deck));
        rough = mix(rough, min(rough, select(0.30, 0.40, is_concrete_deck)), wet * 0.75);
    }

    (*s).albedo = a;
    (*s).rough = clamp(rough, 0.08, 1.0);
    (*s).metal = clamp(metal, 0.0, 1.0);
    (*s).ao = ao;
    if (any(lean != vec2<f32>(0.0))) {
        sp_lean(s, lean);
    }
}
// sf:end
