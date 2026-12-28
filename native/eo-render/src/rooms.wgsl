// the room behind kit glazing, a port of night-interiors.js
// `nightRoomFn` (night-interiors-v5-shop-returns) for the desktop tier, by day
// (a diffuse albedo the pane takes, lit by what reaches the pane) and by night
// (radiance on the pane's emissive slot). Ported: the room cells (ribbons and
// curtain walls split into rooms and storeys), the lit decision (home, shop
// switch, office storey and bay), the lamp colours, the box (back, sides,
// floor, ceiling) and its hit point, the ceiling fixture and fill, the
// surfaces (home, shop and office palettes), the ceiling fixtures (disc,
// panel grid, troffers and T-bar), the back-wall features (art, bookshelf,
// kitchen, sofa, table-lamp spot), the office workstations, the TV room, the
// daylight terms, curtains, blinds and sheers, the pane cap, the Fresnel
// transmission and the day level and range fade. Not ported: the occupants
// (clay figures and office partitions) and the shop trade fittings (goods
// shelving and gondola, food, garments, studio, flowers counters): a shop
// draws its room shell; with `--shop-light` (stage N2) a kit shop's pane
// draws its shop's own room by trade instead (shop_rooms.wgsl,
// `rm_shop_pane`). The window frame comes from the vertex (rooms.rs).

// 24-room high-detail interior parallax texture array (rooms.rs; Group 0 binding 30,
// reuses kit_sampler; 1x1 stand-in when `--no-room-atlas`).
@group(0) @binding(30) var rm_atlas: texture_2d_array<f32>;
// sf:HYBRID_ROOMS+
// (`--hybrid-rooms`) Secondary Cycles-baked dual interior atlas (rooms.rs; Group 0 binding 33):
//   Layer 2*r + 0 (Q00 Back, Q10 Left, Q01 Right, Q11 Ceil): RG = tangent normal xy, B = roughness, A = Cycles night_lm.
//   Layer 2*r + 1 (Q00 Floor, Q10 Card0, Q01 Card1, Q11 Card2): Floor A = night_lm; Cards A = card_emit.
// 1x1x1 neutral stand-in (128, 128, 255, 0) when `--no-hybrid-rooms` or assets unavailable.
@group(0) @binding(37) var rm_atlas_nrd: texture_2d_array<f32>;
// sf:end

// (`--facade-glass`, `fg_on()`; facade.rs) the rooms behind the glass and the
// pane. INFERRED from office practice and glazing physics:
// an office floor's lease depth from the glass to the core, metres;
const FG_OFFICE_DEPTH: vec2<f32> = vec2<f32>(6.5, 11.0);
// a suspended ceiling's white acoustic tile (reflectance ~0.8);
const FG_OFFICE_CEILING: vec3<f32> = vec3<f32>(0.80, 0.80, 0.78);
// the daylight thrown up onto an office ceiling near the glass (added to the room's 0.38);
const FG_OFFICE_CEILING_DAY: f32 = 0.22;
// by night an office's surfaces by what its downlights give them, against the work plane's: its
// walls and its ceiling (the room's inter-reflection only; ~0.3-0.5 for recessed troffers), and
// the gain that keeps a lit floor's mean as it was (INFERRED from office lighting practice);
const FG_OFFICE_WALL_K: f32 = 0.7;
const FG_OFFICE_CEILING_K: f32 = 0.4;
const FG_OFFICE_FILL: f32 = 1.3;
// an office's troffers by day, against the default's 1.1, and the share of offices with them on;
const FG_TROFFER_DAY: f32 = 0.7;
const FG_OFFICE_LIT: f32 = 0.85;
// the share of office windows with a blind or screen, and of those a dark solar screen (its weave's openness);
const FG_OFFICE_BLINDS: f32 = 0.62;
const FG_SOLAR_SCREENS: f32 = 0.35;
const FG_SCREEN_COL: vec3<f32> = vec3<f32>(0.09, 0.09, 0.10);
const FG_SCREEN_OPEN: f32 = 0.14;
// a pane's tilt out of the wall's plane about each axis, and an insulating
// unit's bow at its edges, radians (~0.8 and ~0.6 degrees at most).
// sf:WINDOW_GLASS-
const FG_TILT: f32 = 0.014;
const FG_BOW: f32 = 0.011;
// sf:end
// sf:WINDOW_GLASS+
// (`--window-glass`) as glazing is set: a pane within about 1/8 in over 5 ft of its neighbours'
// plane (~0.13 degree; glazing tolerances, INFERRED), so a curtain wall reflects its street as
// one picture broken at the joints, not a jumble of pane-sized pieces (at 0.8 degree each pane's
// picture jumped 1-3 m on a facade 50 m away: the canyon's checker); a sealed unit's pillow bow,
// 1-3 mm at the centre of a 1.5 m unit (~0.2 degree at its edges, INFERRED from IGU deflection
// under temperature and barometric change); and a tempered sheet's roller wave, ~0.05 mm over a
// 300 mm period (~0.06 degree; ASTM C1048 allows more, INFERRED).
const FG_TILT: f32 = 0.0022;
const FG_BOW: f32 = 0.0040;
const WG_WAVE_SLOPE: f32 = 0.0011;
const WG_WAVE_M: f32 = 0.30;
// sf:end
// float glass's own roughness, before per-pane variation and the dirt film (weathering.wgsl `wx_glass`).
const FG_ROUGH: f32 = 0.04;
// per-pane roughness and tint variation set by `rm_pane_normal` (`--facade-glass`):
// x = pane roughness, y = signed float-glass hue shift (-1..1).
var<private> fg_pane_var: vec2<f32> = vec2<f32>(0.04, 0.0);
// how much of the kit glass's colour (hue only) the room and its light take through the pane.
const FG_GLASS_TINT: f32 = 0.25;
// sf:WINDOW_GLASS+
// (`--window-glass`) the film on old glass: city grime, rain-carried dust held along the bottom rail
// and the corners, faint run-off streaks from the head, some panes cleaned lately. Its share (0..1)
// at the fragment, set by `rm_pane_normal` and `rm_blender_pane_normal`; look_light.wgsl takes up
// to WG_FILM_REFL of the pane's reflection off by it (a dirty pane is a hazier, weaker mirror) and
// the room's pane adds the light the film scatters (WG_FILM_ALBEDO, a few per cent diffuse for a
// dust film, INFERRED from soiled-glazing haze measurements of 2-10 %).
var<private> wg_dirt: f32 = 0.0;
// sf:WINDOW_GLASS&PANE_WEATHER+
// what the rain on the pane leaves of it (pane_weather.wgsl)
var<private> wg_wash: f32 = 1.0;
// sf:WINDOW_GLASS+
// 1 on a home's window: the city's flats and houses keep their single-glazed sashes (two faces,
// ~8 % at normal incidence, not a sealed unit's four); look_light.wgsl weighs its reflection so.
var<private> wg_single: f32 = 0.0;
const WG_FILM_REFL: f32 = 0.42;
const WG_FILM_ALBEDO: f32 = 0.055;

fn wg_vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = fract(sin(dot(i, vec2<f32>(127.1, 311.7))) * 43758.5453);
    let b = fract(sin(dot(i + vec2<f32>(1.0, 0.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
    let c = fract(sin(dot(i + vec2<f32>(0.0, 1.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
    let d = fract(sin(dot(i + vec2<f32>(1.0, 1.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// the film's share at `a` (m along the facade) and `y` (m up) on a pane cell's `q` (0..1 across,
// 0..1 up) of `cs` metres, the pane's roll `h`, the building's wear `wear`, a pixel's footprint `fp` (m)
fn wg_film(a: f32, y: f32, q: vec2<f32>, cs: vec2<f32>, h: f32, wear: f32, fp: f32) -> f32 {
    let uv = vec2<f32>(a, y);
    let blot = wg_vnoise(uv * 1.6 + h * 37.0) * 0.6 + wg_vnoise(uv * 4.1 + h * 11.0) * 0.4;
    let foot = 1.0 - rm_ss(0.0, min(0.28, 0.45 / max(cs.y, 0.3)), q.y);
    let rim_m = min(min(q.x, 1.0 - q.x) * cs.x, min(q.y, 1.0 - q.y) * cs.y);
    let rim = 1.0 - rm_ss(0.0, 0.07, rim_m);
    let streak = rm_filtered(wg_vnoise(vec2<f32>(a * 7.0, y * 0.55) + h * 5.0), 0.5, fp, 0.14) * rm_ss(0.25, 1.0, q.y);
    let cleaned = select(1.0, 0.35, fract(h * 7.31) < 0.18);
    let dirt = ((0.22 + 0.78 * wear) * (0.30 + 0.70 * blot) + 0.38 * foot + 0.22 * rim + 0.16 * streak) * cleaned;
// sf:WINDOW_GLASS&PANE_WEATHER+
    return clamp(dirt, 0.0, 1.0) * wg_wash;
// sf:WINDOW_GLASS&!PANE_WEATHER+
    return clamp(dirt, 0.0, 1.0);
// sf:WINDOW_GLASS+
}
// sf:end
// sf:WINDOW_GLASS&WINDOW_SUNLIGHT+
// (`--window-glass`) the radiance the film (`wg_dirt`) scatters: the sky and the sun on the pane
// (`rm_ws_begin_pane`'s), diffusely, and the sun's forward scatter when it grazes the glass
fn wg_film_light(n: vec3<f32>) -> vec3<f32> {
    let cos_sun = max(rm_ws_sun_in.z, 0.0);
    let e = rm_ws_sky_irr + look.key.xyz * (rm_ws_sun_vis * cos_sun);
    return e * (wg_dirt * WG_FILM_ALBEDO / LK_PI);
}
// sf:end
// (`--facade-glass`) a lit room's lamp by its colour temperature, seen by an
// eye adapted to the street's 3000 K lamps and the lit rooms round it (white
// at FG_NIGHT_WHITE_K): homes mostly warm (2300-3400 K, incandescent and warm
// LED), some cool LED (3800-4500 K) and a few daylight tubes (5000-6200 K);
// offices 3400-4300 K. INFERRED shares: most lamps sold for homes are warm
// (2700-3000 K), so a street's lit rooms read amber with a cool one here and
// there (at 22 % and 8 % a street's rooms read grey and cold).
const FG_NIGHT_WHITE_K: f32 = 4300.0;
const FG_HOME_COOL_SHARE: f32 = 0.12;
const FG_HOME_COLD_SHARE: f32 = 0.03;
// glass at the packing's limit (a ribbon or curtain wall): its 1.5 m mullion
// module (rooms of two or three modules, by building), the storeys' vision
// glass from the floor to the ceiling and the opaque spandrel over it to the
// next floor, and their mullions' width (m).
const FG_MODULE_M: f32 = 1.5;
const FG_SILL_M: f32 = 0.85;
const FG_VISION_M: f32 = 2.8;
const FG_MULLION_W: f32 = 0.07;
const FG_PANEL: vec3<f32> = vec3<f32>(0.045, 0.05, 0.055);

fn fg_srgb(c: f32) -> f32 {
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

// a black body's colour (linear, its brightest channel 1; the same fit as rooms.rs `kelvin_to_linear`).
fn fg_kelvin(kelvin: f32) -> vec3<f32> {
    let t = kelvin / 100.0;
    var r = 1.0;
    var g = 0.0;
    if (t <= 66.0) {
        g = clamp((99.4708025861 * log(t) - 161.1195681661) / 255.0, 0.0, 1.0);
    } else {
        r = clamp(329.698727446 * pow(t - 60.0, -0.1332047592) / 255.0, 0.0, 1.0);
        g = clamp(288.1221695283 * pow(t - 60.0, -0.0755148492) / 255.0, 0.0, 1.0);
    }
    var b = 1.0;
    if (t <= 19.0) {
        b = 0.0;
    } else if (t < 66.0) {
        b = clamp((138.5177312231 * log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0);
    }
    let c = vec3<f32>(fg_srgb(r), fg_srgb(g), fg_srgb(b));
    return c / max(c.r, max(c.g, c.b));
}

// a lamp at `kelvin` as the night-adapted eye sees it (FG_NIGHT_WHITE_K white), its brightest channel 1.
fn fg_lamp(kelvin: f32) -> vec3<f32> {
    let c = fg_kelvin(kelvin) / fg_kelvin(FG_NIGHT_WHITE_K);
    return c / max(c.r, max(c.g, c.b)) * (1.0 - look.sources.x); // a lamp: out with the lights
}

// (`--steady-rooms`) A draw in [0, 1) from two whole numbers. The sine draws below turn over with the
// last bit of their argument, and that bit depends on how a shader was compiled: a window showed one
// room in the general shader and another in the same shader with its settings built in.
fn rm_draw(a: i32, b: i32) -> f32 {
    var h = (bitcast<u32>(a) * 0x9E3779B9u) ^ (bitcast<u32>(b) * 0x85EBCA6Bu);
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    h ^= h >> 16u;
    return f32(h >> 8u) / 16777216.0;
}

// A draw's step of 4,096, to draw again from it.
fn rm_step(draw: f32) -> i32 {
    return i32(round(draw * 4096.0));
}

// The seed of the cell `c` (whole numbers).
fn rm_cell_draw(c: vec3<f32>) -> f32 {
    let i = vec3<i32>(c);
    return rm_draw(i.x * 7919 + i.y, i.z);
}

// The seed of a window whose lower corner lies in the half-metre cell `c`.
fn rm_pane_seed(c: vec3<f32>) -> f32 {
    if (RM_STEADY) {
        return rm_cell_draw(c);
    }
    return fract(sin(fract(c.x * 0.1031 + c.y * 0.11369 + c.z * 0.13787) * 311.7) * 43758.5453);
}

// A pane's own draw, from its cell's key.
fn rm_pane_draw(key: vec3<f32>) -> f32 {
    if (RM_STEADY) {
        return rm_cell_draw(round(key * 100.0));
    }
    return fract(sin(dot(key, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
}

// The tenant runs along floor `fl` of a facade plane: a run's room cells (3 to 7), and run `n`'s seed.
fn rm_run_cells(plane_hash: f32, fl: f32) -> f32 {
    if (RM_STEADY) {
        return 3.0 + floor(5.0 * rm_draw(rm_step(plane_hash) * 1031 + i32(fl), 91));
    }
    return 3.0 + floor(5.0 * fract(sin(plane_hash * 91.7 + fl * 12.9898) * 43758.5453));
}

fn rm_run_draw(plane_hash: f32, fl: f32, n: f32) -> f32 {
    if (RM_STEADY) {
        return rm_draw(rm_step(plane_hash) * 1031 + i32(fl), 1000 + i32(n));
    }
    return fract(sin(plane_hash * 37.1 + fl * 78.233 + n * 4.719) * 43758.5453);
}

fn rm_h(seed: f32, salt: f32) -> f32 {
    if (RM_STEADY) {
        return rm_draw(rm_step(seed), i32(round(salt * 64.0)));
    }
    return fract(sin(seed * 91.3458 + salt * 17.1373) * 43758.5453);
}

fn rm_ss(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn rm_filtered(pattern: f32, mean: f32, footprint: f32, period: f32) -> f32 {
    return mix(pattern, mean, rm_ss(period * 0.25, period, footprint));
}

// The share of a pixel that is the gap between a blind's slats: `slat` runs 0..1 over a slat and its gap, the
// gap from `lo`..`hi` to 1. `fp` the pixel and `period` the slats' pitch, metres.
// sf:EVEN_SLATS-
fn rm_slats(lo: f32, hi: f32, mean: f32, slat: f32, fp: f32, period: f32) -> f32 {
    return rm_filtered(rm_ss(lo, hi, slat), mean, fp, period);
}
// sf:EVEN_SLATS+
// (`--even-slats`, room_pixels.rs) the gap's share of the pixel, not whether the pixel's middle is in it
fn rm_slats(lo: f32, hi: f32, mean: f32, slat: f32, fp: f32, period: f32) -> f32 {
    let open = 1.0 - 0.5 * (lo + hi);
    let px = fp / period;
    // one pixel wide on slats of five pixels and more, two on slats of 2.5 and less: none are left at two
    return rm_pulse(slat + open, open, max(px * (1.0 + rm_ss(0.2, 0.4, px)), hi - lo));
}
// sf:end

fn rm_filtered3(pattern: vec3<f32>, mean: vec3<f32>, footprint: f32, period: f32) -> vec3<f32> {
    return mix(pattern, mean, rm_ss(period * 0.25, period, footprint));
}

// ---- 24-Room High-Detail Interior Parallax Texture Array (`--room-atlas`) ----
// Packing (rooms.rs `atlas`):
//   Rooms 0..8   Commercial / Office suites
//   Rooms 8..16  SF Residential (Victorian, Edwardian, apartments)
//   Rooms 16..18 Grand ground-floor Tower Lobbies (marble / walnut-slat)
//   Rooms 18..24 Ground-floor Retail Storefronts (cafe, bookstore, gallery, boutique, market, bar)
//   Layer 2*r + 0: Q00 Back wall, Q10 Side wall, Q01 Ceiling, Q11 Floor (RGB albedo*AO, A self-emissive)
//   Layer 2*r + 1: Q00 Mid-depth card (RGB albedo, A opacity), Q10 Mid-depth emissive,
//                  Q01 Back night lightmap, Q11 Side night lightmap.
fn rm_atlas_active() -> bool {
    return RM_ATLAS && (fg_on() || RM_ATLAS_FORCE) && textureDimensions(rm_atlas).x > 1u;
}

// Sample one 256x256 quadrant of a 512x512 atlas layer with half-texel border clamp
// so bilinear/trilinear filtering never bleeds across adjacent quadrants.
fn rm_atlas_quad(layer: i32, qx: f32, qy: f32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    let l = clamp(lod, 0.0, 4.5);
    let pad = exp2(l) / 512.0;
    let u = qx * 0.5 + clamp(uv.x, pad, 1.0 - pad) * 0.5;
    let v = qy * 0.5 + clamp(uv.y, pad, 1.0 - pad) * 0.5;
    return textureSampleLevel(rm_atlas, kit_sampler, vec2<f32>(u, v), layer, l);
}

// (`--pane-reflectance`, rooms.rs `pane_igu_reflectance`) a clear insulating unit's reflectance
// from outside: each surface by Schlick on the glass's own F0 (n 1.52), each lite with the light
// that goes back and forth inside it (`RM_PANE_TAU2`, from the lite's Tv 0.89), then the two lites.
fn rm_pane_igu(cos_v: f32) -> f32 {
    let r = glass_schlick(RM_PANE_F0, clamp(cos_v, 0.0, 1.0), 5.0);
    let den = max(1.0 - r * r * RM_PANE_TAU2, 1e-4);
    let rl = r + r * (1.0 - r) * (1.0 - r) * RM_PANE_TAU2 / den;
    let tl = (1.0 - r) * (1.0 - r) * sqrt(RM_PANE_TAU2) / den;
    return rl + tl * tl * rl / max(1.0 - rl * rl, 1e-4);
}

// (`--pane-reflectance`) a clear, uncoated kit pane: a home's or a shop's room (1, 2), no metal
// coat, and a clear Tv or none (`glass-clear`, `glass-door`, `glass-shop*`).
fn rm_pane_clear(flags: u32, metal: f32, room: u32) -> bool {
    let tv = f32((flags >> RM_PANE_TV_SHIFT) & 15u) / 15.0;
    return (room == 1u || room == 2u) && metal < 0.35 && (tv == 0.0 || tv >= RM_PANE_CLEAR_TV);
}

// Physical double-pane dielectric Fresnel reflectance (two air-glass interfaces, n=1.5).
fn rm_double_fresnel(cos_t: f32) -> f32 {
    let f1 = glass_schlick(0.04, clamp(cos_t, 0.0, 1.0), 5.0);
    return clamp(f1 + (1.0 - f1) * (1.0 - f1) * f1 / max(1.0 - f1 * f1, 0.02), 0.075, 1.0);
}

// Natural architectural interior color temperature: under `SF_AAA_DETAIL`, delivers wide
// photoreal Kelvin & chromatic diversity across SF offices (5600-6600 K ice-white/cyan LED,
// 4200-4800 K corporate white, 2800-3200 K warm executive suites), residential homes
// (2300-2700 K golden lamps, 3200 K warm cream, 5500 K cool kitchens, cool-blue TV rooms),
// tower lobbies (grand warm gold vs cool glass-tower), and retail storefronts.
// a room's lamp: its colour, and nothing with the lights out (`lights_out`)
fn rm_atlas_lamp_tint(seed: f32, office: f32, shop: f32, lobby: bool) -> vec3<f32> {
    return rm_lamp_hue(seed, office, shop, lobby) * (1.0 - look.sources.x);
}
fn rm_lamp_hue(seed: f32, office: f32, shop: f32, lobby: bool) -> vec3<f32> {
    let roll = rm_h(seed, 54.0);
    let sub = rm_h(seed, 55.0);
// sf:WINDOW_GLASS+
    // (`--window-glass`) lamps by use as the street sees them (FG_NIGHT_WHITE_K white): homes
    // 2700-3000 K incandescent and warm LED mostly, some 3500 K, a few 4000 K kitchens; offices
    // 3500-4000 K fluorescent and LED panels with warm 3000 K suites; shops and lobbies 3000-3500 K
    // (IES Lighting Handbook 10th ed. practice by use, INFERRED shares), never the saturated
    // emerald, coral or sapphire panels a lamp does not make.
    var wg_k = mix(2700.0, 3000.0, sub);
    if (lobby) {
        wg_k = select(mix(3500.0, 4000.0, sub), mix(2800.0, 3100.0, sub), roll < 0.6);
    } else if (shop > 0.5) {
        wg_k = select(select(mix(3800.0, 4100.0, sub), mix(3300.0, 3600.0, sub), roll < 0.85), mix(2900.0, 3100.0, sub), roll < 0.55);
    } else if (office > 0.5) {
        wg_k = select(select(mix(4000.0, 4300.0, sub), mix(2900.0, 3200.0, sub), roll < 0.90), mix(3500.0, 4000.0, sub), roll < 0.70);
    } else {
        wg_k = select(select(mix(3900.0, 4200.0, sub), mix(3300.0, 3600.0, sub), roll < 0.88), mix(2650.0, 3000.0, sub), roll < 0.62);
    }
// sf:HYBRID_ROOMS&WINDOW_GLASS&WINDOW_HABITS+
    // (`--window-habits`) homes by the counted spread
    if (!lobby && shop <= 0.5 && office <= 0.5) { wg_k = wh_home_kelvin(roll, sub); }
// sf:WINDOW_GLASS+
    return mix(vec3<f32>(1.0), fg_lamp(wg_k), 0.88);
// sf:end
// sf:WINDOW_GLASS-
    if (SF_AAA_DETAIL) {
        if (lobby) {
            if (roll < 0.56) {
                return mix(vec3<f32>(1.0, 0.72, 0.36), vec3<f32>(1.0, 0.83, 0.54), sub);
            }
            return mix(vec3<f32>(0.80, 0.92, 1.0), vec3<f32>(0.92, 0.96, 1.0), sub);
        }
        if (shop > 0.5) {
            if (roll < 0.30) {
                return mix(vec3<f32>(1.0, 0.68, 0.30), vec3<f32>(1.0, 0.80, 0.46), sub); // warm cafe / bakery
            } else if (roll < 0.56) {
                return mix(vec3<f32>(0.72, 0.95, 1.0), vec3<f32>(0.84, 0.96, 1.0), sub); // crisp cool pharmacy / market
            } else if (roll < 0.74) {
                return mix(vec3<f32>(0.48, 0.95, 0.78), vec3<f32>(0.62, 0.92, 0.96), sub); // emerald-teal bar / boutique
            } else if (roll < 0.88) {
                return mix(vec3<f32>(1.0, 0.54, 0.40), vec3<f32>(1.0, 0.66, 0.52), sub); // warm coral-ruby restaurant / lounge
            }
            return vec3<f32>(0.96, 0.97, 1.0); // clean gallery white
        }
        if (office > 0.5) {
            if (roll < 0.40) {
                return mix(vec3<f32>(0.68, 0.86, 1.0), vec3<f32>(0.80, 0.92, 1.0), sub); // 5600-6600 K crisp ice-white LED
            } else if (roll < 0.70) {
                return mix(vec3<f32>(0.94, 0.97, 1.0), vec3<f32>(0.88, 0.95, 0.98), sub); // 4200-4800 K clean white
            } else if (roll < 0.88) {
                return mix(vec3<f32>(1.0, 0.74, 0.42), vec3<f32>(1.0, 0.84, 0.56), sub); // 2800-3200 K warm architectural suite
            }
            return mix(vec3<f32>(0.50, 0.82, 1.0), vec3<f32>(0.60, 0.90, 0.98), sub); // cool cyan tech / monitor floor
        }
        // SF Residential: golden living lamps + cozy cream + crisp cool-white kitchens + cool-blue TV rooms
        if (roll < 0.44) {
            return mix(vec3<f32>(1.0, 0.52, 0.16), vec3<f32>(1.0, 0.66, 0.28), sub); // 2200-2550 K rich amber lamp
        } else if (roll < 0.68) {
            return mix(vec3<f32>(1.0, 0.78, 0.48), vec3<f32>(1.0, 0.88, 0.66), sub); // 2900-3400 K warm soft white
        } else if (roll < 0.86) {
            return mix(vec3<f32>(0.64, 0.86, 1.0), vec3<f32>(0.78, 0.92, 1.0), sub); // 5400-6400 K crisp cool kitchen / study
        }
        return mix(vec3<f32>(0.34, 0.66, 1.0), vec3<f32>(0.48, 0.78, 1.0), sub); // cool sapphire-cyan TV / monitor glow
    }
    if (lobby) {
        return mix(vec3<f32>(1.0, 0.87, 0.68), vec3<f32>(1.0, 0.92, 0.78), roll);
    }
    if (shop > 0.5) {
        return mix(vec3<f32>(1.0, 0.86, 0.66), vec3<f32>(1.0, 0.94, 0.84), roll);
    }
    if (office > 0.5) {
        // Office suites: architectural 3300 K warm LED to 4500 K neutral daylight LED
        let k = mix(3300.0, 4500.0, roll);
        return mix(vec3<f32>(1.0), fg_lamp(k), 0.58);
    }
    // Residential: mostly cozy 2700-3250 K incandescent/warm LED, occasional 4100 K neutral study/kitchen
    let k = select(mix(2700.0, 3300.0, sub), mix(3800.0, 4400.0, sub), roll > 0.84);
    return mix(vec3<f32>(1.0), fg_lamp(k), 0.68);
// sf:end
}

// (`SF_AAA_DETAIL`) Ray-marched 3D recessed architectural window reveal (jambs, head soffit, sloped sill)
// & exact directional sun self-shadow across recessed glazing and interior blinds.
struct RmReveal {
    hit: bool,
    albedo: vec3<f32>,
    normal: vec3<f32>,
    sun_vis: f32,
    local_glass: vec2<f32>,
};

var<private> rm_reveal_hit: bool = false;
var<private> rm_reveal_n: vec3<f32>;
var<private> rm_reveal_alb: vec3<f32>;
var<private> rm_reveal_sun: f32 = 1.0;
// (`SF_AAA_DETAIL`) Divided-light wood sash / meeting-rail mask on residential kit panes (0..1).
var<private> rm_sash_cov: f32 = 0.0;
// (`--window-daylight`, rooms.rs `RoomFixes::window_daylight`) a home's pane: the share of this pixel
// its curtain, blind or sheer covers (0 bare), whether the pane is a home's, and a near (Tier A)
// pane's call, which leaves the Tier B sash bars out (the kit's frames are the near window's).
var<private> rm_cov_share: f32 = 0.0;
var<private> rm_ws_home: bool = false;
var<private> rm_sash_off: bool = false;

// (`--real-windows`) What the pane's glass is (glass_types.rs, `Look.lx` rows from RW_GT_ROW): chosen by what the
// building is and by its glass, then by the building between the kind's two products.
const RW_GT_ROW: u32 = 71u;
const RW_GT_HOME: u32 = 0u;
const RW_GT_SHOP: u32 = 1u;
const RW_GT_MARKET: u32 = 2u;
const RW_GT_OFFICE: u32 = 3u;
const RW_GT_TINTED: u32 = 4u;
const RW_GT_MIRROR: u32 = 5u;
const RW_GLASS_SETS: u32 = 255u;
struct RwGlass {
    tv: f32,      // the daylight it lets through
    f0: f32,      // each of its two faces' reflectance (`glass_igu` gives back the whole)
    inside: f32,  // what it passes of the light it does not reflect
    dirt: f32,
    tint: vec3<f32>,
    refl: f32,    // what the whole pane mirrors
};
// How a pane changes with the angle it is seen from: past about 50 degrees it lets less through and
// mirrors more, a double or coated one sooner than one sheet. The published curves of building energy
// models (EnergyPlus engineering reference, window module, "Determine angular performance"), against the
// pane seen head-on, in powers 1-4 of the angle's cosine: one clear sheet (A), two clear (E), a coated
// pane over a clear one (F 3 mm, H 6 mm), a tinted one over a clear one (I).
const RW_TA: vec4<f32> = vec4<f32>(3.36, -3.85, 1.49, 0.01);
const RW_RA: vec4<f32> = vec4<f32>(-0.70, 2.57, -3.20, 1.33);
const RW_TE: vec4<f32> = vec4<f32>(1.51, 2.49, -5.87, 2.88);
const RW_RE: vec4<f32> = vec4<f32>(-1.57, 5.60, -6.82, 2.80);
const RW_TF: vec4<f32> = vec4<f32>(1.21, 3.14, -6.37, 3.03);
const RW_RF: vec4<f32> = vec4<f32>(-3.15, 10.98, -13.14, 5.32);
const RW_TH: vec4<f32> = vec4<f32>(0.98, 3.83, -7.13, 3.33);
const RW_RH: vec4<f32> = vec4<f32>(-3.39, 11.70, -13.94, 5.64);
const RW_TI: vec4<f32> = vec4<f32>(0.79, 3.93, -6.86, 3.15);
const RW_RI: vec4<f32> = vec4<f32>(-4.06, 13.55, -15.74, 6.27);
// what this fragment's pane mirrors at its angle (look_light.wgsl), 0 where the pane is not one of the table's
var<private> rw_pane_r: f32 = 0.0;
// the glass share a room's light was already given on its way out (`rm_ws_day_rad`), and the light
// the pane's film scatters, which no glass dims
var<private> rw_tv_used: f32 = 0.6232;

// (`--real-windows`) A lit home by night: its lamps as sources, not one level over the whole room.
const RW_LAMP_MEAN: f32 = 0.5; // the room's mean, as the baked rooms had it
struct RwLamps {
    a: vec4<f32>,    // the main lamp: place, share of the room's lumens
    b: vec4<f32>,    // a ceiling fitting: place, share
    a_down: bool,    // the main lamp is a ceiling fitting or pendant too
    lo: vec3<f32>,   // the room's box
    hi: vec3<f32>,
};

// a source's light at `p`, over the room's mean. A room's surfaces get flux / (area (1 - R)) on
// average, so a lamp's inverse square falloff is scaled by that and adds no light of its own.
fn rw_lamp_at(l: RwLamps, lamp: vec4<f32>, down: bool, p: vec3<f32>, n: vec3<f32>) -> f32 {
    if (lamp.w <= 0.0) { return 0.0; }
    let box = l.hi - l.lo;
    let area = 2.0 * (box.x * box.y + box.y * box.z + box.z * box.x);
    let to = lamp.xyz - p;
    let d2 = max(dot(to, to), 0.06);
    let w = to * inverseSqrt(d2);
    // a fabric shade is open at both ends: 70 % leaves in the two cones, 30 % through its side
    let shade = mix(0.4, 2.8, rm_ss(0.62, 0.82, abs(w.y)));
    // an opal ceiling fitting: Lambert, downward
    let fitting = 4.0 * max(w.y, 0.0);
    return lamp.w * max(dot(n, w), 0.0) * select(shade, fitting, down) * area * (1.0 - RW_ROOM_R) / (4.0 * LK_PI * d2);
}

// the bounced light at `p` over the room's mean: less of it where two surfaces meet
fn rw_corner(l: RwLamps, p: vec3<f32>, n: vec3<f32>) -> f32 {
    let d = max(min(p - l.lo, l.hi - p), vec3<f32>(0.0));
    let k = vec3<f32>(1.0) - (vec3<f32>(1.0) - abs(n)) * 0.5 * exp(-d * 2.6);
    return RW_ROOM_R * k.x * k.y * k.z;
}

// hung cloth: pleats of uneven width that lean a little down their drop, dark in the folds (mean 0.8)
fn rw_pleat(q: vec2<f32>, seed: f32, fp: f32) -> f32 {
    let x = q.x + 0.035 * sin(q.y * 1.7 + seed * 41.0) + 0.05 * sin(q.x * 5.3 + seed * 19.0);
    let a = abs(sin(x * 21.0 + seed * 37.0));
    let fine = rm_filtered(a, 0.637, fp, 0.15);
    return 0.42 + 0.6 * fine;
}

// a home's paint and fabric: the atlas's hues held to what most rooms wear (ESTIMATE: about nine
// homes in ten have white, cream or grey walls), its texture and contrast kept
fn rw_home_paint(c: vec3<f32>, keep: f32) -> vec3<f32> {
    let lum = max(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let plain = vec3<f32>(1.03, 0.995, 0.93) * pow(lum, mix(0.62, 1.0, keep));
    return mix(plain, c, keep);
}

var<private> rw_film_rad: vec3<f32> = vec3<f32>(0.0);

fn rw_glass_kind(flags: u32, room: u32, office: bool) -> u32 {
    let tv = (flags >> RM_PANE_TV_SHIFT) & 15u;
    if (room == 2u) { return RW_GT_SHOP; }
    if (tv != 0u && tv <= 4u) { return RW_GT_MIRROR; }
    if (tv != 0u && tv <= 6u) { return RW_GT_TINTED; }
    return select(RW_GT_HOME, RW_GT_OFFICE, office || room == 3u || (tv != 0u && tv <= 10u));
}

// Which set of glass the building has (glass_settings.rs), 0: everyone's. `fa_ages` holds the buildings'
// own rows, then the set numbers, four a row and the last building's first, then the sets.
fn rw_glass_set(group: u32) -> u32 {
    let rows = arrayLength(&fa_ages) - TW_ROWS;
    let own = rows - min(rows, RW_GLASS_SETS * 12u); // the buildings' rows, and a quarter as many of numbers
    if (group >= (own * 4u) / 5u) { return 0u; }
    return u32(fa_ages[own - 1u - group / 4u][group % 4u]);
}

fn rw_glass(kind: u32, group: u32) -> RwGlass {
    var p = look.lx[RW_GT_ROW + 2u * kind];
    var q = look.lx[RW_GT_ROW + 2u * kind + 1u];
    let glass_set = rw_glass_set(group);
    if (glass_set != 0u) {
        let row = arrayLength(&fa_ages) - TW_ROWS - (RW_GLASS_SETS + 1u - glass_set) * 12u + 2u * kind;
        p = fa_ages[row];
        q = fa_ages[row + 1u];
    }
    let t = fract(f32(group % 4096u) * 0.6180339 + 0.31);
    let refl = mix(p.z, p.w, t);
    var g: RwGlass;
    g.tv = mix(p.x, p.y, t);
    g.f0 = refl / (2.0 - refl);
    g.inside = min(g.tv / (1.0 - refl), 1.0);
    g.dirt = q.x;
    g.tint = q.yzw;
    g.refl = refl;
    return g;
}

// the pane as seen at `cos_v` to its normal (RW_TA..): `refl`, and `inside` for what it does not reflect
fn rw_glass_at(kind: u32, group: u32, cos_v: f32) -> RwGlass {
    var g = rw_glass(kind, group);
    let t = fract(f32(group % 4096u) * 0.6180339 + 0.31);
    var kt = RW_TA;
    var kr = RW_RA;
    if (kind == RW_GT_HOME || kind == RW_GT_SHOP) {
        kt = mix(RW_TA, RW_TE, t); // the table's two products: one sheet, then a double pane
        kr = mix(RW_RA, RW_RE, t);
    } else if (kind == RW_GT_OFFICE) {
        kt = mix(RW_TF, RW_TH, t);
        kr = mix(RW_RF, RW_RH, t);
    } else if (kind == RW_GT_TINTED) {
        kt = RW_TI;
        kr = RW_RI;
    } else if (kind == RW_GT_MIRROR) {
        kt = RW_TH;
        kr = RW_RH;
    }
    let c = clamp(cos_v, 0.02, 1.0);
    let p = vec4<f32>(c, c * c, c * c * c, c * c * c * c);
    let pass_k = dot(kt, p);
    let rise = clamp(1.0 + dot(kr, p) - pass_k, 0.0, 1.0);
    g.refl = g.refl + (1.0 - g.refl) * rise;
    g.inside = clamp(g.tv * pass_k / (dot(kt, vec4<f32>(1.0)) * max(1.0 - g.refl, 1e-3)), 0.0, 1.0);
    return g;
}
// sf:WINDOW_SUNLIGHT+
// (`--window-sunlight`) Real sunlight beam projection & interior daylight bounce state.
var<private> rm_ws_sun_vis: f32 = 0.0;
var<private> rm_ws_sun_in: vec3<f32> = vec3<f32>(0.0);
var<private> rm_ws_sky_irr: vec3<f32> = vec3<f32>(0.0);
var<private> rm_ws_day_rad: vec3<f32> = vec3<f32>(0.0);
var<private> rm_ws_active: bool = false;
var<private> rm_ws_f0: f32 = 0.077;

/// (`--window-sunlight`) Initializes room-local sun direction & sky irradiance entering the window
/// opening for outward normal `n` and horizontal tangent `tangent` at world position `pos`.
fn rm_ws_begin_pane(pos: vec3<f32>, n: vec3<f32>, tangent: vec3<f32>) {
    let l_sun = look.key_dir.xyz;
    rm_ws_sun_in = vec3<f32>(-dot(l_sun, tangent), -l_sun.y, dot(l_sun, n));
    let ws_day = rm_ss(-0.04, 0.08, look.sun.y);
    let env_i_w = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
    var sky_e = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 0.5 * n.y + 0.5) + look.ambient.xyz + lk_sh(n) * env_i_w;
    if (amb_on()) {
        sky_e = amb_irradiance(amb_sample(pos, n), n, lk_sh(n) * env_i_w);
    }
    rm_ws_sky_irr = max(sky_e, vec3<f32>(0.0)) * ws_day;
    rm_ws_day_rad = vec3<f32>(0.0);
    rm_ws_f0 = 0.082;
// sf:HYBRID_ROOMS&WINDOW_SUNLIGHT&COVERING_RELIEF+
    rm_ws_n = n;
// sf:WINDOW_SUNLIGHT+
}
// sf:HYBRID_ROOMS&WINDOW_SUNLIGHT&COVERING_RELIEF+

var<private> rm_ws_n: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);

// (`--covering-relief`) The light on cloth behind the pane that leans `a` radians to the sky, over what it
// gets hanging straight: the open sky's and the ground's light by direction, and the sun's.
fn rm_leaning(a: f32) -> f32 {
    let env_i_w = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
    var e: array<f32, 2>;
    for (var k = 0; k < 2; k++) {
        let m = normalize(rm_ws_n + vec3<f32>(0.0, f32(k) * tan(a), 0.0));
        e[k] = lk_luma(max(mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 0.5 * m.y + 0.5) + look.ambient.xyz + lk_sh(m) * env_i_w, vec3<f32>(0.0)));
    }
    let sky = lk_luma(rm_ws_sky_irr);
    let sun = lk_luma(look.key.xyz) * rm_ws_sun_vis;
    let leant = sky * e[1] / max(e[0], 1e-6) + sun * max(cos(a) * rm_ws_sun_in.z - sin(a) * rm_ws_sun_in.y, 0.0);
    return leant / max(sky + sun * max(rm_ws_sun_in.z, 0.0), 1e-6);
}

// (`--covering-relief`) How a shade is made: which way its cloth leans at a point, and where it ends.
struct WhShade {
    lean: f32,        // the cloth's tilt to either side of upright, radians; 0 flat
    up: f32,          // the share of the point that leans to the sky, the rest leans to the ground
    side: f32,        // the light gap at either jamb, metres
};

// The shade of the window `key`, at `y` metres under its head and `end` its lower edge there; `fp` the
// pixel, metres. Kinds by the survey's installed shares (window_habits.rs `SHADES`).
fn wh_shade(key: u32, y: f32, end: f32, fp: f32) -> WhShade {
    var s: WhShade;
    s.side = WH_SIDE.y;
    let roll = bh_r(key, 108u);
    if (roll < WH_SHADES_OF.y) {
        // cells, or single pleats: cloth that leans out and back in once a pitch
        let size = min(u32(bh_r(key, 109u) * 4.0), 3u);
        let pitch = select(WH_PLEAT, WH_CELLS[size], roll < WH_SHADES_OF.x);
        s.lean = WH_LEAN.x;
        s.up = rm_filtered(0.5 + 0.5 * sin(6.2831853 * y / pitch), 0.5, fp, pitch);
    } else if (roll < WH_SHADES_OF.z) {
        s.side = WH_SIDE.x; // a roller's flat cloth
    } else {
        // Roman folds, each hung from the one above it
        s.lean = WH_LEAN.y;
        s.up = rm_filtered(1.0 - fract(y / WH_ROMAN), 0.5, fp, WH_ROMAN);
    }
    // the bar at its lower edge, round
    let bar = (end - y) / WH_BAR;
    let on_bar = rm_ss(-0.5 * fp, 0.5 * fp, WH_BAR - (end - y));
    s.up = mix(s.up, clamp(bar, 0.0, 1.0), on_bar);
    s.lean = mix(s.lean, WH_LEAN.x, on_bar);
    return s;
}
// sf:WINDOW_SUNLIGHT+

// ---- (`--real-windows`, rooms.rs `RoomFixes::real_windows`) a room by day, in real light units ----
// The light in a room is what its window lets in, plus its lamps, both against the same sun:
//  * the window seen from a point of the room, a uniform patch of the facade's light: the form
//    factor of its area at that distance (a disk of equal area), not a floor of 5 %;
//  * what comes in, spread over the room by its surfaces: the integrating-sphere relation,
//    E = flux x R / (A (1 - R)), R the mean reflectance of the room's surfaces;
//  * the lamps in lux and cd/m2 through the daylight's own scale (RW_DAY_UNITS).
// 1 where the glass runs on past the room's own cell (a curtain wall or a ribbon), 0 a window in a wall.
var<private> rw_strip: f32 = 0.0;

fn rw_room_light(p: vec3<f32>, n_in: vec3<f32>, W: f32, H: f32, depth: f32, open_share: f32, tv: f32, office: bool) -> vec3<f32> {
    let to_win = vec3<f32>(W * 0.5 - p.x, H * 0.5 - p.y, -max(p.z, 0.05));
    let d2 = dot(to_win, to_win);
    let dw = to_win * inverseSqrt(d2);
    // along a glass wall the window is as wide as it is seen from the point: about the depth to each side
    let area = max(H * mix(W, max(W, 2.0 * p.z), rw_strip), 0.2);
    let seen = max(dot(n_in, dw), 0.0) * abs(dw.z) * area / (LK_PI * d2 + area);
    let facade = rm_ws_sky_irr + look.key.xyz * (rm_ws_sun_vis * max(rm_ws_sun_in.z, 0.0));
    let rh = H + 1.4;
    // an open floor has no side walls of its own; a room has two
    let surf = select(2.0 * (W + 1.2) * (rh + depth) + 2.0 * rh * depth, 2.0 * W * (rh + depth), office);
    let spread = W * H * RW_ROOM_R / (surf * (1.0 - RW_ROOM_R));
    return (rm_ws_sky_irr * seen + facade * spread) * (tv * open_share);
}

// how much of the lamps' lux a surface `z` metres behind the glass gets by day, `face` its share by the
// way it looks. The lamps run over the whole ceiling, so it does not fall off to the back as daylight
// does. A shop's window display, the first metre, has its own spots (RW_DISPLAY_LUX): `aimed` 1 for what
// they point at, the goods and the floor under them, 0 for the walls and the ceiling.
fn rw_lamp_share(z: f32, aimed: f32, face: f32, shop: f32) -> f32 {
    let spots = shop * aimed * (1.0 - smoothstep(0.9, 1.6, z));
    return face * mix(1.0, RW_DISPLAY_LUX / RW_SHOP_LUX, spots);
}

// the lamps by day: the lux they give the room's surfaces, and their lenses' luminance (cd/m2)
fn rw_lamps(alb: vec3<f32>, lens: f32, tint: vec3<f32>, office: f32, shop: f32) -> vec3<f32> {
    let lux = select(select(RW_HOME_LUX, RW_OFFICE_LUX, office > 0.5), RW_SHOP_LUX, shop > 0.5);
    return (alb * (lux / LK_PI) + vec3<f32>(lens * RW_LENS_CD)) * tint * RW_DAY_UNITS;
}

// a blind's drop (0 up, 1 down) for one window module. People set their own: `own` this module's
// roll, `zone` its neighbours'. A fifth are down, two fifths up, the rest between: 40 % of the
// glass covered on average (Foster and Oreszczyn 2001, London offices).
fn rw_blind_drop(own: f32, zone: f32) -> f32 {
    let r = select(zone, own, fract(own * 17.31) < 0.6);
    let part = mix(0.12, 0.88, clamp((r - 0.4) / 0.4, 0.0, 1.0));
    return select(select(part, 1.0, r >= 0.8), 0.0, r < 0.4);
}

/// (`--window-sunlight`) Evaluates physical daytime interior radiance at 3D room point `p` with
/// inward surface normal `n_int`: direct exterior sunbeam traced through aperture [0..W, 0..H]
/// (occluded by blinds `blind_drop` and flanking curtains `curt_lr`), depth-attenuated sky fill,
/// and warm interior bounce when direct sunlight enters the room.
fn rm_ws_eval_point(
    p: vec3<f32>,
    n_int: vec3<f32>,
    albedo: vec3<f32>,
    W: f32,
    H: f32,
    depth: f32,
    blind_drop: f32,
    curt_lr: vec2<f32>,
    tv_in: f32,
) -> vec3<f32> {
    var direct_e = vec3<f32>(0.0);
    let sun_into = rm_ws_sun_in.z;
    if (rm_ws_sun_vis > 0.005 && look.sun.y > -0.02 && sun_into > 0.02 && p.z > 0.001) {
        let t_sun = p.z / sun_into;
        let ax = p.x - rm_ws_sun_in.x * t_sun;
        let ay = p.y - rm_ws_sun_in.y * t_sun;
        let pen = max(t_sun * 0.014, 0.028);
        let x_lo = W * curt_lr.x;
        let x_hi = W * (1.0 - curt_lr.y);
        let y_hi = H * (1.0 - blind_drop * 0.92);
        let in_x = rm_ss(x_lo - pen, x_lo + pen, ax) * (1.0 - rm_ss(x_hi - pen, x_hi + pen, ax));
        let in_y = rm_ss(-pen, pen, ay) * (1.0 - rm_ss(y_hi - pen, y_hi + pen, ay));
        let ap_vis = in_x * in_y;
        let nl_int = max(dot(n_int, -rm_ws_sun_in), 0.0);
        if (ap_vis > 0.001 && nl_int > 0.001) {
            direct_e = look.key.xyz * (rm_ws_sun_vis * tv_in * ap_vis * nl_int);
        }
    }
    let win_area = max(W * H, 0.35);
    let sky_solid = clamp(1.0 / (1.0 + (p.z * p.z) / (win_area * 0.72)), 0.05, 1.0);
    let face_win = 0.42 + 0.58 * max(dot(n_int, vec3<f32>(0.0, 0.38, -0.925)), 0.0);
    let sky_e = rm_ws_sky_irr * (tv_in * 0.58 * sky_solid * face_win);
    var bounce_e = vec3<f32>(0.0);
    if (rm_ws_sun_vis > 0.005 && sun_into > 0.02) {
        let open_share = max(1.0 - blind_drop * 0.65 - (curt_lr.x + curt_lr.y) * 0.5, 0.15);
        let uz = clamp(p.z / max(depth, 1.0), 0.0, 1.0);
        let up_b = 0.65 + 0.35 * max(-n_int.y, 0.0);
        bounce_e = look.key.xyz * vec3<f32>(1.04, 0.96, 0.86) * (rm_ws_sun_vis * sun_into * tv_in * 0.17 * open_share * up_b * mix(1.0, 0.38, uz));
    }
    if (RM_REAL_WIN) {
        let open_r = clamp(1.0 - blind_drop * 0.92 - (curt_lr.x + curt_lr.y), 0.05, 1.0);
        return (albedo / LK_PI) * (direct_e + rw_room_light(p, n_int, W, H, depth, open_r, tv_in, true));
    }
    return (albedo / LK_PI) * (direct_e + sky_e + bounce_e);
}
// sf:end

fn rm_recess_reveal(
    local: vec2<f32>,
    size: vec2<f32>,
    dir: vec3<f32>,
    n: vec3<f32>,
    tangent: vec3<f32>,
    depth: f32,
    seed: f32,
    office: f32,
) -> RmReveal {
    var r: RmReveal;
    r.hit = false;
    r.albedo = vec3<f32>(0.2);
    r.normal = n;
    r.sun_vis = 1.0;
    let W = max(size.x, 0.12);
    let H = max(size.y, 0.12);
    // Keep oblique street-view windows (`09_residential_rowhouses`, `dir.z ~ 0.14..0.25`) from
    // projecting the jamb across 100% of the pane and painting matte plaster over glossy glass.
    let eff_depth = depth * smoothstep(0.18, 0.52, dir.z);
    if (eff_depth <= 0.004) {
        r.local_glass = clamp(local, vec2<f32>(0.0), vec2<f32>(W, H));
        return r;
    }
    let into = max(dir.z, 0.45);
    let raw_shift = dir.xy / into * eff_depth;
    let max_shift = vec2<f32>(min(W * 0.16, 0.14), min(H * 0.16, 0.14));
    let shift = clamp(raw_shift, -max_shift, max_shift);
    let glass_xy = local + shift;
    r.local_glass = clamp(glass_xy, vec2<f32>(0.0), vec2<f32>(W, H));

    let l = look.key_dir.xyz;
    let sl = vec3<f32>(dot(l, tangent), l.y, dot(l, n));

    let out_of_box = glass_xy.x < 0.0 || glass_xy.x > W || glass_xy.y < 0.0 || glass_xy.y > H;
    if (out_of_box) {
        var tx = 1e9;
        var ty = 1e9;
        if (shift.x < -1e-4) {
            tx = -local.x / shift.x;
        } else if (shift.x > 1e-4) {
            tx = (W - local.x) / shift.x;
        }
        if (shift.y < -1e-4) {
            ty = -local.y / shift.y;
        } else if (shift.y > 1e-4) {
            ty = (H - local.y) / shift.y;
        }
        let frac = clamp(min(tx, ty), 0.0, 1.0);
        let tau = frac * eff_depth;
        let at = local + shift * frac;
        let hit_jamb = tx <= ty;
        var rn = n;
        if (hit_jamb) {
            rn = select(tangent, -tangent, shift.x > 0.0);
        } else {
            rn = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, -1.0, 0.0), shift.y > 0.0);
        }
        // Architectural reveal palette: bronze/anodized dark metal on offices, shaded masonry/wood trim on residential
        let tone = rm_h(seed, 71.0);
        let office_rev = mix(vec3<f32>(0.10, 0.11, 0.12), vec3<f32>(0.22, 0.21, 0.19), tone);
        let res_rev = mix(vec3<f32>(0.34, 0.32, 0.29), vec3<f32>(0.22, 0.21, 0.19), tone);
        var rev_alb = mix(res_rev, office_rev, office);
        // Sloped stone sill catches upward sky slightly brighter than dark lintel soffit
        if (!hit_jamb && shift.y < 0.0) {
            rev_alb = rev_alb * 1.15;
        } else if (!hit_jamb && shift.y > 0.0) {
            rev_alb = rev_alb * 0.72;
        }
        let depth_ao = mix(0.88, 0.36, frac);
        var sv = 1.0;
        if (sl.z > 0.02) {
            let q = at + sl.xy / sl.z * tau;
            let dx = min(q.x, W - q.x);
            let dy = min(q.y, H - q.y);
            sv = mix(0.20, 1.0, smoothstep(-0.02, 0.03, min(dx, dy)));
        }
        r.hit = true;
        r.albedo = rev_alb * depth_ao;
        r.normal = normalize(mix(rn, n, 0.12));
        r.sun_vis = sv;
        return r;
    }
    // Sun ray through outer opening onto the recessed glass plane
    if (sl.z > 0.02) {
        let q = glass_xy + sl.xy / sl.z * eff_depth;
        let dx = min(q.x, W - q.x);
        let dy = min(q.y, H - q.y);
        r.sun_vis = mix(0.28, 1.0, smoothstep(-0.03, 0.05, min(dx, dy)));
    }
    return r;
}

// High-detail 3D ray-box parallax interior sampled from the 24-room atlas:
// true 3D shell + mid-room depth card + baked multi-bounce night lightmap +
// parallax blinds/curtains at z=0.065 m + window-frame perimeter contact AO +
// physical double-pane Fresnel transmission.
fn rm_atlas_room(
    local: vec2<f32>,
    size: vec2<f32>,
    dir: vec3<f32>,
    seed: f32,
    shop: f32,
    office: f32,
    is_ground: bool,
    distance: f32,
    lit_in: f32,
    level_in: f32,
    env: vec4<f32>,
    work: vec4<f32>,
    shop_lit: f32,
    shop_rad: vec3<f32>,
) -> RmOut {
    var o: RmOut;
    let W = max(size.x, 0.12);
    let H = max(size.y, 0.12);
    let into = max(dir.z, 0.03);
    let along = dir.x;
    let up = dir.y;

    // Room theme selection (24 rooms: 0..8 office, 8..16 residential, 16..18 tower lobby, 18..24 retail)
    let lobby = is_ground && (office > 0.5 || (shop > 0.5 && H >= 2.65 && rm_h(seed, 53.0) < 0.48));
    var room_i = 0i;
    if (lobby) {
        room_i = 16i + i32(floor(rm_h(seed, 52.0) * 2.0)) % 2i;
    } else if (shop > 0.5) {
        room_i = 18i + i32(floor(rm_h(seed, 52.0) * 6.0)) % 6i;
    } else if (office > 0.5) {
        room_i = i32(floor(rm_h(seed, 52.0) * 8.0)) % 8i;
    } else {
        room_i = 8i + i32(floor(rm_h(seed, 52.0) * 8.0)) % 8i;
    }
    let layer0 = room_i * 2i;
    let layer1 = layer0 + 1i;
    let flip_x = rm_h(seed, 56.0) > 0.5;

    // 3D room box bounds in window-local coordinates (metres)
    let sill = select(mix(0.75, 0.25, shop), 0.12, lobby);
    let ceil_pad = select(mix(0.32, 0.65, shop), 0.95, lobby);
    let floor_y = -sill;
    let ceil_y = H + ceil_pad;
    let RH = max(ceil_y - floor_y, 2.2);
    let pad_x = select(mix(clamp(W * 0.45, 0.45, 1.6), 0.55, shop), clamp(W * 0.55, 0.7, 2.0), lobby);
    let RW = max(W + 2.0 * pad_x, 2.2);
    var depth = mix(mix(3.2, 5.0, rm_h(seed, 6.0)), mix(5.2, 8.2, rm_h(seed, 6.0)), shop);
    if (office > 0.5) {
        depth = mix(6.0, 10.2, rm_h(seed, 6.0));
    }
    if (lobby) {
        depth = mix(7.5, 11.5, rm_h(seed, 6.0));
    }

    // Ray-box intersection against Back, Side, Ceiling, Floor
    let to_side = select(local.x + pad_x, W + pad_x - local.x, along >= 0.0) / max(abs(along), 1e-4);
    let to_fc = select(max(local.y - floor_y, 0.01), max(ceil_y - local.y, 0.01), up >= 0.0) / max(abs(up), 1e-4);
    let to_back = depth / into;
    let t_box = min(min(to_side, to_fc), to_back);
    let hit_back = to_back <= min(to_side, to_fc);
    let hit_side = !hit_back && (to_side <= to_fc);
    let hit_ceil = !hit_back && !hit_side && (up >= 0.0);
    let hit_floor = !hit_back && !hit_side && (up < 0.0);

    let px = clamp(local.x + along * t_box, -pad_x, W + pad_x);
    let py = clamp(local.y + up * t_box, floor_y, ceil_y);
    let pz = clamp(into * t_box, 0.0, depth);
    let cos_inc = max(select(select(abs(up), abs(along), hit_side), into, hit_back), 0.08);
    let fp_box = (distance + t_box) * work.y / cos_inc;
    let lod_box = log2(max(fp_box * 256.0 / max(RW, RH), 1.0));

    // Face UVs matching rooms.rs atlas orientation (v=0 ceiling, v=1 floor on walls; v=0 glass, v=1 back on ceil/floor)
    let ux_room = clamp((px + pad_x) / RW, 0.0, 1.0);
    let ux_flip = select(ux_room, 1.0 - ux_room, flip_x);
    let vy_wall = clamp(1.0 - (py - floor_y) / RH, 0.0, 1.0);
    let uz_depth = clamp(pz / depth, 0.0, 1.0);

    var shell = vec4<f32>(0.2, 0.2, 0.2, 0.0);
    var night_lm = vec3<f32>(0.35);
    var day_face = 0.72;
    if (hit_back) {
        let buv = vec2<f32>(ux_flip, vy_wall);
        shell = rm_atlas_quad(layer0, 0.0, 0.0, buv, lod_box);
        night_lm = rm_atlas_quad(layer1, 0.0, 1.0, buv, lod_box).rgb;
        day_face = 0.82;
    } else if (hit_side) {
        let suv = vec2<f32>(uz_depth, vy_wall);
        shell = rm_atlas_quad(layer0, 1.0, 0.0, suv, lod_box);
        night_lm = rm_atlas_quad(layer1, 1.0, 1.0, suv, lod_box).rgb;
        day_face = 0.62;
    } else if (hit_ceil) {
        let cuv = vec2<f32>(ux_flip, uz_depth);
        shell = rm_atlas_quad(layer0, 0.0, 1.0, cuv, lod_box);
        // Ceiling receives gentle indirect bounce except bright recessed fixtures in shell.a
        let bounce = 0.26 + 0.34 * (1.0 - uz_depth * 0.45);
        night_lm = vec3<f32>(bounce) * select(vec3<f32>(1.0, 0.94, 0.86), vec3<f32>(0.96, 0.98, 1.0), office > 0.5 && !lobby);
        day_face = 0.52;
    } else {
        let fuv = vec2<f32>(ux_flip, uz_depth);
        shell = rm_atlas_quad(layer0, 1.0, 1.0, fuv, lod_box);
        let pool = 0.38 + 0.52 * shell.a;
        night_lm = vec3<f32>(pool) * select(vec3<f32>(1.0, 0.90, 0.78), vec3<f32>(0.96, 0.98, 1.0), office > 0.5 && !lobby);
        day_face = 0.95;
    }

    // Shell albedo, baked night illumination, and crisp self-luminous fixtures (troffers, lamps, coves, screens)
    let fix_gain = select(select(1.65, 2.15, office > 0.5), 2.35, lobby || shop > 0.5);
    var day_alb = shell.rgb * day_face * mix(1.0, 0.34, sqrt(uz_depth));
    var night_col = shell.rgb * (0.10 + night_lm * 1.45) + vec3<f32>(shell.a * fix_gain);
    var day_self = shell.a * select(select(0.0, 0.95, office > 0.5), 1.35, lobby || shop > 0.5);
// sf:WINDOW_SUNLIGHT+
    var ws_rad = vec3<f32>(0.0);
    let ws_style = rm_h(seed, 30.0);
    var ws_drop = 0.0;
    var ws_curt = vec2<f32>(0.0);
    let ws_tv_in = select(0.76, 0.48, office > 0.5 && !lobby);
    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
        if (!lobby && shop < 0.5) {
            if (office > 0.5) {
                var hb = ws_style < FG_OFFICE_BLINDS;
                var dr = mix(0.12, 0.88, rm_h(seed, 34.0));
                if (RM_BLIND_RUNS && rm_run_seed >= 0.0) {
                    hb = rm_h(rm_run_seed, 30.0) < 0.55;
                    dr = 0.22 + 0.24 * floor(rm_h(rm_run_seed, 34.0) * 3.0) + (rm_h(seed, 34.0) - 0.5) * 0.14;
                }
                if (hb && dr > 0.04) {
                    ws_drop = dr;
                }
            } else if (ws_style < 0.30) {
                ws_curt = vec2<f32>(mix(0.12, 0.30, rm_h(seed, 31.0)), mix(0.12, 0.30, rm_h(seed, 32.0)));
            } else if (ws_style < 0.50) {
                ws_drop = mix(0.15, 0.68, rm_h(seed, 34.0));
            }
        }
        var n_int = vec3<f32>(0.0, 1.0, 0.0);
        if (hit_back) {
            n_int = vec3<f32>(0.0, 0.0, -1.0);
        } else if (hit_side) {
            n_int = vec3<f32>(select(1.0, -1.0, along >= 0.0), 0.0, 0.0);
        } else if (hit_ceil) {
            n_int = vec3<f32>(0.0, -1.0, 0.0);
        }
        ws_rad = rm_ws_eval_point(vec3<f32>(px, py, pz), n_int, shell.rgb, W, H, depth, ws_drop, ws_curt, ws_tv_in);
    }
// sf:end

    // True 3D Mid-Depth Parallax Card (desks, monitors, chairs, conference partitions, pendants, reception desks, shelves)
    let z_mid = depth * mix(0.36, 0.46, rm_h(seed, 58.0));
    let t_mid = z_mid / into;
    if (t_mid > 0.0 && t_mid < t_box && distance < 240.0) {
        let mx = local.x + along * t_mid;
        let my = local.y + up * t_mid;
        let mu_raw = (mx + pad_x) / RW;
        let mv_raw = 1.0 - (my - floor_y) / RH;
        if (mu_raw > 0.01 && mu_raw < 0.99 && mv_raw > 0.01 && mv_raw < 0.99) {
            let muv = vec2<f32>(select(mu_raw, 1.0 - mu_raw, flip_x), mv_raw);
            let fp_mid = (distance + t_mid) * work.y / into;
            let lod_mid = log2(max(fp_mid * 256.0 / max(RW, RH), 1.0));
            let mid_c = rm_atlas_quad(layer1, 0.0, 0.0, muv, lod_mid);
            let mid_e = rm_atlas_quad(layer1, 1.0, 0.0, muv, lod_mid);
            let mid_a = mid_c.a * (1.0 - rm_ss(150.0, 240.0, distance));
            if (mid_a > 0.01) {
                let mid_day = mid_c.rgb * mix(0.92, 0.52, sqrt(z_mid / depth));
                // Foreground props silhouette realistically against the lit back wall with gentle rim/top fill
                let mid_lit = mid_c.rgb * (0.28 + 0.55 * (1.0 - mv_raw * 0.55)) + mid_e.rgb * (1.5 + 1.8 * mid_e.a);
                day_alb = mix(day_alb, mid_day, mid_a);
                night_col = mix(night_col, mid_lit, mid_a);
                day_self = mix(day_self, (mid_e.r + mid_e.g + mid_e.b) * 0.42 * (0.6 + mid_e.a), mid_a);
// sf:WINDOW_SUNLIGHT+
                if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
                    let mid_ws = rm_ws_eval_point(vec3<f32>(mx, my, z_mid), vec3<f32>(0.0, 0.0, -1.0), mid_c.rgb, W, H, depth, ws_drop, ws_curt, ws_tv_in);
                    ws_rad = mix(ws_rad, mid_ws, mid_a);
                }
// sf:end
            }
        }
    }

    // Lighting state & natural color temperature
    let lamp_tint = rm_atlas_lamp_tint(seed, office, shop, lobby);
    var lit = lit_in;
    if (lobby) {
        // Grand tower lobbies stay warmly lit at night (fixes dead pitch-black FiDi ground arches)
        // LIGHT-LEDGER(lobby-lamps-on): a lobby's lamps forced on (not gated: a lamp, see the ledger row).
        lit = max(lit, select(0.88, 0.96, SF_AAA_DETAIL));
    }
    var light_rad = lamp_tint * level_in * select(0.28, 0.24, office > 0.5);
    if (lobby) {
        light_rad = lamp_tint * select(mix(0.36, 0.48, rm_h(seed, 59.0)), mix(0.76, 1.08, rm_h(seed, 59.0)), SF_AAA_DETAIL);
    }
    let rd_on = SF_ROOM_DEPTH && (skyu.flags.x & SKY_ROOM_DEPTH) != 0u && shop < 0.5 && office < 0.5;
    let lit_rooms = rd_on && SF_LIT_ROOMS && (skyu.flags.x & SKY_LIT_ROOMS) != 0u;
    let lit_share = select(0.0, max(skyu.night.z, skyu.more2.z), lit_rooms);
    if (lit_rooms) {
        light_rad = mix(light_rad, lamp_tint * level_in * RD_HOME_LUX * skyu.bloom_w2.z / (lk_practical_gain() * LK_PI), lit_share);
    }
    var use_shop_light = false;
    if (shop_lit >= 0.0 && !lobby) {
        use_shop_light = true;
        if (shop_lit > 0.5) {
            // Scale real SHOP_KIND window radiance down to calibrated interior surface luminance
            // (matching `rm_shop_pane`'s `SR_GAIN * RD_SHOP_SURFACE` scale instead of full window radiance).
            let shop_surf = select(1.0, RD_SHOP_SURFACE, SF_ROOM_DEPTH && (skyu.flags.x & SKY_ROOM_DEPTH) != 0u);
            light_rad = shop_rad * (SR_GAIN * shop_surf * 0.85);
            lit = 1.0;
        } else {
            // Closed non-vacant shop retains trade-tinted night display-case / security glow instead of a pitch-black void
            let vacant = rm_w5.x > 0.5 && rm_w5.z > 0.5;
            lit = select(0.46, 0.0, vacant);
            light_rad = select(vec3<f32>(1.0, 0.82, 0.50), lamp_tint, SF_AAA_DETAIL) * 0.44;
            use_shop_light = false;
        }
    } else if (shop > 0.5 && !lobby) {
        // Retail fronts outside the shop-light cluster range (and Blender ground-floor storefronts):
        // keep inviting, color-diverse display illumination at night.
        lit = max(lit, select(0.62, 0.86, SF_AAA_DETAIL));
        light_rad = select(vec3<f32>(1.0, 0.84, 0.56), lamp_tint, SF_AAA_DETAIL) * select(mix(0.32, 0.48, rm_h(seed, 59.0)), mix(0.68, 1.04, rm_h(seed, 59.0)), SF_AAA_DETAIL);
    }

    var night_base = night_col;
    if (SF_AAA_DETAIL && (lobby || (shop > 0.5 && !use_shop_light))) {
        // Architectural ambient bounce inside grand banking halls & illuminated display windows
        night_base = max(night_col, day_alb * 0.34 + vec3<f32>(0.08));
    }
    light_rad = light_rad * (1.0 - look.sources.x); // every lamp of the room, whatever set it
    var radiance = night_base * light_rad;
    // Physically realistic interior cavity reflectance seen through double glazing: stays deep & dark in direct
    // sunlight so glass Fresnel sky/cloud reflections read crisply instead of blowing out to flat matte chalk.
    var day_room = (day_alb * 0.56 + lamp_tint * day_self * 0.38) * RM_DAY_DEPTH;

    // Multi-layer window coverings at z = 0.065 m behind glass (subtle 3D parallax against exterior frames!)
    let z_cov = 0.065;
    let cov_xy = local + dir.xy / into * z_cov;
    let ux = clamp(cov_xy.x / W, 0.0, 1.0);
    let uy = clamp(cov_xy.y / H, 0.0, 1.0);
    let glass_fp = distance * work.y / into;
    let detail = 1.0 - rm_ss(90.0, 220.0, distance);
    let style = rm_h(seed, 30.0);
// sf:WINDOW_SUNLIGHT+
    // (`--window-daylight`) a covering at the glass takes the facade's sun and whole sky through the glass's Tv
    let ws_cov_e = select(
        look.key.xyz * (rm_ws_sun_vis * max(rm_ws_sun_in.z, 0.0) * ws_tv_in) + rm_ws_sky_irr * (ws_tv_in * 0.55),
        (look.key.xyz * (rm_ws_sun_vis * max(rm_ws_sun_in.z, 0.0)) + rm_ws_sky_irr) * ws_tv_in,
        RM_WIN_DAYLIGHT,
    );
// sf:end
    if (!lobby && shop < 0.5) {
        if (office > 0.5) {
            // Office venetian blinds & dark solar roller shades at varied drops across the tower
            var has_blind = style < FG_OFFICE_BLINDS;
            var drop = mix(0.12, 0.88, rm_h(seed, 34.0));
            if (RM_BLIND_RUNS && rm_run_seed >= 0.0) {
                has_blind = rm_h(rm_run_seed, 30.0) < 0.55;
                drop = 0.22 + 0.24 * floor(rm_h(rm_run_seed, 34.0) * 3.0) + (rm_h(seed, 34.0) - 0.5) * 0.14;
            }
            let covered = select(0.0, rm_ss(1.0 - drop - 0.015, 1.0 - drop + 0.015, uy), has_blind && drop > 0.04);
            if (covered > 0.005) {
                let solar = rm_h(seed, 35.0) < FG_SOLAR_SCREENS;
                let slat = fract(cov_xy.y / 0.042);
                let gap = select(rm_slats(0.74, 0.86, 0.18, slat, glass_fp, 0.042) * detail, FG_SCREEN_OPEN, solar);
                let bcol = select(mix(vec3<f32>(0.78, 0.77, 0.74), vec3<f32>(0.58, 0.59, 0.60), step(0.55, rm_h(seed, 36.0))), FG_SCREEN_COL, solar);
                // Slat shading + warm interior backlight translucency (stronger near lit ceiling)
                let backlit = (0.34 + 0.36 * uy) * light_rad;
                let b_night = mix(bcol * backlit * 0.65, radiance * 0.72, gap);
                let b_day = mix(bcol * (0.28 + 0.08 * uy), day_room * 0.62, gap);
                radiance = mix(radiance, b_night, covered);
                day_room = mix(day_room, b_day, covered);
                day_self = day_self * (1.0 - covered * (1.0 - gap));
// sf:WINDOW_SUNLIGHT+
                if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
                    let b_ws = mix((bcol / LK_PI) * ws_cov_e * 0.78, ws_rad * 0.72, gap);
                    ws_rad = mix(ws_rad, b_ws, covered);
                }
// sf:end
            }
        } else {
            // SF Residential: pleated curtains, roller shades, venetian blinds, or sheer drapes
            if (style < 0.30) {
                // Pleated curtains flanking the window sides (leaving dark glazed center with room parallax)
                let cl = mix(0.12, 0.30, rm_h(seed, 31.0));
                let cr = mix(0.12, 0.30, rm_h(seed, 32.0));
                let c_edge = max(1.0 - rm_ss(cl - 0.02, cl + 0.02, ux), rm_ss(1.0 - cr - 0.02, 1.0 - cr + 0.02, ux));
                if (c_edge > 0.005) {
                    let fold = rm_filtered(sin(cov_xy.x * 16.0 + seed * 37.0) * 0.16 + sin(cov_xy.x * 6.5 + seed * 11.0) * 0.09, 0.0, glass_fp, 0.22) + 0.82;
                    let ccol = mix(mix(vec3<f32>(0.80, 0.75, 0.65), vec3<f32>(0.48, 0.24, 0.20), step(0.64, rm_h(seed, 33.0))), vec3<f32>(0.28, 0.36, 0.46), step(0.84, rm_h(seed, 33.0)));
                    radiance = mix(radiance, ccol * fold * light_rad * 0.48 + radiance * 0.12, c_edge);
                    day_room = mix(day_room, ccol * fold * 0.24, c_edge);
// sf:WINDOW_SUNLIGHT+
                    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
                        ws_rad = mix(ws_rad, (ccol * fold / LK_PI) * ws_cov_e * 0.82, c_edge);
                    }
// sf:end
                }
            } else if (style < 0.50) {
                // Wooden/painted venetian blinds (lower half often open so dark room reads clearly)
                let drop = mix(0.15, 0.68, rm_h(seed, 34.0));
                let covered = rm_ss(1.0 - drop - 0.015, 1.0 - drop + 0.015, uy);
                if (covered > 0.005) {
                    let slat = fract(cov_xy.y / 0.044);
                    let gap = rm_slats(0.72, 0.84, 0.20, slat, glass_fp, 0.044) * detail;
                    let bcol = mix(vec3<f32>(0.78, 0.75, 0.68), vec3<f32>(0.48, 0.35, 0.22), step(0.68, rm_h(seed, 36.0)));
                    radiance = mix(radiance, mix(bcol * light_rad * 0.42, radiance * 0.72, gap), covered);
                    day_room = mix(day_room, mix(bcol * 0.25, day_room * 0.58, gap), covered);
// sf:WINDOW_SUNLIGHT+
                    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
                        let b_ws = mix((bcol / LK_PI) * ws_cov_e * 0.80, ws_rad * 0.72, gap);
                        ws_rad = mix(ws_rad, b_ws, covered);
                    }
// sf:end
                }
            } else if (style < 0.62) {
                // Translucent sheer curtain with soft pleats (kept subdued behind double glazing)
                let fold = rm_filtered(sin(cov_xy.x * 19.0 + seed * 23.0) * 0.09, 0.0, glass_fp, 0.18) + 0.92;
                radiance = radiance * 0.55 + light_rad * vec3<f32>(0.26, 0.25, 0.23) * fold;
                day_room = day_room * 0.55 + vec3<f32>(0.085, 0.082, 0.076) * fold;
// sf:WINDOW_SUNLIGHT+
                if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
                    ws_rad = ws_rad * 0.52 + (vec3<f32>(0.78, 0.76, 0.72) * fold / LK_PI) * ws_cov_e * 0.34;
                }
// sf:end
            }
        }
    }

    // Window-frame perimeter contact AO shadow (grounds glass crisply inside jambs, sill & head)
    let ex = min(local.x, W - local.x);
    let ey = min(local.y, H - local.y);
    let frame_ao = select(mix(0.42, 1.0, rm_ss(0.0, 0.10, min(ex, ey))), mix(0.76, 1.0, rm_ss(0.0, 0.08, ey)), rm_soft_frame);
    let top_head_ao = mix(select(0.60, 0.44, SF_AAA_DETAIL), 1.0, rm_ss(0.0, 0.28, H - local.y));
    day_room = day_room * frame_ao * top_head_ao;
    radiance = radiance * mix(0.68, 1.0, frame_ao);
    if (SF_AAA_DETAIL && office > 0.5 && !lobby && W >= 1.8 && distance < 220.0) {
        // Interior structural concrete/steel columns & deep floor-slab edge visible behind tower curtain walls
        let t_col = 1.65 / into;
        if (t_col < t_box) {
            let cx = local.x + along * t_col;
            let cy = local.y + up * t_col;
            if (cy > floor_y && cy < ceil_y) {
                let col_u = abs(fract((cx + rm_h(seed, 73.0) * 5.4) / 5.4) - 0.5) * 5.4;
                let in_col = 1.0 - rm_ss(0.22, 0.28, col_u);
                day_room = mix(day_room, vec3<f32>(0.055, 0.06, 0.065), in_col * 0.82);
                radiance = mix(radiance, radiance * 0.18, in_col * 0.85);
// sf:WINDOW_SUNLIGHT+
                if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
                    ws_rad = ws_rad * (1.0 - in_col * 0.85);
                }
// sf:end
            }
        }
    }

    // Soft highlight roll-off (preserves fixture-vs-corner luminance hierarchy without flat clipping)
    let is_res_home = shop < 0.5 && office < 0.5 && !lobby;
    let peak = max(max(max(radiance.x, radiance.y), radiance.z), 1e-4);
    if (!use_shop_light) {
        let ground_cap = select(0.50, 0.92, SF_AAA_DETAIL);
        let res_lit_cap = select(RD_LIT_CAP * 1.15, RD_LIT_CAP * 0.44, SF_AAA_DETAIL);
        let cap = select(select(0.32, ground_cap, lobby || shop > 0.5), mix(0.28, res_lit_cap, lit_share), rd_on);
        let over = peak / cap;
        radiance = radiance * pow(1.0 + over * over * over, -1.0 / 3.0);
    } else {
        let shop_cap = 0.95 * max(lk_practical_gain(), 1.0);
        let over = peak / shop_cap;
        radiance = radiance * pow(1.0 + over * over * over, -1.0 / 3.0);
    }

    // (`SF_AAA_DETAIL`) Crisp architectural divided-light wood sash bars & double-hung meeting rail
    // on residential kit AND exterior Blender GLB windows (`09_residential_rowhouses`, `10_neighborhood_dusk_houses`):
    // prevents wide ground/parlor windows from reading like unframed glass holes or backlit posters.
    var sash = 0.0;
    if (SF_AAA_DETAIL && is_res_home && distance < 120.0 && W >= 0.45 && H >= 0.55 && !JN_ON) {
        let s_aa = max(glass_fp * 0.85, 0.008);
        let edge_bar = select(1.0 - rm_ss(0.032 - s_aa, 0.032 + s_aa, min(ex, ey)), 1.0 - rm_ss(0.042 - s_aa, 0.042 + s_aa, min(ex, ey)), rm_soft_frame);
        var rail_bar = 0.0;
        if (H >= 1.10) {
            let d_rail = abs(local.y - H * 0.54);
            rail_bar = 1.0 - rm_ss(0.022 - s_aa, 0.022 + s_aa, d_rail);
        }
        var mull_bar = 0.0;
        if (W >= 2.25) {
            let d_m = min(abs(local.x - W * 0.3333), abs(local.x - W * 0.6667));
            mull_bar = 1.0 - rm_ss(0.020 - s_aa, 0.020 + s_aa, d_m);
        } else if (W >= 1.35) {
            let d_m = abs(local.x - W * 0.5);
            mull_bar = 1.0 - rm_ss(0.020 - s_aa, 0.020 + s_aa, d_m);
        }
        let sash_fade = 1.0 - rm_ss(75.0, 120.0, distance);
        sash = max(edge_bar, max(rail_bar, mull_bar)) * sash_fade;
        radiance = radiance * (1.0 - 0.94 * sash);
        day_room = day_room * (1.0 - 0.85 * sash);
    }
    rm_sash_cov = sash;

    // Physical double-pane Fresnel transmission + distance fade
    let fresnel = rm_double_fresnel(into);
    let transmit = select(1.0 - fresnel, 1.0, TW_THROUGH); // (`--tower-glass`) the glass's own table takes it (`RwGlass.inside`)
    let far = select(rm_ss(150.0, 440.0, distance) * 0.50, 0.0, TW_THROUGH); // and a room is no darker from afar
    let show = transmit * (1.0 - far) * 0.96;
    let day_level = mix(0.76, 1.20, rm_h(seed, 3.0));
    if (SF_AAA_DETAIL) {
        // Keep exterior diffuse cavity albedo dark so direct sunlight & tree shadows never paint
        // opaque beige drywall across glass panes (`09_residential_rowhouses`).
        o.day = vec4<f32>(min(day_room * day_level * 0.22, vec3<f32>(0.048)) * RM_DAY_THROUGH, show);
    } else {
        o.day = vec4<f32>(min(day_room * day_level, vec3<f32>(0.42)) * RM_DAY_THROUGH, show);
    }

    // Night interior emission + crisp daytime interior transmission (immune to exterior sun/tree shadows)
    var night_out = radiance * transmit * lit * env.x * select(lk_practical_gain(), 1.0, use_shop_light);
    if (SF_AAA_DETAIL && is_res_home && env.x > 0.05) {
        // Real twilight/night double-pane blue-sky Fresnel reflection + warm-cozy parlor roll-off
        // (`10_neighborhood_dusk_houses`: balanced cool/warm parlor luminance behind glossy twilight glass).
        let tw_fres = mix(0.24, 0.48, fresnel) * (1.0 - sash);
        let tw_sky = vec3<f32>(0.028, 0.052, 0.125) * lk_practical_gain() * 0.62;
        night_out = night_out * (0.76 - 0.30 * tw_fres) + tw_sky * tw_fres * env.x;
    }
    let day_w = clamp(1.0 - env.x, 0.0, 1.0) * (1.0 - far);
    if (day_w > 0.01 && (lobby || office > 0.5 || shop > 0.5)) {
        let day_lit_prob = select(select(0.76, 0.88, shop > 0.5), 0.98, lobby);
        let day_on = select(0.0, 1.0, rm_h(seed, 57.0) < day_lit_prob) * select(1.0, 0.0, rm_w5.x > 0.5 && rm_w5.z > 0.5);
        // Physical interior troffer/lobby luminance visible through shaded street-canyon glass during daylight
        let interior_glow = (day_alb * 0.14 + lamp_tint * day_self * 0.62) * select(select(0.72, 0.90, shop > 0.5), 1.12, lobby);
        night_out = night_out + interior_glow * transmit * day_w * day_on * frame_ao;
    }
    o.night = night_out;
// sf:WINDOW_SUNLIGHT+
    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
        let ws_tv_out = select(0.82, 0.56, office > 0.5 && !lobby);
        rm_ws_day_rad = ws_rad * (frame_ao * top_head_ao * (1.0 - 0.85 * sash) * transmit * ws_tv_out * (1.0 - far));
        rm_ws_f0 = select(0.082, 0.14, office > 0.5 && !lobby);
    }
// sf:end
    return o;
}

// sf:HYBRID_ROOMS+
// ===========================================================================
// Stage 2 Tier B — Distortion-Free 5-Wall + 3-Card Cycles Parallax + Live
// Normal-Mapped Sunlight & Soft-Penumbra Mullion/Blind Shadows (`--hybrid-rooms`).
// ===========================================================================
// Dual BC7 texture arrays (`rm_atlas` @ binding 30, `rm_atlas_nrd` @ binding 37):
//   Rooms 0..8   FiDi Offices
//   Rooms 8..16  SF Residential (Victorian/Edwardian parlors & apartments)
//   Rooms 16..18 Grand FiDi Tower Lobbies
//   Rooms 18..24 Ground-floor Retail / Cafes / Bars / Markets
//   Layer 2*r + 0: Q00 Back, Q10 Left, Q01 Right, Q11 Ceiling
//   Layer 2*r + 1: Q00 Floor, Q10 Card 0 (0.14 D), Q01 Card 1 (0.42 D), Q11 Card 2 (0.72 D)

const RM_HYB_CARD_Z: vec3<f32> = vec3<f32>(0.14, 0.42, 0.72);
// Physical 0.5334 deg solar disc angular diameter -> tan(0.5334 deg) = 0.00931.
const RM_HYB_SUN_TAN: f32 = 0.00931;

fn rm_hybrid_active() -> bool {
    return SF_HYBRID_ROOMS && textureDimensions(rm_atlas_nrd).x > 1u && textureDimensions(rm_atlas).x > 1u;
}

// Half-texel border clamp inside one 0.5 x 0.5 quadrant across all 7 per-quadrant mips
// (`512..=8`, stopping at 4x4 per quadrant = 1 BC7 block) so bilinear/trilinear taps never bleed.
fn rm_hyb_quad_uv(qx: f32, qy: f32, uv: vec2<f32>, lod: f32) -> vec2<f32> {
    let l = clamp(lod, 0.0, RM_HYB_LOD);
    let pad = min(exp2(l) * (0.5 / RM_HYB_WALL_PX), 0.25);
    return vec2<f32>(
        qx * 0.5 + clamp(uv.x, pad, 1.0 - pad) * 0.5,
        qy * 0.5 + clamp(uv.y, pad, 1.0 - pad) * 0.5,
    );
}

fn rm_hyb_sample_c(layer: i32, qx: f32, qy: f32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    let l = clamp(lod, 0.0, RM_HYB_LOD);
    return textureSampleLevel(rm_atlas, kit_sampler, rm_hyb_quad_uv(qx, qy, uv, l), layer, l);
}

fn rm_hyb_sample_n(layer: i32, qx: f32, qy: f32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    let l = clamp(lod, 0.0, RM_HYB_LOD);
    return textureSampleLevel(rm_atlas_nrd, kit_sampler, rm_hyb_quad_uv(qx, qy, uv, l), layer, l);
}

fn rm_hyb_unpack_tn(rg: vec2<f32>) -> vec3<f32> {
    let xy = rg * 2.0 - vec2<f32>(1.0);
    let z = sqrt(max(1.0 - dot(xy, xy), 0.0));
    return vec3<f32>(xy, z);
}

/// Evaluates live daytime interior radiance at 3D room-local point `p` with reconstructed
/// tangent-space normal `n_hit` and roughness `rough`:
/// - Direct exterior sunbeam traced through window aperture `[0..W, 0..H]` with 0.533 deg
///   solar-disc soft penumbra shadows cast by the window frame, flanking curtains, meeting rail,
///   vertical mullions, and venetian slats / roller shades;
/// - Normal-mapped Lambertian diffuse + roughness-driven GGX specular sun glint on floors/desks;
/// - Depth-attenuated directional sky portal fill;
/// - Warm sunlit floor bounce GI onto walls, ceiling, and furniture undersides.
fn rm_hyb_shade_point(
    p: vec3<f32>,
    n_hit: vec3<f32>,
    v_room: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    W: f32,
    H: f32,
    depth: f32,
    blind_drop: f32,
    blind_venetian: bool,
    curt_lr: vec2<f32>,
    has_sash: bool,
    tv_in: f32,
) -> vec3<f32> {
    var direct_rad = vec3<f32>(0.0);
    let sun_into = rm_ws_sun_in.z;
    if (rm_ws_sun_vis > 0.005 && look.sun.y > -0.02 && sun_into > 0.02 && p.z > 0.001) {
        let t_s = p.z / sun_into;
        let ax = p.x - rm_ws_sun_in.x * t_s;
        let ay = p.y - rm_ws_sun_in.y * t_s;
        let pen = max(t_s * RM_HYB_SUN_TAN, 0.018);
        let x_lo = W * curt_lr.x + 0.03;
        let x_hi = W * (1.0 - curt_lr.y) - 0.03;
        let in_x = rm_ss(x_lo - pen, x_lo + pen, ax) * (1.0 - rm_ss(x_hi - pen, x_hi + pen, ax));
        let in_y = rm_ss(0.03 - pen, 0.03 + pen, ay) * (1.0 - rm_ss(H - 0.03 - pen, H - 0.03 + pen, ay));
        var ap_vis = in_x * in_y;
        if (ap_vis > 0.002) {
            if (has_sash) {
                if (H >= 1.10) {
                    let d_rail = abs(ay - H * 0.54);
                    let rail_sh = 1.0 - rm_ss(0.024 - pen, 0.024 + pen, d_rail);
                    ap_vis = ap_vis * (1.0 - rail_sh * 0.92);
                }
                if (W >= 2.25) {
                    let d_m = min(abs(ax - W * 0.3333), abs(ax - W * 0.6667));
                    let m_sh = 1.0 - rm_ss(0.022 - pen, 0.022 + pen, d_m);
                    ap_vis = ap_vis * (1.0 - m_sh * 0.92);
                } else if (W >= 1.35) {
                    let d_m = abs(ax - W * 0.5);
                    let m_sh = 1.0 - rm_ss(0.022 - pen, 0.022 + pen, d_m);
                    ap_vis = ap_vis * (1.0 - m_sh * 0.92);
                }
            } else if (W >= 1.8) {
                let wm = W / max(round(W / 1.5), 1.0);
                let d_m = abs(fract(ax / wm + 0.5) - 0.5) * wm;
                let m_sh = (1.0 - rm_ss(0.032 - pen, 0.032 + pen, d_m)) * step(0.15, ax) * step(ax, W - 0.15);
                ap_vis = ap_vis * (1.0 - m_sh * 0.90);
            }
            if (blind_drop > 0.04) {
                let blind_bot = H * (1.0 - blind_drop * 0.94);
                let in_blind = rm_ss(blind_bot - pen, blind_bot + pen, ay);
                if (in_blind > 0.002) {
                    var b_pass = 0.08;
                    if (blind_venetian) {
                        let slat_p = 0.044;
                        let pen_fade = 1.0 - rm_ss(slat_p * 0.35, slat_p * 1.4, pen);
                        let slat_f = fract(ay / slat_p);
                        let slat_gap = rm_ss(0.58, 0.72, slat_f) * (1.0 - rm_ss(0.90, 0.98, slat_f));
                        b_pass = mix(0.24, slat_gap, pen_fade);
                    }
                    ap_vis = ap_vis * mix(1.0, b_pass, in_blind);
                }
            }
        }
        let l_room = normalize(-rm_ws_sun_in);
        let nl = max(dot(n_hit, l_room), 0.0);
        if (ap_vis > 0.001 && nl > 0.001) {
            let sun_e = look.key.xyz * (rm_ws_sun_vis * tv_in * ap_vis * nl);
            direct_rad = (albedo / LK_PI) * sun_e;
            let r_eff = clamp(rough, 0.08, 0.96);
            let f0_int = mix(0.04, 0.07, 1.0 - r_eff);
            if (SF_ONE_BRDF) {
                let spec_brdf_rgb = min(lk_ggx(n_hit, v_room, l_room, vec3<f32>(f0_int), r_eff), vec3<f32>(8.0));
                direct_rad = direct_rad + sun_e * spec_brdf_rgb;
            } else {
                let h_vec = normalize(l_room + v_room);
                let ndh = max(dot(n_hit, h_vec), 0.0);
                let ndv = max(dot(n_hit, v_room), 0.04);
                let vdh = max(dot(v_room, h_vec), 0.0);
                let a2 = r_eff * r_eff * r_eff * r_eff;
                let denom = ndh * ndh * (a2 - 1.0) + 1.0;
                let d_ggx = a2 / (LK_PI * max(denom * denom, 1e-4));
                let f_sch = f0_int + (1.0 - f0_int) * pow(1.0 - vdh, 5.0);
                let k_g = (r_eff + 1.0) * (r_eff + 1.0) * 0.125;
                let g_v = ndv / (ndv * (1.0 - k_g) + k_g);
                let g_l = nl / (nl * (1.0 - k_g) + k_g);
                let spec_brdf = min((d_ggx * f_sch * g_v * g_l) / max(4.0 * ndv * nl, 0.02), 8.0);
                direct_rad = direct_rad + sun_e * spec_brdf;
            }
        }
    }
    let win_area = max(W * H, 0.35);
    let sky_solid = clamp(1.0 / (1.0 + (p.z * p.z) / (win_area * 0.78)), 0.05, 1.0);
    let to_win = normalize(vec3<f32>(W * 0.5 - p.x, H * 0.65 - p.y, -max(p.z, 0.25)));
    let face_win = 0.28 + 0.72 * max(dot(n_hit, to_win), 0.0);
    let sky_e = rm_ws_sky_irr * (tv_in * 0.62 * sky_solid * face_win);
    var bounce_e = vec3<f32>(0.0);
    if (rm_ws_sun_vis > 0.005 && sun_into > 0.02) {
        let open_share = max(1.0 - blind_drop * 0.68 - (curt_lr.x + curt_lr.y) * 0.5, 0.12);
        let uz = clamp(p.z / max(depth, 1.0), 0.0, 1.0);
        let up_b = 0.55 + 0.45 * max(-n_hit.y, 0.0) + 0.20 * (1.0 - abs(n_hit.y));
        bounce_e = look.key.xyz * vec3<f32>(1.06, 0.94, 0.80) * (rm_ws_sun_vis * sun_into * tv_in * 0.19 * open_share * up_b * mix(1.0, 0.36, uz));
    }
    if (RM_REAL_WIN) {
        let open_r = clamp(1.0 - blind_drop * 0.94 - (curt_lr.x + curt_lr.y), 0.05, 1.0);
        return direct_rad + (albedo / LK_PI) * rw_room_light(p, n_hit, W, H, depth, open_r, tv_in, tv_in < 0.6);
    }
    return direct_rad + (albedo / LK_PI) * (sky_e + bounce_e);
}

// sf:HYBRID_ROOMS&ROOM_PEOPLE+
// (`--room-people`) the open floor a curtain wall's cell is part of (`rm_office_floor`): 1 when it is,
// the cell's number and width, the floor's draw
var<private> rp_strip: vec4<f32> = vec4<f32>(0.0);
// sf:HYBRID_ROOMS+
/// Stage 2 Tier B distortion-free 5-wall box + 3-card front-to-back parallax room
/// sampled from the Cycles-baked dual BC7 atlas (`rm_atlas` + `rm_atlas_nrd`).
fn rm_hybrid_room(
    local: vec2<f32>,
    size: vec2<f32>,
    dir: vec3<f32>,
// sf:HYBRID_ROOMS&!WINDOW_GLASS+
    seed: f32,
// sf:HYBRID_ROOMS+
// sf:HYBRID_ROOMS&WINDOW_GLASS+
    seed_in: f32,
// sf:HYBRID_ROOMS+
    shop: f32,
    office: f32,
    is_ground: bool,
    distance: f32,
    lit_in: f32,
    level_in: f32,
    env: vec4<f32>,
    work: vec4<f32>,
    shop_lit: f32,
    shop_rad: vec3<f32>,
    forced_room: i32,
) -> RmOut {
// sf:HYBRID_ROOMS&WINDOW_GLASS+
    // (`--window-glass`) an office floor's tenant zone (`rm_office_floor` sets `wg_zone_seed`): one
    // room, depth, blind and lamp along the zone, each 3 m cell only mirrored on its own
    let rw_single = RM_REAL_WIN && wg_zone_seed >= 0.0 && rm_h(wg_zone_seed, 91.0) < 0.5; // (`--real-windows`) single offices along the zone
    let seed = select(seed_in, wg_zone_seed, wg_zone_seed >= 0.0 && !rw_single);
// sf:HYBRID_ROOMS+
    var o: RmOut;
    let W = max(size.x, 0.12);
    let H = max(size.y, 0.12);
    let into = max(dir.z, 0.03);
    let along = dir.x;
    let up = dir.y;
    let v_room = normalize(-vec3<f32>(along, up, into));

    // Room theme selection (0..8 office, 8..16 SF residential, 16..18 tower lobby, 18..24 retail)
// sf:HYBRID_ROOMS&!ROOM_PEOPLE&!WINDOW_HABITS+
    let lobby = is_ground && (office > 0.5 || (shop > 0.5 && H >= 2.65 && rm_h(seed, 53.0) < 0.48)) && forced_room < 0;
// sf:HYBRID_ROOMS&ROOM_PEOPLE|HYBRID_ROOMS&WINDOW_HABITS+
    // (window_identity.wgsl) a window that has an identity is what that says
    let lobby_own = is_ground && (office > 0.5 || (shop > 0.5 && H >= 2.65 && rm_h(seed, 53.0) < 0.48)) && forced_room < 0;
    let lobby = select(lobby_own, wi.kind == 3u, wi.key != 0u);
// sf:HYBRID_ROOMS+
    var room_i = forced_room;
    if (room_i < 0) {
        if (lobby) {
            room_i = 16i + i32(floor(rm_h(seed, 52.0) * 2.0)) % 2i;
        } else if (shop > 0.5) {
            room_i = 18i + i32(floor(rm_h(seed, 52.0) * 6.0)) % 6i;
        } else if (office > 0.5) {
            room_i = i32(floor(rm_h(seed, 52.0) * 8.0)) % 8i;
        } else {
            room_i = 8i + i32(floor(rm_h(seed, 52.0) * 8.0)) % 8i;
        }
    } else {
        room_i = clamp(room_i, 0i, 23i);
    }
    let layer0 = room_i * 2i;
    let layer1 = layer0 + 1i;
// sf:HYBRID_ROOMS&!WINDOW_GLASS+
    let flip_x = rm_h(seed, 56.0) > 0.5 && !(RM_FURNISHED && room_i >= 16i); // (a shop's and a lobby's words are read from the street)
    let rw_cell = seed;
// sf:HYBRID_ROOMS+
// sf:HYBRID_ROOMS&WINDOW_GLASS+
    let flip_x = rm_h(seed_in, 56.0) > 0.5 && !(RM_FURNISHED && room_i >= 16i); // (a shop's and a lobby's words are read from the street)
    let rw_cell = seed_in;
// sf:HYBRID_ROOMS+
    let is_res_home = shop < 0.5 && office < 0.5 && !lobby;

    // 3D room box bounds in window-local coordinates (metres)
    let sill = select(mix(0.75, 0.25, shop), 0.12, lobby);
    let ceil_pad = select(mix(0.32, 0.65, shop), 0.95, lobby);
    var floor_y = -sill;
    var ceil_y = H + ceil_pad;
    var RH = max(ceil_y - floor_y, 2.2);
    var pad_x = select(mix(clamp(W * 0.45, 0.45, 1.6), 0.55, shop), clamp(W * 0.55, 0.7, 2.0), lobby);
    var RW = max(W + 2.0 * pad_x, 2.2);
    var right_x = W + pad_x; // the right wall, from the window's left edge
    var depth = mix(mix(3.2, 5.0, rm_h(seed, 6.0)), mix(5.2, 8.2, rm_h(seed, 6.0)), shop);
    if (office > 0.5) {
        depth = mix(6.0, 10.2, rm_h(seed, 6.0));
    }
    if (lobby) {
        depth = mix(7.5, 11.5, rm_h(seed, 6.0));
    }
    // (`--furnished-rooms`, furnished_rooms.wgsl) a home's room at its own size, the window somewhere
    // along its front wall; and the lamps' level by night, as the first set of rooms had it on
    // average (its light, 0.08 + 1.65 a, over the surfaces of each kind's rooms)
    if (RM_FURNISHED && is_res_home) {
        let own = fr_home(room_i, W, H, rm_h(rw_cell, 88.0));
        pad_x = own.left;
        floor_y = -own.sill;
        ceil_y = own.size.y - own.sill;
        RW = own.size.x;
        RH = own.size.y;
        depth = own.size.z;
        right_x = RW - pad_x;
    }
    let fr_level = select(select(select(1.23, 1.08, shop > 0.5), 1.27, lobby), select(1.09, 0.5, RM_REAL_WIN), is_res_home) * FR_BRIGHT[room_i];

    // Window covering parameters resolved up-front so interior shadows and glass coverings align 1:1
// sf:HYBRID_ROOMS&!WINDOW_HABITS+
    let style = rm_h(seed, 30.0);
// sf:HYBRID_ROOMS&WINDOW_HABITS+
    let style = select(rm_h(seed, 30.0), 1.0, is_res_home); // (`--window-habits`) a home's covering is `wh_c`
// sf:HYBRID_ROOMS+
    var blind_drop = 0.0;
    var blind_venetian = false;
    var curt_lr = vec2<f32>(0.0);
    let tv_in = select(0.76, 0.48, office > 0.5 && !lobby);
    if (!lobby && shop < 0.5) {
        if (office > 0.5) {
            var hb = style < FG_OFFICE_BLINDS;
            var dr = mix(0.12, 0.88, rm_h(seed, 34.0));
            if (RM_BLIND_RUNS && rm_run_seed >= 0.0) {
                hb = rm_h(rm_run_seed, 30.0) < 0.55;
                dr = 0.22 + 0.24 * floor(rm_h(rm_run_seed, 34.0) * 3.0) + (rm_h(seed, 34.0) - 0.5) * 0.14;
            }
            if (RM_REAL_WIN) {
                // (`--real-windows`) one blind to each window module, at the drop its own desk left it
                let mod_n = select(max(round(W / FG_MODULE_M), 1.0), tw_room().y, tw.found);
                let mod_i = clamp(floor(local.x / W * mod_n), 0.0, mod_n - 1.0);
                dr = rw_blind_drop(rm_h(fract(rw_cell + mod_i * 0.2360680), 34.0), rm_h(seed, 34.0));
                hb = dr > 0.0;
            }
            if (hb && dr > 0.04) {
                blind_drop = dr;
                blind_venetian = rm_h(seed, 35.0) >= FG_SOLAR_SCREENS;
            }
        } else if (style < 0.30) {
            curt_lr = vec2<f32>(mix(0.12, 0.30, rm_h(seed, 31.0)), mix(0.12, 0.30, rm_h(seed, 32.0)));
        } else if (style < 0.50) {
            blind_drop = mix(0.15, 0.68, rm_h(seed, 34.0));
            blind_venetian = true;
        }
    }
// sf:HYBRID_ROOMS&WINDOW_HABITS+
    // (`--window-habits`, window_habits.wgsl) a home's covering, and the television on in it
    let wh_id = select(bitcast<u32>(rm_step(rw_cell)), wi.key, wi.key != 0u);
    let wh_size = vec3<f32>(RW, RH, depth);
    let wh_off = vec3<f32>(pad_x, -floor_y, 0.0);
    var wh_c: WhCover;
    var wh_s: WhScreen;
    var wh_lit = vec3<f32>(0.0); // what the screen lights, lux on its albedo
    if (is_res_home) {
        wh_c = wh_cover(wh_id);
        blind_drop = select(wh_c.drop, 0.0, wh_c.kind == 4u); // (a sheer lets the sun by)
        blind_venetian = wh_c.kind == 1u;
        curt_lr = wh_c.lr;
        if (env.x > 0.0 && wi.key != 0u) {
            wh_s = wh_screen(wi.lamp, wi.lit, vec3<f32>(RW, RH, WI_DEPTH[0]));
        } else if (env.x > 0.0) {
            wh_s = wh_screen(wh_id, lit_in, wh_size);
        }
    }
// sf:HYBRID_ROOMS+
    let has_sash = is_res_home && W >= 0.45 && H >= 0.55 && !rm_sash_off;

    // 5-wall ray-box intersection (Back, distinct Left & Right, Ceiling, Floor) — pure ALU
    let to_side = select(local.x + pad_x, right_x - local.x, along >= 0.0) / max(abs(along), 1e-4);
    let to_fc = select(max(local.y - floor_y, 0.01), max(ceil_y - local.y, 0.01), up >= 0.0) / max(abs(up), 1e-4);
    let to_back = depth / into;
    let t_box = min(min(to_side, to_fc), to_back);
    let hit_back = to_back <= min(to_side, to_fc);
    let hit_side = !hit_back && (to_side <= to_fc);
    let hit_ceil = !hit_back && !hit_side && (up >= 0.0);

    let fix_gain = select(select(1.65, 2.15, office > 0.5), 2.35, lobby || shop > 0.5);
    let day_self_scale = select(select(0.0, 0.95, office > 0.5), 1.35, lobby || shop > 0.5);

    // Front-to-back 3-card sweep (Card 0: 0.14 D < 120 m, Card 1: 0.42 D < 240 m, Card 2: 0.72 D < 160 m)
    // with alpha early-out (> 0.96) skipping remaining cards AND the 5-wall shell taps.
    var acc_day = vec3<f32>(0.0);
    var acc_night = vec3<f32>(0.0);
    var acc_day_self = 0.0;
    var acc_alb = vec3<f32>(0.0);
    var rw_alb = vec3<f32>(0.0); // (`--real-windows`) the same under the lamps alone (`rw_lamp_share`)
    var acc_a = 0.0;
// sf:HYBRID_ROOMS&WINDOW_GLASS+
    // (`--window-glass`) a lamp in a home or a shop (offices keep their troffers, the atlas's):
    // a table or floor lamp's shade at 1.0-1.5 m, or a pendant 0.55 m under the ceiling, somewhere
    // across the room and 35-85 % of the way to the back; its pool on the walls and furniture
    // round it, its shade seen where the eye's ray passes it (and the cards in front do not hide it)
    let wg_lk = rm_h(seed, 82.0);
    let wg_has_lamp = office < 0.5 && !lobby && wg_lk < select(0.72, 0.45, shop > 0.5) && !RM_FURNISHED; // (furnished rooms have their own)
    let wg_lamp = vec3<f32>(
        mix(-0.6 * pad_x, W + 0.6 * pad_x, rm_h(seed, 83.0)),
        select(floor_y + mix(1.0, 1.5, rm_h(seed, 84.0)), ceil_y - 0.55, wg_lk < 0.22),
        depth * mix(0.35, 0.85, rm_h(seed, 85.0)),
    );
    let rw_home = RM_REAL_WIN && is_res_home;
    var rw_l: RwLamps;
    rw_l.lo = vec3<f32>(-pad_x, floor_y, 0.0);
    rw_l.hi = vec3<f32>(right_x, ceil_y, depth);
    rw_l.a_down = !wg_has_lamp || wg_lk < 0.22;
    let rw_both = !rw_l.a_down && rm_h(seed, 86.0) > 0.55;
    let rw_ceil = vec3<f32>(W * 0.5, ceil_y - 0.14, depth * 0.5);
    rw_l.a = vec4<f32>(select(rw_ceil, wg_lamp, wg_has_lamp), select(1.0, 0.4, rw_both));
    rw_l.b = vec4<f32>(rw_ceil, select(0.0, 0.6, rw_both));
    let rw_keep = select(0.12, 0.42, rm_h(seed, 87.0) > 0.9);
    var wg_hide = 0.0;
    var wg_cov = 0.0;
// sf:HYBRID_ROOMS+
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
    // (`--room-people`) whoever the eye's ray meets in the room, lit as its furniture is
    // (room_people.wgsl); nobody in a shop that is shut
    let rp_at = vec3<f32>(local.x + pad_x, local.y - floor_y, 0.0);
    let rp_dir = vec3<f32>(along, up, into);
    let rp_size = vec3<f32>(RW, RH, depth);
    var rp_off = vec3<f32>(0.0); // from this room's space to its people's
    var rp_room: RpRoom;
    if (wi.key != 0u) {
        rp_room = rp_behind(wi, rp_dir, distance);
        if (RM_FURNISHED && is_res_home) { rp_room.enter.y = rp_at.y; } // (they stand on this room's floor)
        rp_off = rp_room.enter - rp_at;
        rp_room.lo = rp_off;
        rp_room.hi = rp_off + rp_size;
    } else {
        let rp_shut = shop > 0.5 && (shop_lit == 0.0 || (rm_w5.x > 0.5 && rm_w5.z > 0.5));
        let rp_strip_on = rp_strip.x > 0.5;
        rp_room = RpRoom(
            rp_at, rp_dir, rp_size, vec2<f32>(pad_x, pad_x + W),
            bitcast<u32>(rm_step(select(rw_cell, rp_strip.w, rp_strip_on))), select(select(select(0u, 2u, office > 0.5), 1u, shop > 0.5), 3u, lobby),
            select(select(clamp(lit_in, 0.0, 1.0), 1.0, lobby || shop_lit > 0.5), 0.0, rp_shut), select(env.x, 1.0, rp_shut),
            distance, select(vec4<f32>(0.0), vec4<f32>(rp_strip.yz, 8.0, 0.0), rp_strip_on), vec3<f32>(0.0), rp_size,
        );
    }
// sf:HYBRID_ROOMS&ROOM_PEOPLE&WINDOW_HABITS+
    if (wh_s.lm > 0.0) { rp_room.lit = 1.0; }
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
    var who = rp_meet(rp_room);
    rp_shift(&who, -rp_off);
    if (who.a > 0.0) {
        let wp = who.p + vec3<f32>(-pad_x, floor_y, 0.0);
        who.day = rm_hyb_shade_point(wp, who.n, v_room, who.alb, 0.85, W, H, depth, blind_drop, blind_venetian, curt_lr, has_sash, tv_in);
        let lm = (0.28 + 0.56 * (0.5 + 0.5 * who.p.y / RH)) * (0.65 + 0.35 * max(who.n.y, 0.0)) * mix(1.0, 0.72, who.p.z / depth);
        who.night = who.alb * (0.10 + lm * 1.45);
        if (SF_PHOTOREAL && shop > 0.5 && !lobby) {
            who.night = who.alb * (0.16 + lm * 1.98) * vec3<f32>(1.05, 0.98, 0.88);
        }
        if (RM_REAL_WIN) { who.lamp = who.alb * rw_lamp_share(who.p.z, 1.0, 0.82, shop); }
// sf:HYBRID_ROOMS&ROOM_PEOPLE&WINDOW_GLASS+
        if (rw_home) {
            let e = rw_lamp_at(rw_l, rw_l.a, rw_l.a_down, wp, who.n) + rw_lamp_at(rw_l, rw_l.b, true, wp, who.n) + rw_corner(rw_l, wp, who.n);
            who.night = who.alb * (e * RW_LAMP_MEAN);
        }
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
        if (RM_FURNISHED) { who.night = who.alb * fr_level; }
    }
// sf:HYBRID_ROOMS+

    for (var ci = 0; ci < 3; ci = ci + 1) {
        if (acc_a > 0.96) {
            break;
        }
        let max_d = select(select(120.0, 240.0, ci == 1), 160.0, ci == 2);
        if (distance >= max_d) {
            continue;
        }
        let zf = select(select(RM_HYB_CARD_Z.x, RM_HYB_CARD_Z.y, ci == 1), RM_HYB_CARD_Z.z, ci == 2);
        let zc = depth * zf;
        let tc = zc / into;
        if (tc <= 0.0 || tc >= t_box) {
            continue;
        }
        let cx = local.x + along * tc;
        let cy = local.y + up * tc;
        let cu_raw = (cx + pad_x) / RW;
        let cv_raw = 1.0 - (cy - floor_y) / RH;
        if (cu_raw <= 0.005 || cu_raw >= 0.995 || cv_raw <= 0.005 || cv_raw >= 0.995) {
            continue;
        }
        let cuv = vec2<f32>(select(cu_raw, 1.0 - cu_raw, flip_x), cv_raw);
        let fp_c = (distance + tc) * work.y / into;
        let lod_c = log2(max(fp_c * RM_HYB_WALL_PX / max(RW, RH), 1.0));
        let qx_c = select(1.0, 0.0, ci == 1);
        let qy_c = select(0.0, 1.0, ci >= 1);
        var cc = rm_hyb_sample_c(layer1, qx_c, qy_c, cuv, lod_c);
        if (RM_REAL_WIN && is_res_home && !RM_FURNISHED) { cc = vec4<f32>(rw_home_paint(cc.rgb, 0.45), cc.a); }
        let fade_lo = select(select(88.0, 170.0, ci == 1), 120.0, ci == 2);
        let c_fade = 1.0 - rm_ss(fade_lo, max_d, distance);
        let ca = cc.a * c_fade;
        if (ca <= 0.015) {
            continue;
        }
        // Only tap secondary NRD atlas where card coverage is non-zero
        let cn = rm_hyb_sample_n(layer1, qx_c, qy_c, cuv, lod_c);
        let tn = rm_hyb_unpack_tn(cn.rg);
        let n_card = normalize(vec3<f32>(select(tn.x, -tn.x, flip_x), tn.y, -tn.z));
        let c_day = rm_hyb_shade_point(
            vec3<f32>(cx, cy, zc), n_card, v_room, cc.rgb, cn.b,
            W, H, depth, blind_drop, blind_venetian, curt_lr, has_sash, tv_in,
        );
        let card_lm = (0.28 + 0.56 * (1.0 - cv_raw * 0.50)) * (0.65 + 0.35 * max(n_card.y, 0.0)) * mix(1.0, 0.72, zf);
        var c_night = cc.rgb * (0.10 + card_lm * 1.45) + vec3<f32>(cn.a * fix_gain);
        if (SF_PHOTOREAL && shop > 0.5 && !lobby) {
            // Enrich foreground/mid-depth storefront shelf, counter & merchandise parallax cards (card6 Pin 2)
            c_night = cc.rgb * (0.16 + card_lm * 1.98) * vec3<f32>(1.05, 0.98, 0.88) + vec3<f32>(min(cn.a * fix_gain, 1.45));
        }
// sf:HYBRID_ROOMS&WINDOW_GLASS+
        if (rw_home) {
            let rp = vec3<f32>(cx, cy, zc);
            let e = rw_lamp_at(rw_l, rw_l.a, rw_l.a_down, rp, n_card) + rw_lamp_at(rw_l, rw_l.b, true, rp, n_card) + rw_corner(rw_l, rp, n_card);
            c_night = cc.rgb * (e * RW_LAMP_MEAN) + vec3<f32>(cn.a * fix_gain);
        }
// sf:HYBRID_ROOMS+
        // (its lamps' shadows and pools are in the furniture's colour)
        if (RM_FURNISHED) { c_night = cc.rgb * fr_level + vec3<f32>(cn.a * select(fix_gain, FR_SHADE, is_res_home)); }
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
        if (who.a > 0.0 && who.p.z < zc) {
            rp_over(&who, depth, &acc_day, &acc_night, &acc_alb, &rw_alb, &acc_a);
        }
// sf:HYBRID_ROOMS+
        let w = (1.0 - acc_a) * ca;
        acc_day = acc_day + c_day * w;
        acc_night = acc_night + c_night * w;
        acc_day_self = acc_day_self + cn.a * day_self_scale * w;
        acc_alb = acc_alb + cc.rgb * mix(0.94, 0.50, sqrt(zf)) * w;
        if (RM_REAL_WIN) { rw_alb = rw_alb + cc.rgb * (rw_lamp_share(zc, 1.0, 0.82, shop) * w); }
        acc_a = acc_a + w;
// sf:HYBRID_ROOMS&WINDOW_GLASS+
        if (zc < wg_lamp.z) {
            wg_hide = wg_hide + w;
        }
// sf:HYBRID_ROOMS&WINDOW_HABITS+
        if (wh_s.lm > 0.0) {
            wh_lit = wh_lit + cc.rgb * (wh_screen_e(wh_s, wh_size, vec3<f32>(cx, cy, zc) + wh_off, n_card) * w);
        }
// sf:HYBRID_ROOMS+
    }

// sf:HYBRID_ROOMS&ROOM_PEOPLE+
    if (who.a > 0.0) {
        rp_over(&who, depth, &acc_day, &acc_night, &acc_alb, &rw_alb, &acc_a);
    }
// sf:HYBRID_ROOMS&ROOM_PEOPLE&WINDOW_GLASS+
    if (who.p.z < wg_lamp.z) {
        wg_hide = wg_hide + rp_shown;
    }
// sf:HYBRID_ROOMS&ROOM_PEOPLE&WINDOW_HABITS+
    if (wh_s.lm > 0.0 && rp_shown > 0.0) {
        wh_lit = wh_lit + who.alb * (wh_screen_e(wh_s, wh_size, who.p, who.n) * rp_shown);
    }
// sf:HYBRID_ROOMS+
    // 5-Wall Shell sampling (skipped cleanly when foreground cards already occluded > 96%)
    var ws_rad = acc_day;
    var night_col = acc_night;
    var day_self = acc_day_self;
    var day_alb = acc_alb;
    if (acc_a <= 0.96) {
        let px = clamp(local.x + along * t_box, -pad_x, right_x);
        let py = clamp(local.y + up * t_box, floor_y, ceil_y);
        let pz = clamp(into * t_box, 0.0, depth);
        let cos_inc = max(select(select(abs(up), abs(along), hit_side), into, hit_back), 0.08);
        let fp_box = (distance + t_box) * work.y / cos_inc;
        let lod_box = log2(max(fp_box * RM_HYB_WALL_PX / max(RW, RH), 1.0));

        let ux_room = clamp((px + pad_x) / RW, 0.0, 1.0);
        let ux_flip = select(ux_room, 1.0 - ux_room, flip_x);
        let vy_wall = clamp(1.0 - (py - floor_y) / RH, 0.0, 1.0);
        let uz_depth = clamp(pz / depth, 0.0, 1.0);

        var shell_c = vec4<f32>(0.2, 0.2, 0.2, 0.0);
        var shell_n = vec4<f32>(0.5, 0.5, 0.8, 0.35);
        var n_shell = vec3<f32>(0.0, 1.0, 0.0);
        var day_face = 0.72;
        var fr_face = 0; // (furnished_rooms.wgsl)
        if (hit_back) {
            let buv = vec2<f32>(ux_flip, vy_wall);
            shell_c = rm_hyb_sample_c(layer0, 0.0, 0.0, buv, lod_box);
            shell_n = rm_hyb_sample_n(layer0, 0.0, 0.0, buv, lod_box);
            let tn = rm_hyb_unpack_tn(shell_n.rg);
            n_shell = normalize(vec3<f32>(select(tn.x, -tn.x, flip_x), tn.y, -tn.z));
            day_face = 0.82;
        } else if (hit_side) {
            let hit_left = along < 0.0;
            // Distinct Left (Q10) and Right (Q01) walls; under flip_x swap Left/Right quadrants.
            let use_left_q = (hit_left && !flip_x) || (!hit_left && flip_x);
            let qx_s = select(0.0, 1.0, use_left_q);
            fr_face = select(2, 1, use_left_q);
            let qy_s = select(1.0, 0.0, use_left_q);
            let suv = vec2<f32>(uz_depth, vy_wall);
            shell_c = rm_hyb_sample_c(layer0, qx_s, qy_s, suv, lod_box);
            shell_n = rm_hyb_sample_n(layer0, qx_s, qy_s, suv, lod_box);
            let tn = rm_hyb_unpack_tn(shell_n.rg);
            n_shell = normalize(vec3<f32>(select(-tn.z, tn.z, hit_left), tn.y, tn.x));
            day_face = 0.64;
        } else if (hit_ceil) {
            let cuv = vec2<f32>(ux_flip, uz_depth);
            shell_c = rm_hyb_sample_c(layer0, 1.0, 1.0, cuv, lod_box);
            shell_n = rm_hyb_sample_n(layer0, 1.0, 1.0, cuv, lod_box);
            let tn = rm_hyb_unpack_tn(shell_n.rg);
            n_shell = normalize(vec3<f32>(select(tn.x, -tn.x, flip_x), -tn.z, -tn.y));
            day_face = 0.52;
            fr_face = 3;
        } else {
            let fuv = vec2<f32>(ux_flip, uz_depth);
            shell_c = rm_hyb_sample_c(layer1, 0.0, 0.0, fuv, lod_box);
            shell_n = rm_hyb_sample_n(layer1, 0.0, 0.0, fuv, lod_box);
            let tn = rm_hyb_unpack_tn(shell_n.rg);
            n_shell = normalize(vec3<f32>(select(tn.x, -tn.x, flip_x), tn.z, -tn.y));
            day_face = 0.95;
            fr_face = 4;
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
            shell_c = vec4<f32>(shell_c.rgb * rp_floor(vec2<f32>(px + pad_x, pz)), shell_c.a);
// sf:HYBRID_ROOMS+
        }
        var fr_lamps = 1.0;
        if (RM_FURNISHED) {
            // the paint by itself, and beside it the lamps' light as it fell there
            let own = fr_wall(shell_c.rgb, shell_n.a, room_i, fr_face);
            shell_c = vec4<f32>(own.paint, shell_c.a);
            fr_lamps = own.lamps;
        } else if (RM_REAL_WIN && is_res_home) {
            shell_c = vec4<f32>(rw_home_paint(shell_c.rgb, select(select(0.12, 0.42, rm_h(seed, 87.0) > 0.9), 0.7, !hit_back && !hit_side && !hit_ceil)), shell_c.a);
        }
        let s_day = rm_hyb_shade_point(
            vec3<f32>(px, py, pz), n_shell, v_room, shell_c.rgb, shell_n.b,
            W, H, depth, blind_drop, blind_venetian, curt_lr, has_sash, tv_in,
        );
// sf:HYBRID_ROOMS&!WINDOW_GLASS+
        let fix_c = select(shell_c.a * fix_gain, min(shell_c.a * fix_gain, 0.65), SF_PHOTOREAL && shop > 0.5 && !lobby);
        var s_night = shell_c.rgb * (0.08 + shell_n.a * 1.65) + vec3<f32>(fix_c);
// sf:HYBRID_ROOMS&WINDOW_GLASS+
        let fix_c = select(shell_c.a * fix_gain, min(shell_c.a * fix_gain, 0.65), SF_PHOTOREAL && shop > 0.5 && !lobby);
        var s_night = shell_c.rgb * (0.08 + shell_n.a * 1.65) + vec3<f32>(fix_c);
        if (rw_home && !RM_FURNISHED) {
            let rp = vec3<f32>(px, py, pz);
            var lit_a = rw_lamp_at(rw_l, rw_l.a, rw_l.a_down, rp, n_shell);
            // the furniture's shadow: the far card's own outline where it stands between lamp and wall
            let zc = depth * RM_HYB_CARD_Z.z;
            if (lit_a > 0.02 && distance < 120.0 && (rw_l.a.z - zc) * (rp.z - zc) < 0.0) {
                let q = mix(rw_l.a.xyz, rp, (zc - rw_l.a.z) / (rp.z - rw_l.a.z));
                let su = (q.x + pad_x) / RW;
                let sv = 1.0 - (q.y - floor_y) / RH;
                if (su > 0.01 && su < 0.99 && sv > 0.01 && sv < 0.99) {
                    // (the lamp is a hand's width: the edge softens with the wall's distance behind)
                    let soft = log2(max(0.3 * abs(rp.z - zc) / max(abs(zc - rw_l.a.z), 0.2) * RM_HYB_WALL_PX / RW, 1.0));
                    lit_a = lit_a * (1.0 - 0.94 * rm_hyb_sample_c(layer1, 0.0, 1.0, vec2<f32>(select(su, 1.0 - su, flip_x), sv), max(soft, lod_box)).a);
                }
            }
            let e = lit_a + rw_lamp_at(rw_l, rw_l.b, true, rp, n_shell) + rw_corner(rw_l, rp, n_shell);
            s_night = shell_c.rgb * (e * RW_LAMP_MEAN);
        } else if (wg_has_lamp) {
            let to_l = wg_lamp - vec3<f32>(px, py, pz);
            let d2 = dot(to_l, to_l);
            let facing = 0.35 + 0.65 * max(dot(n_shell, to_l * inverseSqrt(max(d2, 1e-4))), 0.0);
            s_night = s_night + shell_c.rgb * (2.4 * facing / (1.0 + d2 / 0.7));
        }
// sf:HYBRID_ROOMS+
        if (RM_FURNISHED) { s_night = shell_c.rgb * (fr_lamps * fr_level) + vec3<f32>(select(fix_c, shell_c.a * FR_SHADE, is_res_home)); }
        let rem = 1.0 - acc_a;
// sf:HYBRID_ROOMS&WINDOW_HABITS+
        if (wh_s.lm > 0.0) {
            let q = vec3<f32>(px, py, pz) + wh_off;
            wh_lit = wh_lit + shell_c.rgb * (wh_screen_e(wh_s, wh_size, q, n_shell) * rem);
            // the screen itself, where the ray ends on it (cd/m2 are lux / pi)
            let on_it = abs(q - wh_s.at) - vec3<f32>(0.02, 0.5 * WH_SCREEN.y, 0.5 * WH_SCREEN.x);
            if (hit_side && max(on_it.x, max(on_it.y, on_it.z)) < 0.0) {
                wh_lit = wh_lit + vec3<f32>(wh_s.lm / (WH_SCREEN.x * WH_SCREEN.y) * rem);
            }
        }
// sf:HYBRID_ROOMS+
        ws_rad = ws_rad + s_day * rem;
        night_col = night_col + s_night * rem;
        day_self = day_self + shell_c.a * day_self_scale * rem;
        day_alb = day_alb + shell_c.rgb * day_face * mix(1.0, 0.34, sqrt(uz_depth)) * rem;
        if (RM_REAL_WIN) { rw_alb = rw_alb + shell_c.rgb * (rw_lamp_share(pz, select(1.0, 0.0, hit_back || hit_side || hit_ceil), select(day_face, fr_lamps * FR_FACE, RM_FURNISHED), shop) * rem); }
    }

    // Lighting state & Kelvin temperature (occupancy / office-zone / shop-light / lobby)
// sf:HYBRID_ROOMS&!WINDOW_HABITS+
    let lamp_tint = rm_atlas_lamp_tint(seed, office, shop, lobby);
// sf:HYBRID_ROOMS&WINDOW_HABITS+
    var lamp_tint = rm_atlas_lamp_tint(seed, office, shop, lobby);
    if (wi.key != 0u) { lamp_tint = mix(vec3<f32>(1.0), fg_lamp(wh_kelvin(wi.kind, wi.lamp)), 0.88); }
// sf:HYBRID_ROOMS+
    var lit = lit_in;
// sf:HYBRID_ROOMS&ROOM_PEOPLE|HYBRID_ROOMS&WINDOW_HABITS+
    if (wi.key != 0u && (wi.kind == 0u || wi.kind == 2u)) { lit = wi.lit; }
// sf:HYBRID_ROOMS+
    if (WL_ON && wl_near >= 0.0) {
        lit = wl_near; // (`--window-rule`) over the window habits' own answer
    }
    if (lobby) {
        lit = max(lit, select(0.88, 0.96, SF_AAA_DETAIL));
    }
    var light_rad = lamp_tint * level_in * select(0.28, 0.24, office > 0.5);
    if (lobby) {
        light_rad = lamp_tint * select(mix(0.36, 0.48, rm_h(seed, 59.0)), mix(0.76, 1.08, rm_h(seed, 59.0)), SF_AAA_DETAIL);
    }
    let rd_on = SF_ROOM_DEPTH && (skyu.flags.x & SKY_ROOM_DEPTH) != 0u && shop < 0.5 && office < 0.5;
    let lit_rooms = rd_on && SF_LIT_ROOMS && (skyu.flags.x & SKY_LIT_ROOMS) != 0u;
    let lit_share = select(0.0, max(skyu.night.z, skyu.more2.z), lit_rooms);
    if (lit_rooms) {
        light_rad = mix(light_rad, lamp_tint * level_in * RD_HOME_LUX * skyu.bloom_w2.z / (lk_practical_gain() * LK_PI), lit_share);
    }
    var use_shop_light = false;
    if (shop_lit >= 0.0 && !lobby) {
        use_shop_light = true;
        if (shop_lit > 0.5) {
            // Scale real SHOP_KIND window radiance down to calibrated interior surface luminance
            // (matching `rm_shop_pane`'s `SR_GAIN * RD_SHOP_SURFACE` scale instead of full window radiance).
            let shop_surf = select(1.0, RD_SHOP_SURFACE, SF_ROOM_DEPTH && (skyu.flags.x & SKY_ROOM_DEPTH) != 0u);
            light_rad = shop_rad * (SR_GAIN * shop_surf * select(0.85, 1.06, SF_PHOTOREAL));
            if (SF_PHOTOREAL) {
                light_rad = light_rad * vec3<f32>(1.07, 0.96, 0.82);
            }
            lit = 1.0;
// sf:HYBRID_ROOMS&SHOP_LUMINANCE+
            // (`--shop-luminance`) the room's surfaces under the light that gives the window its
            // luminance: the rule `rm_room` holds (`rm_shop_override.rgb / RM_SHOP_ROOM_MEAN`), in
            // place of SR_GAIN x RD_SHOP_SURFACE x 0.85 = 0.12 of it (and of the photoreal look's
            // warm cast: the light's colour is the trade's own). The pane's soft shoulder below
            // (`shop_cap`) stays.
            light_rad = shop_rad / RM_SHOP_ROOM_MEAN;
// sf:HYBRID_ROOMS+
        } else {
            let vacant = rm_w5.x > 0.5 && rm_w5.z > 0.5;
            lit = select(select(0.46, 0.74, SF_PHOTOREAL), 0.0, vacant);
            light_rad = select(vec3<f32>(1.0, 0.82, 0.50), lamp_tint, SF_AAA_DETAIL) * select(0.44, 0.68, SF_PHOTOREAL);
            if (SF_PHOTOREAL) {
                light_rad = light_rad * vec3<f32>(1.08, 0.94, 0.76);
            }
            use_shop_light = false;
        }
    } else if (shop > 0.5 && !lobby) {
        lit = max(lit, select(0.62, 0.86, SF_AAA_DETAIL));
        light_rad = select(vec3<f32>(1.0, 0.84, 0.56), lamp_tint, SF_AAA_DETAIL) * select(mix(0.32, 0.48, rm_h(seed, 59.0)), mix(0.68, 1.04, rm_h(seed, 59.0)), SF_AAA_DETAIL);
    }

    var night_base = night_col;
    if (SF_AAA_DETAIL && (lobby || (shop > 0.5 && !use_shop_light))) {
        night_base = max(night_col, day_alb * 0.34 + vec3<f32>(0.08));
    }
    light_rad = light_rad * (1.0 - look.sources.x); // every lamp of the room, whatever set it
    var radiance = night_base * light_rad;
    var day_room = (day_alb * 0.56 + lamp_tint * day_self * 0.38) * RM_DAY_DEPTH;

    // Window coverings at z = 0.065 m behind glass (matched 1:1 to projected shadows above)
    let z_cov = 0.065;
    let cov_xy = local + dir.xy / into * z_cov;
    let ux = clamp(cov_xy.x / W, 0.0, 1.0);
    let uy = clamp(cov_xy.y / H, 0.0, 1.0);
    let glass_fp = distance * work.y / into;
    let detail = 1.0 - rm_ss(90.0, 220.0, distance);
    // (`--window-daylight`) a covering at the glass takes the facade's sun and whole sky through the glass's Tv
    let ws_cov_e = select(
        look.key.xyz * (rm_ws_sun_vis * max(rm_ws_sun_in.z, 0.0) * tv_in) + rm_ws_sky_irr * (tv_in * 0.55),
        (look.key.xyz * (rm_ws_sun_vis * max(rm_ws_sun_in.z, 0.0)) + rm_ws_sky_irr) * tv_in,
        RM_WIN_DAYLIGHT,
    );
    // what the covering itself gets from the room, over the room's mean
    var rw_cov_e = 1.0;
// sf:HYBRID_ROOMS&WINDOW_GLASS+
    if (rw_home) {
        let cp = vec3<f32>(cov_xy, z_cov);
        let into_room = vec3<f32>(0.0, 0.0, 1.0);
        rw_cov_e = rw_lamp_at(rw_l, rw_l.a, rw_l.a_down, cp, into_room) + rw_lamp_at(rw_l, rw_l.b, true, cp, into_room) + rw_corner(rw_l, cp, into_room);
    }
// sf:HYBRID_ROOMS+
    if (!lobby && shop < 0.5) {
        if (office > 0.5) {
            let covered = select(0.0, rm_ss(1.0 - blind_drop - 0.015, 1.0 - blind_drop + 0.015, uy), blind_drop > 0.04);
            if (covered > 0.005) {
                let solar = !blind_venetian;
                let slat = fract(cov_xy.y / 0.044);
                let gap = select(rm_slats(0.74, 0.86, 0.18, slat, glass_fp, 0.044) * detail, FG_SCREEN_OPEN, solar);
                let bcol = select(mix(vec3<f32>(0.78, 0.77, 0.74), vec3<f32>(0.58, 0.59, 0.60), step(0.55, rm_h(seed, 36.0))), FG_SCREEN_COL, solar);
                let backlit = (0.34 + 0.36 * uy) * light_rad;
                radiance = mix(radiance, mix(bcol * backlit * 0.65, radiance * 0.72, gap), covered);
                day_room = mix(day_room, mix(bcol * (0.28 + 0.08 * uy), day_room * 0.62, gap), covered);
                day_self = day_self * (1.0 - covered * (1.0 - gap));
                ws_rad = mix(ws_rad, mix((bcol / LK_PI) * ws_cov_e * 0.78, ws_rad * 0.72, gap), covered);
// sf:HYBRID_ROOMS&WINDOW_HABITS+
                rm_cov_share = covered; // (an office's blinds hang before its near room too)
// sf:HYBRID_ROOMS+
            }
        } else if (style < 0.30) {
            let c_edge = max(1.0 - rm_ss(curt_lr.x - 0.02, curt_lr.x + 0.02, ux), rm_ss(1.0 - curt_lr.y - 0.02, 1.0 - curt_lr.y + 0.02, ux));
            if (c_edge > 0.005) {
                var fold = rm_filtered(sin(cov_xy.x * 16.0 + seed * 37.0) * 0.16 + sin(cov_xy.x * 6.5 + seed * 11.0) * 0.09, 0.0, glass_fp, 0.22) + 0.82;
                if (RM_REAL_WIN) { fold = rw_pleat(cov_xy, seed, glass_fp); }
                let ccol = mix(mix(vec3<f32>(0.80, 0.75, 0.65), vec3<f32>(0.48, 0.24, 0.20), step(0.64, rm_h(seed, 33.0))), vec3<f32>(0.28, 0.36, 0.46), step(0.84, rm_h(seed, 33.0)));
                radiance = mix(radiance, ccol * fold * light_rad * (0.48 * rw_cov_e) + radiance * 0.12, c_edge);
// sf:HYBRID_ROOMS&WINDOW_GLASS+
                wg_cov = c_edge;
// sf:HYBRID_ROOMS+
                day_room = mix(day_room, ccol * fold * 0.24, c_edge);
                ws_rad = mix(ws_rad, (ccol * fold / LK_PI) * ws_cov_e * 0.82, c_edge);
                rm_cov_share = c_edge;
            }
        } else if (style < 0.50) {
            let covered = rm_ss(1.0 - blind_drop - 0.015, 1.0 - blind_drop + 0.015, uy);
            if (covered > 0.005) {
                let slat = fract(cov_xy.y / 0.044);
                let gap = rm_slats(0.72, 0.84, 0.20, slat, glass_fp, 0.044) * detail;
                let bcol = mix(vec3<f32>(0.78, 0.75, 0.68), vec3<f32>(0.48, 0.35, 0.22), step(0.68, rm_h(seed, 36.0)));
                radiance = mix(radiance, mix(bcol * light_rad * (0.42 * rw_cov_e), radiance * 0.72, gap), covered);
// sf:HYBRID_ROOMS&WINDOW_GLASS+
                wg_cov = covered * (1.0 - gap);
// sf:HYBRID_ROOMS+
                day_room = mix(day_room, mix(bcol * 0.25, day_room * 0.58, gap), covered);
                ws_rad = mix(ws_rad, mix((bcol / LK_PI) * ws_cov_e * 0.80, ws_rad * 0.72, gap), covered);
                rm_cov_share = covered;
            }
        } else if (style < 0.62) {
            var fold = rm_filtered(sin(cov_xy.x * 19.0 + seed * 23.0) * 0.09, 0.0, glass_fp, 0.18) + 0.92;
            if (RM_REAL_WIN) { fold = mix(1.0, rw_pleat(cov_xy, seed, glass_fp), 0.6); }
            radiance = radiance * 0.55 + light_rad * vec3<f32>(0.26, 0.25, 0.23) * (fold * rw_cov_e);
// sf:HYBRID_ROOMS&WINDOW_GLASS+
            wg_cov = 0.8;
// sf:HYBRID_ROOMS+
            day_room = day_room * 0.55 + vec3<f32>(0.085, 0.082, 0.076) * fold;
            ws_rad = ws_rad * 0.52 + (vec3<f32>(0.78, 0.76, 0.72) * fold / LK_PI) * ws_cov_e * 0.34;
            rm_cov_share = 1.0;
        }
    }

// sf:HYBRID_ROOMS&WINDOW_HABITS+
    if (wh_c.kind != 0u) {
        // (`--window-habits`) a home's covering: how much of this point it covers, its folds, what is
        // seen past it, the lamps' and the screen's light through it, the day's off it
        var on_it = rm_ss(1.0 - wh_c.drop - 0.015, 1.0 - wh_c.drop + 0.015, uy);
        var fold = 1.0;
        var gap = wh_c.gap;
        if (wh_c.kind == 1u) {
            let edge = 1.0 - wh_c.gap;
            gap = rm_slats(edge - 0.06, edge + 0.06, wh_c.gap, fract(cov_xy.y / 0.044), glass_fp, 0.044);
            fold = 0.92;
        } else if (wh_c.kind == 2u) {
            on_it = max(1.0 - rm_ss(wh_c.lr.x - 0.02, wh_c.lr.x + 0.02, ux), rm_ss(1.0 - wh_c.lr.y - 0.02, 1.0 - wh_c.lr.y + 0.02, ux));
            fold = rw_pleat(cov_xy, seed, glass_fp);
        } else if (wh_c.kind == 4u) {
            fold = mix(1.0, rw_pleat(cov_xy, seed, glass_fp), 0.6);
        }
// sf:HYBRID_ROOMS&WINDOW_HABITS&COVERING_RELIEF+
        var relief = fold; // (the day's light alone shows the folds)
        if (wh_c.kind == 3u) {
            let s = wh_shade(wh_id, H - cov_xy.y, wh_c.drop * H, glass_fp);
            relief = mix(rm_leaning(-s.lean), rm_leaning(s.lean), s.up);
            let jamb = min(cov_xy.x, W - cov_xy.x);
            on_it = on_it * mix(rm_ss(s.side - 0.5 * glass_fp, s.side + 0.5 * glass_fp, jamb), 1.0, rm_ss(s.side, 4.0 * s.side, glass_fp));
        }
// sf:HYBRID_ROOMS&WINDOW_HABITS+
        let hid = on_it * (1.0 - gap);
        let past = 1.0 - hid;
        let hue = wh_c.col / max(dot(wh_c.col, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.02);
        let through = mix(vec3<f32>(1.0), hue, 0.6) * (wh_c.tau * fold * hid);
        radiance = radiance * past + through * light_rad * (RW_LAMP_MEAN * rw_cov_e);
        if (wh_s.lm > 0.0) {
            wh_lit = wh_lit * past + through * wh_screen_e(wh_s, wh_size, vec3<f32>(cov_xy, z_cov) + wh_off, vec3<f32>(0.0, 0.0, 1.0));
        }
// sf:HYBRID_ROOMS&WINDOW_HABITS&!COVERING_RELIEF+
        day_room = day_room * past + wh_c.col * (0.3 * fold * hid);
        ws_rad = ws_rad * past + (wh_c.col / LK_PI) * ws_cov_e * (0.85 * fold * hid);
// sf:HYBRID_ROOMS&WINDOW_HABITS&COVERING_RELIEF+
        day_room = day_room * past + wh_c.col * (0.3 * relief * hid);
        ws_rad = ws_rad * past + (wh_c.col / LK_PI) * ws_cov_e * (0.85 * relief * hid);
// sf:HYBRID_ROOMS&WINDOW_HABITS&WINDOW_GLASS+
        wg_cov = hid;
// sf:HYBRID_ROOMS&WINDOW_HABITS+
        rm_cov_share = on_it;
    }

// sf:HYBRID_ROOMS+
    // Perimeter frame contact AO + office structural columns
    let ex = min(local.x, W - local.x);
    let ey = min(local.y, H - local.y);
    let frame_ao = select(mix(0.42, 1.0, rm_ss(0.0, 0.10, min(ex, ey))), mix(0.76, 1.0, rm_ss(0.0, 0.08, ey)), rm_soft_frame);
    let top_head_ao = mix(select(0.60, 0.44, SF_AAA_DETAIL), 1.0, rm_ss(0.0, 0.28, H - local.y));
    day_room = day_room * frame_ao * top_head_ao;
    radiance = radiance * mix(0.68, 1.0, frame_ao);
    if (SF_AAA_DETAIL && office > 0.5 && !lobby && W >= 1.8 && distance < 220.0) {
        let t_col = 1.65 / into;
        if (t_col < t_box) {
            let cx = local.x + along * t_col;
            let cy = local.y + up * t_col;
            if (cy > floor_y && cy < ceil_y) {
                let col_u = abs(fract((cx + rm_h(seed, 73.0) * 5.4) / 5.4) - 0.5) * 5.4;
                let in_col = 1.0 - rm_ss(0.22, 0.28, col_u);
                day_room = mix(day_room, vec3<f32>(0.055, 0.06, 0.065), in_col * 0.82);
                radiance = mix(radiance, radiance * 0.18, in_col * 0.85);
                ws_rad = ws_rad * (1.0 - in_col * 0.85);
            }
        }
    }

    // Soft highlight roll-off
    let h_peak = max(max(max(radiance.x, radiance.y), radiance.z), 1e-4);
    if (!use_shop_light) {
        let ground_cap = select(0.50, 0.92, SF_AAA_DETAIL);
        let res_lit_cap = select(RD_LIT_CAP * 1.15, RD_LIT_CAP * 0.44, SF_AAA_DETAIL);
        var cap = select(select(0.32, ground_cap, lobby || shop > 0.5), mix(0.28, res_lit_cap, lit_share), rd_on);
        if (SF_PHOTOREAL) {
            // Preserve interior wall/ceiling/blind contrast in night office & apartment windows (card6)
            // instead of clipping whole panes into flat cream-white rectangles, and warm lobby interiors (card3).
            if (office > 0.5 && !lobby && shop < 0.5) {
                cap = cap * 0.76;
                let off_grad = (0.64 + 0.46 * rm_ss(0.10, 0.88, uy)) * (0.82 + 0.18 * rm_ss(0.0, 0.16, min(ux, 1.0 - ux)));
                radiance = radiance * off_grad * mix(vec3<f32>(1.04, 0.96, 0.86), vec3<f32>(0.94, 0.98, 1.05), rm_h(seed, 49.0));
            } else if (lobby) {
                radiance = radiance * vec3<f32>(1.14, 0.98, 0.78);
                day_room = day_room * vec3<f32>(0.98, 0.88, 0.74);
            } else if (shop > 0.5) {
                radiance = radiance * vec3<f32>(1.10, 0.98, 0.84);
            }
        }
        // (`--real-windows`) the camera's own shoulder holds a lamp's highlight: the walls near it are not levelled
        if (RM_REAL_WIN && (is_res_home || (office > 0.5 && !lobby))) { cap = cap * 5.0; }
        // an office is lit to its lux, a home in the evening to about 150 (ESTIMATE)
        if (RM_REAL_WIN && office > 0.5 && !lobby) {
            radiance = radiance * (RW_OFFICE_LUX / 150.0);
            cap = cap / (RW_OFFICE_LUX / 150.0); // (`h_peak` is from before the gain)
        }
        let over = h_peak / cap;
        radiance = radiance * pow(1.0 + over * over * over, -1.0 / 3.0);
    } else {
        var shop_cap = 0.95 * max(lk_practical_gain(), 1.0);
        if (SF_PHOTOREAL) {
            // Richer warm storefront shelf midtones with smoother highlight shoulder so bright
            // back walls never clip flat pure white while interior clutter glows (card6 Pin 2).
            shop_cap = 0.56 * max(lk_practical_gain(), 1.0);
            let over_p = h_peak / shop_cap;
            radiance = radiance * pow(1.0 + over_p * over_p, -0.5);
        } else {
            let over = h_peak / shop_cap;
            radiance = radiance * pow(1.0 + over * over * over, -1.0 / 3.0);
        }
    }
// sf:HYBRID_ROOMS&WINDOW_GLASS+
    // (`--window-glass`) lit rooms are not one brightness: a home's from one dim lamp to every
    // ceiling light on (-1.6..+0.9 EV, its own roll), an office zone's from a dimmed run to a bright
    // one (-0.7..+0.6 EV, the zone's roll), so a street's windows spread over 2-3 stops (INFERRED
    // from night photographs of lit facades); the roll-off above keeps only a bright room's highlights.
// sf:HYBRID_ROOMS&WINDOW_GLASS&!WINDOW_HABITS+
    let wg_ev = select(mix(-1.6, 0.9, rm_h(seed, 81.0)), mix(-0.7, 0.6, rm_h(seed, 81.0)), office > 0.5 || lobby);
// sf:HYBRID_ROOMS&WINDOW_GLASS&WINDOW_HABITS+
    let wg_roll = select(rm_h(seed, 81.0), bh_r(wi.lamp, 121u), wi.key != 0u);
    let wg_ev = select(mix(-0.7, 0.6, wg_roll), mix(-1.6, 0.9, wg_roll), is_res_home); // (as the near rooms')
// sf:HYBRID_ROOMS&WINDOW_GLASS+
    if (!use_shop_light) {
        radiance = radiance * exp2(wg_ev) * 1.35;
    }
    if (wg_has_lamp) {
        // the shade the eye's ray passes nearest: a lit fabric shade, ~0.17 m round, ~8x the room's
        // walls (a 60 W-equivalent lamp's shade reads 1-3 kcd/m2 against 50-150 cd/m2 walls, INFERRED)
        let ro = vec3<f32>(local.x, local.y, 0.0);
        let rd = vec3<f32>(along, up, into);
        let tl = dot(wg_lamp - ro, rd) / max(dot(rd, rd), 1e-5);
        if (tl > 0.0 && tl < t_box) {
            let dp = length(ro + rd * tl - wg_lamp);
            let shade = 1.0 - rm_ss(0.12, 0.19, dp);
            let halo = exp(-dp * dp / 0.09) * 0.22;
            let warm = mix(vec3<f32>(1.0), lamp_tint, 0.6) * vec3<f32>(1.0, 0.86, 0.66);
            // a curtain, blind or sheer between: the lamp is a glow on the fabric, not a shade (curtains glow)
            let fabric = exp(-dp * dp / 0.35) * 1.4;
            let seen = (shade * 8.0 + halo) * (1.0 - wg_cov) + fabric * wg_cov;
            radiance = radiance + warm * light_rad * (seen * (1.0 - 0.85 * min(wg_hide, 1.0)) * exp2(0.5 * wg_ev));
        }
    }
// sf:HYBRID_ROOMS+

    // Divided-light wood sash bars & meeting rail on residential windows
    var sash = 0.0;
    if (SF_AAA_DETAIL && has_sash && distance < 120.0 && !JN_ON) {
        let s_aa = max(glass_fp * 0.85, 0.008);
        let edge_bar = select(1.0 - rm_ss(0.032 - s_aa, 0.032 + s_aa, min(ex, ey)), 1.0 - rm_ss(0.042 - s_aa, 0.042 + s_aa, min(ex, ey)), rm_soft_frame);
        var rail_bar = 0.0;
        if (H >= 1.10) {
            let d_rail = abs(local.y - H * 0.54);
            rail_bar = 1.0 - rm_ss(0.022 - s_aa, 0.022 + s_aa, d_rail);
        }
        var mull_bar = 0.0;
        if (W >= 2.25) {
            let d_m = min(abs(local.x - W * 0.3333), abs(local.x - W * 0.6667));
            mull_bar = 1.0 - rm_ss(0.020 - s_aa, 0.020 + s_aa, d_m);
        } else if (W >= 1.35) {
            let d_m = abs(local.x - W * 0.5);
            mull_bar = 1.0 - rm_ss(0.020 - s_aa, 0.020 + s_aa, d_m);
        }
        let sash_fade = 1.0 - rm_ss(75.0, 120.0, distance);
        sash = max(edge_bar, max(rail_bar, mull_bar)) * sash_fade;
        radiance = radiance * (1.0 - 0.94 * sash);
        day_room = day_room * (1.0 - 0.85 * sash);
    }
    rm_sash_cov = sash;

    // Physical double-pane Fresnel transmission + distance fade
    let fresnel = rm_double_fresnel(into);
    let transmit = select(1.0 - fresnel, 1.0, TW_THROUGH); // (`--tower-glass`) the glass's own table takes it (`RwGlass.inside`)
    let far = select(rm_ss(150.0, 440.0, distance) * 0.50, 0.0, TW_THROUGH); // and a room is no darker from afar
    let show = transmit * (1.0 - far) * 0.96;
    let day_level = mix(0.76, 1.20, rm_h(seed, 3.0));
    o.day = vec4<f32>(min(day_room * day_level * 0.22, vec3<f32>(0.048)) * RM_DAY_THROUGH, show);

    var night_out = radiance * transmit * lit * env.x * select(lk_practical_gain(), 1.0, use_shop_light);
    if (SF_AAA_DETAIL && is_res_home && env.x > 0.05 && !RM_REAL_WIN) { // (a real pane's sky is its reflection's)
        let tw_fres = mix(0.24, 0.48, fresnel) * (1.0 - sash);
        let tw_sky = vec3<f32>(0.028, 0.052, 0.125) * lk_practical_gain() * 0.62;
        night_out = night_out * (0.76 - 0.30 * tw_fres) + tw_sky * tw_fres * env.x;
    }
// sf:HYBRID_ROOMS&WINDOW_HABITS+
    if (wh_s.lm > 0.0) {
        // the light of 1 lux on white, as `light_rad` holds a home's lamps
        let per_lux = mix(0.28 / RD_HOME_LUX, skyu.bloom_w2.z / (lk_practical_gain() * LK_PI), lit_share);
        night_out = night_out + wh_lit * fg_lamp(wh_s.kelvin) * (per_lux * lk_practical_gain() * transmit * env.x * mix(0.68, 1.0, frame_ao) * (1.0 - 0.94 * sash));
    }
// sf:HYBRID_ROOMS+
    let day_w = clamp(1.0 - env.x, 0.0, 1.0) * (1.0 - far);
    if (day_w > 0.01 && (lobby || office > 0.5 || shop > 0.5)) {
// sf:HYBRID_ROOMS&!WINDOW_HABITS+
        let day_lit_prob = select(select(0.76, 0.88, shop > 0.5), 0.98, lobby);
// sf:HYBRID_ROOMS&WINDOW_HABITS+
        let wh_h = wh_now(); // (`--window-habits`) offices' and shops' lamps by the hour
        let wh_prob = select(select(wh_h.x, wh_h.y, shop > 0.5), 0.98, lobby);
        let day_lit_prob = select(wh_prob, select(-1.0, 2.0, wh_by_day(wi.kind, wi.lamp) && !wi.empty), wi.key != 0u);
// sf:HYBRID_ROOMS+
        let day_on = select(0.0, 1.0, rm_h(seed, 57.0) < day_lit_prob) * select(1.0, 0.0, rm_w5.x > 0.5 && rm_w5.z > 0.5);
// sf:HYBRID_ROOMS&!WINDOW_GLASS+
        let interior_glow = (day_alb * 0.14 + lamp_tint * day_self * 0.62) * select(select(0.72, 0.90, shop > 0.5), 1.12, lobby);
// sf:HYBRID_ROOMS&WINDOW_GLASS+
        // (`--window-glass`) by day a lit room's lamps are a sliver of the daylight: its fixtures read, its walls do not glow
        let interior_glow = (day_alb * 0.035 + lamp_tint * day_self * 0.48) * select(select(0.72, 0.90, shop > 0.5), 1.12, lobby);
// sf:HYBRID_ROOMS+
        if (RM_REAL_WIN) {
            let seen_lamps = rw_lamps(rw_alb, day_self / max(day_self_scale, 1e-3), lamp_tint, office, max(shop, select(0.0, 1.0, lobby)));
            night_out = night_out + seen_lamps * (transmit * day_w * day_on * frame_ao);
        } else {
            night_out = night_out + interior_glow * transmit * day_w * day_on * frame_ao;
        }
    }
    o.night = night_out;

    let ws_tv_out = select(0.82, 0.56, office > 0.5 && !lobby);
    rw_tv_used = ws_tv_out * tv_in;
    rm_ws_day_rad = ws_rad * (frame_ao * top_head_ao * (1.0 - 0.85 * sash) * transmit * ws_tv_out * (1.0 - far));
    rm_ws_f0 = select(0.082, 0.14, office > 0.5 && !lobby);
// sf:HYBRID_ROOMS&!WINDOW_HABITS+
    rm_ws_home = is_res_home;
// sf:HYBRID_ROOMS&WINDOW_HABITS+
    rm_ws_home = is_res_home || (office > 0.5 && rm_cov_share > 0.0);
// sf:HYBRID_ROOMS+
    return o;
}

/// (`--hybrid-rooms`) Tier B storefront replacement for the 38-box `shop_rooms.wgsl` AABB loop:
/// maps `SrFront::kind` to Cycles-baked retail rooms `18..24` while preserving unified frontage
/// continuity, shop vacancy, real night shop-light radiance (`rm_shop_override`), and daylight sun.
fn rm_hybrid_shop_pane(
    f: SrFront,
    pos: vec3<f32>,
    dir: vec3<f32>,
    distance: f32,
    env: vec4<f32>,
    work: vec4<f32>,
) -> RmOut {
    let fw = max(f.s1 - f.s0, 1.2);
    let fh = clamp(f.head, 2.2, 4.6);
    // Keep natural aspect ratio on wide multi-bay storefronts without stretching furniture quadrants.
    let bays = max(1.0, round(fw / 4.2));
    let bw = fw / bays;
    let fx = clamp(f.x, 0.0, fw - 1e-3);
    let bay_i = floor(fx / bw);
    let loc = vec2<f32>(fx - bay_i * bw, clamp(pos.y - f.floor, 0.0, fh));
    let fseed = fract(f32(f.key % 4093u) * 0.6180339 + bay_i * 0.381966);

    var shop_room = 19i;
    let tr = sr_r(f.key, 41u, 0);
    if (f.kind == 0u || f.kind == 1u) {
        shop_room = select(18i, 23i, tr > 0.72); // artisan cafe / wine bistro
    } else if (f.kind == 2u) {
        shop_room = select(20i, 23i, tr > 0.55); // neighborhood bar / wine bar
    } else if (f.kind == 4u || f.kind == 5u || f.kind == 6u || f.kind == 9u) {
        shop_room = 21i; // bakery / deli / market
    } else {
        shop_room = select(19i, 22i, tr > 0.45); // boutique / bookshop
    }
    var shop_lit = -1.0;
    var shop_rad = vec3<f32>(0.0);
    if (f.vacant) {
        shop_lit = 0.0;
    } else if (rm_shop_override.w != 0.0) {
        shop_lit = select(0.0, 1.0, rm_shop_override.w > 0.0);
        shop_rad = rm_shop_override.rgb * sr_adapt(f.lum);
    }
// sf:HYBRID_ROOMS&SHOP_LUMINANCE+
    // (`--shop-luminance`) the window's own radiance (`rm_shop_light`: the trade table's cd/m2 x
    // the hour's level, in the lamps' units), not compressed toward 60 cd/m2 window by window
    // (`sr_adapt`).
    if (shop_lit > 0.5) {
        shop_rad = rm_shop_override.rgb;
    }
// sf:HYBRID_ROOMS+
    let lit_def = select(select(0.85, 1.0, rm_shop_override.w > 0.0), 0.0, f.vacant);
    let lvl = mix(0.82, 1.12, sr_r(f.key, 3u, 0));
    return rm_hybrid_room(loc, vec2<f32>(bw, fh), dir, fseed, 1.0, 0.0, true, distance, lit_def, lvl, env, work, shop_lit, shop_rad, shop_room);
}
// sf:end

// (`--shop-light`, stage N1; shop_lights.rs) the shop's own light for the
// room `rm_room` draws next (`rm_kit_pane` sets it, then clears it): rgb its
// lit window's radiance, w 0 the rooms' own rule, 1 + fade its light found,
// -(1 + fade) none (a dark shop); `fade` 0..1 over the lights' last stretch
// of reach, where a room gives way to the rooms' own rule at its own distance.
var<private> rm_shop_override: vec4<f32>;

// (`--night-photometry`; `rm_kit_pane` sets it for an office pane, then clears
// it) the office floor's lighting zone the room lies in: x the zone's switch
// roll, y its lamp's roll (colour temperature), z its dimmer roll, w 1 set.
var<private> rm_office_zone: vec4<f32>;
// sf:WINDOW_GLASS+
// (`--window-glass`; `rm_office_floor` sets it for `rm_hybrid_room`, then clears it) the office
// floor's tenant zone: one room, depth, blind and lamp along it (below 0: none, the room's own).
var<private> wg_zone_seed: f32 = -1.0;
// sf:end

/// (`--night-photometry`) An office zone's lamp: lit offices seen from the
/// street at night are not one neutral white but a tenant's mix: 4000 K
/// fluorescent with its green bias (most), 5000 K LED panels, 3300 K warm LED
/// retrofits, a few 5300 K and 2700 K (IES Lighting Handbook 10th ed., office
/// lighting practice: 3000-5000 K; fluorescent triphosphor lamps sit ~+0.003
/// Duv above the Planckian locus, a green cast).
fn rm_office_lamp(roll: f32) -> vec3<f32> {
    if (roll < 0.34) {
        return RM_COOL_A * vec3<f32>(0.95, 1.03, 0.93);
    } else if (roll < 0.58) {
        return RM_OFFICE_A;
    } else if (roll < 0.82) {
        return RM_WARM_B;
    } else if (roll < 0.92) {
        return RM_COOL_B;
    }
    return RM_WARM_A;
}

// ---- (`--office-floors`) an office storey seen through its glass ----
// Not a 3.6 m box per pane: one open-plan floor behind the whole facade, so
// the street reads floors and tenants, not a checkerboard of cells.
// Dimensions: a 3.6 m storey (the rooms' anchored cells), a 2.75 m finished
// ceiling (9 ft, the US office norm; the slab, plenum and spandrel above it),
// a curtain wall on a 1.5 m (5 ft) module with 65 mm (2.5 in) mullions, the
// core 9-14 m behind the glass (lease depths 30-45 ft), workstation panels
// 1.05-1.2 m high in rows 3.2 m apart with a 1.5 m aisle every 7.2 m. The
// light: a 2x4 troffer grid, continuous linear rows or 2x2 panels per
// tenant; a lit zone at the rooms' office level, a dark one at the egress
// lighting's ~3 % (IBC 1008: 1 fc on the path vs. 300-500 lux on desks),
// a lit zone's light reaching ~2.5 m into its dark neighbour. Lit floors and
// tenants: a storey is lit by the office share (its phase), its zones mostly
// on; a dark storey keeps a few late zones. Blinds on a third of the zones,
// each module's roller at its own drop. INFERRED from office practice
// (BOMA lease depths, IES RP-1 office lighting).
const OF_STOREY: f32 = 3.6;
const OF_CEILING: f32 = 2.75;
const OF_SILL: f32 = 0.85;
const OF_MODULE: f32 = 1.5;
const OF_MULLION: f32 = 0.065;
const OF_ROW_PITCH: f32 = 3.2;
const OF_AISLE_PITCH: f32 = 7.2;
const OF_EGRESS: f32 = 0.03;
const OF_SPILL_M: f32 = 2.5;
const OF_LIT_FLOOR_ZONES: f32 = 0.75;
const OF_DARK_FLOOR_ZONES: f32 = 0.05;
const OF_BLIND_ZONES: f32 = 0.35;

// A box-filtered pulse train: the share of [x - w / 2, x + w / 2] (in
// periods) covered by pulses of `duty` starting at each whole number; past a
// period it tends to the duty, so mullions and spandrels fade to their mean.
fn rm_pulse_int(t: f32, duty: f32) -> f32 {
    let f = floor(t);
    return f * duty + min(t - f, duty);
}

fn rm_pulse(x: f32, duty: f32, w: f32) -> f32 {
    let ww = max(w, 1e-3);
    return (rm_pulse_int(x + 0.5 * ww, duty) - rm_pulse_int(x - 0.5 * ww, duty)) / ww;
}

// a zone's lights on (0..1) on storey `storey` of the face `face`, given its floor lit (0..1)
fn rm_of_zone(face: f32, storey: f32, zone: f32, floor_lit: f32) -> f32 {
    let roll = rm_h(fract(face * 7.13 + storey * 0.6180339 + zone * 0.4142136), 63.0);
    let share = mix(OF_DARK_FLOOR_ZONES, OF_LIT_FLOOR_ZONES, floor_lit);
    return rm_ss(roll - 0.04, roll + 0.04, share);
}

// `pos` the glass fragment, `tangent` the facade's +u, `dir` the view ray in
// the pane frame, `local`/`size` the pane (rm_kit_pane), `anchored` x, y 1
// where the frame did not locate its window (a curtain wall's 3.6 m cells:
// mullions and spandrels are drawn here), `face` the facade plane's hash.
fn rm_office_floor(pos: vec3<f32>, tangent: vec3<f32>, dir: vec3<f32>, local: vec2<f32>, size: vec2<f32>, anchored: vec2<f32>, face: f32, distance: f32, env: vec4<f32>, work: vec4<f32>) -> RmOut {
    var o: RmOut;
    let into = max(dir.z, 0.02);
    let d = vec3<f32>(dir.x, dir.y, into);
    let a0 = dot(pos, tangent);
    // (`--tower-glass`) a zone of lights ends between two rooms: it is the one the room's middle is in
    let zone_a = select(a0, a0 - local.x + 0.5 * size.x, TW_GRID && anchored.x < 0.5);
    // the storey and the eye ray's height over its floor at the glass
    var storey = 0.0;
    var y0 = 0.0;
    var ceil_h = OF_CEILING;
    if (anchored.y > 0.5) {
        storey = floor(pos.y / OF_STOREY);
        y0 = pos.y - storey * OF_STOREY;
    } else {
        storey = floor((pos.y - local.y - OF_SILL) / OF_STOREY + 0.5);
        y0 = local.y + OF_SILL;
        ceil_h = max(OF_CEILING, size.y + OF_SILL + 0.05);
    }
    var sill = OF_SILL;
    if (tw.found) {
        // estimate: of the floor band two fifths stand over the floor, the slab and the ceiling's void take the rest
        sill = 0.4 * (tw.storey - tw.pane.y);
        storey = tw.cell.y;
        y0 = local.y + sill;
        ceil_h = size.y + sill;
    }
    let fs = fract(face + storey * 0.377);
    // the glass's footprint of a pixel (m), and the frame over it: spandrel, mullions
    let glass_fp = distance * work.y / into;
    var spandrel = 0.0;
    if (anchored.y > 0.5) {
        spandrel = rm_pulse((pos.y - ceil_h) / OF_STOREY, (OF_STOREY - ceil_h) / OF_STOREY, glass_fp / OF_STOREY);
    }
    var mullion = 0.0;
    if (JN_ON) {
        // (`--window-joinery`) they stand in front of the glass, not behind it (window_joinery.wgsl)
    } else if (anchored.x > 0.5) {
        mullion = rm_pulse(a0 / OF_MODULE + 0.5 * OF_MULLION / OF_MODULE, OF_MULLION / OF_MODULE, glass_fp / OF_MODULE);
    } else if (size.x > 1.6 * OF_MODULE) {
        // a wide window split into equal modules on its own frame
        let wm = size.x / round(size.x / OF_MODULE);
        mullion = rm_pulse(local.x / wm + 0.5 * OF_MULLION / wm, OF_MULLION / wm, glass_fp / wm) * step(0.5 * OF_MULLION, local.x) * step(local.x, size.x - 0.5 * OF_MULLION);
    }
    if (tw.found) {
        // the parts themselves stand in front; drawn only where this mesh leaves them out
        spandrel = select(rm_pulse((tw.at.y - tw.pane.y) / tw.storey, 1.0 - tw.pane.y / tw.storey, glass_fp / tw.storey), 0.0, tw.bands);
        mullion = select(rm_pulse((tw.at.x + 0.5 * OF_MULLION) / tw.pane.x, OF_MULLION / tw.pane.x, glass_fp / tw.pane.x), 0.0, tw.bars || JN_ON);
    }
    let frame_cov = 1.0 - (1.0 - spandrel) * (1.0 - mullion);

// sf:HYBRID_ROOMS+
    // (`--hybrid-rooms`) Tier B 5-wall + 3-card Cycles parallax on office floors (preserving spandrels & mullions)
    if (rm_hybrid_active() && distance < 380.0) {
        let cell_w = select(max(size.x, 1.2), OF_MODULE * 2.0, anchored.x > 0.5);
        let cell_x = select(local.x, a0 - floor(a0 / cell_w) * cell_w, anchored.x > 0.5);
        // (`--tower-glass`) a window's room is one, from its own corner (its half metre, as its seed)
        let cell_i = select(floor(a0 / cell_w), floor((a0 - cell_x) * 2.0 + 0.5), TW_GRID && anchored.x < 0.5);
        let cseed = fract(face * 3.17 + storey * 0.6180339 + cell_i * 0.4142136);
        let floor_share_a = min(work.x / 0.7, 1.0);
        let floor_phase_a = rm_h(fract(face + storey * 0.6180339), 41.0);
        let floor_lit_a = rm_ss(floor_phase_a - 0.05, floor_phase_a + 0.05, floor_share_a);
        let zone_m_a = mix(7.2, 21.6, rm_h(fract(face + storey * 0.173), 61.0));
        let zi_a = floor((zone_a + rm_h(face, 62.0) * 30.0) / zone_m_a);
        var on_a = max(rm_of_zone(face, storey, zi_a, floor_lit_a), OF_EGRESS * 1.4);
        if (WL_ON && wl_near >= 0.0) {
            on_a = max(wl_near, OF_EGRESS * 1.4);
        }
        let level_a = mix(0.65, 1.05, rm_h(fract(face * 3.71 + storey * 0.6180339 + zi_a * 0.4142136), 65.0));
        let is_lobby_a = rm_pane_h < 4.5 && size.y >= 2.4;
// sf:HYBRID_ROOMS&WINDOW_GLASS+
        wg_zone_seed = fract(face * 7.13 + storey * 0.6180339 + zi_a * 0.4142136);
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
        rp_strip = vec4<f32>(anchored.x, cell_i, cell_w, fract(face * 3.17 + storey * 0.6180339));
// sf:HYBRID_ROOMS+
        rw_strip = select(anchored.x, 1.0, tw.found);
        var ho = rm_hybrid_room(vec2<f32>(cell_x, max(y0 - sill, 0.0)), vec2<f32>(cell_w, max(ceil_h - sill, 1.5)), dir, cseed, 0.0, 1.0, is_lobby_a, distance, on_a, level_a, env, work, -1.0, vec3<f32>(0.0), -1i);
// sf:HYBRID_ROOMS&WINDOW_GLASS+
        wg_zone_seed = -1.0;
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
        rp_strip = vec4<f32>(0.0);
// sf:HYBRID_ROOMS+
        rw_strip = 0.0;
        let frame_col_a = mix(vec3<f32>(0.08, 0.085, 0.09), vec3<f32>(0.05, 0.06, 0.07), spandrel / max(frame_cov, 1e-3));
        ho.day = mix(ho.day, vec4<f32>(frame_col_a, 1.0), frame_cov);
        ho.night = ho.night * (1.0 - frame_cov);
        rm_ws_day_rad = mix(rm_ws_day_rad, (frame_col_a / LK_PI) * rm_ws_sky_irr * 0.35 * (1.0 - rm_double_fresnel(into)), frame_cov);
        return ho;
    }
// sf:end
    // (`--room-atlas`) High-detail 3D parallax interior atlas on office floors (with architectural mullions & spandrels preserved)
    if (rm_atlas_active() && distance < 320.0) {
        let cell_w = select(max(size.x, 1.2), OF_MODULE * 2.0, anchored.x > 0.5);
        let cell_x = select(local.x, a0 - floor(a0 / cell_w) * cell_w, anchored.x > 0.5);
        // (`--tower-glass`) a window's room is one, from its own corner (its half metre, as its seed)
        let cell_i = select(floor(a0 / cell_w), floor((a0 - cell_x) * 2.0 + 0.5), TW_GRID && anchored.x < 0.5);
        let cseed = fract(face * 3.17 + storey * 0.6180339 + cell_i * 0.4142136);
        let floor_share_a = min(work.x / 0.7, 1.0);
        let floor_phase_a = rm_h(fract(face + storey * 0.6180339), 41.0);
        let floor_lit_a = rm_ss(floor_phase_a - 0.05, floor_phase_a + 0.05, floor_share_a);
        let zone_m_a = mix(7.2, 21.6, rm_h(fract(face + storey * 0.173), 61.0));
        let zi_a = floor((zone_a + rm_h(face, 62.0) * 30.0) / zone_m_a);
        var on_a = max(rm_of_zone(face, storey, zi_a, floor_lit_a), OF_EGRESS * 1.4);
        if (WL_ON && wl_near >= 0.0) {
            on_a = max(wl_near, OF_EGRESS * 1.4);
        }
        let level_a = mix(0.65, 1.05, rm_h(fract(face * 3.71 + storey * 0.6180339 + zi_a * 0.4142136), 65.0));
        let is_lobby_a = rm_pane_h < 4.5 && size.y >= 2.4;
        var ao = rm_atlas_room(vec2<f32>(cell_x, max(y0 - sill, 0.0)), vec2<f32>(cell_w, max(ceil_h - sill, 1.5)), dir, cseed, 0.0, 1.0, is_lobby_a, distance, on_a, level_a, env, work, -1.0, vec3<f32>(0.0));
        let frame_col_a = mix(vec3<f32>(0.08, 0.085, 0.09), vec3<f32>(0.05, 0.06, 0.07), spandrel / max(frame_cov, 1e-3));
        ao.day = mix(ao.day, vec4<f32>(frame_col_a, 1.0), frame_cov);
        ao.night = ao.night * (1.0 - frame_cov);
        return ao;
    }

    // ---- the ray: the core, the ceiling or the floor, a workstation row ----
    let depth = mix(9.0, 14.0, rm_h(face, 70.0));
    var t = depth / d.z;
    var kind = 0u; // 0 the core, 1 the ceiling, 2 the floor, 3 a panel
    if (d.y > 1e-4) {
        let tc = (ceil_h - y0) / d.y;
        if (tc < t) {
            t = tc;
            kind = 1u;
        }
    } else if (d.y < -1e-4) {
        let tf = -y0 / d.y;
        if (tf < t) {
            t = tf;
            kind = 2u;
        }
    }
    let bench = rm_h(fs, 71.0) > 0.6;
    let panel_h = select(1.2, 1.05, bench);
    let row0 = mix(1.6, 2.6, rm_h(fs, 72.0));
    let aisle_off = rm_h(fs, 73.0) * OF_AISLE_PITCH;
    if (glass_fp < 0.4) {
        for (var k = 0; k < 3; k = k + 1) {
            let tk = (row0 + f32(k) * OF_ROW_PITCH) / d.z;
            if (tk >= t) {
                break;
            }
            let yk = y0 + d.y * tk;
            let ak = a0 + d.x * tk;
            if (yk > 0.0 && yk < panel_h && fract((ak + aisle_off) / OF_AISLE_PITCH) > 0.21) {
                t = tk;
                kind = 3u;
                break;
            }
        }
    }
    let p = vec3<f32>(a0 + d.x * t, y0 + d.y * t, d.z * t);
    let cos_inc = max(select(select(d.z, abs(d.y), kind == 1u || kind == 2u), d.z, kind == 3u), 0.05);
    let fp = (distance + t) * work.y / cos_inc;

    // ---- the zones' light at the hit (its own, a lit neighbour's spill) ----
    let floor_share = min(work.x / 0.7, 1.0);
    let floor_phase = rm_h(fract(face + storey * 0.6180339), 41.0);
    let floor_lit = rm_ss(floor_phase - 0.05, floor_phase + 0.05, floor_share);
    let zone_m = mix(7.2, 21.6, rm_h(fract(face + storey * 0.173), 61.0));
    let zq = (p.x + rm_h(face, 62.0) * 30.0) / zone_m;
    let zi = floor(zq);
    let zf = zq - zi;
    var on = rm_of_zone(face, storey, zi, floor_lit);
    if (WL_ON && wl_near >= 0.0) {
        on = wl_near; // (`--window-rule`)
    }
    let spill = max(rm_of_zone(face, storey, zi - 1.0, floor_lit) * exp(-zf * zone_m / OF_SPILL_M), rm_of_zone(face, storey, zi + 1.0, floor_lit) * exp(-(1.0 - zf) * zone_m / OF_SPILL_M)) * 0.4;
    let light = max(max(on, spill), OF_EGRESS);
    let zs = fract(face * 3.71 + storey * 0.6180339 + zi * 0.4142136);
    // the tenant's lamps (the floor's, a zone's own now and then) and the zone's dimmer
    let lamp_roll = select(rm_h(fs, 64.0), rm_h(zs, 64.0), rm_h(zs, 66.0) < 0.25);
    let lamp = rm_office_lamp(lamp_roll);
    let level = mix(0.7, 1.0, rm_h(zs, 65.0));
    let light_rad = lamp * level * 0.3 * 0.72;

    // ---- the surfaces and fixtures ----
    var albedo = vec3<f32>(0.5);
    var illum = 1.0;
    var glow = 0.0;
    var day_face = 0.78;
    if (kind == 1u) {
        // the ceiling: 600 mm tiles in a T-bar grid, the tenant's fixtures
        let tb = max(rm_pulse(p.x / 0.6 + 0.012, 0.024, fp / 0.6), rm_pulse(p.z / 0.6 + 0.012, 0.024, fp / 0.6));
        albedo = vec3<f32>(0.78) * (1.0 - 0.35 * tb);
        let fit = rm_h(fs, 74.0);
        var fix = 0.0;
        if (fit < 0.5) {
            // 2x4 troffers (0.6 along x 1.2 deep) on a 2.4 x 3.0 m grid
            fix = rm_pulse(p.x / 2.4, 0.25, fp / 2.4) * rm_pulse(p.z / 3.0 - 0.2, 0.4, fp / 3.0);
        } else if (fit < 0.85) {
            // continuous linear rows along the glass, 2.4 m apart, a break every 3.6 m
            fix = rm_pulse(p.z / 2.4 - 0.3, 0.05, fp / 2.4) * rm_pulse(p.x / 3.6, 0.9, fp / 3.6);
        } else {
            // 2x2 LED panels on a 1.8 m grid
            fix = rm_pulse(p.x / 1.8, 0.333, fp / 1.8) * rm_pulse(p.z / 1.8 - 0.3, 0.333, fp / 1.8);
        }
        glow = fix * 1.8 * on;
        illum = 0.28 * (1.0 - fix);
        day_face = 0.38;
    } else if (kind == 2u) {
        // carpet tile (filtered over the pixel footprint so grazing office views do not shimmer)
        let tile_v = rm_filtered(rm_h(floor(p.x / 0.5) + floor(p.z / 0.5) * 7.0, 76.0), 0.5, fp, 0.5);
        albedo = mix(vec3<f32>(0.11, 0.12, 0.14), vec3<f32>(0.16, 0.15, 0.13), rm_h(fs, 75.0)) * (0.9 + 0.2 * tile_v);
        illum = 1.0;
        day_face = 1.0;
    } else if (kind == 3u) {
        // a workstation panel (fabric), its cap lit; benching: the desks' screens over it
        let fabric = mix(mix(vec3<f32>(0.30, 0.30, 0.31), vec3<f32>(0.22, 0.25, 0.30), step(0.4, rm_h(fs, 77.0))), vec3<f32>(0.34, 0.31, 0.27), step(0.75, rm_h(fs, 77.0)));
        let cap = rm_ss(panel_h - 0.06, panel_h - 0.03, p.y);
        albedo = mix(fabric, vec3<f32>(0.62), cap);
        illum = 0.75 * (0.55 + 0.45 * p.y / panel_h);
        if (bench) {
            let cell = floor(p.x / 1.6);
            let scr = rm_ss(panel_h - 0.35, panel_h - 0.33, p.y) * rm_pulse(p.x / 1.6 - 0.3, 0.35, fp / 1.6);
            albedo = mix(albedo, vec3<f32>(0.03), scr);
            glow = scr * rm_filtered(step(rm_h(cell + zs * 37.0, 78.0), 0.45), 0.45, fp, 1.6) * 0.6 * on;
        }
        day_face = 0.7;
    } else {
        // the core wall: painted, a door every 7-9 m
        let door_p = mix(7.0, 9.0, rm_h(fs, 79.0));
        let door = rm_pulse(p.x / door_p, 1.0 / door_p, fp / door_p) * step(p.y, 2.1);
        albedo = mix(mix(vec3<f32>(0.55, 0.53, 0.49), vec3<f32>(0.48, 0.5, 0.52), rm_h(face, 80.0)), vec3<f32>(0.18, 0.16, 0.14), door);
        illum = mix(0.5, 0.75, clamp(p.y / ceil_h, 0.0, 1.0));
    }
    var rad = (albedo * illum * light + vec3<f32>(glow)) * light_rad;
    var day_room = (albedo * day_face * mix(1.0, 0.24, sqrt(clamp(p.z / depth, 0.0, 1.0))) + vec3<f32>(glow * 1.1)) * RM_DAY_DEPTH;
// sf:WINDOW_SUNLIGHT+
    var ws_of_drop = 0.0;
    var ws_of_cov = 0.0;
// sf:end

    // ---- a roller blind at the glass, each module at its own drop ----
    let zg = floor((zone_a + rm_h(face, 62.0) * 30.0) / zone_m);
    let zsg = fract(face * 3.71 + storey * 0.6180339 + zg * 0.4142136);
    if (rm_h(zsg, 67.0) < OF_BLIND_ZONES) {
        let m = select(floor(a0 / OF_MODULE), tw.cell.x, tw.found);
        let mr = select(rm_h(zsg, 68.0), rm_h(fract(zsg + m * 0.137), 69.0), rm_h(fract(zsg + m * 0.071), 70.0) < 0.35);
        let drop = floor(mr * 4.0) / 3.0 * 0.95;
        let covered = rm_ss(ceil_h * (1.0 - drop) - glass_fp, ceil_h * (1.0 - drop) + glass_fp, y0) * step(0.01, drop);
        let own = max(rm_of_zone(face, storey, zg, floor_lit), OF_EGRESS);
        rad = mix(rad, vec3<f32>(0.2) * own * light_rad, covered);
        day_room = mix(day_room, vec3<f32>(0.62, 0.6, 0.56) * 0.7, covered);
// sf:WINDOW_SUNLIGHT+
        ws_of_drop = drop;
        ws_of_cov = covered;
// sf:end
    }

    let fresnel = glass_schlick(0.04, into, 5.0);
    let far = rm_ss(140.0, 420.0, distance) * 0.55;
    let show = (1.0 - fresnel) * (1.0 - far) * 0.95;
    o.day = vec4<f32>(min(day_room * 1.2, vec3<f32>(1.0)) * RM_DAY_THROUGH, show);
    // the frame: dark anodised mullions, the spandrel's back-painted glass
    let frame_col = mix(vec3<f32>(0.08, 0.085, 0.09), vec3<f32>(0.05, 0.06, 0.07), spandrel / max(frame_cov, 1e-3));
    o.day = mix(o.day, vec4<f32>(frame_col, 1.0), frame_cov);
    o.night = rad * (1.0 - frame_cov) * (1.0 - fresnel) * env.x * lk_practical_gain();
// sf:WINDOW_SUNLIGHT+
    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
        var n_int = vec3<f32>(0.0, 0.0, -1.0);
        if (kind == 1u) {
            n_int = vec3<f32>(0.0, -1.0, 0.0);
        } else if (kind == 2u) {
            n_int = vec3<f32>(0.0, 1.0, 0.0);
        }
        // Continuous curtain wall: use wide aperture along x so horizontal sunlight streams across open-plan bays.
        var ws_of = rm_ws_eval_point(vec3<f32>(12.0, p.y, p.z), n_int, albedo, 24.0, ceil_h, depth, ws_of_drop, vec2<f32>(0.0), 0.48);
        if (ws_of_cov > 0.005) {
            let cov_e = look.key.xyz * (rm_ws_sun_vis * max(rm_ws_sun_in.z, 0.0) * 0.48) + rm_ws_sky_irr * 0.28;
            ws_of = mix(ws_of, (vec3<f32>(0.62, 0.60, 0.56) / LK_PI) * cov_e * 0.78, ws_of_cov);
        }
        let sp_rad = (frame_col / LK_PI) * rm_ws_sky_irr * 0.35;
        let tr = select(1.0 - rm_double_fresnel(into), 1.0, TW_THROUGH);
        rm_ws_day_rad = mix(ws_of * (tr * 0.56 * (1.0 - select(far, 0.0, TW_THROUGH))), sp_rad * tr, frame_cov);
        rm_ws_f0 = 0.14;
    }
// sf:end
    return o;
}

// ---- (`--room-depth`) a lit home and a lit shop seen from the night street ----
// A home's lamp as a point source (inverse square and cosine) over the room's
// inter-reflection: most homes by a ceiling fixture, the rest by a floor or
// table lamp low by a side wall with the ceiling light off, its shade seen
// lit; the coverings at the glass (curtains, blinds, sheers) glow by the
// light reaching their backs, a hot spot over the lamp; the pane cap on the
// room's level, not each pixel's. `RD_LAMP_K` puts a surface 1.5 m from the
// lamp, facing it at 45 deg, at about 1.0 (the old falloff's near level), 3 m
// off at a third; `RD_BOUNCE` the room's inter-reflection, about an eighth of
// it in a pale room; `RD_FABRIC` an unlined curtain's transmittance (light
// cotton or linen 0.3-0.6) with its colour, `RD_SLATS` a blind's or sheer's,
// each against the light at the glass (about 0.5 half a room's depth from
// the lamp): the covering's middle a little over the old flat level, its
// edges under it; `RD_ROOM_CAP` half the old pane cap (0.24), on the room's
// mean: a bright room's mean comes down to a dim one's, its lit wall by the
// lamp a little over the old cap, its corners well under (`--lit-rooms`: the
// light on the lamps' photometric scale, `RD_HOME_LUX`, the cap a soft shoulder
// at `RD_LIT_CAP`, below). A shop's lit surfaces (its walls,
// floor, goods: not its fixtures' glow) at `RD_SHOP_SURFACE` of the
// window-adapted level (shop_lights.rs `ROOM_GAIN`): seen at the street's
// exposure the room sits ~1.5 stops over a lamp's pool, not the 3-4 that
// clipped a pale wall to white; the fixtures stay blown. INFERRED.
const RD_CEILING_SHARE: f32 = 0.6;
const RD_LAMP_K: f32 = 3.5;
const RD_BOUNCE: f32 = 0.12;
const RD_SHADE: f32 = 1.6;
const RD_FABRIC: f32 = 1.2;
const RD_SLATS: f32 = 2.5;
const RD_ROOM_CAP: f32 = 0.12;
// (`--lit-rooms`) A home's light at RD_HOME_LUX on a surface where its lamp gives
// `illum` 1, 1.5 m off at 45 deg: a 75-100 W-equivalent lamp (1,100-1,600 lm)
// gives ~40-55 lux there and the room's inter-reflection the rest (IES
// residential living spaces: 50-100 lux on the task plane; an evening's lamp-lit
// room near the low end). On the lamps' scale (sky.rs: units per lux), against the
// street the night meter exposes at 9 lux, a lit room's walls stand ~2.5 EV
// over the lit walk, its lamp's hot spot clipping and its corners under; the
// cap (`RD_ROOM_CAP` held every room at about the walk's own level, and lit
// windows barely beat the white trim beside them) a shoulder over that, not the level.
const RD_HOME_LUX: f32 = 60.0;
const RD_LIT_CAP: f32 = 0.5;
const RD_SHOP_SURFACE: f32 = 0.4;

// (stage W5, `--street-life`; weathering.wgsl `wx_window_life_pre` sets it,
// `wx_window` clears it) x 1 on, y the building's wear, z 1 a vacant shop, w
// the share of a flat's windows with sill plants: `rm_room` hands what shows at
// the glass to `wx_room_life` (sill plants, a vacant shop's taped paper).
var<private> rm_w5: vec4<f32>;

// A shop room's lit surfaces for a unit light are about 0.3 (the shell's
// walls, floor and ceiling at the fixture's falloff, rm_room's shop palette);
// they take half the window's mean luminance, which counts the fixtures and
// displays seen through the glass too (the room's own glow terms, brighter).
// INFERRED.
const RM_SHOP_ROOM_MEAN: f32 = 0.6;

struct RmOut {
    // rgb the room's albedo as the street sees it, a its share of the pane (day)
    day: vec4<f32>,
    // the lit room's radiance through the glass (night)
    night: vec3<f32>,
};

// local: metres from the window's lower-left corner; size: window w, h;
// dir: the view ray in the pane frame (along +u, up, into the room > 0);
// seed_kind: (seed, shop, office, distance); floor_key: (shop switch key or
// facade-plane hash, pane bottom); env: (dusk, occupancy, shop occupancy,
// cool share); work: (office share, pixel angle).
// An office pane's tenant run (rm_kit_pane sets it before rm_room; below 0: none).
var<private> rm_run_seed: f32;
// (`--room-lit-runs`) the office tenant run whose lights this pane shares, from the pane's centre (-1: none).
var<private> rm_lit_seed: f32;
// Height of the current pane's bottom above the building's floor (`base_y`), metres.
var<private> rm_pane_h: f32 = 99.0;
// Soft frame AO mode for Blender GLB exterior glass (real 3D mullions/frames live on the GLB mesh;
// suppress synthetic vertical cell-border darkening while keeping top-head soffit AO).
var<private> rm_soft_frame: bool = false;

fn rm_room(local_in: vec2<f32>, size: vec2<f32>, dir: vec3<f32>, seed_kind: vec4<f32>, floor_key: vec2<f32>, env: vec4<f32>, work: vec4<f32>, day_mode: bool, night_mode: bool) -> RmOut {
    var o: RmOut;
    let shop = seed_kind.y;
    let office = seed_kind.z * (1.0 - shop);
    let distance = seed_kind.w;
    let has_room = step(0.1, size.x) * step(0.1, size.y);
    let win = max(size.x, 0.05);
    let hin = max(size.y, 0.05);
    let cells_x = mix(1.0, max(floor(win / 3.6 + 0.5), 1.0), step(4.8, win));
    let cells_y = mix(1.0, max(floor(hin / 3.6 + 0.5), 1.0), step(4.6, hin));
    let W = win / cells_x;
    let H = hin / cells_y;
    let ix = clamp(floor(local_in.x / W), 0.0, cells_x - 1.0);
    let iy = clamp(floor(local_in.y / H), 0.0, cells_y - 1.0);
    let local = vec2<f32>(local_in.x - ix * W, local_in.y - iy * H);
    let seed = fract(seed_kind.x + ix * 0.6180339 + iy * 0.4142136);
    let split = step(1.5, cells_x * cells_y);

    // ---- lit decision ----
    let band = 0.1;
    let share = mix(env.y, env.z, shop);
    let switched = step(floor_key.x, -1e-3) * shop;
    let threshold = mix(rm_h(seed, 1.0), -floor_key.x, switched);
    let open = rm_ss(threshold - band / 2.0, threshold + band / 2.0, share);
    let lit_home = mix(open, max(open, 0.3), switched);
    let storey = floor((floor_key.y + (iy + 0.5) * H) / 3.6);
    let floor_phase = rm_h(fract(floor_key.x + storey * 0.6180339), 41.0);
    let floor_share = min(work.x / 0.7, 1.0);
    let floor_lit = rm_ss(floor_phase - band / 2.0, floor_phase + band / 2.0, floor_share);
    var bay_lit = step(rm_h(seed, 42.0), 0.7);
    // (`--room-lit-runs`) an office tenant's run is lit or dark together; in a lit run nearly every window.
    let run_on = RM_LIT_RUNS && rm_lit_seed >= 0.0 && office > 0.5;
    if (run_on) {
        bay_lit = step(rm_h(rm_lit_seed, 43.0), RM_RUN_LIT) * step(rm_h(seed, 42.0), RM_LIT_IN_RUN);
    }
    var lit = mix(lit_home, floor_lit * bay_lit, office);
    // (`--night-photometry`) an office floor is lit in zones (a tenant's open plan, a
    // stretch of perimeter offices) that switch with the office share (the storey's
    // phase and the zone's own roll, uniform together), the lit share the bays had
    // (the floors' share x 0.7), with a few dark bays in a lit zone: bands of lit
    // windows, not a per-bay checkerboard.
    let zoned = SF_NIGHT_PHOTOMETRY && look.fog.z > 0.0 && rm_office_zone.w > 0.5 && office > 0.5;
    if (zoned) {
        let zk = fract(floor_phase + rm_office_zone.x);
        let zone_share = floor_share * 0.7 / 0.93;
        lit = rm_ss(zk - band / 2.0, zk + band / 2.0, zone_share) * step(rm_h(seed, 42.0), 0.93);
    }
    if (WL_ON && wl_near >= 0.0) {
        lit = wl_near; // (`--window-rule`)
    }
    // (`--look cinematic`, stage L2: work z the screens' share, w the clock; rooms.rs `drive_look`)
    let cine = SF_CINEMATIC && work.z > 0.0;
    let tv = step(rm_h(seed, 2.0), select(0.12, work.z, cine)) * (1.0 - shop) * (1.0 - office);
    var level = mix(mix(0.35, 1.35, rm_h(seed, 3.0)), mix(0.55, 0.8, rm_h(seed, 3.0)), office);
    if (run_on) {
        // the run's own level (a dimmed floor, a bright open plan), a little per window.
        level = mix(0.35, 1.0, rm_h(rm_lit_seed, 3.0)) * mix(0.88, 1.08, rm_h(seed, 3.0));
    }
    if (fg_on()) {
        level = mix(level, mix(0.4, 1.05, rm_h(seed, 3.0)), office); // (`--facade-glass`) offices as varied as homes
    }
    if (zoned) {
        // the zone's dimmer, and a little from bay to bay
        level = mix(0.5, 1.0, rm_office_zone.z) * mix(0.85, 1.0, rm_h(seed, 3.0));
    }
    let cool = step(rm_h(seed, 4.0), env.w - shop * 0.1);
    let temp_mix = rm_h(seed, 5.0);
    let home_color = mix(mix(RM_WARM_A, RM_WARM_B, temp_mix), mix(RM_COOL_A, RM_COOL_B, temp_mix), cool);
    var lamp_color = mix(home_color, mix(RM_OFFICE_A, RM_OFFICE_B, temp_mix), office);
    if (run_on) {
        // the run's own lamps: warm 3,300 K, neutral 4,000 K or cool 5,000-6,000 K.
        let roll = rm_h(rm_lit_seed, 5.0);
        lamp_color = select(select(mix(RM_OFFICE_A, RM_OFFICE_B, rm_h(rm_lit_seed, 6.0)), RM_COOL_A, roll < 0.55), RM_WARM_B, roll < 0.2);
    }
    if (zoned) {
        lamp_color = rm_office_lamp(rm_office_zone.y);
    }
    if (cine) {
        // the look's wider spread of homes: a low amber lamp, a cold daylight LED.
        let roll = rm_h(seed, 44.0);
        let spread = select(select(lamp_color, RM_CINE_DAYLIGHT, roll < RM_CINE_SPREAD.x + RM_CINE_SPREAD.y), RM_CINE_AMBER, roll < RM_CINE_SPREAD.x);
        lamp_color = mix(lamp_color, spread, (1.0 - shop) * (1.0 - office));
    }

    if (fg_on()) {
        // (`--facade-glass`) each room its own lamp's colour temperature, not a white a third desaturated.
        let roll = rm_h(seed, 46.0);
        let tk = rm_h(seed, 47.0);
        var kelvin = mix(2300.0, 3400.0, tk * sqrt(tk));
        if (roll < FG_HOME_COLD_SHARE) {
            kelvin = mix(5000.0, 6200.0, tk);
        } else if (roll < FG_HOME_COLD_SHARE + FG_HOME_COOL_SHARE) {
            kelvin = mix(3800.0, 4500.0, tk);
        }
        // an office floor's tenant fits its own lamps (warm LED to cool fluorescent), so floors differ
        let tenant = rm_h(fract(floor_key.x + floor((floor_key.y + (iy + 0.5) * H) / 3.6) * 0.6180339), 48.0);
        kelvin = mix(kelvin, mix(2900.0, 4800.0, mix(tenant, tk, 0.3)), office);
        lamp_color = mix(fg_lamp(kelvin), lamp_color, shop);
    }

// sf:HYBRID_ROOMS+
    if (rm_hybrid_active() && has_room > 0.5) {
        var shop_lit_h = -1.0;
        var shop_rad_h = vec3<f32>(0.0);
        if (rm_shop_override.w != 0.0 && shop > 0.5 && rm_h(seed, 77.0) >= abs(rm_shop_override.w) - 1.0) {
            shop_lit_h = select(0.0, 1.0, rm_shop_override.w > 0.0);
            shop_rad_h = rm_shop_override.rgb;
        }
        let is_ground_h = (rm_pane_h < 4.5 && (shop > 0.5 || (office > 0.5 && size.y >= 2.4)));
        return rm_hybrid_room(local, vec2<f32>(W, H), dir, seed, shop, office, is_ground_h, distance, lit, level, env, work, shop_lit_h, shop_rad_h, -1i);
    }
// sf:end
    if (rm_atlas_active() && has_room > 0.5) {
        var shop_lit_a = -1.0;
        var shop_rad_a = vec3<f32>(0.0);
        if (rm_shop_override.w != 0.0 && shop > 0.5 && rm_h(seed, 77.0) >= abs(rm_shop_override.w) - 1.0) {
            shop_lit_a = select(0.0, 1.0, rm_shop_override.w > 0.0);
            shop_rad_a = rm_shop_override.rgb;
        }
        let is_ground = (rm_pane_h < 4.5 && (shop > 0.5 || (office > 0.5 && size.y >= 2.4)));
        return rm_atlas_room(local, vec2<f32>(W, H), dir, seed, shop, office, is_ground, distance, lit, level, env, work, shop_lit_a, shop_rad_a);
    }

    // ---- the box ----
    let sill = mix(0.85, 0.35, shop);
    let ceil_y = H + mix(0.4, 0.7, shop);
    let floor_y = -sill;
    var depth = mix(mix(2.8, 4.8, rm_h(seed, 6.0)), mix(4.5, 7.5, rm_h(seed, 6.0)), shop);
    // (`--facade-glass`) an office floor runs back to its core: 6.5-11 m of
    // lease depth seen through the glass, not a 3-5 m box.
    let fg = fg_on();
    if (fg) {
        depth = mix(depth, mix(FG_OFFICE_DEPTH.x, FG_OFFICE_DEPTH.y, rm_h(seed, 6.0)), office);
    }
    let pad_x = mix(mix(clamp(W * 0.6, 0.6, 2.2), 0.45, shop), 0.2, split);
    let along = dir.x;
    let up = dir.y;
    let into = max(dir.z, 0.02);
    let to_side = mix(local.x + pad_x, W + pad_x - local.x, step(0.0, along)) / max(abs(along), 1e-3);
    let to_floor_ceil = mix(max(local.y - floor_y, 0.01), max(ceil_y - local.y, 0.01), step(0.0, up)) / max(abs(up), 1e-3);
    let to_back = depth / into;
    let t = min(min(to_side, to_floor_ceil), to_back);
    let back = step(to_back, min(to_side, to_floor_ceil));
    let side = step(to_side, to_floor_ceil) * (1.0 - back);
    let horiz = (1.0 - back) * (1.0 - side);
    let ceiling = horiz * step(0.0, up);
    let floor_face = horiz - ceiling;
    let px_raw = local.x + along * t;
    let px = mix(px_raw, mix(-pad_x, W + pad_x, step(0.0, along)), side);
    let py = mix(local.y + up * t, mix(floor_y, ceil_y, step(0.0, up)), horiz);
    let pz = mix(into * t, depth, back);
    let h_floor = py - floor_y;
    let cos_inc = max(back * into + side * abs(along) + horiz * abs(up), 0.05);
    let footprint = (distance + t) * work.y / cos_inc;

    // ---- light ----
    let lamp_x = W * 0.5 + (rm_h(seed, 7.0) - 0.5) * (W + pad_x);
    let lamp_pos = vec3<f32>(lamp_x, ceil_y - 0.3, depth * mix(0.4, 0.5, shop));
    let to_lamp = lamp_pos - vec3<f32>(px, py, pz);
    let lamp_fall = 1.0 / (1.0 + dot(to_lamp, to_lamp) * mix(0.22, 0.06, shop));
    var illum = mix(lamp_fall * 0.9 + 0.1, lamp_fall * 0.35 + 0.55, office);
    if (fg_on()) {
        // (`--facade-glass`) an office's troffers throw their light down: the desks and floor take
        // it whole, the walls about FG_OFFICE_WALL_K of it, the ceiling only what the room throws
        // back up (FG_OFFICE_CEILING_K), so a lit floor seen from the street is an even glow under
        // its bright fittings, not a white ceiling over a dark room (the hard wedges).
        let face_k = floor_face + (back + side) * FG_OFFICE_WALL_K + ceiling * FG_OFFICE_CEILING_K;
        illum = mix(illum, illum * face_k * FG_OFFICE_FILL, office);
    }
    // (`--room-depth`) a home lit by its lamp as a point source: inverse square
    // and cosine from a ceiling fixture or, in some, a floor or table lamp low
    // by a side wall (the ceiling's light off), over the room's inter-reflection.
    let rd_on = SF_ROOM_DEPTH && (skyu.flags.x & SKY_ROOM_DEPTH) != 0u && shop < 0.5 && office < 0.5;
    var lamp_at = lamp_pos;
    var low_lamp = false;
    var shade_glow = 0.0;
    if (rd_on) {
        low_lamp = rm_h(seed, 81.0) > RD_CEILING_SHARE;
        if (low_lamp) {
            lamp_at = vec3<f32>(select(0.4 - pad_x, W + pad_x - 0.4, rm_h(seed, 82.0) > 0.5), floor_y + mix(1.1, 1.5, rm_h(seed, 83.0)), depth * mix(0.55, 0.85, rm_h(seed, 84.0)));
        }
        let nrm = vec3<f32>(-sign(along) * side, floor_face - ceiling, -back);
        let tl = lamp_at - vec3<f32>(px, py, pz);
        let dl2 = dot(tl, tl);
        let cosl = max(dot(nrm, tl) * inverseSqrt(max(dl2, 1e-4)), 0.0);
        illum = RD_LAMP_K * cosl / (dl2 + 0.25) + RD_BOUNCE;
        // the shade's light up on the ceiling round it
        let r2 = (px - lamp_at.x) * (px - lamp_at.x) + (pz - lamp_at.z) * (pz - lamp_at.z);
        illum = illum + ceiling * select(0.5 / (1.0 + r2 * 3.0), 0.9 / (1.0 + r2 * 1.2), low_lamp);
        if (low_lamp) {
            // the lit shade itself, where the ray passes it before the room's surface
            let o = vec3<f32>(local.x, local.y, 0.0);
            let dv = vec3<f32>(along, up, into);
            let tc = dot(lamp_at - o, dv) / dot(dv, dv);
            if (tc > 0.0 && tc < t) {
                shade_glow = rm_ss(0.24, 0.17, length(o + dv * tc - lamp_at));
            }
        }
    }

    // ---- surfaces ----
    let paint = rm_h(seed, 8.0);
    let wall_col = mix(
        mix(vec3<f32>(0.78, 0.74, 0.66), vec3<f32>(0.70, 0.61, 0.49), step(0.35, paint)),
        mix(vec3<f32>(0.55, 0.61, 0.52), vec3<f32>(0.56, 0.60, 0.67), step(0.82, paint)),
        step(0.62, paint),
    );
    let office_wall = vec3<f32>(0.58, 0.59, 0.60);
    let shop_paint = rm_h(seed, 120.0);
    let shop_wall = mix(
        mix(vec3<f32>(0.24, 0.30, 0.27), vec3<f32>(0.42, 0.25, 0.20), step(0.3, shop_paint)),
        mix(vec3<f32>(0.62, 0.58, 0.50), vec3<f32>(0.27, 0.31, 0.38), step(0.82, shop_paint)),
        step(0.55, shop_paint),
    );
    let wall = mix(mix(wall_col, shop_wall, shop), office_wall, office);
    let floor_col = mix(mix(vec3<f32>(0.36, 0.24, 0.15), vec3<f32>(0.34, 0.33, 0.31), step(0.5, rm_h(seed, 9.0))), vec3<f32>(0.17, 0.18, 0.21), office);
    var ceil_col = mix(vec3<f32>(0.86, 0.85, 0.83), vec3<f32>(0.56, 0.56, 0.55), office);
    // (`--facade-glass`) each office its own ceiling layout (the troffers' and
    // the T-bar grid's offset in the room), its acoustic tile a white (~0.8).
    var t_off = vec2<f32>(0.0);
    if (fg) {
        t_off = vec2<f32>(rm_h(seed, 50.0) * 2.4, rm_h(seed, 51.0) * 1.8);
        ceil_col = mix(ceil_col, FG_OFFICE_CEILING, office);
    }
    var albedo = wall * (back + side * 0.72) + ceil_col * ceiling + floor_col * floor_face;
    let fixture_disc = rm_ss(0.32, 0.12, length(vec2<f32>(px - lamp_pos.x, pz - lamp_pos.z))) * ceiling;
    let grid_u = fract(px / 1.2);
    let grid_v = fract(pz / 1.8);
    let shop_panel = rm_filtered(step(0.32, grid_u) * step(grid_u, 0.68) * step(0.4, grid_v) * step(grid_v, 0.6), 0.072, footprint, 0.36) * ceiling;
    let t_u = fract((px + t_off.x) / 2.4);
    let t_v = fract((pz + t_off.y) / 1.8 + 0.25);
    let troffer = rm_filtered(rm_ss(0.37, 0.385, t_u) * rm_ss(0.63, 0.615, t_u) * rm_ss(0.16, 0.18, t_v) * rm_ss(0.84, 0.82, t_v), 0.167, footprint, 0.6) * ceiling;
    let tbar_u = abs(fract((px + t_off.x) / 0.6 + 0.5) - 0.5);
    let tbar_v = abs(fract((pz + t_off.y) / 0.6 + 0.5) - 0.5);
    let tbar = rm_filtered(1.0 - rm_ss(0.02, 0.035, tbar_u) * rm_ss(0.02, 0.035, tbar_v), 0.1, footprint, 0.12) * ceiling * office;
    albedo = albedo * (1.0 - tbar * 0.45);
    let fixture = mix(mix(fixture_disc, shop_panel, shop), troffer, office);
    var glow = vec3<f32>(fixture * mix(1.2, 1.5, office));
    if (rd_on) {
        // (`--room-depth`) a low lamp's room: the ceiling fixture off, the shade lit
        glow = select(glow, vec3<f32>(shade_glow * RD_SHADE), low_lamp);
    }

    // ---- furniture: back-wall features (homes), workstations (offices) ----
    {
        let home = (1.0 - shop) * (1.0 - office);
        let feature = rm_h(seed, 10.0);
        let fx0 = rm_h(seed, 11.0) * (W + pad_x) - pad_x * 0.5;
        let art_in = step(fx0, px) * step(px, fx0 + 0.7) * step(1.35, h_floor) * step(h_floor, 1.95);
        let art_inner = step(fx0 + 0.05, px) * step(px, fx0 + 0.65) * step(1.4, h_floor) * step(h_floor, 1.9);
        let art_col = mix(vec3<f32>(0.25, 0.32, 0.45), vec3<f32>(0.62, 0.42, 0.28), rm_h(seed, 12.0));
        let art = art_in * step(feature, 0.35) * back;
        let shelf_in = step(fx0, px) * step(px, fx0 + 1.0) * step(h_floor, 2.05) * step(feature, 0.6) * step(0.35, feature) * back;
        let book_cell = floor(px / 0.06);
        let book_row = fract(h_floor / 0.36);
        let book = rm_filtered(step(0.18, book_row) * step(rm_h(book_cell * 0.0137 + seed, 13.0), 0.82), 0.67, footprint, 0.06);
        let book_col = mix(vec3<f32>(0.36, 0.24, 0.18), vec3<f32>(0.24, 0.27, 0.32), rm_h(book_cell * 0.0213 + seed, 14.0)) * (rm_h(book_cell * 0.031 + seed, 19.0) * 0.4 + 0.7);
        let book_tone = rm_filtered3(book_col, vec3<f32>(0.30, 0.255, 0.25) * 0.9, footprint, 0.06);
        let cabinet = step(1.45, h_floor) * step(h_floor, 2.2) * step(0.6, feature) * step(feature, 0.82) * back;
        let cab_groove = rm_filtered(rm_ss(0.47, 0.5, abs(fract(px / 0.5) - 0.5)), 0.03, footprint, 0.1);
        let under_light = step(1.38, h_floor) * step(h_floor, 1.45) * step(0.6, feature) * step(feature, 0.82) * back;
        let counter = step(h_floor, 0.92) * step(0.6, feature) * step(feature, 0.82) * back;
        let sofa = step(h_floor, 0.85) * max(step(0.82, feature), step(feature, 0.35)) * back * step(fx0 - 0.4, px) * step(px, fx0 + 1.6);
        albedo = albedo * (1.0 - art * home) + mix(vec3<f32>(0.08, 0.07, 0.06), art_col, art_inner) * art * home;
        albedo = albedo * (1.0 - shelf_in * home) + mix(vec3<f32>(0.32, 0.22, 0.14), book_tone, book) * shelf_in * home;
        albedo = albedo * (1.0 - cabinet * home) + vec3<f32>(0.80, 0.78, 0.72) * (1.0 - cab_groove * 0.5) * cabinet * home;
        albedo = albedo * (1.0 - counter * home) + vec3<f32>(0.25, 0.22, 0.2) * counter * home;
        albedo = albedo * (1.0 - sofa * home) + mix(vec3<f32>(0.22, 0.24, 0.30), vec3<f32>(0.40, 0.30, 0.22), rm_h(seed, 15.0)) * sofa * home;
        glow = glow + rm_filtered(under_light, 0.0, footprint, 0.07) * home * 2.2;
        let lamp_spot_x = fx0 + rm_h(seed, 16.0) * 1.4;
        let spot = rm_ss(0.55, 0.0, length(vec2<f32>(px - lamp_spot_x, h_floor - 1.05))) * back * home * step(0.4, rm_h(seed, 17.0));
        glow = glow + spot * 1.4;
        let desk = rm_filtered(step(0.70, h_floor) * step(h_floor, 0.76), 0.75, footprint, 0.06) * office * (back + side);
        let pedestal = step(h_floor, 0.7) * office * (back + side);
        let screen_cell = fract((px + pz) / 1.6);
        let monitor = rm_filtered(step(0.78, h_floor) * step(h_floor, 1.12) * step(0.3, screen_cell) * step(screen_cell, 0.62), 0.11, footprint, 0.34) * office * (back + side);
        albedo = albedo * (1.0 - desk * 0.75) * (1.0 - pedestal * 0.35) * (1.0 - monitor * 0.8);
        glow = glow + monitor * step(0.55, rm_h(seed, 43.0)) * 0.5;
    }
    // The TV room: main light off, the screen and its cool spill only.
    let screen_x = W * 0.5;
    let screen = step(abs(px - screen_x), 0.55) * step(0.85, h_floor) * step(h_floor, 1.5) * back;
    illum = mix(illum, rm_ss(2.6, 0.0, length(vec2<f32>(px - screen_x, h_floor - 1.1))) * 0.55 + 0.05, tv);
    var screen_color = RM_SCREEN;
    var flicker = 1.0;
    if (cine) {
        // a screen's picture: its brightness cut to cut, its colour wandering cool to warm.
        let ph = work.w * mix(0.6, 1.4, rm_h(seed, 45.0)) + seed * 97.0;
        flicker = 0.7 + 0.3 * sin(ph * 2.3) * sin(ph * 0.71 + 1.3);
        screen_color = mix(RM_SCREEN, mix(vec3<f32>(0.55, 0.75, 1.0), vec3<f32>(1.0, 0.8, 0.62), 0.5 + 0.5 * sin(ph * 0.37)), 0.45);
    }
    lamp_color = mix(lamp_color, screen_color * (1.0 - look.sources.x), tv * 0.85);
    glow = glow * (1.0 - tv) + screen * tv * 2.4 * flicker;
    if (cine) {
        illum = mix(illum, illum * flicker, tv);
    }
    let room_radiance = albedo * illum + glow;

    // ---- daylight ----
    let deep = clamp(pz / depth, 0.0, 1.0);
    let day_face = back * 0.78 + side * 0.55 + ceiling * 0.38 + floor_face * 1.0;
    let day_fall = mix(1.0, 0.24, sqrt(deep));
    let day_illum = day_face * day_fall;
    // the room is lit by the daylight that reaches into it (RM_DAY_DEPTH of the facade's).
    var day_room = (albedo * day_illum + glow * max(shop, office) * 1.1) * RM_DAY_DEPTH;
    if (fg) {
        // (`--facade-glass`) an office ceiling near the glass takes the light
        // the floor and desks throw up; its troffers are on in most rooms
        // (FG_OFFICE_LIT) and read by day as a lit diffuser does against the
        // daylight, a few times the tile round it, not as a lamp (the
        // default's gain drew every office's troffers as white shards).
        let fg_illum = (day_face + ceiling * office * FG_OFFICE_CEILING_DAY) * day_fall;
        let fg_glow = shop * 1.1 + office * FG_TROFFER_DAY * step(rm_h(seed, 52.0), FG_OFFICE_LIT);
        day_room = (albedo * fg_illum + glow * fg_glow) * RM_DAY_DEPTH;
    }

    // ---- at the glass: curtains, blinds, sheers ----
    var light_radiance = lamp_color * level * 0.3 * mix(1.0, 0.72, office);
    let lit_rooms = rd_on && SF_LIT_ROOMS && (skyu.flags.x & SKY_LIT_ROOMS) != 0u;
    // (`--lit-rooms`) the night rig's share: the lamps' units per lux are the night
    // rig's (a day sky in them would be hundreds of times too bright), so the
    // photometric room comes in as the night does (`nightness`), the old level by day.
    let lit_share = select(0.0, max(skyu.night.z, skyu.more2.z), lit_rooms);
    if (lit_rooms) {
        // (`--lit-rooms`) a home's lamp on the street lamps' photometric scale: a white
        // surface where `illum` is 1 (1.5 m from the lamp) at RD_HOME_LUX, in the lamps'
        // units per lux without the practicals' gain (o.night carries it).
        light_radiance = mix(light_radiance, lamp_color * level * RD_HOME_LUX * skyu.bloom_w2.z / (lk_practical_gain() * LK_PI), lit_share);
    }
    // (`--shop-light`) a shop room lit by its own light (its colour and its
    // window's luminance), or dark when its shop is closed; each room keeps the
    // rooms' rule past its own distance in the lights' last stretch.
    var shop_lit = -1.0;
    if (rm_shop_override.w != 0.0 && shop > 0.5 && rm_h(seed, 77.0) >= abs(rm_shop_override.w) - 1.0) {
        shop_lit = select(0.0, 1.0, rm_shop_override.w > 0.0);
        light_radiance = rm_shop_override.rgb / RM_SHOP_ROOM_MEAN;
    }
    var radiance = room_radiance * light_radiance;
    let detail = 1.0 - rm_ss(90.0, 220.0, distance);
// sf:WINDOW_SUNLIGHT+
    var ws_rm = vec3<f32>(0.0);
    let ws_rm_tv_in = select(0.76, 0.48, office > 0.5);
    let ws_rm_cov_e = look.key.xyz * (rm_ws_sun_vis * max(rm_ws_sun_in.z, 0.0) * ws_rm_tv_in) + rm_ws_sky_irr * (ws_rm_tv_in * 0.55);
// sf:end
    {
        let style = rm_h(seed, 30.0);
        let ux = local.x / W;
        let uy = local.y / H;
        let glass_footprint = distance * work.y / into;
        let curtain_style = step(style, 0.26) * (1.0 - shop) * (1.0 - office);
        let cl = mix(0.1, 0.42, rm_h(seed, 31.0));
        let cr = mix(0.1, 0.42, rm_h(seed, 32.0));
        let in_curtain = max(step(ux, cl), step(1.0 - cr, ux)) * curtain_style;
        let folds = rm_filtered(sin(local.x * 11.0 + seed * 40.0) * 0.1 + sin(local.x * 4.3 + seed * 13.0) * 0.06, 0.0, glass_footprint, 0.3) + 0.84;
        let curtain_col = mix(mix(vec3<f32>(0.85, 0.78, 0.62), vec3<f32>(0.62, 0.22, 0.18), step(0.6, rm_h(seed, 33.0))), vec3<f32>(0.35, 0.45, 0.62), step(0.85, rm_h(seed, 33.0)));
        var curtain = curtain_col * folds * 0.5 * light_radiance * max(illum, 0.5);
        // (`--room-depth`) a covering at the glass glows by the light its lamp
        // sends to its back (inverse square, cosine): a hot spot over the lamp,
        // falling off across the window (a screen's dim light in a TV room).
        var e_glass = 1.0;
        if (rd_on) {
            let tg = lamp_at - vec3<f32>(local.x, local.y, 0.0);
            let dg2 = dot(tg, tg);
            e_glass = mix(RD_LAMP_K * lamp_at.z * inverseSqrt(max(dg2, 1e-4)) / (dg2 + 0.25) + RD_BOUNCE, 0.15, tv);
            curtain = curtain_col * folds * light_radiance * RD_FABRIC * e_glass;
        }
        radiance = mix(radiance, curtain, in_curtain);
        day_room = mix(day_room, curtain_col * folds * 0.62, in_curtain);
        var blind_style = max(step(0.26, style) * step(style, 0.46) * (1.0 - shop), step(style, 0.3) * office);
        var blind_to = mix(0.2, 0.95, rm_h(seed, 34.0));
        var blind_col = vec3<f32>(0.82, 0.8, 0.76);
        var screen = 0.0;
        if (RM_BLIND_RUNS && rm_run_seed >= 0.0 && office > 0.5) {
            // a tenant's run: one choice and one of three levels for the run.
            blind_style = step(rm_h(rm_run_seed, 30.0), 0.34);
            blind_to = 0.3 + 0.3 * floor(rm_h(rm_run_seed, 34.0) * 3.0);
        }
        if (fg) {
            // (`--facade-glass`) most office windows carry a blind or a solar
            // screen, each at its own height, some all the way down: the
            // grid of a tower's windows broken window by window, as a street
            // sees it.
            blind_style = max(blind_style, step(style, FG_OFFICE_BLINDS) * office);
            let b = rm_h(seed, 34.0);
            blind_to = select(mix(0.1, 0.85, b / 0.8), 1.0, b > 0.8);
            screen = step(rm_h(seed, 35.0), FG_SOLAR_SCREENS) * office;
            blind_col = mix(mix(blind_col, vec3<f32>(0.66, 0.66, 0.64), step(0.6, rm_h(seed, 36.0))), FG_SCREEN_COL, screen);
        }
        let covered = step(1.0 - blind_to, uy) * blind_style;
        let slat = fract(local.y / 0.045);
        // a solar screen's open weave lets FG_SCREEN_OPEN of the room through, with no slats.
        let gap = mix(rm_slats(0.78, 0.86, 0.17, slat, glass_footprint, 0.045) * detail, FG_SCREEN_OPEN, screen);
        let blind = mix(blind_col * 0.42 * light_radiance * select(1.0, RD_SLATS * e_glass, rd_on), radiance * 0.7, gap);
        radiance = mix(radiance, blind, covered);
        day_room = mix(day_room, mix(blind_col * 0.7, day_room * 0.7, gap), covered);
// sf:WINDOW_SUNLIGHT+
        if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
            let n_int = vec3<f32>(-sign(along) * side, floor_face - ceiling, -back);
            let ws_d = select(0.0, blind_to, blind_style > 0.5);
            let ws_c = select(vec2<f32>(0.0), vec2<f32>(cl, cr), curtain_style > 0.5);
            ws_rm = rm_ws_eval_point(vec3<f32>(px, py, pz), n_int, albedo, W, H, depth, ws_d, ws_c, ws_rm_tv_in);
            ws_rm = mix(ws_rm, (curtain_col * folds / LK_PI) * ws_rm_cov_e * 0.82, in_curtain);
            ws_rm = mix(ws_rm, mix((blind_col / LK_PI) * ws_rm_cov_e * 0.80, ws_rm * 0.72, gap), covered);
        }
// sf:end
        if (fg) {
            // (`--facade-glass`) a home's roller shade: an opaque fabric pulled
            // part way down, pale by day, glowing in its lamp's colour by night.
            let shade_style = step(0.58, style) * step(style, 0.72) * (1.0 - shop) * (1.0 - office);
            let shade_to = mix(0.15, 0.9, rm_h(seed, 37.0));
            let hem = step(1.0 - shade_to, uy);
            let shade_col = mix(mix(vec3<f32>(0.86, 0.82, 0.72), vec3<f32>(0.78, 0.78, 0.76), step(0.5, rm_h(seed, 38.0))), vec3<f32>(0.42, 0.46, 0.52), step(0.85, rm_h(seed, 38.0)));
            let shaded = hem * shade_style;
            // lit from behind by the room's lamp: brightest across from it, falling off to the edges,
            // the light leaking past the fabric's edges in a thin bright line
            let lamp_u = clamp(lamp_x / W, 0.15, 0.85);
            let glow_at = exp(-pow((ux - lamp_u) / 0.55, 2.0) - pow((uy - 0.75) / 0.9, 2.0));
            let leak = rm_filtered(1.0 - rm_ss(0.012, 0.03, min(local.x, W - local.x)), 0.05, glass_footprint, 0.06);
            radiance = mix(radiance, shade_col * light_radiance * 0.34 * max(illum, 0.6) * (0.55 + 0.75 * glow_at) + light_radiance * leak * 0.25, shaded);
            day_room = mix(day_room, shade_col * 0.72, shaded);
// sf:WINDOW_SUNLIGHT+
            if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
                ws_rm = mix(ws_rm, (shade_col / LK_PI) * ws_rm_cov_e * 0.80, shaded);
            }
// sf:end
        }
        let sheer_style = step(0.46, style) * step(style, 0.58) * (1.0 - shop) * (1.0 - office);
        radiance = mix(radiance, radiance * 0.45 + light_radiance * 0.18 * select(1.0, RD_SLATS * e_glass, rd_on), sheer_style);
        day_room = mix(day_room, day_room * 0.5 + vec3<f32>(0.25), sheer_style);
// sf:WINDOW_SUNLIGHT+
        if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
            ws_rm = mix(ws_rm, ws_rm * 0.52 + (vec3<f32>(0.78, 0.76, 0.72) / LK_PI) * ws_rm_cov_e * 0.34, sheer_style);
        }
// sf:end
    }
    // Soft cap on the max channel toward paneCap 0.24 (not on a shop lit by its own light).
    if (rd_on && shop_lit < 0.0) {
        // (`--room-depth`) the cap on the room's level (its mean, about half its
        // light's), not on each pixel: the lamp's hot spot and the dark corners stay.
        let peak = max(max(light_radiance.x, light_radiance.y), light_radiance.z) * 0.5;
        let over = peak / mix(RD_ROOM_CAP, RD_LIT_CAP, lit_share);
        radiance = radiance * pow(1.0 + over * over * over, -1.0 / 3.0);
    } else if (shop_lit < 0.0) {
        let peak = max(max(max(radiance.x, radiance.y), radiance.z), 1e-4);
        // (`--room-lit-runs`) an office run's own cap, so lit runs differ in brightness.
        var cap = select(0.24, 0.24 * mix(0.5, 1.0, rm_h(rm_lit_seed, 46.0)), run_on);
        if (SF_GLASS_RT && shop > 0.5) {
            // (`--glass-rt` without `--shop-light`, e.g. `medium --glass-rt`): keep un-modeled
            // empty shop shells deep & atmospheric at night so glass reflections never wash out.
            cap = 0.062;
            radiance = radiance * mix(1.0, 0.38, deep);
        }
        let over = peak / cap;
        radiance = radiance * pow(1.0 + over * over * over, -1.0 / 3.0);
    }
    let fresnel = glass_schlick(0.04, into, 5.0);
    let day_level = mix(0.62, 1.18, rm_h(seed, 3.0));
    let far = rm_ss(140.0, 420.0, distance) * 0.55;
    let show = (1.0 - fresnel) * has_room * (1.0 - far) * 0.95;
    let kind_gain = mix(mix(1.0, 1.2, office), 1.0, shop);
    // all of it is seen through the pane (RM_DAY_THROUGH, the tinted glass's transmission).
    o.day = vec4<f32>(min(day_room * day_level * kind_gain, vec3<f32>(1.0)) * RM_DAY_THROUGH, show);
    // (`--night-photometry`) a room lit by its own lamp carries the practicals' gain (a shop's own light below has it already).
    o.night = radiance * (1.0 - fresnel) * lit * env.x * has_room * lk_practical_gain();
    if (shop_lit >= 0.0) {
        // the light carries the dusk (sky.rs: the lamps' units times the rooms' dusk).
        o.night = radiance * (1.0 - fresnel) * shop_lit * has_room;
    }
// sf:WINDOW_SUNLIGHT+
    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
        let ws_tv_out = select(0.82, 0.56, office > 0.5);
        rm_ws_day_rad = ws_rm * ((1.0 - rm_double_fresnel(into)) * ws_tv_out * has_room * (1.0 - far));
        rm_ws_f0 = select(0.082, 0.14, office > 0.5);
    }
// sf:end
    // (stage W5's hook, `rm_w5`: rm_kit_pane hands the room to `wx_room_life`)
    return o;
}

// (`--shop-light`, stage N1) The light of the shop behind a pane at `world`
// (outward normal `n`) in the frame's lights (sky_lights.wgsl `lights_shops`,
// kind SHOP_KIND), the one nearest across this front: rgb its window's
// radiance (its colour times its candela over the glazed area it stands for,
// in the lamps' units: the window's luminance, sky.rs), w 1; w 0: none (the
// shop is dark, or past the clusters).
fn rm_shop_light(world: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    let rel = world - skyu.eye.xyz;
    let vz = dot(rel, skyu.cam_fwd.xyz);
    if (vz < skyu.cluster.x || vz > skyu.cluster.y) {
        return vec4<f32>(0.0);
    }
    let vx = dot(rel, skyu.cam_right.xyz);
    let vy = dot(rel, skyu.cam_up.xyz);
    let ndc = vec2<f32>(vx / (vz * skyu.cluster.z * skyu.cluster.w), vy / (vz * skyu.cluster.z));
    let g = skyu.lights.yzw;
    let tx = u32(clamp((ndc.x * 0.5 + 0.5) * f32(g.x), 0.0, f32(g.x) - 1.0));
    let ty = u32(clamp((0.5 - ndc.y * 0.5) * f32(g.y), 0.0, f32(g.y) - 1.0));
    let tz = u32(clamp(log(vz / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x) * f32(g.z), 0.0, f32(g.z) - 1.0));
    let c = (tz * g.y + ty) * g.x + tx;
    let count = min(sky_clusters[c], SKY_CLUSTER_CAP);
    let base = g.x * g.y * g.z + c * SKY_CLUSTER_CAP;
    let nh = normalize(n.xz + vec2<f32>(1e-6, 0.0));
    var best = 1e9;
    var out = vec4<f32>(0.0);
    for (var k = 0u; k < count; k = k + 1u) {
        let li = sky_lights[sky_clusters[base + k]];
        if (li.kind != SHOP_KIND) {
            continue;
        }
        let lh = normalize(li.dir.xz + vec2<f32>(1e-6, 0.0));
        let d = world - li.pos;
        // the same front (its normal), in front of the light by about its setback (a door's
        // recess may stand behind it), along the front within a bay or two, within the storey.
        let ahead = dot(d.xz, lh);
        let along = abs(dot(d.xz, vec2<f32>(-lh.y, lh.x)));
        if (dot(nh, lh) < 0.7 || ahead < -1.0 || ahead > 1.2 || along > 4.0 || abs(d.y) > 3.0) {
            continue;
        }
        let score = along + abs(ahead - 0.3) + 0.5 * abs(d.y);
        if (score < best) {
            best = score;
            out = vec4<f32>(li.color * li.intensity / max(li.size, 0.25), 1.0);
        }
    }
    return out;
}

// (`--shop-light`, stage N2) A kit shop pane's room by its shop's trade
// (shop_rooms.wgsl `sr_room`, its front `f` from the table): one room behind
// every pane of the shop, lit by the shop's own light (`rm_shop_override`:
// its window's radiance where N1's lookup found it, dark where it did not),
// by day seen through the glass at the day's level; a vacant shop's emptied
// room (W5's paper goes over it, `--street-life`, in rm_kit_pane).
fn rm_shop_pane(f: SrFront, pos: vec3<f32>, n: vec3<f32>, dir: vec3<f32>, distance: f32, work: vec4<f32>) -> RmOut {
    var o: RmOut;
    let into = max(dir.z, 0.02);
    var r: SrRoom;
    let w = max(f.s1 - f.s0, 1.0);
    r.size = vec3<f32>(w, clamp(f.head + mix(0.45, 1.2, sr_r(f.key, 1u, 0)), 2.9, 4.8), mix(7.0, 12.0, sr_r(f.key, 2u, 0)));
    r.fit = f.fit;
    r.goods = f.goods;
    r.key = f.key;
    r.vacant = f.vacant;
    r.work = f.work;
    r.kind = f.kind;
    let ro = vec3<f32>(clamp(f.x, 0.0, w), clamp(pos.y - f.floor, 0.0, r.size.y), max(f.z, 0.0));
    // (`--room-depth`) the lit surfaces at the street's exposure (`RD_SHOP_SURFACE`)
    sr_surface = select(1.0, RD_SHOP_SURFACE, SF_ROOM_DEPTH && (skyu.flags.x & SKY_ROOM_DEPTH) != 0u);
    // sf:SHOP_PATRONS+
    // (`--shop-patrons`) the people by the hour: the world clock for their sway and stroll,
    // the shops' evening occupancy and the windows' dusk it acts by (none by day), the local
    // hour (the cinematic look's clock, work.w; none without it: every trade open)
    sr_anim_time = skyu.wet.w;
    sr_shop_occ = look.rooms_env.z;
    sr_shop_dusk = look.rooms_env.x;
    sr_shop_hour = select(-1.0, work.w / 3600.0, work.w > 0.0);
    // sf:end
    let room = sr_room(ro, vec3<f32>(dir.x, dir.y, into), r, work.y, distance);
    // sf:SHOP_PATRONS+
    sr_anim_time = 0.0;
    sr_shop_occ = -1.0;
    sr_shop_dusk = 1.0;
    sr_shop_hour = -1.0;
    // sf:end
    sr_surface = 1.0;
    // (seen as the eye adapted to this window sees it: `sr_adapt`)
    let light = select(vec3<f32>(0.0), rm_shop_override.rgb, rm_shop_override.w > 0.0) * sr_adapt(f.lum);
    let fresnel = select(glass_schlick(0.04, into, 5.0), rm_double_fresnel(into), rm_atlas_active());
    let far = rm_ss(140.0, 420.0, distance) * 0.55;
    let show = (1.0 - fresnel) * (1.0 - far) * 0.95;
    let day_level = mix(0.85, 1.1, sr_r(f.key, 3u, 0));
    o.day = vec4<f32>(min(room.day * RM_DAY_DEPTH * day_level, vec3<f32>(1.0)) * RM_DAY_THROUGH, show);
    o.night = room.night * light * (1.0 - fresnel);
// sf:WINDOW_SUNLIGHT+
    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
        let shop_e = look.key.xyz * (rm_ws_sun_vis * max(rm_ws_sun_in.z, 0.0) * 0.45) + rm_ws_sky_irr * 0.48;
        rm_ws_day_rad = (room.day * day_level / LK_PI) * shop_e * ((1.0 - fresnel) * 0.78 * (1.0 - far));
        rm_ws_f0 = 0.077;
    }
// sf:end
    if (rm_atlas_active() && !f.vacant) {
        // Non-vacant shops: trade-diverse night display-case/security glow when closed, vibrant
        // storefront readability by trade (warm amber cafes, cool white/cyan pharmacies & markets,
        // ruby/emerald/cobalt bars), and clear interior fixture legibility in shaded daytime canyons.
        var tr_tint = vec3<f32>(0.36, 0.27, 0.145);
        var tr_open = vec3<f32>(0.24, 0.17, 0.085);
        if (SF_AAA_DETAIL) {
            let th = sr_r(f.key, 191u, 0);
            if (f.kind == 0u || f.kind == 1u) {
                // Restaurant / Cafe: rich warm golden-amber glow
                tr_tint = vec3<f32>(0.42, 0.25, 0.10);
                tr_open = vec3<f32>(0.28, 0.16, 0.06);
            } else if (f.kind == 2u) {
                // Bar / Tavern / Lounge: ruby-coral, emerald-teal, cobalt, or deep amber accent
                if (th < 0.34) {
                    tr_tint = vec3<f32>(0.46, 0.16, 0.18);
                    tr_open = vec3<f32>(0.30, 0.10, 0.12);
                } else if (th < 0.66) {
                    tr_tint = vec3<f32>(0.14, 0.38, 0.30);
                    tr_open = vec3<f32>(0.10, 0.26, 0.20);
                } else {
                    tr_tint = vec3<f32>(0.16, 0.26, 0.48);
                    tr_open = vec3<f32>(0.11, 0.18, 0.32);
                }
            } else if (f.kind == 4u || f.kind == 5u || f.kind == 6u || f.kind == 9u) {
                // Market / Laundromat / Pharmacy / Fitness: crisp cool ice-white / mint-cyan fluorescent LED
                tr_tint = vec3<f32>(0.24, 0.36, 0.44);
                tr_open = vec3<f32>(0.16, 0.24, 0.30);
            } else {
                // Liquor / Salon / Retail: mix of clean gallery white, cool aqua, and warm rose-amber
                if (th < 0.38) {
                    tr_tint = vec3<f32>(0.36, 0.36, 0.38);
                    tr_open = vec3<f32>(0.22, 0.23, 0.25);
                } else if (th < 0.70) {
                    tr_tint = vec3<f32>(0.22, 0.36, 0.42);
                    tr_open = vec3<f32>(0.15, 0.24, 0.28);
                } else {
                    tr_tint = vec3<f32>(0.42, 0.26, 0.18);
                    tr_open = vec3<f32>(0.27, 0.17, 0.11);
                }
            }
        }
        let dusk = look.rooms_env.x;
        if (rm_shop_override.w <= 0.0 && dusk > 0.01) {
            let sec_gain = select(1.0, 1.48, SF_PHOTOREAL);
            let sec_cap = select(0.48, 0.64, SF_PHOTOREAL);
            o.night = o.night + min(room.night * tr_tint * sec_gain, vec3<f32>(sec_cap)) * (1.0 - fresnel) * dusk * (1.0 - far) * lk_practical_gain();
        } else if (rm_shop_override.w > 0.0 && dusk > 0.01) {
            // Preserve calibrated `shop_rooms.wgsl` shelf/aisle contrast with subtle shadow-corner fill
            // and a soft highlight shoulder so bright displays and cooler walls never clip flat white.
            let fill = min(room.day * tr_open, vec3<f32>(select(0.028, 0.056, SF_PHOTOREAL))) * (1.0 - fresnel) * dusk * (1.0 - far);
            let s_col = o.night * select(0.78, 1.04, SF_PHOTOREAL) * select(vec3<f32>(1.0), vec3<f32>(1.06, 0.96, 0.82), SF_PHOTOREAL) + fill;
            let s_peak = max(max(max(s_col.x, s_col.y), s_col.z), 1e-4);
            let s_cap = select(0.95, 0.56, SF_PHOTOREAL) * max(lk_practical_gain(), 1.0);
            let s_over = s_peak / s_cap;
            o.night = s_col * select(pow(1.0 + s_over * s_over * s_over, -1.0 / 3.0), pow(1.0 + s_over * s_over, -0.5), SF_PHOTOREAL);
        }
        let day_w = clamp(1.0 - dusk, 0.0, 1.0) * (1.0 - far);
        if (day_w > 0.01) {
            o.night = o.night + min(room.day * vec3<f32>(0.18, 0.16, 0.13), vec3<f32>(0.26)) * (1.0 - fresnel) * day_w;
        }
    }
    return o;
}

// sf:PANE_GRID+
// (`--pane-grid`) the pane of an authored (Blender) building's glazing at `world`, on the face whose
// horizontal tangent is `tf`: its storeys from the building's weathering record (facade.rs
// `weather_record`: the ground and first upper floor, the storey height), each storey's glazing
// split at its transom (0.52 of the storey up), and each structural bay (`column_m`) cut into lites
// of about 1.5 m. With no record: 1.5 x 1.8 m lites anchored in the world (as a kit ribbon's).
struct RmGlassPane {
    cell: vec2<f32>,
    q: vec2<f32>,
    ly: f32,
    size: vec2<f32>,
}

fn rm_authored_pane(world: vec3<f32>, tf: vec3<f32>, group: u32) -> RmGlassPane {
    var origin = vec2<f32>(0.0);
    var base_y = 0.0;
    var first_upper = 1.8;
    var storey_h = 3.6;
    var column = 1.5;
    if (group < arrayLength(&fa_weather_recs) / 13u) {
        let rec = group * 13u;
        if ((u32(fa_weather_recs[rec + 9u].y) & 32u) != 0u) {
            let v0 = fa_weather_recs[rec];
            base_y = v0.x;
            origin = vec2<f32>(v0.y, -v0.z);
            first_upper = 3.6;
            storey_h = 3.0;
            let b0 = fa_weather_recs[rec + 9u].z;
            let b1 = fa_weather_recs[rec + 9u].w;
            if (b0 > base_y + 1.5 && b0 < base_y + 8.0) {
                first_upper = b0 - base_y;
            }
            if (b1 > b0 + 2.0 && b1 < b0 + 5.5) {
                storey_h = b1 - b0;
            }
            let col = fa_weather_recs[rec + 1u].x;
            if (col >= 1.0 && col <= 12.0) {
                column = col;
            }
        }
    }
    var fl = 0.0;
    var ly = max(world.y - base_y, 0.0);
    var sh = first_upper;
    if (ly >= first_upper) {
        let dy = ly - first_upper;
        fl = 1.0 + floor(dy / storey_h);
        ly = dy - (fl - 1.0) * storey_h;
        sh = storey_h;
    }
    let sub = step(sh * 0.52, ly);
    let row_h = select(sh * 0.52, sh * 0.48, sub > 0.5);
    let ly_row = ly - sub * sh * 0.52;
    let pw = column / max(1.0, round(column / 1.5));
    let along = dot(world.xz - origin, tf.xz) / pw;
    var p: RmGlassPane;
    p.cell = vec2<f32>(floor(along), fl * 2.0 + sub);
    p.q = vec2<f32>(fract(along) * 2.0 - 1.0, clamp(ly_row / row_h * 2.0 - 1.0, -1.0, 1.0));
    p.ly = ly_row;
    p.size = vec2<f32>(pw, row_h);
    return p;
}

// (`--pane-grid`) the shared pane model's slope on that pane, faded by the pixel's footprint `fp` (metres).
fn rm_authored_pane_slope(world: vec3<f32>, tf: vec3<f32>, group: u32, fp: f32) -> vec2<f32> {
    let gp = rm_authored_pane(world, tf, group);
    let s = min(gp.size.x, gp.size.y);
    let keep = 1.0 - rm_ss(0.25 * s, 0.9 * s, fp);
    let wave_keep = 1.0 - rm_ss(0.25 * GLASS_WAVE_M, 0.8 * GLASS_WAVE_M, fp);
// sf:end
// sf:PANE_GRID&!WHOLE_PANES+
    let h = glass_pane_hash(vec3<f32>(gp.cell, f32(group % 4093u) * 0.37 + 1.3));
    return glass_pane_slope(h, gp.q, gp.ly, keep, wave_keep);
}
// sf:end
// sf:WHOLE_PANES+
    // (`--whole-panes`) these lites follow the building's own bays, so their joints stay. The draw is one
    // of whole numbers: the sine's turns over with the compiler's last bit.
    let own = wp_draws(vec3<f32>(gp.cell, f32(group)));
    return glass_pane_slope(own.a, gp.q, gp.ly, keep, wave_keep * wp_wave(length(world - frame.cam_pos.xyz), true));
}
// sf:end

// Per-pane architectural float-glass bow and tilt for exterior Blender GLB glazing (`kind == 4u`).
fn rm_blender_pane_normal(pos: vec3<f32>, ng: vec3<f32>, group: u32) -> vec3<f32> {
    let n = normalize(ng + vec3<f32>(0.0, 0.0, 1e-5));
    let t = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
    let u = vec3<f32>(0.0, 1.0, 0.0);
    let pw = 1.35;
    let ph = 1.85;
    let a = dot(pos, t);
    let cell = vec2<f32>(floor(a / pw), floor(pos.y / ph));
    let q = vec2<f32>(fract(a / pw), fract(pos.y / ph)) * 2.0 - 1.0;
    let seed = select(fract(sin(fract(f32(group) * 0.0731 + cell.x * 0.1031 + cell.y * 0.13787) * 311.7) * 43758.5453), rm_cell_draw(vec3<f32>(f32(group), cell)), RM_STEADY);
    let tx = (rm_h(seed, 53.0) - 0.5) * 2.0 * FG_TILT + q.x * FG_BOW;
    let ty = (rm_h(seed, 54.0) - 0.5) * 2.0 * FG_TILT + q.y * FG_BOW;
// sf:WINDOW_GLASS+
    // (`--window-glass`) the film on the authored building's old glass (`wg_film`)
    let fp_b = length(pos - frame.cam_pos.xyz) * look.rooms_work.y;
    wg_dirt = wg_film(a, pos.y, q * 0.5 + 0.5, vec2<f32>(pw, ph), seed, 0.6 + 0.3 * rm_h(seed, 55.0), fp_b) * RW_FILM;
// sf:end
// sf:PANE_GRID+
    // (`--pane-grid`) the building's own lites and the shared pane model, not a fixed world grid
    let d_pg = rm_authored_pane_slope(pos, t, group, length(pos - frame.cam_pos.xyz) * look.rooms_work.y);
    return normalize(n + t * d_pg.x + u * d_pg.y);
// sf:end
// sf:!PANE_GRID+
    return normalize(n + t * tx + u * ty);
// sf:end
}

// 3D parallax interior room + night lamps for all exterior Blender GLB glazing (`kind == 4u`,
// `lod_role == 1u`, never touching the playable house). Reads building elevation/seed from
// `fa_weather_recs[group]` when present, classifies residential / office / retail / lobby,
// and samples the 24-room parallax atlas (`rm_atlas_room`).
fn rm_blender_pane(
    pos: vec3<f32>,
    ng: vec3<f32>,
    cam: vec3<f32>,
    room_kind: u32,
    env: vec4<f32>,
    work: vec4<f32>,
    group: u32,
    ob_min: vec3<f32>,
    ob_max: vec3<f32>,
) -> RmOut {
    var base_y = ob_min.y;
    var b_seed = fract(f32(group % 4093u) * 0.6180339);
    if (group < arrayLength(&fa_weather_recs) / 13u) {
        let flags = u32(fa_weather_recs[group * 13u + 9u].y);
        if ((flags & 32u) != 0u) {
            let w = fa_authored(group);
            base_y = w.base_y;
            b_seed = fract(w.patch_seed * 0.6180339);
        }
    }
    let bldg_h = max(ob_max.y - base_y, 3.0);
    let h_above = max(pos.y - base_y, 0.0);
    let ground_lim = select(select(4.3, 5.8, room_kind == 2u), select(4.5, 6.8, room_kind == 2u || bldg_h >= 18.0), SF_AAA_DETAIL);
    let is_ground = h_above < ground_lim;
    let is_shop = (room_kind == 2u) || (is_ground && bldg_h >= 13.0 && rm_h(b_seed, 19.0) < 0.72);
    let is_office = !is_shop && (bldg_h >= 22.0 || (bldg_h >= 14.5 && rm_h(b_seed, 21.0) < 0.45));
    let shop = select(0.0, 1.0, is_shop);
    let office = select(0.0, 1.0, is_office);
// sf:WINDOW_GLASS+
    wg_single = select(0.0, 1.0, !is_shop && !is_office); // (`--window-glass`) a home's old sash: single glazing
// sf:end

    let storey_h = select(select(3.15, 3.65, is_office), select(4.2, select(5.6, 6.6, SF_AAA_DETAIL && bldg_h >= 18.0), room_kind == 2u || (SF_AAA_DETAIL && bldg_h >= 18.0)), is_shop && is_ground);
    let cell_w = select(select(2.35, 2.95, is_office), 3.35, is_shop);
    let n = normalize(ng + vec3<f32>(0.0, 0.0, 1e-5));
    let tangent = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
// sf:WINDOW_SUNLIGHT+
    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
        rm_ws_begin_pane(pos, n, tangent);
    }
// sf:end
    let a = dot(pos, tangent) + rm_h(b_seed, 22.0) * cell_w;
    let ix = floor(a / cell_w);
    let iy = floor(h_above / storey_h);
    let sill_off = select(0.65, 0.22, is_shop && is_ground);
    let win_h = max(storey_h - sill_off - 0.32, 1.45);
    let local = vec2<f32>(a - ix * cell_w, clamp((h_above - iy * storey_h) - sill_off, 0.0, win_h));
    let size = vec2<f32>(cell_w, win_h);

    let view = normalize(pos - cam);
// sf:PANE_WEATHER+
    var dir = vec3<f32>(dot(view, tangent), view.y, max(-dot(view, n), 0.04));
// sf:PANE_WEATHER-
    let dir = vec3<f32>(dot(view, tangent), view.y, max(-dot(view, n), 0.04));
// sf:end
    let distance = length(pos - cam);
    let seed = select(fract(sin(fract(b_seed * 13.7 + ix * 0.1031 + iy * 0.13787) * 311.7) * 43758.5453), rm_cell_draw(vec3<f32>(f32(rm_step(b_seed)), ix, iy)), RM_STEADY);

    // Occupancy & lighting hierarchy (residential homes, office tenant zones, warm retail/lobbies)
    let band = 0.08;
    let share = mix(env.y, env.z, shop);
    let lit_home = rm_ss(rm_h(seed, 1.0) - band, rm_h(seed, 1.0) + band, share);
    let floor_phase = rm_h(fract(b_seed + iy * 0.6180339), 41.0);
    let floor_share = min(work.x / 0.7, 1.0);
    let floor_lit = rm_ss(floor_phase - band, floor_phase + band, floor_share);
    let zone = floor(ix / mix(3.0, 6.0, rm_h(fract(b_seed + iy * 0.173), 61.0)));
    let zone_lit = rm_ss(rm_h(fract(b_seed * 7.13 + iy * 0.6180339 + zone * 0.4142136), 63.0) - 0.05, rm_h(fract(b_seed * 7.13 + iy * 0.6180339 + zone * 0.4142136), 63.0) + 0.05, floor_lit * 0.85 + 0.06);
    var lit = mix(lit_home, max(zone_lit * step(rm_h(seed, 42.0), 0.90), 0.04), office);
    var wl: WlWin;
    let wl_take = WL_ON && env.x > 0.0 && !is_shop;
    wl_near = -1.0;
    if (wl_take) {
        wl = wl_window(group, n, pos, fract(pos.y / WL_STOREY_M), is_office, env, work);
        lit = wl.on;
        wl_near = wl.on;
    }
    let level = mix(mix(0.45, 1.25, rm_h(seed, 3.0)), mix(0.55, 1.05, rm_h(seed, 3.0)), office);

    rm_run_seed = -1.0;
    rm_lit_seed = -1.0;
    rm_pane_h = h_above;
    rm_reveal_hit = false;
    rm_reveal_sun = 1.0;
    rm_sash_cov = 0.0;
    var room_local = local;
    if (SF_AAA_DETAIL && distance < 220.0) {
        // Ray-marched 3D recessed architectural window jambs, sloped sills, and head soffits on Blender GLBs
        let rev_depth = select(0.26, 0.18, is_office) * (1.0 - rm_ss(150.0, 220.0, distance));
        if (rev_depth > 0.02) {
            let rev = rm_recess_reveal(local, size, dir, n, tangent, rev_depth, seed, office);
            rm_reveal_sun = rev.sun_vis;
            if (rev.hit) {
                rm_reveal_hit = true;
                rm_reveal_n = rev.normal;
                rm_reveal_alb = rev.albedo;
                var ro: RmOut;
                ro.day = vec4<f32>(rev.albedo, 1.0);
                ro.night = vec3<f32>(0.0);
                return ro;
            }
            room_local = rev.local_glass;
        }
    }
// sf:PANE_WEATHER+
    // the glass is reached: on through the water and the fog on it
    dir = pw_room_dir(view, tangent, n);
    dir.z = max(dir.z, 0.04);
// sf:end
    rm_soft_frame = true;
    var out: RmOut;
// sf:HYBRID_ROOMS+
    if (rm_hybrid_active()) {
        out = rm_hybrid_room(room_local, size, dir, seed, shop, office, is_ground && (is_shop || (is_office && bldg_h >= 16.0)), distance, lit, level, env, work, -1.0, vec3<f32>(0.0), -1i);
    } else {
        out = rm_atlas_room(room_local, size, dir, seed, shop, office, is_ground && (is_shop || (is_office && bldg_h >= 16.0)), distance, lit, level, env, work, -1.0, vec3<f32>(0.0));
    }
// sf:end
// sf:HYBRID_ROOMS-
    out = rm_atlas_room(room_local, size, dir, seed, shop, office, is_ground && (is_shop || (is_office && bldg_h >= 16.0)), distance, lit, level, env, work, -1.0, vec3<f32>(0.0));
// sf:end
    rm_soft_frame = false;
    wl_near = -1.0;
    if (wl_take) {
        out.night = mix(wl_near_night(out.night, wl), wl_plain(wl, env.x), smoothstep(WL_ROOM_GONE.x, WL_ROOM_GONE.y, distance * work.y));
        if (h_above < 4.5) {
            out.night = out.night * WL_LOBBY;
        }
    }
    if (SI_ON && env.x > 0.0 && is_shop) {
        out.night = si_shade(out.night, group, n, pos, clamp(local.y / max(size.y, 0.3), 0.0, 1.0));
    }
    if (SF_AAA_DETAIL) {
        out.day = vec4<f32>(out.day.xyz * mix(0.48, 1.0, rm_reveal_sun), out.day.w);
    }
// sf:WINDOW_GLASS&WINDOW_SUNLIGHT+
    if (rm_ws_active) {
        // (`--window-glass`) the light the old glass's film scatters toward the eye (`wg_film`)
        _ = rm_blender_pane_normal(pos, ng, group);
        rw_film_rad = wg_film_light(n);
        out.night = out.night + rw_film_rad;
    }
// sf:end
    jn_authored_at = vec4<f32>(room_local, select(size, vec2<f32>(0.0), is_shop || is_office)); // (`--window-joinery`)
    return out;
}

// The pane frame (night-interiors.js `kitRoomArgs`, `paneFrameRay`) from a kit
// glass fragment: `pane` the vertex bytes (rooms.rs), `pos` world, `ng` the
// geometry normal (outward), `kind` the glass's room code (1 auto, 2 shop),
// `group` the building's LOD group (stage N2: its shops' fronts).
fn rm_kit_pane(pane: vec4<f32>, pos: vec3<f32>, ng: vec3<f32>, cam: vec3<f32>, kind: u32, env: vec4<f32>, work: vec4<f32>, group: u32) -> RmOut {
    rm_sash_cov = 0.0;
    rm_cov_share = 0.0;
    rm_ws_home = false;
    rw_film_rad = vec3<f32>(0.0);
    let b = u32(round(pane.z * 255.0));
    let qw = f32(b & 127u);
    let shop_code = f32(b >> 7u);
    let nwq = round(pane.w * 127.0);
    let office_code = step(nwq, -0.5);
    var size = vec2<f32>(qw, abs(nwq)) / 8.0;
    var local = pane.xy * size;
    let n = normalize(ng + vec3<f32>(0.0, 0.0, 1e-5));
    let tangent = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
// sf:WINDOW_SUNLIGHT+
    if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
        rm_ws_begin_pane(pos, n, tangent);
    }
// sf:end
    // a frame at the packing's limit (127 steps) does not locate its
    // window: that axis takes 3.6 m room cells anchored in the world, so the
    // seed below holds over each cell (rooms.rs RoomFixes).
    let fg = fg_on();
    let pix = length(pos - cam) * work.y;
    var fg_block = 0.0;
    if (RM_FRAMES && qw >= 127.0) {
        let a = dot(pos, tangent);
        if (fg) {
            // (`--facade-glass`) rooms of two or three mullion modules (by building),
            // the mullions at the modules' joints, filtered to their share under a pixel
            let rw = FG_MODULE_M * select(2.0, 3.0, fract(f32(group) * 0.6180339) > 0.5);
            local.x = a - floor(a / rw) * rw;
            size.x = rw;
            let mm = abs(fract(a / FG_MODULE_M + 0.5) - 0.5) * FG_MODULE_M;
            if (!JN_ON) {
                fg_block = rm_filtered(1.0 - rm_ss(0.5 * FG_MULLION_W - 0.01, 0.5 * FG_MULLION_W + 0.01, mm), FG_MULLION_W / FG_MODULE_M, pix, FG_MODULE_M * 0.25);
            }
        } else {
            local.x = a - floor(a / 3.6) * 3.6;
            size.x = 3.6;
        }
    }
    if (RM_FRAMES && abs(nwq) >= 127.0) {
        if (fg) {
            // (`--facade-glass`) the building's storeys (its sill rhythm, facade_age.wgsl
            // `fa_drivers`): each storey's room behind its vision glass, floor to ceiling, and
            // the opaque spandrel over it to the next floor, not 3.6 m cells of the world
            let dd = fa_drivers(fa_ages[group]);
            let floor0 = dd.base_y + dd.first_sill - FG_SILL_M;
            let yin = pos.y - floor0 - floor((pos.y - floor0) / dd.pitch) * dd.pitch;
            local.y = yin - FG_SILL_M;
            size.y = max(FG_VISION_M - FG_SILL_M - 0.4, 0.5);
            let span = rm_filtered(rm_ss(FG_VISION_M - 0.02, FG_VISION_M + 0.02, yin), (dd.pitch - FG_VISION_M) / dd.pitch, pix, dd.pitch * 0.5);
            fg_block = max(fg_block, span);
        } else {
            local.y = pos.y - floor(pos.y / 3.6) * 3.6;
            size.y = 3.6;
        }
    }
    // the storey and the stretch of facade (3.6 m, or a room) that runs of blinds and lights count in
    var stretch = floor(vec2<f32>(dot(pos, tangent), pos.y) / 3.6);
    tw_find(pane, pos);
    if (tw.found) {
        let room = tw_room();
        local = tw.at + vec2<f32>((tw.cell.x - room.x * room.y) * tw.pane.x, 0.0);
        size = tw.pane * vec2<f32>(room.y, 1.0);
        stretch = vec2<f32>(room.x, tw.cell.y);
        jn_sheet = vec4<f32>(tw.at, tw.pane); // (`--window-joinery`) its frames stand on the same grid
        fg_block = 0.0;
    }
    let view = normalize(pos - cam);
// sf:PANE_WEATHER+
    let dir = pw_room_dir(view, tangent, n); // through the water and the fog on the glass
// sf:PANE_WEATHER-
    let dir = vec3<f32>(dot(view, tangent), view.y, -dot(view, n));
// sf:end
    rm_run_seed = -1.0;
    let corner = pos - tangent * local.x - vec3<f32>(0.0, local.y, 0.0);
    let c = floor(corner * 2.0 + 0.5);
    let seed = rm_pane_seed(c);
    let forced_shop = select(0.0, 1.0, kind == 2u);
    let shop = max(forced_shop, shop_code);
    let office = office_code * (1.0 - forced_shop);
// sf:WINDOW_GLASS+
    wg_single = select(0.0, 1.0, shop < 0.5 && office < 0.5); // (`--window-glass`) a home's old sash: single glazing
// sf:end
    let distance = length(pos - cam);
    let nw = normalize(vec3<f32>(n.x, 0.0, n.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let plane_off = floor(dot(pos.xz, nw.xz) * 0.5 + 0.5);
    let facing = floor(nw.xz * 8.0 + 0.5);
    let heading = facing.x * 0.37 + facing.y * 0.71;
    let plane_hash = select(fract(sin(plane_off * 0.1031 + heading) * 43758.5453), rm_cell_draw(vec3<f32>(plane_off, facing)), RM_STEADY);
    let pane_bottom = pos.y - local.y;
    rm_pane_h = pane_bottom - fa_drivers(fa_ages[group]).base_y;
    // (`SF_AAA_DETAIL`) Residential wrought-iron porch sconce lanterns emitted inside recessed entry
    // vestibules (`elevation.rs` / `edwardian_flats.rs`, 0.27 x 0.30 m): warm 2250 K incandescent glow at dusk & night!
    if (SF_AAA_DETAIL && size.x > 0.05 && size.y > 0.05 && size.x <= 0.38 && size.y <= 0.38 && rm_pane_h < 4.5 && office < 0.5 && shop < 0.5) {
        var lo: RmOut;
        let q = clamp(local / max(size, vec2<f32>(0.05)), vec2<f32>(0.0), vec2<f32>(1.0)) - vec2<f32>(0.5);
        let rad = length(q * vec2<f32>(1.8, 1.5));
        let core = exp(-rad * rad * 2.8);
        let warm_glass = mix(vec3<f32>(1.0, 0.54, 0.16), vec3<f32>(1.0, 0.88, 0.58), core);
        let dusk = env.x;
        let lantern_on = select(0.0, 1.0, select(rm_h(seed, 91.0) < 0.86, wl_h(group, 0, 920u) < 0.34, PL_ON));
        lo.day = vec4<f32>(mix(vec3<f32>(0.18, 0.16, 0.13), warm_glass * 0.45, dusk * lantern_on), 0.92);
        lo.night = warm_glass * (0.45 + 1.45 * core) * dusk * lantern_on * lk_practical_gain() * 1.4 * (1.0 - look.sources.x);
// sf:WINDOW_SUNLIGHT+
        if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
            rm_ws_day_rad = (lo.day.rgb / LK_PI) * rm_ws_sky_irr * 0.55;
        }
// sf:end
        return lo;
    }
    if (RM_BLIND_RUNS && office > 0.5) {
        // the tenant run: 3-7 room cells of 3.6 m along this facade plane's floor.
        let fl = stretch.y;
        let run = rm_run_cells(plane_hash, fl);
        let along = floor(stretch.x / run);
        rm_run_seed = rm_run_draw(plane_hash, fl, along);
    }
    rm_lit_seed = -1.0;
    if (RM_LIT_RUNS && office > 0.5) {
        // (`--room-lit-runs`) the same run, taken at the pane's centre: a pane is lit or dark whole.
        let mid = corner + tangent * (0.5 * size.x) + vec3<f32>(0.0, 0.5 * size.y, 0.0);
        let fl = select(floor(mid.y / 3.6), stretch.y, tw.found);
        let run = rm_run_cells(plane_hash, fl);
        let along = floor(select(floor(dot(mid, tangent) / 3.6), stretch.x, tw.found) / run);
        rm_lit_seed = rm_run_draw(plane_hash, fl, along);
    }
    // A forced shop glass carries its building's switch class in the kind
    // signs and the size parity (not packed here: one class per window from
    // its own bits), handed in negated.
    let switch_class = office_code + shop_code * 2.0 + (qw % 2.0) * 4.0 + (abs(nwq) % 2.0) * 8.0;
    let shop_key = select(plane_hash, -((switch_class + 0.5) / 16.0), kind == 2u);
    // (`--shop-light`, sky.rs SKY_SHOPS: the shop windows' lights placed and on)
    // a kit shop's glass shows its own light's room within the lights' reach, from dusk on.
    rm_shop_override = vec4<f32>(0.0);
    if (SF_SHOP_LIGHT && (skyu.flags.x & SKY_SHOPS) != 0u && kind == 2u && env.x > 0.0) {
        let reach = select(SHOP_REACH_NEAR, SHOP_REACH_FAR, (skyu.flags.x & SKY_SHOPS_FAR) != 0u);
        let fade = rm_ss(SHOP_ROOM_FADE * reach, reach, length(pos - skyu.eye.xyz));
        if (fade < 1.0) {
            let sl = rm_shop_light(pos, n);
            rm_shop_override = vec4<f32>(sl.rgb, select(-(1.0 + fade), 1.0 + fade, sl.w > 0.5));
        }
    }
    // (`--shop-light`, stage N2; the fronts table bound) the shop's front: the one vacancy
    // rule (the light's, W5's paper and dirt, the clutter's boards) and its trade's room.
    var trade = false;
    var front: SrFront;
    if (SF_SHOP_LIGHT && (skyu.flags.x & SKY_SHOPS) != 0u && kind == 2u && lx_shop_fronts[0].y != 0u) {
        front = sr_front(group, pos, n);
        wx_vacant = select(0.0, 1.0, front.found && front.vacant);
        if (rm_w5.x > 0.5) {
            rm_w5.z = wx_vacant;
        }
        let reach = select(SHOP_REACH_NEAR, SHOP_REACH_FAR, (skyu.flags.x & SKY_SHOPS_FAR) != 0u);
        // by night the shop light's decision holds for this room (N1's fade to the rooms' rule, per shop)
        let lit_rule = rm_shop_override.w != 0.0 && sr_r(front.key, 77u, 0) >= abs(rm_shop_override.w) - 1.0;
        trade = front.found && distance < reach && (env.x <= 0.0 || lit_rule);
    }
    var r: RmOut;
    if (SF_NIGHT_PHOTOMETRY && look.fog.z > 0.0 && office > 0.5) {
        // (`--night-photometry`) the office zone: a stretch of 9-24 m along the
        // facade on each storey (3.6 m storeys anchored in the world), its own rolls.
        let storey = stretch.y;
        let zone_m = mix(9.0, 24.0, rm_h(plane_hash + storey * 0.173, 61.0));
        let zone = floor((dot(pos, tangent) + select(0.0, 0.5 * size.x - local.x, tw.found) + rm_h(plane_hash, 62.0) * 30.0) / zone_m);
        let zs = fract(plane_hash * 7.13 + storey * 0.6180339 + zone * 0.4142136);
        rm_office_zone = vec4<f32>(rm_h(zs, 63.0), rm_h(zs, 64.0), rm_h(zs, 65.0), 1.0);
    }
    // (`--office-floors`) the open-plan storey behind the whole facade, with its own
    // mullions and spandrels (so `--facade-glass`'s frame below is not laid over it again)
    let office_floor = SF_OFFICE_FLOORS && (skyu.flags.x & SKY_OFFICE_FLOORS) != 0u && office * (1.0 - shop) > 0.5 && !trade;
// sf:HYBRID_ROOMS&ROOM_PEOPLE|HYBRID_ROOMS&WINDOW_HABITS+
    // (`--room-people`, `--window-habits`) what this window is at every distance; the near room asks the same
    let wi_light = select(0.0, sign(rm_shop_override.w), abs(rm_shop_override.w) < 1.5);
    wi = wi_painted(pane, pos, ng, kind, group, fa_ages[group].z, front, vec4<f32>(rm_shop_override.rgb, wi_light));
// sf:end
    // (`--window-rule`) by night a home's or an office's window takes the rule's answer
    wl_near = -1.0;
    var wl: WlWin;
    let wl_take = WL_ON && env.x > 0.0 && kind != 2u && shop < 0.5;
    var wl_env = env;
    var wl_work = work;
    if (wl_take) {
        let mid = corner + tangent * (0.5 * size.x) + vec3<f32>(0.0, 0.5 * size.y, 0.0);
        wl = wl_window(group, n, mid, clamp(local.y / max(size.y, 0.3), 0.0, 1.0), office > 0.5, env, work);
        wl_near = wl.on;
        // every lamp the room might have is on; the rule below says which show
        wl_env.y = 1.0;
        wl_work.x = 0.7;
    }
    if (office_floor) {
        let anchored = vec2<f32>(select(0.0, 1.0, RM_FRAMES && qw >= 127.0 && !tw.found), select(0.0, 1.0, RM_FRAMES && abs(nwq) >= 127.0 && !tw.found));
        r = rm_office_floor(pos, tangent, dir, local, size, anchored, plane_hash, distance, wl_env, wl_work);
    } else if (trade) {
// sf:HYBRID_ROOMS+
        if (rm_hybrid_active()) {
            r = rm_hybrid_shop_pane(front, pos, dir, distance, env, work);
        } else {
            r = rm_shop_pane(front, pos, n, dir, distance, work);
        }
// sf:end
// sf:HYBRID_ROOMS-
        r = rm_shop_pane(front, pos, n, dir, distance, work);
// sf:end
    } else {
        r = rm_room(local, size, dir, vec4<f32>(seed, shop, office, distance), vec2<f32>(shop_key, pane_bottom), wl_env, wl_work, true, true);
    }
    rm_shop_override = vec4<f32>(0.0);
    wl_near = -1.0;
    if (wl_take) {
        r.night = mix(wl_near_night(r.night, wl), wl_plain(wl, env.x), smoothstep(WL_ROOM_GONE.x, WL_ROOM_GONE.y, pix));
        if (rm_pane_h < 4.5) {
            r.night = r.night * WL_LOBBY;
        }
    }
    if (SI_ON && env.x > 0.0 && (kind == 2u || shop > 0.5)) {
        r.night = si_shade(r.night, group, n, pos, clamp(local.y / max(size.y, 0.3), 0.0, 1.0));
    }
    if (fg && fg_block > 0.0 && !office_floor) {
        // (`--facade-glass`) the mullions and the spandrels' opaque panels behind the glass
        r.night = r.night * (1.0 - fg_block);
        r.day = vec4<f32>(mix(r.day.xyz, FG_PANEL, fg_block), mix(r.day.w, 0.95, fg_block));
// sf:WINDOW_SUNLIGHT+
        if (SF_WINDOW_SUNLIGHT && rm_ws_active) {
            rm_ws_day_rad = mix(rm_ws_day_rad, (FG_PANEL / LK_PI) * rm_ws_sky_irr * 0.32, fg_block);
        }
// sf:end
    }
    rm_office_zone = vec4<f32>(0.0);
    if (rm_w5.x > 0.5) {
        // stage W5 (`--street-life`, weathering.wgsl): plants on a flat's sill, a vacant shop's taped paper
        wx_room_life(&r, local, max(size, vec2<f32>(0.05)), dir, seed, shop, office * (1.0 - shop), work.y, distance);
    }
// sf:WINDOW_GLASS&WINDOW_SUNLIGHT+
    if (rm_ws_active) {
        // (`--window-glass`) the light the old glass's film scatters toward the eye (`wg_film`)
        _ = rm_pane_normal(pane, pos, ng);
        rw_film_rad = wg_film_light(n);
        r.night = r.night + rw_film_rad;
    }
// sf:end
    return r;
}

// (`--tower-glass`) A tower's glass is one sheet behind its floor bands and piers, too large for a
// window's frame. tower_glass.rs measured the facade's grid from those parts: which pane and storey a
// point is in, and where. Not found: the sheet has no bands, or no row, and its cells are the world's.
struct TwPane {
    found: bool,
    // the mesh has the floor bands and the bars the grid is of
    bands: bool,
    bars: bool,
    // a pane's width and height, a storey's height (m)
    pane: vec2<f32>,
    storey: f32,
    // in the pane: along from its bar, up from the band under it (m); which pane, which storey
    at: vec2<f32>,
    cell: vec2<f32>,
};
var<private> tw: TwPane;

fn tw_find(glass: vec4<f32>, pos: vec3<f32>) {
    tw.found = false;
    if (!TW_GRID || (u32(round(glass.z * 255.0)) & 127u) != 127u || abs(round(glass.w * 127.0)) < 127.0) { return; }
    let code = u32(round(glass.x * 255.0)) | (u32(round(glass.y * 255.0)) << 8u);
    let i = code & 0x3fffu;
    if (i == 0u) { return; }
    let first = arrayLength(&fa_ages) - TW_ROWS + 2u * i;
    let p = fa_ages[first]; // the direction along the facade (x, z), its plane's distance, a bar's place
    let q = fa_ages[first + 1u]; // a pane's width, a storey's height, a band's top, the glass over it
    if (q.x <= 0.0 || abs(pos.x * p.y - pos.z * p.x - p.z) > 0.3) { return; }
    tw.found = true;
    tw.bands = (code & 0x4000u) != 0u;
    tw.bars = (code & 0x8000u) != 0u;
    tw.pane = q.xw;
    tw.storey = q.y;
    let at = vec2<f32>(dot(pos.xz, p.xy) - p.w, pos.y - q.z);
    tw.cell = floor(at / q.xy);
    tw.at = at - tw.cell * q.xy;
}

// The room behind the pane: as many whole panes as come nearest to 3 m, one storey. Its cell.
fn tw_room() -> vec2<f32> {
    let panes = max(round(3.0 / tw.pane.x), 1.0);
    return vec2<f32>(floor(tw.cell.x / panes), panes);
}

// (`--facade-glass`) a kit pane's own normal. A pane of glass is never quite
// in the wall's plane: glazed in putty or a gasket it sits a fraction of a
// degree off (FG_TILT about each axis), and a sealed unit bows in or out with
// the air in it, a few millimetres at its centre over a metre or so, so its
// slope grows from the centre to about FG_BOW at the edges. The reflections
// break pane by pane and curve within each pane, as a street of real windows
// does. A window wider or taller than a pane is cut into panes of about
// 1.25 x 1.7 m (its sashes or lights); a ribbon (the frame at the packing's
// limit) into panes anchored in the world.
fn rm_pane_normal(pane: vec4<f32>, pos: vec3<f32>, ng: vec3<f32>) -> vec3<f32> {
    let b = u32(round(pane.z * 255.0));
    let qw = f32(b & 127u);
    let nwq = round(pane.w * 127.0);
    var size = max(vec2<f32>(qw, abs(nwq)) / 8.0, vec2<f32>(0.05));
    var local = pane.xy * size;
    let n = normalize(ng + vec3<f32>(0.0, 0.0, 1e-5));
    let tangent = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
    if (qw >= 127.0) {
        let a = dot(pos, tangent);
        local.x = a - floor(a / 1.5) * 1.5;
        size.x = 1.5;
    }
    if (abs(nwq) >= 127.0) {
        local.y = pos.y - floor(pos.y / 1.8) * 1.8;
        size.y = 1.8;
    }
    var cells = max(vec2<f32>(1.0), floor(size / vec2<f32>(1.25, 1.7) + 0.5));
    tw_find(pane, pos);
    if (tw.found) {
        local = tw.at;
        size = tw.pane;
        cells = vec2<f32>(1.0);
    }
    let cs = size / cells;
    let ci = min(floor(local / cs), cells - 1.0);
    let q = clamp((local - (ci + 0.5) * cs) / (0.5 * cs), vec2<f32>(-1.0), vec2<f32>(1.0));
    let corner = pos - tangent * local.x - vec3<f32>(0.0, local.y, 0.0);
    let key = floor(corner * 2.0 + 0.5) + vec3<f32>(ci.x * 7.0, ci.y * 13.0, 0.0);
    let h1 = rm_pane_draw(key);
    let h2 = fract(h1 * 31.7 + 0.13);
    let h3 = fract(h1 * 57.3 + 0.71);
    let h4 = fract(h1 * 83.9 + 0.29);
    let h5 = fract(h1 * 113.1 + 0.53);
    // fade pane-to-pane tilt/bow smoothly as a pane shrinks under a pixel so grazing/far glass stays clean
    let fp = length(pos - frame.cam_pos.xyz) * look.rooms_work.y;
    let keep = 1.0 - rm_ss(0.25 * min(cs.x, cs.y), 0.9 * min(cs.x, cs.y), fp);
// sf:!WINDOW_GLASS&!PANE_GRID+
    let tilt = (vec2<f32>(h1, h2) - 0.5) * (2.0 * FG_TILT);
    let bow = (h3 - 0.5) * (2.0 * FG_BOW);
    let d = (tilt + q * bow) * keep;
    fg_pane_var = vec2<f32>(mix(FG_ROUGH, mix(0.032, 0.072, h4 * h4), keep), (h5 * 2.0 - 1.0) * keep);
// sf:end
// sf:WINDOW_GLASS|PANE_GRID+
    // (`--window-glass`, `--pane-grid`) the shared pane model (look_common.wgsl
    // `glass_pane_slope`: tilt, pillow, roller wave), the wave fading as it shrinks under a pixel.
    let ly = local.y - ci.y * cs.y;
    let wave_keep = 1.0 - rm_ss(0.25 * GLASS_WAVE_M, 0.8 * GLASS_WAVE_M, fp);
// sf:end
// sf:WINDOW_GLASS&!WHOLE_PANES|PANE_GRID&!WHOLE_PANES+
    let d = glass_pane_slope(vec4<f32>(h1, h2, h3, h4), q, ly, keep, wave_keep);
    fg_pane_var = vec2<f32>(mix(FG_ROUGH, mix(0.024, 0.058, h4 * h4), keep), (h5 * 2.0 - 1.0) * keep);
// sf:end
// sf:WHOLE_PANES+
    // (`--whole-panes`, whole_panes.wgsl) Only a tower's measured grid says where its joints are: every
    // other window is one smooth sheet, as the cells above break most of them where no bar stands.
    let dist = length(pos - frame.cam_pos.xyz);
    var whole: WpPane;
    if (tw.found) {
        whole.slope = glass_pane_slope(vec4<f32>(h1, h2, h3, h4), q, ly, keep, wave_keep * wp_wave(dist, true));
        whole.tint = h5;
        whole.haze = h4;
        whole.keep = keep;
    } else {
        whole = wp_pane(pane, pos, tangent, fp, dist);
    }
    let d = whole.slope;
    fg_pane_var = vec2<f32>(mix(FG_ROUGH, mix(0.024, 0.058, whole.haze * whole.haze), whole.keep), (whole.tint * 2.0 - 1.0) * whole.keep);
// sf:end
// sf:WINDOW_GLASS+
    // the film: the building's wear from the nearest kit wear we hold (none here: the pane's own roll
    // stands in, most glass in the city is not new)
    wg_dirt = wg_film(dot(pos, tangent), pos.y, q * 0.5 + 0.5, cs, h1, 0.35 + 0.5 * h5, fp) * RW_FILM;
// sf:end
    var slope = d;
    if (GW_ON) {
        // (`--wavy-glass`) drawn glass is not optically flat: each pane tilted a little on its own and
        // bent over its height and width, so a house opposite breaks from pane to pane (0.1 to 0.4
        // degrees over a pane; INFERRED within that from old sash windows).
        let tilt = (vec2<f32>(h1, h2) - 0.5) * (2.0 * GW_TILT);
        let bend = vec2<f32>(sin(q.y * 2.3 + h3 * 6.28), sin(q.x * 1.9 + h4 * 6.28)) * GW_BEND;
        slope = d + (tilt + bend + q * ((h5 - 0.3) * GW_BEND)) * keep;
    }
    return normalize(n + tangent * slope.x + vec3<f32>(0.0, slope.y, 0.0));
}

// (`--facade-glass`) architectural glazing on Blender-built buildings (kind 4):
// breaks up opaque sky-tinted glass (`glass-sky`, `glass-shell`) into dielectric
// double-pane architectural glazing with per-pane tilt/bow/roughness/tint
// variation, interior room depth, varied blinds/shades/curtains, and warm lit
// rooms at night; preserves transparent (`F_BLEND`) glass and mirror storefronts
// (`glass-reflective`) while giving them subtle pane-to-pane reflection breakup.
fn rm_authored_glass(s: ptr<function, Surface>, m: ptr<function, Material>, world: vec3<f32>, ng_out: vec3<f32>, v: vec3<f32>, object: u32, room: u32, fw: f32) -> vec3<f32> {
    let nh_len = length(ng_out.xz);
    let n_face = select(ng_out, -ng_out, dot(ng_out, v) < 0.0);
    if (nh_len < 0.5) {
        return n_face;
    }
    let nf = vec3<f32>(ng_out.x, 0.0, ng_out.z) / nh_len;
    let tf = vec3<f32>(-nf.z, 0.0, nf.x);
    let ob = objects[object];
    // building storey geometry from the authored weathering record when present
    var base_y = ob.min.y;
    var origin = vec2<f32>(0.0);
    var first_upper = 3.6;
    var storey_h = 3.0;
    if (ob.lod_group < arrayLength(&fa_weather_recs) / 13u) {
        let rec = ob.lod_group * 13u;
        let wflags = u32(fa_weather_recs[rec + 9u].y);
        if ((wflags & 32u) != 0u) {
            let v0 = fa_weather_recs[rec];
            base_y = v0.x;
            origin = vec2<f32>(v0.y, -v0.z);
            let b0 = fa_weather_recs[rec + 9u].z;
            let b1 = fa_weather_recs[rec + 9u].w;
            if (b0 > base_y + 1.5 && b0 < base_y + 8.0) {
                first_upper = b0 - base_y;
            }
            if (b1 > b0 + 2.0 && b1 < b0 + 5.5) {
                storey_h = b1 - b0;
            }
        }
    }
    var fl = 0.0;
    var ly = max(world.y - base_y, 0.0);
    var sh = first_upper;
    if (world.y >= base_y + first_upper) {
        let dy = world.y - (base_y + first_upper);
        fl = 1.0 + floor(dy / storey_h);
        ly = dy - (fl - 1.0) * storey_h;
        sh = storey_h;
    }
    // pane identification: facet angle separates curved bay facets cleanly at their
    // mullions, storey and transom split vertical panes, and wide smooth-edged cells
    // separate flat windows without putting a hard seam across a single bay facet.
    let along = dot(world.xz - origin, tf.xz);
    let ang_bin = floor(atan2(nf.z, nf.x) * 6.0 + 0.5);
    let sub_v = step(sh * 0.52, ly);
    let u_cell = floor(along / 2.6);
    let pkey = vec3<f32>(u_cell + ang_bin * 19.0 + f32(ob.lod_group % 251u) * 0.37, fl * 3.0 + sub_v, ang_bin * 0.73 + 1.3);
    let h1 = rm_pane_draw(pkey);
    let h2 = fract(h1 * 31.7 + 0.13);
    let h3 = fract(h1 * 57.3 + 0.71);
    let h4 = fract(h1 * 83.9 + 0.29);
    let h5 = fract(h1 * 113.1 + 0.53);
    // smooth bow across each pane (no sharp discontinuity if a flat lite spans u_cell)
    let keep = 1.0 - rm_ss(0.2, 0.85, fw);
    let qx = sin(along * 2.7 + h1 * 6.28318);
    let qy = clamp((ly / max(sh, 1.0) - 0.5) * 2.0, -1.0, 1.0);
    let blended = ((*m).flags & F_BLEND) != 0u;
    let mirror = (*m).params.y >= 0.35;
    let tilt_k = select(select(1.65, 0.85, mirror), 0.65, blended);
    let tilt = (vec2<f32>(h1, h2) - 0.5) * (2.0 * FG_TILT * tilt_k);
    let bow = (h3 - 0.5) * (2.0 * FG_BOW * tilt_k);
// sf:!PANE_GRID+
    let d_n = (tilt + vec2<f32>(qx, qy) * bow) * keep;
// sf:end
// sf:PANE_GRID+
    // (`--pane-grid`) the building's own lites (`rm_authored_pane`) and the shared pane model
    let d_n = rm_authored_pane_slope(world, tf, ob.lod_group, fw);
// sf:end
    var n_pane = normalize(nf + tf * d_n.x + vec3<f32>(0.0, d_n.y, 0.0));
    if (dot(n_pane, v) < 0.0) {
        n_pane = -n_pane;
    }
    (*s).n = n_pane;
    if (blended) {
        // transparent glazing with real 3D interiors behind it: keep transmission, break up reflection
        (*s).rough = clamp((*s).rough + mix(0.0, 0.024, h4 * h4) * keep, 0.03, 1.0);
// sf:WINDOW_SUNLIGHT+
        if (SF_GLASS_RT) {
            if ((*s).rough < 0.35) {
                (*s).rough = clamp(min((*s).rough, 0.052), 0.018, 0.052);
            }
            (*m).emissive.w = 0.0;
            lk_win_f0 = select(0.095, 0.18, mirror);
        }
// sf:end
        return n_pane;
    }
    // room cell: stepping 1.4 m inward along -nf maps all facets of a curved bay to one apartment
    let inward = world.xz - origin - nf.xz * 1.4;
    let rcell = floor(inward / 3.8 + 0.5);
    let rseed = rm_pane_draw(vec3<f32>(rcell.x, fl, rcell.y) + f32(ob.lod_group % 127u) * 0.17);
    let view_w = normalize(world - frame.cam_pos.xyz);
    let dir = vec3<f32>(dot(view_w, tf), view_w.y, max(-dot(view_w, nf), 0.04));
    let cam_d = length(world - frame.cam_pos.xyz);
    let fp_glass = cam_d * look.rooms_work.y / dir.z;
    // compact parallax room box behind the pane
    let W = 3.2;
    let H = max(sh - 0.55, 1.3);
    let ux = fract(along / W);
    let uy = clamp((ly - 0.28) / H, 0.0, 1.0);
    let loc = vec2<f32>(ux * W, uy * H);
    let depth = mix(3.0, 5.6, rm_h(rseed, 6.0));
    let floor_y = -0.55;
    let ceil_y = H + 0.3;
    let to_side = select(loc.x + 0.9, W + 0.9 - loc.x, dir.x >= 0.0) / max(abs(dir.x), 1e-3);
    let to_hc = select(max(loc.y - floor_y, 0.01), max(ceil_y - loc.y, 0.01), dir.y >= 0.0) / max(abs(dir.y), 1e-3);
    let to_back = depth / dir.z;
    let t = min(min(to_side, to_hc), to_back);
    let back = step(to_back, min(to_side, to_hc));
    let side = step(to_side, to_hc) * (1.0 - back);
    let horiz = (1.0 - back) * (1.0 - side);
    let ceiling = horiz * step(0.0, dir.y);
    let floor_face = horiz - ceiling;
    let px = loc.x + dir.x * t;
    let py = loc.y + dir.y * t;
    let pz = min(dir.z * t, depth);
    // interior surface palette (warm plaster, taupe, cool grey, wood floor, white ceiling)
    let p_roll = rm_h(rseed, 8.0);
    let wall_c = mix(
        mix(vec3<f32>(0.76, 0.72, 0.64), vec3<f32>(0.64, 0.58, 0.50), step(0.35, p_roll)),
        mix(vec3<f32>(0.54, 0.58, 0.56), vec3<f32>(0.46, 0.50, 0.56), step(0.80, p_roll)),
        step(0.60, p_roll),
    );
    let ceil_c = vec3<f32>(0.84, 0.83, 0.80);
    let floor_c = mix(vec3<f32>(0.34, 0.23, 0.14), vec3<f32>(0.24, 0.25, 0.27), step(0.55, rm_h(rseed, 9.0)));
    var alb = wall_c * (back + side * 0.72) + ceil_c * ceiling + floor_c * floor_face;
    // subtle interior back-wall band (furniture/frame/divider shadow) for depth cues
    let h_floor = py - floor_y;
    let furn = back * (1.0 - rm_ss(0.75, 1.05, h_floor)) * step(0.3, rm_h(rseed, 10.0));
    alb = mix(alb, alb * 0.42, furn);
    let day_fall = mix(1.0, 0.20, sqrt(clamp(pz / depth, 0.0, 1.0)));
    let day_face = back * 0.74 + side * 0.52 + ceiling * 0.36 + floor_face * 0.92;
    var day_room = alb * day_face * day_fall * RM_DAY_DEPTH;
    // night lamp inside the apartment
    let lamp_pos = vec3<f32>(W * (0.3 + 0.4 * rm_h(rseed, 7.0)), ceil_y - 0.25, depth * 0.42);
    let to_lamp = lamp_pos - vec3<f32>(px, py, pz);
    let illum = 1.0 / (1.0 + dot(to_lamp, to_lamp) * 0.24) * 0.9 + 0.1;
    let disc = rm_ss(0.34, 0.12, length(vec2<f32>(px - lamp_pos.x, pz - lamp_pos.z))) * ceiling;
    let kelvin = select(mix(2400.0, 3400.0, rm_h(rseed, 47.0)), mix(3800.0, 4600.0, rm_h(rseed, 47.0)), rm_h(rseed, 46.0) < 0.14);
    let light_rad = fg_lamp(kelvin) * mix(0.45, 1.15, rm_h(rseed, 3.0)) * 0.30;
    var rad = (alb * illum + vec3<f32>(disc * 1.2)) * light_rad;
    // window treatments: venetian blinds, roller shades, drapes, or sheer (varied per apartment + slight pane drop offset)
    let style = rm_h(rseed, 30.0);
    let pane_drop = (h5 - 0.5) * 0.12;
    if (style < 0.30) {
        let drop = clamp(mix(0.20, 0.92, rm_h(rseed, 34.0)) + pane_drop, 0.08, 1.0);
        let cov = rm_ss(1.0 - drop - 0.015, 1.0 - drop + 0.015, uy);
        let slat = fract(ly / 0.045);
        let gap = rm_slats(0.76, 0.86, 0.18, slat, fp_glass, 0.045);
        let bcol = mix(vec3<f32>(0.84, 0.81, 0.76), vec3<f32>(0.66, 0.65, 0.62), step(0.65, rm_h(rseed, 36.0)));
        day_room = mix(day_room, mix(bcol * 0.76, day_room * 0.65, gap), cov);
        rad = mix(rad, mix(bcol * 0.36 * light_rad, rad * 0.7, gap), cov);
    } else if (style < 0.56) {
        let drop = clamp(mix(0.16, 0.88, rm_h(rseed, 37.0)) + pane_drop, 0.08, 1.0);
        let cov = rm_ss(1.0 - drop - 0.015, 1.0 - drop + 0.015, uy);
        let scol = mix(vec3<f32>(0.88, 0.84, 0.76), vec3<f32>(0.48, 0.51, 0.55), step(0.78, rm_h(rseed, 38.0)));
        day_room = mix(day_room, scol * 0.76, cov);
        rad = mix(rad, scol * light_rad * 0.32 * max(illum, 0.6), cov);
    } else if (style < 0.74) {
        let cl = mix(0.12, 0.36, rm_h(rseed, 31.0));
        let cr = mix(0.12, 0.36, rm_h(rseed, 32.0));
        let in_c = max(1.0 - rm_ss(cl - 0.02, cl + 0.02, ux), rm_ss(1.0 - cr - 0.02, 1.0 - cr + 0.02, ux));
        let folds = rm_filtered(sin(along * 12.0 + rseed * 31.0) * 0.09, 0.0, fp_glass, 0.28) + 0.86;
        let ccol = mix(vec3<f32>(0.82, 0.78, 0.68), vec3<f32>(0.40, 0.46, 0.56), step(0.65, rm_h(rseed, 33.0)));
        day_room = mix(day_room, ccol * folds * 0.68, in_c);
        rad = mix(rad, ccol * folds * 0.42 * light_rad * max(illum, 0.5), in_c);
    } else if (style < 0.84) {
        day_room = day_room * 0.55 + vec3<f32>(0.22, 0.22, 0.20);
        rad = rad * 0.45 + light_rad * 0.16;
    }
    // soft peak cap matching rm_room
    let peak = max(max(max(rad.x, rad.y), rad.z), 1e-4);
    let over = peak / 0.24;
    rad = rad * pow(1.0 + over * over * over, -1.0 / 3.0);
    let lit_share = select(look.rooms_env.y, look.rooms_env.z, room == 2u);
    let lit = rm_ss(rm_h(rseed, 1.0) - 0.05, rm_h(rseed, 1.0) + 0.05, lit_share);
    let fresnel = glass_schlick(0.04, dir.z, 5.0);
    let far = rm_ss(140.0, 420.0, cam_d) * 0.55;
    let show = (1.0 - fresnel) * (1.0 - far) * 0.95;
    var through = 1.0;
    if (RM_PANE_TV) {
        let tv = f32(((*m).flags >> RM_PANE_TV_SHIFT) & 15u) / 15.0;
        through = select(1.0, min(tv * tv / (RM_PANE_TV_REFERENCE * RM_PANE_TV_REFERENCE), 1.0), tv > 0.0);
    }
    let hue = (*m).base.rgb / max(max((*m).base.r, max((*m).base.g, (*m).base.b)), 1e-3);
    let lot_shift = (h5 * 2.0 - 1.0) * keep;
    let tint = mix(vec3<f32>(1.0), hue, 0.22) * (vec3<f32>(1.0) + vec3<f32>(-0.045, 0.015, 0.045) * lot_shift);
    let day_level = mix(0.68, 1.16, rm_h(rseed, 3.0));
    let interior = min(day_room * day_level, vec3<f32>(1.0)) * RM_DAY_THROUGH * through * show * tint;
    if (mirror) {
        // reflective storefront / coated spandrel glass: preserve strong reflection while adding subtle depth & tint breakup
        (*s).albedo = mix((*s).albedo * (1.0 + 0.08 * lot_shift), interior, 0.32);
        (*s).rough = clamp(mix((*s).rough, mix(0.036, 0.068, h4 * h4), keep), 0.03, 1.0);
        (*m).emissive.w = max((*m).emissive.w, 1.0);
        rm_emit = rad * (1.0 - fresnel) * lit * look.rooms_env.x * lk_practical_gain() * tint * 0.45;
    } else {
        // opaque architectural glazing (`glass-sky`, `glass-shell`): dielectric two-face glass over the room
        (*s).albedo = interior;
        (*s).metal = 0.0;
        (*s).rough = mix(FG_ROUGH, mix(0.032, 0.078, h4 * h4), keep);
        (*s).alpha = 1.0;
        (*m).emissive.w = 1.0;
        rm_emit = rad * (1.0 - fresnel) * lit * look.rooms_env.x * lk_practical_gain() * tint;
    }
// sf:WINDOW_SUNLIGHT+
    if (SF_GLASS_RT) {
        let day_env = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 0.5) + look.ambient.xyz + lk_sh(n_face) * mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
        let day_rad = interior * (day_env / LK_PI) * select(0.62, 0.35, mirror);
        (*s).albedo = vec3<f32>(0.0);
        (*s).metal = 0.0;
        (*s).rough = clamp(mix(FG_ROUGH, mix(0.022, 0.052, h4 * h4), keep), 0.018, 0.055);
        (*s).alpha = 1.0;
        (*m).emissive.w = 0.0;
        lk_win_f0 = select(select(0.095, 0.155, room == 3u), 0.22, mirror);
        rm_emit = rm_emit + day_rad;
    }
// sf:end
    return n_pane;
}

// ---- (`--canyon-glass`, `cg_on()`; facade.rs `canyon_from_args`) the street canyon in kit glass ----
// A window reflects what stands across its street: the sky over the
// opposite roofline, the opposite facades below it (sunlit or in shade,
// their own windows in rows, lit rooms by night) and the street under them.
// The probe grid sees from the street floor, so a pane 20 m up read the
// probe's dark lower street where it faces the opposite upper floors and the
// sky. The canyon is the ambient volume's (the city's own prisms): its height
// the plane's reach (where the sky opens over the street), its width from
// the sky the street floor sees (a long canyon of aspect A = H / W shows its
// floor 1 / sqrt(1 + 4 A^2) of the sky), and the roofline's elevation e from
// the sky the window sees straight out (a wall facing a long wall across a
// street sees (1 - sin e) / 2 of the sky). The reflected ray is cast against
// that canyon and what it meets is shaded as the frame shades it: the sky
// (the dome, as bright as the probe grid sees the sky straight up and greyed
// by the cloud deck's cover; the probe itself where it sees open sky along
// the ray), the
// opposite wall (the sun by the shadow maps a step in front of it, the sky
// and street light by the ambient volume there, an albedo by building, its
// storeys of windows and its cornice), the street (the same at its floor).
// A pane at the street keeps half the probe, which sees the street's own
// cars, kerbs and shop fronts. INFERRED: the facades' and the street's mean
// albedos, the window share, storey and bay; the width's clamp is a guard on
// the estimate, not a street dimension.
const CG_STREET_ALBEDO: f32 = 0.13;
const CG_ROOF_ALBEDO: f32 = 0.22;
const CG_STOREY_M: f32 = 3.7;
const CG_BAY_M: vec2<f32> = vec2<f32>(2.6, 4.4);
const CG_LOT_M: f32 = 19.0;
const CG_AIR_M: f32 = 1.5;
const CG_WIDTH_GUARD_M: vec2<f32> = vec2<f32>(6.0, 160.0);
const CG_CORNICE_M: f32 = 0.9;
// the opposite glass: a dark room behind (its albedo-like share of the light on the wall) and the sky it reflects
const CG_GLASS_ROOM: f32 = 0.05;
const CG_GLASS_SKY: f32 = 0.09;
// the probe's zenith read as broad as a cloud deck's patches (a rough lobe), the brightness it
// may set the dome to (a guard), and how far the deck's cover greys the reflected sky
const CG_ZENITH_ROUGH: f32 = 0.6;
const CG_ZENITH_GAIN: vec2<f32> = vec2<f32>(0.5, 2.0);
const CG_CLOUD_GREY: f32 = 0.6;

// (rgb, cover): the opposite wall or street the pane's ray meets, and how much of the pixel it covers
var<private> cg_env: vec4<f32>;
// (rgb, weight): the sky along the ray, and the canyon's weight over the probe (0: the frame as before)
var<private> cg_sky: vec4<f32>;

// a facade's palette by building: weathered concrete, limestone, render, brick, dark granite and tinted glass
fn cg_facade(k: f32) -> vec3<f32> {
    if (k < 0.24) {
        return vec3<f32>(0.30, 0.29, 0.27);
    } else if (k < 0.44) {
        return vec3<f32>(0.40, 0.36, 0.29);
    } else if (k < 0.62) {
        return vec3<f32>(0.46, 0.41, 0.33);
    } else if (k < 0.80) {
        return vec3<f32>(0.27, 0.15, 0.10);
    }
    return vec3<f32>(0.11, 0.12, 0.13);
}

// the light on a surface with normal n at p (in front of it, in the air):
// the sun by the shadow maps and the clouds, the sky and the street by the
// ambient volume there; `env_w` its environment class.
// the sun on what a pane reflects: the cascades' tent (or the far map past them) as `lk_shadow` takes
// it, without the penumbra's search and filter (`--soft-shadows`) or the cascades' blend: a reflection
// blurred over the panes' waviness has no use for a penumbra, and the search was most of the canyon's cost.
fn cg_shadow(world: vec3<f32>, ng: vec3<f32>) -> f32 {
    if (!(SF_SOFT_SHADOWS && LK_SHADOW_SOFT)) {
        return lk_shadow(world, ng); // no penumbra compiled in: the lookup as before
    }
    let probe = frame.copy_step.z > 0.5;
    var vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    if (probe) {
        vd = distance(world, look.cam_pos.xyz);
    }
    let split = look.cascade_split;
    if (look.key_dir.w <= 0.0) {
        return 1.0;
    }
    let far = LK_SHADOW_FAR && lk_far_on();
    if (vd >= split.z || !LK_SHADOW_CASCADES) {
        if (!far) {
            return 1.0;
        }
        return mix(1.0, lk_far_shadow(world, ng), look.key_dir.w);
    }
    var c = 0;
    if (vd > split.x) {
        c = 1;
    }
    if (vd > split.y) {
        c = 2;
    }
    let vis = lk_cascade(c, world, ng, probe);
    if (vis < 0.0) {
        return 1.0;
    }
    let fade = lk_smooth(split.w, split.z, vd);
    if (far && fade > 0.0) {
        return mix(1.0, mix(vis, lk_far_shadow(world, ng), fade), look.key_dir.w);
    }
    return mix(1.0, mix(vis, 1.0, fade), look.key_dir.w);
}

fn cg_light(p: vec3<f32>, n: vec3<f32>, env_w: f32) -> vec3<f32> {
    let l = look.key_dir.xyz;
    var sun = vec3<f32>(0.0);
    let nl = dot(n, l);
    if (nl > 0.0) {
        let g_term = select(1.0, rm_ss(0.02, 0.24, nl), SF_AAA_DETAIL);
        sun = look.key.xyz * nl * g_term * cg_shadow(p, n) * sky_cloud_transmittance(p);
        if (SF_AAA_DETAIL) {
            // Soften extreme low-sun golden-hour chroma and peak intensity on procedural opposite
            // canyon walls so shaded curtain-wall glass never shows harsh neon mustard-yellow stripes.
            let low_s = (1.0 - rm_ss(0.08, 0.24, look.sun.y)) * rm_ss(0.0, 0.04, look.sun.y);
            if (low_s > 0.001) {
                let sl = lk_luma(sun);
                let s_cap = 0.48 / max(look.key.w, 0.05);
                if (sl > 1e-5) {
                    let s_out = s_cap * (sl / (sl + s_cap));
                    let soft_s = mix(sun, vec3<f32>(sl) * vec3<f32>(1.10, 0.98, 0.84), 0.42 * low_s) * (s_out / sl);
                    sun = mix(sun, soft_s, low_s);
                }
            }
        }
    }
    return sun + amb_irradiance(amb_sample(p, n), n, lk_sh(n) * env_w);
}

// the canyon a pane at `world` (outward normal `ng`) sees along `r`, seen from `cam_d` metres; sets `cg_env`, `cg_sky`.
fn cg_canyon(world: vec3<f32>, ng: vec3<f32>, r: vec3<f32>, cam_d: f32) {
    cg_env = vec4<f32>(0.0);
    cg_sky = vec4<f32>(0.0);
    let nh = vec3<f32>(ng.x, 0.0, ng.z);
    if (!amb_on() || dot(nh, nh) < 0.25) {
        return; // no volume, or not an upright pane: the frame as before
    }
    let nf = normalize(nh);
    let tf = vec3<f32>(-nf.z, 0.0, nf.x);
    let pl = amb_plane(world.xz + nf.xz * 2.0);
    let h = max(world.y - pl.z, 0.3);
    let reach = max(pl.w, 1.0);
    // the canyon's width from the sky its floor sees, and the opposite roofline from the sky the pane sees straight out
    let svf = clamp(pl.x + pl.y, 0.04, 1.0);
    let aspect = 0.5 * sqrt(max(1.0 / (svf * svf) - 1.0, 0.0));
    let width = clamp(reach / max(aspect, 1e-3), CG_WIDTH_GUARD_M.x, CG_WIDTH_GUARD_M.y);
    let sin_e = clamp(1.0 - 2.0 * amb_vis(amb_sample(world, nf), nf), 0.0, 0.995);
    let roof = h + width * sin_e / sqrt(1.0 - sin_e * sin_e);
    let paint_w = look.ambient.w * look.env_class.x;
    var sky = lk_sky_sample(r);
    if (pg_live()) {
        // the dome has no clouds: the sky the probe grid sees straight up (open even in a
        // narrow street) against the dome's there sets its brightness (its luminance only: the
        // dome's and the sky pass's colours differ, so a ratio by channel would tint it), and
        // the cloud deck's cover greys it
        let sel = pg_select(world);
        if (sel.cover > 0.0) {
            let up = vec3<f32>(0.0, 1.0, 0.0);
            let k = clamp(lk_luma(pg_sample(sel, up, pg_lod(CG_ZENITH_ROUGH))) / max(lk_luma(lk_sky_sample(up)), 1e-5), CG_ZENITH_GAIN.x, CG_ZENITH_GAIN.y);
            sky = mix(sky, sky * k, sel.cover);
        }
    }
    sky = mix(sky, vec3<f32>(lk_luma(sky)), clamp(skyu.cloud0.z, 0.0, 1.0) * CG_CLOUD_GREY);
    cg_sky = vec4<f32>(sky, mix(0.5, 1.0, rm_ss(2.5, 7.0, h)));
    let rn = dot(r, nf);
    let t_wall = select(1e6, width / rn, rn > 1e-3);
    let t_ground = select(1e6, h / -r.y, r.y < -1e-4);
    if (t_ground < t_wall && t_ground < 1e5) {
        // the street under the opposite wall
        let p = world + r * t_ground;
        let lg = cg_light(p + vec3<f32>(0.0, 0.2, 0.0), vec3<f32>(0.0, 1.0, 0.0), look.ambient.w * look.env_class.z);
        cg_env = vec4<f32>(CG_STREET_ALBEDO / LK_PI * lg, 1.0);
        return;
    }
    if (t_wall >= 1e5) {
        return; // along the street or up: the sky
    }
    let p = world + r * t_wall;
    let y = h + r.y * t_wall;
    // the reflection's footprint there: the pixel's cone through the mirror, the panes' waviness and the glass's own blur
    let f = look.rooms_work.y * (cam_d + t_wall) + t_wall * 2.0 * (FG_TILT + FG_BOW + FG_ROUGH * FG_ROUGH) + 0.02;
    // the building across, by its lot: its height about the roofline, its palette and its bays
    let plane_key = floor((dot(world, nf) + width) / 7.0);
    let along = dot(p, tf);
    let lot = floor(along / CG_LOT_M + rm_h(plane_key * 0.0731, 60.0));
    let seed = fract(lot * 0.6180339 + plane_key * 0.4142136);
    let top = max(roof * mix(0.72, 1.14, rm_h(seed, 61.0)), 1.0);
    let cover = 1.0 - rm_ss(top - f - 0.1, top + f + 0.1, y);
    let n_o = -nf;
    // the opposite wall's light, a step in front of it (in the street's air: a wall the shadow maps may place a little nearer or further)
    let p_air = world + r * max(t_wall - CG_AIR_M / max(rn, 0.05), 0.0);
    let e_wall = cg_light(p_air, n_o, paint_w);
    let k = rm_h(seed, 62.0);
    var albedo = cg_facade(k) * mix(0.8, 1.15, rm_h(seed, 63.0));
    if (SF_AAA_DETAIL) {
        // Keep procedural opposite-canyon wall palette natural limestone/granite/slate in reflections
        // rather than saturated yellow-ochre blocks under low golden-hour sun.
        let al = lk_luma(albedo);
        albedo = mix(albedo, vec3<f32>(al) * vec3<f32>(1.01, 1.00, 0.97), 0.50) * 0.78;
    }
    let glazed = step(0.8, k);
    // its storeys of windows (a curtain wall nearly all glass), the ground storey a shop front
    let bay = mix(CG_BAY_M.x, CG_BAY_M.y, rm_h(seed, 64.0));
    let u = fract(along / bay + rm_h(seed, 65.0));
    let storey = mix(CG_STOREY_M, CG_STOREY_M * 1.2, rm_h(seed, 66.0));
    let vy = fract(y / storey);
    let ground_floor = step(y, 4.5);
    let pane_u = mix(rm_ss(0.16, 0.2, u) * rm_ss(0.84, 0.8, u), rm_ss(0.02, 0.04, u) * rm_ss(0.98, 0.96, u), max(glazed, ground_floor));
    let pane_v = mix(rm_ss(0.26, 0.3, vy) * rm_ss(0.9, 0.86, vy), rm_ss(0.05, 0.08, vy) * rm_ss(0.97, 0.94, vy), glazed);
    let share = mix(0.38, 0.85, glazed);
    let win = rm_filtered(pane_u * mix(pane_v, step(0.6, y), ground_floor), share, f, min(bay, storey));
    let r_o = reflect(r, n_o);
    let glass = CG_GLASS_ROOM / LK_PI * e_wall + CG_GLASS_SKY * lk_sky_sample(r_o);
    // by night its rooms lit by the rooms' own occupancy, each its lamp
    let cell = vec2<f32>(floor(along / bay), floor(y / storey));
    let ch = rm_h(fract(seed + cell.x * 0.0137 + cell.y * 0.1173), 67.0);
    let lit = step(ch, look.rooms_env.y * 0.8) * look.rooms_env.x;
    let lamp = fg_lamp(mix(2400.0, 3800.0, rm_h(ch, 68.0))) * mix(0.04, 0.11, rm_h(ch, 69.0));
    let mean_night = vec3<f32>(1.0, 0.72, 0.45) * (0.075 * look.rooms_env.y * 0.8 * look.rooms_env.x);
    let night = rm_filtered3(lamp * lit, mean_night, f, min(bay, storey));
    // the cornice's shadow along each roofline, and grime darkening toward the street
    let under_cornice = 1.0 - 0.45 * rm_ss(top - CG_CORNICE_M - f, top - CG_CORNICE_M * 0.4, y) * (1.0 - rm_ss(top - 0.15, top, y));
    let wall = albedo / LK_PI * e_wall * under_cornice * mix(0.85, 1.0, rm_ss(0.0, 6.0, y));
    let opposite = mix(wall, glass + night, win);
    if (r.y < 0.0) {
        // a falling ray past the roofline meets the roofs beyond
        let roofs = CG_ROOF_ALBEDO / LK_PI * cg_light(p + vec3<f32>(0.0, top - y + 0.5, 0.0), vec3<f32>(0.0, 1.0, 0.0), paint_w);
        cg_env = vec4<f32>(mix(roofs, opposite, cover), 1.0);
    } else {
        cg_env = vec4<f32>(opposite, cover); // past the roofline, the sky
    }
}

// the canyon over the reflection `probe` the lighting read along the same ray
// (look_light.wgsl): the opposite wall or street where the ray meets one, the
// sky past them (the probe's own where it sees open sky, with its clouds),
// the probe kept by the canyon's weight (half at the street floor).
fn cg_apply(probe: vec3<f32>) -> vec3<f32> {
    let lp = lk_luma(probe);
    let ls = lk_luma(cg_sky.rgb);
    let sky_like = rm_ss(0.55, 0.85, min(lp, ls) / max(max(lp, ls), 1e-6));
    let open = mix(cg_sky.rgb, probe, sky_like);
    let canyon = mix(probe, mix(open, cg_env.rgb, cg_env.w), cg_sky.w);
    if (SF_WINDOW_DEPTH) {
        return mix(canyon, wd_refl.rgb, wd_refl.w); // (`--window-depth`) the reveal where the ray meets it before it leaves the opening
    }
    return canyon;
}

// ---- (`--window-depth`, facade.rs `window_depth_from_args`) the reveal round a kit pane ----
// A kit window's glass stands in its opening behind the faces round it, by
// `depth.x` behind its jambs' and `depth.y` behind its head's and sill's
// (kit.rs `glass_depths`: the normal's y byte; a split ribbon's opening is
// behind its piers and floor bands, a punched window behind the wall's face).
// The hole it stands in does three things a pane in the wall's plane does not:
//  * it shades the pane: a point of the glass sees the sun only if the ray to
//    the sun leaves past the jambs and the head, so a low sun throws the head's
//    and the far jamb's shadows across the glass and the blinds behind it,
//    hard-edged (the sun's disc over a reveal's few decimetres is millimetres)
//    and as long as the sun is low;
//  * it hides part of the sky from what stands behind the glass near the
//    reveal: through a slot of width w at depth d a point at x sees
//    (sin a + sin b) / 2 of the cosine-weighted sky across it (tan a = x / d,
//    tan b = (w - x) / d), the two axes taken one after the other;
//  * the glass reflects it: a reflected ray that meets a jamb, the head or the
//    sill before it clears the reveal (the one it reaches first) shows that
//    face, so the pane shows the head's soffit along its top seen from below,
//    a jamb down a side seen aslant, in the light that face gets there (its
//    own normal: the sun by the shadow maps, the sky and the street by the
//    ambient volume, rooms.wgsl `cg_light`).
// A window at the packing's limit (a ribbon, 127 steps) does not locate its
// jambs (or its head and sill): that axis is left open. INFERRED: the
// reveal's reflectance (an average of the kit's wall finishes), the
// opening's margin past the glass (half a frame).
const WD_REVEAL_ALBEDO: f32 = 0.3;
const WD_FRAME_M: f32 = 0.03;
// the sun's angular radius, rad
const WD_SUN_RAD: f32 = 0.00465;
// a step of the packed depth (kit.rs `WD_DEPTH_STEP_M`)
const WD_DEPTH_STEP_M: f32 = 0.03;

// (rgb, cover): the reveal's radiance seen in the pane and its share of the reflection there (`cg_apply`)
var<private> wd_refl: vec4<f32> = vec4<f32>(0.0);

// the cosine-weighted view factor across a slot of width `w` from `x` in it, `d` behind its face
fn wd_slot(x: f32, w: f32, d: f32) -> f32 {
    let dd = max(d, 1e-3);
    let a = clamp(x, 0.0, w) / dd;
    let b = clamp(w - x, 0.0, w) / dd;
    return 0.5 * (a * inverseSqrt(1.0 + a * a) + b * inverseSqrt(1.0 + b * b));
}

// 1 inside [lo, hi], 0 outside, over a soft edge of half-width `soft`
fn wd_inside(q: f32, lo: f32, hi: f32, soft: f32) -> f32 {
    return rm_ss(lo - soft, lo + soft, q) * (1.0 - rm_ss(hi - soft, hi + soft, q));
}

// (sun, room): the sun's share past the reveal at the pane's point, and the share of the sky the
// room behind it keeps; sets `wd_refl`. `pane` the frame bytes (rooms.rs), `ng` the wall's outward
// normal, `np` the pane's own (bowed) normal, `v` toward the eye, `depth` (across, up) in metres,
// `fw` the pixel's footprint.
fn wd_pane(pane: vec4<f32>, pos: vec3<f32>, ng: vec3<f32>, np: vec3<f32>, v: vec3<f32>, depth: vec2<f32>, fw: f32) -> vec2<f32> {
    wd_refl = vec4<f32>(0.0);
    let b = u32(round(pane.z * 255.0));
    let qw = f32(b & 127u);
    let qh = abs(round(pane.w * 127.0));
    // an axis is closed by its reveal where the frame locates it and the reveal has depth
    let open = vec2<f32>(select(0.0, 1.0, qw > 0.5 && qw < 126.5 && depth.x > 0.01), select(0.0, 1.0, qh > 0.5 && qh < 126.5 && depth.y > 0.01));
    if (open.x + open.y < 0.5) {
        return vec2<f32>(1.0);
    }
    let d = max(depth, vec2<f32>(1e-3));
    let size = vec2<f32>(qw, qh) / 8.0;
    let local = pane.xy * size;
    let n = normalize(vec3<f32>(ng.x, 0.0, ng.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let t = vec3<f32>(-n.z, 0.0, n.x);
    let lo = vec2<f32>(-WD_FRAME_M);
    let hi = size + WD_FRAME_M;
    // the sun past the jambs and the head
    var sun = 1.0;
    let l = look.key_dir.xyz;
    let ln = dot(l, n);
    if (ln > 1e-3) {
        let k = d / ln;
        let q = local + vec2<f32>(dot(l, t), l.y) * k;
        let soft = max(k * WD_SUN_RAD, vec2<f32>(0.5 * fw));
        sun = mix(1.0, wd_inside(q.x, lo.x, hi.x, soft.x), open.x) * mix(1.0, wd_inside(q.y, lo.y, hi.y, soft.y), open.y);
    }
    // the sky the room behind keeps
    let w = hi - lo;
    let room = mix(1.0, wd_slot(local.x - lo.x, w.x, d.x), open.x) * mix(1.0, wd_slot(local.y - lo.y, w.y, d.y), open.y);
    // the reveal in the glass
    let r = reflect(-v, np);
    let rn = dot(r, n);
    if (rn > 1e-3) {
        let k = d / rn; // the ray's length to each axis's front
        let rt = vec2<f32>(dot(r, t), r.y);
        let q = local + rt * k;
        // the reflection's blur over the reveal: the panes' waviness and the glass's own, and the pixel
        let soft = max(k * 2.0 * (FG_TILT + FG_BOW + FG_ROUGH * FG_ROUGH), vec2<f32>(0.5 * fw));
        let inside = mix(1.0, wd_inside(q.x, lo.x, hi.x, soft.x), open.x) * mix(1.0, wd_inside(q.y, lo.y, hi.y, soft.y), open.y);
        let cover = 1.0 - inside;
        if (cover > 1e-3) {
            // the face it meets first: the ray's length to where it leaves each axis's span (past its front: never)
            var ex = 1e6;
            if (open.x > 0.5 && abs(rt.x) > 1e-5) {
                ex = select(lo.x - local.x, hi.x - local.x, rt.x > 0.0) / rt.x;
                ex = select(1e6, ex, ex < k.x);
            }
            var ey = 1e6;
            if (open.y > 0.5 && abs(rt.y) > 1e-5) {
                ey = select(lo.y - local.y, hi.y - local.y, rt.y > 0.0) / rt.y;
                ey = select(1e6, ey, ey < k.y);
            }
            var nr = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, -1.0, 0.0), rt.y > 0.0); // the head's soffit, or the sill
            if (ex < ey) {
                nr = select(t, -t, rt.x > 0.0); // a jamb, facing across the opening
            }
            let at = clamp(min(min(ex, ey), max(k.x, k.y)), 0.0, 2.0);
            let e = cg_light(pos + r * at + nr * 0.05 + n * 0.05, nr, look.ambient.w * look.env_class.x);
            if (SF_AAA_DETAIL || SF_UNIFIED_REFLECT) {
                // Deeply recessed architectural jambs sit in tight self-shadow; cap reveal reflection
                // weight so oblique SF rowhouse & canyon windows stay glossy and sky-reflecting instead
                // of flattening to opaque matte beige/grey reveal rectangles (`09_residential_rowhouses`).
                let cavity_ao = 0.50 + 0.50 * clamp(at / max(max(d.x, d.y), 0.12), 0.0, 1.0);
                let reveal_alb = WD_REVEAL_ALBEDO * 0.24 * cavity_ao;
                wd_refl = vec4<f32>(reveal_alb / LK_PI * e, clamp(cover * 0.24, 0.0, 0.26));
            } else {
                wd_refl = vec4<f32>(WD_REVEAL_ALBEDO / LK_PI * e, clamp(cover, 0.0, 1.0));
            }
        }
    }
    return vec2<f32>(sun, room);
}

// ---- (`--window-rule`, far_wear.rs) one rule for a lit window at every distance ----
// Each building, storey and 3.6 m stretch of wall has one answer: whether it is
// lit at this hour, how brightly, in what lamp's light and how far its blind is
// down. The near and mid kit panes (`rm_kit_pane`), the modelled buildings'
// (`rm_blender_pane`), the far cells and districts (hlod_draw.wgsl) and the far
// box (far_box.wgsl) all ask it, keyed on the world, so a window does not change
// as the camera moves in. Offices go by the floor (full, a few runs, or dark),
// homes by the room, and many buildings light a stair or core column. The hour
// is the drives' (`env.y` homes, `work.x` offices). INFERRED shares, from night
// and dusk photographs of the city.
const WL_ON: bool = false;
// The one overall level of the rule's lit windows (LIGHT's to set).
const WL_LEVEL: f32 = 2.2;
// The share of windows lit soon after sunset on a working day, counted by eye on two photographs
// (Highsmith's dusk view of the Financial District, about 40 % with most storeys partly lit; the
// Twin Peaks telephoto of 1 December 2023 at 18:26, office towers about 55-70 %, apartment
// towers 30-40 %). INFERRED from them.
const WL_OFFICE_LIT: f32 = 1.0; // scales the offices' floor states (their mean is about 0.57 at 1)
const WL_HOME_LIT: f32 = 0.33;
// a ground floor's lobby light against an upper floor's (its own lamps are set bright).
const WL_LOBBY: f32 = 0.45;
// a kit pane's light passes its glass (draw.wgsl) where a far cell's does not: made up here.
const WL_PANE_LOSS: f32 = 1.3;
const WL_STOREY_M: f32 = 3.6;
const WL_BAY_M: f32 = 3.6;
const WL_BLIND_SHARE: f32 = 0.45;
const WL_BLIND_PASS: f32 = 0.32; // the light a drawn blind lets through
// how much a near room gives up its own lamp colour for the rule's.
const WL_NEAR_TINT: f32 = 0.7;
// the rule's answer for the near room being shaded: -1 none, else lit or not.
var<private> wl_near: f32 = -1.0;

struct WlWin {
    on: f32,
    // the lamp's colour times its level, and through the blind where it is down
    light: vec3<f32>,
}

fn wl_u(x: u32) -> u32 {
    let s = x * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn wl_h(a: u32, b: i32, c: u32) -> f32 {
    return f32(wl_u(a ^ wl_u(bitcast<u32>(b) ^ wl_u(c))) >> 8u) / 16777216.0;
}

fn wl_face(n: vec3<f32>) -> u32 {
    return u32(i32(floor(atan2(n.z, n.x) * 1.27323954 + 0.5)) & 7);
}

fn wl_along(pos: vec3<f32>, n: vec3<f32>) -> f32 {
    return dot(pos.xz, normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0)));
}

// a storey's share of rooms lit: an office floor is full, part or dark.
fn wl_floor_share(group: u32, fl: i32, office: bool, env: vec4<f32>, work: vec4<f32>) -> f32 {
    if (OW_ON) {
        // (the far mean's `* 0.88` for offices taken back)
        return ow_floor_share(group, fl, office, work.w / 3600.0) / select(1.0, 0.88, office);
    }
    let hb = wl_h(group, 0, 301u);
    // the drives fade both shares with the dusk: the hour's own part, against the early evening's
    let dusk = max(env.x, 0.2);
    if (HE_ON && !office) {
        // (`--home-evenings`) the mean of `wl_window_of`'s rooms: 55 % living rooms and
        // kitchens at 0.85, 45 % bedrooms at 0.2, of the homes with someone up
        return clamp(env.y / dusk / 0.74, 0.0, 1.0) * 0.56;
    }
    if (!office) {
        let hour = clamp(env.y / dusk / 0.55, 0.0, 1.4);
        return clamp(WL_HOME_LIT * hour * (0.55 + 0.9 * hb), 0.0, 0.7);
    }
    if (NO_ON) {
        // (`--night-occupancy`) lit by the hour. COUNTED by hand, windows lit of windows seen:
        // Fri 1 Dec 2023 18:26 from Twin Peaks (CRITIC/photos/10-pyramid-dusk-2) a dark office
        // tower 121 of 288, a beige midrise 28 of 132; Sun 7 Feb 2016 18:21 (night reference A3)
        // one office slab 5 floors of 12; Wed 18 Jan 2023 20:42 (reference D2) one tower 22 of 51.
        // So: 0.40 soon after sunset on a weekday, 0.26 at 20:00, 0.11 at midnight (midnight is
        // INFERRED: no count). `s` is the drives' office share (0.55, 0.32, 0.12 at those
        // hours). No holiday floor: December's lights are crowns and outlines, not whole floors.
        let s = work.x / dusk;
        let busy = 0.4 + 1.2 * hb;
        let pf = clamp(0.75 * s * busy, 0.0, 0.75);
        let pp = pf + clamp(0.6 * s * busy, 0.0, 0.3);
        let own = wl_h(group, fl, 312u) < 0.25;
        let h = wl_h(group, select((fl + i32(hb * 2.0)) >> 1u, fl + 4096, own), 302u);
        let storey = select(select(select(0.012, 0.11, h < pp + 0.15), 0.34, h < pp), 0.85, h < pf);
        return mix(storey, 0.85 * pf + 0.34 * (pp - pf) + 0.03, 0.15);
    }
    // a working day: most floors are lit soon after sunset and go out through the evening
    var hour = clamp(work.x / dusk / 0.25, 0.0, 1.0) * WL_OFFICE_LIT;
    if (CL_ON && CL_HOLIDAY) {
        // (`--city-lights`) on a December evening the towers are the brightest thing from Twin Peaks
        hour = max(hour, 0.75 * WL_OFFICE_LIT);
    }
    let full = clamp(0.48 * hour * (0.55 + 0.9 * hb), 0.03, 0.85);
    let part = clamp(full + 0.30 * min(hour, 1.0), 0.0, 0.93);
    // a tenant takes a floor or two: the state goes by pairs of floors, a quarter of them by the floor
    let own = wl_h(group, fl, 312u) < 0.25;
    let h = wl_h(group, select((fl + i32(hb * 2.0)) >> 1u, fl + 4096, own), 302u);
    let storey = select(select(0.04, 0.50, h < part), 1.0, h < full);
    if (CL_ON) {
        // (`--city-lights`) whole dark and whole lit floors drew a tower as bars: each floor
        // leans toward the building's usual share (the mean of the three states)
        return mix(storey, full + 0.5 * (part - full) + 0.04 * (1.0 - part), 0.3);
    }
    return storey;
}

fn wl_tint(h: f32, office: bool) -> vec3<f32> {
    if (office) {
        // 3000 to 4500 K, mostly neutral
        if (h < 0.34) { return vec3<f32>(1.0, 0.70, 0.43); }
        if (h < 0.80) { return vec3<f32>(1.0, 0.79, 0.57); }
        return vec3<f32>(1.0, 0.88, 0.75);
    }
    // 2300 to 4000 K, mostly warm; one in twenty a screen's blue
    if (h < 0.35) { return vec3<f32>(1.0, 0.54, 0.22); }
    if (h < 0.83) { return vec3<f32>(1.0, 0.66, 0.37); }
    if (h < 0.95) { return vec3<f32>(1.0, 0.82, 0.62); }
    return vec3<f32>(0.50, 0.66, 1.0);
}

// (`--night-colors`, natural_sky.rs) A lamp type for the building, another for one tenant floor in
// four and for one run in eight. Linear colours at one luminance, so no window is brighter for its
// colour. Offices: cool fluorescent 4000-4100 K with its green cast (above the blackbody locus),
// 4000 K, 3500 K, 2800 K, 5000-6500 K LED and a few old greenish-yellow tubes; homes 2200-3000 K,
// a few cool LED and a television's blue. The shares are INFERRED (work/RESEARCH/night-colors.md
// was not written when these were set); what a fluorescent tube looks like to a camera balanced
// for warm light is by eye.
fn nc_type(h: f32, office: bool) -> vec3<f32> {
    var c: vec3<f32>;
    if (office) {
        // 4100 K at Duv +0.0075 as a camera balanced at 4000 K sees it (computed: Planckian locus,
        // Bradford adaptation)
        if (h < 0.22) { c = vec3<f32>(0.87, 1.0, 0.83); }
        else if (h < 0.46) { c = vec3<f32>(1.0, 0.90, 0.76); }
        else if (h < 0.64) { c = vec3<f32>(1.0, 0.76, 0.52); }
        else if (h < 0.80) { c = vec3<f32>(1.0, 0.60, 0.28); }
        else if (h < 0.97) { c = vec3<f32>(0.74, 0.87, 1.0); }
        else { c = vec3<f32>(0.90, 1.0, 0.36); }
    } else {
        if (h < 0.30) { c = vec3<f32>(1.0, 0.45, 0.13); }
        else if (h < 0.68) { c = vec3<f32>(1.0, 0.60, 0.28); }
        else if (h < 0.84) { c = vec3<f32>(1.0, 0.78, 0.55); }
        else if (h < 0.93) { c = vec3<f32>(0.78, 0.89, 1.0); }
        else { c = vec3<f32>(0.36, 0.50, 1.0); }
    }
    return c / dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn nc_tint(group: u32, fl: i32, run: i32, office: bool) -> vec3<f32> {
    // homes choose by the flat (a run), offices by the building and the tenant's pair of floors
    var h = wl_h(group, 0, 401u);
    // a building of old fluorescents has them on a tenant's floors, not on all: a third at most,
    // unless one tenant holds it (one office building in six)
    if (office && h < 0.22 && wl_h(group, 0, 409u) > 0.16 && wl_h(group, fl >> 1u, 410u) > 0.3) {
        h = 0.22 + 0.58 * wl_h(group, 0, 411u);
    }
    if (!office) {
        h = wl_h(group, run, 402u);
    } else if (wl_h(group, fl >> 1u, 403u) < 0.25) {
        h = wl_h(group, fl >> 1u, 404u);
    }
    if (office && wl_h(group, run, 405u) < 0.12) {
        h = wl_h(group, run, 406u);
    }
    return nc_type(h, office);
}

// a building's own level: one in eight nearly dark, the rest a stop and a half apart.
fn nc_level(group: u32) -> f32 {
    if (OW_ON) {
        return 1.0; // one share for every building: no tower's own dimming the CPU cannot see
    }
    let h = wl_h(group, 0, 407u);
    let level = select(exp2(mix(-0.9, 0.6, wl_h(group, 0, 408u))), 0.3, h < 0.125);
    if (CL_ON) {
        // one tower in five nearly dark, the rest a little up (the mean kept)
        return level * select(1.17, 0.3, wl_h(group, 0, 630u) < 0.2);
    }
    return level;
}

// (`--city-lights`) a building's lamp: its main type (four windows in five) or its second.
// Whole towers read gold, teal, white or violet-grey (as the Twin Peaks photographs show).
fn cl_type(h: f32, office: bool) -> vec3<f32> {
    var c: vec3<f32>;
    if (!office) {
        c = select(vec3<f32>(1.0, 0.56, 0.24), vec3<f32>(1.0, 0.72, 0.44), h > 0.6);
    } else if (h < 0.40) { c = vec3<f32>(1.0, 0.70, 0.32); } // gold
    else if (h < 0.45) { c = vec3<f32>(0.66, 1.0, 0.92); } // teal, one building in twenty
    else if (h < 0.72) { c = vec3<f32>(1.0, 0.94, 0.84); } // white
    else if (h < 0.86) { c = vec3<f32>(0.70, 0.83, 1.0); } // cool
    else { c = vec3<f32>(0.86, 0.80, 1.0); } // violet-grey
    return c / dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn cl_lamp(group: u32, gf: u32, run: i32, office: bool) -> vec3<f32> {
    let second = wl_h(gf, run, 413u) > 0.8;
    return cl_type(wl_h(group, 0, select(401u, 412u, second)), office);
}

// an accent's colour: mostly blue, then cyan, the rest red, orange, purple, pink, green
fn cl_accent(v: f32) -> vec3<f32> {
    if (v < 0.60) { return vec3<f32>(0.03, 0.12, 1.0); }
    if (v < 0.75) { return vec3<f32>(0.02, 0.85, 0.9); }
    if (v < 0.82) { return vec3<f32>(1.0, 0.03, 0.02); }
    if (v < 0.87) { return vec3<f32>(1.0, 0.33, 0.02); }
    if (v < 0.92) { return vec3<f32>(0.35, 0.05, 1.0); }
    if (v < 0.96) { return vec3<f32>(1.0, 0.08, 0.4); }
    return vec3<f32>(0.04, 1.0, 0.2);
}

// (`--night-tenants`) a lamp's colour at `k` kelvin as a camera balanced to 4000 K takes it,
// at unit luminance (black-body ratios, through 2700, 3500, 4000 and 5000 K).
fn nt_kelvin(k: f32) -> vec3<f32> {
    var c = mix(vec3<f32>(1.34, 0.93, 0.50), vec3<f32>(1.11, 0.99, 0.80), clamp((k - 2700.0) / 800.0, 0.0, 1.0));
    c = mix(c, vec3<f32>(1.0, 1.0, 1.0), clamp((k - 3500.0) / 500.0, 0.0, 1.0));
    c = mix(c, vec3<f32>(0.87, 1.02, 1.24), clamp((k - 4000.0) / 1000.0, 0.0, 1.0));
    return c / dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// (`--night-tenants`) the colour and level of the tenant on floor `fl`: one to three floors a
// tenant, offices 2700 to 5000 K round the building's own, homes 2700 to 3200 K. Of office
// tenants one in seven has gone home (its corridor lamps left), one in seven is at full work or
// being cleaned (all INFERRED from how such floors read in night photographs).
fn nt_tenant(group: u32, fl: i32, office: bool) -> vec3<f32> {
    if (!office) {
        return nt_kelvin(2700.0 + 500.0 * wl_h(group, fl, 706u));
    }
    let size = 1 + i32(wl_h(group, 1, 701u) * 2.99);
    let tenant = (fl + i32(wl_h(group, 0, 702u) * 3.0)) / size;
    if (OW_ON) {
        // (`--one-window-rule`) warm (about 2800 K), neutral (4000 K) or cool (6000 K) lamps: a
        // tower has its own (45, 30, 25 %), and two tenants in five fit their own. One balance
        // round a 4000 K mean drew most far towers one grey white (INFERRED shares and colours).
        var roll = wl_h(group, 0, 703u);
        if (wl_h(group, tenant, 704u) < 0.4) {
            roll = wl_h(group, tenant, 708u);
        }
        var c = vec3<f32>(1.0, 0.62, 0.30);
        if (roll > 0.75) {
            c = vec3<f32>(0.62, 0.82, 1.0);
        } else if (roll > 0.45) {
            c = vec3<f32>(1.0, 0.93, 0.82);
        }
        return c / dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)) * (0.75 + 0.5 * wl_h(group, tenant, 707u));
    }
    let k = clamp(2900.0 + 1700.0 * wl_h(group, 0, 703u) + 1800.0 * (wl_h(group, tenant, 704u) - 0.5), 2700.0, 5000.0);
    let r = wl_h(group, tenant, 705u);
    var level = 0.7 + 0.6 * wl_h(group, tenant, 707u);
    if (r < 0.14) {
        level = 0.14;
    } else if (r > 0.86) {
        level = 1.45;
    }
    return nt_kelvin(k) * level;
}

// (`--night-tenants`) half the office windows keep a blind drawn part way, which passes about
// 0.4 of the light (both INFERRED); the gain keeps a wall's mean.
fn nt_blind(gf: u32, key: i32, up: f32) -> f32 {
    let drop = select(0.0, 0.2 + 0.6 * wl_h(gf, key, 709u), wl_h(gf, key, 708u) < 0.5);
    return select(1.0, 0.4, up > 1.0 - drop) * 1.18;
}

// a storey's mean light in the building's own colour, at the light it had.
fn nc_mean(mean: vec3<f32>, group: u32, fl: i32, office: bool) -> vec3<f32> {
    if (!(skyu.fog2.z > 0.0)) {
        return mean;
    }
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    if (NT_ON) {
        return nt_tenant(group, fl, office) * (dot(mean, lum) * nc_level(group));
    }
    if (CL_ON) {
        // the windows' own average: the same mean light and tint a near tower shows
        let tint = mix(cl_type(wl_h(group, 0, 401u), office), cl_type(wl_h(group, 0, 412u), office), 0.2);
        return tint * (dot(mean, lum) * nc_level(group));
    }
    return nc_tint(group, fl, fl * 613, office) * (dot(mean, lum) * nc_level(group));
}

// (`--city-lights`) a building's own front: bay pitch and storey (m), the pier's share of a
// bay, and whether it is one of the few glazed in ribbons. A model that has its facade's data
// passes it (landmarks_surface.wgsl `lm_rule_light`); the rest draw by building (INFERRED
// from the night photographs: fine separate points, each tower its own rhythm).
struct WlFace {
    bay: f32,
    storey: f32,
    pier: f32,
    ribbon: bool,
}

fn wl_front(group: u32) -> WlFace {
    if (!CL_ON) {
        return WlFace(WL_BAY_M, WL_STOREY_M, 0.0, false);
    }
    let ribbon = wl_h(group, 0, 620u) < 0.15;
    let pier = select(mix(0.28, 0.52, wl_h(group, 0, 623u)), 0.04, ribbon);
    return WlFace(mix(1.8, 3.2, wl_h(group, 0, 621u)), WL_STOREY_M, pier, ribbon);
}

// the window of the wall at `pos` facing `n`; `up` its height up the pane or storey (0..1).
fn wl_window(group: u32, n: vec3<f32>, pos: vec3<f32>, up: f32, office: bool, env: vec4<f32>, work: vec4<f32>) -> WlWin {
    return wl_window_of(group, n, pos, up, office, env, work, wl_front(group));
}

fn wl_window_of(group: u32, n: vec3<f32>, pos: vec3<f32>, up: f32, office: bool, env: vec4<f32>, work: vec4<f32>, front: WlFace) -> WlWin {
    let gf = group ^ (wl_face(n) << 24u);
    let fl = i32(floor(pos.y / front.storey));
    let bay = i32(floor(wl_along(pos, n) / front.bay));
    let key = fl * 977 + bay;
    var w: WlWin;
    let share = wl_floor_share(group, fl, office, env, work);
    // an office's tenant lights a run of bays together; a home, one room.
    let run = select(key, fl * 613 + (bay >> 2u), office);
    var on = step(wl_h(gf, run, 303u), share);
    if (office && on > 0.5 && share < 0.99) {
        on = step(wl_h(gf, key, 304u), 0.88);
    }
    var level = exp2(mix(-2.2, 0.35, wl_h(gf, key, 305u)));
    if (office) {
        level = exp2(mix(-1.3, 0.2, wl_h(gf, run, 306u))) * mix(0.8, 1.05, wl_h(gf, key, 307u));
    }
    if (CL_ON) {
        // most lit windows are dim (a blind, a desk lamp, a corridor), a few many times
        // brighter; the building's mean light kept (x 1.09: the city's mean as before)
        let was = select(share, share * 0.88, office);
        let mean_level = select(0.598, 0.66, office);
        // (`--night-occupancy`: the share of windows on is the share asked, not 1.4 of it)
        let lit = min(select(1.4, 1.0, NO_ON) * was, 0.95);
        let tenant = fl * 613 + (bay >> select(1u, 3u, front.ribbon));
        let run_on = step(wl_h(gf, tenant, 303u), lit);
        let z = wl_h(gf, key, 306u) - 0.5;
        if (front.ribbon) {
            on = run_on;
            level = exp2(0.7 * (wl_h(gf, tenant, 307u) - 0.5));
        } else {
            on = step(wl_h(gf, key, 304u), mix(lit, run_on, 0.45));
            let q = wl_h(gf, key, 305u);
            // shares 50 / 38 / 12 % at 0.22, 0.8 and 1.9 of the mean; E = their mean
            if (q < 0.5) { level = 0.22 * exp2(1.2 * z); }
            else if (q < 0.88) { level = 0.80 * exp2(z); }
            else { level = 1.90 * exp2(0.9 * z); }
            level = level / 0.656;
        }
        level = level * mean_level * 1.09 * was / max(lit, 1e-3);
    }
    var tint = wl_tint(wl_h(gf, run, 308u), office);
    // the stair or lift core: one column in nine, lit on every floor.
    if (wl_h(gf, 0, 309u) < 0.45 && ((bay + i32(wl_h(gf, 0, 310u) * 9.0)) % 9) == 0) {
        on = 1.0;
        // (`--office-panes`) a stair seen through glass is dim, or it reads as a column of lit windows
        level = select(0.3, 0.06, PN_ON);
        tint = select(vec3<f32>(1.0, 0.70, 0.43), vec3<f32>(0.90, 0.93, 1.0), office);
    }
    if (PN_ON) {
        level = min(level, 1.35);
    }
    if (skyu.fog2.z > 0.0) {
        if (NT_ON) {
            tint = nt_tenant(group, fl, office) * dot(tint, vec3<f32>(0.2126, 0.7152, 0.0722));
        } else if (CL_ON) {
            tint = cl_lamp(group, gf, run, office) * dot(tint, vec3<f32>(0.2126, 0.7152, 0.0722));
        } else {
            tint = nc_tint(group, fl, run, office) * dot(tint, vec3<f32>(0.2126, 0.7152, 0.0722));
        }
        level = level * nc_level(group);
        if (NT_ON && office) {
            level = level * nt_blind(gf, key, up);
        }
    }
    if (HE_ON && !office) {
        // (`--home-evenings`) a household's rooms. `env.y` is 0.74 of the homes with someone
        // awake (window_habits.rs, published hours). On the street front 55 % of rooms are
        // living rooms or kitchens, lit in 0.85 of those homes; bedrooms 0.2; a third curtained;
        // a television in 0.35 of living rooms (all shares INFERRED).
        let awake = clamp(env.y / max(env.x, 0.2) / 0.74, 0.0, 1.0);
        let room = fl * 977 + (bay >> 1u);
        let living = wl_h(gf, room, 801u) < 0.55;
        on = step(wl_h(gf, room, 802u), select(0.2, 0.85, living) * awake);
        level = 0.45 + 0.4 * wl_h(gf, key, 803u);
        tint = wl_tint(wl_h(gf, room, 804u), false);
        if (wl_h(gf, key, 805u) < 0.35) {
            level = level * 0.4; // drawn curtains
            tint = tint * vec3<f32>(1.08, 0.95, 0.78);
        }
        if (living && on > 0.0 && wl_h(gf, room, 806u) < 0.35) {
            // the set's picture changes the room's light every few seconds
            let t = skyu.wet.w + 40.0 * wl_h(gf, room, 807u);
            let cut = wl_h(gf, i32(floor(t / 2.3)), 808u);
            tint = vec3<f32>(0.45, 0.62, 1.0) * (0.7 + 0.6 * cut);
            level = 0.55;
        }
    }
    // (`--city-lights`) a few homes' rooms in a colour (a screen's blue, a purple or pink
    // strip; red and green rare), one window in sixty; an office keeps its building's lamps
    // but for a rare screen left on
    if (CL_ON && wl_h(gf, key, 640u) < select(0.0175, 0.003, office)) {
        let v = wl_h(gf, key, 641u);
        var room = vec3<f32>(0.03, 0.12, 1.0);
        if (!office) {
            if (v > 0.96) { room = select(vec3<f32>(1.0, 0.03, 0.02), vec3<f32>(0.04, 1.0, 0.2), v > 0.98); }
            else if (v > 0.88) { room = vec3<f32>(0.02, 0.85, 0.9); }
            else if (v > 0.80) { room = vec3<f32>(1.0, 0.08, 0.4); }
            else if (v > 0.52) { room = vec3<f32>(0.35, 0.05, 1.0); }
        }
        tint = room * 1.5;
        level = max(level, 0.9);
    }
    if (OW_ON) {
        // (`--one-window-rule`) lit or dark by the one rule; a lit window's level keeps the
        // storey mean `wl_storey_mean` draws far off
        on = select(0.0, 1.0, ow_lit(gf, fl, bay, office, work.w / 3600.0));
        level = select(0.459, 0.508, office) * exp2(mix(-1.2, 0.9, wl_h(gf, key, 913u))) / (0.983 * 0.9);
    }
    var blind = 1.0;
    if (wl_h(gf, key, 311u) < WL_BLIND_SHARE && up > 1.0 - mix(0.2, 0.85, wl_h(gf, key, 312u))) {
        blind = WL_BLIND_PASS;
    }
    w.on = on;
    w.light = tint * (level * blind * WL_LEVEL) * src_on();
    return w;
}

// the mean light of a storey's windows (rgb, over lit and dark), for a window under a pixel.
fn wl_storey_mean(share: f32, office: bool) -> vec3<f32> {
    let tint = select(vec3<f32>(0.97, 0.66, 0.39), vec3<f32>(1.0, 0.78, 0.57), office);
    let lit = select(share, share * 0.88, office);
    return tint * ((lit * select(0.56, 0.62, office) * 0.82 + select(select(0.025, 0.006, NO_ON), 0.0, TRUE_SOURCES)) * WL_LEVEL) * src_on();
}

// the rule's light off a far wall (rgb, a unit diffuser's share): window by window, then the
// storey's mean once a bay is under a pixel, then the building's once a storey is. `fx`, `fy`:
// the pixel's footprint along the wall and up it, metres.
fn wl_far_light(group: u32, n: vec3<f32>, pos: vec3<f32>, office: bool, fx: f32, fy: f32, env: vec4<f32>, work: vec4<f32>) -> vec3<f32> {
    return wl_far_light_of(group, n, pos, office, fx, fy, env, work, wl_front(group), 1.0);
}

// the share of its bay and storey that is window, as a factor whose mean is 1: the piers and
// spandrels between the points, gone to the mean once a bay (a storey) is under a pixel
fn wl_piers(n: vec3<f32>, pos: vec3<f32>, fx_px: f32, fy_px: f32, front: WlFace) -> f32 {
    // (`--night-steady`: a band under two pixels goes to its mean rather than sparkle)
    let fx = fx_px * select(1.0, 2.0, NS_ON);
    let fy = fy_px * select(1.0, 2.5, NS_ON);
    let wide = 1.0 - front.pier;
    // (where the bays are gone to their mean the spandrels are what is left to read)
    let high = mix(select(0.78, 0.62, front.ribbon), 0.55, smoothstep(0.5, 1.2, fx / front.bay));
    let px = mix(wv_pulse(wl_along(pos, n) / front.bay, wide, fx / front.bay), wide, smoothstep(0.7, 1.3, fx / front.bay));
    let py = mix(wv_pulse(pos.y / front.storey, high, fy / front.storey), high, smoothstep(0.7, 1.3, fy / front.storey));
    return (px / wide) * (py / high);
}

// `piers`: how much of the pier pattern to lay on (0 where the caller's own glass mask still
// resolves them)
// (`--city-lights`) a building's mean window light on storey `fl`, runs of bays more or less
// (a smooth walk along the wall, three bays a step: grain that a moving camera cannot catch
// on an edge)
fn wl_floor_light(group: u32, fl: i32, along: f32, office: bool, env: vec4<f32>, work: vec4<f32>, front: WlFace) -> vec3<f32> {
    let mean = nc_mean(wl_storey_mean(wl_floor_share(group, fl, office, env, work), office), group, fl, office);
    let x = along / (3.0 * front.bay);
    let i = i32(floor(x));
    let f = fract(x);
    let walk = mix(wl_h(group, fl * 977 + i, 670u), wl_h(group, fl * 977 + i + 1, 670u), f);
    return mean * (0.5 + walk);
}

// (`--city-lights`) the light the pixel takes in: its footprint, twice over so that a tenth
// of a pixel moves no edge by more than a twentieth, laid over the windows it covers
// (analytic, at most two bays by two storeys); windows under one and a half pixels go to
// their floor's mean, floors under one and a half pixels to the mean of four.
fn wl_far_steady(group: u32, n: vec3<f32>, pos: vec3<f32>, office: bool, fx: f32, fy: f32, env: vec4<f32>, work: vec4<f32>, front: WlFace) -> vec3<f32> {
    let along = wl_along(pos, n);
    // (`--one-window-rule`) every window keeps its own state until it is about a pixel: under the
    // storey's mean a tower's drawn panes all lit at one brightness, a full grid
    let wide = clamp(select(3.0, 1.2, OW_ON) * fx, 0.05, front.bay);
    let high = clamp(select(3.0, 1.2, OW_ON) * fy, 0.05, front.storey);
    // single windows while a bay is six pixels, all gone to their floor's light at three
    // (a window of 1.5 to 2 px)
    let gone_x = smoothstep(front.bay * select(1.0 / 6.0, 0.7, OW_ON), front.bay * select(1.0 / 3.0, 1.4, OW_ON), fx);
    let gone_y = smoothstep(front.storey * select(1.0 / 8.0, 0.7, OW_ON), front.storey * select(1.0 / 3.5, 1.4, OW_ON), fy);
    var light = vec3<f32>(0.0);
    if (gone_x < 1.0 && gone_y < 1.0) {
        let x = (along - 0.5 * wide) / front.bay;
        let y = (pos.y - 0.5 * high) / front.storey;
        let nx = clamp(((floor(x) + 1.0 - x) * front.bay) / wide, 0.0, 1.0);
        let ny = clamp(((floor(y) + 1.0 - y) * front.storey) / high, 0.0, 1.0);
        let tangent = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
        for (var k = 0; k < 4; k = k + 1) {
            let right = (k & 1) == 1;
            let up = k > 1;
            let share = select(nx, 1.0 - nx, right) * select(ny, 1.0 - ny, up);
            if (share <= 0.0) {
                continue;
            }
            // the middle of that bay and storey
            let bx = (floor(x) + select(0.5, 1.5, right)) * front.bay;
            let by = (floor(y) + select(0.5, 1.5, up)) * front.storey;
            let q = vec3<f32>(pos.x + tangent.x * (bx - along), by, pos.z + tangent.y * (bx - along));
            let w = wl_window_of(group, n, q, 0.5, office, env, work, front);
            light += w.light * (w.on * share);
        }
    }
    // the floor's mean, blended between storey centres; four storeys' once floors are gone
    let t = pos.y / front.storey - 0.5;
    let fl = i32(floor(t));
    let one = mix(wl_floor_light(group, fl, along, office, env, work, front),
        wl_floor_light(group, fl + 1, along, office, env, work, front), smoothstep(0.0, 1.0, fract(t)));
    light = mix(light, one, gone_x);
    if (gone_y > 0.0) {
        let u = pos.y / (4.0 * front.storey) - 0.5;
        let j = i32(floor(u));
        var four = array<vec3<f32>, 2>(vec3<f32>(0.0), vec3<f32>(0.0));
        for (var b = 0; b < 2; b = b + 1) {
            for (var k = 0; k < 4; k = k + 1) {
                four[b] += 0.25 * wl_floor_light(group, (j + b) * 4 + k, along, office, env, work, front);
            }
        }
        light = mix(light, mix(four[0], four[1], fract(u)), gone_y);
    }
    return light;
}

fn wl_far_light_of(group: u32, n: vec3<f32>, pos: vec3<f32>, office: bool, fx: f32, fy: f32, env: vec4<f32>, work: vec4<f32>, front: WlFace, piers: f32) -> vec3<f32> {
    if (CL_ON) {
        var steady = wl_far_steady(group, n, pos, office, fx, fy, env, work, front);
        // the piers and spandrels, over the same footprint, gone with the windows
        let wd = 1.0 - front.pier;
        let hi = select(0.78, 0.62, front.ribbon);
        let wx = clamp(3.0 * fx, 0.05, front.bay);
        let wy = clamp(3.0 * fy, 0.05, front.storey);
        let px = wv_pulse(wl_along(pos, n) / front.bay, wd, wx / front.bay) / wd;
        let py = wv_pulse(pos.y / front.storey, hi, wy / front.storey) / hi;
        let px_w = piers * (1.0 - smoothstep(front.bay / 6.0, front.bay / 3.0, fx));
        let py_w = piers * (1.0 - smoothstep(front.storey / 8.0, front.storey / 3.5, fy));
        steady = steady * mix(1.0, px, px_w) * mix(1.0, py, py_w);
        return steady;
    }
    let fl = i32(floor(pos.y / front.storey));
    let w = wl_window_of(group, n, pos, fract(pos.y / front.storey), office, env, work, front);
    var a1 = smoothstep(0.35, 0.9, fx / front.bay);
    var a2 = smoothstep(0.45, 1.0, fy / front.storey);
    var near = w.light * w.on;
    if (skyu.fog2.z > 0.0 && a1 + a2 > 0.0) {
        // (`--night-colors`) a tower 4 km off sparkles: a few windows lit and bright. Up to three
        // bays or storeys a pixel the pixel is the mean of the windows under it, not of a whole
        // storey or building (which drew flat tan slabs)
        let t = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0)) * (0.25 * min(fx, 4.0 * front.bay));
        let up = 0.25 * min(fy, 4.0 * front.storey);
        near = vec3<f32>(0.0);
        for (var k = 0; k < 4; k = k + 1) {
            let q = pos + vec3<f32>(t.x, 0.0, t.y) * select(-1.0, 1.0, (k & 1) == 1) + vec3<f32>(0.0, up * select(-1.0, 1.0, k > 1), 0.0);
            let s = wl_window_of(group, n, q, fract(q.y / front.storey), office, env, work, front);
            near += 0.25 * s.light * s.on;
        }
        // (`--city-lights`: finer bays, so the mean comes in sooner)
        // (the bright windows are few now: the mean comes in once a bay is near a pixel,
        // before they can twinkle)
        a1 = smoothstep(select(3.0, 0.9, CL_ON), select(4.0, 1.8, CL_ON), fx / front.bay);
        a2 = smoothstep(select(3.0, 0.9, CL_ON), select(4.0, 1.8, CL_ON), fy / front.storey);
    }
    var light = mix(near, nc_mean(wl_storey_mean(wl_floor_share(group, fl, office, env, work), office), group, fl, office), a1);
    if (a2 > 0.0) {
        var mean = vec3<f32>(0.0);
        for (var k = 0; k < 4; k = k + 1) {
            mean = mean + nc_mean(wl_storey_mean(wl_floor_share(group, fl + k - 2, office, env, work), office), group, fl + k - 2, office);
        }
        light = mix(light, mean * 0.25, a2);
    }
    if (CL_ON) {
        // the storeys keep their own levels after the windows are gone (mean 1)
        let gone = smoothstep(0.6, 1.4, fx / front.bay) * (1.0 - smoothstep(0.6, 1.2, fy / front.storey));
        var own_level = exp2(1.4 * (wl_h(group, fl, 650u) - 0.5));
        if (NS_ON) {
            // blended between storey centres, and gone before a storey is two pixels
            let t = pos.y / front.storey - 0.5;
            let lo = i32(floor(t));
            own_level = mix(exp2(1.4 * (wl_h(group, lo, 650u) - 0.5)), exp2(1.4 * (wl_h(group, lo + 1, 650u) - 0.5)), smoothstep(0.0, 1.0, fract(t)));
            own_level = mix(own_level, 1.04, smoothstep(0.25, 0.55, fy / front.storey));
        }
        light = light * mix(1.0, own_level / 1.04, gone);
    }
    if (CL_ON && piers > 0.0) {
        light = light * mix(1.0, wl_piers(n, pos, fx, fy, front), piers);
    }
    return light;
}

// past this pixel footprint on the pane (metres) its room cannot be seen: the window is the
// rule's own light, as the far layer draws it, so a kit pane a kilometre off (`--lens-detail`)
// is as bright and as often lit as the far cell it stands in for.
const WL_ROOM_GONE: vec2<f32> = vec2<f32>(0.35, 0.90);

// the rule's lit window as a plain diffuser: the far layer's unit (25 lux, hlod_draw.wgsl).
fn wl_plain(w: WlWin, dusk: f32) -> vec3<f32> {
    return w.light * (w.on * skyu.bloom_w2.z * 25.0 / LK_PI * dusk * WL_PANE_LOSS) * (1.0 - look.sources.x);
}

// a near room's night radiance under the rule: the rule's lamp colour over the room's own picture.
fn wl_near_night(night: vec3<f32>, w: WlWin) -> vec3<f32> {
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let mine = w.light / max(dot(w.light, lum), 1e-4);
    let painted = mix(night, mine * dot(night, lum), WL_NEAR_TINT);
    return painted * (w.on * dot(w.light, lum) * 1.6) * (1.0 - look.sources.x);
}

// ---- (`--wall-weather`, far_wear.rs) one wear rule for a wall at every distance ----
// A wall was one even material from the street. It is now marked by the same
// keys near and far (the building, the face, the place on the wall): the runs
// below its parapet and under its sills, panels a little apart in tone, and a
// cast of its own for each building. INFERRED from photographs of downtown walls.
const WW_ON: bool = false;
const CW_STREAK: f32 = 0.30;
const WW_PANEL: f32 = 0.16; // panel to panel, the whole spread

// the rain's marks on a wall: a factor on its albedo, streaks under the parapet and under the sills.
// `sills`: how much of the runs under the sills to draw (they stand on `storey`'s own grid)
fn cw_streaks(gf: u32, along: f32, y: f32, depth_top: f32, storey: f32, fx: f32, sills: f32) -> f32 {
    let col = i32(floor(along / 0.9));
    let h = wl_h(gf, col, 105u);
    let reach = mix(3.0, 26.0, wl_h(gf, col, 106u));
    let run = smoothstep(0.55, 0.95, h) * (1.0 - smoothstep(0.0, reach, depth_top));
    let sill = smoothstep(0.70, 0.98, wl_h(gf, i32(floor(along / 0.6)) + i32(floor(y / storey)) * 613, 107u)) * fract(y / storey) * sills;
    let broad = wl_h(gf, i32(floor(along / 5.5)), 108u) - 0.5;
    let keep = 1.0 - smoothstep(0.45, 1.8, fx);
    return 1.0 - CW_STREAK * (mix(0.16, max(run, 0.6 * sill), keep)) + 0.10 * broad;
}

// the marks: streaks and panel tones (the far layer lays its building tone on them itself).
fn ww_marks(group: u32, n: vec3<f32>, pos: vec3<f32>, top_y: f32, fx: f32) -> f32 {
    let gf = group ^ (wl_face(n) << 24u);
    let along = wl_along(pos, n);
    let key = i32(floor(along / 3.2)) * 977 + i32(floor(pos.y / 3.6));
    let panel = (wl_h(gf, key, 111u) - 0.5) * WW_PANEL * (1.0 - smoothstep(0.8, 2.4, fx)) * wv_grid(fx);
    return cw_streaks(gf, along, pos.y, max(top_y - pos.y, 0.0), 3.6, fx, wv_grid(fx)) * (1.0 + panel);
}

// a near wall's factor: the marks and the building's own tone and cast, as hlod_draw.wgsl
// tones the far wall (its `broad_g`, `bld_val` and `bld_hue`, the same keys).
fn ww_wall(group: u32, n: vec3<f32>, pos: vec3<f32>, top_y: f32, fx: f32) -> vec3<f32> {
    let gf = group ^ (wl_face(n) << 24u);
    let broad = 0.92 + 0.16 * wl_h(gf, i32(floor(wl_along(pos, n) / 18.0)) * 73 + i32(floor(pos.y / 38.0)), 52u);
    let value = 0.90 + 0.22 * wl_h(group, 3, 53u);
    let hue = mix(vec3<f32>(1.04, 1.00, 0.94), vec3<f32>(0.94, 0.99, 1.05), wl_h(group, 5, 54u));
    return mix(vec3<f32>(1.0), hue, 0.65) * (ww_marks(group, n, pos, top_y, fx) * broad * value);
}

// ---- (`--shop-interiors`, far_wear.rs) a shop is a room with pools of light and dark corners ----
// A lit shop drew as one flat bright panel. Its light now falls in pools under
// the fittings, dimmer toward the floor and the corners, each shop its own
// level and lamp colour, and no part of it past a display's luminance.
// Interiors run 300 to 750 lux (IES practice by trade), which on goods and
// walls is a mean near 50 cd/m2 and a peak near `SI_CAP_CD`.
const SI_ON: bool = false;
const SI_LEVEL: f32 = 0.4; // LIGHT's knob: the shop rooms' level
const SI_CAP_CD: f32 = 110.0;

fn si_shade(night: vec3<f32>, group: u32, n: vec3<f32>, pos: vec3<f32>, up: f32) -> vec3<f32> {
    let along = wl_along(pos, n);
    let shop = i32(floor(along / 6.0));
    let own = mix(0.55, 1.25, wl_h(group, shop, 401u));
    // pools under fittings about 2 m apart, a slow unevenness, and the floor's and ends' shade
    let pool = 0.72 + 0.28 * cos(along * 3.0 + wl_h(group, shop, 402u) * 6.28);
    let c = i32(floor(along / 0.7)) * 613 + i32(floor(pos.y / 0.6));
    let patch_k = 0.75 + 0.5 * wl_h(group, c, 403u);
    let height = mix(0.55, 1.05, smoothstep(0.0, 0.75, up)) * (1.0 - 0.25 * smoothstep(0.85, 1.0, up));
    let tint = mix(vec3<f32>(1.14, 0.93, 0.68), vec3<f32>(1.04, 0.98, 0.88), step(0.7, wl_h(group, shop, 404u)));
    let lit = night * tint * (SI_LEVEL * own * pool * patch_k * height);
    let cap = max(skyu.bloom_w2.z * SI_CAP_CD * lk_practical_gain(), 1e-6);
    let peak = max(max(lit.x, lit.y), lit.z);
    return lit / (1.0 + peak / cap);
}

// ---- (`--wavy-glass`, far_wear.rs) old glass's shape ----
const GW_ON: bool = false;
const GW_F0: f32 = 0.043; // one face of uncoated glass
const GW_TILT: f32 = 0.0035; // radians either way, pane to pane
const GW_BEND: f32 = 0.0028; // radians, over the pane

// ---- (`--wall-variance`, far_wear.rs) no wall is one fill ----
// Floors, runs of bays and panels each a little their own, slab joints, a plant floor every
// fourteen storeys of a tall block, a base of another tone, the south side bleached. Every term is
// box filtered against its own size (so the scales that are wider than a pixel stay at 1 km) and
// averages to the wall's colour. Keyed by world storeys of 3.6 m and bays of 3.2 m, so the near
// wall and the far one draw the same. Amplitudes INFERRED from photographs of downtown.
const WV_ON: bool = false;
const WV_S: f32 = 3.6;
const WV_B: f32 = 3.2;

fn wv_fade(fw: f32, size: f32) -> f32 {
    return 1.0 - smoothstep(0.45, 1.4, fw / size);
}

// the share of [x - w/2, x + w/2] in pulses of `duty` starting at each whole number
fn wv_pulse(x: f32, duty: f32, w: f32) -> f32 {
    let width = max(w, 1e-4);
    let a = x - 0.5 * width;
    let b = x + 0.5 * width;
    let ia = floor(a) * duty + min(fract(a), duty);
    let ib = floor(b) * duty + min(fract(b), duty);
    return clamp((ib - ia) / width, 0.0, 1.0);
}

// The floor and bay terms are keyed by their own 3.6 x 3.2 m grid, which is not the building's.
// Where its windows are drawn and can be counted, that grid showed as a second, fainter set of
// windows between and under the real ones. Its weight (and that of every other fixed-grid mark):
// none under 0.7 m a pixel, all of it from 1.6 m, where the real grid is no longer read.
// The double grid showed from the street (centimetres a pixel). From the air the floors and
// panels are all a tower's wall has, so they are on again from about 0.12-0.35 m a pixel.
fn wv_grid(fw: f32) -> f32 {
    return smoothstep(0.12, 0.35, fw);
}

// smooth value noise, no edge anywhere: stains and uneven weathering at any distance
fn wv_noise(seed: u32, p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let k = f * f * (3.0 - 2.0 * f);
    let a = mix(wl_h(seed, i.x * 977 + i.y, 660u), wl_h(seed, (i.x + 1) * 977 + i.y, 660u), k.x);
    let b = mix(wl_h(seed, i.x * 977 + i.y + 1, 660u), wl_h(seed, (i.x + 1) * 977 + i.y + 1, 660u), k.x);
    return mix(a, b, k.y) - 0.5;
}

fn wv_wall(group: u32, n: vec3<f32>, pos: vec3<f32>, base: f32, top: f32, curtain: f32, fx: f32, fy: f32) -> vec3<f32> {
    let gf = group ^ (wl_face(n) << 24u);
    let along = wl_along(pos, n);
    let fl = i32(floor(pos.y / WV_S));
    let storey = (wl_h(gf, fl, 501u) - 0.5) * 0.16 * wv_fade(fy, WV_S);
    let block = (wl_h(gf, i32(floor(pos.y / (3.0 * WV_S))), 502u) - 0.5) * 0.14 * wv_fade(fy, 3.0 * WV_S);
    let run = (wl_h(gf, i32(floor(along / (3.0 * WV_B))), 503u) - 0.5) * 0.12 * wv_fade(fx, 3.0 * WV_B);
    let panel = (wl_h(gf, i32(floor(along / WV_B)) * 977 + fl, 504u) - 0.5) * 0.16 * min(wv_fade(fx, WV_B), wv_fade(fy, WV_S));
    let grid = wv_grid(max(fx, fy));
    var tone = 1.0 + (storey + block + run + panel) * mix(1.0, 0.45, curtain) * grid;
    tone *= 1.0 - 0.22 * (wv_pulse(pos.y / WV_S, 0.07, fy / WV_S) - 0.07) * grid;
    // broad uneven weathering (11 x 17 m) and upright stains (1.7 m wide), neither on a grid
    tone *= 1.0 + 0.22 * wv_noise(gf, vec2<f32>(along / 11.0, pos.y / 17.0)) * wv_fade(max(fx, fy), 11.0)
        + 0.14 * wv_noise(gf ^ 7919u, vec2<f32>(along / 1.7, pos.y / 23.0)) * wv_fade(fx, 1.7);
    let tall = top - base;
    if (tall > 40.0) {
        let off = floor(wl_h(group, 1, 506u) * 14.0) / 14.0;
        let plant = wv_pulse(pos.y / (14.0 * WV_S) + off, 1.0 / 14.0, fy / (14.0 * WV_S));
        tone *= 1.0 - 0.40 * (plant - 1.0 / 14.0) * grid;
    }
    if (tall > 20.0) {
        let at_base = 1.0 - smoothstep(7.5 - fy, 7.5 + fy, pos.y - base);
        tone = mix(tone, tone * select(0.68, 1.16, wl_h(group, 2, 505u) > 0.55), at_base);
        tone *= 1.0 + 0.09 * (1.0 - smoothstep(3.0 - fy, 3.0 + fy, top - pos.y));
    }
    // the north of the world is -z: south faces bleach warm, north faces hold grime
    tone *= 1.0 + 0.07 * n.z;
    return tone * (vec3<f32>(1.0) + n.z * vec3<f32>(0.018, 0.0, -0.018));
}

// the rooms behind a floor's glass differ floor by floor and run by run (blinds, lights, tenants)
fn wv_glass(group: u32, n: vec3<f32>, pos: vec3<f32>, fx: f32, fy: f32) -> f32 {
    let gf = group ^ (wl_face(n) << 24u);
    let fl = i32(floor(pos.y / WV_S));
    let floor_k = (wl_h(gf, fl, 511u) - 0.5) * 0.9 * wv_fade(fy, WV_S);
    let run_k = (wl_h(gf, i32(floor(wl_along(pos, n) / (2.0 * WV_B))) * 977 + fl, 512u) - 0.5) * 0.8 * min(wv_fade(fx, 2.0 * WV_B), wv_fade(fy, WV_S));
    return 1.0 + (floor_k + run_k) * wv_grid(max(fx, fy));
}

// the shadow a 0.2 m reveal's head casts down a window whose sill is at phase 0 and head at `wh`
// of its storey: a factor on the room behind the glass
fn wv_lintel(n: vec3<f32>, sun: vec3<f32>, up: f32, storey: f32, wh: f32, fy: f32) -> f32 {
    let toward = dot(n, sun);
    var drop = 0.10;
    if (toward > 0.05 && sun.y > 0.0) {
        drop = clamp(0.2 * sun.y / toward, 0.10, 0.9);
    }
    let share = min(drop / storey, wh * 0.6);
    return 1.0 - 0.75 * wv_pulse(up - (wh - share), share, fy / storey);
}

// ---- (`--true-glass`, far_wear.rs) a far pane mirrors as glass does ----
// Uncoated glass reflects 4-8 % face on, coated office glass 15-25 %. The
// landmark and far shaders drew 16-36 %, so a dark window matched its wall and
// a front washed out to the wall's tone. With the switch: punched windows
// in stone and precast F0 `TG_PLAIN`, curtain walls `TG_COATED`; the opening of
// a landmark's punched grid is its glass and the shadowed reveal round it.
const TG_ON: bool = false;
const TG_PLAIN: f32 = 0.05;
const TG_COATED: f32 = 0.15;
const TG_REVEAL: vec2<f32> = vec2<f32>(1.15, 1.2);

// the share of a landmark grid's module and storey that reads dark
fn tg_opening(glaze: vec2<f32>) -> vec2<f32> {
    if (!TG_ON || glaze.x * glaze.y >= 0.5) {
        return glaze;
    }
    return min(glaze * TG_REVEAL, vec2<f32>(0.85));
}

// ---- (`--city-lights`, far_wear.rs) what is lit from outside, and by signs ----
// Tower tops and edges, floodlit landmarks, neon on the streets that have it and
// the red aviation lights (FAA AC 70/7460-1: steady L-810, flashing L-864 on the
// taller ones). Colour is the light's own spectrum; every pattern is box filtered
// to its mean share, so a light keeps its colour at one pixel. The table is
// assets/sf-night-lights.json; other tall towers draw shares read from the night
// photographs (INFERRED), no more colour than they show.
const CL_DAY: u32 = 0u; // days since 1970, set when the shader is composed
const CL_BALANCE: bool = false; // (`--night-balance`; far_wear.rs)
const NT_ON: bool = false; // (`--night-tenants`; far_wear.rs)
const NO_ON: bool = false; // (`--night-occupancy`; far_wear.rs)
const NS_ON: bool = false; // (`--night-steady`; far_wear.rs)
const GF_ON: bool = false; // (`--ground-floors`; far_wear.rs)
const PN_ON: bool = false; // (`--office-panes`; far_wear.rs)
// (`--true-sources`, `lights_out`; true_sources.rs) x 1, or 0 with every source out: on each
// real source of this file and the landmarks' (lit windows, lamps, floods, screens, crowns)
fn src_on() -> f32 {
    return 1.0 - look.sources.x;
}
const HE_ON: bool = false; // (`--home-evenings`; far_wear.rs)
const FJ_ON: bool = false; // (`--filtered-joints`; far_wear.rs)
const PL_ON: bool = false; // (`--porch-lamps`; far_wear.rs)
const OW_ON: bool = false; // (`--one-window-rule`; far_wear.rs)
// (`--one-window-rule`) the one table: the share of windows lit at each hour from 00:00.
// Offices: counted on dated photographs for the evening (18:00 0.44, 20:00 0.26, midnight
// 0.11), a working day's lamps after. Homes: 0.56 of those at home and awake (window_lit.rs
// checks it against building_hours.rs's published hours), never under 0.05.
const OW_OFFICE: array<f32, 24> = array<f32, 24>(0.11, 0.10, 0.09, 0.09, 0.09, 0.09, 0.15, 0.30, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.60, 0.44, 0.33, 0.26, 0.20, 0.15, 0.13);
const OW_HOME: array<f32, 24> = array<f32, 24>(0.1131, 0.0582, 0.0500, 0.0500, 0.0500, 0.0680, 0.1394, 0.2145, 0.1582, 0.1036, 0.1218, 0.1296, 0.1322, 0.1341, 0.1347, 0.1380, 0.1492, 0.2078, 0.3716, 0.4693, 0.4561, 0.4432, 0.3690, 0.2243);

fn ow_share(office: bool, hour: f32) -> f32 {
    let q = hour - 24.0 * floor(hour / 24.0);
    let i = i32(floor(q)) % 24;
    var t = OW_HOME;
    if (office) {
        t = OW_OFFICE;
    }
    return mix(t[i], t[(i + 1) % 24], fract(q));
}

// a storey's share: an office's storeys lean up or down about the hour's share.
fn ow_floor_share(gf: u32, fl: i32, office: bool, hour: f32) -> f32 {
    let s = ow_share(office, hour);
    if (!office) {
        return s;
    }
    // (the storey's lean is the building's, not the face's: the far mean has no face)
    let side = select(-1.0, 1.0, wl_h(gf & 0x00ffffffu, fl, 910u) < 0.5);
    return s + side * 0.6 * min(s, 1.0 - s);
}

// is the window lit: the one answer for every layer, mirrored by window_lit.rs.
// `gf`: the building's group with its facing's octant in the top bits.
fn ow_lit(gf: u32, fl: i32, bay: i32, office: bool, hour: f32) -> bool {
    if (office) {
        return wl_h(gf, fl * 977 + bay, 912u) < ow_floor_share(gf, fl, true, hour);
    }
    let room = fl * 977 + (bay >> 1u);
    let living = wl_h(gf, room, 911u) < 0.55;
    return wl_h(gf, room, 912u) < ow_share(false, hour) * select(0.39, 1.5, living);
}

const CL_HOLIDAY: bool = false; // the light calendar (far_wear.rs): late November to 11 January
// city-lights table: begin (tools/night_lights.py)
const CL_N: u32 = 39u;
const CL_AT = array<vec4<f32>, 39>(
    vec4<f32>(4.000, -140.000, 140.000, 8.000),
    vec4<f32>(4.000, -140.000, 140.000, 9.000),
    vec4<f32>(-2550.000, -2756.000, 75.000, 8.000),
    vec4<f32>(513.000, -1531.000, 48.000, 5.000),
    vec4<f32>(-326.000, -3088.000, 45.000, 250.000),
    vec4<f32>(2391.000, -888.000, 40.000, 60.000),
    vec4<f32>(1193.000, -2698.000, 35.000, 10.000),
    vec4<f32>(2806.000, 1114.000, 35.000, 0.000),
    vec4<f32>(1658.000, -876.000, 35.000, 0.000),
    vec4<f32>(805.000, -2605.000, 35.000, 0.000),
    vec4<f32>(-2552.000, -2756.000, 35.000, 0.000),
    vec4<f32>(854.000, -1636.000, 35.000, 0.000),
    vec4<f32>(793.000, -1500.000, 35.000, 0.000),
    vec4<f32>(910.000, -1077.000, 35.000, 0.000),
    vec4<f32>(1562.000, -1277.000, 35.000, 0.000),
    vec4<f32>(1991.000, -1589.000, 35.000, 0.000),
    vec4<f32>(-109.000, -66.000, 35.000, 0.000),
    vec4<f32>(1375.000, -1559.000, 35.000, 0.000),
    vec4<f32>(1887.000, -1644.000, 35.000, 0.000),
    vec4<f32>(2116.000, -1294.000, 35.000, 0.000),
    vec4<f32>(1980.000, -1302.000, 34.000, 80.000),
    vec4<f32>(1980.000, -1302.000, 34.000, 90.000),
    vec4<f32>(1980.000, -1302.000, 34.000, 60.000),
    vec4<f32>(2351.000, -1883.000, 33.000, 7.000),
    vec4<f32>(2324.000, -1906.000, 33.000, 7.000),
    vec4<f32>(2298.000, -1928.000, 33.000, 7.000),
    vec4<f32>(2272.000, -1950.000, 33.000, 7.000),
    vec4<f32>(2246.000, -1973.000, 33.000, 7.000),
    vec4<f32>(2220.000, -1995.000, 33.000, 7.000),
    vec4<f32>(2402.000, -1010.000, 28.000, 300.000),
    vec4<f32>(1706.000, -966.000, 24.000, 8.000),
    vec4<f32>(1462.000, -1898.000, 22.000, 80.000),
    vec4<f32>(1462.000, -1898.000, 22.000, 100.000),
    vec4<f32>(14.000, -141.000, 22.000, 14.000),
    vec4<f32>(14.000, -141.000, 20.000, 12.000),
    vec4<f32>(14.000, -141.000, 20.000, 12.000),
    vec4<f32>(1462.000, -1898.000, 12.000, 150.000),
    vec4<f32>(2268.000, -1929.000, 12.000, 14.000),
    vec4<f32>(2268.000, -1929.000, 9.000, 45.000));
const CL_Y = array<vec4<f32>, 39>(
    vec4<f32>(16.800, 44.800, 1.000, 1.000),
    vec4<f32>(16.800, 44.800, 1.000, 1.000),
    vec4<f32>(1.400, 51.400, 1.000, 3.000),
    vec4<f32>(91.000, 146.000, 1.000, 1.000),
    vec4<f32>(17.000, 17.100, 0.000, 1.000),
    vec4<f32>(196.000, 210.000, 0.000, 1.000),
    vec4<f32>(89.900, 155.900, 1.000, 6.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(0.000, 1.000, 0.000, 1.000),
    vec4<f32>(284.700, 329.700, 0.000, 5.000),
    vec4<f32>(306.700, 329.700, 0.000, 1.000),
    vec4<f32>(284.700, 306.700, 0.000, 1.000),
    vec4<f32>(1.500, 18.500, 1.000, 1.000),
    vec4<f32>(1.500, 18.500, 1.000, 1.000),
    vec4<f32>(1.500, 18.500, 1.000, 1.000),
    vec4<f32>(1.500, 18.500, 1.000, 1.000),
    vec4<f32>(1.500, 18.500, 1.000, 1.000),
    vec4<f32>(1.500, 18.500, 1.000, 1.000),
    vec4<f32>(133.000, 133.100, 0.000, 5.000),
    vec4<f32>(99.000, 137.000, 1.000, 1.000),
    vec4<f32>(199.000, 264.000, 2.000, 1.000),
    vec4<f32>(199.000, 254.000, 2.000, 1.000),
    vec4<f32>(48.800, 68.800, 1.000, 1.000),
    vec4<f32>(68.800, 102.800, 1.000, 1.000),
    vec4<f32>(68.800, 102.800, 1.000, 1.000),
    vec4<f32>(254.000, 266.000, 0.000, 1.000),
    vec4<f32>(17.500, 76.500, 1.000, 1.000),
    vec4<f32>(50.500, 58.500, 0.000, 1.000));
const CL_WHEN = array<u32, 39>(1u, 2u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 0u, 1u, 2u, 2u, 0u, 0u);
const CL_MODEL = array<u32, 39>(1u, 1u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 0u, 0u, 0u);
const CL_RIBS = array<u32, 39>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 32u, 16u, 16u, 0u, 0u, 0u);
const CL_RGB = array<vec3<f32>, 234>(
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.520, 0.090),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(1.000, 0.020, 0.010),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(1.000, 0.320, 0.020),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.030, 0.820, 0.740),
    vec3<f32>(1.000, 0.070, 0.380),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(1.000, 0.020, 0.010),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.030, 1.000, 0.220),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(0.020, 0.070, 1.000),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.020, 0.010),
    vec3<f32>(1.000, 0.020, 0.010),
    vec3<f32>(1.000, 0.020, 0.010),
    vec3<f32>(1.000, 0.020, 0.010),
    vec3<f32>(1.000, 0.020, 0.010),
    vec3<f32>(1.000, 0.020, 0.010),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(0.320, 0.040, 1.000),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(1.000, 0.720, 0.450),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000),
    vec3<f32>(0.820, 0.920, 1.000));
const CL_STREETS: u32 = 9u;
const CL_ST = array<vec4<f32>, 9>(
    vec4<f32>(851.000, -2155.000, 1718.000, -2293.000),
    vec4<f32>(1088.000, -2192.000, 1234.000, -1252.000),
    vec4<f32>(500.000, -2737.000, 1389.000, -1964.000),
    vec4<f32>(-43.000, 1201.000, 82.000, 2848.000),
    vec4<f32>(936.000, -1345.000, 1032.000, -720.000),
    vec4<f32>(18.000, -565.000, 886.000, -703.000),
    vec4<f32>(35.000, -462.000, 758.000, -577.000),
    vec4<f32>(676.000, -1092.000, 796.000, -465.000),
    vec4<f32>(403.000, -943.000, 1165.000, -1065.000));
const CL_ST_SHARE = array<f32, 9>(0.45, 0.45, 0.30, 0.30, 0.35, 0.30, 0.30, 0.25, 0.30);
// city-lights table: end

// how much of a band of `size` metres a pixel `fw` metres tall still lands in
fn cl_band(d: f32, lo: f32, hi: f32, fw: f32) -> f32 {
    let w = max(fw, 0.05);
    return clamp((min(d + 0.5 * w, hi) - max(d - 0.5 * w, lo)) / w, 0.0, 1.0);
}

fn cl_neon(roll: f32) -> vec3<f32> {
    if (roll < 0.40) { return vec3<f32>(1.0, 0.08, 0.0); } // neon's red-orange
    if (roll < 0.55) { return vec3<f32>(0.10, 0.20, 1.0); } // argon blue
    if (roll < 0.65) { return vec3<f32>(0.03, 0.82, 0.74); }
    if (roll < 0.75) { return vec3<f32>(0.03, 1.0, 0.22); }
    if (roll < 0.86) { return vec3<f32>(1.0, 0.07, 0.38); }
    if (roll < 0.93) { return vec3<f32>(0.82, 0.92, 1.0); }
    return vec3<f32>(1.0, 0.64, 0.16);
}

// The landmark models that light themselves (floodlight rigs, the LED sculpture)
// keep their own shading and picture; a listing only gives them its colour.

// a floodlight's contribution `lit` (the model's own, with its directions and
// relief) in the listed colour of the night. The row is the one within reach
// whose height band the point is in or nearest to, so no part of a building is
// left white between two bands. The light keeps the model's falloff: it is rolled
// off toward `CL_FLOOD_KNEE` cd/m2 instead of clipping, and washes toward white
// where it is bright, as a filtered floodlight does on pale stone.
const CL_FLOOD_KNEE: f32 = 4.0;

fn cl_recolor(lit: vec3<f32>, pos: vec3<f32>, n: vec3<f32>, fw: f32) -> vec3<f32> {
    let w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let unit = skyu.bloom_w2.z * look.rooms_env.x; // one cd/m2 in the frame's units
    if (!CL_ON || unit <= 0.0) {
        return lit;
    }
    // rows composite from the widest to the tightest, each fading over 3 m at its edge and
    // its band's ends, so two colours mix softly and no part is cut off
    var best = 1e9;
    var tone = vec3<f32>(0.0);
    var centre = vec4<f32>(0.0);
    var band = vec4<f32>(0.0);
    var ribs = 0.0;
    var mixed = 0.0;
    for (var i = 0u; i < CL_N; i = i + 1u) {
        var at = CL_AT;
        var ys = CL_Y;
        var when = CL_WHEN;
        var model = CL_MODEL;
        let a = at[i];
        let y = ys[i];
        let dist = distance(pos.xz, a.xy);
        if (model[i] == 0u || u32(y.z) != 1u || dist > a.z + 3.0
            || (when[i] != 0u && (when[i] == 2u) != CL_HOLIDAY)) {
            continue;
        }
        var rgb = CL_RGB;
        let c = rgb[i * 6u + (CL_DAY + i) % max(u32(y.w), 1u)];
        let off = max(max(y.x - pos.y, pos.y - y.y), 0.0) + a.z * 0.001;
        let weight = (1.0 - smoothstep(a.z - 3.0, a.z + 3.0, dist)) * (1.0 - smoothstep(0.0, 4.0, off - a.z * 0.001));
        if (off < best && mixed <= 0.0) {
            best = off;
            tone = c;
            centre = a;
            band = y;
        }
        if (weight > 0.0) {
            best = 0.0;
            tone = select(c, mix(tone, c, weight), mixed > 0.0);
            if (weight > 0.5 || mixed <= 0.0) {
                centre = a;
                band = y;
                var rib = CL_RIBS;
                ribs = f32(rib[i]);
            }
            mixed = max(mixed, weight);
        }
    }
    if (best >= 1e9) {
        return lit;
    }
    // the stone's own structure, which a few large triangles lose at a distance: brightest at
    // the foot of the band, the flanks and tops of columns and cornices off the floods,
    // undersides catching them, and a dome's ribs (a drum's colonnade)
    let out = pos.xz - centre.xy;
    let r = max(length(out), 1.0);
    let rise = clamp((pos.y - band.x) / max(band.y - band.x, 1.0), 0.0, 1.0);
    // brightest at the foot, fading up; dark under the cornice at the band's head
    var shape = mix(1.6, 0.35, sqrt(rise)) * mix(1.0, 0.35, smoothstep(0.86, 0.95, rise));
    shape *= 0.45 + 0.55 * clamp(dot(n.xz, out / r), 0.0, 1.0);
    shape *= 1.0 - 0.55 * max(n.y, 0.0) + 0.2 * max(-n.y, 0.0);
    if (ribs > 0.0) {
        let pitch = 6.2831853 * r / ribs;
        let turn = atan2(out.y, out.x) * ribs / 6.2831853;
        let bars = mix(wv_pulse(turn, 0.6, fw / pitch), 0.6, smoothstep(0.6, 1.2, fw / pitch)) / 0.6;
        shape *= mix(1.0, bars, 0.75);
    } else {
        // the column bays (4.6 m): light on the columns, shade between them
        let along = wl_along(pos, n) / 4.6;
        let bays = mix(wv_pulse(along, 0.45, fw / 4.6), 0.45, smoothstep(0.6, 1.2, fw / 4.6));
        // and no two stretches of a long front alike (lamps spaced and aged unevenly)
        let run = wl_along(pos, n) / 14.0;
        let patch_i = i32(floor(run));
        let uneven = mix(wl_h(7u, patch_i, 671u), wl_h(7u, patch_i + 1, 671u), fract(run));
        shape *= (0.45 + 1.22 * bays) * (0.45 + 1.1 * uneven);
    }
    let white = dot(lit, w) / unit * shape; // cd/m2 the model's white light would show
    let level = white / (1.0 + white / CL_FLOOD_KNEE);
    let wash = 0.10 + 0.35 * smoothstep(8.0, 40.0, white);
    let c = mix(tone, vec3<f32>(1.0), wash);
    // a filter passes less light than it is given: never brighter than the white's level
    return c * (level / max(dot(c, w), 0.45) * unit);
}

// the Salesforce crown's own picture (lm_led4's figures) in the night's colours,
// 40-150 cd/m2, less at dusk against the sky
fn cl_led(picture: vec3<f32>, y_rel: f32, crown_m: f32) -> vec3<f32> {
    if (!CL_ON) {
        return picture;
    }
    var pal = select(vec3<f32>(0.02, 0.10, 1.0), vec3<f32>(0.30, 0.17, 1.0), y_rel > 0.5 * crown_m);
    if (!CL_HOLIDAY) {
        var plain = array<vec3<f32>, 3>(vec3<f32>(0.82, 0.92, 1.0), vec3<f32>(0.02, 0.10, 1.0), vec3<f32>(1.0, 0.07, 0.38));
        pal = plain[CL_DAY % 3u];
    }
    let w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let level = clamp(dot(picture, w) * 16.0, 8.0, 150.0) * mix(0.35, 1.0, smoothstep(0.02, -0.14, look.sun.y));
    return pal * (level * 0.6 / max(dot(pal, w), 0.35)) * src_on();
}

// Luminance (cd/m2, as colour) a wall point shows from outside lights. `base`,
// `top`: the building's own, where the layer knows them (`own` true); `albedo`
// the wall's, which a floodlight falls on. Aviation lamps are lamps, not walls
// (eo-landmarks lights.rs `tower_beacons`).
fn cl_light(pos: vec3<f32>, n: vec3<f32>, group: u32, base: f32, top: f32, own: bool, albedo: vec3<f32>, fx_px: f32, fy_px: f32) -> vec3<f32> {
    // (`--night-steady`) lit lines and bands filtered over two pixels
    let fx = fx_px * select(1.0, 2.0, NS_ON);
    let fy = fy_px * select(1.0, 2.0, NS_ON);
    if (abs(n.y) > 0.9) {
        return vec3<f32>(0.0);
    }
    let along = wl_along(pos, n);
    var lit = vec3<f32>(0.0);
    var listed = false;
    for (var i = 0u; i < CL_N; i = i + 1u) {
        var at = CL_AT;
        var ys = CL_Y;
        let a = at[i];
        if (distance(pos.xz, a.xy) > a.z) {
            continue;
        }
        listed = true;
        var model = CL_MODEL;
        if (model[i] != 0u) {
            continue; // the model draws it (cl_recolor, cl_led)
        }
        var when = CL_WHEN;
        if (when[i] != 0u && (when[i] == 2u) != CL_HOLIDAY) {
            continue;
        }
        let y = ys[i];
        var rgb = CL_RGB;
        let c = rgb[i * 6u + (CL_DAY + i) % max(u32(y.w), 1u)];
        let kind = u32(y.z);
        let inside = cl_band(pos.y, y.x, y.y, fy);
        if (kind == 1u && TRUE_SOURCES) {
            continue; // (`--true-sources`) floods at the foot with no fitting drawn
        }
        if (kind == 1u) {
            // floodlights at the foot, aimed in: brightest low and on faces turned out,
            // so recesses and column flanks fall off
            let out = pos.xz - a.xy;
            let face = clamp(dot(n.xz, out / max(length(out), 1.0)), 0.0, 1.0);
            let fall = mix(1.3, 0.6, clamp((pos.y - y.x) / max(y.y - y.x, 1.0), 0.0, 1.0));
            // (`--night-balance`) a lit front some ten times the road (3 cd/m2); the Ferry's
            // tower and faces (10 cd/m2 and up) stay the brightest
            // (the Ferry front has its own projectors: its rows, at 7 cd/m2, go out)
            let level = select(a.w, select(min(a.w, 3.1), 0.0, a.w == 7.0), CL_BALANCE && a.w < 10.0);
            lit += c * clamp(albedo * 1.8, vec3<f32>(0.0), vec3<f32>(1.3)) * (level * inside * fall * (0.3 + 0.7 * face));
        } else if (kind == 2u) {
            // two 0.15 m lines every 7 m
            lit += c * (a.w * inside * wv_pulse(along / 7.0, 0.043, fx / 7.0));
        } else {
            // a crown behind fins, its lamps at the foot (mean kept about)
            let rise = clamp((pos.y - y.x) / max(y.y - y.x, 0.1), 0.0, 1.0);
            let fins = mix(wv_pulse(along / 1.2, 0.6, fx / 1.2), 0.6, smoothstep(0.6, 1.2, fx / 1.2)) / 0.6;
            lit += c * (a.w * inside * mix(1.6, 0.35, sqrt(rise)) * fins);
        }
    }
    if (!own || abs(n.y) > 0.55) {
        return lit * src_on();
    }
    let tall = top - base;
    let under = top - pos.y;
    if (!listed && tall > 40.0) {
        // one dressing a building at most: an outline line, a coloured crown band, vertical
        // lines, a floodlit crown, a lit plant floor, a lobby and podium wall or a coloured
        // panel (shares INFERRED: what brings the tower field to the photograph's colour)
        let r = wl_h(group, 2, 602u);
        let v = wl_h(group, 3, 603u);
        let k = wl_h(group, 4, 606u);
        let tone = cl_accent(v);
        if (r < 0.03) {
            // a roof line on a few blocks only, white, warm or blue
            var line = vec3<f32>(0.82, 0.92, 1.0);
            if (v > 0.7) { line = vec3<f32>(0.03, 0.12, 1.0); } else if (v > 0.4) { line = vec3<f32>(1.0, 0.72, 0.45); }
            lit += line * (110.0 * cl_band(under, 0.2, 0.8, fy));
        } else if (r < 0.12) {
            // a crown band behind fins, brightest at its foot where the lamps stand
            let tall_band = 4.5 + 3.0 * k;
            let fade = mix(0.3, 1.5, clamp((under - 0.5) / (tall_band - 0.5), 0.0, 1.0));
            let fins = mix(wv_pulse(along / 1.2, 0.55, fx / 1.2), 0.55, smoothstep(0.6, 1.2, fx / 1.2)) / 0.55;
            let c = cl_accent(v * 0.75); // blue or cyan
            lit += c * (24.0 * fade * fins * cl_band(under, 0.5, tall_band, fy));
        } else if (r < 0.185) {
            // vertical lines: one building in forty, thin, white, warm white or blue only
            var line = vec3<f32>(0.03, 0.12, 1.0);
            if (v > 0.7) { line = vec3<f32>(1.0, 0.72, 0.45); } else if (v > 0.4) { line = vec3<f32>(0.82, 0.92, 1.0); }
            let pitch = 6.0 + 9.0 * k;
            let reach = (0.25 + 0.55 * wl_h(group, 5, 607u)) * tall;
            lit += line * (85.0 * cl_band(under, 0.0, reach, fy) * wv_pulse(along / pitch, 0.1 / pitch, fx / pitch));
        } else if (r >= 0.19 && r < 0.23 && !TRUE_SOURCES) {
            let c = select(vec3<f32>(0.82, 0.92, 1.0), vec3<f32>(1.0, 0.72, 0.42), v < 0.5);
            let deep = 4.0 + 5.0 * k;
            let fade = mix(0.25, 1.6, clamp(under / deep, 0.0, 1.0));
            let bays = mix(wv_pulse(along / 3.0, 0.5, fx / 3.0), 0.5, smoothstep(0.6, 1.2, fx / 3.0)) * 1.2 + 0.4;
            lit += c * clamp(albedo * 1.8, vec3<f32>(0.0), vec3<f32>(1.3)) * ((5.0 + 6.0 * k) * fade * bays * cl_band(under, 0.0, deep, fy));
        } else if (r < 0.33) {
            // behind 0.35 m louvres and past the posts
            let louvre = mix(wv_pulse(pos.y / 0.35, 0.3, fy / 0.35), 0.3, smoothstep(0.2, 0.5, fy));
            let posts = mix(wv_pulse(along / 1.5, 0.85, fx / 1.5), 0.85, smoothstep(0.8, 1.5, fx));
            let foot = mix(0.35, 1.6, clamp((under - 7.0) / 3.6, 0.0, 1.0));
            lit += cl_accent(v * 0.75) * (45.0 * louvre * posts * foot * cl_band(under, 7.0, 10.6, fy));
        } else if (r < 0.41 && !TRUE_SOURCES) {
            let c = select(vec3<f32>(0.03, 0.12, 1.0), vec3<f32>(0.02, 0.85, 0.9), v < 0.35);
            lit += c * (22.0 * cl_band(pos.y - base, 0.0, 6.5, fy) * mix(wv_pulse(along / 4.0, 0.8, fx / 4.0), 0.8, smoothstep(2.0, 4.0, fx)));
        } else if (r < 0.43) {
            let at = fract(along / 40.0);
            lit += tone * (14.0 * step(at, 0.08) * cl_band(under, 3.0, 0.6 * tall, fy));
        }
    }
    // neon, only where a sign is under three pixels: the tubes' mean over the shop's
    // share (near, the game's own signs and their light are the neon)
    let far = smoothstep(0.6, 1.0, fx);
    let up = pos.y - base;
    if (far > 0.0 && up > 2.0 && up < 7.0) {
        var share = 0.0;
        for (var i = 0u; i < CL_STREETS; i = i + 1u) {
            var st = CL_ST;
            let s = st[i];
            let ab = s.zw - s.xy;
            let h = clamp(dot(pos.xz - s.xy, ab) / max(dot(ab, ab), 1.0), 0.0, 1.0);
            if (distance(pos.xz, s.xy + ab * h) < 24.0) {
                var sh = CL_ST_SHARE;
                share = max(share, sh[i]);
            }
        }
        if (share > 0.0) {
            let cell = i32(floor(along / 6.0));
            if (wl_h(group, cell, 604u) < share) {
                // a 1.6 x 0.8 m sign of 12 mm tubes: about 150 cd/m2 over its box
                let c = cl_neon(wl_h(group, cell, 605u));
                lit += c * (150.0 * far * cl_band(up, 3.1, 3.9, fy) * wv_pulse(along / 6.0, 0.27, fx / 6.0));
            }
        }
    }
    return lit * src_on();
}
