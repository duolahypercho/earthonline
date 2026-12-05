//! (`--natural-ground`, off by default) Unbuilt, unirrigated ground (the hills, coastal
//! scrub, wild grassland, trails) as a statistical canopy over its floor, driven by class
//! shares, the ground's slope and aspect, the season, the sun and the eye
//! (`terrain_cover.wgsl`; included from `farshore.rs` by path).
//!
//! The switch is `look::ShaderFeatures::natural_ground`: with it off, nothing here reaches a
//! shader (`terrain_cover.wgsl` is not appended, draw.wgsl's `// sf:NATURAL_GROUND+` hook is
//! compiled out), no texture or buffer is made and no vertex changes: the frame and its cost
//! are as before.
//!
//! **Inputs, per pixel.** The class shares come from data, never from a place: the aerial
//! macro map's texel (eo-hills `macro_map`, the cook's classified colour transfer) decoded
//! against the cook's own class palette (the map's header; `aerial_ground::class_palette`),
//! or the vertex tone where the map has none (ground2.rs's straw-scrub-grove line, the far
//! land's season tones), or the material patches' substrate colour and grass byte
//! (terrain_detail.rs `Materials`). The aerial is a mask: its acquisition date, sun and
//! sensor cast decide where grass, scrub, wood and soil are, and their colours come from
//! the class and the season (`look.tone2.w`, eo_look::season, the one curve another
//! city's climate plugs into). Mapped lawns and yards (their bright green tones), paving
//! and bare fill (near-neutral tones) and the second flora pass's coded ground are left
//! as they are.
//!
//! **Parameters per structural class** (annual grassland, coastal scrub, wood, bare soil),
//! each below with its source or marked INFERRED. The canopy model is Li and Strahler's
//! geometric-optical model (Li, X. and Strahler, A. H., 1992, "Geometric-optical
//! bidirectional reflectance modeling of the discrete crown vegetation canopy", IEEE TGRS
//! 30(2)), as `farshore.wgsl` `fs_go` and `landmarks_surface.wgsl` `nc_go` use it.
//!
//! The core's maths is mirrored here (`go`, `decode`, `wild`, `sward`, `ground_albedo`) and
//! tested on synthetic two-climate inputs.

/// The annual grass's culms when green and when cured, linear. Green: the far layer's
/// `FAR_GRASS_GREEN` lifted 10 % (a culm is lighter than its stand's mean, which counts its
/// floor). Cured: straw, set to the cured San Francisco grass the brief measured (r/g
/// 1.11-1.15, Oklab hue 97-100, chroma 0.054-0.069: the Lawton lot in April, the Alamo
/// Square worn edge), at the luminance that puts the stand's mean (`ground_albedo`, 75 %
/// culms seen) near the far layer's `FAR_GRASS_GOLDEN` (INFERRED).
pub const CULM_GREEN: [f32; 3] = [0.072, 0.11, 0.037];
pub const CULM_CURED: [f32; 3] = [0.29, 0.25, 0.12];
/// The floor between the culms: the green season's dark thatch under new blades, and the
/// cured stand's thatch and soil (darker and redder than the culms: the Forest photo's
/// floor between the tufts, r/g about 1.3; INFERRED).
pub const FLOOR_GREEN: [f32; 3] = [0.045, 0.055, 0.028];
pub const FLOOR_CURED: [f32; 3] = [0.115, 0.088, 0.055];
/// How much of the cure the greener ground holds back (north faces, swales, what the aerial
/// saw green: perennial bunchgrass and seeps stay greener into the summer; INFERRED).
pub const GREEN_HOLD: f32 = 0.3;
/// The cured culms' bleach toward a grey-tan at full cure (eo_landmarks::flora
/// `bleached_tint` takes 0.4 x its bleach; September's partial bleach, INFERRED).
pub const BLEACH: f32 = 0.15;
/// The sward's tufts as spheroids: half height over radius and centre height over half
/// height (annual oats and bromes 0.3-0.8 m tall in tufts 0.15-0.3 m across; INFERRED).
pub const TUFT_BR: f32 = 2.0;
pub const TUFT_HB: f32 = 1.0;
/// The sward's cover seen from above (INFERRED: a closed annual stand leaves a quarter of
/// its floor open in summer), and how much a trail's worn edge thins it.
pub const GRASS_COVER: f32 = 0.75;
pub const WORN_THIN: f32 = 0.6;
/// The culms' transmittance over reflectance toward the sun: green leaves
/// `props_draw.wgsl` `PR_LEAF_T_OVER_R` (0.55, 0.85, 0.3); cured culms transmit straw
/// (INFERRED); both halved for the culms' thin, partly edge-on blades (INFERRED).
pub const T_GREEN: [f32; 3] = [0.275, 0.425, 0.15];
pub const T_CURED: [f32; 3] = [0.3, 0.275, 0.2];
/// A trail's and a slip's bare soil: the Tamalpais series' A horizon (terrain_detail.rs
/// `SOIL_SURFACE_SRGB`, NRCS OSD) dusted 35 % toward its grey (a trodden, dry tread; INFERRED).
pub const TRAIL_DUST: f32 = 0.35;
/// The duff under the tree props (needle and leaf litter: the Forest photo's duff, r/g 1.30,
/// dark; INFERRED) and the leaf litter under the scrub props (grey-brown; INFERRED).
pub const DUFF: [f32; 3] = [0.055, 0.042, 0.028];
pub const SCRUB_LITTER: [f32; 3] = [0.075, 0.064, 0.046];
/// Coastal scrub's foliage (coyote brush, *Baccharis pilularis*: dark olive), between the far
/// layer's `FAR_SCRUB` and the macro map's scrub class (INFERRED); wood the far layer's `FAR_TREE`.
pub const SCRUB: [f32; 3] = [0.058, 0.066, 0.034];
/// Coastal scrub's mounds: cells of 2.4 m, radii 0.3-0.75 of the cell (0.7-1.8 m), domes 0.7
/// of the radius high (`landmarks_surface.wgsl` `nt_cover`'s brush; mounds 1-4 m across, the brief).
pub const SCRUB_CELL: f32 = 2.4;
pub const SCRUB_R: [f32; 2] = [0.3, 0.75];
pub const SCRUB_HR: f32 = 0.7;
pub const SCRUB_BR: f32 = 0.7;
pub const SCRUB_HB: f32 = 1.0;
/// Wood: cells of 7 m, radii 3.2-4.6 m, crowns 0.8 of the radius high from 2.5 m up
/// (`nt_cover`'s groves; crowns 6-12 m across, the brief).
pub const WOOD_CELL: f32 = 7.0;
pub const WOOD_R: [f32; 2] = [0.46, 0.66];
pub const WOOD_HR: f32 = 0.8;
pub const WOOD_BASE: f32 = 2.5;
pub const WOOD_BR: f32 = 0.8;
pub const WOOD_HB: f32 = (2.5 + 3.0) / 3.0;
/// The props' reach (m from the eye): the scrub and annual-grass props to about 104 m
/// (props_lib2/vegetation_models.rs), the tree props further (INFERRED). Inside it the
/// ground draws their litter, past it the crowns.
pub const SCRUB_CROWNS_M: [f32; 2] = [90.0, 130.0];
pub const WOOD_CROWNS_M: [f32; 2] = [150.0, 300.0];
/// A mapped lawn's or a yard's tone (ground2.rs `LAWN_PAIR` g/r 1.65-1.95, luminance 0.15-0.19;
/// `YARD` 1.55, 0.094): over these g/r and luminance it is tended, not this module's. The hills'
/// scrub tone is g/r 1.29 at 0.053, its groves 1.76 at 0.032, its straw 0.91.
pub const TENDED_GR: [f32; 2] = [1.35, 1.5];
pub const TENDED_L: [f32; 2] = [0.065, 0.085];
/// A park lawn's tone (ground2.rs `LAWN_PAIR`, luminance 0.15-0.19) against a yard's (0.094).
pub const LAWN_L: [f32; 2] = [0.11, 0.13];
/// A park lawn's tone on a face steeper than this (rise over run) is a wild park's vegetated
/// slope, not a mown lawn: ground2.rs `hill_tone` greens toward the park's own lawn tone where
/// the measured vegetation share is high, and the mown, irrigated lawns `--mown-grass` keeps
/// on slopes lie on gentle ground (Dolores Park's to about 0.25; INFERRED).
pub const LAWN_STEEP: [f32; 2] = [0.32, 0.5];
/// The share of a material vertex's open ground left grass on a face too steep for the old
/// sward rule (the rest the image's pale share; INFERRED).
pub const REGROW_OPEN: f32 = 0.85;
/// Bare rock past where a soil holds under the switch (n.y: from 47 to 60 degrees; INFERRED:
/// the headlands' 35-45 degree faces hold grass and scrub, the brief).
pub const ROCK_NY: [f32; 2] = [0.68, 0.5];

/// The aerial macro map's class palette (linear): lawn, dry, soil, scrub, canopy, as the
/// cook wrote them in the map's header (eo-hills `transfer::Palette`), else the cook's
/// values of 2025-11-25 (aerial-macro-v1.bin's header).
pub fn palette() -> [[f32; 3]; 5] {
    crate::aerial_ground::class_palette().unwrap_or([[0.0527, 0.0934, 0.0280], [0.2776, 0.2131, 0.1188], [0.3185, 0.1714, 0.0953], [0.0452, 0.0578, 0.0252], [0.0212, 0.0369, 0.0160]])
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn srgb(c: [u8; 3]) -> [f32; 3] {
    c.map(|v| crate::scene::terrain_detail::srgb_lin(v) as f32)
}

/// The decode's thresholds from the palette (each a smoothstep's edges): r/g between the
/// greenest bare class and the yellowest green (`q_veg`), between dry grass and soil
/// (`q_soil`); b/g of paving (`bg_pave`: the classes' 0.3-0.56 against paving's 1); the
/// green classes' luminances at their geometric means (`l_wood`, `l_scrub`), and r/g between
/// the lawn and the scrub classes (`q_scrub`); each ramp a quarter of the gap wide.
pub struct Decode {
    pub q_veg: [f32; 2],
    pub q_soil: [f32; 2],
    pub bg_pave: [f32; 2],
    pub l_wood: [f32; 2],
    pub l_scrub: [f32; 2],
    pub q_scrub: [f32; 2],
}

pub fn decode_params(pal: &[[f32; 3]; 5]) -> Decode {
    let [lawn, dry, soil, scrub, canopy] = *pal;
    let q = |c: [f32; 3]| c[0] / c[1].max(1e-6);
    let ramp = |a: f32, b: f32| {
        let (m, h) = ((a + b) * 0.5, (b - a).abs() * 0.25);
        [m - h, m + h]
    };
    let geo = |a: f32, b: f32| {
        let m = (a * b).sqrt();
        [m * 0.86, m * 1.14]
    };
    let veg_q = q(lawn).max(q(scrub)).max(q(canopy));
    let bare_bg = (dry[2] / dry[1]).max(soil[2] / soil[1]);
    Decode {
        q_veg: ramp(veg_q, q(dry)),
        q_soil: ramp(q(dry), q(soil)),
        bg_pave: ramp(bare_bg, 1.0),
        l_wood: geo(luma(canopy), luma(scrub)),
        l_scrub: geo(luma(scrub), luma(lawn)),
        q_scrub: ramp(q(lawn).min(q(canopy)), q(scrub)),
    }
}

/// The constants' WGSL (the `NG_*` header).
pub fn constants_wgsl() -> String {
    let d = decode_params(&palette());
    let fs = crate::farshore::FAR_SCRUB;
    let ft = crate::farshore::FAR_TREE;
    let soil = srgb(crate::scene::terrain_detail::SOIL_SURFACE_SRGB);
    let ys = luma(soil);
    let trail = [0, 1, 2].map(|i| soil[i] + ([ys * 1.04, ys, ys * 0.9][i] - soil[i]) * TRAIL_DUST);
    let sw = crate::scene::terrain_detail::SWARD_SLOPE;
    let v3 = |n: &str, c: [f32; 3]| format!("const {n}: vec3<f32> = vec3<f32>({:?}, {:?}, {:?});\n", c[0], c[1], c[2]);
    let v2 = |n: &str, c: [f32; 2]| format!("const {n}: vec2<f32> = vec2<f32>({:?}, {:?});\n", c[0], c[1]);
    let f1 = |n: &str, c: f32| format!("const {n}: f32 = {c:?};\n");
    let mut s = String::from("\n// generated by terrain_cover.rs (`--natural-ground`)\n");
    s += &v3("NG_CULM_GREEN", CULM_GREEN);
    s += &v3("NG_CULM_CURED", CULM_CURED);
    s += &v3("NG_FLOOR_GREEN", FLOOR_GREEN);
    s += &v3("NG_FLOOR_CURED", FLOOR_CURED);
    s += &f1("NG_GREEN_HOLD", GREEN_HOLD);
    s += &f1("NG_BLEACH", BLEACH);
    s += &f1("NG_TUFT_BR", TUFT_BR);
    s += &f1("NG_TUFT_HB", TUFT_HB);
    s += &f1("NG_GRASS_COVER", GRASS_COVER);
    s += &f1("NG_WORN_THIN", WORN_THIN);
    s += &v3("NG_T_GREEN", T_GREEN);
    s += &v3("NG_T_CURED", T_CURED);
    s += &v3("NG_TRAIL", trail);
    s += &v3("NG_DUFF", DUFF);
    s += &v3("NG_SCRUB_LITTER", SCRUB_LITTER);
    s += &v3("NG_SCRUB", SCRUB);
    s += &v3("NG_WOOD", ft);
    s += &f1("NG_SCRUB_CELL", SCRUB_CELL);
    s += &v2("NG_SCRUB_R", SCRUB_R);
    s += &f1("NG_SCRUB_HR", SCRUB_HR);
    s += &f1("NG_SCRUB_BR", SCRUB_BR);
    s += &f1("NG_SCRUB_HB", SCRUB_HB);
    s += &f1("NG_WOOD_CELL", WOOD_CELL);
    s += &v2("NG_WOOD_R", WOOD_R);
    s += &f1("NG_WOOD_HR", WOOD_HR);
    s += &f1("NG_WOOD_BASE", WOOD_BASE);
    s += &f1("NG_WOOD_BR", WOOD_BR);
    s += &f1("NG_WOOD_HB", WOOD_HB);
    s += &v2("NG_SCRUB_CROWNS_M", SCRUB_CROWNS_M);
    s += &v2("NG_WOOD_CROWNS_M", WOOD_CROWNS_M);
    s += &v2("NG_Q_VEG", d.q_veg);
    s += &v2("NG_Q_SOIL", d.q_soil);
    s += &v2("NG_BG_PAVE", d.bg_pave);
    s += &v2("NG_L_WOOD", d.l_wood);
    s += &v2("NG_L_SCRUB", d.l_scrub);
    s += &v2("NG_Q_SCRUB", d.q_scrub);
    s += &v2("NG_TENDED_GR", TENDED_GR);
    s += &v2("NG_TENDED_L", TENDED_L);
    s += &v2("NG_LAWN_L", LAWN_L);
    s += &v2("NG_LAWN_STEEP", LAWN_STEEP);
    s += &v3("NG_ROCK", crate::farshore::FAR_ROCK);
    s += &v3("NG_SOIL", soil);
    s += &v3("NG_FAR_SCRUB", fs);
    s += &v2("NG_SWARD_SLOPE", [sw[0] as f32, sw[1] as f32]);
    s += &f1("NG_REGROW_OPEN", REGROW_OPEN);
    s += &v2("NG_ROCK_NY", ROCK_NY);
    s
}

const SRC: &str = include_str!("terrain_cover.wgsl");
const CITY_MARK: &str = "\n// ng:city\n";

/// The core (no bindings, no globals): the far layer's part.
pub fn core_wgsl() -> String {
    let core = SRC.split(CITY_MARK).next().unwrap_or(SRC);
    constants_wgsl() + core
}

/// The core and the city terrain's entry `ng_ground` (draw.wgsl's hook).
pub fn city_wgsl() -> String {
    constants_wgsl() + SRC
}

// ---- the core's maths on the CPU (terrain_cover.wgsl's twins), for the tests ----

#[cfg_attr(not(test), allow(dead_code))]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `ng_go`: (floor sunlit and seen, floor seen, crowns seen, crowns seen sunlit).
#[cfg_attr(not(test), allow(dead_code))]
pub fn go(lam: f32, tan_i: f32, tan_v: f32, cos_phi: f32, br: f32, hb: f32) -> [f32; 4] {
    let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
    let sec = |t: f32| {
        let t = br * t;
        ((1.0 + t * t).sqrt(), t)
    };
    let (ix, iy) = sec(tan_i);
    let (vx, vy) = sec(tan_v);
    let d2 = (iy * iy + vy * vy - 2.0 * iy * vy * cos_phi).max(0.0);
    let x = iy * vy * sin_phi;
    let cos_t = (hb * (d2 + x * x).sqrt() / (ix + vx)).clamp(-1.0, 1.0);
    let t = cos_t.acos();
    let overlap = (t - t.sin() * cos_t) * (ix + vx) / std::f32::consts::PI;
    let pv = (-lam * vx).exp();
    let kg = (-lam * (ix + vx - overlap)).exp();
    let (ci, cv) = (1.0 / ix, 1.0 / vx);
    let cos_xi = ci * cv + iy * ci * vy * cv * cos_phi;
    let lit = 0.5 * (1.0 + cos_xi) * (1.0 + (0.55 - 1.0) * (1.0 - (-lam * ix).exp()));
    [kg, pv, 1.0 - pv, (1.0 - pv) * lit]
}

/// `ng_decode`: (grass, scrub, wood, soil, herb, own) of a ground colour.
#[cfg_attr(not(test), allow(dead_code))]
pub fn decode(c: [f32; 3], d: &Decode) -> [f32; 6] {
    let lum = luma(c).max(1e-5);
    let q = c[0] / c[1].max(1e-5);
    let bg = c[2] / c[1].max(1e-5);
    let pave = smoothstep(d.bg_pave[0], d.bg_pave[1], bg);
    let veg = (1.0 - smoothstep(d.q_veg[0], d.q_veg[1], q)) * (1.0 - pave);
    let soil = smoothstep(d.q_soil[0], d.q_soil[1], q) * (1.0 - veg) * (1.0 - pave);
    let dry = (1.0 - veg - pave - soil).max(0.0);
    let wood_v = 1.0 - smoothstep(d.l_wood[0], d.l_wood[1], lum);
    let scrub_v = (1.0 - wood_v) * (1.0 - smoothstep(d.l_scrub[0], d.l_scrub[1], lum)).max(smoothstep(d.q_scrub[0], d.q_scrub[1], q) * (1.0 - smoothstep(d.l_scrub[1], 1.4 * d.l_scrub[1], lum)));
    let herb_v = (1.0 - wood_v - scrub_v).max(0.0);
    [dry + veg * herb_v, veg * scrub_v, veg * wood_v, soil, veg * herb_v, pave]
}

/// `ng_wild`: the share of a vertex tone that is unbuilt, unirrigated ground.
#[cfg_attr(not(test), allow(dead_code))]
pub fn wild(t: [f32; 3], slope: f32, d: &Decode) -> f32 {
    let lum = luma(t);
    let gr = t[1] / t[0].max(1e-5);
    let bg = t[2] / t[1].max(1e-5);
    let green = smoothstep(TENDED_GR[0], TENDED_GR[1], gr);
    let yard = green * smoothstep(TENDED_L[0], TENDED_L[1], lum) * (1.0 - smoothstep(LAWN_L[0], LAWN_L[1], lum));
    let lawn = green * smoothstep(LAWN_L[0], LAWN_L[1], lum) * (1.0 - smoothstep(LAWN_STEEP[0], LAWN_STEEP[1], slope));
    let neutral = smoothstep(d.bg_pave[0], d.bg_pave[1], bg);
    (1.0 - yard) * (1.0 - lawn) * (1.0 - neutral) * smoothstep(0.006, 0.012, lum)
}

/// `ng_culm` and `ng_floor`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn culm(dry: f32, green_k: f32) -> [f32; 3] {
    let d = (dry * (1.0 - GREEN_HOLD * green_k)).clamp(0.0, 1.0);
    let c: [f32; 3] = [0, 1, 2].map(|i| CULM_GREEN[i] + (CULM_CURED[i] - CULM_GREEN[i]) * d);
    let y = luma(c);
    let g = [y * 1.04, y, y * 0.9];
    [0, 1, 2].map(|i| c[i] + (g[i] - c[i]) * BLEACH * d * d)
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn floor(dry: f32) -> [f32; 3] {
    let d = dry.clamp(0.0, 1.0);
    [0, 1, 2].map(|i| FLOOR_GREEN[i] + (FLOOR_CURED[i] - FLOOR_GREEN[i]) * d)
}

/// `ng_far_grass`: the sward's mean seen from afar.
#[cfg_attr(not(test), allow(dead_code))]
pub fn far_grass(dry: f32, green_k: f32) -> [f32; 3] {
    let (c, f) = (culm(dry, green_k), floor(dry));
    [0, 1, 2].map(|i| (0.7 * c[i] + 0.3 * f[i]) * 0.92)
}

/// `ng_sward_gain`: the gain that puts the sward's mean at the reference geometry on `target`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn sward_gain(c: [f32; 3], f: [f32; 3], target: [f32; 3]) -> f32 {
    let lam = -(1.0 - GRASS_COVER).ln();
    let s = go(lam, 1.0, 1.0, 0.0, TUFT_BR, TUFT_HB);
    let sun: [f32; 3] = [0, 1, 2].map(|i| s[3] * c[i] + s[0] * f[i]);
    let sky: [f32; 3] = [0, 1, 2].map(|i| s[2] * c[i] + s[1] * f[i] * (0.5 + 0.5 * (-lam).exp()));
    let m = [0, 1, 2].map(|i| sky[i] + (sun[i] - sky[i]) * 0.8);
    luma(target) / luma(m).max(1e-4)
}

/// The geometry of one pixel: the ground normal, toward the sun, toward the eye.
#[derive(Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
pub struct View {
    pub n: [f32; 3],
    pub l: [f32; 3],
    pub v: [f32; 3],
}

#[cfg_attr(not(test), allow(dead_code))]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg_attr(not(test), allow(dead_code))]
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-9);
    a.map(|v| v / l)
}

/// `ng_angles`: (tan i, tan v, cos phi).
#[cfg_attr(not(test), allow(dead_code))]
pub fn angles(g: &View) -> [f32; 3] {
    let (n, l, v) = (g.n, g.l, g.v);
    let ci = dot(n, l).clamp(0.02, 1.0);
    let cv = dot(n, v).clamp(0.02, 1.0);
    let lt = [0, 1, 2].map(|i| l[i] - n[i] * dot(n, l));
    let vt = [0, 1, 2].map(|i| v[i] - n[i] * dot(n, v));
    let cos_phi = (dot(lt, vt) / (dot(lt, lt).sqrt() * dot(vt, vt).sqrt()).max(1e-4)).clamp(-1.0, 1.0);
    [(1.0 - ci * ci).sqrt() / ci, (1.0 - cv * cv).sqrt() / cv, cos_phi]
}

/// `ng_ground`'s aggregate (no resolved crowns, no noise, no litter): the albedo a sunlit
/// pixel takes (the sun's share `share` of its light) for shares (grass, scrub, wood, soil),
/// the season `dry` and its north-facing share `north` (-1 south .. 1 north).
#[cfg_attr(not(test), allow(dead_code))]
pub fn ground_albedo(shares: [f32; 4], dry: f32, north: f32, g: &View, share: f32) -> [f32; 3] {
    let [grass, scrub, wood, soil] = shares;
    let a = angles(g);
    let green_k = (0.5 * north.max(0.0)).clamp(0.0, 1.0);
    let cover = (GRASS_COVER * (1.0 + 0.12 * north)).clamp(0.05, 0.95);
    let (c, f) = (culm(dry, green_k), floor(dry));
    let k = sward_gain(c, f, far_grass(dry, green_k));
    let (c, f) = (c.map(|v| v * k), f.map(|v| v * k));
    let lam = -(1.0 - cover.clamp(0.02, 0.97)).ln();
    let s = go(lam, a[0], a[1], a[2], TUFT_BR, TUFT_HB);
    let mut sun = [0, 1, 2].map(|i| s[3] * c[i] + s[0] * f[i]);
    let mut sky = [0, 1, 2].map(|i| s[2] * c[i] + s[1] * f[i] * (0.5 + 0.5 * (-lam).exp()));
    let bare = soil / (grass + soil).max(1e-4);
    let soil_c = srgb(crate::scene::terrain_detail::SOIL_SURFACE_SRGB);
    for i in 0..3 {
        sun[i] += (soil_c[i] - sun[i]) * bare;
        sky[i] += (soil_c[i] - sky[i]) * bare;
    }
    for (fc, col, br, hb) in [((scrub * (1.0 + 0.15 * north)).clamp(0.0, 0.94), SCRUB, SCRUB_BR, SCRUB_HB), (wood.clamp(0.0, 0.95), crate::farshore::FAR_TREE, WOOD_BR, WOOD_HB)] {
        if fc <= 1e-3 {
            continue;
        }
        let lam = -(1.0 - fc.min(0.97)).ln();
        let o = go(lam, a[0], a[1], a[2], br, hb);
        for i in 0..3 {
            sun[i] = o[3] * col[i] + o[0] * sun[i];
            sky[i] = o[2] * col[i] + o[1] * sky[i] * (0.5 + 0.5 * (-lam).exp());
        }
    }
    [0, 1, 2].map(|i| sky[i] + (sun[i] - sky[i]) * share)
}

/// A unit vector from an elevation over the horizon and an azimuth (degrees; x east, z south).
#[cfg_attr(not(test), allow(dead_code))]
pub fn dir(elev_deg: f32, az_deg: f32) -> [f32; 3] {
    let (e, a) = (elev_deg.to_radians(), az_deg.to_radians());
    norm([e.cos() * a.sin(), e.sin(), -e.cos() * a.cos()])
}

/// A slope's normal: `deg` steep, facing the azimuth `az_deg` (0 north, 90 east).
#[cfg_attr(not(test), allow(dead_code))]
pub fn slope_normal(deg: f32, az_deg: f32) -> [f32; 3] {
    let (s, a) = (deg.to_radians(), az_deg.to_radians());
    norm([s.sin() * a.sin(), s.cos(), -s.sin() * a.cos()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn lum(c: [f32; 3]) -> f32 {
        luma(c)
    }

    fn feats(on: bool, nature: u32) -> crate::look::ShaderFeatures {
        crate::look::ShaderFeatures { natural_ground: on, nature, ..crate::look::ShaderFeatures::ALL }
    }

    /// The city's and the far layer's shaders parse and validate with the switch on and
    /// off, and on under each of `--no-turf`, `--no-ground-cover` and `--no-bare-ground`.
    #[test]
    fn the_shaders_validate_on_and_off() {
        use crate::look::*;
        let all = NATURE_ALL;
        for (label, f) in [
            ("off", feats(false, all)),
            ("on", feats(true, all)),
            ("on, no turf", feats(true, all & !NATURE_TURF)),
            ("on, no ground cover", feats(true, all & !NATURE_COVER)),
            ("on, no bare ground", feats(true, all & !NATURE_BARE)),
            ("on, no nature", feats(true, 0)),
        ] {
            with_shader_features(f, || {
                validate(&format!("city {label}"), &city_shader_source());
                validate(&format!("city general {label}"), &city_shader_source_class(CITY_GENERAL));
                validate(&format!("far city {label}"), &city_shader_source_far());
                validate(&format!("farshore {label}"), &crate::farshore::shader_source_for_tests());
            });
        }
    }

    /// With the switch off the city's and the far layer's shader text is what it was
    /// before the switch existed: no NG_ constant, no `ng_` function, no hook.
    #[test]
    fn the_shader_text_is_unchanged_off() {
        use crate::look::*;
        with_shader_features(feats(false, NATURE_ALL), || {
            for (label, src) in [("city", city_shader_source()), ("far city", city_shader_source_far()), ("farshore", crate::farshore::shader_source_for_tests())] {
                assert!(!src.contains("ng_ground") && !src.contains("NG_CULM") && !src.contains("NATURAL_GROUND"), "{label}");
            }
        });
        with_shader_features(feats(true, NATURE_ALL), || {
            let src = city_shader_source();
            assert!(src.contains("ng_ground(&s"), "the hook is in with the switch on");
            assert!(src.contains("fn ng_ground"));
            // the props', agents' and hlod pipelines never draw the terrain: their hook stays out
            assert!(!city_shader_source_far().contains("ng_ground(&s"));
        });
        // and the off text equals the text of a feature set that never heard of the switch
        let base = crate::look::ShaderFeatures { natural_ground: false, ..crate::look::ShaderFeatures::ALL };
        let a = with_shader_features(base, city_shader_source);
        let b = with_shader_features(crate::look::ShaderFeatures::ALL, city_shader_source);
        assert_eq!(a, b);
        assert!(!crate::look::ShaderFeatures::ALL.natural_ground && !crate::look::ShaderFeatures::NONE.natural_ground);
        assert!(!crate::look::LookOptions::default().natural_ground);
        // the far layer's part is the core alone, the whole core
        assert_eq!(SRC.matches(CITY_MARK).count(), 1);
        assert!(core_wgsl().contains("fn ng_far_grass") && !core_wgsl().contains("fn ng_ground"));
    }

    /// Two climates: a north-facing 30 degree shrub slope in spring is darker and greener
    /// than a south-facing grass slope in late summer, under the same noon sun and eye.
    #[test]
    fn a_spring_north_shrub_slope_is_darker_and_greener_than_a_summer_south_grass_slope() {
        let sun = dir(55.0, 180.0); // the sun high in the south
        let eye = dir(25.0, 90.0); // the eye low, from the east
        let shrub = View { n: slope_normal(30.0, 0.0), l: sun, v: eye };
        let grass = View { n: slope_normal(30.0, 180.0), l: sun, v: eye };
        let spring = ground_albedo([0.35, 0.6, 0.0, 0.05], 0.05, 1.0, &shrub, 0.8);
        let summer = ground_albedo([0.95, 0.0, 0.0, 0.05], 1.0, -1.0, &grass, 0.8);
        assert!(lum(spring) < 0.6 * lum(summer), "spring shrub {spring:?} against summer grass {summer:?}");
        let gr = |c: [f32; 3]| c[1] / c[0];
        assert!(gr(spring) > 1.0 && gr(summer) < 0.95, "spring g/r {} summer g/r {}", gr(spring), gr(summer));
        // and the cured grass reads as straw: r/g 1.1-1.35 (the brief's cured-grass target)
        let rg = 1.0 / gr(summer);
        assert!((1.05..1.4).contains(&rg), "summer r/g {rg}");
    }

    /// The sward's mean at the reference geometry is the far layer's grass (one brightness
    /// where the city's ground meets the far land), in every season.
    #[test]
    fn the_sward_meets_the_far_grass() {
        for dry in [0.0, 0.5, 1.0] {
            let a = ground_albedo([1.0, 0.0, 0.0, 0.0], dry, 0.0, &View { n: [0.0, 1.0, 0.0], l: dir(45.0, 180.0), v: dir(45.0, 90.0) }, 0.8);
            let t = far_grass(dry, 0.0);
            assert!((lum(a) / luma(t) - 1.0).abs() < 0.03, "dry {dry}: {a:?} against {t:?}");
        }
    }

    /// A closed canopy hides its floor at a grazing view: the floor seen falls toward zero
    /// as the eye lowers, and is a fair share of the pixel from overhead.
    #[test]
    fn a_closed_canopy_hides_its_floor_at_grazing_view() {
        let lam = -(1.0f32 - 0.9).ln();
        let nadir = go(lam, 0.5, 0.0, 0.0, WOOD_BR, WOOD_HB);
        let grazing = go(lam, 0.5, (85f32).to_radians().tan(), 0.0, WOOD_BR, WOOD_HB);
        assert!(nadir[1] > 0.08, "floor seen overhead {}", nadir[1]);
        assert!(grazing[1] < 0.01, "floor seen at 85 degrees {}", grazing[1]);
        assert!(grazing[2] > 0.99);
        // the sward too: its floor goes behind the tufts toward the horizon
        let lam_g = -(1.0f32 - GRASS_COVER).ln();
        assert!(go(lam_g, 0.5, (80f32).to_radians().tan(), 0.0, TUFT_BR, TUFT_HB)[1] < 0.05);
    }

    /// The hotspot: with the eye toward the anti-sun the sunlit share seen rises (no shadow
    /// is seen), and the pixel is brighter there than across or toward the sun.
    #[test]
    fn the_hotspot_brightens_toward_the_anti_sun() {
        let sun = dir(40.0, 180.0);
        let flat = [0.0, 1.0, 0.0];
        // (v points toward the eye: the eye standing where the sun is looks down the sun's
        // rays toward the anti-sun point and sees no shadow)
        let at = |az: f32| ground_albedo([0.5, 0.45, 0.0, 0.05], 1.0, 0.0, &View { n: flat, l: sun, v: dir(40.0, az) }, 1.0);
        let hot = lum(at(180.0));
        let across = lum(at(90.0));
        let toward_sun = lum(at(0.0));
        assert!(hot > across && across > toward_sun, "hotspot {hot} across {across} toward the sun {toward_sun}");
        let lam = -(1.0f32 - 0.6).ln();
        let a = angles(&View { n: flat, l: sun, v: dir(40.0, 180.0) });
        let b = angles(&View { n: flat, l: sun, v: dir(40.0, 0.0) });
        assert!(go(lam, a[0], a[1], a[2], SCRUB_BR, SCRUB_HB)[0] > 2.0 * go(lam, b[0], b[1], b[2], SCRUB_BR, SCRUB_HB)[0]);
    }

    /// The decode reads the cook's classes back from its own palette; mapped lawns, yards
    /// and paving are skipped; the hills' tones and the far land's are wild.
    #[test]
    fn the_decode_and_the_tended_lawns() {
        let pal = palette();
        let d = decode_params(&pal);
        let [lawn, dry, soil, scrub, canopy] = pal;
        let k = |c: [f32; 3]| decode(c, &d);
        assert!(k(dry)[0] > 0.95, "dry {:?}", k(dry));
        assert!(k(lawn)[0] > 0.9 && k(lawn)[4] > 0.9, "lawn {:?}", k(lawn));
        assert!(k(scrub)[1] > 0.8, "scrub {:?}", k(scrub));
        assert!(k(canopy)[2] > 0.9, "canopy {:?}", k(canopy));
        assert!(k(soil)[3] > 0.9, "soil {:?}", k(soil));
        assert!(k([0.25, 0.25, 0.25])[5] > 0.9, "paving");
        let tone = |c: [u8; 3]| c.map(|v| (v as f32 / 255.0).powf(2.2));
        // ground2.rs: the lawn pair, the yard green, paving; the straw, scrub and grove line
        for (t, slope) in [([0x56, 0x76, 0x3f], 0.1), ([0x66, 0x81, 0x4b], 0.25), ([74, 92, 56], 0.6), ([90, 90, 87], 0.0), ([122, 122, 117], 0.3)] {
            assert!(wild(tone(t), slope, &d) < 0.05, "{t:?} at {slope} is tended or paved: {}", wild(tone(t), slope, &d));
        }
        for t in [[146, 140, 108], [160, 154, 120], [60, 68, 44], [40, 54, 34]] {
            assert!(wild(tone(t), 0.1, &d) > 0.95, "{t:?} is wild: {}", wild(tone(t), 0.1, &d));
        }
        // a wild park's lawn-toned steep face (ground2.rs `hill_tone` at a high share) is wild
        assert!(wild(tone([0x56, 0x76, 0x3f]), 0.6, &d) > 0.95);
        let far = crate::farshore::FAR_GRASS_GOLDEN;
        assert!(wild(far, 0.3, &d) > 0.95 && k(far)[0] > 0.9);
    }
}
