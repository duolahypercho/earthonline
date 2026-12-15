// (`--clump-sward`) Unified multi-scale ecological sward field, natural sun-baked
// turf reflectance palette, directional clump heightfield, and traveling 2D wind
// gust solver shared bit-for-bit across near 3D blade culling, blade shading, and
// underlying/distant terrain surfaces.
//
// Self-contained pure WGSL (zero references to `Surface`, `frame`, or `look`) so
// compute cull passes and fragment draw passes evaluate the exact same world field.

struct CsField {
    moisture: f32,
    stress: f32,
    thin: f32,
    bare: f32,
    clump: f32,
    weed: f32,
    mow: f32,
    grain: vec2<f32>,
};

fn cs_pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn cs_corner2(c: vec2<i32>, salt: u32) -> vec2<f32> {
    let h = cs_pcg(bitcast<u32>(c.x) ^ cs_pcg(bitcast<u32>(c.y) ^ cs_pcg(salt)));
    return unpack2x16unorm(h);
}

fn cs_noise2(p: vec2<f32>, salt: u32) -> vec2<f32> {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(cs_corner2(i, salt), cs_corner2(i + vec2<i32>(1, 0), salt), u.x);
    let b = mix(cs_corner2(i + vec2<i32>(0, 1), salt), cs_corner2(i + vec2<i32>(1, 1), salt), u.x);
    return mix(a, b, u.y);
}

fn cs_turn(p: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(p.x * c - p.y * s, p.x * s + p.y * c);
}

// Fast world-locked organic clump heightfield [0..1] for near-field tufted density
// and directional ground micro-shadowing (evaluating along the sun ray).
fn cs_clump_height(p: vec2<f32>) -> f32 {
    let w = cs_noise2(cs_turn(p / 0.88, 0.37) + vec2<f32>(4.1, 1.3), 0x101u) - 0.5;
    let pw = p + w * 0.22;
    let a = cs_noise2(cs_turn(pw / 0.41, 0.53) + vec2<f32>(2.7, 6.9), 0x203u);
    let b = cs_noise2(cs_turn(pw / 0.165, 1.89) + vec2<f32>(7.4, 3.1), 0x307u);
    return a.x * 0.52 + b.x * 0.34 + b.y * 0.14;
}

// Multi-scale ecological turf field at world position `p` (m), footprint-filtered
// for pixel span `fw` (m) so fine octaves relax smoothly to their means at distance.
fn cs_field_filtered(p: vec2<f32>, fw: f32) -> CsField {
    // Broad organic domain warp (~8.5 m over 31 m): eliminates straight or grid edges.
    let warp = cs_noise2(cs_turn(p / 31.0, 0.43) + vec2<f32>(1.7, 9.2), 0x411u) - 0.5;
    let q = p + warp * 8.5;

    let k_mid = 1.0 - smoothstep(1.2, 4.5, fw);
    let k_rag = 1.0 - smoothstep(0.26, 1.35, fw);
    let k_fine = 1.0 - smoothstep(0.06, 0.32, fw);

    // 1. Macro irrigation & soil moisture vigor (29 m and 11.5 m).
    let mac = cs_noise2(cs_turn(q / 29.0, 0.61) + vec2<f32>(3.3, 5.1), 0x521u);
    let vig_m = mix(vec2<f32>(0.5), cs_noise2(cs_turn(q / 11.5, 1.27) + vec2<f32>(8.4, 2.6), 0x631u), k_mid);
    let moisture = smoothstep(0.14, 0.88, mac.x * 0.60 + vig_m.x * 0.40);

    // 2. Broad sun-stressed warm-olive/straw blotches (17.5 m, 6.2 m, 2.1 m).
    let st_a = cs_noise2(cs_turn(q / 17.5, 1.03) + vec2<f32>(6.1, 11.4), 0x743u);
    let st_b = mix(vec2<f32>(0.5), cs_noise2(cs_turn(q / 6.2, 2.11) + vec2<f32>(2.9, 7.8), 0x857u), k_mid);
    let st_c = mix(vec2<f32>(0.5), cs_noise2(cs_turn(p / 2.1, 0.34) + vec2<f32>(13.2, 4.5), 0x967u), k_rag);
    let stress_raw = st_a.x * 0.48 + st_b.x * 0.34 + st_c.x * 0.18 + 0.14 * (0.5 - moisture);
    let stress = smoothstep(0.47, 0.84, stress_raw);

    // 3. Hierarchical ragged wear & exposed dusty earth blotches (15 m -> 5.2 m -> 1.65 m -> 0.48 m).
    // Renormalize variance as fine octaves filter out so organic worn/bare-earth pockets (~22-30%
    // patchy thin zones, ~6-10% frayed sandy-loam openings) stay crisp across near, mid, and far lawns.
    let w_mac = cs_noise2(cs_turn(q / 15.0, 2.38) + vec2<f32>(9.7, 3.4), 0xa79u);
    let w_mid = mix(vec2<f32>(0.5), cs_noise2(cs_turn(q / 5.2, 0.82) + vec2<f32>(4.5, 12.1), 0xb83u), k_mid);
    let w_rag = mix(vec2<f32>(0.5), cs_noise2(cs_turn(p / 1.65, 1.71) + vec2<f32>(11.8, 6.3), 0xc97u), k_rag);
    let w_isl = mix(vec2<f32>(0.5), cs_noise2(cs_turn(p / 0.48, 2.74) + vec2<f32>(5.2, 14.7), 0xda3u), k_fine);
    let w_dev = (w_mac.x - 0.5) * 0.36 + (w_mid.x - 0.5) * 0.38 + (w_rag.x - 0.5) * 0.24 + (w_isl.x - 0.5) * 0.16;
    let wear_raw = 0.5 + w_dev * mix(1.26, 1.04, 0.55 * k_rag + 0.45 * k_fine) + 0.14 * (0.5 - moisture);
    let thin = smoothstep(0.56, 0.78, wear_raw);
    let bare = smoothstep(0.69, 0.86, wear_raw + 0.095 * (w_isl.y - 0.5));

    // 4. Close-range organic tuft crown vs dark soil/thatch cavity.
    let cl_raw = mix(0.5, cs_clump_height(p), k_fine);
    let clump = smoothstep(0.16, 0.84, cl_raw);

    // 5. Clustered broadleaf weed / rosette colonies (4.4 m * 1.25 m).
    let wd_lo = cs_noise2(cs_turn(q / 4.4, 1.49) + vec2<f32>(7.6, 1.9), 0xeb1u);
    let wd_hi = mix(vec2<f32>(0.5), cs_noise2(cs_turn(p / 1.25, 2.57) + vec2<f32>(3.8, 9.4), 0xfc5u), k_rag);
    let weed = smoothstep(0.48, 0.80, wd_lo.x * 0.54 + wd_hi.x * 0.46 + 0.14 * thin) * (1.0 - bare * 0.72);

    // 6. Very faint wandering rotary-mower pass grain (suppressed in worn/stressed turf).
    let r = vec2<f32>(0.8 * p.x + 0.6 * p.y, 0.8 * p.y - 0.6 * p.x);
    let grain = normalize(vec2<f32>(0.8, 0.6) + (mac.y - 0.5) * vec2<f32>(-0.48, 0.64));
    let lay = sin(r.y * 1.32 + 7.5 * mac.y + 0.75 * vig_m.y);
    let mow = 0.5 + 0.5 * lay * (1.0 - smoothstep(0.32, 2.0, fw)) * (1.0 - stress * 0.65) * (1.0 - thin);

    return CsField(moisture, stress, thin, bare, clump, weed, mow, grain);
}

fn cs_field(p: vec2<f32>) -> CsField {
    return cs_field_filtered(p, 0.0);
}

// Calibrated linear-sRGB natural park-turf palette matched to real DSLR daylight
// photometry and `--hyper-tonemap` (AgX + Oklab): cool-balanced blue channel keeps
// shadows and bare dirt neutral-authentic while sunlit blades stay crisp California
// park olive-green with cool-wheat dry straw and deep forest-olive broadleaf rosettes.
fn cs_live_albedo(f: CsField) -> vec3<f32> {
    let lush = vec3<f32>(0.030, 0.055, 0.0255);
    let mid_olive = vec3<f32>(0.041, 0.060, 0.0285);
    let sun_cured = vec3<f32>(0.064, 0.066, 0.0350);
    let base = mix(mid_olive, lush, f.moisture);
    let toned = mix(base, sun_cured, f.stress * 0.44);
    // Subtle mowing-lay and clump vigor modulation (+-5%).
    return toned * (0.94 + 0.04 * f.mow + 0.07 * f.clump);
}

fn cs_straw_albedo(seed: f32) -> vec3<f32> {
    return mix(vec3<f32>(0.092, 0.088, 0.052), vec3<f32>(0.132, 0.124, 0.072), clamp(seed, 0.0, 1.0));
}

fn cs_thatch_albedo(seed: f32) -> vec3<f32> {
    return mix(vec3<f32>(0.024, 0.022, 0.014), vec3<f32>(0.040, 0.036, 0.022), clamp(seed, 0.0, 1.0));
}

fn cs_soil_albedo(moisture: f32, grain: f32) -> vec3<f32> {
    let dry_earth = vec3<f32>(0.116, 0.102, 0.076);
    let moist_loam = vec3<f32>(0.056, 0.048, 0.034);
    return mix(dry_earth, moist_loam, clamp(moisture, 0.0, 1.0)) * (0.86 + 0.28 * clamp(grain, 0.0, 1.0));
}

fn cs_rosette_albedo(seed: f32) -> vec3<f32> {
    return mix(vec3<f32>(0.020, 0.046, 0.0165), vec3<f32>(0.030, 0.058, 0.0215), clamp(seed, 0.0, 1.0));
}

// Aggregate canopy albedo for ground matching across the 3D-blade-to-terrain handoff:
// integrates live olive leaves, interwoven golden straw, basal thatch crevices,
// clustered broadleaf rosettes, and localized exposed dusty soil using the exact same field.
fn cs_canopy_albedo(f: CsField, soil_grain: f32) -> vec3<f32> {
    let live = cs_live_albedo(f);
    let straw = cs_straw_albedo(0.45);
    let thatch = cs_thatch_albedo(0.48);
    let soil = cs_soil_albedo(f.moisture, soil_grain);
    let rosette = cs_rosette_albedo(0.5);

    let straw_share = clamp(0.08 + 0.20 * f.stress + 0.26 * f.thin, 0.06, 0.50);
    let thatch_share = clamp((1.0 - f.clump) * (0.16 + 0.14 * f.stress) + 0.12 * f.thin, 0.0, 0.36);
    var col = mix(live, rosette, f.weed * 0.24);
    col = mix(col, straw, straw_share);
    col = mix(col, thatch, thatch_share * (1.0 - f.bare * 0.70));
    let soil_expose = clamp(f.bare * 0.86 + f.thin * (1.0 - f.clump) * 0.22, 0.0, 0.90);
    return mix(col, soil, soil_expose);
}

// Clump survival probability for 3D blade culling: keeps rich density on healthy tuft crowns
// while opening organic ragged pockets over worn & bare-soil zones so the 4K patchy PBR breathes.
fn cs_keep_prob(f: CsField, shelter: f32) -> f32 {
    let crev_gap = (1.0 - f.clump) * (0.14 + 0.16 * f.stress);
    let thin_drop = (1.0 - crev_gap) * (1.0 - 0.50 * f.thin) * (1.0 - 0.92 * f.bare);
    return clamp(mix(thin_drop, 1.0, 0.55 * shelter), 0.03, 1.0);
}

// Clump height multiplier for plush mown park turf vs worn stubble vs sheltered margins.
fn cs_height_mul(f: CsField, shelter: f32) -> f32 {
    let base = 0.84 + 0.18 * f.moisture + 0.14 * f.clump - 0.10 * f.stress;
    let worn = base * (1.0 - 0.26 * f.thin) * (1.0 - 0.42 * f.bare);
    return clamp(mix(worn, 1.12, 0.60 * shelter), 0.38, 1.24);
}

// Traveling 2D gust-front wind displacement (world XZ metres at blade tip).
// Couples San Francisco's baseline coastal breeze with live weather wind (`wind_u.xy` m/s,
// `wind_u.z` gust). Returns zero when `t <= 0.0` so deterministic `--shots` stay frozen.
fn cs_wind_dir_speed(wind_u: vec4<f32>) -> vec4<f32> {
    let base_dir = vec2<f32>(0.8387, 0.5446);
    let w_spd = length(wind_u.xy);
    let has_wx = smoothstep(0.25, 1.50, w_spd);
    let wx_dir = select(base_dir, wind_u.xy / max(w_spd, 1e-4), w_spd > 1e-3);
    let wd = normalize(mix(base_dir, wx_dir, has_wx));
    let gust_m = max(wind_u.z, 1.0);
    // Smooth scale from pleasant coastal breeze (1.0x) up to breezy marine/storm gusts (2.2x).
    let amp_mul = clamp(1.0 + smoothstep(1.2, 11.5, w_spd) * 1.15, 1.0, 2.25) * clamp(0.85 + 0.15 * gust_m, 0.85, 1.35);
    let spd_mul = clamp(1.0 + smoothstep(1.5, 11.0, w_spd) * 0.85, 1.0, 1.85);
    return vec4<f32>(wd.x, wd.y, amp_mul, spd_mul);
}

fn cs_wind(p: vec2<f32>, phase: f32, t: f32, strength: f32, wind_u: vec4<f32>) -> vec2<f32> {
    if (t <= 1e-5 || strength <= 1e-5) {
        return vec2<f32>(0.0);
    }
    let ws = cs_wind_dir_speed(wind_u);
    let wd = ws.xy;
    let perp = vec2<f32>(-wd.y, wd.x);
    let spd = ws.w;
    // Scale 1: broad traveling gust fronts (~15-22 m wavelength) rolling visibly across hillsides.
    let adv = dot(p, wd) * 0.28;
    let cross_p = dot(p, perp) * 0.16;
    let squall = 0.22 + 0.78 * (0.5 + 0.5 * sin(adv * 0.48 - t * (0.78 * spd) + cross_p * 0.55));
    let g1 = sin(adv - t * (2.15 * spd) + cross_p * 0.22);
    // Scale 2: mid-scale swirling eddies (~5-7 m) so neighboring tufts bend in organic arcs.
    let g2 = sin(adv * 2.05 - t * (3.65 * spd) + cross_p * 0.92 + phase * 0.75);
    // Scale 3: high-frequency elastic blade-tip flutter excited when a gust crest hits.
    let flutter = sin(t * (5.8 * spd) + phase * 6.2831853 + adv * 1.3) * 0.18;
    let along = 0.34 * squall + (g1 * 0.54 + g2 * 0.32 + flutter) * (0.45 + 0.55 * squall);
    let across = (sin(adv * 0.75 - t * (1.75 * spd) + cross_p * 1.15 + phase * 1.35) * 0.32
        + sin(t * (4.1 * spd) + phase * 3.7) * 0.08) * (0.50 + 0.50 * squall);
    return (wd * along + perp * across) * (strength * ws.z);
}

// Phase-locked rolling wind wave for mid- and far-field hillside turf normals & grazing sheen.
// Returns vec3(tilt_x, tilt_z, crest_signed); strictly zero when `t <= 0.0`.
fn cs_wind_wave(p: vec2<f32>, t: f32, wind_u: vec4<f32>) -> vec3<f32> {
    if (t <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let ws = cs_wind_dir_speed(wind_u);
    let wd = ws.xy;
    let perp = vec2<f32>(-wd.y, wd.x);
    let spd = ws.w;
    let adv = dot(p, wd) * 0.28;
    let cross_p = dot(p, perp) * 0.16;
    let squall = 0.22 + 0.78 * (0.5 + 0.5 * sin(adv * 0.48 - t * (0.78 * spd) + cross_p * 0.55));
    let wave = sin(adv - t * (2.15 * spd) + cross_p * 0.22) * 0.65
        + sin(adv * 1.85 - t * (3.45 * spd) + cross_p * 0.85) * 0.35;
    let crest = clamp(wave * (0.45 + 0.55 * squall) * ws.z, -1.35, 1.35);
    let push = (0.30 * squall + crest * 0.70) * ws.z;
    return vec3<f32>(wd.x * push, wd.y * push, crest);
}

// Shared 4K PBR tile pitch (2.7 m across 4096 px = 0.66 mm/texel for crisp pebbles,
// twigs, and soil cracks) & dual-phase UV math evaluated bit-for-bit across `cc0.wgsl`,
// `draw.wgsl`, and `lawn_blades_cull.wgsl`.
const CS_PBR_TILE_M: f32 = 2.7;

fn cs_pbr_oct_uv(xz: vec2<f32>, tile_m: f32, ang: f32, off: vec2<f32>) -> vec2<f32> {
    let c = cos(ang);
    let sn = sin(ang);
    let p = xz / tile_m;
    return vec2<f32>(p.x * c - p.y * sn, p.x * sn + p.y * c) + off;
}

fn cs_pbr_blend_w(xz: vec2<f32>, tile_m: f32, off: f32) -> f32 {
    let n = cs_noise2(xz / (tile_m * 2.4) + vec2<f32>(off * 5.3, 3.1), 0x6b2du).x;
    // Steep organic transition keeps ~85% of pixels on one razor-sharp 4K plate (zero ghosting blur).
    return smoothstep(0.41, 0.59, n);
}

fn cs_worn_weight(f: CsField) -> f32 {
    return clamp(0.02 + 0.16 * f.stress + 0.84 * f.thin + 1.0 * f.bare, 0.0, 1.0);
}

// Four-substrate physical classifier separating live green grass tufts, smooth waxy
// rounded broadleaf/clover patches, sun-cured yellowish dry grass/straw, and exposed
// matte bare mineral dirt straight from the 4K PBR using chlorophyll/carotenoid blue
// absorption (`b/g`) + green excess (`g_ex`) + cuticle roughness.
struct CsPbrClass {
    live: f32,
    broadleaf: f32,
    yellow: f32,
    dirt: f32,
    grass_cover: f32,
};

fn cs_classify_pbr(raw_rgb: vec3<f32>, raw_rough: f32) -> CsPbrClass {
    let g_ex = (raw_rgb.g - raw_rgb.r * 0.88) / max(raw_rgb.g, 0.02);
    let b_g = raw_rgb.b / max(raw_rgb.g, 0.01);
    let gr_rat = raw_rgb.g / max(raw_rgb.r, 0.01);
    // Live chlorophyll & dry carotenoids absorb blue (`b/g < 0.52`) while dusty dirt stays neutral (`b/g > 0.58`).
    let veg_blue = 1.0 - smoothstep(0.45, 0.58, b_g);
    let live = smoothstep(-0.02, 0.18, g_ex)
        * (1.0 - smoothstep(0.86, 0.94, raw_rough))
        * (0.25 + 0.75 * veg_blue);
    // Smooth waxy pure-green broadleaf / rounded clover patches inside live vegetation.
    let broadleaf = live
        * smoothstep(0.21, 0.34, g_ex)
        * (1.0 - smoothstep(0.74, 0.83, raw_rough));
    // Sun-cured golden-yellow dry grass & straw mats (keeps smooth pale mineral dirt clean).
    let yellow = (1.0 - live)
        * (1.0 - smoothstep(0.46, 0.59, b_g))
        * smoothstep(0.67, 0.85, gr_rat);
    let dirt = clamp(1.0 - max(live, yellow * 0.96), 0.0, 1.0);
    let grass_cover = clamp(1.0 - dirt, 0.0, 1.0);
    return CsPbrClass(live, broadleaf, yellow, dirt, grass_cover);
}

// Mip-invariant four-substrate exposure & DSLR-faithful daylight calibration for AgX
// (`--hyper-tonemap`): crisp sunlit California park chlorophyll green with balanced blue
// (`B/G ~0.62`), sunlit cool-wheat dry grass, and chalky neutral dusty beige bare dirt.
fn cs_calibrate_pbr(
    raw_rgb: vec3<f32>,
    cls: CsPbrClass,
    is_worn: bool,
    far_mip: f32,
    vig_tint: vec3<f32>,
    worn_w: f32,
) -> vec3<f32> {
    let live_w = mix(cls.live, select(0.62, 0.26, is_worn), far_mip);
    let yel_w = mix(cls.yellow, select(0.22, 0.24, is_worn), far_mip);
    let dirt_w = max(0.0, 1.0 - live_w - yel_w);
    let w_sum = max(live_w + yel_w + dirt_w, 1e-4);
    // Vibrant natural park chlorophyll green (not drab khaki) paired with cool daylight shadow balance.
    let g_live = select(vec3<f32>(0.36, 0.66, 0.70), vec3<f32>(0.40, 0.63, 0.76), is_worn);
    let g_yel = select(vec3<f32>(0.64, 0.68, 0.72), vec3<f32>(0.66, 0.67, 0.75), is_worn);
    // Tight gaps on lush turf stay deep dark mossy crevices; worn pockets open bright chalky gravel/sand.
    let open_dirt = smoothstep(0.06, 0.42, worn_w);
    let g_lush_gap = mix(vec3<f32>(0.18, 0.24, 0.26), vec3<f32>(0.68, 0.76, 1.12), open_dirt);
    let g_dirt = select(g_lush_gap, vec3<f32>(0.62, 0.70, 1.06), is_worn);
    let gain = (g_live * live_w + g_yel * yel_w + g_dirt * dirt_w) / w_sum;
    return raw_rgb * gain * vig_tint;
}

// Multi-scale footprint-filtered mid/far hillside texture & tonal breakup (`16..240 m`):
// preserves crisp granular grass-tuft micro-relief (`0.55 m` & `1.45 m`) plus organic
// hillside vigor/patch dappling (`4.5 m` & `12 m` & `26 m`) once 4K PBR mips average out,
// so distant slopes and grass around/behind far trees read as living turf rather than smooth paint.
// Returns vec4(luma_mul, hue_warm_shift, normal_tilt_x, normal_tilt_z).
fn cs_far_turf_detail(p: vec2<f32>, fw_horiz: f32, f: CsField) -> vec4<f32> {
    let w = cs_noise2(cs_turn(p / 19.0, 0.51) + vec2<f32>(2.4, 8.7), 0x51a3u) - 0.5;
    let pw = p + w * 3.8;
    // Filter fine tuft grain against screen-horizontal pixel span `fw_horiz` (`min(|dpx|, |dpy|)`)
    // rather than foreshortened grazing depth so 18..140 m hillsides keep crisp sunlit turf texture.
    let k_g0 = 1.0 - smoothstep(0.14, 0.42, fw_horiz);
    let k_g1 = 1.0 - smoothstep(0.32, 1.10, fw_horiz);
    let g0 = mix(vec2<f32>(0.5), cs_noise2(cs_turn(p / 0.48, 0.41) + vec2<f32>(3.7, 7.2), 0x4191u), k_g0);
    let g1 = mix(vec2<f32>(0.5), cs_noise2(cs_turn(pw / 1.35, 1.29) + vec2<f32>(8.3, 2.5), 0x49a7u), k_g1);
    let n_a = cs_noise2(cs_turn(pw / 4.2, 0.73) + vec2<f32>(5.1, 1.9), 0x62b5u);
    let n_b = cs_noise2(cs_turn(pw / 11.5, 1.64) + vec2<f32>(9.3, 4.2), 0x73c7u);
    let n_c = cs_noise2(cs_turn(p / 26.0, 2.19) + vec2<f32>(1.8, 11.6), 0x84d9u);

    // Crisp granular tuft micro-contrast + macro ecological patch breakup + subtle mowing grain.
    let grain = (g0.x - 0.5) * 0.46 + (g1.x - 0.5) * 0.36;
    let macro_d = (n_a.x - 0.5) * 0.34 + (n_b.x - 0.5) * 0.30 + (n_c.x - 0.5) * 0.20 + (f.mow - 0.5) * 0.12;
    let luma_mul = clamp(1.0 + grain + macro_d, 0.62, 1.38);
    // Organic hue shift (-1 cool lush moist green .. +1 warm sun-cured olive-straw patch).
    let hue_shift = clamp((n_a.y - 0.5) * 1.1 + (n_b.y - 0.5) * 0.9 + (f.stress - 0.35) * 0.7, -1.0, 1.0);
    let nx = (g0.y - 0.5) * 0.48 + (g1.y - 0.5) * 0.32 + (n_a.y - 0.5) * 0.20;
    let nz = (g1.x - 0.5) * 0.32 - (g0.x - 0.5) * 0.44 + (n_c.y - 0.5) * 0.16;
    return vec4<f32>(luma_mul, hue_shift, nx, nz);
}
