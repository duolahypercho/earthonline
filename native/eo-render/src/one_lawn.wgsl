// ---- (`--one-lawn`) the lawn as one canopy (one_lawn.rs) ----
// Appended to the clump blades' cull and draw shaders and to the city shader only with the
// switch, after clump_sward.wgsl, the constants one_lawn.rs generates (OL_*, from
// data/lawn-care.json; GC_*) and lawn_blades_sward_light.wgsl. Pure functions, no bindings,
// so the tests run them on the CPU. One colour for the lawn's blades and its ground: both
// take `ol_turf` at their own place, and the blades vary round it with a mean of one.

// The live numbers as the look uniform carries them to the draws (`look.veil_tint.w`, a lane
// no other shader reads: cover in hundredths plus half the dryness as the fraction; 0: nothing
// set). x the cured share, y the cover.
fn ol_care(w: f32) -> vec2<f32> {
    return vec2<f32>(select(OL_CURE, fract(w) * 2.0, w > 0.0), ol_cover(w));
}

// The same for the cull (`LbParams.cam.w`: cover in hundredths, and the height in metres as
// the fraction; 0: nothing set).
fn ol_height(w: f32) -> f32 {
    return select(OL_HEIGHT_M, fract(w), w > 0.0);
}

fn ol_cover(w: f32) -> f32 {
    return select(1.0, floor(w) * 0.01, w > 0.0);
}

// The share of the ground that is open (soil): where the field has thinned or bared the lawn
// (the clump cull's own survival rule, clump_sward.wgsl `cs_keep_prob`, without its crevices:
// a mown lawn has none), and what the cover takes off.
fn ol_open(f: CsField, cover: f32) -> f32 {
    let worn = clamp((1.0 - (1.0 - 0.5 * f.thin) * (1.0 - 0.92 * f.bare)) * OL_WEAR, 0.0, 0.9);
    return clamp(1.0 - cover * (1.0 - worn), 0.0, 0.95);
}

// The straw share at a place: the use's, and the field's dry blotches round it.
fn ol_cure(f: CsField, base: f32) -> f32 {
    return clamp(base + 0.22 * (f.stress - OL_STRESS_MEAN), 0.0, 1.0);
}

// Patches of a lawn's own growth and, near, the grain of its leaves, mean 1; `fw` the pixel's
// span on the ground (m). INFERRED: the amounts, by eye on the software picture; the grain's
// 2 cm is a few leaf widths.
fn ol_variation(p: vec2<f32>, fw: f32) -> f32 {
    let a = (cs_noise2(cs_turn(p / 1.35, 1.29) + vec2<f32>(8.3, 2.5), 0x49a7u).x - 0.5) * (1.0 - smoothstep(0.32, 1.1, fw));
    let b = (cs_noise2(cs_turn(p / 4.2, 0.73) + vec2<f32>(5.1, 1.9), 0x62b5u).x - 0.5) * (1.0 - smoothstep(1.2, 4.5, fw));
    let c = (cs_noise2(cs_turn(p / 0.022, 0.67), 0x5ab3u).x - 0.5) * (1.0 - smoothstep(0.006, 0.022, fw));
    return 1.0 + 0.18 * a + 0.16 * b + 0.45 * c;
}

// A green leaf of this place: watered ground a little darker.
fn ol_green(f: CsField) -> vec3<f32> {
    return OL_GREEN * (1.06 - 0.12 * f.moisture);
}

// The grown turf's canopy albedo at a place: the mean over its green and straw leaves.
fn ol_turf(f: CsField, p: vec2<f32>, fw: f32, cure_base: f32) -> vec3<f32> {
    return mix(ol_green(f), OL_STRAW, ol_cure(f, cure_base)) * ol_variation(p, fw);
}

// The lawn's ground at a place: the turf, and soil where it is worn.
fn ol_ground_albedo(f: CsField, p: vec2<f32>, fw: f32, care: vec2<f32>) -> vec3<f32> {
    return mix(ol_turf(f, p, fw, care.x), cs_soil_albedo(f.moisture, 0.5), ol_open(f, care.y));
}

// The floor between the blades near the eye. `turf` is the whole canopy's mean and holds only
// where the blades are too fine to be told apart. Where they stand as single blades the ground
// between them is the 4K scan's: its soil and thatch where the scan has a gap, its light and
// dark everywhere. `scan` its albedo, w 1 + its open share (0: no scan here); `cavity` its
// occlusion, 0.74 in the mean. INFERRED: the distances (a 4 mm blade is a pixel wide at 5.5 m)
// and the amounts, by eye on Pioneer Park's shaded slope.
fn ol_floor(turf: vec3<f32>, scan: vec4<f32>, cavity: f32, d: f32) -> vec3<f32> {
    let near = select(0.0, 1.0 - smoothstep(6.0, 30.0, d), scan.w > 0.5);
    let gap = smoothstep(0.25, 0.75, scan.w - 1.0);
    let relief = clamp(1.0 + 1.5 * (cavity - 0.74), 0.5, 1.3);
    return mix(turf, mix(turf, scan.rgb, 0.85 * gap) * relief, near);
}

// One blade: straw where its draw `pick` (uniform 0-1) falls under the cured share, its own
// shade (`jitter`, uniform 0-1) round the mean, and drawn towards the soil in worn places.
fn ol_blade_albedo(f: CsField, p: vec2<f32>, pick: f32, jitter: f32, care: vec2<f32>) -> vec3<f32> {
    let leaf = select(ol_green(f), OL_STRAW, pick < ol_cure(f, care.x)) * ol_variation(p, 0.0) * mix(0.72, 1.28, jitter);
    return mix(leaf, ol_ground_albedo(f, p, 0.0, care), 0.6 * ol_open(f, care.y));
}

// Matte turf, straw more so (turf_sward.wgsl's far lawn).
fn ol_rough(cure: f32) -> f32 {
    return mix(0.86, 0.95, cure);
}

// Sun through the leaves towards a low sun, as a share of the sun's diffuse light per unit
// albedo (turf_sward.wgsl `ts_canopy_tint`: the leaf's transmitted over reflected light,
// 0.55 of it looking to the sun). `v` to the eye, `l` to the sun.
fn ol_trans(v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.55, 0.85, 0.3) * (0.55 * smoothstep(-0.2, 0.85, dot(-v, l)));
}

// Tufts wanted on a square metre at distance `d`: six to every 0.105 m cell near, then as
// 1 / d^2, so the tufts a pixel column holds stay.
fn ol_density(d: f32) -> f32 {
    let k = OL_NEAR_M / max(d, OL_NEAR_M);
    return OL_TUFTS_M2 * k * k;
}

// Tufts wanted in one cell of the near lattice (`near`) or of the far one: the near cells hand
// the lawn to the far cells over the rings' overlap, and the sum a square metre is `ol_density`.
fn ol_cell_count(near: bool, d: f32) -> f32 {
    let s = smoothstep(OL_R0_M.x, OL_R0_M.y, d);
    return ol_density(d) * select(s / OL_CELLS_M2.y, (1.0 - s) / OL_CELLS_M2.x, near);
}

// Tuft `k` of a cell that wants `count` of them: how much of it stands. `h` (uniform 0-1) is
// its own rank, so tufts leave one by one, over a fifth of a step each, and never in a ring.
fn ol_present(count: f32, k: f32, h: f32) -> f32 {
    return clamp((count - k - 0.8 * h) * 5.0, 0.0, 1.0);
}

// The share of a tuft's blades the clump draw keeps (its own rule, lawn_blades_clump_draw.wgsl).
fn ol_kept(d: f32) -> f32 {
    return clamp(pow(11.5 / max(d, 11.5), 0.78), 0.28, 1.0);
}

// A blade's half width: its own (`pick`, uniform 0-1: 4.4-8.8 mm wide) times the tufts and
// blades left out round it, never under the pixel floor the clump draw has, and never past
// three pixels of 1080 lines (INFERRED: under that its shape cannot be read).
fn ol_half_w(pick: f32, d: f32) -> f32 {
    let own = mix(0.0022, 0.0044, pick);
    return clamp(own * OL_TUFTS_M2 / (ol_density(d) * ol_kept(d)), d * 0.00070, max(own, d * 0.0015));
}

// x the sun's factor and y the sky's at height fraction `t` of a blade, mean 1 over the
// blades seen (lawn_blades_sward_light.wgsl; the turf's leaf area, FAO-56). Where the blades'
// heights are below a pixel or two the factors go to their mean. INFERRED (2-9 m): the software
// picture's means over its own pixels, which without this fell 8 to 18 % under the ground at
// 18-30 m.
fn ol_blade_light(t: f32, mu_view: f32, mu_sun: f32, height_m: f32, d: f32) -> vec2<f32> {
    return mix(gc_light(t, mu_view, mu_sun, OL_LAI_PER_M * height_m), vec2<f32>(1.0), smoothstep(2.0, 9.0, d));
}
