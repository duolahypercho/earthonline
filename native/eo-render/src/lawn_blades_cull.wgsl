// GPU-driven dual-ring near-field manicured lawn tuft placement & culling.
//
// World-snapped dual-ring grid around the camera:
//   - Ring 0 (0..18.2 m): dense 0.105 m pitch (~363 curved 3-segment blades/m^2)
//     for lush, touchable foreground grass cushions
//   - Ring 1 (14.5..44.0 m): 0.26 m pitch smoothly crossfading from Ring 0 and
//     dissolving seamlessly into the terrain's multi-octave grass cascade
//
// Triple-lock hardscape clearance + botanical collars:
//   1. Exact terrain chunk lookup (dynamic chunk_m / step_m supporting both
//      1.0x 64 m / 2 m and 1.25x 80 m / 2.5 m scales) + (1,0)-(0,1) triangle
//      interpolation requiring lawn weight >= 0.36 and slope normal.y >= 0.68.
//   2. Per-chunk 256 x 256 hardscape exclusion bitmask (walkways, curbs, courts,
//      playgrounds, buildings, draped picnic blankets) with 4-neighbor edge
//      detection so lush border grass softly frames walkways & blankets.
//   3. Curated park tree/palm moisture & trunk-base collar field (keeps blades
//      out of solid trunks while darkening & lifting the collar hugging each trunk).
//   4. Optional HZB level-0 root occlusion test for mid-range tufts (>= 18 m).

struct LbParams {
    planes: array<vec4<f32>, 6>,
    // xyz = camera eye
    cam: vec4<f32>,
    view_proj: mat4x4<f32>,
    // xy = chunk grid world origin (x0, z0), z = chunk size (m), w = vertex step (m)
    grid_origin: vec4<f32>,
    // x = grid_w, y = grid_h, z = max_visible, w = total_candidates
    grid_dims: vec4<u32>,
    // xy = ring 0 integer cell origin (as f32), z = pitch (m), w = side length (cells)
    ring0: vec4<f32>,
    // xy = ring 1 integer cell origin (as f32), z = pitch (m), w = side length (cells)
    ring1: vec4<f32>,
    // x = r0_fade_start, y = r0_max, z = r1_fade_start, w = r1_max
    radii: vec4<f32>,
    // (`--clump-sward`) x = lush layer, y = worn layer, z = mulch layer, w = resident ready (0/1)
    pbr_layers: vec4<i32>,
};

struct LbVert {
    y: f32,
    // bits 0..7 nx (snorm8), 8..15 canopy_moist (unorm8), 16..23 nz (snorm8), 24..31 lawn_w (unorm8)
    packed: u32,
};

const LB_MASK_SIDE: u32 = select(256u, 512u, LB_LAWN_PHOTOREAL);
const LB_MASK_SIDE_I: i32 = i32(LB_MASK_SIDE);
const LB_MASK_SIDE_F: f32 = f32(LB_MASK_SIDE);
const LB_MASK_WORDS: u32 = (LB_MASK_SIDE * LB_MASK_SIDE) / 32u;
const LB_OV_SIDE: u32 = 256u;
const LB_OV_SIDE_I: i32 = 256;
const LB_OV_SIDE_F: f32 = 256.0;
const LB_OV_HEADER_WORDS: u32 = 4u;
const LB_OV_SLOT_WORDS: u32 = 32772u;
const LB_WALL_SIDE: u32 = 128u;
const LB_WALL_SIDE_I: i32 = 128;
const LB_WALL_WORDS: u32 = 512u;

@group(0) @binding(0) var<uniform> lb: LbParams;
// Chunk IDs followed by each chunk's first tree index and one end sentinel.
@group(0) @binding(1) var<storage, read> lb_grid: array<u32>;
@group(0) @binding(2) var<storage, read> lb_verts: array<LbVert>;
@group(0) @binding(3) var<storage, read> lb_mask: array<u32>;
// DrawIndexedIndirectArgs: only the instance count at word 1 changes.
@group(0) @binding(4) var<storage, read_write> lb_args: array<atomic<u32>, 5>;
@group(0) @binding(5) var<storage, read_write> lb_tufts: array<LbTuft>;
// Park tree/palm positions: (wx, wz, trunk_r, canopy_r)
@group(0) @binding(6) var<storage, read> lb_trees: array<vec4<f32>>;
// Photoreal fine 0.25 m ground_overlay height/grass slots & coarse 0.50 m vertical-wall bitmask
@group(0) @binding(7) var<storage, read> lb_ov_slot: array<u32>;
@group(0) @binding(8) var<storage, read> lb_ov_data: array<u32>;
@group(0) @binding(9) var<storage, read> lb_wall_mask: array<u32>;
// sf:CLUMP_SWARD+
// Resident 4K CC0 albedo & RHM arrays bound for 1:1 PBR-to-3D grass volumetization.
@group(0) @binding(10) var lb_pbr_albedo: texture_2d_array<f32>;
@group(0) @binding(11) var lb_pbr_rhm: texture_2d_array<f32>;
@group(0) @binding(12) var lb_pbr_samp: sampler;

struct CsPbrSample {
    col: vec3<f32>,
    live: f32,
    broadleaf: f32,
    yellow: f32,
    grass_cover: f32,
    valid: f32,
};

fn cs_pbr_tap_cull(xz: vec2<f32>, layer: i32, tile_m: f32, off: f32, lod: f32) -> vec4<f32> {
    let uv1 = cs_pbr_oct_uv(xz, tile_m, off * 1.31, vec2<f32>(off * 0.37, off * 0.71));
    let uv2 = cs_pbr_oct_uv(xz, tile_m * 1.23, off * 1.31 + 0.68, vec2<f32>(off * 0.37 + 0.43, off * 0.71 + 0.29));
    let w = cs_pbr_blend_w(xz, tile_m, off);
    let a1 = textureSampleLevel(lb_pbr_albedo, lb_pbr_samp, uv1, layer, lod).rgb;
    let a2 = textureSampleLevel(lb_pbr_albedo, lb_pbr_samp, uv2, layer, lod).rgb;
    let r1 = textureSampleLevel(lb_pbr_rhm, lb_pbr_samp, uv1, layer, lod).x;
    let r2 = textureSampleLevel(lb_pbr_rhm, lb_pbr_samp, uv2, layer, lod).x;
    return vec4<f32>(mix(a1, a2, w), mix(r1, r2, w));
}

fn cs_sample_pbr_at(xz: vec2<f32>, f: CsField, lod: f32) -> CsPbrSample {
    if (lb.pbr_layers.w == 0 || lb.pbr_layers.x < 0 || lb.pbr_layers.y < 0) {
        return CsPbrSample(cs_live_albedo(f), 1.0, 0.0, f.stress * 0.30, 1.0, 0.0);
    }
    let far_mip = smoothstep(2.4, 4.5, lod);
    let vig_tint = mix(vec3<f32>(1.03, 0.99, 0.95), vec3<f32>(0.92, 1.04, 0.96), f.moisture);
    let mow_k = 0.97 + 0.06 * f.mow;
    let worn_w = cs_worn_weight(f);
    let t_lush = cs_pbr_tap_cull(xz, lb.pbr_layers.x, CS_PBR_TILE_M, 0.0, lod);
    let c_lush = cs_classify_pbr(t_lush.rgb, t_lush.w);
    var col = cs_calibrate_pbr(t_lush.rgb, c_lush, false, far_mip, vig_tint, worn_w) * mow_k;
    var live = c_lush.live;
    var broadleaf = c_lush.broadleaf;
    var yellow = c_lush.yellow;
    // Keep healthy lush lawns cohesive while letting every genuine soil pocket expose clean dirt
    // and keeping 100% of green, rounded-broadleaf, and yellow dry-grass patches covered in 3D foliage.
    let dirt_open = mix(0.42, 1.0, smoothstep(0.04, 0.36, worn_w));
    var cover = mix(1.0, c_lush.grass_cover, dirt_open);
    if (worn_w > 0.02) {
        let t_worn = cs_pbr_tap_cull(xz, lb.pbr_layers.y, CS_PBR_TILE_M, 1.7, lod);
        let c_worn = cs_classify_pbr(t_worn.rgb, t_worn.w);
        let w_col = cs_calibrate_pbr(t_worn.rgb, c_worn, true, far_mip, vig_tint, worn_w);
        col = mix(col, w_col, worn_w);
        live = mix(live, c_worn.live, worn_w);
        broadleaf = mix(broadleaf, c_worn.broadleaf, worn_w);
        yellow = mix(yellow, c_worn.yellow, worn_w);
        cover = mix(cover, c_worn.grass_cover, worn_w);
    }
    return CsPbrSample(col, live, broadleaf, yellow, cover, 1.0);
}
// sf:end

fn lb_pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn lb_hash_cell(cx: i32, cz: i32, salt: u32) -> f32 {
    let x = bitcast<u32>(cx);
    let z = bitcast<u32>(cz);
    let h = lb_pcg(x ^ lb_pcg(z ^ lb_pcg(salt)));
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

// Wear and bare earth match the ground in landmarks_surface.wgsl.
fn lb_lawn_wear(p: vec2<f32>) -> vec2<f32> {
    let w_rot = vec2<f32>(p.x * 0.8660254 - p.y * 0.5, p.x * 0.5 + p.y * 0.8660254);
    let warp = vec2<f32>(
        lb_noise2(w_rot / 2.1 + vec2<f32>(3.7, 11.3)),
        lb_noise2(w_rot / 2.1 + vec2<f32>(14.1, 5.9)),
    ) - 0.5;
    let pw = p + warp * 0.65;
    let r1 = vec2<f32>(pw.x * 0.7583619 - pw.y * 0.6518338, pw.x * 0.6518338 + pw.y * 0.7583619);
    let r2 = vec2<f32>(pw.x * -0.3516244 - pw.y * 0.9361412, pw.x * 0.9361412 + pw.y * -0.3516244);
    let n_mac = lb_noise2(r1 / 4.2 + vec2<f32>(4.2, 9.1));
    let n_mid = lb_noise2(r2 / 1.55 + vec2<f32>(12.7, 3.4));
    let n_fin = lb_noise2(pw / 0.56 + vec2<f32>(6.3, 15.8));
    let n_isl = lb_noise2(pw / 0.30 + vec2<f32>(19.4, 7.2));
    let f = n_mac * 0.22 + n_mid * 0.42 + n_fin * 0.24 + n_isl * 0.12;
    let thin_w = smoothstep(0.568, 0.720, f);
    let bare_w = smoothstep(0.680, 0.785, f);
    return vec2<f32>(thin_w, bare_w);
}

// (`--corridor-grass`) Organic meandering park foot-desire paths across wide SF lawns
// (Alamo Square, Golden Gate Park, Dolores Park): domain-warped coprime-wavelength ridged
// ribbons gated by a broad macro occupancy mask so soft worn trails meander naturally across
// portions of open lawns without ever repeating on a visible grid.
// Returns vec2(path_thin, path_core).
fn lb_desire_path(p: vec2<f32>) -> vec2<f32> {
    let mw = vec2<f32>(
        lb_noise2(lb_turn(p / 23.7, 0.41) + vec2<f32>(3.1, 17.4)),
        lb_noise2(lb_turn(p / 23.7, 1.98) + vec2<f32>(11.9, 6.2)),
    ) - 0.5;
    let pw = p + mw * 11.5;
    let r_a = lb_noise2(lb_turn(pw / 37.3, 0.62) + vec2<f32>(5.7, 14.3));
    let r_b = lb_noise2(lb_turn(pw / 61.7, 2.13) + vec2<f32>(19.2, 8.1));
    let ridge_a = 1.0 - abs(r_a * 2.0 - 1.0);
    let ridge_b = 1.0 - abs(r_b * 2.0 - 1.0);
    let ribbon = max(smoothstep(0.86, 0.985, ridge_a), smoothstep(0.88, 0.99, ridge_b) * 0.85);
    // Broad 43 m occupancy envelope keeps desire paths localized to natural lawn segments.
    let occ = smoothstep(0.46, 0.74, lb_noise2(lb_turn(p / 43.1, 1.17) + vec2<f32>(8.4, 21.7)));
    let edge_jag = 0.72 + 0.56 * lb_noise2(p / 1.45 + vec2<f32>(4.9, 12.1));
    let path_k = clamp(ribbon * occ * edge_jag, 0.0, 1.0);
    // Keep open park lawns & fog-irrigated Golden Gate Park fields lush without patchy-bald ridges
    // (~35% softer bare thinning across open parks, gentler still in GGP Polo Fields / meadows).
    let ggp_park = smoothstep(-2400.0, -2750.0, p.x) * smoothstep(250.0, 480.0, p.y) * (1.0 - smoothstep(1450.0, 1750.0, p.y));
    let thin_amp = mix(0.44, 0.28, ggp_park);
    let bare_amp = mix(0.26, 0.14, ggp_park);
    return vec2<f32>(smoothstep(0.22, 0.78, path_k) * thin_amp, smoothstep(0.54, 0.95, path_k) * bare_amp);
}

// Smoothly suppress open-hillside `bare_w` around Dolores Park foreground SW rim palm bases
// (`golden_park` & `golden_park_exact`; mirrored 1:1 in `landmarks_surface.wgsl`).
fn lb_rim_palm_bare_guard(p: vec2<f32>) -> f32 {
    if (p.x < -716.0 || p.x > -682.0 || p.y < 2084.0 || p.y > 2144.0) {
        return 1.0;
    }
    var rim_palms = array<vec2<f32>, 10>(
        vec2<f32>(-695.75, 2090.57), vec2<f32>(-696.94, 2096.90),
        vec2<f32>(-700.38, 2102.83), vec2<f32>(-696.20, 2104.18),
        vec2<f32>(-695.74, 2109.58), vec2<f32>(-701.39, 2111.92),
        vec2<f32>(-708.26, 2112.38), vec2<f32>(-704.46, 2114.50),
        vec2<f32>(-692.69, 2126.44), vec2<f32>(-691.86, 2131.18),
    );
    var d_min = 100.0;
    for (var i = 0u; i < 10u; i = i + 1u) {
        d_min = min(d_min, distance(p, rim_palms[i]));
    }
    return smoothstep(3.2, 6.2, d_min);
}

// sf:NATURAL_GRASS+
// A compute invocation owns one cell. Its blades and nearby sub-tufts
// share the same broad growth state, with independent seed variation.
var<private> lb_growth: GrassField;
// sf:end
// Evaluate the root fields after reserving a visible slot, once for all
// four blades. The fragment shader still samples at its own world point.
fn lb_make_tuft(pos_h: vec4<f32>, packed: u32, lush: f32, scale: f32, seed: f32) -> LbTuft {
    var t: LbTuft;
    t.pos_h = pos_h;
    t.norm_xz = packed;
    t.lush_ring = lush;
    t.w_scale = scale;
    t.seed = seed;
    let p = pos_h.xz;
    let q = lb_warp(p);
// sf:NATURAL_GRASS-
    let dry_f = lb_field(q, 21.0, 6.0);
    t.dry_k = smoothstep(0.66, 0.88, dry_f);
    t.straw_f = lb_field(q, 6.5, 6.0);
// sf:end
// sf:NATURAL_GRASS+
    let g = lb_growth;
    let cure = clamp(0.58 * (1.0 - g.moisture) + 0.39 * g.wear + 0.12 * seed - 0.18 * clamp(lush, 0.0, 1.0), 0.0, 1.0);
    // A constant integer per triangle. Leave mantissa headroom for the
    // perspective interpolator and round at the pixel before unpacking.
    let rgb = vec3<u32>(round(grass_tint(g) * 20.0));
    t.pigment = rgb.x | (rgb.y << 5u) | (rgb.z << 10u) | (u32(round(cure * 31.0)) << 15u);
    t.growth = pack4x8unorm(vec4<f32>(g.grain, g.mow, g.clump));
// sf:end
    if (LB_LAWN_PHOTOREAL) {
        t.clover_p = smoothstep(0.58, 0.80, lb_field(q, 4.8, 2.0));
        let p4 = unpack4x8snorm(packed);
        let ny = sqrt(max(1.0 - dot(p4.xy, p4.xy), 0.01));
        let n_terr = normalize(vec3<f32>(p4.x, ny, p4.y));
        let is_wall_foot = lush > 1.5;
        let flush_edge_w = select(clamp(length(p4.zw), 0.0, 1.0), 0.0, is_wall_foot);
        var wear_thin = 0.0;
        var wear_bare = 0.0;
        let w_slope_g = smoothstep(0.76, 0.93, n_terr.y) * select(1.0, 0.0, is_wall_foot);
        if (w_slope_g > 0.01 && !lb_is_median(p)) {
            let rw = lb_lawn_wear(p);
            let palm_g = lb_rim_palm_bare_guard(p);
            let seam_n = lb_noise2(p / 0.85 + vec2<f32>(7.3, 4.1)) * 0.60
                + lb_noise2(p / 0.32 + vec2<f32>(13.5, 2.9)) * 0.40;
            let seam_k = smoothstep(0.28, 0.78, seam_n) * smoothstep(0.04, 0.45, flush_edge_w);
            var dp = vec2<f32>(0.0);
            if (LB_CORRIDOR_GRASS) {
                dp = lb_desire_path(p);
            }
            wear_thin = clamp(rw.x * w_slope_g + seam_k * 0.55 * w_slope_g + dp.x * w_slope_g * 0.72, 0.0, 1.0);
            wear_bare = clamp(rw.y * w_slope_g * palm_g + seam_k * 0.28 * w_slope_g * palm_g + dp.y * w_slope_g * palm_g * 0.65, 0.0, 1.0);
        }
        t.wear = vec2<f32>(wear_thin, wear_bare);
        let cw = vec2<f32>(
            lb_noise2(p / 0.65 + vec2<f32>(3.7, 8.2)),
            lb_noise2(p / 0.65 + vec2<f32>(9.1, 2.5)),
        ) - 0.5;
        let p_warp = p + cw * 0.10;
        let tc_id = floor(p_warp / 0.19);
        let tc_j = vec2<f32>(lb_hash2(tc_id + vec2<f32>(1.3, 7.1)), lb_hash2(tc_id + vec2<f32>(5.9, 2.4)));
        let tc_center = (tc_id + 0.18 + 0.64 * tc_j) * 0.19;
        t.to_crown = tc_center - p_warp;
        t.dan_col = smoothstep(0.688, 0.840, lb_noise2(p / 5.2 + vec2<f32>(1.9, 8.3)) * 0.52 + lb_noise2(p / 1.15 + vec2<f32>(9.4, 2.7)) * 0.48);
        t.dai_col = smoothstep(0.670, 0.830, lb_noise2(p / 5.6 + vec2<f32>(13.2, 4.1)) * 0.52 + lb_noise2(p / 1.25 + vec2<f32>(5.1, 11.6)) * 0.48);
        t.weed_col = smoothstep(0.60, 0.82, lb_noise2(p / 3.8 + vec2<f32>(6.4, 14.2)) * 0.50 + lb_noise2(p / 1.10 + vec2<f32>(2.3, 9.7)) * 0.50);
        t.stalk_col = smoothstep(0.62, 0.84, lb_noise2(p / 4.4 + vec2<f32>(11.8, 3.6)) * 0.54 + lb_noise2(p / 1.30 + vec2<f32>(7.2, 12.1)) * 0.46);
        t.leaf_drift = smoothstep(0.24, 0.78, lb_noise2(p / 1.45 + vec2<f32>(5.7, 9.3)));
    }
// sf:NATURAL_GRASS+
    t.wear = max(t.wear, vec2<f32>(g.wear, g.soil) * (1.0 - 0.55 * clamp(lush, 0.0, 1.0)));
// sf:end
// sf:CLUMP_SWARD+
    let cs = cs_field(p);
    t.wear = vec2<f32>(cs.thin, cs.bare);
    t.dan_col = cs.moisture;
    t.dai_col = cs.stress;
    t.weed_col = cs.weed;
    t.stalk_col = cs.clump;
    t.leaf_drift = cs.mow;
    t.clover_p = atan2(cs.grain.y, cs.grain.x);
    let csw = vec2<f32>(
        lb_noise2(p / 0.58 + vec2<f32>(3.7, 8.2)),
        lb_noise2(p / 0.58 + vec2<f32>(9.1, 2.5)),
    ) - 0.5;
    let p_csw = p + csw * 0.085;
    let ctc_id = floor(p_csw / 0.155);
    let ctc_j = vec2<f32>(lb_hash2(ctc_id + vec2<f32>(1.3, 7.1)), lb_hash2(ctc_id + vec2<f32>(5.9, 2.4)));
    let ctc_center = (ctc_id + 0.16 + 0.68 * ctc_j) * 0.155;
    t.to_crown = ctc_center - p_csw;
    let pbr_lod = mix(1.4, 3.6, smoothstep(7.0, 26.0, distance(pos_h.xyz, lb.cam.xyz)));
    let pbr_s = cs_sample_pbr_at(p, cs, pbr_lod);
    lb_pack_pbr(&t, pbr_s.col, pbr_s.yellow, pbr_s.grass_cover, pbr_s.broadleaf, pbr_s.valid);
// sf:end
    return t;
}

fn lb_unpack_snorm8(b: u32) -> f32 {
    let s = bitcast<i32>((b & 0xffu) << 24u) >> 24;
    return clamp(f32(s) * (1.0 / 127.0), -1.0, 1.0);
}

fn lb_unpack_vert(v: LbVert) -> vec4<f32> {
    let nx = lb_unpack_snorm8(v.packed);
    let moist = f32((v.packed >> 8u) & 0xffu) * (1.0 / 255.0);
    let nz = lb_unpack_snorm8(v.packed >> 16u);
    let lw = f32((v.packed >> 24u) & 0xffu) * (1.0 / 255.0);
    return vec4<f32>(nx, moist, nz, lw);
}

fn lb_mask_bit(chunk: u32, ix: i32, iz: i32) -> bool {
    if (ix < 0 || iz < 0 || ix >= LB_MASK_SIDE_I || iz >= LB_MASK_SIDE_I) {
        return false;
    }
    let bit = u32(iz) * LB_MASK_SIDE + u32(ix);
    return (lb_mask[chunk * LB_MASK_WORDS + (bit >> 5u)] & (1u << (bit & 31u))) != 0u;
}

fn lb_wall_bit(chunk: u32, ix: i32, iz: i32) -> bool {
    if (ix < 0 || iz < 0 || ix >= LB_WALL_SIDE_I || iz >= LB_WALL_SIDE_I) {
        return false;
    }
    let bit = u32(iz) * LB_WALL_SIDE + u32(ix);
    return (lb_wall_mask[chunk * LB_WALL_WORDS + (bit >> 5u)] & (1u << (bit & 31u))) != 0u;
}

// Sample packed 256x256 `ground_overlay` slot cell: returns vec3(valid, is_grass, world_y).
fn lb_ov_sample(slot: u32, ox: i32, oz: i32) -> vec3<f32> {
    if (ox < 0 || oz < 0 || ox >= LB_OV_SIDE_I || oz >= LB_OV_SIDE_I) {
        return vec3<f32>(0.0);
    }
    let base_idx = slot * LB_OV_SLOT_WORDS;
    let base_y = bitcast<f32>(lb_ov_data[base_idx]);
    let cell = u32(oz) * LB_OV_SIDE + u32(ox);
    let word = lb_ov_data[base_idx + LB_OV_HEADER_WORDS + (cell >> 1u)];
    let raw = select((word >> 16u) & 0xffffu, word & 0xffffu, (cell & 1u) == 0u);
    if ((raw & 1u) == 0u) {
        return vec3<f32>(0.0);
    }
    let q = bitcast<i32>(raw << 16u) >> 18;
    let grass = select(0.0, 1.0, (raw & 2u) != 0u);
    return vec3<f32>(1.0, grass, base_y + f32(q) * 0.004);
}

// Bilinearly sample fine `ground_overlay` slot at chunk-local coords `local`: returns vec3(valid, ov_grass, ov_y).
fn lb_ov_height(slot: u32, local: vec2<f32>, chunk_m: f32) -> vec3<f32> {
    let oc = local * (LB_OV_SIDE_F / chunk_m) - vec2<f32>(0.5);
    let ox0 = i32(floor(oc.x));
    let oz0 = i32(floor(oc.y));
    let fu = clamp(oc.x - f32(ox0), 0.0, 1.0);
    let fv = clamp(oc.y - f32(oz0), 0.0, 1.0);
    let s00 = lb_ov_sample(slot, ox0, oz0);
    let s10 = lb_ov_sample(slot, ox0 + 1, oz0);
    let s01 = lb_ov_sample(slot, ox0, oz0 + 1);
    let s11 = lb_ov_sample(slot, ox0 + 1, oz0 + 1);
    let w00 = (1.0 - fu) * (1.0 - fv) * s00.x;
    let w10 = fu * (1.0 - fv) * s10.x;
    let w01 = (1.0 - fu) * fv * s01.x;
    let w11 = fu * fv * s11.x;
    let w_sum = w00 + w10 + w01 + w11;
    if (w_sum <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let ov_y = (s00.z * w00 + s10.z * w10 + s01.z * w01 + s11.z * w11) / w_sum;
    let ov_g = max(max(s00.y, s10.y), max(s01.y, s11.y));
    return vec3<f32>(1.0, ov_g, ov_y);
}

fn lb_in_frustum(c: vec3<f32>, r: f32) -> bool {
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = lb.planes[p];
        let l = length(pl.xyz);
        if (l > 1e-12 && dot(pl.xyz, c) + pl.w < -r * l) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let tid = id.x;
    if (tid >= lb.grid_dims.w) {
        return;
    }

    let side0 = u32(lb.ring0.w);
    let n0 = side0 * side0;
    let is_ring0 = tid < n0;

    var wx_i: i32;
    var wz_i: i32;
    var pitch: f32;
    var ring_salt: u32;
    if (is_ring0) {
        let ix = tid % side0;
        let iz = tid / side0;
        wx_i = i32(lb.ring0.x) + i32(ix);
        wz_i = i32(lb.ring0.y) + i32(iz);
        pitch = lb.ring0.z;
        ring_salt = 0x13579bdfu;
    } else {
        let k = tid - n0;
        let side1 = u32(lb.ring1.w);
        let ix = k % side1;
        let iz = k / side1;
        wx_i = i32(lb.ring1.x) + i32(ix);
        wz_i = i32(lb.ring1.y) + i32(iz);
        pitch = lb.ring1.z;
        ring_salt = 0x2468ace1u;
    }

    let h0 = lb_hash_cell(wx_i, wz_i, ring_salt);
    let h1 = lb_hash_cell(wx_i, wz_i, ring_salt ^ 0x9e3779b9u);
    let h2 = lb_hash_cell(wx_i, wz_i, ring_salt ^ 0x85ebca6bu);
    let h3 = lb_hash_cell(wx_i, wz_i, ring_salt ^ 0xc2b2ae35u);

    let wx = (f32(wx_i) + 0.08 + 0.84 * h0) * pitch;
    let wz = (f32(wz_i) + 0.08 + 0.84 * h1) * pitch;

    // Quick horizontal radial rejection before touching terrain chunk buffers.
    let dx_cam = wx - lb.cam.x;
    let dz_cam = wz - lb.cam.z;
    let dist_xz = sqrt(dx_cam * dx_cam + dz_cam * dz_cam);
    if (is_ring0) {
        if (dist_xz > lb.radii.y) {
            return;
        }
    } else {
        if (dist_xz < lb.radii.x - 2.0 || dist_xz > lb.radii.w) {
            return;
        }
    }

    // Sparse lawn chunk lookup (dynamic chunk_m: 64 m at 1.0x or 80 m at 1.25x).
    let chunk_m = lb.grid_origin.z;
    let rel = vec2<f32>(wx, wz) - lb.grid_origin.xy;
    let cx_i = i32(floor(rel.x / chunk_m));
    let cz_i = i32(floor(rel.y / chunk_m));
    if (cx_i < 0 || cz_i < 0 || u32(cx_i) >= lb.grid_dims.x || u32(cz_i) >= lb.grid_dims.y) {
        return;
    }
    let chunk = lb_grid[u32(cz_i) * lb.grid_dims.x + u32(cx_i)];
    if (chunk == 0xffffffffu) {
        return;
    }

    // Lock 2: Per-chunk hardscape & picnic-blanket exclusion bitmask (256^2 default; 512^2 photoreal).
    let local = rel - vec2<f32>(f32(cx_i), f32(cz_i)) * chunk_m;
    let mask_scale = LB_MASK_SIDE_F / chunk_m;
    let mx = min(u32(max(local.x, 0.0) * mask_scale), LB_MASK_SIDE - 1u);
    let mz = min(u32(max(local.y, 0.0) * mask_scale), LB_MASK_SIDE - 1u);
    if (lb_mask_bit(chunk, i32(mx), i32(mz))) {
        return;
    }

    // Lock 1: exact (1,0)-(0,1) terrain triangle interpolation.
    let step_m = lb.grid_origin.w;
    let gf = local / step_m;
    let gx = min(u32(max(floor(gf.x), 0.0)), 31u);
    let gz = min(u32(max(floor(gf.y), 0.0)), 31u);
    let u = clamp(gf.x - f32(gx), 0.0, 1.0);
    let v = clamp(gf.y - f32(gz), 0.0, 1.0);

    let vbase = chunk * 1089u + gz * 33u + gx;
    let v00 = lb_verts[vbase];
    let v10 = lb_verts[vbase + 1u];
    let v01 = lb_verts[vbase + 33u];
    let v11 = lb_verts[vbase + 34u];

    let d00 = lb_unpack_vert(v00);
    let d10 = lb_unpack_vert(v10);
    let d01 = lb_unpack_vert(v01);
    let d11 = lb_unpack_vert(v11);

    var y: f32;
    var nv: vec4<f32>;
    if (u + v <= 1.0) {
        let w00 = 1.0 - u - v;
        y = v00.y * w00 + v10.y * u + v01.y * v;
        nv = d00 * w00 + d10 * u + d01 * v;
    } else {
        let w11 = u + v - 1.0;
        let w10 = 1.0 - v;
        let w01 = 1.0 - u;
        y = v11.y * w11 + v10.y * w10 + v01.y * w01;
        nv = d11 * w11 + d10 * w10 + d01 * w01;
    }

    var lawn_w = nv.w;
    var ov_grass = 0.0;
    let imx = i32(mx);
    let imz = i32(mz);
    var e_vec = vec2<f32>(0.0);
    var e_hits = 0.0;
    var hits_r1 = 0.0;
    var hits_r3 = 0.0;
    var ov_slot = 0xffffffffu;
    if (LB_LAWN_PHOTOREAL) {
        // Exact sub-2 m `ground_overlay` height & slope reconstruction (0.25 m cell) so narrow
        // sloped median shoulders (`shadow_curb`) & curb aprons never bury blades beneath a 2 m chord.
        ov_slot = lb_ov_slot[chunk];
        if (ov_slot != 0xffffffffu) {
            let ov_step = chunk_m / LB_OV_SIDE_F;
            let ov_h = lb_ov_height(ov_slot, local, chunk_m);
            if (ov_h.x > 0.5) {
                let ov_y = ov_h.z;
                ov_grass = ov_h.y;
                if (ov_y > y + 0.002) {
                    let y_base = y;
                    y = ov_y;
                    // Recompute local slope normal from valid fine overlay cells when raised onto a sloped bank.
                    if (ov_y > y_base + 0.015) {
                        let cx_ov = i32(floor(local.x * (LB_OV_SIDE_F / chunk_m)));
                        let cz_ov = i32(floor(local.y * (LB_OV_SIDE_F / chunk_m)));
                        let sc = lb_ov_sample(ov_slot, cx_ov, cz_ov);
                        let sxm = lb_ov_sample(ov_slot, cx_ov - 1, cz_ov);
                        let sxp = lb_ov_sample(ov_slot, cx_ov + 1, cz_ov);
                        let szm = lb_ov_sample(ov_slot, cx_ov, cz_ov - 1);
                        let szp = lb_ov_sample(ov_slot, cx_ov, cz_ov + 1);
                        var dxy = 0.0;
                        var dzy = 0.0;
                        var has_grad = false;
                        if (sxm.x > 0.5 && sxp.x > 0.5) {
                            dxy = (sxp.z - sxm.z) / (2.0 * ov_step);
                            has_grad = true;
                        } else if (sc.x > 0.5 && sxp.x > 0.5) {
                            dxy = (sxp.z - sc.z) / ov_step;
                            has_grad = true;
                        } else if (sc.x > 0.5 && sxm.x > 0.5) {
                            dxy = (sc.z - sxm.z) / ov_step;
                            has_grad = true;
                        }
                        if (szm.x > 0.5 && szp.x > 0.5) {
                            dzy = (szp.z - szm.z) / (2.0 * ov_step);
                            has_grad = true;
                        } else if (sc.x > 0.5 && szp.x > 0.5) {
                            dzy = (szp.z - sc.z) / ov_step;
                            has_grad = true;
                        } else if (sc.x > 0.5 && szm.x > 0.5) {
                            dzy = (sc.z - szm.z) / ov_step;
                            has_grad = true;
                        }
                        if (has_grad) {
                            let grad_lim = select(1.2, 1.9, LB_CORRIDOR_GRASS);
                            let gn = normalize(vec3<f32>(-clamp(dxy, -grad_lim, grad_lim), 1.0, -clamp(dzy, -grad_lim, grad_lim)));
                            nv.x = gn.x;
                            nv.z = gn.z;
                        }
                    }
                }
                if (ov_grass > 0.5) {
                    lawn_w = max(lawn_w, 0.88);
                }
            }
        }
        // Compute 8-neighbor + 4-neighbor blocked-hardscape direction vector early so mapped park
        // lawn borders meeting sidewalks, curbs & retaining walls never lose `lawn_w` across a 2 m cell.
        if (lb_mask_bit(chunk, imx - 1, imz))     { e_vec = e_vec + vec2<f32>(-1.0, 0.0); hits_r1 = hits_r1 + 1.0; }
        if (lb_mask_bit(chunk, imx + 1, imz))     { e_vec = e_vec + vec2<f32>( 1.0, 0.0); hits_r1 = hits_r1 + 1.0; }
        if (lb_mask_bit(chunk, imx, imz - 1))     { e_vec = e_vec + vec2<f32>(0.0, -1.0); hits_r1 = hits_r1 + 1.0; }
        if (lb_mask_bit(chunk, imx, imz + 1))     { e_vec = e_vec + vec2<f32>(0.0,  1.0); hits_r1 = hits_r1 + 1.0; }
        if (lb_mask_bit(chunk, imx - 1, imz - 1)) { e_vec = e_vec + vec2<f32>(-0.5, -0.5); hits_r1 = hits_r1 + 0.7071; }
        if (lb_mask_bit(chunk, imx + 1, imz - 1)) { e_vec = e_vec + vec2<f32>( 0.5, -0.5); hits_r1 = hits_r1 + 0.7071; }
        if (lb_mask_bit(chunk, imx - 1, imz + 1)) { e_vec = e_vec + vec2<f32>(-0.5,  0.5); hits_r1 = hits_r1 + 0.7071; }
        if (lb_mask_bit(chunk, imx + 1, imz + 1)) { e_vec = e_vec + vec2<f32>( 0.5,  0.5); hits_r1 = hits_r1 + 0.7071; }
        e_hits = hits_r1;
        if (lb_mask_bit(chunk, imx - 2, imz)) { e_vec = e_vec + vec2<f32>(-0.38, 0.0); e_hits = e_hits + 0.38; }
        if (lb_mask_bit(chunk, imx + 2, imz)) { e_vec = e_vec + vec2<f32>( 0.38, 0.0); e_hits = e_hits + 0.38; }
        if (lb_mask_bit(chunk, imx, imz - 2)) { e_vec = e_vec + vec2<f32>(0.0, -0.38); e_hits = e_hits + 0.38; }
        if (lb_mask_bit(chunk, imx, imz + 2)) { e_vec = e_vec + vec2<f32>(0.0,  0.38); e_hits = e_hits + 0.38; }
        // Radius-3 (~0.38-0.45 m) mask check detects the foot-trafficked sidewalk/walkway border band.
        if (lb_mask_bit(chunk, imx - 3, imz)) { hits_r3 = hits_r3 + 1.0; }
        if (lb_mask_bit(chunk, imx + 3, imz)) { hits_r3 = hits_r3 + 1.0; }
        if (lb_mask_bit(chunk, imx, imz - 3)) { hits_r3 = hits_r3 + 1.0; }
        if (lb_mask_bit(chunk, imx, imz + 3)) { hits_r3 = hits_r3 + 1.0; }
        let max_cell_lw = max(max(d00.w, d10.w), max(d01.w, d11.w));
        if (e_hits > 0.0 && max_cell_lw >= 0.45 && (lawn_w >= 0.03 || ov_grass > 0.5)) {
            lawn_w = max(lawn_w, max_cell_lw * 0.92);
        }
    }
    let min_lawn_w = select(0.36, 0.18, LB_LAWN_PHOTOREAL);
    if (lawn_w < min_lawn_w) {
        return;
    }
    var ny2 = 1.0 - nv.x * nv.x - nv.z * nv.z;
    // Relax sloped-shoulder culling under LB_LAWN_PHOTOREAL (ny >= 0.42), and under
    // LB_CORRIDOR_GRASS relax further to ny >= 0.29 so steep Russian Hill / Telegraph Hill bluffs stay carpeted.
    let min_ny2 = select(select(0.4624, 0.1764, LB_LAWN_PHOTOREAL), 0.0841, LB_CORRIDOR_GRASS);
    if (LB_LAWN_PHOTOREAL && ov_grass > 0.5 && ny2 < min_ny2) {
        let h_len = max(length(vec2<f32>(nv.x, nv.z)), 1e-4);
        nv.x = nv.x * (0.85 / h_len);
        nv.z = nv.z * (0.85 / h_len);
        ny2 = 1.0 - nv.x * nv.x - nv.z * nv.z;
    }
    if (ny2 < min_ny2) {
        return;
    }
    let n = normalize(vec3<f32>(nv.x, sqrt(ny2), nv.z));

    let root = vec3<f32>(wx, y, wz);
    let dist = distance(root, lb.cam.xyz);

    // Dual-ring radial crossfade & far stochastic thinning.
    let cg_hill = select(0.0, smoothstep(0.96, 0.72, n.y), LB_CORRIDOR_GRASS);
    var ring_fade: f32;
    var thin_w_mul = 1.0;
    if (is_ring0) {
        if (dist > lb.radii.y) {
            return;
        }
        if (LB_LAWN_PHOTOREAL && dist > 11.0) {
            let r0_keep = mix(mix(1.0, 0.68, smoothstep(11.0, lb.radii.y, dist)), 1.0, cg_hill);
            if (h2 > r0_keep) {
                return;
            }
            thin_w_mul = 1.0 / sqrt(r0_keep);
        }
        ring_fade = 1.0 - smoothstep(lb.radii.x, lb.radii.y, dist);
    } else {
        if (dist < lb.radii.x || dist > lb.radii.w) {
            return;
        }
        let base_keep = select(
            mix(1.0, 0.32, smoothstep(26.0, lb.radii.w, dist)),
            mix(0.84, 0.20, smoothstep(18.0, lb.radii.w, dist)),
            LB_LAWN_PHOTOREAL,
        );
        // Steep face-on SF hillsides (Russian Hill, Telegraph Hill bluff) need denser mid-range
        // coverage so 18-34 m slopes never look like sparse confetti dots.
        let keep_prob = mix(base_keep, mix(1.0, 0.62, smoothstep(18.0, lb.radii.w, dist)), cg_hill);
        if (h2 > keep_prob) {
            return;
        }
        if (LB_LAWN_PHOTOREAL) {
            thin_w_mul = clamp(1.0 / sqrt(max(keep_prob, 0.25)), 1.0, 1.38);
        }
        let enter = smoothstep(lb.radii.x, lb.radii.y, dist);
        let exit = 1.0 - smoothstep(lb.radii.z, lb.radii.w, dist);
        ring_fade = enter * exit;
    }
    if (ring_fade < 0.05) {
        return;
    }

    // Frustum culling with conservative tuft radius.
    if (!lb_in_frustum(root + vec3<f32>(0.0, 0.12, 0.0), 0.36)) {
        return;
    }

    // Lock 4: HZB level-0 root occlusion test for mid-range tufts (>= 18 m).
    // Near tufts (< 18 m, or < 28 m on steep corridor hillsides) rely on the exact static +
    // streamed street hardscape bitmask so convex/steep hills never clip against half-res HZB depth.
    let hzb_min_d = select(18.0, mix(18.0, 28.0, cg_hill), LB_CORRIDOR_GRASS);
    if (dist >= hzb_min_d && lb_hzb_blocked(root, dist)) {
        return;
    }

    // Lock 3: Darker lush moisture rings & organic palm/tree root mulch collars.
    let canopy_moist = clamp(nv.y, 0.0, 1.0);
    var lush_ring = canopy_moist * 0.46;
    var h_boost = 1.0 + canopy_moist * 0.14;
    var mulch_h_mul = 1.0;
    var mulch_sum = 0.0;
    var trunk_clear = 10.0;
    let check_trees = canopy_moist > 0.01 || (LB_LAWN_PHOTOREAL && (canopy_moist > 0.003 || dist < 18.0));
    if (check_trees) {
        let range_base = lb.grid_dims.x * lb.grid_dims.y + chunk;
        let end = lb_grid[range_base + 1u];
        for (var ti = lb_grid[range_base]; ti < end; ti = ti + 1u) {
            let tr = lb_trees[ti];
            let dx_t = wx - tr.x;
            let dz_t = wz - tr.y;
            let reach = tr.w + 2.0;
            if (abs(dx_t) > reach || abs(dz_t) > reach) {
                continue;
            }
            let d = length(vec2<f32>(dx_t, dz_t));
            if (LB_LAWN_PHOTOREAL && tr.w >= 2.4) {
                let ang_t = atan2(dz_t, dx_t);
                let c_ang = lb_noise2(vec2<f32>(cos(ang_t), sin(ang_t)) * 1.9 + vec2<f32>(tr.x * 0.37, tr.y * 0.53));
                let c_loc = lb_noise2(vec2<f32>(wx, wz) / 0.34 + vec2<f32>(3.1, 7.7));
                let collar_n = c_ang * 0.62 + c_loc * 0.38;
                let is_median_palm = tr.x > -588.0 && tr.x < -556.0 && tr.y > 1845.0 && tr.y < 2175.0;
                if (is_median_palm) {
                    // Expanded organic lobed ~0.85–1.18 m palm/tree root mulch collar (merging naturally
                    // across twin Dolores St median palms) + feathered thinning out to ~1.55 m.
                    let bare_r = max(tr.z * 2.25, 0.96) * mix(0.84, 1.22, collar_n);
                    let feather_r = bare_r + mix(0.32, 0.50, collar_n);
                    if (d < bare_r) {
                        return;
                    }
                    trunk_clear = min(trunk_clear, d - bare_r);
                    if (d < feather_r) {
                        let cw = 1.0 - smoothstep(bare_r * 0.82, feather_r, d);
                        mulch_sum = mulch_sum + cw;
                        let t_ring = clamp((d - bare_r) / max(feather_r - bare_r, 0.05), 0.0, 1.0);
                        mulch_h_mul = min(mulch_h_mul, mix(0.36, 1.0, t_ring));
                        lush_ring = max(lush_ring, (1.0 - t_ring) * 0.44);
                    }
                    if (d < tr.w + 1.8) {
                        let drip = 1.0 - smoothstep(feather_r, tr.w + 1.8, d);
                        lush_ring = max(lush_ring, 0.46 * drip);
                        h_boost = max(h_boost, 1.0 + 0.14 * drip * smoothstep(bare_r, feather_r + 0.30, d));
                    }
                } else {
                    // Open sunlit hillside palms/trees: keep bare clearance tight to the solid trunk
                    // flare so grass blades feather organically right up to the trunk with no hard disc.
                    let bare_r = tr.z * mix(0.92, 1.14, collar_n);
                    let feather_r = bare_r + mix(0.26, 0.44, collar_n);
                    if (d < bare_r) {
                        return;
                    }
                    trunk_clear = min(trunk_clear, d - bare_r);
                    if (d < feather_r) {
                        let cw = (1.0 - smoothstep(bare_r * 0.85, feather_r, d)) * 0.46;
                        mulch_sum = mulch_sum + cw;
                        let t_ring = clamp((d - bare_r) / max(feather_r - bare_r, 0.05), 0.0, 1.0);
                        mulch_h_mul = min(mulch_h_mul, mix(0.58, 1.0, t_ring));
                        lush_ring = max(lush_ring, (1.0 - t_ring) * 0.22);
                    }
                    if (d < tr.w + 1.8) {
                        let drip = 1.0 - smoothstep(feather_r, tr.w + 1.8, d);
                        lush_ring = max(lush_ring, 0.30 * drip);
                        h_boost = max(h_boost, 1.0 + 0.12 * drip * smoothstep(bare_r, feather_r + 0.25, d));
                    }
                }
            } else {
                if (d < tr.z * 0.88) {
                    return;
                }
                trunk_clear = min(trunk_clear, d - tr.z * 0.88);
                if (d < tr.w + 1.8) {
                    let collar = 1.0 - smoothstep(tr.z * 0.90, tr.z + 1.45, d);
                    let drip = 1.0 - smoothstep(tr.z + 0.5, tr.w + 1.8, d);
                    lush_ring = max(lush_ring, max(0.50 + 0.50 * collar, 0.52 * drip));
                    h_boost = max(h_boost, 1.0 + 0.28 * collar);
                }
            }
        }
        if (LB_LAWN_PHOTOREAL && mulch_sum > 0.04) {
            if (mulch_sum >= 0.85) {
                return;
            }
            let keep_ring = smoothstep(0.0, 0.88, clamp(1.0 - mulch_sum, 0.0, 1.0));
            if (h2 > keep_ring) {
                return;
            }
            mulch_h_mul = min(mulch_h_mul, mix(0.34, 1.0, clamp(1.0 - mulch_sum, 0.0, 1.0)));
        }
    }

    // Organic feathered border grass: flush concrete edges (`!wall_nearby`) get irregular bold
    // overhanging clumps reaching 10-18 cm across flush sidewalks/walkways/curbs; vertical
    // retaining walls (`wall_nearby`, 0..25 cm band) sprout taller, darker unmowed wall-foot
    // grass tufts hugging the weathered wall base without poking through concrete.
    var near_edge = false;
    var flush_edge = false;
    var wall_foot = false;
    var wall_k = 0.0;
    var edge_clump_k = 0.0;
    var edge_lean = vec2<f32>(0.0);
    if (LB_LAWN_PHOTOREAL) {
        near_edge = hits_r1 > 0.0;
        let e_len = length(e_vec);
        if (e_hits > 0.1 && e_len > 0.05) {
            let e_dir = e_vec / e_len;
            let wmx = imx / 4;
            let wmz = imz / 4;
            let e_step2 = vec2<i32>(i32(round(e_dir.x * 2.0)), i32(round(e_dir.y * 2.0)));
            let e_step4 = vec2<i32>(i32(round(e_dir.x * 4.0)), i32(round(e_dir.y * 4.0)));
            let t_step2 = vec2<i32>(-e_step2.y, e_step2.x);
            let wall_nearby = lb_wall_bit(chunk, wmx, wmz)
                || lb_wall_bit(chunk, (imx + e_step2.x) / 4, (imz + e_step2.y) / 4)
                || lb_wall_bit(chunk, (imx + e_step4.x) / 4, (imz + e_step4.y) / 4)
                || lb_wall_bit(chunk, (imx + e_step2.x + t_step2.x) / 4, (imz + e_step2.y + t_step2.y) / 4)
                || lb_wall_bit(chunk, (imx + e_step2.x - t_step2.x) / 4, (imz + e_step2.y - t_step2.y) / 4);
            // Low-frequency organic clump noise (0.48 m + 1.35 m) breaks straight edges into
            // irregular natural rhythmic clumps (zero straight ruler line, zero uniform comb).
            let b_clump = lb_noise2(vec2<f32>(wx, wz) / 0.48 + vec2<f32>(5.3, 1.9)) * 0.56
                + lb_noise2(vec2<f32>(wx, wz) / 1.35 + vec2<f32>(11.2, 7.4)) * 0.44;
            let clump_k = smoothstep(0.20, 0.74, b_clump);
            edge_clump_k = clump_k;
            let direct_edge = smoothstep(0.22, 1.05, e_hits);
            let wall_edge = smoothstep(0.16, 0.85, e_hits);
            if (wall_nearby) {
                // Vertical retaining wall / building foot (0..25 cm band): taller, darker unmowed
                // tufts hugging the wall base; pass wall-ward direction scaled by `wall_k`.
                wall_foot = true;
                wall_k = wall_edge * mix(0.45, 1.0, clump_k);
                edge_lean = e_dir * wall_k;
// sf:CLUMP_SWARD-
                let wall_h = mix(1.30, select(2.02, 2.18, LB_CORRIDOR_GRASS), clump_k) * mix(0.92, 1.18, h3);
// sf:end
// sf:CLUMP_SWARD+
                let wall_h = mix(1.12, 1.54, clump_k) * mix(0.92, 1.16, h3);
// sf:end
                h_boost = max(h_boost, mix(1.0, wall_h, wall_edge));
                lush_ring = max(lush_ring, mix(0.55, 0.96, clump_k) * wall_edge);
            } else {
                // Flush sidewalk / walkway / curb lip.
                flush_edge = true;
                edge_lean = e_dir * (direct_edge * mix(0.46, 1.0, clump_k));
// sf:CLUMP_SWARD-
                let edge_h = mix(1.20, 1.76, clump_k) * mix(0.92, 1.18, h3);
// sf:end
// sf:CLUMP_SWARD+
                // Mown curb trim: subtle organic irregular rim tufts without spiky overhangs.
                let edge_h = mix(0.90, 1.24, clump_k) * mix(0.92, 1.14, h3);
// sf:end
                h_boost = max(h_boost, mix(1.0, edge_h, direct_edge));
                lush_ring = max(lush_ring, mix(0.20, 0.42, clump_k) * direct_edge);
            }
        }
    } else {
        near_edge = lb_mask_bit(chunk, imx - 1, imz)
            || lb_mask_bit(chunk, imx + 1, imz)
            || lb_mask_bit(chunk, imx, imz - 1)
            || lb_mask_bit(chunk, imx, imz + 1);
        if (near_edge) {
            h_boost = max(h_boost, mix(1.08, 1.26, h3));
            lush_ring = max(lush_ring, 0.26);
        }
    }

    // Shared world-space aged lawn wear & concentrated sidewalk-seam wear under `LB_LAWN_PHOTOREAL`:
    // open hillside keeps only ~3-4% subtle soft-edged worn dirt/thatch pockets + ~17-22% organic
    // density variation (zero muddy craters, suppressed around foreground palm bases and strictly
    // zero across `is_median` so `shadow_curb` keeps lush velvety foreground density); foot-traffic
    // wear concentrates along flush sidewalk/walkway seams (`0..0.45 m`) while preserving bold
    // overhanging lip clumps.
    var wear_keep = 1.0;
    var wear_h_mul = 1.0;
    var near_stub_k = 0.0;
    var wear_bare_cull = 0.0;
// sf:CLUMP_SWARD-
    if (LB_LAWN_PHOTOREAL) {
        let slope_guard = smoothstep(0.76, 0.93, n.y);
        let curb_guard = select(1.0, 0.0, ov_grass > 0.5 && (near_edge || n.y < 0.92));
        let wall_guard = select(1.0, 0.0, wall_foot);
        let base_guard = slope_guard * curb_guard * wall_guard;
        let is_median = wx > -588.0 && wx < -556.0 && wz > 1845.0 && wz < 2175.0;
        if (base_guard > 0.01 && !is_median) {
            let p_w = vec2<f32>(wx, wz);
            let raw_wear = lb_lawn_wear(p_w);
            let palm_guard = lb_rim_palm_bare_guard(p_w) * smoothstep(0.5, 2.8, trunk_clear);
            // Concentrated organic foot-traffic wear along flush sidewalk/walkway seams (`0..0.45 m`),
            // excluding retaining-wall vicinity and protecting bold overhanging concrete-lip clumps.
            var seam_wear_k = 0.0;
            if (flush_edge || hits_r3 > 0.0) {
                let wmx = imx / 4;
                let wmz = imz / 4;
                let seam_wall = lb_wall_bit(chunk, wmx, wmz)
                    || lb_wall_bit(chunk, wmx - 1, wmz)
                    || lb_wall_bit(chunk, wmx + 1, wmz)
                    || lb_wall_bit(chunk, wmx, wmz - 1)
                    || lb_wall_bit(chunk, wmx, wmz + 1);
                if (!seam_wall) {
                    let seam_prox = select(0.58, 1.0, flush_edge);
                    let seam_n = lb_noise2(p_w / 0.85 + vec2<f32>(7.3, 4.1)) * 0.60
                        + lb_noise2(p_w / 0.32 + vec2<f32>(13.5, 2.9)) * 0.40;
                    let seam_pocket = smoothstep(0.28, 0.78, seam_n);
                    let lip_tuft_keep = select(0.0, smoothstep(0.32, 0.70, edge_clump_k) * 0.85, hits_r1 > 0.0);
                    seam_wear_k = seam_prox * seam_pocket * (1.0 - lip_tuft_keep);
                }
            }
            var dp_c = vec2<f32>(0.0);
            if (LB_CORRIDOR_GRASS) {
                dp_c = lb_desire_path(p_w);
            }
            let thin_w = clamp(raw_wear.x * base_guard + seam_wear_k * 0.62 * base_guard + dp_c.x * base_guard * 0.72, 0.0, 1.0);
            let bare_w = clamp(raw_wear.y * base_guard * palm_guard + seam_wear_k * 0.34 * base_guard * palm_guard + dp_c.y * base_guard * palm_guard * 0.65, 0.0, 1.0);
            wear_bare_cull = bare_w;
            near_stub_k = 1.0 - smoothstep(4.0, 9.5, dist);
            let bare_floor = mix(0.18, 0.42, near_stub_k);
            let thin_floor = mix(0.62, 0.68, near_stub_k);
            wear_keep = mix(mix(1.0, thin_floor, thin_w), bare_floor, bare_w);
            let h_wear = lb_hash_cell(wx_i, wz_i, ring_salt ^ 0x517cc1b7u);
            if (h_wear > wear_keep) {
                return;
            }
            wear_h_mul = mix(1.0, 0.76, thin_w) * mix(1.0, mix(0.60, 0.40, near_stub_k), bare_w);
        }
    }
// sf:end
// sf:CLUMP_SWARD+
    var cs_w_root = cs_field(vec2<f32>(wx, wz));
    var cs_pbr_shelter = 0.0;
    var cs_pbr_active = false;
    {
        // Direct 1:1 4K PBR volumetization matching `cs_apply_ground`:
        // wherever the 4K PBR carries green grass, rounded broadleaf weeds, OR yellow dry grass
        // (even inside worn pockets!), guarantee full 3D foliage right on top; only clear blades
        // off genuine bare-dirt texels (`grass_cover < 0.14`) so there is zero double-culling.
        let cs_w = cs_w_root;
        let cs_shelter = clamp(max(lush_ring, max(wall_k, edge_clump_k * 0.45)), 0.0, 1.0);
        cs_pbr_shelter = cs_shelter;
        near_stub_k = 1.0 - smoothstep(4.0, 10.0, dist);
        let pbr_lod0 = mix(1.4, 3.6, smoothstep(7.0, 26.0, dist));
        let pbr0 = cs_sample_pbr_at(vec2<f32>(wx, wz), cs_w, pbr_lod0);
        cs_pbr_active = pbr0.valid > 0.5;
        let pbr_near = 1.0 - smoothstep(15.0, 32.0, dist) * 0.55;
        let pbr_keep = mix(smoothstep(0.10, 0.42, pbr0.grass_cover), 1.0, 0.40 * cs_shelter);
        // When 4K PBR is active up close, let the 4K PBR itself drive survival & bare gaps (no
        // double-thinning on grass islands inside worn zones); blend smoothly at far mip distances.
        wear_keep = mix(cs_keep_prob(cs_w, cs_shelter), pbr_keep, pbr0.valid * pbr_near);
        wear_bare_cull = select(cs_w.bare * (1.0 - 0.65 * cs_shelter), 0.0, cs_pbr_active && dist < 16.0);
        let h_wear = lb_hash_cell(wx_i, wz_i, ring_salt ^ 0x517cc1b7u);
        if (h_wear > wear_keep) {
            return;
        }
        let pbr_h = mix(0.62, 1.14, smoothstep(0.14, 0.72, pbr0.grass_cover));
        let macro_h = clamp(0.86 + 0.16 * cs_w.moisture + 0.12 * cs_w.clump - 0.10 * cs_w.thin, 0.68, 1.18);
        wear_h_mul = select(cs_height_mul(cs_w, cs_shelter), macro_h * pbr_h, cs_pbr_active);
    }
// sf:end

// sf:NATURAL_GRASS+
    // After terrain, paving, tree and visibility tests. This extra stable
    // rank only removes roots; it cannot add grass outside the mapped lawn.
    lb_growth = grass_field(root.xz);
    let shelter = clamp(max(max(lush_ring, cg_hill * 0.85), max(wall_k, edge_clump_k)), 0.0, 1.0);
    let rank = lb_hash_cell(wx_i, wz_i, ring_salt ^ 0xe7037ed1u);
    if (rank > grass_keep(lb_growth, shelter)) {
        return;
    }
    wear_h_mul *= grass_height(lb_growth, shelter);
// sf:end
    if (LB_CORRIDOR_GRASS) {
        // Citywide non-tiling natural blade clustering across BOTH flat SF parks (Alamo Square,
        // Golden Gate Park, Dolores Park) and steep coastal hillside verges: coprime rotated
        // multi-scale growth waves break uniform lawn cadence from standing eye-level while
        // steep slopes get extra coastal clump height contrast.
        let p_cg = vec2<f32>(wx, wz);
        let mac_vig = lb_noise2(lb_turn(p_cg / 23.3, 0.53) + vec2<f32>(7.1, 13.4)) * 0.55
            + lb_noise2(lb_turn(p_cg / 57.1, 1.87) + vec2<f32>(16.3, 4.9)) * 0.45;
        let tuft_wav = lb_noise2(lb_turn(p_cg / 3.7, 0.92) + vec2<f32>(2.9, 8.7)) * 0.56
            + lb_noise2(lb_turn(p_cg / 1.15, 2.34) + vec2<f32>(14.1, 5.3)) * 0.44;
        // Shorter sun-stressed dry turf vs taller lush irrigated clumps on open park lawns.
        let park_h_mul = mix(0.80, 1.24, smoothstep(0.20, 0.82, mac_vig * 0.58 + tuft_wav * 0.42));
        h_boost = h_boost * park_h_mul;

        let hill_slope = smoothstep(0.985, 0.74, n.y);
        if (hill_slope > 0.01) {
            let hill_clump = lb_noise2(p_cg / 1.45 + vec2<f32>(4.7, 9.2)) * 0.58
                + lb_noise2(p_cg / 0.44 + vec2<f32>(12.3, 2.8)) * 0.42;
            let ring_lift = select(1.08, 1.38, !is_ring0);
            h_boost = h_boost * mix(1.0, mix(1.06, 1.76, hill_clump) * ring_lift, hill_slope);
        }
    }
    // Living manicured park grass height (6..16 cm across open/trampled/lush/border zones),
    // tapering smoothly at lawn margins and across ring crossfades.
    let edge_k = select(
        smoothstep(0.36, 0.72, lawn_w),
        select(smoothstep(0.18, 0.48, lawn_w), smoothstep(0.14, 0.30, lawn_w), near_edge),
        LB_LAWN_PHOTOREAL,
    );
// sf:CLUMP_SWARD-
    let base_h = mix(0.068, 0.132, h3) * h_boost * mulch_h_mul * wear_h_mul;
    let h = base_h * edge_k * ring_fade;
    if (h < 0.015) {
        return;
    }
// sf:end
// sf:CLUMP_SWARD+
    // Lush manicured park turf height (6.6..11.6 cm open; rises gently along sheltered collars/walls).
    let base_h = mix(0.066, 0.116, h3) * h_boost * mulch_h_mul * wear_h_mul;
    let h = base_h * edge_k * ring_fade;
    if (h < 0.014) {
        return;
    }
// sf:end

    // Anti-aliased width compensation with distance to prevent sub-pixel TAA shimmer.
    let w_scale = select(
        (1.0 + 0.044 * max(dist - 5.0, 0.0)) * mix(1.0, 1.24, cg_hill),
        (1.28 + 0.048 * max(dist - 14.0, 0.0)) * mix(1.0, 1.40, cg_hill),
        !is_ring0,
    ) * thin_w_mul;

    let packed_n = select(
        pack2x16snorm(vec2<f32>(n.x, n.z)),
        pack4x8snorm(vec4<f32>(n.x, n.z, edge_lean.x, edge_lean.y)),
        LB_LAWN_PHOTOREAL,
    );
    let out_lush = select(lush_ring, 2.0 + clamp(wall_k, 0.05, 1.0), LB_LAWN_PHOTOREAL && wall_foot && wall_k > 0.04);

    let edge_rich = flush_edge || wall_foot;
    let sub_max_d = max(select(11.8, select(16.2, 17.5, flush_edge), edge_rich), mix(11.8, 17.6, cg_hill));
    if (LB_LAWN_PHOTOREAL && is_ring0 && dist < sub_max_d && trunk_clear > 0.08) {
        // Near-field lush canopy fill (0..11.8 m): up to 6 world-locked R2-stratified tufts per
        // 0.105 m cell (~2,177 blades/m^2 in lush clumps at 0..4 m), modulated by a smooth organic
        // clump field so ~15-22% natural inter-tuft soil & thatch crevices remain visible, with
        // staggered per-cell jittered distance fades for a completely seamless near-to-mid transition.
        let p_xz = vec2<f32>(wx, wz);
// sf:CLUMP_SWARD-
        let cw = vec2<f32>(
            lb_noise2(p_xz / 0.72 + vec2<f32>(2.3, 6.7)),
            lb_noise2(p_xz / 0.72 + vec2<f32>(8.9, 1.4)),
        ) - 0.5;
        let pw = p_xz + cw * 0.18;
        let clump_f = lb_noise2(pw / 0.24 + vec2<f32>(4.1, 9.3)) * 0.62
            + lb_noise2(pw / 0.58 + vec2<f32>(11.7, 3.2)) * 0.38;
        let in_gap = clump_f < 0.33;
        let in_deep_gap = clump_f < 0.22;
// sf:end
// sf:CLUMP_SWARD+
        // When 4K PBR is active, let the exact 4K PBR grass-cover mask carve gaps per sub-tuft
        // rather than punching procedural holes over real 4K grass, broadleaf, or yellow patches.
        let clump_f = cs_clump_height(p_xz);
        let in_gap = !cs_pbr_active && clump_f < 0.24 && cs_w_root.thin > 0.25;
        let in_deep_gap = !cs_pbr_active && clump_f < 0.14 && cs_w_root.thin > 0.40;
// sf:end

        // Per-sub-tuft staggered fade ranges (start, end) with cell-hash jitter so no ring forms.
        let j_dist = (h1 - 0.5) * 1.1;
        var sub_pos: array<vec3<f32>, 5>;
        var sub_h: array<f32, 5>;
        var sub_seed: array<f32, 5>;
        var extra_n = 0u;
        let inv_ny = 1.0 / max(n.y, select(0.35, 0.29, LB_CORRIDOR_GRASS));
        let skip_hill_gap = LB_CORRIDOR_GRASS && cg_hill > 0.18;
        for (var k = 1u; k <= 5u; k = k + 1u) {
            if (!near_edge && !wall_foot && !skip_hill_gap && in_deep_gap && k >= 2u) {
                continue;
            }
            if (!near_edge && !wall_foot && !skip_hill_gap && in_gap && k >= 3u) {
                continue;
            }
            var f0 = 8.0;
            var f1 = 11.4;
            switch k {
                case 1u: { f0 = 8.0; f1 = 11.4; }
                case 2u: { f0 = 6.2; f1 = 9.2; }
                case 3u: { f0 = 4.6; f1 = 7.2; }
                case 4u: { f0 = 3.2; f1 = 5.4; }
                default: { f0 = 2.0; f1 = 4.2; }
            }
            if (flush_edge && k <= 4u) {
                f0 = f0 + 4.4;
                f1 = f1 + 4.8;
            } else if (wall_foot && k <= 3u) {
                f0 = f0 + 3.2;
                f1 = f1 + 3.6;
            } else if (cg_hill > 0.15 && k <= 4u) {
                f0 = f0 + 5.2 * cg_hill;
                f1 = f1 + 5.6 * cg_hill;
            }
            let sub_fade = 1.0 - smoothstep(f0 + j_dist, f1 + j_dist, dist);
            if (sub_fade < 0.08) {
                continue;
            }
            let sh0 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x9e3779b9u * (k + 2u)));
            let sh1 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x85ebca6bu * (k + 3u)));
            let sh2 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0xc2b2ae35u * (k + 5u)));
            let sh3 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x27d4eb2fu * (k + 7u)));
            if (wear_bare_cull > 0.18) {
                // Reserve aggressive near-field sub-tuft thinning strictly for genuine bare pockets (`bare_w > 0.18`).
                let bare_sub_t = smoothstep(0.18, 0.65, wear_bare_cull);
                let sub_wear_keep = mix(
                    1.0,
                    clamp(wear_keep * mix(1.02, 0.90, near_stub_k) - mix(0.12, 0.16, near_stub_k) * f32(k), 0.0, 1.0),
                    bare_sub_t,
                );
                let sh_wear = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x517cc1b7u * (k + 1u)));
                if (sh_wear > sub_wear_keep) {
                    continue;
                }
            } else if (wear_keep < 0.98) {
                // Gentle smooth proportional thinning in softly thinned pockets (zero abrupt cliff).
                let sh_wear = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x517cc1b7u * (k + 1u)));
                if (sh_wear > mix(1.0, wear_keep, 0.55)) {
                    continue;
                }
            }
            // R2 plastic-constant stratified blue-noise spacing within the 0.105 m cell.
            let cu = fract(h0 + f32(k) * 0.75487766 + (sh0 - 0.5) * 0.22);
            let cv = fract(h1 + f32(k) * 0.56984029 + (sh1 - 0.5) * 0.22);
            let sx = (f32(wx_i) + 0.05 + 0.90 * cu) * pitch;
            let sz = (f32(wz_i) + 0.05 + 0.90 * cv) * pitch;
            var sy = y - (n.x * (sx - wx) + n.z * (sz - wz)) * inv_ny;
            if (near_edge || wall_foot || (LB_CORRIDOR_GRASS && cg_hill > 0.15)) {
                let s_loc = vec2<f32>(sx, sz) - lb.grid_origin.xy - vec2<f32>(f32(cx_i), f32(cz_i)) * chunk_m;
                let smx = i32(floor(s_loc.x * mask_scale));
                let smz = i32(floor(s_loc.y * mask_scale));
                if (smx < 0 || smz < 0 || smx >= LB_MASK_SIDE_I || smz >= LB_MASK_SIDE_I || lb_mask_bit(chunk, smx, smz)) {
                    continue;
                }
                if (LB_CORRIDOR_GRASS && cg_hill > 0.15 && ov_slot != 0xffffffffu) {
                    let s_ov = lb_ov_height(ov_slot, s_loc, chunk_m);
                    if (s_ov.x > 0.5 && s_ov.z > sy + 0.004) {
                        sy = s_ov.z;
                    }
                }
            }
// sf:CLUMP_SWARD-
            let sh = mix(0.068, 0.132, sh3) * h_boost * mulch_h_mul * wear_h_mul * edge_k * ring_fade * sqrt(sub_fade);
            if (sh < 0.015) {
                continue;
            }
// sf:end
// sf:CLUMP_SWARD+
            var sub_pbr_h = 1.0;
            {
                let spbr = cs_sample_pbr_at(vec2<f32>(sx, sz), cs_w_root, 1.4);
                if (spbr.valid > 0.5) {
                    let sub_pbr_keep = mix(smoothstep(0.12, 0.44, spbr.grass_cover), 1.0, 0.35 * cs_pbr_shelter);
                    let sh_pbr = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x632be59bu * (k + 1u)));
                    if (sh_pbr > sub_pbr_keep) {
                        continue;
                    }
                    sub_pbr_h = mix(0.62, 1.15, smoothstep(0.14, 0.72, spbr.grass_cover));
                }
            }
            let sh = mix(0.062, 0.112, sh3) * h_boost * mulch_h_mul * wear_h_mul * sub_pbr_h * edge_k * ring_fade * sqrt(sub_fade);
            if (sh < 0.014) {
                continue;
            }
// sf:end
            sub_pos[extra_n] = vec3<f32>(sx, sy, sz);
            sub_h[extra_n] = sh;
            sub_seed[extra_n] = sh2;
            extra_n = extra_n + 1u;
        }
        let emit_n = 1u + extra_n;
        if (atomicLoad(&lb_args[1]) >= lb.grid_dims.z) {
            return;
        }
        let base_slot = atomicAdd(&lb_args[1], emit_n);
        if (base_slot >= lb.grid_dims.z) {
            atomicMin(&lb_args[1], lb.grid_dims.z);
            return;
        }
        lb_tufts[base_slot] = lb_make_tuft(vec4<f32>(root, h), packed_n, out_lush, w_scale, h2);
        for (var e = 0u; e < extra_n; e = e + 1u) {
            let s = base_slot + 1u + e;
            if (s >= lb.grid_dims.z) {
                atomicMin(&lb_args[1], lb.grid_dims.z);
                break;
            }
            lb_tufts[s] = lb_make_tuft(vec4<f32>(sub_pos[e], sub_h[e]), packed_n, out_lush, w_scale, sub_seed[e]);
        }
        return;
    }

    // (`--corridor-grass`) Mid-range face-on steep hillside canopy fill (16..40 m in ring1):
    // adds 3 R2-stratified sub-tufts per 0.26 m cell on steep Russian Hill / Telegraph Hill
    // slopes so face-on hills stay continuously carpeted instead of showing sparse wisps.
    if (LB_CORRIDOR_GRASS && LB_LAWN_PHOTOREAL && !is_ring0 && cg_hill > 0.16 && dist < 40.0 && trunk_clear > 0.08) {
        let hill_fade = (1.0 - smoothstep(30.0, 40.0, dist)) * smoothstep(0.16, 0.55, cg_hill);
        if (hill_fade > 0.08) {
            var r1_pos: array<vec3<f32>, 3>;
            var r1_h: array<f32, 3>;
            var r1_seed: array<f32, 3>;
            var r1_n = 0u;
            let inv_ny1 = 1.0 / max(n.y, 0.29);
            for (var k = 1u; k <= 3u; k = k + 1u) {
                let sh0 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x9e3779b9u * (k + 6u)));
                let sh1 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x85ebca6bu * (k + 7u)));
                let sh2 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0xc2b2ae35u * (k + 9u)));
                let sh3 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x27d4eb2fu * (k + 11u)));
                let cu = fract(h0 + f32(k) * 0.75487766 + (sh0 - 0.5) * 0.20);
                let cv = fract(h1 + f32(k) * 0.56984029 + (sh1 - 0.5) * 0.20);
                let sx = (f32(wx_i) + 0.06 + 0.88 * cu) * pitch;
                let sz = (f32(wz_i) + 0.06 + 0.88 * cv) * pitch;
                let s_loc = vec2<f32>(sx, sz) - lb.grid_origin.xy - vec2<f32>(f32(cx_i), f32(cz_i)) * chunk_m;
                let smx = i32(floor(s_loc.x * mask_scale));
                let smz = i32(floor(s_loc.y * mask_scale));
                if (smx < 0 || smz < 0 || smx >= LB_MASK_SIDE_I || smz >= LB_MASK_SIDE_I || lb_mask_bit(chunk, smx, smz)) {
                    continue;
                }
                var sy = y - (n.x * (sx - wx) + n.z * (sz - wz)) * inv_ny1;
                if (ov_slot != 0xffffffffu) {
                    let s_ov = lb_ov_height(ov_slot, s_loc, chunk_m);
                    if (s_ov.x > 0.5 && s_ov.z > sy + 0.004) {
                        sy = s_ov.z;
                    }
                }
                let sh = mix(0.078, 0.148, sh3) * h_boost * mulch_h_mul * wear_h_mul * edge_k * ring_fade * sqrt(hill_fade);
                if (sh < 0.018) {
                    continue;
                }
                r1_pos[r1_n] = vec3<f32>(sx, sy, sz);
                r1_h[r1_n] = sh;
                r1_seed[r1_n] = sh2;
                r1_n = r1_n + 1u;
            }
            if (r1_n > 0u) {
                let emit_n = 1u + r1_n;
                if (atomicLoad(&lb_args[1]) >= lb.grid_dims.z) {
                    return;
                }
                let base_slot = atomicAdd(&lb_args[1], emit_n);
                if (base_slot >= lb.grid_dims.z) {
                    atomicMin(&lb_args[1], lb.grid_dims.z);
                    return;
                }
                lb_tufts[base_slot] = lb_make_tuft(vec4<f32>(root, h), packed_n, out_lush, w_scale, h2);
                for (var e = 0u; e < r1_n; e = e + 1u) {
                    let s = base_slot + 1u + e;
                    if (s >= lb.grid_dims.z) {
                        atomicMin(&lb_args[1], lb.grid_dims.z);
                        break;
                    }
                    lb_tufts[s] = lb_make_tuft(vec4<f32>(r1_pos[e], r1_h[e]), packed_n, out_lush, w_scale, r1_seed[e]);
                }
                return;
            }
        }
    }

    if (atomicLoad(&lb_args[1]) >= lb.grid_dims.z) {
        return;
    }
    let slot = atomicAdd(&lb_args[1], 1u);
    if (slot >= lb.grid_dims.z) {
        atomicMin(&lb_args[1], lb.grid_dims.z);
        return;
    }
    lb_tufts[slot] = lb_make_tuft(
        vec4<f32>(root, h),
        packed_n,
        out_lush,
        w_scale,
        h2,
    );
}
