// ReSTIR DI / MegaLights-style stochastic many-light shadowing (`--restir-di`, restir_di.rs):
// Half-resolution 4-stage compute pipeline over `RtScene`'s unified `rt_local_lights` buffer:
//   1. `restir_initial`   — Workgroup-shared 8x8 tile AABB light culling (`var<workgroup>`, up to
//                           64 lights/tile): exact RIS over all tile lights when `<= 16`, `M = 16`
//                           tile-culled RIS when `17..64`, clamped fallback on overflow, + 1
//                           hardware RT shadow ray with normal-offset + slope bias.
//   2. `restir_temporal`  — Reprojected temporal reservoir reuse via `prev_vp`, disocclusion
//                           rejection (`rel_depth > 0.05` or `dot(n, prev_n) < 0.85`), history
//                           clamp `M <= 20`, and unbiased MIS weighting.
//   3. `restir_spatial`   — Spatial reservoir reuse with 3 R2/blue-noise disk neighbors
//                           (`radius = 12..16 px`) rejecting depth/normal edges, plus final
//                           physically-based shadowed local-light irradiance (`Rgba16Float`).
//   4. `restir_bilateral` — Fast 3x3 edge-preserving bilateral pass with 3x3 neighborhood
//                           firefly clamp smoothing residual 1-spp noise.
//
// Prepended by `rt_scene::module_source(&pass)`, which supplies:
//   @group(0) @binding(0)  look: Look
//   @group(0) @binding(1)  rt_acc: acceleration_structure
//   @group(0) @binding(15) rt_water: RtWaterParams
//   @group(0) @binding(16) rt_local_lights: array<RtLocalLight>
//   @group(0) @binding(17) rt_local_count: array<u32>

struct DiReservoir {
    light_idx: u32,
    weight_sum: f32,
    m: u32,
    w: f32,
    p_hat: f32,
    light_pos_x: f32,
    light_pos_y: f32,
    light_pos_z: f32,
};

struct RestirUniform {
    cur_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    // xyz = camera world position (m), w = 1.0 when previous history is valid else 0.0
    cam_pos_valid: vec4<f32>,
    // xy = half-res size, zw = full-res size
    size: vec4<u32>,
    // x = frame_idx, y = M_init (8), z = max_temporal_m (20), w = spatial_neighbors (3)
    params: vec4<u32>,
    // x = spatial_radius_px (14.0), y = depth_rel_tol (0.05), z = normal_dot_min (0.85), w = normal_bias_m (0.025)
    tuning: vec4<f32>,
};

const RDI_INVALID_LIGHT: u32 = 0xFFFFFFFFu;
// Only the fresh no-history pass writes these exactly representable
// intermediate alpha values. Legacy confidence is always in [0,1].
const RDI_FRESH_EMPTY: f32 = -1.0;
const RDI_FRESH_SUPPORTED: f32 = -2.0;
const RDI_SURF_NONE: f32 = -1.0;
const RDI_TILE_MAX_LIGHTS: u32 = 64u;
const RDI_TILE_EXACT_MAX: u32 = 16u;
const RDI_TILE_STOCHASTIC_M: u32 = 16u;
const RDI_OVERFLOW_W_CLAMP: f32 = 24.0;

// Workgroup-shared tile AABB and culled light list for `restir_initial` (8x8 = 64 threads).
var<workgroup> rdi_tile_min: array<vec3<f32>, 64>;
var<workgroup> rdi_tile_max: array<vec3<f32>, 64>;
var<workgroup> rdi_tile_lights: array<u32, 64>;
var<workgroup> rdi_tile_count: atomic<u32>;
// (light_list.rs `ranked`) a tile's candidates by their light at its middle, in half stops
var<workgroup> rdi_tile_hist: array<atomic<u32>, 64>;
var<workgroup> rdi_tile_cut: u32;
// the cut bin's own light in 32 steps, and the first step left out: a whole half stop dropped at
// once left neighbouring tiles with different lamps, drawn as square blocks
var<workgroup> rdi_tile_sub: array<atomic<u32>, 32>;
var<workgroup> rdi_tile_sub_cut: u32;

fn rdi_tile_step(li: RtLocalLight, mid: vec3<f32>) -> u32 {
    let d = li.pos - mid;
    let e = li.intensity / (dot(d, d) + 1.0);
    return min(u32(fract(clamp((16.0 - log2(max(e, 1e-9))) * 2.0, 0.0, 63.0)) * 32.0), 31u);
}

fn rdi_tile_bin(li: RtLocalLight, mid: vec3<f32>) -> u32 {
    let d = li.pos - mid;
    let e = li.intensity / (dot(d, d) + 1.0);
    return u32(clamp((16.0 - log2(max(e, 1e-9))) * 2.0, 0.0, 63.0));
}

// Group 1: per-frame inputs (uniform + full-res G-buffer & depth).
@group(1) @binding(0) var<uniform> rdi: RestirUniform;
@group(1) @binding(1) var rdi_depth: texture_depth_2d;
@group(1) @binding(2) var rdi_gb_a: texture_2d<f32>;
@group(1) @binding(3) var rdi_gb_b: texture_2d<f32>;
@group(1) @binding(4) var rdi_gb_n: texture_2d<f32>;

// Group 2: per-stage targets (unique binding slots; each pipeline binds only what it reads/writes).
@group(2) @binding(0) var<storage, read> rdi_res_in_a: array<DiReservoir>;
@group(2) @binding(1) var<storage, read> rdi_res_in_b: array<DiReservoir>;
@group(2) @binding(2) var<storage, read_write> rdi_res_out: array<DiReservoir>;
@group(2) @binding(3) var rdi_surf_cur: texture_2d<f32>;
@group(2) @binding(4) var rdi_surf_prev: texture_2d<f32>;
@group(2) @binding(5) var rdi_surf_out: texture_storage_2d<rgba32float, write>;
@group(2) @binding(6) var rdi_rad_in: texture_2d<f32>;
@group(2) @binding(7) var rdi_rad_out: texture_storage_2d<rgba16float, write>;

// ---------------------------------------------------------------------------
// Helpers: RNG, reservoir constructors, depth unprojection, physical light PDF
// ---------------------------------------------------------------------------

fn rdi_empty_reservoir() -> DiReservoir {
    return DiReservoir(RDI_INVALID_LIGHT, 0.0, 0u, 0.0, 0.0, 0.0, 0.0, 0.0);
}

fn rdi_seed(px: vec2<u32>, frame: u32, salt: u32) -> u32 {
    return rt_pcg(px.x ^ rt_pcg(px.y ^ rt_pcg(frame * 1664525u + salt * 1013904223u)));
}

fn rdi_next_u32(rng: ptr<function, u32>) -> u32 {
    let v = rt_pcg(*rng);
    *rng = v;
    return v;
}

fn rdi_next_f32(rng: ptr<function, u32>) -> f32 {
    return f32(rdi_next_u32(rng) >> 8u) * (1.0 / 16777216.0);
}

fn rdi_flat_idx(hp: vec2<u32>) -> u32 {
    return hp.y * rdi.size.x + hp.x;
}

fn rdi_light_count() -> u32 {
    let max_l = min(u32(rt_water.lights.z + 0.5), 1024u);
    // (`lights_out`, true_sources.rs) no listed lamp: the reservoirs find none and empty
    return select(min(rt_local_count[0], max_l), 0u, look.sources.x > 0.5);
}

// rdi:ordered-begin
// Slots in both compact gathers are assigned by atomic append. Every DI
// reservoir therefore uses a canonical rank in this variant, never a raw slot.
// Other lighting passes still see the original frame list.
// Keep the rank witness prefix byte-compatible with the original allocation.
struct RdiRankRecord {
    payload: array<u32, 15>,
    // 0 retired, 1 unrestricted, or the exact bits of a storey cutoff.
    domain: u32,
    matches_previous: u32,
}
struct RdiOrderData {
    permutation: array<u32, 1024>,
    history: array<RdiRankRecord, 1024>,
}
@group(1) @binding(5) var<storage, read_write> rdi_indices: RdiOrderData;
var<workgroup> rdi_ordered_tile: array<u32, 64>;

// Preserve the first 15 ABI words as the canonical rank key. Atlas slots
// can move freely, but a changed floor must invalidate the prior sample.
fn rdi_history_domain(pad: f32) -> u32 {
    return select(1u, bitcast<u32>(pad), pad < -500.);
}

fn rdi_after_x_less(i: u32, j: u32) -> bool {
    let a = rt_local_lights[i];
    let b = rt_local_lights[j];
    let a0 = bitcast<vec3<u32>>(vec3<f32>(a.pos.yz, a.intensity));
    let b0 = bitcast<vec3<u32>>(vec3<f32>(b.pos.yz, b.intensity));
    for (var k = 0u; k < 3u; k++) {
        if (a0[k] != b0[k]) { return a0[k] < b0[k]; }
    }
    let a1 = bitcast<vec4<u32>>(vec4<f32>(a.color, a.range));
    let b1 = bitcast<vec4<u32>>(vec4<f32>(b.color, b.range));
    for (var k = 0u; k < 4u; k++) {
        if (a1[k] != b1[k]) { return a1[k] < b1[k]; }
    }
    let a2 = bitcast<vec4<u32>>(vec4<f32>(a.dir, a.cos_outer));
    let b2 = bitcast<vec4<u32>>(vec4<f32>(b.dir, b.cos_outer));
    for (var k = 0u; k < 4u; k++) {
        if (a2[k] != b2[k]) { return a2[k] < b2[k]; }
    }
    let a3 = vec3<u32>(bitcast<u32>(a.cos_inner), a.kind, bitcast<u32>(a.size));
    let b3 = vec3<u32>(bitcast<u32>(b.cos_inner), b.kind, bitcast<u32>(b.size));
    for (var k = 0u; k < 3u; k++) {
        if (a3[k] != b3[k]) { return a3[k] < b3[k]; }
    }
    return i < j;
}

// One writer per rank. No cross-workgroup dependency. The count used by
// every consumer below is identical, so a shorter next frame has no tail.
@compute @workgroup_size(64)
fn restir_order(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = rdi_light_count();
    let i = gid.x;
    if (i >= 1024u) { return; }
    if (i >= n) {
        // Every unused canonical rank is retired before the next temporal
        // consumer. No active invocation can own a rank >= n.
        rdi_indices.history[i].domain = 0u;
        rdi_indices.history[i].matches_previous = 0u;
        return;
    }
    let li = rt_local_lights[i];
    // The ordinary list keeps its upload slots. Canonical sorting and
    // tile reordering remain exclusive to --restir-ordered-proposals.
    var rank = i;
    if (RDI_ORDERED) {
        let x = bitcast<u32>(li.pos.x);
        rank = 0u;
        for (var j = 0u; j < n; j++) {
            let y = bitcast<u32>(rt_local_lights[j].pos.x);
            if (y < x || (y == x && rdi_after_x_less(j, i))) { rank += 1u; }
        }
    }
    let p0 = bitcast<vec4u>(vec4f(li.pos, li.intensity));
    let p1 = bitcast<vec4u>(vec4f(li.color, li.range));
    let p2 = bitcast<vec4u>(vec4f(li.dir, li.cos_outer));
    let payload = array(
        p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w,
        p2.x, p2.y, p2.z, p2.w, bitcast<u32>(li.cos_inner),
        li.kind, bitcast<u32>(li.size));
    // Only the invocation owning this slot or rank reads and replaces
    // its previous payload. The frame history flag is reset with the
    // temporal reservoirs on first frame, resize, or missing RT scene.
    var same = false;
    let domain = rdi_history_domain(li.pad);
    if (rdi.cam_pos_valid.w >= 0.5 && rdi_indices.history[rank].domain == domain) {
        same = true;
        for (var k = 0u; k < 15u; k++) {
            same = same && payload[k] == rdi_indices.history[rank].payload[k];
        }
    }
    rdi_indices.history[rank].payload = payload;
    rdi_indices.history[rank].domain = domain;
    rdi_indices.history[rank].matches_previous = select(0u, 1u, same);
    rdi_indices.permutation[rank] = i;
}

fn rdi_light_at(rank: u32) -> RtLocalLight {
    if (!RDI_ORDERED) { return rt_local_lights[rank]; }
    return rt_local_lights[rdi_indices.permutation[rank]];
}

fn rdi_rank_history_matches(rank: u32) -> bool {
    return rdi_indices.history[rank].matches_previous != 0u;
}

// The initial cull still appends in GPU execution order. Rank just the
// admitted canonical integers. Inactive edge lanes also reach the barrier.
// Overflow uses the entire canonical list as before, never the partial tile.
fn rdi_order_tile(tid: u32) {
    if (!RDI_ORDERED) { return; }
    let n = atomicLoad(&rdi_tile_count);
    if (tid < n && n <= RDI_TILE_MAX_LIGHTS) {
        let mine = rdi_tile_lights[tid];
        var rank = 0u;
        for (var j = 0u; j < n; j++) {
            rank += select(0u, 1u, rdi_tile_lights[j] < mine);
        }
        rdi_ordered_tile[rank] = mine;
    }
    workgroupBarrier();
}

fn rdi_tile_at(k: u32) -> u32 {
    if (!RDI_ORDERED) { return rdi_tile_lights[k]; }
    return rdi_ordered_tile[k];
}
// rdi:ordered-end

// Reconstruct camera-relative world position from full-res pixel and reverse-Z depth.
fn rdi_pos_from_depth(full_px: vec2<i32>, d: f32) -> vec3<f32> {
    let dims = vec2<f32>(rdi.size.zw);
    let uv = (vec2<f32>(full_px) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    return w.xyz / w.w;
}

// Sample half-res pixel's full-res G-buffer geometry (world pos, unit normal, view dist, albedo luma).
struct RdiSurface {
    world: vec3<f32>,
    n: vec3<f32>,
    view_dist: f32,
    albedo_luma: f32,
    valid: bool,
};

fn rdi_load_surface(hp: vec2<i32>) -> RdiSurface {
    let full_dims = vec2<i32>(rdi.size.zw);
    let fp = clamp(hp * 2, vec2<i32>(0), full_dims - 1);
    let d = textureLoad(rdi_depth, fp, 0);
    if (d <= 0.0) {
        return RdiSurface(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), RDI_SURF_NONE, 0.0, false);
    }
    let gb_n = textureLoad(rdi_gb_n, fp, 0);
    // Match the composite's receiver classes before spending a shadow ray.
    if (gb_n.a < 0.25 || gb_n.a >= 0.85) {
        return RdiSurface(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), RDI_SURF_NONE, 0.0, false);
    }
    let n_raw = gb_n.xyz * 2.0 - 1.0;
    let n_len = length(n_raw);
    if (n_len < 1e-4) {
        return RdiSurface(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), RDI_SURF_NONE, 0.0, false);
    }
    let n = n_raw / n_len;
    let rel_p = rdi_pos_from_depth(fp, d);
    let view_dist = length(rel_p);
    let world = rel_p + rdi.cam_pos_valid.xyz;
    // `gb_b.rgb` carries `albedo / PI * diffuse_share * ao * (1 - fog)`.
    // Recover diffuse albedo luminance with a small floor so dark asphalt still selects lights cleanly.
    let gb_b = textureLoad(rdi_gb_b, fp, 0);
    let gb_a = textureLoad(rdi_gb_a, fp, 0);
    let env_guard = select(1.0, 1.0, gb_a.a >= -1.0);
    let albedo_luma = max(lk_luma(max(gb_b.rgb, vec3<f32>(0.0))) * LK_PI * env_guard, 0.04);
    return RdiSurface(world, n, view_dist, albedo_luma, true);
}

// Lifted spot lights store a virtual apex; shadow rays terminate at the physical lens head.
fn rdi_lamp_head(li: RtLocalLight) -> vec3<f32> {
    return select(li.pos, li.pos - vec3<f32>(0.0, li.size, 0.0), li.kind == 3u && li.size > 0.0);
}

// Both the tile proposal and target evaluator admit the same emitter support.
fn rdi_light_eligible(li: RtLocalLight) -> bool {
    return lk_di_support(li.kind, li.range, li.intensity, li.cos_outer, li.pad);
}

// sf:INTERIOR_VOLUMES_ALL+
// Reuse the room mask across the light list in one invocation. A split donor
// tests the opposite direction at its own position and surface normal.
var<private> rdi_receiver: IvLightReceiver;
// sf:end

// car-beam-fns

// Physical local-light diffuse irradiance (lux = cd / m^2) at `(world, n)` for `li`.
// Skips synthetic bounce/signal-streak records and back-facing / out-of-range lights.
fn rdi_eval_irradiance(world: vec3<f32>, n: vec3<f32>, li: RtLocalLight) -> vec3<f32> {
    let rng = li.range;
    // Match the clustered receiver cutoff from lt_interior_shop. The
    // target, reused samples and final shading all evaluate this receiver.
    if (!rdi_light_eligible(li) || (li.pad < -500. && world.y < li.pad + 1000.)) {
        return vec3<f32>(0.0);
    }
    let dv = li.pos - world;
    let d2 = dot(dv, dv);
    if (d2 >= rng * rng) {
        return vec3<f32>(0.0);
    }
// sf:SOURCE_LIGHTING+
    // The clustered source attenuates at no less than 20 cm. A second,
    // larger floor loses half of the admitted light near a point emitter.
    let d2c = max(d2, 0.04);
// sf:SOURCE_LIGHTING-
    let d2c = max(d2, 0.08);
// sf:end
    let dist = sqrt(max(d2, 1e-8));
    let l = dv / dist;
    let is_neon = li.kind == RT_NEON_LIGHT_KIND;
    let is_shop = li.kind == 4u && li.cos_outer >= 0.0;
    let nl_raw = dot(n, l);
    var nl = max(nl_raw, 0.0);
    var d2_eff = d2c;
    if (is_neon) {
        let area = max(li.size, 0.12);
        let sin_a = clamp(0.5 * sqrt(area) / max(dist, 0.25), 0.0, 0.85);
        nl = clamp((nl_raw + 0.35 * sin_a) / (1.0 + 0.35 * sin_a), 0.0, 1.0);
        d2_eff = d2c + 0.35 * area;
// sf:SOURCE_LIGHTING-
    } else if (is_shop) {
        let s_area = max(li.size, 0.5);
        let sin_s = clamp(0.40 * sqrt(s_area) / max(dist, 0.35), 0.0, 0.70);
        nl = clamp((nl_raw + 0.22 * sin_s) / (1.0 + 0.22 * sin_s), 0.0, 1.0);
        d2_eff = d2c + 2.40 * s_area + 4.80;
// sf:end
    }
    if (nl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ca = dot(-l, li.dir);
    var shape = rt_local_lobe(li.kind, li.cos_outer, li.cos_inner, ca);
// sf:CAR_LAMP_MASTER+
    // a car's rear lamp by its lobe (eo-sky `REAR_LOBE`), as sky_light.wgsl shapes it
    if (li.kind == NT_REAR_KIND) { shape = nt_lobe(-l, li.dir, NT_REAR_V, NT_REAR_H); }
// sf:end
    // rdi:road if (li.kind == 0u || (li.kind == 3u && li.size > 0. && li.dir.y < -0.99)) {
    // rdi:road     let cine = SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC);
    // rdi:road     shape = sky_road_angle(l, li.dir, shape, ca, li.cos_outer, li.kind == 0u, cine, 1.);
    // rdi:road } else
    if (li.kind == 0u) {
        // Standalone callers without the frame sky use the bare batwing.
        shape = (1.0 + 1.5 * max(1.0 - ca * ca, 0.0)) * shape;
    } else if (li.kind == 1u) {
        // UN ECE R112 / FMVSS 108 low-beam headlight angular shaping.
        shape = rt_headlight_shape(l, li.dir, li.cos_outer, li.cos_inner, dist);
        // Match the clustered low/high records, including its true-source low-beam override.
        // car-beam-site: if (!TRUE_SOURCES || li.size >= 0.5) { shape = car_beam_toward(l, li.dir, li.cos_outer, li.cos_inner, li.size, dist); }
    } else if (is_shop) {
// sf:SOURCE_LIGHTING+
        let bay = sky_bay_response(dv, li.dir, n, li.size, ca, nl, max(d2, 0.04), transport_enabled(2048u));
        shape = bay.x;
        d2_eff = bay.y;
        nl = bay.z;
// sf:SOURCE_LIGHTING-
        let transom = 1.0 - 0.72 * smoothstep(0.14, 0.65, max(-l.y, 0.0));
        shape = smoothstep(-0.12, 0.72, ca) * transom * 0.62;
// sf:end
    }
// sf:RT_INTERIOR_EMITTERS+
    let interior_diffuser = (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.;
    if (interior_diffuser) {
        d2_eff = lk_interior_diffuser_d2(d2, li.size);
        // Match the raster and traced-hit retail lobe. Station baffles and
        // vertical cooler tubes keep their existing separate distribution.
        if ((SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && li.dir.y < -0.5
            && li.cos_outer >= -0.7 && !(SF_STATION_PATINA && li.pos.y < 1.5)) {
            shape = lk_interior_floor_shape(shape, ca, n.y);
        }
    }
    let min_shape = select(0.001, 0., interior_diffuser);
// sf:RT_INTERIOR_EMITTERS-
    let min_shape = 0.001;
// sf:end
// sf:SOURCE_LIGHTING+
    // The clustered route hands over positive lobes through the cone edge,
    // including bright spots whose angular factor alone is small.
    if (shape <= 0.) {
// sf:SOURCE_LIGHTING-
    if (shape <= min_shape) {
// sf:end
        return vec3<f32>(0.0);
    }
// sf:INTERIOR_VOLUMES_ALL+
    if (TRUE_SOURCES) {
        let air = iv_air(world, n);
        var receiver = rdi_receiver;
        if (!receiver.enabled || any(receiver.world != air)) {
            receiver = iv_light_receiver(air, true);
            if (!rdi_receiver.enabled) { rdi_receiver = receiver; }
        }
        let practical = (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.;
        if (!iv_receives_lamp(receiver, li.pos, practical)) { return vec3f(0.); }
    }
// sf:end
    let u = dist / rng;
    let u2 = u * u;
    let win = clamp(1.0 - u2 * u2, 0.0, 1.0);
    var power = li.intensity * shape * win * win;
    // rdi:sky-window if (transport_enabled(2048u) && (li.kind == 0u || li.kind == 3u || is_shop || is_neon)) { power = li.intensity * shape * sky_lamp_window(u2, dist, world.y, li.pos.y); }
    var atten = power / d2_eff * nl;
// sf:RADIANCE_CACHE|HYBRID_REFLECT+
    atten = lk_road_floor_irradiance(atten, li.kind, li.dir.y, n.y, ca);
// sf:end
    return li.color * atten;
}

// Physical target PDF p_hat = luminance(irradiance) * albedo_luma.
fn rdi_eval_p_hat(world: vec3<f32>, n: vec3<f32>, albedo_luma: f32, li: RtLocalLight) -> f32 {
    let irr = rdi_eval_irradiance(world, n, li);
    return lk_luma(irr) * albedo_luma;
}

// p_hat is the unnormalized target. The proposal is unit mass for
// enumeration, or uniform over the tile (global list on overflow).
fn rdi_initial_random(p_hat: f32, rng: ptr<function, u32>) -> f32 {
    if (p_hat > 0.0) { return rdi_next_f32(rng); }
    return 0.0;
}

fn rdi_initial_offer(res: ptr<function, DiReservoir>, idx: u32, pos: vec3f,
                     p_hat: f32, inv_source_pdf: f32, u: f32) {
    let w_i = p_hat * inv_source_pdf;
    (*res).weight_sum += w_i;
    if (w_i > 0.0 && u * (*res).weight_sum < w_i) {
        (*res).light_idx = idx;
        (*res).p_hat = p_hat;
        (*res).light_pos_x = pos.x;
        (*res).light_pos_y = pos.y;
        (*res).light_pos_z = pos.z;
    }
}

// Call only for a positive winning target and a nonempty draw.
fn rdi_initial_weight(sum: f32, target_pdf: f32, draws: f32, clamp_w: bool) -> f32 {
    let w = sum / (draws * target_pdf);
    return select(w, min(w, RDI_OVERFLOW_W_CLAMP), clamp_w);
}

// Normal-offset + distance-adaptive slope bias to prevent light leaking through
// thin walls, doors, and ceilings. Always offsets strictly outward along `n`.
fn rdi_shadow_origin(world: vec3<f32>, n: vec3<f32>, l: vec3<f32>, view_dist: f32, light_dist: f32) -> vec3<f32> {
    let nl = clamp(dot(n, l), 0.0, 1.0);
    let sin_theta = sqrt(max(1.0 - nl * nl, 0.0));
    let base_bias = rdi.tuning.w + 0.0025 * view_dist;
    let normal_offset = min(base_bias * (1.0 + 1.5 * sin_theta), min(0.18, light_dist * 0.25));
    return world + n * normal_offset;
}

// Single hardware RT visibility ray query against `RtScene` (`rt_acc`).
fn rdi_visibility_ray(world: vec3<f32>, n: vec3<f32>, view_dist: f32, li: RtLocalLight) -> f32 {
    let head = rdi_lamp_head(li);
    let to_head = head - world;
    let raw_dist = sqrt(max(dot(to_head, to_head), 1e-8));
    let l_raw = to_head / raw_dist;
    let origin = rdi_shadow_origin(world, n, l_raw, view_dist, raw_dist);
    let delta = head - origin;
    let dist = sqrt(max(dot(delta, delta), 1e-8));
// sf:BULB_LIGHT-
    let pad = min(0.06, 0.05 * dist);
// sf:BULB_LIGHT+
    // (`--bulb-light`) up to a bulb's own glass
    let pad = max(min(0.06, 0.05 * dist), -li.size);
// sf:end
    let max_t = dist - pad;
    if (max_t <= 0.02) {
        return 1.0;
    }
    let dir = delta / dist;
// sf:TRACE_CUTOUTS+
    let h = rt_covered_hit(origin, dir, 0.015, max_t, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
// sf:TRACE_CUTOUTS-
    var rq: ray_query;
    rayQueryInitialize(
        &rq,
        rt_acc,
        // The opaque fallback must use the same scene as rt_covered_hit.
        // Leaf alpha cards belong to the primary sun and detailed glass,
        // and the far reflection proxy must not block a nearby lamp.
        RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, 0.015, max_t, origin, dir),
    );
    while (rayQueryProceed(&rq)) {}
    let h = rayQueryGetCommittedIntersection(&rq);
// sf:end
    return select(1.0, 0.0, h.kind == RAY_QUERY_INTERSECTION_TRIANGLE);
}

// The split specialization integrates the strongest emitter separately.
// Use the existing eight words, including in the ping-pong history. A live
// record stores [residual rank or MAX, residual luminance sum, M, leading
// rank as an exact float, residual target, receiver world.xyz]. M=0 alone
// means empty. A single emitter is valid even though no residual was drawn.
fn rdi_split_draw(s: RdiSurface, count: u32, px: vec2u) -> DiReservoir {
    let overflow = count > RDI_TILE_MAX_LIGHTS;
    let n = select(count, rdi_light_count(), overflow);
    var best = RDI_INVALID_LIGHT;
    var peak = 0.;
    var pick = RDI_INVALID_LIGHT;
    var target_y = 0.;
    var sum_y = 0.;
    var rng = rdi_seed(px, rdi.params.x, 1u);
    // An overflowing list is only a prefix. Use the bounded scene
    // roster instead. The evaluator tests the range and surface cosine.
    for (var k = 0u; k < n; k++) {
        var rank = k;
        if (!overflow) { rank = rdi_tile_at(k); }
        // The diffuse albedo factor is common to all lights and cancels.
        var y = lk_luma(rdi_eval_irradiance(s.world, s.n, rdi_light_at(rank)));
        if (y > peak) {
            let old = best;
            let prev = peak;
            best = rank;
            peak = y;
            rank = old;
            y = prev;
        }
        // A displaced leader enters exactly once. The winner is drawn
        // with probability Y_i / sum_y, before any visibility test.
        if (y > 0.) {
            sum_y += y;
            let u = rdi_next_f32(&rng);
            if (pick == RDI_INVALID_LIGHT || u * sum_y < y) {
                pick = rank;
                target_y = y;
            }
        }
    }
    if (best == RDI_INVALID_LIGHT) { return rdi_empty_reservoir(); }
    return DiReservoir(pick, sum_y, max(1u, rdi.params.y), f32(best), target_y,
        s.world.x, s.world.y, s.world.z);
}

// Independence Metropolis step on the residual distribution. X was
// sampled at this surface and Y at the donor. The forward and reverse
// proposal normalizers cancel. A lamp newly in range, in a changed cone,
// or behind a different dominant lamp cannot inherit a donor's energy.
fn rdi_split_reuse(here: DiReservoir, donor: DiReservoir, n: vec3f, other_n: vec3f,
                   history: bool, random: vec2f) -> DiReservoir {
    let x = here.light_idx;
    let y = donor.light_idx;
    let count = rdi_light_count();
    if (here.m == 0u || donor.m == 0u || here.weight_sum <= 0. || donor.weight_sum <= 0.) {
        return here;
    }
    // Proposal frequency cannot depend on which residual happened to win.
    let m = min(donor.m, rdi.params.z);
    let total = here.m + m;
    var changed = here;
    changed.m = min(total, rdi.params.z);
    if (x >= count || y >= count || x == y || random.x * f32(total) >= f32(m)
            || x == u32(donor.w) || y == u32(here.w)) { return changed; }
    if (history && !(rdi_rank_history_matches(x) && rdi_rank_history_matches(y))) { return changed; }
    let world = vec3f(here.light_pos_x, here.light_pos_y, here.light_pos_z);
    let there = vec3f(donor.light_pos_x, donor.light_pos_y, donor.light_pos_z);
    let py = lk_luma(rdi_eval_irradiance(world, n, rdi_light_at(y)));
    let qx = lk_luma(rdi_eval_irradiance(there, other_n, rdi_light_at(x)));
    if (random.y * (here.p_hat * donor.p_hat) < py * qx) {
        changed.light_idx = y;
        changed.p_hat = py;
    }
    return changed;
}

// Subtract only the actual incident energy of a blocked source. The
// weighted residual represents the other lamps in luminance alone.
struct RdiSplitLight {
    visible: vec3f,
    blocked: vec3f,
}

fn rdi_trace_leader(s: RdiSurface, light: RtLocalLight) -> RdiSplitLight {
    let incident = rdi_eval_irradiance(s.world, s.n, light);
    let lit = incident * rdi_visibility_ray(s.world, s.n, s.view_dist, light);
    return RdiSplitLight(lit, incident - lit);
}

fn rdi_split_light(s: RdiSurface, r: DiReservoir) -> RdiSplitLight {
    let count = rdi_light_count();
    if (r.m == 0u || u32(r.w) >= count) { return RdiSplitLight(); }
    var result = rdi_trace_leader(s, rdi_light_at(u32(r.w)));
    if (r.light_idx < count && r.p_hat > 0.) {
        let pick = rdi_light_at(r.light_idx);
        // Divide before scaling. The sampled chromaticity has unit Y,
        // so even a weak donor cannot exceed the receiver's total Y.
        let incident = rdi_eval_irradiance(s.world, s.n, pick);
        let visibility = rdi_visibility_ray(s.world, s.n, s.view_dist, pick);
        result.visible += ((incident / r.p_hat) * r.weight_sum) * visibility;
        result.blocked += incident * (1. - visibility);
    }
    return result;
}


// ---------------------------------------------------------------------------
// Pass 1: Workgroup Tile Light Culling + Initial RIS + 1 RT Shadow Ray
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn restir_initial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let in_bounds = gid.x < rdi.size.x && gid.y < rdi.size.y;
    let hp = vec2<i32>(gid.xy);
    var surf = RdiSurface(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), RDI_SURF_NONE, 0.0, false);
    if (in_bounds) {
        surf = rdi_load_surface(hp);
        if (surf.valid) {
            textureStore(rdi_surf_out, hp, vec4<f32>(surf.n, surf.view_dist));
        } else {
            textureStore(rdi_surf_out, hp, vec4<f32>(0.0, 1.0, 0.0, RDI_SURF_NONE));
        }
    }

    // Build workgroup tile world-space AABB across all valid pixels in the 8x8 tile.
    let big = 1e30;
    if (surf.valid) {
        rdi_tile_min[tid] = surf.world;
        rdi_tile_max[tid] = surf.world;
    } else {
        rdi_tile_min[tid] = vec3<f32>(big);
        rdi_tile_max[tid] = vec3<f32>(-big);
    }
    if (tid == 0u) {
        atomicStore(&rdi_tile_count, 0u);
    }
    atomicStore(&rdi_tile_hist[tid], 0u);
    if (tid < 32u) { atomicStore(&rdi_tile_sub[tid], 0u); }
    workgroupBarrier();

    // 64-thread parallel tree reduction to `rdi_tile_min[0]` / `rdi_tile_max[0]`.
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            rdi_tile_min[tid] = min(rdi_tile_min[tid], rdi_tile_min[tid + stride]);
            rdi_tile_max[tid] = max(rdi_tile_max[tid], rdi_tile_max[tid + stride]);
        }
        workgroupBarrier();
    }

    // Collaboratively cull `rt_local_lights[0..n_lights]` against the tile AABB.
    let tile_min = rdi_tile_min[0];
    let tile_max = rdi_tile_max[0];
    let tile_has_surf = tile_min.x <= tile_max.x;
    let n_lights = rdi_light_count();
    let tile_mid = 0.5 * (tile_min + tile_max);
    // Append once while testing overlap. One lane visits at most 16 of the
    // 1024 lights. Keep those hits so dense tiles never repeat the sphere
    // tests or fetch out-of-range records when refining the brightness cut.
    var hits = 0u;
    if (tile_has_surf) {
        for (var l_idx = tid; l_idx < n_lights; l_idx += 64u) {
            let li = rdi_light_at(l_idx);
            if (!rdi_light_eligible(li)) { continue; }
            let d = li.pos - clamp(li.pos, tile_min, tile_max);
            if (dot(d, d) < li.range * li.range) {
                // A one-sided signal facing away from the entire tile must
                // not displace a contributing lamp at the brightness cut.
                // Test the furthest corner along the beam, retaining grazing
                // boxes and the broad, negative-outer-cosine roof beacons.
                if (li.kind == 2u && li.cos_outer >= 0. && li.cos_inner > li.cos_outer) {
                    let corner = select(tile_min, tile_max, li.dir >= vec3f(0.)) - li.pos;
                    if (dot(corner, li.dir) < -1e-6 * dot(abs(corner), abs(li.dir))) { continue; }
                }
                let slot = atomicAdd(&rdi_tile_count, 1u);
                if (slot < RDI_TILE_MAX_LIGHTS) { rdi_tile_lights[slot] = l_idx; }
                if (!RDI_SPLIT_DIRECT && n_lights > RDI_TILE_MAX_LIGHTS) {
                    hits |= 1u << (l_idx / 64u);
                    atomicAdd(&rdi_tile_hist[rdi_tile_bin(li, tile_mid)], 1u);
                }
            }
        }
    }
    workgroupBarrier();
    if (tid == 0u) {
        // Split direct integrates the leading lamp and samples the whole
        // residual. A brightness cut would erase every dimmer contribution.
        // Retain the overflow count so rdi_split_draw uses the scene roster.
        // The ordinary sampler also falls back if the brightest bin overflows.
        var cut = 64u;
        if (!RDI_SPLIT_DIRECT && atomicLoad(&rdi_tile_count) > RDI_TILE_MAX_LIGHTS) {
            var cum = 0u;
            for (var b = 0u; b < 64u; b++) {
                let v = atomicLoad(&rdi_tile_hist[b]);
                if (cum + v > RDI_TILE_MAX_LIGHTS) {
                    if (cum > 0u) {
                        cut = b;
                        atomicStore(&rdi_tile_count, 0u);
                    }
                    break;
                }
                cum += v;
            }
        }
        rdi_tile_cut = cut;
    }
    let cut = workgroupUniformLoad(&rdi_tile_cut);
    if (cut < 64u) {
        // Only a partial final bin needs the 32-way refinement. Keep the
        // brighter ranks immediately and retain only the cut bin per lane.
        var tied = 0u;
        while (hits != 0u) {
            let bit = countTrailingZeros(hits);
            hits &= hits - 1u;
            let l_idx = tid + bit * 64u;
            let li = rdi_light_at(l_idx);
            let bin = rdi_tile_bin(li, tile_mid);
            if (bin < cut) {
                let slot = atomicAdd(&rdi_tile_count, 1u);
                if (slot < RDI_TILE_MAX_LIGHTS) { rdi_tile_lights[slot] = l_idx; }
            } else if (bin == cut) {
                tied |= 1u << bit;
                atomicAdd(&rdi_tile_sub[rdi_tile_step(li, tile_mid)], 1u);
            }
        }
        workgroupBarrier();
        if (tid == 0u) {
            var cum = atomicLoad(&rdi_tile_count);
            var sub = 0u;
            for (var k = 0u; k < 32u; k++) {
                let v = atomicLoad(&rdi_tile_sub[k]);
                if (cum + v > RDI_TILE_MAX_LIGHTS) { break; }
                cum += v;
                sub = k + 1u;
            }
            rdi_tile_sub_cut = sub;
        }
        let sub_cut = workgroupUniformLoad(&rdi_tile_sub_cut);
        while (tied != 0u) {
            let l_idx = tid + countTrailingZeros(tied) * 64u;
            tied &= tied - 1u;
            let li = rdi_light_at(l_idx);
            if (rdi_tile_step(li, tile_mid) < sub_cut) {
                let slot = atomicAdd(&rdi_tile_count, 1u);
                if (slot < RDI_TILE_MAX_LIGHTS) { rdi_tile_lights[slot] = l_idx; }
            }
        }
        workgroupBarrier();
    }
    rdi_order_tile(tid);

    if (!in_bounds) {
        return;
    }
    let idx = rdi_flat_idx(gid.xy);
    if (!surf.valid || n_lights == 0u) {
        rdi_res_out[idx] = rdi_empty_reservoir();
        return;
    }

    let tile_count = atomicLoad(&rdi_tile_count);
    if (tile_count == 0u) {
        rdi_res_out[idx] = rdi_empty_reservoir();
        return;
    }

    if (RDI_SPLIT_DIRECT) {
        rdi_res_out[idx] = rdi_split_draw(surf, tile_count, gid.xy);
        return;
    }

    var rng = rdi_seed(gid.xy, rdi.params.x, 1u);
    var res = rdi_empty_reservoir();
    var w_norm_denom = 1.0;
    var clamp_w = false;

    if (tile_count <= RDI_TILE_EXACT_MAX) {
        // Exact RIS over every light overlapping the tile (`inv_source_pdf = 1.0`):
        // zero missed lights, zero variance in `W`, zero firefly spikes.
        for (var k = 0u; k < tile_count; k = k + 1u) {
            let cand_idx = rdi_tile_at(k);
            let li = rdi_light_at(cand_idx);
            let p_hat = rdi_eval_p_hat(surf.world, surf.n, surf.albedo_luma, li);
            rdi_initial_offer(&res, cand_idx, li.pos, p_hat, 1.0, rdi_initial_random(p_hat, &rng));
        }
        res.m = max(rdi.params.y, 1u);
        w_norm_denom = 1.0;
    } else if (tile_count <= RDI_TILE_MAX_LIGHTS) {
        // Dense tile (17..64 lights): draw M = 16 candidates strictly from the tile list.
        let m_draws = RDI_TILE_STOCHASTIC_M;
        let inv_source_pdf = f32(tile_count);
        for (var k = 0u; k < m_draws; k = k + 1u) {
            let cand_idx = rdi_tile_at(rdi_next_u32(&rng) % tile_count);
            let li = rdi_light_at(cand_idx);
            let p_hat = rdi_eval_p_hat(surf.world, surf.n, surf.albedo_luma, li);
            rdi_initial_offer(&res, cand_idx, li.pos, p_hat, inv_source_pdf, rdi_initial_random(p_hat, &rng));
        }
        res.m = max(rdi.params.y, 1u);
        w_norm_denom = f32(m_draws);
    } else {
        // Rare overflow (>64 lights overlapping one 8x8 tile): fall back to full list with clamped W.
        let m_draws = RDI_TILE_STOCHASTIC_M;
        let inv_source_pdf = f32(n_lights);
        for (var k = 0u; k < m_draws; k = k + 1u) {
            let cand_idx = rdi_next_u32(&rng) % n_lights;
            let li = rdi_light_at(cand_idx);
            let p_hat = rdi_eval_p_hat(surf.world, surf.n, surf.albedo_luma, li);
            rdi_initial_offer(&res, cand_idx, li.pos, p_hat, inv_source_pdf, rdi_initial_random(p_hat, &rng));
        }
        res.m = max(rdi.params.y, 1u);
        w_norm_denom = f32(m_draws);
        clamp_w = true;
    }

    if (res.light_idx != RDI_INVALID_LIGHT && res.p_hat > 1e-8 && res.m > 0u) {
        res.w = rdi_initial_weight(res.weight_sum, res.p_hat, w_norm_denom, clamp_w);
        let winner = rdi_light_at(res.light_idx);
        let vis = rdi_visibility_ray(surf.world, surf.n, surf.view_dist, winner);
        if (vis < 0.5) {
            // Occluded: zero unbiased weight W so shadowed candidates never leak.
            res.w = 0.0;
            res.weight_sum = 0.0;
        }
    } else {
        res.w = 0.0;
        res.weight_sum = 0.0;
    }
    rdi_res_out[idx] = res;
}

// ---------------------------------------------------------------------------
// Pass 2: Temporal Reservoir Reuse (prev_vp reprojection + M <= 20 + MIS)
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn restir_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rdi.size.x || gid.y >= rdi.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let idx = rdi_flat_idx(gid.xy);
    let cur_res = rdi_res_in_a[idx];
    let g_cur = textureLoad(rdi_surf_cur, hp, 0);
    if (g_cur.w < 0.0 || rdi.cam_pos_valid.w < 0.5) {
        rdi_res_out[idx] = cur_res;
        return;
    }
    let n_lights = rdi_light_count();
    if (n_lights == 0u) {
        rdi_res_out[idx] = rdi_empty_reservoir();
        return;
    }

    let surf = rdi_load_surface(hp);
    if (!surf.valid) {
        rdi_res_out[idx] = rdi_empty_reservoir();
        return;
    }

    // Reproject world position into previous frame clip space.
    let prev_clip = rdi.prev_vp * vec4<f32>(surf.world, 1.0);
    if (prev_clip.w <= 1e-4) {
        rdi_res_out[idx] = cur_res;
        return;
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0))) {
        rdi_res_out[idx] = cur_res;
        return;
    }

    let half_dims = vec2<i32>(rdi.size.xy);
    let prev_hp = clamp(vec2<i32>(prev_uv * vec2<f32>(half_dims)), vec2<i32>(0), half_dims - 1);
    let g_prev = textureLoad(rdi_surf_prev, prev_hp, 0);
    if (g_prev.w < 0.0) {
        rdi_res_out[idx] = cur_res;
        return;
    }

    // Disocclusion check: relative depth > 0.05 or normal dot < 0.85.
    let rel_depth = abs(g_prev.w - g_cur.w) / max(g_cur.w, 0.25);
    let ndot = dot(g_cur.xyz, g_prev.xyz);
    if (rel_depth > rdi.tuning.y || ndot < rdi.tuning.z) {
        rdi_res_out[idx] = cur_res;
        return;
    }

    let prev_idx = rdi_flat_idx(vec2<u32>(prev_hp));
    if (RDI_SPLIT_DIRECT) {
        var step_rng = rdi_seed(gid.xy, rdi.params.x, 2u);
        let u = rdi_next_f32(&step_rng);
        let v = rdi_next_f32(&step_rng);
        rdi_res_out[idx] = rdi_split_reuse(cur_res, rdi_res_in_b[prev_idx],
            surf.n, g_prev.xyz, true, vec2f(u, v));
        return;
    }
    var prev_res = rdi_res_in_b[prev_idx];
    let max_m = max(rdi.params.z, 1u);
    prev_res.m = min(prev_res.m, max_m);

    // Validate previous light index against current frame's light list (guards against light-list shifts).
    var prev_valid = prev_res.light_idx < n_lights && prev_res.m > 0u && prev_res.w > 0.0;
    if (prev_valid && !rdi_rank_history_matches(prev_res.light_idx)) {
        // The same integer rank may now refer to a different emitter,
        // including a co-located one that passes the old position guard.
        prev_valid = false;
    }
    var p_prev_at_cur = 0.0;
    var prev_li_pos = vec3<f32>(0.0);
    if (prev_valid) {
        let li_prev = rdi_light_at(prev_res.light_idx);
        let old_pos = vec3<f32>(prev_res.light_pos_x, prev_res.light_pos_y, prev_res.light_pos_z);
        if (length(li_prev.pos - old_pos) > 1.5) {
            prev_valid = false;
        } else {
            p_prev_at_cur = rdi_eval_p_hat(surf.world, surf.n, surf.albedo_luma, li_prev);
            prev_li_pos = li_prev.pos;
            if (p_prev_at_cur <= 1e-8) {
                prev_valid = false;
            }
        }
    }
    if (!prev_valid) {
        rdi_res_out[idx] = cur_res;
        return;
    }

    // Unbiased 2-domain generalized balance-heuristic MIS merge.
    let m_cur = f32(cur_res.m);
    let m_prev = f32(prev_res.m);
    var rng = rdi_seed(gid.xy, rdi.params.x, 2u);

    var out_res = rdi_empty_reservoir();
    var w_sum = 0.0;

    // Candidate 0: current frame reservoir.
    if (cur_res.light_idx < n_lights && cur_res.w > 0.0 && cur_res.p_hat > 1e-8) {
        let p_c = cur_res.p_hat;
        let mis_cur = (m_cur * p_c) / max(m_cur * p_c + m_prev * p_c, 1e-8);
        let w_c = mis_cur * p_c * cur_res.w;
        w_sum = w_sum + w_c;
        if (w_c > 0.0) {
            out_res.light_idx = cur_res.light_idx;
            out_res.p_hat = p_c;
            out_res.light_pos_x = cur_res.light_pos_x;
            out_res.light_pos_y = cur_res.light_pos_y;
            out_res.light_pos_z = cur_res.light_pos_z;
        }
    }

    // Candidate 1: clamped previous frame reservoir.
    let p_prev_at_prev = max(prev_res.p_hat, p_prev_at_cur);
    let mis_prev = (m_prev * p_prev_at_prev) / max(m_cur * p_prev_at_cur + m_prev * p_prev_at_prev, 1e-8);
    let w_p = mis_prev * p_prev_at_cur * prev_res.w;
    w_sum = w_sum + w_p;
    if (w_p > 0.0 && rdi_next_f32(&rng) * w_sum < w_p) {
        out_res.light_idx = prev_res.light_idx;
        out_res.p_hat = p_prev_at_cur;
        out_res.light_pos_x = prev_li_pos.x;
        out_res.light_pos_y = prev_li_pos.y;
        out_res.light_pos_z = prev_li_pos.z;
    }

    out_res.m = min(cur_res.m + prev_res.m, max_m);
    out_res.weight_sum = w_sum;
    if (out_res.light_idx != RDI_INVALID_LIGHT && out_res.p_hat > 1e-8 && w_sum > 0.0) {
        out_res.w = w_sum / out_res.p_hat;
    } else {
        out_res.w = 0.0;
    }
    rdi_res_out[idx] = out_res;
}

// ---------------------------------------------------------------------------
// Pass 3: Spatial Reservoir Reuse (3 R2 disk neighbors) + Shadowed Radiance
// ---------------------------------------------------------------------------

// R2 quasirandom low-discrepancy sequence on unit disk (golden-ratio plastic constant).
fn rdi_r2_disk(k: u32, jitter: vec2<f32>) -> vec2<f32> {
    let kf = f32(k + 1u);
    let u = fract(vec2<f32>(kf * 0.7548776662, kf * 0.5698402910) + jitter);
    let r = sqrt(u.x);
    let theta = 6.28318530718 * u.y;
    return vec2<f32>(cos(theta), sin(theta)) * r;
}

@compute @workgroup_size(8, 8)
fn restir_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rdi.size.x || gid.y >= rdi.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let g0 = textureLoad(rdi_surf_cur, hp, 0);
    if (g0.w < 0.0) {
        textureStore(rdi_rad_out, hp, vec4<f32>(0.0));
        return;
    }
    let n_lights = rdi_light_count();
    if (n_lights == 0u) {
        textureStore(rdi_rad_out, hp, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let surf = rdi_load_surface(hp);
    if (!surf.valid) {
        textureStore(rdi_rad_out, hp, vec4<f32>(0.0));
        return;
    }

    let idx0 = rdi_flat_idx(gid.xy);
    let r0 = rdi_res_in_a[idx0];
    let half_dims = vec2<i32>(rdi.size.xy);
    var rng = rdi_seed(gid.xy, rdi.params.x, 3u);
    let jitter = vec2<f32>(rdi_next_f32(&rng), rdi_next_f32(&rng));

    // Gather up to 3 edge-validated spatial neighbors in a 12..16 px disk.
    let nb_count_max = min(rdi.params.w, 3u);
    let radius = clamp(rdi.tuning.x, 12.0, 16.0);
    var nb_res = array<DiReservoir, 3>(rdi_empty_reservoir(), rdi_empty_reservoir(), rdi_empty_reservoir());
    var nb_p_at_0 = array<f32, 3>(0.0, 0.0, 0.0);
    var nb_ok = array<bool, 3>(false, false, false);
    var m_total = f32(r0.m);
    var split_center = r0;
    var proposed = array<u32, 3>(idx0, idx0, idx0);

    for (var k = 0u; k < nb_count_max; k = k + 1u) {
        let off = vec2<i32>(round(rdi_r2_disk(k, jitter) * radius));
        let q = hp + off;
        if (all(off == vec2<i32>(0)) || any(q < vec2<i32>(0)) || any(q >= half_dims)) {
            continue;
        }
        let gq = textureLoad(rdi_surf_cur, q, 0);
        if (gq.w < 0.0) {
            continue;
        }
        let rel_depth = abs(gq.w - g0.w) / max(g0.w, 0.25);
        let ndot = dot(g0.xyz, gq.xyz);
        if (rel_depth > rdi.tuning.y || ndot < rdi.tuning.z) {
            continue;
        }
        let neighbor = rdi_flat_idx(vec2<u32>(q));
        // Use the current frame's independent draw, never a second copy
        // of a reprojected sample. Do not propose the same pixel twice.
        let rq = rdi_spatial_donor(neighbor);
        if (RDI_SPLIT_DIRECT) {
            if (neighbor != proposed[0] && neighbor != proposed[1]) {
                proposed[k] = neighbor;
                let u = rdi_next_f32(&rng);
                let v = rdi_next_f32(&rng);
                split_center = rdi_split_reuse(split_center, rq, surf.n, gq.xyz, false, vec2f(u, v));
            }
            continue;
        }
        if (rq.m == 0u) {
            continue;
        }
        nb_res[k] = rq;
        nb_ok[k] = true;
        m_total = m_total + f32(rq.m);
        if (rq.light_idx < n_lights && rq.w > 0.0) {
            nb_p_at_0[k] = rdi_eval_p_hat(surf.world, surf.n, surf.albedo_luma, rdi_light_at(rq.light_idx));
        }
    }

    if (RDI_SPLIT_DIRECT) {
        let current = max(rdi_split_light(surf, split_center).visible, vec3f(0.));
        // Fit finite HDR values to the common half-float target, retaining hue.
        let peak = max(current.r, max(current.g, current.b));
        let scale = 65504. / max(peak, 65504.);
        let ratio = f32(split_center.m) / max(f32(rdi.params.z), 1.);
        textureStore(rdi_rad_out, hp, vec4f(current * scale, clamp(ratio, 0., 1.)));
        return;
    }

    // Unbiased spatial MIS combination across center + accepted neighbors.
    var out_idx = RDI_INVALID_LIGHT;
    var out_p_hat = 0.0;
    var from_neighbor = false;
    var w_sum = 0.0;

    if (r0.light_idx < n_lights && r0.w > 0.0 && r0.p_hat > 1e-8 && m_total > 0.0) {
        let mis0 = f32(r0.m) / m_total;
        let w0 = mis0 * r0.p_hat * r0.w;
        w_sum = w_sum + w0;
        if (w0 > 0.0) {
            out_idx = r0.light_idx;
            out_p_hat = r0.p_hat;
        }
    }

    for (var k = 0u; k < nb_count_max; k = k + 1u) {
        if (!nb_ok[k]) {
            continue;
        }
        let rq = nb_res[k];
        let pq0 = nb_p_at_0[k];
        if (rq.light_idx < n_lights && rq.w > 0.0 && pq0 > 1e-8 && m_total > 0.0) {
            let mis_q = f32(rq.m) / m_total;
            let wq = mis_q * pq0 * rq.w;
            w_sum = w_sum + wq;
            if (wq > 0.0 && rdi_next_f32(&rng) * w_sum < wq) {
                out_idx = rq.light_idx;
                out_p_hat = pq0;
                from_neighbor = rq.light_idx != r0.light_idx;
            }
        }
    }

    var irr = vec3<f32>(0.0);
    if (out_idx < n_lights && out_p_hat > 1e-8 && w_sum > 0.0) {
        let li = rdi_light_at(out_idx);
        var vis = 1.0;
        if (RDI_FINAL_VISIBILITY || from_neighbor) {
            // A temporal winner or same-index neighbor may survive even when
            // the initial winner was occluded at this receiver in this frame.
            vis = rdi_visibility_ray(surf.world, surf.n, surf.view_dist, li);
        }
        if (vis > 0.5) {
            let final_w = w_sum / out_p_hat;
            irr = rdi_eval_irradiance(surf.world, surf.n, li) * final_w;
        }
    }

    // Confidence weight ramps smoothly to 1.0 as effective reservoir history fills.
    let confidence = clamp(m_total / max(f32(rdi.params.z), 1.0), 0.0, 1.0);
    textureStore(rdi_rad_out, hp, vec4<f32>(max(irr, vec3<f32>(0.0)), confidence));
}

// ---------------------------------------------------------------------------
// Pass 4: Fast 5x5 Edge-Preserving Bilateral Filter + 3x3 Firefly Clamp
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn restir_bilateral(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rdi.size.x || gid.y >= rdi.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    // rdi:edge rdi_edge_samples(hp);
    var c0 = textureLoad(rdi_rad_in, hp, 0);
    let g0 = textureLoad(rdi_surf_cur, hp, 0);
    if (g0.w < 0.0) {
        textureStore(rdi_rad_out, hp, vec4<f32>(0.0));
        return;
    }

    // Outside the source footprint the valid surface still has coverage,
    // but cannot receive filtered light from its neighbours.
    if (c0.a == RDI_FRESH_EMPTY) {
        textureStore(rdi_rad_out, hp, vec4f(0., 0., 0., 1.));
        return;
    }

    let fresh = c0.a == RDI_FRESH_SUPPORTED;
    if (fresh) { c0.a = 1.0; }

    // Spatial has already emitted black with the correct coverage.
    // No listed emitter can contribute to the 3x3 or 5x5 neighborhood.
    if (rdi_light_count() == 0u) {
        textureStore(rdi_rad_out, hp, c0);
        return;
    }

    let half_dims = vec2<i32>(rdi.size.xy);
    let kern5 = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);

    // Compute 3x3 valid geometric neighborhood mean first so the firefly clamp and luminance
    // stopping sigma use the neighborhood radiance scale rather than a noisy 1-spp center sample
    // (preventing occluded `l0 == 0` pixels from locking out lit neighbors as black-and-white static).
    var nb_luma_sum = 0.0;
    var nb_luma_count = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = hp + vec2<i32>(dx, dy);
            if (any(q < vec2<i32>(0)) || any(q >= half_dims)) {
                continue;
            }
            let gq = textureLoad(rdi_surf_cur, q, 0);
            if (gq.w < 0.0) {
                continue;
            }
            let rel_depth = abs(gq.w - g0.w) / max(g0.w, 0.25);
            let ndot = max(dot(g0.xyz, gq.xyz), 0.0);
            if (rel_depth > rdi.tuning.y || ndot < rdi.tuning.z) {
                continue;
            }
            let cq = textureLoad(rdi_rad_in, q, 0);
            if (cq.a == RDI_FRESH_EMPTY) { continue; }
            nb_luma_sum = nb_luma_sum + lk_luma(cq.rgb);
            nb_luma_count = nb_luma_count + 1.0;
        }
    }

    // 3x3 neighborhood firefly clamp: cap isolated single-pixel spikes to
    // `max(3x3_neighbor_mean * 3.5, 0.5)` before bilateral weighting and output.
    let l0_raw = lk_luma(c0.rgb);
    let nb_mean_luma = select(l0_raw, nb_luma_sum / nb_luma_count, nb_luma_count > 0.0);
    // (`--true-sources`) no cap and no brightness stop: both throw light away. The 5x5
    // over matching geometry spreads a spike among its neighbours and keeps the mean.
    let luma_cap = select(max(nb_mean_luma * 3.5, 0.5), 3.0e38, TRUE_SOURCES);
    let c0_scale = select(1.0, luma_cap / max(l0_raw, 1e-6), l0_raw > luma_cap);
    let c0_clamped = vec4<f32>(c0.rgb * c0_scale, c0.a);

    let l0 = min(l0_raw, luma_cap);
    let luma_ref = max(nb_mean_luma, l0);
    let luma_sigma = max(1.35 * luma_ref, 0.35);

    var sum_rgb = vec3<f32>(0.0);
    var sum_a = 0.0;
    var w_sum = 0.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let q = hp + vec2<i32>(dx, dy);
            if (any(q < vec2<i32>(0)) || any(q >= half_dims)) {
                continue;
            }
            let gq = textureLoad(rdi_surf_cur, q, 0);
            if (gq.w < 0.0) {
                continue;
            }
            let rel_depth = abs(gq.w - g0.w) / max(g0.w, 0.25);
            let ndot = max(dot(g0.xyz, gq.xyz), 0.0);
            if (rel_depth > rdi.tuning.y || ndot < rdi.tuning.z) {
                continue;
            }
            var cq = select(textureLoad(rdi_rad_in, q, 0), c0_clamped, dx == 0 && dy == 0);
            if (cq.a == RDI_FRESH_EMPTY) { continue; }
            let lq_raw = lk_luma(cq.rgb);
            if (lq_raw > luma_cap) {
                cq = vec4<f32>(cq.rgb * (luma_cap / max(lq_raw, 1e-6)), cq.a);
            }
            let lq = min(lq_raw, luma_cap);
            let w_spatial = kern5[dx + 2] * kern5[dy + 2];
            let w_norm = pow(ndot, 32.0);
            let w_depth = exp(-rel_depth / max(rdi.tuning.y * 0.5, 1e-4));
            let w_luma = select(exp(-abs(lq - nb_mean_luma) / luma_sigma), 1.0, TRUE_SOURCES);
            let w = w_spatial * w_norm * w_depth * w_luma;
            sum_rgb = sum_rgb + cq.rgb * w;
            sum_a = sum_a + cq.a * w;
            w_sum = w_sum + w;
        }
    }

    var out_val = select(c0_clamped, vec4<f32>(sum_rgb / w_sum, sum_a / w_sum), w_sum > 1e-6);
    let out_luma = lk_luma(out_val.rgb);
    if (out_luma > luma_cap) {
        out_val = vec4<f32>(out_val.rgb * (luma_cap / max(out_luma, 1e-6)), out_val.a);
    }
    // The fresh path has full coverage at every valid receiver. Do not
    // reconstruct a unit constant through rounded weighted division.
    if (fresh) { out_val.a = 1.0; }
    textureStore(rdi_rad_out, hp, out_val);
}
