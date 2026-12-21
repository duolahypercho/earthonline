// NVIDIA-style Spatial Hash Radiance Cache (SHaRC) update & resolve compute
// passes (`--sharc` / `--realtime-pt`, rt_sharc.rs).
//
// Composed via `rt_scene::module_source(...)` with the shared `SharcUniform`
// and hash/LOD helpers from `rt_sharc_sample.wgsl` (stripped of RO storage
// bindings so `sharc_update` and `sharc_resolve` never alias RO + RW views of
// the same storage buffer within a compute dispatch):
//  * `@group(0)`: `RtScene` (TLAS, vertices, indices, materials, local lights, interiors)
//  * `@group(1)`: `@binding(0)` `sharc_u: SharcUniform`
//  * `@group(2)`: per-stage inputs/outputs:
//      - `sharc_update`:  depth (`0`), G-buffer normal (`1`), atomic tags (`2`),
//                         atomic accum (`3`), previous resolved irradiance RO (`6`)
//      - `sharc_resolve`: atomic tags (`2`), atomic accum (`3`),
//                         resolved irradiance RW (`4`), entry metadata RW (`5`)

const RT_PASS_GI: bool = false;

@group(1) @binding(0) var<uniform> sharc_u: SharcUniform;

// Stage bindings at `@group(2)`.
@group(2) @binding(0) var sharc_depth: texture_depth_2d;
@group(2) @binding(1) var sharc_gb_n: texture_2d<f32>;
@group(2) @binding(2) var<storage, read_write> sharc_tags_rw: array<atomic<u32>>;
@group(2) @binding(3) var<storage, read_write> sharc_accum_rw: array<atomic<u32>>;
@group(2) @binding(4) var<storage, read_write> sharc_resolved_rw: array<vec4<f32>>;
@group(2) @binding(5) var<storage, read_write> sharc_meta_rw: array<u32>;
@group(2) @binding(6) var<storage, read> sharc_resolved_prev: array<vec4<f32>>;

const SHARC_MAX_VERTS: u32 = 3u;
const SHARC_RADIANCE_MAX: f32 = 200.0;

struct SharcVertex {
    pos: vec3<f32>,
    n: vec3<f32>,
    albedo: vec3<f32>,
    direct_irr: vec3<f32>,
    emitted: vec3<f32>,
};

fn sharc_sanitize_irr(c: vec3<f32>) -> vec3<f32> {
    let rx = select(0.0, clamp(c.x, 0.0, SHARC_RADIANCE_MAX), c.x >= 0.0 && c.x <= 60000.0);
    let ry = select(0.0, clamp(c.y, 0.0, SHARC_RADIANCE_MAX), c.y >= 0.0 && c.y <= 60000.0);
    let rz = select(0.0, clamp(c.z, 0.0, SHARC_RADIANCE_MAX), c.z >= 0.0 && c.z <= 60000.0);
    return vec3<f32>(rx, ry, rz);
}

// Read previous-frame resolved irradiance using atomicLoad on `sharc_tags_rw`
// and read-only `sharc_resolved_prev` (zero RO/RW buffer aliasing).
fn sharc_query_prev_lod(world_p: vec3<f32>, nbin: u32, lod: u32) -> vec4<f32> {
    let cap = sharc_u.cfg.x;
    if (cap == 0u) {
        return vec4<f32>(0.0);
    }
    let mask = cap - 1u;
    let vs = sharc_voxel_size(lod);
    let cell = vec3<i32>(floor(world_p / vs));
    let ht = sharc_hash(cell, nbin, lod);
    let base = ht.x & mask;
    let tag = ht.y;
    for (var p = 0u; p < SHARC_MAX_PROBES; p = p + 1u) {
        let slot = (base + p) & mask;
        let t = atomicLoad(&sharc_tags_rw[slot]);
        if (t == tag) {
            return sharc_resolved_prev[slot];
        }
        if (t == 0u) {
            break;
        }
    }
    return vec4<f32>(0.0);
}

fn sharc_query_prev(world_p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    if (sharc_u.cfg.w == 0u) {
        return vec4<f32>(0.0);
    }
    let lod = sharc_lod_level(world_p, sharc_u.cam_lod.xyz);
    let nbin = sharc_normal_bin(n);
    let hit0 = sharc_query_prev_lod(world_p, nbin, lod);
    if (hit0.a > 0.01) {
        return hit0;
    }
    let max_lod = u32(sharc_u.params.y);
    if (lod < max_lod) {
        let hit1 = sharc_query_prev_lod(world_p, nbin, lod + 1u);
        if (hit1.a > 0.01) {
            return hit1;
        }
    }
    return vec4<f32>(0.0);
}

// Lock-free fixed-point atomic deposit into the spatial hash table at `(world_p, n)`.
fn sharc_deposit(world_p: vec3<f32>, n: vec3<f32>, irr_in: vec3<f32>) {
    let cap = sharc_u.cfg.x;
    if (cap == 0u) {
        return;
    }
    let mask = cap - 1u;
    let lod = sharc_lod_level(world_p, sharc_u.cam_lod.xyz);
    let vs = sharc_voxel_size(lod);
    let cell = vec3<i32>(floor(world_p / vs));
    let nbin = sharc_normal_bin(n);
    let ht = sharc_hash(cell, nbin, lod);
    let base = ht.x & mask;
    let tag = ht.y;

    var found = 0xFFFFFFFFu;
    for (var p = 0u; p < SHARC_MAX_PROBES; p = p + 1u) {
        let slot = (base + p) & mask;
        let cur = atomicLoad(&sharc_tags_rw[slot]);
        if (cur == tag) {
            found = slot;
            break;
        }
        if (cur == 0u) {
            let res = atomicCompareExchangeWeak(&sharc_tags_rw[slot], 0u, tag);
            if (res.exchanged || res.old_value == tag) {
                found = slot;
                break;
            }
        }
    }
    if (found == 0xFFFFFFFFu) {
        return;
    }

    let irr = sharc_sanitize_irr(irr_in);
    let scale = sharc_u.params.z;
    let qr = u32(min(irr.r * scale + 0.5, 262144.0));
    let qg = u32(min(irr.g * scale + 0.5, 262144.0));
    let qb = u32(min(irr.b * scale + 0.5, 262144.0));
    let abase = found * 4u;
    // Guard against u32 overflow if thousands of threads hit the exact same voxel in one frame.
    let prev_cnt = atomicAdd(&sharc_accum_rw[abase + 3u], 1u);
    if (prev_cnt < 4096u) {
        atomicAdd(&sharc_accum_rw[abase + 0u], qr);
        atomicAdd(&sharc_accum_rw[abase + 1u], qg);
        atomicAdd(&sharc_accum_rw[abase + 2u], qb);
    }
}

fn sharc_key_light(p: vec3<f32>, l: vec3<f32>, reach: f32, nl: f32) -> f32 {
    if (nl <= 0.0 || look.key_dir.w <= 0.0) {
        return 0.0;
    }
    var vis = rt_solar_transmission() * rt_sun_visible(p, l, reach);
// sf:ENCLOSED_LIGHT&INTERIOR_VOLUMES_ALL|SOURCE_LIGHTING&INTERIOR_VOLUMES_ALL+
    vis *= 1.0 - rt_iv_eval(p).seal_sun;
// sf:end
    return nl * look.key_dir.w * vis;
}

// Evaluate direct diffuse irradiance (sun + shadowed local lights) at a path vertex.
fn sharc_direct_irradiance(hp_w: vec3<f32>, hit: RtHit, v_dir: vec3<f32>, reach: f32) -> vec3<f32> {
    var irr = vec3<f32>(0.0);
    let sun_dir = look.key_dir.xyz;
    let nl = dot(hit.n, sun_dir);
    if (nl > 0.0) {
        let kl = sharc_key_light(hp_w, sun_dir, reach, nl);
        if (kl > 0.0) {
            irr += look.key.xyz * kl;
        }
    }
    if (rt_water.lights.x > 0.5) {
        var spec_unused = vec3<f32>(0.0);
        let practical = rt_eval_local_lights(hp_w, hit.n, hit, v_dir, &spec_unused);
        irr += practical.rgb;
    }
    return irr;
}

// Reconstruct camera-relative world position from full-res pixel `px`.
fn sharc_pos(px: vec2<i32>, full_dims: vec2<i32>) -> vec4<f32> {
    let p = clamp(px, vec2<i32>(0), full_dims - 1);
    let d = textureLoad(sharc_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(full_dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    return vec4<f32>(w.xyz / w.w, d);
}

// ---------------------------------------------------------------------------
// Pass 1: Sparse multi-bounce cache update paths seeded from visible G-buffer.
// Traces up to 3 bounces, reads previous-frame SHaRC on the terminal hit,
// and propagates converged radiance backwards along the path into the hash grid.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn sharc_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stride = max(sharc_u.grid.z, 1u);
    let full_dims = vec2<u32>(sharc_u.grid.xy);
    let tiles = (full_dims + vec2<u32>(stride - 1u)) / vec2<u32>(stride);
    if (gid.x >= tiles.x || gid.y >= tiles.y) {
        return;
    }

    let frame = sharc_u.cfg.y;
    let j2 = rt_rand2(gid.xy, frame, 0x3c6ef372u);
    let jx = min(u32(j2.x * f32(stride)), stride - 1u);
    let jy = min(u32(j2.y * f32(stride)), stride - 1u);
    let px = vec2<i32>(min(gid.xy * stride + vec2<u32>(jx, jy), full_dims - vec2<u32>(1u)));

    let gn = textureLoad(sharc_gb_n, px, 0);
    let c = sharc_pos(px, vec2<i32>(full_dims));
    if (gn.a < 0.25 || c.w <= 0.0) {
        return;
    }

    let v0 = normalize(-c.xyz);
    var n0 = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n0, v0) < 0.0) {
        n0 = -n0;
    }
    let world0 = c.xyz + sharc_u.cam_lod.xyz;
    let vd0 = length(c.xyz);
    if (vd0 > 320.0) {
        return;
    }

    let max_bounces = clamp(sharc_u.grid.w, 1u, SHARC_MAX_VERTS);
    let reach = 140.0;
    var ray_o = world0 + n0 * (0.02 + 0.002 * vd0);
    var ray_d = rt_cosine(n0, rt_rand2(gid.xy, frame, 0x9e3779b9u));

    var verts: array<SharcVertex, 3>;
    var vcount = 0u;
    var tail_rad = vec3<f32>(0.0);

    for (var b = 0u; b < max_bounces; b = b + 1u) {
        let hit = rt_hit(ray_o, ray_d, 0.015, reach);
        if (!hit.hit) {
            var sky = rt_hemi_radiance(ray_d);
// sf:ENCLOSED_LIGHT+
            let esc = rt_escape(ray_o);
            sky = esc.rgb + sky * esc.a;
// sf:end
            tail_rad = sky;
            break;
        }

        let hp_w = ray_o + ray_d * hit.t + hit.n * clamp(hit.t * 0.008, 0.004, 0.03);
        let dir_irr = sharc_direct_irradiance(hp_w, hit, -ray_d, reach * 1.25);
        var em = rt_emitted(hit) + rt_hit_emissive(hit, true);
        let alb = clamp(hit.albedo, vec3<f32>(0.0), vec3<f32>(0.95));

        verts[vcount] = SharcVertex(hp_w, hit.n, alb, dir_irr, em);
        vcount = vcount + 1u;

        // Terminal vertex: close infinite multi-bounce by querying previous frame's SHaRC.
        if (b + 1u >= max_bounces) {
            let cached = sharc_query_prev(hp_w, hit.n);
            if (cached.a > 0.05) {
                // `cached.rgb` is incident diffuse irradiance from prior frames (true multi-bounce).
                tail_rad = (alb / LK_PI) * cached.rgb;
            } else {
                // Cold-start closure: single sky visibility probe so empty cells warm in 1 frame
                // while sealed interiors remain physically dark (`vis = 0`).
                let sky_dir = rt_cosine(hit.n, rt_rand2(gid.xy, frame, 0x68bc21ebu + b));
                let sky_vis = rt_sun_visible(hp_w, sky_dir, reach);
                var sky_e = rt_hemi_radiance(sky_dir);
// sf:ENCLOSED_LIGHT+
                let esc = rt_escape(hp_w);
                sky_e = esc.rgb + sky_e * esc.a;
// sf:end
                tail_rad = alb * sky_e * sky_vis;
            }
            break;
        }

        ray_o = hp_w;
        ray_d = rt_cosine(hit.n, rt_rand2(gid.xy, frame, 0x85ebca6bu + b * 0xc2b2ae35u));
    }

    // Back-propagate converged multi-bounce radiance from deepest hit to first hit
    // and deposit total incident diffuse irradiance into SHaRC at every vertex.
    var incoming_rad = tail_rad;
    for (var idx = i32(vcount) - 1; idx >= 0; idx = idx - 1) {
        let v = verts[idx];
        // Cosine hemisphere PDF = cos(theta)/PI -> incident irradiance estimate = PI * L_in.
        let total_irr = v.direct_irr + LK_PI * incoming_rad;
        sharc_deposit(v.pos, v.n, total_irr);
        incoming_rad = v.emitted + (v.albedo / LK_PI) * total_irr;
    }

    // Also seed the primary visible surface voxel with its traced indirect irradiance
    // plus direct irradiance so nearby secondary hits immediately see fresh bounces.
    if (vcount > 0u || lk_luma(incoming_rad) > 0.0) {
        let sun_dir = look.key_dir.xyz;
        var p0_direct = vec3<f32>(0.0);
        let nl0 = dot(n0, sun_dir);
        if (nl0 > 0.0) {
            let kl0 = sharc_key_light(world0 + n0 * 0.03, sun_dir, reach * 1.25, nl0);
            p0_direct += look.key.xyz * kl0;
        }
        sharc_deposit(world0, n0, p0_direct + LK_PI * incoming_rad);
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Temporal EMA resolve + stale slot eviction + atomic accumulator reset.
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn sharc_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    let cap = sharc_u.cfg.x;
    if (slot >= cap) {
        return;
    }

    let abase = slot * 4u;
    let raw_cnt = atomicExchange(&sharc_accum_rw[abase + 3u], 0u);
    let qr = atomicExchange(&sharc_accum_rw[abase + 0u], 0u);
    let qg = atomicExchange(&sharc_accum_rw[abase + 1u], 0u);
    let qb = atomicExchange(&sharc_accum_rw[abase + 2u], 0u);

    let tag = atomicLoad(&sharc_tags_rw[slot]);
    if (tag == 0u) {
        return;
    }

    let slot_meta = sharc_meta_rw[slot];
    let old_n = f32(slot_meta & 0xFFFFu);
    let old_stale = slot_meta >> 16u;

    if (raw_cnt > 0u) {
        let eff_cnt = f32(min(raw_cnt, 4096u));
        let inv = 1.0 / (eff_cnt * max(sharc_u.params.z, 1.0));
        let fresh = sharc_sanitize_irr(vec3<f32>(f32(qr), f32(qg), f32(qb)) * inv);
        let prev = sharc_resolved_rw[slot];

        let max_n = max(sharc_u.params.w, 1.0);
        let next_n = min(old_n + 1.0, max_n);
        let base_alpha = 1.0 / next_n;

        // Fast temporal responsiveness when lighting changes abruptly (moving cars, time-of-day).
        let diff = abs(fresh - prev.rgb);
        let peak = max(fresh, prev.rgb);
        let scale_c = max(max(peak.r, peak.g), max(peak.b, 1e-4));
        let rel = max(max(diff.r, diff.g), diff.b) / scale_c;
        let adapt_alpha = select(base_alpha, max(base_alpha, smoothstep(0.35, 1.0, rel) * 0.45), old_n > 1.0);

        let blended = select(fresh, mix(prev.rgb, fresh, adapt_alpha), old_n > 0.5);
        let conf = clamp(next_n / 3.0, 0.0, 1.0);
        sharc_resolved_rw[slot] = vec4<f32>(sharc_sanitize_irr(blended), conf);
        sharc_meta_rw[slot] = u32(next_n) & 0xFFFFu;
    } else {
        let next_stale = old_stale + 1u;
        if (next_stale > sharc_u.cfg.z) {
            atomicStore(&sharc_tags_rw[slot], 0u);
            sharc_resolved_rw[slot] = vec4<f32>(0.0);
            sharc_meta_rw[slot] = 0u;
        } else {
            sharc_meta_rw[slot] = (next_stale << 16u) | (slot_meta & 0xFFFFu);
        }
    }
}
