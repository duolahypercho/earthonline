// NVIDIA-style Spatial Hash Radiance Cache (SHaRC) read-only query library
// (`--sharc` / `--realtime-pt`, rt_sharc.rs).
//
// Bound at `@group(3)` by default; `rt_sharc::sample_wgsl_at(group)` remaps
// `@group(3)` when bound at another group (e.g. `@group(1)` inside `rt_sharc.wgsl`).
//
// Stores world-space, distance-adaptive, normal-partitioned diffuse incident
// irradiance `E(p, n)` in a lock-free 524,288-entry open-addressed hash table.
// Opposite faces of thin walls hash to distinct normal bins (zero wall light
// leaking), and querying irradiance (multiplied by `hit.albedo / PI` at the
// hit point) preserves full per-triangle texture contrast on secondary bounces.

struct SharcUniform {
    // xyz: camera world position (m), w: base voxel size at LOD 0 (m)
    cam_lod: vec4<f32>,
    // x: LOD 0 distance radius (m), y: max LOD level, z: fixed-point radiance scale, w: max EMA frames
    params: vec4<f32>,
    // x: hash table capacity (power of two), y: frame index, z: stale eviction frames, w: active (1/0)
    cfg: vec4<u32>,
    // xy: active viewport full-res width/height (DRS-clamped), z: update pixel stride, w: max cache bounces
    grid: vec4<u32>,
};

@group(3) @binding(0) var<uniform> sharc_u: SharcUniform;
@group(3) @binding(1) var<storage, read> sharc_tags_ro: array<u32>;
@group(3) @binding(2) var<storage, read> sharc_resolved_ro: array<vec4<f32>>;

const SHARC_MAX_PROBES: u32 = 4u;

// Distance-adaptive voxel LOD level around `cam_pos` (NVIDIA RTXPT SHaRC cascade).
fn sharc_lod_level(world_p: vec3<f32>, cam_p: vec3<f32>) -> u32 {
    let dist = length(world_p - cam_p);
    let ratio = max(dist / max(sharc_u.params.x, 1.0), 1.0);
    return u32(clamp(floor(log2(ratio)), 0.0, sharc_u.params.y));
}

// World-space voxel edge length (m) at LOD `lod`.
fn sharc_voxel_size(lod: u32) -> f32 {
    return sharc_u.cam_lod.w * f32(1u << min(lod, 12u));
}

// 6-face dominant axis normal bin (0..5: +X, -X, +Y, -Y, +Z, -Z).
// Guarantees opposing sides of walls, floors, and ceilings never share a cell.
fn sharc_normal_bin(n: vec3<f32>) -> u32 {
    let an = abs(n);
    if (an.x >= an.y && an.x >= an.z) {
        return select(1u, 0u, n.x >= 0.0);
    } else if (an.y >= an.z) {
        return select(3u, 2u, n.y >= 0.0);
    } else {
        return select(5u, 4u, n.z >= 0.0);
    }
}

// Fast 32-bit avalanche mix (Murmur3 fmix32).
fn sharc_mix(x_in: u32) -> u32 {
    var x = x_in;
    x = (x ^ (x >> 16u)) * 0x85ebca6bu;
    x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
    return x ^ (x >> 16u);
}

// Returns `(slot_hash, non_zero_tag)` for `(cell, normal_bin, lod)` — 51 bits of
// combined uniqueness across 524,288 table slots.
fn sharc_hash(cell: vec3<i32>, nbin: u32, lod: u32) -> vec2<u32> {
    let cx = bitcast<u32>(cell.x);
    let cy = bitcast<u32>(cell.y);
    let cz = bitcast<u32>(cell.z);
    let cell_meta = (lod << 4u) | (nbin & 15u);

    var h0 = sharc_mix(cx * 0x9e3779b1u ^ cy * 0x85ebca77u ^ cz * 0xc2b2ae3du ^ cell_meta * 0x27d4eb2fu);
    var h1 = sharc_mix((cx ^ 0x517cc1b7u) * 0x27d4eb2fu ^ (cy ^ 0x94d049bbu) * 0x165667b1u ^ (cz ^ 0x2545f491u) * 0x9e3779b1u ^ (cell_meta * 0x85ebca6bu));
    return vec2<u32>(h0, h1 | 1u);
}

fn sharc_lookup_lod(world_p: vec3<f32>, nbin: u32, lod: u32) -> vec4<f32> {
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
        let t = sharc_tags_ro[slot];
        if (t == tag) {
            return sharc_resolved_ro[slot];
        }
        if (t == 0u) {
            break;
        }
    }
    return vec4<f32>(0.0);
}

// Query world-space multi-bounce diffuse irradiance at `(world_p, n)`.
// Returns `vec4(irradiance.rgb, confidence)` where `confidence > 0` on a hit.
// Falls back one coarser LOD level on sparse boundary cells for seamless coverage.
fn sharc_query(world_p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    if (sharc_u.cfg.w == 0u) {
        return vec4<f32>(0.0);
    }
    let lod = sharc_lod_level(world_p, sharc_u.cam_lod.xyz);
    let nbin = sharc_normal_bin(n);
    let hit0 = sharc_lookup_lod(world_p, nbin, lod);
    if (hit0.a > 0.01) {
        return hit0;
    }
    let max_lod = u32(sharc_u.params.y);
    if (lod < max_lod) {
        let hit1 = sharc_lookup_lod(world_p, nbin, lod + 1u);
        if (hit1.a > 0.01) {
            return hit1;
        }
    }
    return vec4<f32>(0.0);
}

// Same as `sharc_query`, with small tangent-plane spatial jitter (`u2` in `[0,1)^2`)
// to dither voxel cell boundaries cleanly across temporal/spatial filtering.
fn sharc_query_jittered(world_p: vec3<f32>, n: vec3<f32>, u2: vec2<f32>) -> vec4<f32> {
    if (sharc_u.cfg.w == 0u) {
        return vec4<f32>(0.0);
    }
    let lod = sharc_lod_level(world_p, sharc_u.cam_lod.xyz);
    let vs = sharc_voxel_size(lod);
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    let offset = (t * (u2.x - 0.5) + b * (u2.y - 0.5)) * (vs * 0.5);
    let q = sharc_query(world_p + offset, n);
    if (q.a > 0.01) {
        return q;
    }
    return sharc_query(world_p, n);
}
