// (`--turf-sward`) The lawn sward's clump placement and culling (lawn_blades_sward.rs).
// Composed after turf_sward.wgsl's self-contained part and the generated presets
// (`ts_field`, `ts_preset`, `ts_cover_wear`).
//
// One world-locked jittered clump lattice around the camera. Each clump keeps a
// stable rank per blade: blade i survives while i + h < n(d), so the count falls
// smoothly with distance and the last blade grows in or out (no pop); survivors
// widen by 1 / sqrt(keep) (coverage kept) and never below about one pixel. A clump
// writes one instance per 4 blades; the first also carries its thatch floor quad.
//
// Lawn: the sparse chunk slots (terrain chunks over mapped lawns, `tended_lawn_at`,
// and flat lawn patches, `upsert_lawn_patches`), lawn weight >= 0.36, slope ny >= 0.68,
// the hardscape bitmask; the distance to the nearest blocked cell (paths, kerbs, beds,
// benches, a patch's outline) is the edge, where the turf is worn: shorter, sparser, straw.

struct SwParams {
    planes: array<vec4<f32>, 6>,
    // xyz eye, w curated tree/palm ring count
    cam: vec4<f32>,
    view_proj: mat4x4<f32>,
    // x0, z0 of the chunk grid, chunk size (m), vertex step (m)
    grid_origin: vec4<f32>,
    // grid_w, grid_h, max instances, lattice side (cells)
    grid_dims: vec4<u32>,
    // lattice cell origin x, z (integers as f32), pitch (m), max blades a clump
    lattice: vec4<f32>,
    // full-density radius, fade start, fade end (m), pixel size per metre of distance
    lod: vec4<f32>,
    // the aerial survey's origin (x, z) and size (m)
    hm: vec4<f32>,
    // x aerial on, y thatch floor reach (m), z edge search radius (m), w unused
    misc: vec4<f32>,
};

struct LbVert {
    y: f32,
    // bits 0..7 nx (snorm8), 8..15 canopy_moist (unorm8), 16..23 nz (snorm8), 24..31 lawn_w (unorm8)
    packed: u32,
};

struct SwClump {
    // root xyz, clump height (m)
    pos_h: vec4<f32>,
    // x blades kept (fractional: the last grows in), y blade width (m), z edge band 0..1, w seed
    lod: vec4<f32>,
    // pack2x16snorm(n.xz)
    n_xz: u32,
    // pack4x8unorm(cure, wear, clover, vigour * 0.5 + 0.5)
    field: u32,
    // bits 0..7 group (blades 4g..4g+3), 8..15 preset, 16 thatch floor
    group: u32,
    // lush trunk collar / canopy drip 0..1
    moist: f32,
};

@group(0) @binding(0) var<uniform> sw: SwParams;
@group(0) @binding(1) var<storage, read> sw_grid: array<u32>;
@group(0) @binding(2) var<storage, read> sw_verts: array<LbVert>;
@group(0) @binding(3) var<storage, read> sw_mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> sw_args: array<atomic<u32>, 4>;
@group(0) @binding(5) var<storage, read_write> sw_clumps: array<SwClump>;
@group(0) @binding(6) var<storage, read> sw_trees: array<vec4<f32>>;
// per slot: bits 0..7 preset, 8 aerial wear on, 16..23 the slot's own wear (unorm8)
@group(0) @binding(7) var<storage, read> sw_slots: array<u32>;
@group(0) @binding(8) var sw_hm: texture_2d<f32>;

const SW_DIRS: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>(1.0, 0.0), vec2<f32>(0.7071, 0.7071), vec2<f32>(0.0, 1.0), vec2<f32>(-0.7071, 0.7071),
    vec2<f32>(-1.0, 0.0), vec2<f32>(-0.7071, -0.7071), vec2<f32>(0.0, -1.0), vec2<f32>(0.7071, -0.7071),
);

fn sw_unpack_snorm8(b: u32) -> f32 {
    let s = bitcast<i32>((b & 0xffu) << 24u) >> 24;
    return clamp(f32(s) * (1.0 / 127.0), -1.0, 1.0);
}

fn sw_unpack_vert(v: LbVert) -> vec4<f32> {
    let nx = sw_unpack_snorm8(v.packed);
    let moist = f32((v.packed >> 8u) & 0xffu) * (1.0 / 255.0);
    let nz = sw_unpack_snorm8(v.packed >> 16u);
    let lw = f32((v.packed >> 24u) & 0xffu) * (1.0 / 255.0);
    return vec4<f32>(nx, moist, nz, lw);
}

// The slot at world `xz` (0xffffffff: none) and the mask cell there.
fn sw_slot_at(xz: vec2<f32>) -> vec3<u32> {
    let chunk_m = sw.grid_origin.z;
    let rel = xz - sw.grid_origin.xy;
    let cx = i32(floor(rel.x / chunk_m));
    let cz = i32(floor(rel.y / chunk_m));
    if (cx < 0 || cz < 0 || u32(cx) >= sw.grid_dims.x || u32(cz) >= sw.grid_dims.y) {
        return vec3<u32>(0xffffffffu, 0u, 0u);
    }
    let slot = sw_grid[u32(cz) * sw.grid_dims.x + u32(cx)];
    let local = rel - vec2<f32>(f32(cx), f32(cz)) * chunk_m;
    let scale = 256.0 / chunk_m;
    let mx = min(u32(max(local.x, 0.0) * scale), 255u);
    let mz = min(u32(max(local.y, 0.0) * scale), 255u);
    return vec3<u32>(slot, mx, mz);
}

fn sw_bit(slot: u32, mx: u32, mz: u32) -> bool {
    let bit = mz * 256u + mx;
    return (sw_mask[slot * 2048u + (bit >> 5u)] & (1u << (bit & 31u))) != 0u;
}

// Hardscape or no lawn chunk at `xz`.
fn sw_blocked(xz: vec2<f32>) -> bool {
    let s = sw_slot_at(xz);
    if (s.x == 0xffffffffu) {
        return true;
    }
    return sw_bit(s.x, s.y, s.z);
}

fn sw_in_frustum(c: vec3<f32>, r: f32) -> bool {
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = sw.planes[p];
        let l = length(pl.xyz);
        if (l > 1e-12 && dot(pl.xyz, c) + pl.w < -r * l) {
            return false;
        }
    }
    return true;
}

// The aerial survey's colour at `xz` (bilinear, mip 0: the terrain's `hm_ground` there).
fn sw_aerial(xz: vec2<f32>) -> vec3<f32> {
    let uv = (xz - sw.hm.xy) / sw.hm.zw;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return vec3<f32>(0.0);
    }
    let dims = vec2<f32>(textureDimensions(sw_hm, 0));
    let p = uv * dims - 0.5;
    let i = floor(p);
    let f = p - i;
    let hi = vec2<i32>(dims) - vec2<i32>(1);
    let c00 = clamp(vec2<i32>(i), vec2<i32>(0), hi);
    let c11 = clamp(vec2<i32>(i) + vec2<i32>(1), vec2<i32>(0), hi);
    let a = textureLoad(sw_hm, c00, 0).rgb;
    let b = textureLoad(sw_hm, vec2<i32>(c11.x, c00.y), 0).rgb;
    let c = textureLoad(sw_hm, vec2<i32>(c00.x, c11.y), 0).rgb;
    let d = textureLoad(sw_hm, c11, 0).rgb;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let side = sw.grid_dims.w;
    let tid = id.x;
    if (tid >= side * side) {
        return;
    }
    let ix = i32(tid % side);
    let iz = i32(tid / side);
    let ci = vec2<i32>(i32(sw.lattice.x) + ix, i32(sw.lattice.y) + iz);
    let pitch = sw.lattice.z;
    let h0 = ts_hash_i(ci, 0x13579bdfu);
    let h1 = ts_hash_i(ci, 0x2468ace1u);
    let h2 = ts_hash_i(ci, 0x9e3779b9u);
    let h3 = ts_hash_i(ci, 0x85ebca6bu);
    let h4 = ts_hash_i(ci, 0xc2b2ae35u);
    let h5 = ts_hash_i(ci, 0x7f4a7c15u);
    let xz = (vec2<f32>(ci) + vec2<f32>(0.1 + 0.8 * h0, 0.1 + 0.8 * h1)) * pitch;

    let dxz = xz - sw.cam.xz;
    if (dot(dxz, dxz) > sw.lod.z * sw.lod.z) {
        return;
    }
    let at = sw_slot_at(xz);
    let slot = at.x;
    if (slot == 0xffffffffu || sw_bit(slot, at.y, at.z)) {
        return;
    }

    // the drawn ground: the (1,0)-(0,1) triangle of the slot's quarter-cell vertices
    let chunk_m = sw.grid_origin.z;
    let rel = xz - sw.grid_origin.xy;
    let local = rel - floor(rel / chunk_m) * chunk_m;
    let gf = local / sw.grid_origin.w;
    let gx = min(u32(max(floor(gf.x), 0.0)), 31u);
    let gz = min(u32(max(floor(gf.y), 0.0)), 31u);
    let u = clamp(gf.x - f32(gx), 0.0, 1.0);
    let v = clamp(gf.y - f32(gz), 0.0, 1.0);
    let vbase = slot * 1089u + gz * 33u + gx;
    let v00 = sw_verts[vbase];
    let v10 = sw_verts[vbase + 1u];
    let v01 = sw_verts[vbase + 33u];
    let v11 = sw_verts[vbase + 34u];
    let d00 = sw_unpack_vert(v00);
    let d10 = sw_unpack_vert(v10);
    let d01 = sw_unpack_vert(v01);
    let d11 = sw_unpack_vert(v11);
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
    let lawn_w = nv.w;
    if (lawn_w < 0.36) {
        return;
    }
    let ny2 = 1.0 - nv.x * nv.x - nv.z * nv.z;
    if (ny2 < 0.4624) {
        return;
    }
    let n = normalize(vec3<f32>(nv.x, sqrt(ny2), nv.z));
    let root = vec3<f32>(xz.x, y, xz.y);
    let dist = distance(root, sw.cam.xyz);
    if (dist > sw.lod.z) {
        return;
    }
    if (!sw_in_frustum(root + vec3<f32>(0.0, 0.06, 0.0), 0.2)) {
        return;
    }
    if (dist >= 14.0 && sw_hzb_blocked(root, dist)) {
        return;
    }

    // trunks: no blades in them; a lush collar and canopy drip round them
    let moist = clamp(nv.y, 0.0, 1.0);
    var lush = moist * 0.45;
    let tree_count = u32(max(sw.cam.w, 0.0));
    if (moist > 0.01 && tree_count > 0u) {
        let n_trees = min(tree_count, arrayLength(&sw_trees));
        for (var ti = 0u; ti < n_trees; ti = ti + 1u) {
            let tr = sw_trees[ti];
            let d = length(xz - tr.xy);
            if (d < tr.z * 0.9) {
                return;
            }
            if (d < tr.w + 1.8) {
                let collar = 1.0 - smoothstep(tr.z * 0.9, tr.z + 1.2, d);
                let drip = 1.0 - smoothstep(tr.z + 0.5, tr.w + 1.8, d);
                lush = max(lush, max(0.45 * collar, 0.4 * drip));
            }
        }
    }

    // the edge: the nearest blocked cell within the search radius
    let cell = chunk_m / 256.0;
    let n_r = u32(ceil(sw.misc.z / cell));
    var edge_m = 1.0e4;
    var dirs = SW_DIRS;
    for (var r = 1u; r <= n_r; r = r + 1u) {
        let rm = f32(r) * cell;
        var hit = false;
        for (var k = 0u; k < 8u; k = k + 1u) {
            if (sw_blocked(xz + dirs[k] * rm)) {
                hit = true;
                break;
            }
        }
        if (hit) {
            edge_m = max(rm - 0.5 * cell, 0.0);
            break;
        }
    }

    let info = sw_slots[slot];
    let preset = info & 0xffu;
    var wear = f32((info >> 16u) & 0xffu) * (1.0 / 255.0);
    if ((info & 0x100u) != 0u && sw.misc.x > 0.5) {
        wear = max(wear, ts_cover_wear(sw_aerial(xz)) * 0.45);
    }
    let pr = ts_preset(preset);
// sf:NATURAL_GRASS-
    let f = ts_field(xz, TsPatch(preset, wear, edge_m));
// sf:end
// sf:NATURAL_GRASS+
    let growth = grass_field(xz);
    var f = ts_field(xz, TsPatch(preset, wear, edge_m));
    let shelter = clamp(max(lush, f.edge), 0.0, 1.0);
    f.wear = max(f.wear, growth.wear * (1.0 - 0.55 * shelter));
    f.soil = max(f.soil, growth.soil * (1.0 - 0.55 * shelter));
    f.cure = max(f.cure, 0.38 * (1.0 - growth.moisture) + 0.30 * f.wear);
    f.vigour = mix(f.vigour, 2.0 * growth.moisture - 1.0, 0.48);
    f.clover *= 1.0 - f.wear;
// sf:end

    // the level of detail: blades kept by their stable rank, the fade into the ground's material
    var keep = 1.0;
    if (dist > sw.lod.x) {
        keep = pow(sw.lod.x / dist, 1.6);
    }
    let fade = 1.0 - smoothstep(sw.lod.y, sw.lod.z, dist);
    if (fade < 0.02) {
        return;
    }
    let blades = min(pr.density * pitch * pitch, sw.lattice.w);
    let thin = mix(1.0, max(pr.edge_d, 0.75), f.edge) * mix(1.0, 0.80, f.wear) * mix(1.0, 0.78, f.soil);
// sf:NATURAL_GRASS-
    let n_f = blades * keep * thin * sqrt(fade) - h2;
// sf:end
// sf:NATURAL_GRASS+
    let n_f = blades * keep * thin * grass_keep(growth, shelter) * sqrt(fade) - h2;
// sf:end
    var width = pr.blade_w_m / sqrt(max(keep, 0.04));
    width = max(width, 0.85 * sw.lod.w * dist);
// sf:NATURAL_GRASS-
    let h = pr.height_m * (1.0 + pr.height_jitter * (h3 * 2.0 - 1.0)) * mix(1.0, pr.edge_h, f.edge) * mix(1.0, 0.72, f.cure) * mix(1.0, 1.12, lush) * fade;
// sf:end
// sf:NATURAL_GRASS+
    let h = pr.height_m * (1.0 + pr.height_jitter * (h3 * 2.0 - 1.0)) * mix(1.0, pr.edge_h, f.edge) * mix(1.0, 0.72, f.cure) * mix(1.0, 1.12, lush) * fade * grass_height(growth, shelter);
// sf:end
    // (no floor quad within a cell of a path or kerb: it would reach over the paving)
    let floor_on = dist < sw.misc.y + (h4 - 0.5) * 0.8 && edge_m > 0.25;
    var groups = u32(ceil(max(n_f, 0.0) / 4.0));
    if (groups == 0u && floor_on) {
        groups = 1u;
    }
    if (groups == 0u || h < 0.004) {
        return;
    }

    let cap = sw.grid_dims.z;
    if (atomicLoad(&sw_args[1]) >= cap) {
        return;
    }
    let first = atomicAdd(&sw_args[1], groups);
    if (first >= cap) {
        atomicMin(&sw_args[1], cap);
        return;
    }
    let packed_field = pack4x8unorm(vec4<f32>(f.cure, f.wear, f.clover, f.vigour * 0.5 + 0.5));
// sf:NATURAL_GRASS+
    // The high 15 bits of the group word are free. Share the cut direction,
    // alternating lay and clump density without extending the instance record.
    let grain = vec3<u32>(round(vec3<f32>(growth.grain.y, growth.mow, growth.clump) * 31.0));
    let growth_bits = (grain.x << 17u) | (grain.y << 22u) | (grain.z << 27u);
// sf:end
    for (var g = 0u; g < groups; g = g + 1u) {
        let s = first + g;
        if (s >= cap) {
            atomicMin(&sw_args[1], cap);
            break;
        }
        let flags = g | (preset << 8u) | select(0u, 1u << 16u, floor_on && g == 0u);
        sw_clumps[s] = SwClump(
            vec4<f32>(root, h),
            vec4<f32>(n_f, width, f.edge, h5),
            pack2x16snorm(vec2<f32>(n.x, n.z)),
            packed_field,
// sf:NATURAL_GRASS-
            flags,
// sf:end
// sf:NATURAL_GRASS+
            flags | growth_bits,
// sf:end
            lush,
        );
    }
}
